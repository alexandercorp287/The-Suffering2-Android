// Native Linux SDL3 host: window, event loop, POSIX crash handler, pacing, and early CLI utilities.
// Mirrors runtime/app/main.cpp while keeping app.h and main.cpp 100% untouched.
#ifndef _WIN32

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#ifdef __ANDROID__
// SDLActivity resolves SDL_main() from the main shared object.
#include <SDL3/SDL_main.h>
#endif

#ifndef __ANDROID__
#include <execinfo.h>
#endif
#include <fcntl.h>
#include <pthread.h>
#include <sched.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#include <zlib.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_sdl3.h>

#include "app/app.h"
#include "audio/audio.h"
#include "common/ui_aspect.h"
#include "core/input.h"
#include "core/log.h"
#include "core/perf.h"
#include "gpu/backend.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "xdk/d3d8.h"

namespace app {

namespace {

namespace fs = std::filesystem;

// A short spin hint that works on every host CPU.
static inline void CpuRelax() {
#if defined(__x86_64__) || defined(__i386__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

#ifdef __ANDROID__
std::vector<std::string> g_android_args;
fs::path g_android_data_dir;
#endif

constexpr int32_t kEvApplyDisplay = 0x58424501;
constexpr int32_t kEvOpenWindow = 0x58424502;

SDL_Window* g_window = nullptr;
pthread_t g_main_tid{};
std::atomic<bool> g_main_tid_valid{false};
std::atomic<bool> g_running{false};

std::mutex g_open_lock;
std::condition_variable g_open_cv;
bool g_open_done = false;

std::atomic<bool> g_refresh_dirty{true};
std::atomic<uint32_t> g_cached_refresh_hz{60};
std::atomic<bool> g_vsync_pacing_active{false};
std::atomic_flag g_in_crash_handler = ATOMIC_FLAG_INIT;

std::string WideToUtf8(const wchar_t* w) {
    if (!w) return {};
    std::string out;
    for (const wchar_t* p = w; *p; ++p) {
        uint32_t cp = static_cast<uint32_t>(*p);
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp <= 0x10FFFFu) {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }
    return out;
}

const std::vector<std::string>& ProcessArgs() {
#ifdef __ANDROID__
    // SDLActivity passes the Java getArguments() list through SDL_RunApp to SDL_main.
    return g_android_args;
#else
    static const std::vector<std::string> args = [] {
        std::vector<std::string> out;
        std::ifstream f("/proc/self/cmdline", std::ios::binary);
        if (!f) return out;
        std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t start = 0;
        while (start < buf.size()) {
            size_t end = buf.find('\0', start);
            if (end == std::string::npos) end = buf.size();
            out.emplace_back(buf.data() + start, end - start);
            start = end + 1;
        }
        return out;
    }();
    return args;
#endif
}

bool HasCliFlag(const std::vector<std::string>& args, const char* flag) {
    size_t n = std::strlen(flag);
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == flag) return true;
        if (args[i].size() > n + 1 && args[i].compare(0, n, flag) == 0 && args[i][n] == '=') return true;
    }
    return false;
}

bool EnvTruthy(const char* name) {
    const char* v = std::getenv(name);
    return v && *v && std::strcmp(v, "0") != 0;
}

std::string JsonEsc(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof(b), "\\u%04X", c);
                    out += b;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

void WriteStdoutLine(const std::string& line) {
    std::string s = line + "\n";
    (void)std::fwrite(s.data(), 1, s.size(), stdout);
    std::fflush(stdout);
}

bool HandleEarlyUtilityCli(int& exit_code) {
    const auto& args = ProcessArgs();
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--validate-iso" || args[i].rfind("--validate-iso=", 0) == 0) {
            std::string path_s;
            if (args[i] == "--validate-iso" && i + 1 < args.size()) path_s = args[i + 1];
            else if (args[i].size() > 15) path_s = args[i].substr(15);
            DiscValidation v;
            bool ok = ValidateDiscImage(fs::path(path_s), v);
            char buf[64];
            std::snprintf(buf, sizeof(buf), "0x%08X", v.title_id);
            std::string json =
                std::string("{\"valid\":") + (ok ? "true" : "false") +
                ",\"code\":\"" + JsonEsc(v.code) +
                "\",\"error\":\"" + JsonEsc(v.error) +
                "\",\"revision\":\"" + JsonEsc(v.revision) +
                "\",\"title_id\":\"" + buf +
                "\",\"title_name\":\"" + JsonEsc(v.title_name) +
                "\",\"xdk_build\":" + std::to_string(v.xdk_build) +
                ",\"sha1\":\"" + JsonEsc(v.sha1) + "\"}";
            LOGR("validate_iso: %s", json.c_str());
            WriteStdoutLine(json);
            logx::Flush();
            exit_code = ok ? 0 : 1;
            return true;
        }
        if (args[i] == "--create-shortcut" || args[i].rfind("--create-shortcut=", 0) == 0) {
            fs::path dir;
            if (args[i] == "--create-shortcut" && i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != '-')
                dir = fs::path(args[i + 1]);
            else if (args[i].size() > 18)
                dir = fs::path(args[i].substr(18));
            fs::path out_lnk;
            std::string err;
            bool ok = CreateShortcut(dir, out_lnk, err);
            std::string json =
                std::string("{\"ok\":") + (ok ? "true" : "false") +
                ",\"path\":\"" + JsonEsc(out_lnk.string()) +
                "\",\"error\":\"" + JsonEsc(err) + "\"}";
            LOGR("create_shortcut: %s", json.c_str());
            WriteStdoutLine(json);
            logx::Flush();
            exit_code = ok ? 0 : 1;
            return true;
        }
    }
    return false;
}

const char* SignalName(int sig) {
    switch (sig) {
        case SIGSEGV: return "SIGSEGV";
        case SIGBUS: return "SIGBUS";
        case SIGILL: return "SIGILL";
        case SIGFPE: return "SIGFPE";
        case SIGABRT: return "SIGABRT";
        default: return "SIGNAL";
    }
}

void CrashSignalHandler(int sig, siginfo_t* info, void* /*uctx*/) {
    if (g_in_crash_handler.test_and_set(std::memory_order_acq_rel)) {
        _exit(128 + sig);
    }

    uintptr_t fault_addr = info ? reinterpret_cast<uintptr_t>(info->si_addr) : 0;
    uintptr_t guest_base = reinterpret_cast<uintptr_t>(kernel::g_base);
    uint64_t guest_off = (guest_base && fault_addr >= guest_base) ? uint64_t(fault_addr - guest_base) : 0;

    if (kernel::Thread* t = kernel::Current(); t && t->ctx) {
        LOGE("signal %s (%d) addr=%p guest=%08llX on guest thread %X", SignalName(sig), sig,
             reinterpret_cast<void*>(fault_addr), (unsigned long long)guest_off, t->id);
        kernel::LogGuestStack(*t->ctx, 256);
    } else {
        LOGE("signal %s (%d) addr=%p", SignalName(sig), sig, reinterpret_cast<void*>(fault_addr));
    }

    std::error_code ec;
    fs::path dir = ExeDir() / "CrashDumps";
    fs::create_directories(dir, ec);
    std::time_t now = std::time(nullptr);
    std::tm tm_val{};
    localtime_r(&now, &tm_val);
    char fname[128];
    std::string app_name = WideToUtf8(kGame.name);
    if (app_name.empty()) app_name = "suffering";
    std::snprintf(fname, sizeof(fname), "%s.%04d.%02d.%02d_%02d.%02d.%02d.crash.log", app_name.c_str(),
                  tm_val.tm_year + 1900, tm_val.tm_mon + 1, tm_val.tm_mday, tm_val.tm_hour, tm_val.tm_min,
                  tm_val.tm_sec);
    fs::path crash_path = dir / fname;
    int fd = ::open(crash_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd >= 0) {
        char hdr[512];
        int n = std::snprintf(hdr, sizeof(hdr),
                              "Signal: %s (%d)\nFaultAddr: %p\nGuestBase: %p\nGuestOffset: 0x%08llX\nBacktrace:\n",
                              SignalName(sig), sig, reinterpret_cast<void*>(fault_addr),
                              reinterpret_cast<void*>(guest_base), (unsigned long long)guest_off);
        if (n > 0) (void)::write(fd, hdr, size_t(n));
#ifndef __ANDROID__
        void* frames[64];
        int nframes = backtrace(frames, 64);
        if (nframes > 0) backtrace_symbols_fd(frames, nframes, fd);
#endif
        ::close(fd);
    }

    logx::Flush();
    ::signal(sig, SIG_DFL);
    ::raise(sig);
}

void InstallCrashHandlers() {
    ::signal(SIGPIPE, SIG_IGN);
    struct sigaction sa{};
    sa.sa_sigaction = CrashSignalHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO | SA_RESETHAND;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGBUS, &sa, nullptr);
    sigaction(SIGILL, &sa, nullptr);
    sigaction(SIGFPE, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
}

void DumpThreads() {
    gpu::g_capture = true;
    for (auto& t : kernel::Threads()) {
        if (t->ctx) {
            LOGI("thread %X", t->id);
            kernel::LogGuestStack(*t->ctx, 32);
        }
    }
}

// Minimal RGBA8 PNG decoder (via zlib) for loading suffering.png as the SDL3 window icon.
uint32_t ReadBe32(const uint8_t* p) {
    return (uint32_t(p[0]) << 24) | (uint32_t(p[1]) << 16) | (uint32_t(p[2]) << 8) | uint32_t(p[3]);
}

uint8_t Paeth(uint8_t a, uint8_t b, uint8_t c) {
    int p = int(a) + int(b) - int(c);
    int pa = std::abs(p - int(a));
    int pb = std::abs(p - int(b));
    int pc = std::abs(p - int(c));
    if (pa <= pb && pa <= pc) return a;
    return (pb <= pc) ? b : c;
}

bool DecodePngRgba(const fs::path& path, uint32_t& out_w, uint32_t& out_h, std::vector<uint8_t>& out_rgba) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    static constexpr uint8_t kSig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
    if (data.size() < 33 || std::memcmp(data.data(), kSig, 8) != 0) return false;

    uint32_t w = 0, h = 0;
    uint8_t bit_depth = 0, color_type = 0;
    std::vector<uint8_t> idat;
    size_t pos = 8;
    while (pos + 12 <= data.size()) {
        uint32_t len = ReadBe32(data.data() + pos);
        const uint8_t* tag = data.data() + pos + 4;
        if (pos + 12 + len > data.size()) break;
        const uint8_t* body = data.data() + pos + 8;
        if (std::memcmp(tag, "IHDR", 4) == 0 && len >= 13) {
            w = ReadBe32(body);
            h = ReadBe32(body + 4);
            bit_depth = body[8];
            color_type = body[9];
        } else if (std::memcmp(tag, "IDAT", 4) == 0) {
            idat.insert(idat.end(), body, body + len);
        } else if (std::memcmp(tag, "IEND", 4) == 0) {
            break;
        }
        pos += 12 + size_t(len);
    }
    if (w == 0 || h == 0 || w > 1024 || h > 1024 || bit_depth != 8 || (color_type != 6 && color_type != 2) ||
        idat.empty()) {
        return false;
    }

    size_t bpp = (color_type == 6) ? 4 : 3;
    size_t stride = size_t(w) * bpp;
    uLongf raw_len = uLongf(size_t(h) * (stride + 1));
    std::vector<uint8_t> raw(raw_len);
    if (uncompress(raw.data(), &raw_len, idat.data(), uLong(idat.size())) != Z_OK ||
        raw_len != size_t(h) * (stride + 1)) {
        return false;
    }

    std::vector<uint8_t> unfilt(size_t(h) * stride);
    for (uint32_t y = 0; y < h; ++y) {
        uint8_t ftype = raw[size_t(y) * (stride + 1)];
        const uint8_t* src = raw.data() + size_t(y) * (stride + 1) + 1;
        uint8_t* dst = unfilt.data() + size_t(y) * stride;
        const uint8_t* prev = (y > 0) ? (unfilt.data() + size_t(y - 1) * stride) : nullptr;
        for (size_t x = 0; x < stride; ++x) {
            uint8_t a = (x >= bpp) ? dst[x - bpp] : 0;
            uint8_t b = prev ? prev[x] : 0;
            uint8_t c = (prev && x >= bpp) ? prev[x - bpp] : 0;
            uint8_t v = src[x];
            switch (ftype) {
                case 0: dst[x] = v; break;
                case 1: dst[x] = uint8_t(v + a); break;
                case 2: dst[x] = uint8_t(v + b); break;
                case 3: dst[x] = uint8_t(v + ((int(a) + int(b)) >> 1)); break;
                case 4: dst[x] = uint8_t(v + Paeth(a, b, c)); break;
                default: return false;
            }
        }
    }

    out_w = w;
    out_h = h;
    out_rgba.resize(size_t(w) * h * 4);
    if (bpp == 4) {
        std::memcpy(out_rgba.data(), unfilt.data(), out_rgba.size());
    } else {
        for (size_t i = 0; i < size_t(w) * h; ++i) {
            out_rgba[i * 4 + 0] = unfilt[i * 3 + 0];
            out_rgba[i * 4 + 1] = unfilt[i * 3 + 1];
            out_rgba[i * 4 + 2] = unfilt[i * 3 + 2];
            out_rgba[i * 4 + 3] = 255;
        }
    }
    return true;
}

void TrySetWindowIcon(SDL_Window* win) {
    if (!win) return;
    std::error_code ec;
    fs::path dir = ExeDir();
    fs::path icon_path;
    for (int i = 0; i < 5; ++i) {
        if (fs::is_regular_file(dir / "suffering.png", ec)) {
            icon_path = dir / "suffering.png";
            break;
        }
        if (fs::is_regular_file(dir / "src" / "res" / "suffering.png", ec)) {
            icon_path = dir / "src" / "res" / "suffering.png";
            break;
        }
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    if (icon_path.empty()) return;
    uint32_t w = 0, h = 0;
    std::vector<uint8_t> rgba;
    if (!DecodePngRgba(icon_path, w, h, rgba)) return;
    if (SDL_Surface* surf = SDL_CreateSurfaceFrom(int(w), int(h), SDL_PIXELFORMAT_RGBA32, rgba.data(), int(w * 4))) {
        SDL_SetWindowIcon(win, surf);
        SDL_DestroySurface(surf);
    }
}

SDL_DisplayID ResolveTargetDisplay() {
    SDL_DisplayID did = static_cast<SDL_DisplayID>(reinterpret_cast<uintptr_t>(TargetMonitor()));
    if (!did && g_window) did = SDL_GetDisplayForWindow(g_window);
    if (!did) did = SDL_GetPrimaryDisplay();
    return did;
}

// main/SDL thread only: never call SDL3 display queries from the Render or Guest threads
void UpdateCachedRefreshHz() {
    uint32_t r = 60;
    if (SDL_WasInit(SDL_INIT_VIDEO)) {
        SDL_DisplayID did = ResolveTargetDisplay();
        if (did) {
            const SDL_DisplayMode* dm = SDL_GetCurrentDisplayMode(did);
            if (!dm || dm->refresh_rate <= 1.0f) dm = SDL_GetDesktopDisplayMode(did);
            if (dm && dm->refresh_rate > 1.0f) {
                r = uint32_t(std::lround(dm->refresh_rate));
            }
        }
    }
    g_cached_refresh_hz.store(r, std::memory_order_release);
    g_refresh_dirty.store(false, std::memory_order_release);
}

// window thread only
void ApplyNow() {
    if (!g_window) return;
    const Settings& s = Get();
    SDL_DisplayID did = ResolveTargetDisplay();
    SDL_Rect bounds{0, 0, 1280, 720};
    if (did) SDL_GetDisplayBounds(did, &bounds);
    const SDL_DisplayMode* desk = did ? SDL_GetDesktopDisplayMode(did) : nullptr;
    Mode out = Output();

    if (s.display_mode == DisplayMode::Windowed) {
        SDL_SetWindowFullscreen(g_window, false);
        SDL_SetWindowBordered(g_window, true);
        SDL_SetWindowResizable(g_window, true);
        SDL_Rect usable = bounds;
        if (did) SDL_GetDisplayUsableBounds(did, &usable);
        int uw = std::max(320, usable.w);
        int uh = std::max(240, usable.h);
        int w = std::min(int(out.width ? out.width : 1280), uw);
        int h = std::min(int(out.height ? out.height : 720), uh);
        SDL_SetWindowSize(g_window, w, h);
        SDL_SetWindowPosition(g_window, usable.x + (uw - w) / 2, usable.y + (uh - h) / 2);
        SDL_SyncWindow(g_window);
    } else if (s.display_mode == DisplayMode::Borderless) {
        int tw = std::max(320, bounds.w);
        int th = std::max(240, bounds.h);
        SDL_SetWindowFullscreenMode(g_window, nullptr);
        SDL_SetWindowBordered(g_window, false);
        SDL_SetWindowSize(g_window, tw, th);
        SDL_SetWindowPosition(g_window, bounds.x, bounds.y);
        SDL_SetWindowFullscreen(g_window, true);
        SDL_SyncWindow(g_window);
    } else {
        // Exclusive fullscreen (or desktop-sized borderless if matching desktop mode)
        int tw = std::max(320, bounds.w);
        int th = std::max(240, bounds.h);
        bool set_exclusive = false;
        if (did && s.width && s.height &&
            (!desk || int(s.width) != desk->w || int(s.height) != desk->h)) {
            SDL_DisplayMode dm{};
            if (SDL_GetClosestFullscreenDisplayMode(did, int(s.width), int(s.height), 0.0f, true, &dm)) {
                SDL_SetWindowFullscreenMode(g_window, &dm);
                tw = std::max(320, dm.w);
                th = std::max(240, dm.h);
                set_exclusive = true;
            }
        }
        if (!set_exclusive) {
            SDL_SetWindowFullscreenMode(g_window, nullptr);
        }
        SDL_SetWindowBordered(g_window, false);
        SDL_SetWindowSize(g_window, tw, th);
        SDL_SetWindowPosition(g_window, bounds.x, bounds.y);
        SDL_SetWindowFullscreen(g_window, true);
        SDL_SyncWindow(g_window);
    }
    UpdateCachedRefreshHz();
}

void DoOpenGameWindow(bool apply) {
    CloseSplash();
    if (apply) ApplyNow();
    if (g_window) {
        SDL_ShowWindow(g_window);
        SDL_RaiseWindow(g_window);
    }
    UpdateCachedRefreshHz();
}

uint32_t RefreshRate() { return g_cached_refresh_hz.load(std::memory_order_acquire); }

bool ShouldBypassLauncher() {
#ifdef __ANDROID__
    return true;  // the pre-game launcher is a desktop window; Android picks the disc image in Java first
#endif
    const auto& args = ProcessArgs();
    if (HasCliFlag(args, "--launcher") || HasCliFlag(args, "--capture-launcher-bmp") || EnvTruthy("XBE_SHOW_LAUNCHER"))
        return false;
    if (HasCliFlag(args, "--validate-iso") || HasCliFlag(args, "--create-shortcut") ||
        HasCliFlag(args, "--relaunched") || HasCliFlag(args, "--no-launcher") || EnvTruthy("XBE_NO_LAUNCHER") ||
        HasCliFlag(args, "--replay-input") || EnvTruthy("XBE_INPUT_REPLAY") ||
        HasCliFlag(args, "--record-input") || EnvTruthy("XBE_INPUT_RECORD") ||
        EnvTruthy("SUFFERING_AUTOTEST") || HasCliFlag(args, "--auto-start") || EnvTruthy("XBE_AUTO_START") ||
        HasCliFlag(args, "--non-interactive") || HasCliFlag(args, "--open-settings") ||
        EnvTruthy("XBE_OPEN_SETTINGS") || HasCliFlag(args, "--capture-ui-bmp") || EnvTruthy("XBE_CAPTURE_UI_BMP") ||
        HasCliFlag(args, "--capture-bmp") || HasCliFlag(args, "--capture-at-gframe") ||
        HasCliFlag(args, "--capture-after-frames") || HasCliFlag(args, "--capture-after-3d-frames")) {
        return true;
    }
    if (SDL_WasInit(SDL_INIT_VIDEO) && ((SDL_GetModState() & SDL_KMOD_SHIFT) != 0)) return false;
    if (!HasValidConfiguredGame()) return false;
    return Get().skip_launcher;
}

}  // namespace

std::vector<std::string> HostArgs() { return ProcessArgs(); }

fs::path ExeDir() {
#ifdef __ANDROID__
    // The APK lives in a read-only directory: logs, settings, hdd and crash dumps go to the app's files directory
    // (passed by the Java activity as --appdir=<context.getFilesDir()>).
    if (!g_android_data_dir.empty()) return g_android_data_dir;
    std::error_code ec;
    return fs::current_path(ec);
#else
    static const fs::path dir = [] {
        std::error_code ec;
        fs::path exe = fs::read_symlink("/proc/self/exe", ec);
        if (!ec && !exe.empty()) return exe.parent_path();
        return fs::current_path(ec);
    }();
    return dir;
#endif
}

int Instance() {
    static const int n = [] {
        const auto& args = ProcessArgs();
        for (size_t i = 1; i < args.size(); ++i) {
            if (args[i] == "--instance" && i + 1 < args.size()) {
                return std::clamp(std::atoi(args[i + 1].c_str()), 0, 8);
            }
            if (args[i].rfind("--instance=", 0) == 0) {
                return std::clamp(std::atoi(args[i].c_str() + 11), 0, 8);
            }
        }
        return 0;
    }();
    return n;
}

void* Window() { return g_window; }

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() {
    if (!g_running.load(std::memory_order_acquire)) return;
    SDL_Event ev{};
    ev.type = SDL_EVENT_USER;
    ev.user.code = kEvApplyDisplay;
    SDL_PushEvent(&ev);
}

void OpenGameWindow(bool apply) {
    if (!g_running.load(std::memory_order_acquire)) {
        DoOpenGameWindow(apply);
        return;
    }
    if (g_main_tid_valid.load(std::memory_order_acquire) && pthread_equal(pthread_self(), g_main_tid)) {
        DoOpenGameWindow(apply);
        return;
    }
    std::unique_lock<std::mutex> lock(g_open_lock);
    g_open_done = false;
    SDL_Event ev{};
    ev.type = SDL_EVENT_USER;
    ev.user.code = kEvOpenWindow;
    ev.user.data1 = apply ? reinterpret_cast<void*>(uintptr_t(1)) : nullptr;
    if (SDL_PushEvent(&ev)) {
        g_open_cv.wait_for(lock, std::chrono::seconds(5), [] { return g_open_done; });
    }
}

bool IsReplayOrAutotestActive() {
    static const bool active = [] {
        const auto& args = ProcessArgs();
        return HasCliFlag(args, "--replay-input") || EnvTruthy("XBE_INPUT_REPLAY") || EnvTruthy("SUFFERING_AUTOTEST");
    }();
    return active;
}

uint32_t DisplayRefreshHz() { return RefreshRate(); }
void InvalidateRefreshCache() {
    g_refresh_dirty.store(true, std::memory_order_release);
    if (g_main_tid_valid.load(std::memory_order_acquire) && pthread_equal(pthread_self(), g_main_tid)) {
        UpdateCachedRefreshHz();
    }
}
void SetVsyncPacingActive(bool active) { g_vsync_pacing_active.store(active, std::memory_order_relaxed); }

void Pace() {
    using clock = std::chrono::steady_clock;
    auto pace_t0 = perf::Enabled() ? clock::now() : clock::time_point{};
    static clock::time_point next = clock::now();
    static clock::time_point last_exit = next;
    static uint64_t frac_rem = 0;
    static uint32_t last_cap = 0;
    uint32_t cap = Get().fps_cap;
    if (cap == kFpsCapRefresh) cap = RefreshRate();
    auto now = clock::now();
    if (!cap) {
        next = now;
        last_exit = now;
        frac_rem = 0;
        last_cap = 0;
        kernel::NotifyGuestFrameProgress();
        return;
    }
    if (cap != last_cap) {
        last_cap = cap;
        frac_rem = 0;
        next = now;
    }
    uint64_t num = 1000000000ull + frac_rem;
    uint64_t period_ns = num / cap;
    frac_rem = num % cap;
    auto period = std::chrono::nanoseconds(period_ns);
    auto sleep_until = [&](clock::time_point target) {
        auto rem = target - clock::now();
        if (rem > std::chrono::microseconds(1200)) {
            auto sleep_ns =
                std::chrono::duration_cast<std::chrono::nanoseconds>(rem - std::chrono::microseconds(1000)).count();
            if (sleep_ns > 0) {
                struct timespec ts{};
                if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
                    uint64_t target_ns =
                        uint64_t(ts.tv_sec) * 1000000000ull + uint64_t(ts.tv_nsec) + uint64_t(sleep_ns);
                    ts.tv_sec = time_t(target_ns / 1000000000ull);
                    ts.tv_nsec = long(target_ns % 1000000000ull);
                    while (clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &ts, nullptr) == EINTR) {
                    }
                }
            }
        }
        if (kGame.single_core_guest) {
            while (clock::now() + std::chrono::microseconds(50) < target) {
                sched_yield();
            }
        }
        while (clock::now() < target) CpuRelax();
    };
    if (g_vsync_pacing_active.load(std::memory_order_relaxed) && !IsReplayOrAutotestActive()) {
        auto floor_target = last_exit + std::chrono::nanoseconds((period_ns * 3ull) / 4ull);
        if (now < floor_target) sleep_until(floor_target);
        last_exit = clock::now();
        next = last_exit;
        frac_rem = 0;
        kernel::NotifyGuestFrameProgress();
        if (perf::Enabled()) {
            perf::RecordPace(std::chrono::duration<double, std::milli>(last_exit - pace_t0).count());
        }
        return;
    }
    next += period;
    if (next < now - period / 4) next = now;
    if (next > now) sleep_until(next);
    last_exit = clock::now();
    kernel::NotifyGuestFrameProgress();
    if (perf::Enabled()) {
        perf::RecordPace(std::chrono::duration<double, std::milli>(last_exit - pace_t0).count());
    }
}

}  // namespace app

int main(int argc, char** argv) {
#ifdef __ANDROID__
    app::g_android_args.clear();
    for (int i = 0; i < argc; i++) app::g_android_args.emplace_back(argv[i] ? argv[i] : "");
    // --appdir=<app files dir> comes from the Java activity; the directory holds logs, settings and hdd.
    for (const std::string& a : app::g_android_args) {
        if (a.rfind("--appdir=", 0) == 0) {
            app::g_android_data_dir = a.substr(9);
            std::error_code ec;
            std::filesystem::create_directories(app::g_android_data_dir, ec);
        }
    }
#endif
    app::g_main_tid = pthread_self();
    app::g_main_tid_valid.store(true, std::memory_order_release);
    app::InstallCrashHandlers();

    const auto& args = app::ProcessArgs();
    bool relaunched = app::HasCliFlag(args, "--relaunched");
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched);

    app::Load();
#ifdef __ANDROID__
    // Stretch all 2D UI / FMVs / HUD across the whole screen (no 4:3 pillarbox bars).
    suffering::ui_aspect::SetTransientCliMode(suffering::ui_aspect::Mode::Stretched16x9);
#endif
    if (int cli_rc = 0; app::HandleEarlyUtilityCli(cli_rc)) return cli_rc;

    SDL_SetHint(SDL_HINT_MOUSE_RELATIVE_SYSTEM_SCALE, "0");
    SDL_SetHint(SDL_HINT_VIDEO_MINIMIZE_ON_FOCUS_LOSS, "0");
#ifdef __ANDROID__
    // Always present the game in landscape on phones/tablets (SDL maps this hint to requestedOrientation).
    SDL_SetHint(SDL_HINT_ORIENTATIONS, "LandscapeLeft LandscapeRight");
#endif
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD | SDL_INIT_AUDIO)) {
        // Headless CI or environments without audio daemon: fall back to video + gamepad
        LOGW("SDL_Init(VIDEO|GAMEPAD|AUDIO) failed (%s); retrying without AUDIO", SDL_GetError());
        if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
            LOGE("SDL_Init(VIDEO|GAMEPAD) failed: %s", SDL_GetError());
            logx::Flush();
            return 1;
        }
    }

    perf::Init();
    if (app::kGame.init) app::kGame.init();
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XBE);
    else app::LogSystem();

    if (app::kGame.launcher && !app::ShouldBypassLauncher()) {
        if (!app::kGame.launcher(nullptr)) {
            perf::Shutdown();
            logx::Flush();
            SDL_Quit();
            return 0;
        }
    }

    app::GameFiles game;
    if (!app::FindGame(game)) {
        perf::Shutdown();
        logx::Flush();
        SDL_Quit();
        return 1;
    }
    if (!app::PrepareGameCode(game)) {
        perf::Shutdown();
        logx::Flush();
        SDL_Quit();
        return 1;
    }

    bool splash = app::OpenSplash(), handover = app::StartHandover();

    std::string title = app::WideToUtf8(app::kGame.title);
    if (app::Instance()) title += " [" + std::to_string(app::Instance()) + "]";
    int init_w = 1280, init_h = 720;
    {
        const app::Settings& s = app::Get();
        SDL_DisplayID did = app::ResolveTargetDisplay();
        SDL_Rect bounds{0, 0, 1280, 720};
        if (did) SDL_GetDisplayBounds(did, &bounds);
        app::Mode out = app::Output();
        if (s.display_mode == app::DisplayMode::Windowed) {
            SDL_Rect usable = bounds;
            if (did) SDL_GetDisplayUsableBounds(did, &usable);
            init_w = std::min(int(out.width ? out.width : 1280), std::max(320, usable.w));
            init_h = std::min(int(out.height ? out.height : 720), std::max(240, usable.h));
        } else {
            init_w = std::max(320, bounds.w);
            init_h = std::max(240, bounds.h);
            if (s.display_mode == app::DisplayMode::Fullscreen && s.width && s.height) {
                const SDL_DisplayMode* desk = did ? SDL_GetDesktopDisplayMode(did) : nullptr;
                if (!desk || int(s.width) != desk->w || int(s.height) != desk->h) {
                    SDL_DisplayMode dm{};
                    if (did && SDL_GetClosestFullscreenDisplayMode(did, int(s.width), int(s.height), 0.0f, true, &dm)) {
                        init_w = std::max(320, dm.w);
                        init_h = std::max(240, dm.h);
                    }
                }
            }
        }
    }
#ifdef __ANDROID__
    // Display bounds may still report the device's portrait size before the activity rotates.
    if (init_w < init_h) std::swap(init_w, init_h);
#endif
    SDL_WindowFlags wflags = SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIDDEN;
#ifndef __ANDROID__
    // Android: stay at logical size so the compositor scales the frame instead of the GPU rendering the whole panel.
    wflags |= SDL_WINDOW_HIGH_PIXEL_DENSITY;
#endif
    if (app::Get().display_mode != app::DisplayMode::Windowed) wflags |= SDL_WINDOW_BORDERLESS;
    app::g_window = SDL_CreateWindow(title.c_str(), init_w, init_h, wflags);
    if (!app::g_window) {
        LOGE("SDL_CreateWindow(VULKAN) failed: %s", SDL_GetError());
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, app::WideToUtf8(app::kGame.short_title).c_str(),
                                 "Failed to create Vulkan game window. Verify Vulkan 1.2 drivers are installed.",
                                 nullptr);
        perf::Shutdown();
        logx::Flush();
        SDL_Quit();
        return 1;
    }
    app::TrySetWindowIcon(app::g_window);

    if (handover) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        SDL_ShowWindow(app::g_window);
        SDL_RaiseWindow(app::g_window);
    } else {
        app::UpdateCachedRefreshHz();
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad |
                      ImGuiConfigFlags_NoMouseCursorChange;
    ImGui_ImplSDL3_InitForVulkan(app::g_window);
    // Keep gamepad polling strictly in core/input.cpp + FeedPadToImGui to prevent duplicate SDL_Gamepad opens.
    ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_Manual, nullptr, 0);

    input::Init();
    if (app::kGame.window) app::kGame.window(app::g_window);

    std::string hdd = app::Instance() > 1 ? "hdd" + std::to_string(app::Instance()) : "hdd";
    app::g_running.store(true, std::memory_order_release);
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (app::ExeDir() / hdd).string())) {
        app::g_running.store(false, std::memory_order_release);
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, app::WideToUtf8(app::kGame.short_title).c_str(),
                                 "The game failed to start, see the log in the logs folder.", app::g_window);
        SDL_DestroyWindow(app::g_window);
        app::g_window = nullptr;
        perf::Shutdown();
        logx::Flush();
        SDL_Quit();
        return 1;
    }

    SDL_Event ev{};
    bool quit = false;
    while (!quit && SDL_WaitEvent(&ev)) {
        do {
            if (ev.type == SDL_EVENT_USER) {
                if (ev.user.code == app::kEvApplyDisplay) {
                    app::ApplyNow();
                    continue;
                }
                if (ev.user.code == app::kEvOpenWindow) {
                    app::DoOpenGameWindow(ev.user.data1 != nullptr);
                    {
                        std::lock_guard<std::mutex> lock(app::g_open_lock);
                        app::g_open_done = true;
                    }
                    app::g_open_cv.notify_all();
                    continue;
                }
            }

            bool is_close = (ev.type == SDL_EVENT_QUIT) ||
                            (ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED &&
                             ev.window.windowID == SDL_GetWindowID(app::g_window));

            // Feed ImGui on the main thread under UiLock(), skipping pointer/key events while relative mouse capture is active.
            bool is_window_ev = (ev.type >= SDL_EVENT_WINDOW_FIRST && ev.type <= SDL_EVENT_WINDOW_LAST);
            bool rel_mouse = app::g_window && SDL_GetWindowRelativeMouseMode(app::g_window);
            if (!rel_mouse || is_window_ev) {
                SDL_Event scaled_ev = ev;
                if (app::g_window && (scaled_ev.type == SDL_EVENT_MOUSE_MOTION ||
                                      scaled_ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN ||
                                      scaled_ev.type == SDL_EVENT_MOUSE_BUTTON_UP)) {
                    int lw = 0, lh = 0, pw = 0, ph = 0;
                    SDL_GetWindowSize(app::g_window, &lw, &lh);
                    SDL_GetWindowSizeInPixels(app::g_window, &pw, &ph);
                    if (lw > 0 && lh > 0 && pw > 0 && ph > 0 && (lw != pw || lh != ph)) {
                        float sx = float(pw) / float(lw);
                        float sy = float(ph) / float(lh);
                        if (scaled_ev.type == SDL_EVENT_MOUSE_MOTION) {
                            scaled_ev.motion.x *= sx;
                            scaled_ev.motion.y *= sy;
                        } else {
                            scaled_ev.button.x *= sx;
                            scaled_ev.button.y *= sy;
                        }
                    }
                }
                std::lock_guard<std::recursive_mutex> lock(app::UiLock());
                if (ImGui::GetCurrentContext()) {
                    ImGui_ImplSDL3_ProcessEvent(&scaled_ev);
                }
            }

            uintptr_t wp = (ev.type == SDL_EVENT_USER) ? static_cast<uintptr_t>(ev.user.code) : 0;
            intptr_t result = 0;
            bool handled = app::kGame.message &&
                           app::kGame.message(app::g_window, ev.type, wp, reinterpret_cast<intptr_t>(&ev), &result);

            if (is_close) {
                quit = true;
                break;
            }
            if (handled) continue;

            if (ev.type >= SDL_EVENT_DISPLAY_FIRST && ev.type <= SDL_EVENT_DISPLAY_LAST) {
                app::UpdateCachedRefreshHz();
            } else if (app::g_refresh_dirty.load(std::memory_order_acquire)) {
                app::UpdateCachedRefreshHz();
            }
            switch (ev.type) {
                case SDL_EVENT_KEY_DOWN:
                    if (ev.key.key == SDLK_F3 && !ev.key.repeat) app::DumpThreads();
                    break;
                case SDL_EVENT_WINDOW_FOCUS_LOST:
                    audio::SetFocusMuted(app::Get().mute_unfocused);
                    break;
                case SDL_EVENT_WINDOW_FOCUS_GAINED:
                    audio::SetFocusMuted(false);
                    break;
                case SDL_EVENT_WINDOW_MOVED:
                case SDL_EVENT_WINDOW_RESIZED:
                case SDL_EVENT_WINDOW_DISPLAY_CHANGED:
                case SDL_EVENT_WINDOW_PIXEL_SIZE_CHANGED:
                    app::UpdateCachedRefreshHz();
                    break;
                default:
                    break;
            }
        } while (!quit && SDL_PollEvent(&ev));
    }

    app::g_running.store(false, std::memory_order_release);
    d3d::FlushCaches();
    perf::Shutdown();
    logx::Flush();
    if (app::g_window) {
        SDL_SetWindowRelativeMouseMode(app::g_window, false);
        SDL_DestroyWindow(app::g_window);
        app::g_window = nullptr;
    }
    kernel::Shutdown(0);
}

#endif  // !_WIN32
