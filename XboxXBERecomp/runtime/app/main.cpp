// the host: window, message loop, crash dumps; the game is described by app::kGame
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dbghelp.h>
#include <immintrin.h>
#include <objbase.h>
#include <timeapi.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cwchar>
#include <cwctype>
#include <string>
#include <thread>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "audio/audio.h"
#include "core/input.h"
#include "core/log.h"
#include "core/perf.h"
#include "gpu/backend.h"
#include "image_symbols.h"
#include "kernel/kernel.h"
#include "xdk/d3d8.h"

extern IMGUI_IMPL_API LRESULT ImGui_ImplWin32_WndProcHandler(HWND, UINT, WPARAM, LPARAM);

namespace app {

namespace {

HWND g_hwnd = nullptr;
constexpr UINT kApplyDisplay = WM_APP + 1, kOpenWindow = WM_APP + 2;
bool g_mode_changed = false;
wchar_t g_changed_device[CCHDEVICENAME] = {};
bool g_apply_posted = false;  // a display apply is waiting in the queue or running

std::vector<std::wstring> SplitArgs(const wchar_t* cmd) {
    std::vector<std::wstring> args;
    if (!cmd) return args;
    const wchar_t* p = cmd;
    while (*p) {
        while (*p && std::iswspace(*p)) ++p;
        if (!*p) break;
        std::wstring a;
        bool q = false;
        while (*p && (q || !std::iswspace(*p))) {
            if (*p == L'"') q = !q;
            else a.push_back(*p);
            ++p;
        }
        args.push_back(std::move(a));
    }
    return args;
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
                    out.push_back(char(c));
                }
        }
    }
    return out;
}

void WriteStdoutLine(const std::string& line) {
    HANDLE h = GetStdHandle(STD_OUTPUT_HANDLE);
    if (h && h != INVALID_HANDLE_VALUE) {
        std::string s = line + "\n";
        DWORD written = 0;
        WriteFile(h, s.data(), DWORD(s.size()), &written, nullptr);
    }
}

bool HandleEarlyUtilityCli(int& exit_code) {
    auto args = SplitArgs(GetCommandLineW());
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == L"--validate-iso" || args[i].rfind(L"--validate-iso=", 0) == 0) {
            std::wstring path_w;
            if (args[i] == L"--validate-iso" && i + 1 < args.size()) path_w = args[i + 1];
            else if (args[i].size() > 15) path_w = args[i].substr(15);
            DiscValidation v;
            bool ok = ValidateDiscImage(std::filesystem::path(path_w), v);
            char buf[256];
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
        if (args[i] == L"--create-shortcut" || args[i].rfind(L"--create-shortcut=", 0) == 0) {
            std::filesystem::path dir;
            if (args[i] == L"--create-shortcut" && i + 1 < args.size() && !args[i + 1].empty() && args[i + 1][0] != L'-')
                dir = std::filesystem::path(args[i + 1]);
            else if (args[i].size() > 18)
                dir = std::filesystem::path(args[i].substr(18));
            std::filesystem::path out_lnk;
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

// crash dump in CrashDumps beside the exe
LONG WINAPI WriteCrashDump(EXCEPTION_POINTERS* e) {
    // the dump holds no guest memory: the guest registers and return addresses go to the log
    if (kernel::Thread* t = kernel::Current(); e && t && t->ctx) {
        auto* r = e->ExceptionRecord;
        LOGE("exception %08lX at %p on guest thread %X", r->ExceptionCode, r->ExceptionAddress, t->id);
        if (r->ExceptionCode == EXCEPTION_ACCESS_VIOLATION && r->NumberParameters >= 2) {
            uint64_t va = r->ExceptionInformation[1], g = uint64_t(reinterpret_cast<uintptr_t>(kernel::g_base));
            LOGE("  %s %llX, guest %08llX", r->ExceptionInformation[0] ? "write" : "read", (unsigned long long)va,
                 (unsigned long long)(va - g));
        }
        kernel::LogGuestStack(*t->ctx, 256);
    }
    auto dir = ExeDir() / "CrashDumps";
    CreateDirectoryW(dir.c_str(), nullptr);
    SYSTEMTIME t;
    GetLocalTime(&t);
    wchar_t name[64];
    swprintf(name, 64, L"%ls.%04u.%02u.%02u_%02u.%02u.%02u.dmp", kGame.name, t.wYear, t.wMonth, t.wDay, t.wHour, t.wMinute,
             t.wSecond);
    HANDLE f = CreateFileW((dir / name).c_str(), GENERIC_WRITE, 0, nullptr, CREATE_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (f == INVALID_HANDLE_VALUE) return EXCEPTION_CONTINUE_SEARCH;
    MINIDUMP_EXCEPTION_INFORMATION info{GetCurrentThreadId(), e, FALSE};
    MiniDumpWriteDump(GetCurrentProcess(), GetCurrentProcessId(), f,
                      MINIDUMP_TYPE(MiniDumpWithDataSegs | MiniDumpWithHandleData | MiniDumpWithThreadInfo |
                                    MiniDumpWithUnloadedModules | MiniDumpWithIndirectlyReferencedMemory),
                      e ? &info : nullptr, nullptr, nullptr);
    CloseHandle(f);
    logx::Flush();
    return EXCEPTION_CONTINUE_SEARCH;
}

void DumpThreads() {
    gpu::g_capture = true;
    for (auto& t : kernel::Threads())
        if (t->ctx) {
            LOGI("thread %X", t->id);
            kernel::LogGuestStack(*t->ctx, 32);
        }
}

void RestoreDisplayMode() {
    if (!g_mode_changed) return;
    ChangeDisplaySettingsExW(g_changed_device[0] ? g_changed_device : nullptr, nullptr, nullptr, 0, nullptr);
    g_mode_changed = false;
    g_changed_device[0] = L'\0';
}

UINT WindowDpi(HWND hwnd, HMONITOR mon) {
    if (hwnd) {
        using GetDpiForWindowFn = UINT(WINAPI*)(HWND);
        static auto fn = reinterpret_cast<GetDpiForWindowFn>(
            GetProcAddress(GetModuleHandleW(L"user32.dll"), "GetDpiForWindow"));
        if (fn) {
            UINT d = fn(hwnd);
            if (d >= 72) return d;
        }
    }
    if (mon) {
        HMODULE shcore = LoadLibraryW(L"shcore.dll");
        if (shcore) {
            using GetDpiForMonitorFn = HRESULT(WINAPI*)(HMONITOR, int, UINT*, UINT*);
            auto fn = reinterpret_cast<GetDpiForMonitorFn>(GetProcAddress(shcore, "GetDpiForMonitor"));
            UINT x = 96, y = 96;
            bool ok = fn && SUCCEEDED(fn(mon, 0, &x, &y)) && x >= 72;
            FreeLibrary(shcore);
            if (ok) return x;
        }
    }
    return 96;
}

void AdjustRectDpi(RECT* r, DWORD style, UINT dpi) {
    using AdjustWindowRectExForDpiFn = BOOL(WINAPI*)(LPRECT, DWORD, BOOL, DWORD, UINT);
    static auto fn = reinterpret_cast<AdjustWindowRectExForDpiFn>(
        GetProcAddress(GetModuleHandleW(L"user32.dll"), "AdjustWindowRectExForDpi"));
    if (fn && fn(r, style, FALSE, 0, dpi)) return;
    AdjustWindowRect(r, style, FALSE);
}

void EnableDpiAwareness() {
    using SetDpiCtxFn = BOOL(WINAPI*)(DPI_AWARENESS_CONTEXT);
    if (HMODULE u32 = GetModuleHandleW(L"user32.dll")) {
        if (auto fn = reinterpret_cast<SetDpiCtxFn>(GetProcAddress(u32, "SetProcessDpiAwarenessContext"))) {
            if (fn(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2)) return;
        }
    }
    SetProcessDPIAware();
}

// window thread only
void ApplyNow() {
    InvalidateRefreshCache();
    const Settings& s = Get();
    RestoreDisplayMode();
    HMONITOR mon = static_cast<HMONITOR>(TargetMonitor());
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    GetMonitorInfoW(mon, &mi);
    Mode out = Output();
    LONG_PTR visible = IsWindowVisible(g_hwnd) ? WS_VISIBLE : 0;  // a window held back for a splash or handover stays so
    DEVMODEW desktop{};
    desktop.dmSize = sizeof(desktop);
    if (!EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &desktop))
        EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &desktop);
    // the desktop's own size is no mode change: switching to it anyway blanks the screen for nothing
    if (s.display_mode == DisplayMode::Fullscreen && s.width && s.height &&
        (s.width != desktop.dmPelsWidth || s.height != desktop.dmPelsHeight)) {
        DEVMODEW dm{};
        dm.dmSize = sizeof(dm);
        dm.dmPelsWidth = s.width;
        dm.dmPelsHeight = s.height;
        dm.dmFields = DM_PELSWIDTH | DM_PELSHEIGHT;
        g_mode_changed = ChangeDisplaySettingsExW(mi.szDevice, &dm, nullptr, CDS_FULLSCREEN, nullptr) == DISP_CHANGE_SUCCESSFUL;
        if (g_mode_changed) std::wcsncpy(g_changed_device, mi.szDevice, CCHDEVICENAME - 1);
        GetMonitorInfoW(mon, &mi);
    }
    if (s.display_mode == DisplayMode::Windowed) {
        RECT r{0, 0, LONG(out.width), LONG(out.height)};
        AdjustRectDpi(&r, WS_OVERLAPPEDWINDOW, WindowDpi(g_hwnd, mon));
        const RECT& a = mi.rcWork;
        int work_w = std::max<int>(320, a.right - a.left);
        int work_h = std::max<int>(240, a.bottom - a.top);
        int w = std::min<int>(r.right - r.left, work_w);
        int h = std::min<int>(r.bottom - r.top, work_h);
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_OVERLAPPEDWINDOW | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, a.left + (work_w - w) / 2, a.top + (work_h - h) / 2, w, h,
                     SWP_FRAMECHANGED);
    } else {
        const RECT& m = mi.rcMonitor;
        SetWindowLongPtrW(g_hwnd, GWL_STYLE, WS_POPUP | visible);
        SetWindowPos(g_hwnd, HWND_NOTOPMOST, m.left, m.top, m.right - m.left, m.bottom - m.top, SWP_FRAMECHANGED);
    }
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    {
        std::lock_guard lock(UiLock());
        if (ImGui::GetCurrentContext() && ImGui_ImplWin32_WndProcHandler(hwnd, msg, wp, lp)) return 1;
    }
    if (intptr_t result = 0; kGame.message && kGame.message(hwnd, msg, wp, lp, &result)) return result;
    switch (msg) {
        case WM_DISPLAYCHANGE:
        case WM_MOVE:
        case WM_SIZE:
            InvalidateRefreshCache();
            break;
        case WM_DPICHANGED:
            InvalidateRefreshCache();
            if (Get().display_mode == DisplayMode::Windowed && lp) {
                const RECT* r = reinterpret_cast<const RECT*>(lp);
                SetWindowPos(hwnd, nullptr, r->left, r->top, r->right - r->left, r->bottom - r->top,
                             SWP_NOZORDER | SWP_NOACTIVATE);
            }
            return 0;
        case WM_KEYDOWN:
            if (wp == VK_F3) DumpThreads();
            return 0;
        case WM_ACTIVATE: {
            bool inactive = LOWORD(wp) == WA_INACTIVE;
            audio::SetFocusMuted(inactive && Get().mute_unfocused);
            if (inactive) {
                // a changed display mode steps aside for the desktop, minimized, and comes back on return; not while
                // handing over to the next instance, which runs in the same mode
                if (g_mode_changed && !kernel::g_relaunching) {
                    RestoreDisplayMode();
                    ShowWindow(hwnd, SW_MINIMIZE);
                }
            } else if (Get().display_mode == DisplayMode::Fullscreen && Get().width && Get().height && !g_mode_changed &&
                       IsWindowVisible(hwnd) && !g_apply_posted) {
                // once: restoring the window activates it again from inside the apply, and a second apply switched
                // the mode back and forth, after which presents were not taken for a while (the game stood still
                // until the next alt-tab)
                g_apply_posted = true;
                PostMessageW(hwnd, kApplyDisplay, 0, 0);
            }
            break;
        }
        case kApplyDisplay:
            if (IsIconic(hwnd)) ShowWindow(hwnd, SW_RESTORE);
            ApplyNow();
            g_apply_posted = false;
            return 0;
        case kOpenWindow:
            CloseSplash();
            if (wp) ApplyNow();
            ShowWindow(hwnd, SW_SHOW);
            SetForegroundWindow(hwnd);
            return 0;
        case WM_CLOSE:
            d3d::FlushCaches();
            perf::Shutdown();
            DestroyWindow(hwnd);
            return 0;
        case WM_DESTROY:
            PostQuitMessage(0);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

}  // namespace

std::filesystem::path ExeDir() {
    wchar_t p[MAX_PATH];
    GetModuleFileNameW(nullptr, p, MAX_PATH);
    return std::filesystem::path(p).parent_path();
}

int Instance() {
    static const int n = [] {
        const wchar_t* p = std::wcsstr(GetCommandLineW(), L"--instance");
        return p ? std::max(0, std::min(8, _wtoi(p + 10))) : 0;
    }();
    return n;
}

void* Window() { return g_hwnd; }

std::recursive_mutex& UiLock() {
    static std::recursive_mutex m;
    return m;
}

void ApplyDisplay() { PostMessageW(g_hwnd, kApplyDisplay, 0, 0); }
void OpenGameWindow(bool apply) { SendMessageW(g_hwnd, kOpenWindow, apply, 0); }

namespace {

std::atomic<bool> g_refresh_dirty{true};
std::atomic<bool> g_vsync_pacing_active{false};

struct AutoTimer {
    HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~AutoTimer() {
        if (h) CloseHandle(h);
    }
};

// the game window's monitor's refresh rate, refreshed on display/window events (never polled mid-frame); 0 when unreadable
uint32_t RefreshRate() {
    static std::atomic<uint32_t> rate{0};
    static std::atomic<bool> initialized{false};
    if (g_refresh_dirty.exchange(false, std::memory_order_acq_rel) || !initialized.load(std::memory_order_acquire)) {
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        DEVMODEW mode{};
        mode.dmSize = sizeof(mode);
        uint32_t r = GetMonitorInfoW(static_cast<HMONITOR>(TargetMonitor()), &mi) &&
                             EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &mode) && mode.dmDisplayFrequency > 1
                         ? mode.dmDisplayFrequency
                         : 0;
        rate.store(r, std::memory_order_release);
        initialized.store(true, std::memory_order_release);
        return r;
    }
    return rate.load(std::memory_order_acquire);
}

bool HasCliFlag(const std::vector<std::wstring>& args, const wchar_t* flag) {
    size_t n = std::wcslen(flag);
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == flag) return true;
        if (args[i].size() > n + 1 && args[i].compare(0, n, flag) == 0 && args[i][n] == L'=') return true;
    }
    return false;
}

bool EnvTruthy(const wchar_t* name) {
    const wchar_t* v = _wgetenv(name);
    return v && *v && std::wcscmp(v, L"0") != 0;
}

bool ShouldBypassLauncher() {
    auto args = SplitArgs(GetCommandLineW());
    // Explicit force-show flags always open the Pre-Game Launcher
    if (HasCliFlag(args, L"--launcher") || HasCliFlag(args, L"--capture-launcher-bmp") || EnvTruthy(L"XBE_SHOW_LAUNCHER"))
        return false;
    // Automated/headless/direct-launch flags always bypass the Pre-Game Launcher
    if (HasCliFlag(args, L"--validate-iso") || HasCliFlag(args, L"--create-shortcut") ||
        HasCliFlag(args, L"--relaunched") || HasCliFlag(args, L"--no-launcher") || EnvTruthy(L"XBE_NO_LAUNCHER") ||
        HasCliFlag(args, L"--replay-input") || EnvTruthy(L"XBE_INPUT_REPLAY") ||
        HasCliFlag(args, L"--record-input") || EnvTruthy(L"XBE_INPUT_RECORD") ||
        EnvTruthy(L"SUFFERING_AUTOTEST") || HasCliFlag(args, L"--auto-start") || EnvTruthy(L"XBE_AUTO_START") ||
        HasCliFlag(args, L"--non-interactive") || HasCliFlag(args, L"--open-settings") ||
        EnvTruthy(L"XBE_OPEN_SETTINGS") || HasCliFlag(args, L"--capture-ui-bmp") || EnvTruthy(L"XBE_CAPTURE_UI_BMP") ||
        HasCliFlag(args, L"--capture-bmp") || HasCliFlag(args, L"--capture-at-gframe") ||
        HasCliFlag(args, L"--capture-after-frames")) {
        return true;
    }
    // Holding Shift or missing a valid configured disc image forces the Launcher open
    if ((GetAsyncKeyState(VK_SHIFT) & 0x8000) != 0) return false;
    if (!HasValidConfiguredGame()) return false;
    return Get().skip_launcher;
}

}  // namespace

bool IsReplayOrAutotestActive() {
    static const bool active = [] {
        auto args = SplitArgs(GetCommandLineW());
        return HasCliFlag(args, L"--replay-input") || EnvTruthy(L"XBE_INPUT_REPLAY") ||
               EnvTruthy(L"SUFFERING_AUTOTEST");
    }();
    return active;
}

uint32_t DisplayRefreshHz() { return RefreshRate(); }
void InvalidateRefreshCache() { g_refresh_dirty.store(true, std::memory_order_release); }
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
    thread_local AutoTimer timer;
    auto sleep_until = [&](clock::time_point target) {
        auto rem = target - clock::now();
        if (rem > std::chrono::microseconds(1700)) {
            if (timer.h) {
                auto sleep_ns =
                    std::chrono::duration_cast<std::chrono::nanoseconds>(rem - std::chrono::microseconds(1500)).count();
                if (sleep_ns > 0) {
                    LARGE_INTEGER due{};
                    due.QuadPart = -(sleep_ns / 100);
                    if (due.QuadPart < 0 && SetWaitableTimerEx(timer.h, &due, 0, nullptr, nullptr, nullptr, 0)) {
                        WaitForSingleObject(timer.h, INFINITE);
                    }
                }
            } else {
                while (clock::now() + std::chrono::milliseconds(2) < target) Sleep(1);
            }
        }
        while (clock::now() < target) _mm_pause();
    };
    // When hardware VSync is actively blocking on an exact refresh multiple (and replay is not active),
    // let VBlank own frame cadence without double-sleeping into beat drops; keep only a 75% anti-runaway floor.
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
    // Bounded catch-up: any hitch > 1/4 frame resets phase cleanly instead of firing a short whip-saw catch-up frame
    if (next < now - period / 4) next = now;
    if (next > now) sleep_until(next);
    last_exit = clock::now();
    kernel::NotifyGuestFrameProgress();
    if (perf::Enabled()) {
        perf::RecordPace(std::chrono::duration<double, std::milli>(last_exit - pace_t0).count());
    }
}

}  // namespace app

int WINAPI wWinMain(HINSTANCE inst, HINSTANCE, PWSTR, int) {
    SetUnhandledExceptionFilter(app::WriteCrashDump);
    std::signal(SIGABRT, [](int) { app::WriteCrashDump(nullptr); });
    timeBeginPeriod(1);
    app::EnableDpiAwareness();
    CoInitializeEx(nullptr, COINIT_APARTMENTTHREADED | COINIT_DISABLE_OLE1DDE);
    // one log a session: a relaunch into another image carries on its predecessor's
    bool relaunched = std::wcsstr(GetCommandLineW(), L"--relaunched") != nullptr;
    std::string log = app::kGame.log;
    if (app::Instance() > 1) log += "-" + std::to_string(app::Instance());
    logx::Init((app::ExeDir() / "logs").string(), log, relaunched);
    app::Load();
    if (int cli_rc = 0; app::HandleEarlyUtilityCli(cli_rc)) return cli_rc;
    perf::Init();
    if (app::kGame.init) app::kGame.init();
    if (relaunched && !logx::kVerbose) LOGR("Relaunched: %s", IMAGE_XBE);
    else app::LogSystem();

    if (app::kGame.launcher && !app::ShouldBypassLauncher()) {
        if (!app::kGame.launcher(inst)) {
            perf::Shutdown();
            logx::Flush();
            return 0;
        }
    }

    app::GameFiles game;
    if (!app::FindGame(game)) return 1;
    if (!app::PrepareGameCode(game)) return 1;

    bool splash = app::OpenSplash(), handover = app::StartHandover();

    WNDCLASSEXW wc{sizeof(wc)};
    wc.style = CS_HREDRAW | CS_VREDRAW;
    wc.lpfnWndProc = app::WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursorW(nullptr, IDC_ARROW);
    wc.hbrBackground = static_cast<HBRUSH>(GetStockObject(BLACK_BRUSH));
    wc.lpszClassName = app::kGame.name;
    RegisterClassExW(&wc);
    app::g_hwnd = CreateWindowExW(0, wc.lpszClassName, app::kGame.title, WS_POPUP, 0, 0, 1280, 720,
                                  nullptr, nullptr, inst, nullptr);
    // behind a splash the window stays hidden until the game's first frame; handed over, it is set up hidden
    if (handover) {
        app::ApplyNow();
    } else if (!splash) {
        app::ApplyNow();
        ShowWindow(app::g_hwnd, SW_SHOW);
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad |
                      ImGuiConfigFlags_NoMouseCursorChange;
    ImGui_ImplWin32_Init(app::g_hwnd);

    input::Init();
    if (app::kGame.window) app::kGame.window(app::g_hwnd);
    std::wstring hdd = app::Instance() > 1 ? L"hdd" + std::to_wstring(app::Instance()) : L"hdd";
    if (app::Instance())
        SetWindowTextW(app::g_hwnd, (std::wstring(app::kGame.title) + L" [" + std::to_wstring(app::Instance()) + L"]").c_str());
    if (!kernel::Boot(std::move(game.xbe), IMAGE_XBE, game.dir.string(), (app::ExeDir() / hdd).string())) {
        MessageBoxW(app::g_hwnd, L"The game failed to start, see the log in the logs folder.", app::kGame.short_title,
                    MB_ICONERROR);
        return 1;
    }

    MSG msg;
    while (GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    app::RestoreDisplayMode();
    d3d::FlushCaches();
    perf::Shutdown();
    logx::Flush();
    kernel::Shutdown(0);
}
