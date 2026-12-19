// The game in assets: its files, or a disc image (.iso / .xiso.iso) with this executable's xbe on it.
// Supports native file picking, deep read-only XISO/XBE validation, relocation, and desktop shortcut generation.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <knownfolders.h>
#include <shlobj.h>
#include <shobjidl.h>
#include <wrl/client.h>
#else
#include <SDL3/SDL.h>
#include <atomic>
#include <cctype>
#include <fcntl.h>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cwctype>
#include <fstream>
#include <string_view>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"
#include "kernel/crypto.h"
#include "kernel/disc.h"
#include "xbe/xbe.h"

extern const char kImageSha1[];  // the xbe recompiled into this executable, written by CMake

namespace app {

namespace {

namespace fs = std::filesystem;
#ifdef _WIN32
using Microsoft::WRL::ComPtr;
#endif

// assets beside the exe or in any folder above it (the build output)
fs::path FindAssets() {
    auto dir = ExeDir();
    std::error_code ec;
    for (int i = 0; i < 6; i++) {
        if (fs::is_directory(dir / "assets", ec)) return dir / "assets";
        if (!dir.has_parent_path() || dir.parent_path() == dir) break;
        dir = dir.parent_path();
    }
    return {};
}

// the xbe this executable was recompiled from, or another release of it with its own config
bool Runs(const std::string& sha) {
    if (sha == kImageSha1) return true;
    for (auto& [xbe, release] : kGame.releases)
        if (std::string_view(xbe) == IMAGE_XBE && sha == release) return true;
    return false;
}

bool ReadHostFile(const fs::path& path, std::vector<uint8_t>& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    out.assign(std::istreambuf_iterator<char>(f), {});
    return true;
}

std::string LowerAsciiStr(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

fs::path FindCaseInsensitiveFile(const fs::path& dir, const char* want_name) {
    std::error_code ec;
    fs::path exact = dir / want_name;
    if (fs::is_regular_file(exact, ec)) return exact;
    std::string want = LowerAsciiStr(want_name);
    for (auto& e : fs::directory_iterator(dir, ec)) {
        if (e.is_regular_file(ec) && LowerAsciiStr(e.path().filename().string()) == want) return e.path();
    }
    return {};
}

#ifdef _WIN32
std::wstring StripQuotes(std::wstring s) {
    while (!s.empty() && std::iswspace(s.front())) s.erase(s.begin());
    while (!s.empty() && std::iswspace(s.back())) s.pop_back();
    if (s.size() >= 2 && s.front() == L'"' && s.back() == L'"') s = s.substr(1, s.size() - 2);
    return s;
}

std::wstring Utf8ToWide(const std::string& s) {
    if (s.empty()) return {};
    int n = MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), nullptr, 0);
    if (n <= 0) return {};
    std::wstring w(size_t(n), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, s.data(), int(s.size()), w.data(), n);
    return w;
}

std::string WideToUtf8(const std::wstring& w) {
    if (w.empty()) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), nullptr, 0, nullptr, nullptr);
    if (n <= 0) return {};
    std::string s(size_t(n), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w.data(), int(w.size()), s.data(), n, nullptr, nullptr);
    return s;
}

std::vector<std::wstring> SplitCommandLine(const wchar_t* cmd) {
    std::vector<std::wstring> args;
    if (!cmd) return args;
    const wchar_t* p = cmd;
    while (*p) {
        while (*p && std::iswspace(*p)) ++p;
        if (!*p) break;
        std::wstring arg;
        bool in_quotes = false;
        while (*p && (in_quotes || !std::iswspace(*p))) {
            if (*p == L'"') in_quotes = !in_quotes;
            else arg.push_back(*p);
            ++p;
        }
        args.push_back(std::move(arg));
    }
    return args;
}

bool IsNonInteractive() {
    const wchar_t* cmd = GetCommandLineW();
    if (cmd && (std::wcsstr(cmd, L"--replay-input") || std::wcsstr(cmd, L"--auto-start") ||
                std::wcsstr(cmd, L"--non-interactive")))
        return true;
    if (const wchar_t* v = _wgetenv(L"XBE_INPUT_REPLAY"); v && *v) return true;
    if (const wchar_t* v = _wgetenv(L"SUFFERING_AUTOTEST"); v && *v) return true;
    if (const wchar_t* v = _wgetenv(L"XBE_AUTO_START"); v && *v && _wtoi(v) != 0) return true;
    return false;
}

// Explicit CLI / env disc image override (--iso <path>, --iso=<path>, or XBE_ISO_PATH).
fs::path CliOrEnvIso() {
    std::vector<std::wstring> args = SplitCommandLine(GetCommandLineW());
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == L"--iso" && i + 1 < args.size()) {
            std::wstring v = StripQuotes(args[i + 1]);
            if (!v.empty()) return fs::path(v);
        } else if (args[i].rfind(L"--iso=", 0) == 0) {
            std::wstring v = StripQuotes(args[i].substr(6));
            if (!v.empty()) return fs::path(v);
        }
    }
    if (const wchar_t* env = _wgetenv(L"XBE_ISO_PATH")) {
        std::wstring v = StripQuotes(env);
        if (!v.empty()) return fs::path(v);
    }
    return {};
}

fs::path ConfiguredSettingsIso() {
    if (Get().iso_path.empty()) return {};
    std::wstring v = StripQuotes(Utf8ToWide(Get().iso_path));
    if (v.empty()) return {};
    fs::path p(v);
    if (p.is_relative()) p = (ExeDir() / p).lexically_normal();
    return p;
}
#else
std::string StripQuotesA(std::string s) {
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
    while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') s = s.substr(1, s.size() - 2);
    return s;
}

std::string WideToUtf8(const std::wstring& w) {
    std::string out;
    out.reserve(w.size());
    for (wchar_t wc : w) {
        uint32_t cp = uint32_t(wc);
        if (cp < 0x80) {
            out.push_back(char(cp));
        } else if (cp < 0x800) {
            out.push_back(char(0xC0 | (cp >> 6)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(char(0xE0 | (cp >> 12)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(char(0xF0 | (cp >> 18)));
            out.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(char(0x80 | (cp & 0x3F)));
        }
    }
    return out;
}

std::vector<std::string> ReadCmdlineArgs() {
#ifdef __ANDROID__
    // Android: the arguments come from SDLActivity.getArguments() via SDL_main, not /proc/self/cmdline.
    return app::HostArgs();
#endif
    std::vector<std::string> args;
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    if (!f) return args;
    std::string raw((std::istreambuf_iterator<char>(f)), {});
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t nul = raw.find('\0', pos);
        if (nul == std::string::npos) nul = raw.size();
        args.push_back(raw.substr(pos, nul - pos));
        pos = nul + 1;
    }
    return args;
}

bool IsNonInteractive() {
    for (const std::string& a : ReadCmdlineArgs()) {
        if (a == "--replay-input" || a.rfind("--replay-input=", 0) == 0 || a == "--auto-start" ||
            a == "--non-interactive")
            return true;
    }
    if (const char* v = std::getenv("XBE_INPUT_REPLAY"); v && *v) return true;
    if (const char* v = std::getenv("SUFFERING_AUTOTEST"); v && *v) return true;
    if (const char* v = std::getenv("XBE_AUTO_START"); v && *v && std::atoi(v) != 0) return true;
    return false;
}

fs::path CliOrEnvIso() {
    auto args = ReadCmdlineArgs();
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--iso" && i + 1 < args.size()) {
            std::string v = StripQuotesA(args[i + 1]);
            if (!v.empty()) return fs::path(v);
        } else if (args[i].rfind("--iso=", 0) == 0) {
            std::string v = StripQuotesA(args[i].substr(6));
            if (!v.empty()) return fs::path(v);
        }
    }
    if (const char* env = std::getenv("XBE_ISO_PATH")) {
        std::string v = StripQuotesA(env);
        if (!v.empty()) return fs::path(v);
    }
    return {};
}

fs::path ConfiguredSettingsIso() {
    if (Get().iso_path.empty()) return {};
    std::string v = StripQuotesA(Get().iso_path);
    if (v.empty()) return {};
    fs::path p(v);
    if (p.is_relative()) p = (ExeDir() / p).lexically_normal();
    return p;
}
#endif

std::string ExtractTitleName(const xbe::Image& img) {
    if (img.cert < img.base) return {};
    size_t off = size_t(img.cert - img.base) + 0x0C;
    if (off + 80 > img.file.size()) return {};
    std::wstring w;
    for (size_t i = 0; i < 40; ++i) {
        uint16_t ch = 0;
        std::memcpy(&ch, img.file.data() + off + i * 2, 2);
        if (ch == 0) break;
        if (ch >= 0x20 && ch != 0x7F) w.push_back(wchar_t(ch));
    }
    return WideToUtf8(w);
}

bool ValidateAndLoadDisc(const fs::path& path, DiscValidation& out, std::unique_ptr<kernel::Disc>* out_disc,
                         std::vector<uint8_t>* out_xbe) {
    out = DiscValidation{};
    std::error_code ec;
    if (path.empty() || !fs::exists(path, ec)) {
        out.code = "ERR_NOT_FOUND";
        out.error = "Disc image file does not exist: " + path.string();
        return false;
    }
    if (fs::is_directory(path, ec)) {
        out.code = "ERR_IS_DIRECTORY";
        out.error = "Selected path is a folder, not an Xbox disc image (.xiso.iso / .iso).";
        return false;
    }
    uint8_t hdr[8] = {};
#ifdef _WIN32
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        out.code = "ERR_OPEN_FAILED";
        out.error = "Cannot read disc image (file is locked or permission denied).";
        return false;
    }
    DWORD got = 0;
    BOOL read_ok = ReadFile(h, hdr, sizeof(hdr), &got, nullptr);
    CloseHandle(h);
    if (!read_ok || got < 6) {
        out.code = "ERR_OPEN_FAILED";
        out.error = "Disc image is empty or unreadable.";
        return false;
    }
#else
    int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        out.code = "ERR_OPEN_FAILED";
        out.error = "Cannot read disc image (permission denied or unreadable).";
        return false;
    }
    ssize_t got = ::read(fd, hdr, sizeof(hdr));
    ::close(fd);
    if (got < 6) {
        out.code = "ERR_OPEN_FAILED";
        out.error = "Disc image is empty or unreadable.";
        return false;
    }
#endif
    // Detect compressed archives before XDVDFS scan so the user gets immediate extraction guidance
    const uint8_t k7z[6] = {0x37, 0x7A, 0xBC, 0xAF, 0x27, 0x1C};
    const uint8_t kZip[4] = {0x50, 0x4B, 0x03, 0x04};
    const uint8_t kRar[4] = {0x52, 0x61, 0x72, 0x21};
    const uint8_t kGz[2] = {0x1F, 0x8B};
    if (std::memcmp(hdr, k7z, 6) == 0 || std::memcmp(hdr, kZip, 4) == 0 || std::memcmp(hdr, kRar, 4) == 0 ||
        std::memcmp(hdr, kGz, 2) == 0) {
        out.code = "ERR_COMPRESSED_ARCHIVE";
        out.error = "Selected file is a compressed archive (.7z/.zip/.rar/.gz). Extract the .xiso.iso or .iso file first, then select the extracted disc image.";
        return false;
    }

    auto disc = std::make_unique<kernel::Disc>();
    std::string disc_err;
    if (!disc->Open(path, disc_err)) {
        out.code = "ERR_NOT_XISO";
        out.error = "Not a valid Original Xbox XISO / DVD image (missing MICROSOFT*XBOX*MEDIA header): " + disc_err;
        return false;
    }

    std::vector<uint8_t> xbe_bytes;
    if (!disc->Load(IMAGE_XBE, xbe_bytes)) {
        out.code = "ERR_NO_DEFAULT_XBE";
        out.error = std::string("Xbox disc image does not contain ") + IMAGE_XBE + ".";
        return false;
    }

    out.sha1 = Sha1(xbe_bytes);
    xbe::Image img;
    std::string parse_err;
    if (!img.Parse(xbe_bytes, parse_err)) {
        out.code = "ERR_INVALID_XBE";
        out.error = std::string("Found ") + IMAGE_XBE + ", but it is not a valid Xbox executable: " + parse_err;
        return false;
    }
    out.title_id = img.title_id;
    out.title_name = ExtractTitleName(img);
    for (const auto& lib : img.libraries)
        if (lib.build > out.xdk_build) out.xdk_build = lib.build;

    if (kGame.expected_title_id != 0 && out.title_id != kGame.expected_title_id) {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "Wrong Xbox game: \"%s\" (Title ID 0x%08X). Expected %s (Title ID 0x%08X).",
                      out.title_name.empty() ? "Unknown Title" : out.title_name.c_str(), out.title_id,
                      WideToUtf8(kGame.title).c_str(), kGame.expected_title_id);
        out.code = "ERR_WRONG_GAME";
        out.error = buf;
        return false;
    }

    if (!Runs(out.sha1)) {
        char buf[384];
        std::snprintf(buf, sizeof(buf),
                      "Unsupported revision of \"%s\" (XDK %u, SHA-1 %s). Supported: USA Retail (extract-xiso or Redump).",
                      out.title_name.empty() ? WideToUtf8(kGame.title).c_str() : out.title_name.c_str(),
                      unsigned(out.xdk_build), out.sha1.c_str());
        out.code = "ERR_UNSUPPORTED_REVISION";
        out.error = buf;
        return false;
    }

    out.valid = true;
    out.code = "OK";
    if (out.sha1 == kImageSha1) out.revision = "USA Retail (extract-xiso 0xEB)";
    else if (out.sha1 == "55c902f622047484bc6c7ea4b1b1d714da2096fc") out.revision = "USA Retail (Redump 0x7D)";
    else out.revision = "Verified Release";

    if (out_disc) *out_disc = std::move(disc);
    if (out_xbe) *out_xbe = std::move(xbe_bytes);
    return true;
}

#ifdef _WIN32
bool PromptAndPickDisc(GameFiles& game, const std::wstring& intro_msg, bool is_warning) {
    CloseSplash();
    if (!intro_msg.empty()) {
        int r = MessageBoxW(nullptr, intro_msg.c_str(), kGame.short_title,
                            (is_warning ? MB_ICONWARNING : MB_ICONINFORMATION) | MB_OKCANCEL);
        if (r != IDOK) return false;
    }
    for (;;) {
        fs::path picked;
        if (!BrowseDiscImage(nullptr, picked)) return false;
        DiscValidation v;
        std::unique_ptr<kernel::Disc> disc;
        std::vector<uint8_t> xbe_bytes;
        if (ValidateAndLoadDisc(picked, v, &disc, &xbe_bytes)) {
            Get().iso_path = WideToUtf8(picked.wstring());
            Save();
            LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, picked.string().c_str(), v.sha1.c_str(),
                 v.revision.c_str());
            game = {fs::path{}, std::move(xbe_bytes)};
            kernel::MountDisc(std::move(disc));
            return true;
        }
        std::wstring msg = L"Invalid disc image selected:\n" + picked.wstring() + L"\n\n" + Utf8ToWide(v.error) +
                           L"\n\nChoose a different file?";
        if (MessageBoxW(nullptr, msg.c_str(), kGame.short_title, MB_ICONERROR | MB_RETRYCANCEL) != IDRETRY)
            return false;
    }
}
#else
bool PromptAndPickDisc(GameFiles& game, const std::string& intro_msg, bool is_warning) {
    CloseSplash();
    std::string short_title = WideToUtf8(kGame.short_title);
    if (!intro_msg.empty()) {
        SDL_ShowSimpleMessageBox(is_warning ? SDL_MESSAGEBOX_WARNING : SDL_MESSAGEBOX_INFORMATION,
                                 short_title.c_str(), intro_msg.c_str(), nullptr);
    }
    for (;;) {
        fs::path picked;
        if (!BrowseDiscImage(nullptr, picked)) return false;
        DiscValidation v;
        std::unique_ptr<kernel::Disc> disc;
        std::vector<uint8_t> xbe_bytes;
        if (ValidateAndLoadDisc(picked, v, &disc, &xbe_bytes)) {
            Get().iso_path = picked.string();
            Save();
            LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, picked.string().c_str(), v.sha1.c_str(),
                 v.revision.c_str());
            game = {fs::path{}, std::move(xbe_bytes)};
            kernel::MountDisc(std::move(disc));
            return true;
        }
        std::string msg = "Invalid disc image selected:\n" + picked.string() + "\n\n" + v.error;
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, short_title.c_str(), msg.c_str(), nullptr);
        return false;
    }
}
#endif

}  // namespace

std::string Sha1(const std::vector<uint8_t>& data) {
    alignas(8) uint8_t ctx[128];
    uint8_t digest[20];
    crypto::ShaInit(ctx);
    crypto::ShaUpdate(ctx, data.data(), data.size());
    crypto::ShaFinal(ctx, digest);
    std::string hex;
    for (uint8_t b : digest) {
        hex += "0123456789abcdef"[b >> 4];
        hex += "0123456789abcdef"[b & 15];
    }
    return hex;
}

bool ValidateDiscImage(const fs::path& path, DiscValidation& out) {
    return ValidateAndLoadDisc(path, out, nullptr, nullptr);
}

bool BrowseDiscImage(void* owner_hwnd, fs::path& picked) {
#ifdef _WIN32
    ComPtr<IFileOpenDialog> dlg;
    HRESULT hr = CoCreateInstance(CLSID_FileOpenDialog, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&dlg));
    if (FAILED(hr) || !dlg) return false;
    DWORD opts = 0;
    if (SUCCEEDED(dlg->GetOptions(&opts))) {
        dlg->SetOptions(opts | FOS_FILEMUSTEXIST | FOS_PATHMUSTEXIST | FOS_FORCEFILESYSTEM | FOS_NOCHANGEDIR);
    }
    const COMDLG_FILTERSPEC filters[] = {
        {L"Xbox Disc Images (*.xiso.iso; *.iso)", L"*.xiso.iso;*.iso"},
        {L"All Files (*.*)", L"*.*"},
    };
    dlg->SetFileTypes(2, filters);
    dlg->SetFileTypeIndex(1);
    std::wstring title = std::wstring(L"Select ") + kGame.title + L" Xbox Disc Image (.xiso.iso / .iso)";
    dlg->SetTitle(title.c_str());

    hr = dlg->Show(static_cast<HWND>(owner_hwnd));
    if (FAILED(hr)) return false;

    ComPtr<IShellItem> item;
    if (FAILED(dlg->GetResult(&item)) || !item) return false;
    PWSTR raw = nullptr;
    if (FAILED(item->GetDisplayName(SIGDN_FILESYSPATH, &raw)) || !raw) return false;
    picked = fs::path(raw);
    CoTaskMemFree(raw);
    return !picked.empty();
#else
    bool temp_video = false;
    if (!SDL_WasInit(SDL_INIT_VIDEO)) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) return false;
        temp_video = true;
    }
    struct DialogState {
        std::atomic<bool> done{false};
        std::mutex lock;
        std::string path;
    } st;
    auto cb = [](void* ud, const char* const* filelist, int /*filter*/) {
        auto* s = static_cast<DialogState*>(ud);
        if (filelist && filelist[0] && filelist[0][0]) {
            std::lock_guard<std::mutex> g(s->lock);
            s->path = filelist[0];
        }
        s->done.store(true, std::memory_order_release);
    };
    const SDL_DialogFileFilter filters[] = {
        {"Xbox Disc Images (*.xiso.iso; *.iso)", "iso"},
        {"All Files", "*"},
    };
    std::string start_dir = ExeDir().string();
    SDL_ShowOpenFileDialog(cb, &st, static_cast<SDL_Window*>(owner_hwnd), filters, 2, start_dir.c_str(), false);
    while (!st.done.load(std::memory_order_acquire)) {
        SDL_PumpEvents();
        SDL_Delay(15);
    }
    if (temp_video) SDL_QuitSubSystem(SDL_INIT_VIDEO);
    std::lock_guard<std::mutex> g(st.lock);
    if (st.path.empty()) return false;
    picked = fs::path(st.path);
    return true;
#endif
}

bool CreateShortcut(const fs::path& target_dir, fs::path& out_lnk, std::string& err) {
#ifdef _WIN32
    fs::path dir = target_dir;
    if (dir.empty()) {
        PWSTR desktop = nullptr;
        HRESULT hr = SHGetKnownFolderPath(FOLDERID_Desktop, 0, nullptr, &desktop);
        if (FAILED(hr) || !desktop) {
            err = "Could not locate Windows Desktop folder.";
            return false;
        }
        dir = fs::path(desktop);
        CoTaskMemFree(desktop);
    }
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (!fs::is_directory(dir, ec)) {
        err = "Target directory could not be created: " + dir.string();
        return false;
    }

    wchar_t exe_buf[MAX_PATH] = {};
    if (!GetModuleFileNameW(nullptr, exe_buf, MAX_PATH)) {
        err = "Could not resolve executable path.";
        return false;
    }
    fs::path exe_path(exe_buf);
    out_lnk = dir / (std::wstring(kGame.title) + L".lnk");

    ComPtr<IShellLinkW> link;
    HRESULT hr = CoCreateInstance(CLSID_ShellLink, nullptr, CLSCTX_INPROC_SERVER, IID_PPV_ARGS(&link));
    if (FAILED(hr) || !link) {
        err = "Could not create ShellLink COM instance.";
        return false;
    }
    link->SetPath(exe_path.c_str());
    link->SetWorkingDirectory(exe_path.parent_path().c_str());
    link->SetIconLocation(exe_path.c_str(), 0);
    link->SetDescription(kGame.title);

    ComPtr<IPersistFile> pf;
    hr = link.As(&pf);
    if (FAILED(hr) || !pf) {
        err = "Could not query IPersistFile on ShellLink.";
        return false;
    }
    hr = pf->Save(out_lnk.c_str(), TRUE);
    if (FAILED(hr)) {
        err = "Failed to save shortcut to " + out_lnk.string();
        return false;
    }
    return true;
#else
    std::error_code ec;
    const char* home = std::getenv("HOME");
    fs::path apps_dir = target_dir;
    if (apps_dir.empty()) {
        if (!home || !*home) {
            err = "HOME environment variable is not set.";
            return false;
        }
        apps_dir = fs::path(home) / ".local" / "share" / "applications";
    }
    fs::create_directories(apps_dir, ec);
    if (!fs::is_directory(apps_dir, ec)) {
        err = "Target directory could not be created: " + apps_dir.string();
        return false;
    }
    fs::path exe_path = fs::read_symlink("/proc/self/exe", ec);
    if (ec || exe_path.empty()) {
        err = "Could not resolve executable path from /proc/self/exe.";
        return false;
    }
    fs::path icon_path = exe_path.parent_path() / "suffering.png";
    std::string title = WideToUtf8(kGame.title);
    out_lnk = apps_dir / "the-suffering-recomp.desktop";
    auto write_desktop = [&](const fs::path& dst) -> bool {
        std::ofstream f(dst, std::ios::binary);
        if (!f) return false;
        f << "[Desktop Entry]\n"
          << "Type=Application\n"
          << "Version=1.0\n"
          << "Name=" << title << "\n"
          << "Comment=" << title << " (Native Linux Recompilation)\n"
          << "Exec=\"" << exe_path.string() << "\"\n"
          << "Path=" << exe_path.parent_path().string() << "\n"
          << "Icon=" << (fs::exists(icon_path, ec) ? icon_path.string() : std::string("applications-games")) << "\n"
          << "Terminal=false\n"
          << "Categories=Game;ActionGame;\n";
        f.close();
        ::chmod(dst.c_str(), 0755);
        return bool(f);
    };
    if (!write_desktop(out_lnk)) {
        err = "Failed to write desktop entry: " + out_lnk.string();
        return false;
    }
    if (target_dir.empty() && home && *home) {
        fs::path desktop_dir = fs::path(home) / "Desktop";
        if (fs::is_directory(desktop_dir, ec)) {
            write_desktop(desktop_dir / (title + ".desktop"));
        }
    }
    return true;
#endif
}

bool FindGame(GameFiles& game) {
    bool non_interactive = IsNonInteractive();

#ifdef __ANDROID__
    // Fixed folder on shared storage: put any .iso into /storage/emulated/0/thesuffering and it is picked up
    // without touching the launcher (also works when the app is started without --iso).
    if (CliOrEnvIso().empty()) {
        std::vector<fs::path> isos;
        std::error_code ec;
        for (const char* root : {"/storage/emulated/0/thesuffering", "/sdcard/thesuffering"}) {
            if (!fs::is_directory(root, ec)) continue;
            for (auto& e : fs::directory_iterator(root, ec)) {
                if (e.is_directory(ec)) {
                    std::error_code ec2;
                    for (auto& sub : fs::directory_iterator(e.path(), ec2)) {
                        std::string ext = LowerAsciiStr(sub.path().extension().string());
                        if ((ext == ".iso" || ext == ".xiso") && sub.is_regular_file(ec2)) isos.push_back(sub.path());
                    }
                } else {
                    std::string ext = LowerAsciiStr(e.path().extension().string());
                    if ((ext == ".iso" || ext == ".xiso") && e.is_regular_file(ec)) isos.push_back(e.path());
                }
            }
            if (!isos.empty()) break;
        }
        std::sort(isos.begin(), isos.end());
        for (const fs::path& iso : isos) {
            DiscValidation v;
            std::unique_ptr<kernel::Disc> disc;
            std::vector<uint8_t> xbe;
            if (ValidateAndLoadDisc(iso, v, &disc, &xbe)) {
                LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, iso.string().c_str(), v.sha1.c_str(),
                     v.revision.c_str());
                game = {fs::path{}, std::move(xbe)};
                kernel::MountDisc(std::move(disc));
                return true;
            }
            LOGW("game: %s skipped: [%s] %s", iso.string().c_str(), v.code.c_str(), v.error.c_str());
        }
    }
#endif

    // Priority 1: Explicit --iso or XBE_ISO_PATH override (non-interactive on error)
    if (fs::path cli_iso = CliOrEnvIso(); !cli_iso.empty()) {
        DiscValidation v;
        std::unique_ptr<kernel::Disc> disc;
        std::vector<uint8_t> xbe_bytes;
        if (ValidateAndLoadDisc(cli_iso, v, &disc, &xbe_bytes)) {
            LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, cli_iso.string().c_str(), v.sha1.c_str(),
                 v.revision.c_str());
            game = {fs::path{}, std::move(xbe_bytes)};
            kernel::MountDisc(std::move(disc));
            return true;
        }
        LOGE("game: %s: [%s] %s", cli_iso.string().c_str(), v.code.c_str(), v.error.c_str());
        if (!non_interactive) {
#ifdef _WIN32
            std::wstring msg = L"Could not open Xbox disc image:\n" + cli_iso.wstring() + L"\n\n" + Utf8ToWide(v.error);
            MessageBoxW(nullptr, msg.c_str(), kGame.short_title, MB_ICONERROR);
#else
            std::string msg = "Could not open Xbox disc image:\n" + cli_iso.string() + "\n\n" + v.error;
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, WideToUtf8(kGame.short_title).c_str(), msg.c_str(), nullptr);
#endif
        }
        return false;
    }

    // Priority 2: Configured iso_path in settings.toml (with friendly relocation flow if moved/missing)
    if (fs::path cfg_iso = ConfiguredSettingsIso(); !cfg_iso.empty()) {
        DiscValidation v;
        std::unique_ptr<kernel::Disc> disc;
        std::vector<uint8_t> xbe_bytes;
        if (ValidateAndLoadDisc(cfg_iso, v, &disc, &xbe_bytes)) {
            LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, cfg_iso.string().c_str(), v.sha1.c_str(),
                 v.revision.c_str());
            game = {fs::path{}, std::move(xbe_bytes)};
            kernel::MountDisc(std::move(disc));
            return true;
        }
        LOGE("game: saved iso_path invalid (%s): [%s] %s", cfg_iso.string().c_str(), v.code.c_str(), v.error.c_str());
        if (non_interactive) return false;
#ifdef _WIN32
        std::wstring msg = L"Your configured disc image could not be loaded:\n" + cfg_iso.wstring() + L"\n\n" +
                           Utf8ToWide(v.error) + L"\n\nClick OK to locate your disc image (.xiso.iso / .iso).";
        return PromptAndPickDisc(game, msg, true);
#else
        std::string msg = "Your configured disc image could not be loaded:\n" + cfg_iso.string() + "\n\n" + v.error +
                          "\n\nSelect your disc image (.xiso.iso / .iso).";
        return PromptAndPickDisc(game, msg, true);
#endif
    }

    // Priority 3: assets/ directory (default.xbe case-insensitive, or *.iso / *.xiso.iso)
    fs::path assets = FindAssets();
    if (!assets.empty()) {
        std::vector<uint8_t> xbe_bytes;
        fs::path xbe_path = FindCaseInsensitiveFile(assets, IMAGE_XBE);
        if (!xbe_path.empty() && ReadHostFile(xbe_path, xbe_bytes)) {
            std::string sha = Sha1(xbe_bytes);
            if (Runs(sha)) {
                LOGR("Game: %s in %s, sha1 %s", xbe_path.filename().string().c_str(), assets.string().c_str(), sha.c_str());
                game = {assets, std::move(xbe_bytes)};
                kernel::MountDisc(nullptr);
                return true;
            }
        }
        std::vector<fs::path> isos;
        std::error_code ec;
        for (auto& e : fs::directory_iterator(assets, ec)) {
            std::string ext = LowerAsciiStr(e.path().extension().string());
            if (ext == ".iso" && e.is_regular_file(ec)) isos.push_back(e.path());
        }
        std::sort(isos.begin(), isos.end());
        for (const fs::path& iso : isos) {
            DiscValidation v;
            std::unique_ptr<kernel::Disc> disc;
            std::vector<uint8_t> xbe;
            if (ValidateAndLoadDisc(iso, v, &disc, &xbe)) {
                LOGR("Game: %s in %s, sha1 %s (%s)", IMAGE_XBE, iso.string().c_str(), v.sha1.c_str(),
                     v.revision.c_str());
                game = {fs::path{}, std::move(xbe)};
                kernel::MountDisc(std::move(disc));
                return true;
            }
            LOGW("game: %s skipped: [%s] %s", iso.string().c_str(), v.code.c_str(), v.error.c_str());
        }
    }

    // Priority 4: First-launch interactive XISO file picker
    if (non_interactive) {
        LOGE("game: no disc image configured in non-interactive mode");
        return false;
    }
#ifdef _WIN32
    std::wstring welcome = std::wstring(L"Welcome to ") + kGame.title +
                           L"!\n\nSelect your Original Xbox disc image (.xiso.iso or .iso) to get started.\n"
                           L"The file is opened strictly read-only and never modified or extracted to disk.\n\n"
                           L"Click OK to browse for your disc image.";
    return PromptAndPickDisc(game, welcome, false);
#else
    std::string welcome = "Welcome to " + WideToUtf8(kGame.title) +
                          "!\n\nSelect your Original Xbox disc image (.xiso.iso or .iso) to get started.\n"
                          "The file is opened strictly read-only and never modified or extracted to disk.";
    return PromptAndPickDisc(game, welcome, false);
#endif
}

bool HasValidConfiguredGame() {
    auto check_iso = [](const fs::path& p) -> bool {
        if (p.empty()) return false;
        DiscValidation v;
        return ValidateAndLoadDisc(p, v, nullptr, nullptr);
    };
    if (fs::path cli = CliOrEnvIso(); !cli.empty()) return check_iso(cli);
    if (fs::path cfg = ConfiguredSettingsIso(); !cfg.empty() && check_iso(cfg)) return true;
    fs::path assets = FindAssets();
    if (!assets.empty()) {
        std::vector<uint8_t> xbe_bytes;
        fs::path xbe_path = FindCaseInsensitiveFile(assets, IMAGE_XBE);
        if (!xbe_path.empty() && ReadHostFile(xbe_path, xbe_bytes) && Runs(Sha1(xbe_bytes))) return true;
        std::error_code ec;
        for (auto& e : fs::directory_iterator(assets, ec)) {
            std::string ext = LowerAsciiStr(e.path().extension().string());
            if (ext == ".iso" && e.is_regular_file(ec) && check_iso(e.path())) return true;
        }
    }
    return false;
}

}  // namespace app
