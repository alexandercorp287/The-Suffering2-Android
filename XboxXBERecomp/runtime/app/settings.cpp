// the settings file beside the exe
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#else
#define VK_NO_PROTOTYPES
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>
#include <cmath>
#include <cstring>
#include <dlfcn.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <cwctype>
#include <fstream>
#include <map>
#include <mutex>
#include <set>
#include <sstream>
#include <tuple>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "audio/audio.h"
#include "core/log.h"

namespace app {

namespace {

const char* kModes[] = {"fullscreen", "borderless", "windowed"};
const char* kPresentModes[] = {"auto", "vsync", "vrr", "mailbox"};
const char* kHwPresets[] = {"custom", "handheld", "1080p", "1440p", "4k"};
const char* kUpscalers[] = {"fsr1", "nis", "cas", "bicubic", "integer", "bilinear", "dlss", "fsr3", "xess"};
const char* kQualities[] = {"native_aa", "ultra_quality", "quality", "balanced", "performance", "ultra_performance", "custom"};
const char* kDlssPresets[] = {"auto", "e", "j", "k"};

bool g_cli_display_mode = false;
DisplayMode g_saved_display_mode = DisplayMode::Borderless;
bool g_cli_width = false;
uint32_t g_saved_width = 0;
bool g_cli_height = false;
uint32_t g_saved_height = 0;
bool g_cli_skip_launcher = false;
bool g_saved_skip_launcher = false;
bool g_cli_fps_cap = false;
uint32_t g_saved_fps_cap = 60;
bool g_cli_vsync = false;
bool g_saved_vsync = true;
bool g_cli_present_mode = false;
PresentMode g_saved_present_mode = PresentMode::Auto;
bool g_cli_gpu_adapter = false;
std::string g_saved_gpu_adapter;
bool g_cli_hw_preset = false;
HardwarePreset g_saved_hw_preset = HardwarePreset::Custom;
bool g_cli_upscaler = false;
UpscalerMode g_saved_upscaler = UpscalerMode::Fsr1;
bool g_cli_quality = false;
UpscaleQuality g_saved_quality = UpscaleQuality::NativeAA;
bool g_cli_render_percent = false;
uint32_t g_saved_render_percent = 100;
bool g_cli_sharpness = false;
uint32_t g_saved_sharpness = 35;
bool g_cli_dlss_preset = false;
DlssPreset g_saved_dlss_preset = DlssPreset::PresetK;
bool g_cli_aspect_correct = false;
bool g_saved_aspect_correct = true;
bool g_cli_aniso = false;
uint32_t g_saved_aniso = 0;

std::atomic<uint32_t> g_guest_core_idx{0};
std::atomic<uint64_t> g_guest_core_mask{0};

std::string LowerAscii(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

template <typename Enum, size_t N>
bool ParseEnum(const std::string& v, const char* const (&names)[N], Enum& out) {
    std::string lv = LowerAscii(v);
    for (size_t i = 0; i < N; ++i) {
        if (lv == names[i]) {
            out = Enum(i);
            return true;
        }
    }
    return false;
}

std::filesystem::path File() { return ExeDir() / kGame.settings; }

#ifdef _WIN32
std::string WideToUtf8(const wchar_t* w) {
    if (!w || !*w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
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
#else
bool IsSteamDeckHost() {
    static const bool deck = [] {
        if (const char* v = std::getenv("SteamDeck"); v && std::strcmp(v, "1") == 0) return true;
        std::ifstream fv("/sys/class/dmi/id/sys_vendor");
        std::ifstream fp("/sys/class/dmi/id/product_name");
        std::string vendor, product;
        if (fv) std::getline(fv, vendor);
        if (fp) std::getline(fp, product);
        if (vendor.rfind("Valve", 0) == 0 &&
            (product.find("Jupiter") != std::string::npos || product.find("Galileo") != std::string::npos))
            return true;
        return false;
    }();
    return deck;
}

std::vector<std::string> ReadLinuxCmdline() {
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
#endif

void ApplyHwPresetCli(Settings& s, HardwarePreset p) {
    s.hardware_preset = p;
    switch (p) {
        case HardwarePreset::HandheldIgpu:
            s.upscaler = UpscalerMode::Fsr1;
            s.upscale_quality = UpscaleQuality::Quality;
            s.upscale_sharpness = 35;
            s.aniso = 4;
            s.present_mode = PresentMode::Auto;
            s.vsync = true;
            break;
        case HardwarePreset::Mainstream1080p:
            s.upscaler = UpscalerMode::Cas;
            s.upscale_quality = UpscaleQuality::NativeAA;
            s.upscale_sharpness = 25;
            s.aniso = 8;
            s.present_mode = PresentMode::Auto;
            s.vsync = true;
            break;
        case HardwarePreset::High1440p:
            s.upscaler = UpscalerMode::Cas;
            s.upscale_quality = UpscaleQuality::NativeAA;
            s.upscale_sharpness = 20;
            s.aniso = 16;
            s.present_mode = PresentMode::Auto;
            s.vsync = true;
            break;
        case HardwarePreset::Ultra4k:
            s.upscaler = UpscalerMode::Fsr1;
            s.upscale_quality = UpscaleQuality::Quality;
            s.upscale_sharpness = 15;
            s.aniso = 16;
            s.present_mode = PresentMode::Auto;
            s.vsync = true;
            break;
        default:
            break;
    }
}

void ApplyCliOverrides(Settings& s) {
    g_saved_display_mode = s.display_mode;
    g_saved_width = s.width;
    g_saved_height = s.height;
    g_saved_skip_launcher = s.skip_launcher;
    g_saved_fps_cap = s.fps_cap;
    g_saved_vsync = s.vsync;
    g_saved_present_mode = s.present_mode;
    g_saved_gpu_adapter = s.gpu_adapter;
    g_saved_hw_preset = s.hardware_preset;
    g_saved_upscaler = s.upscaler;
    g_saved_quality = s.upscale_quality;
    g_saved_render_percent = s.render_percent;
    g_saved_sharpness = s.upscale_sharpness;
    g_saved_dlss_preset = s.dlss_preset;
    g_saved_aspect_correct = s.aspect_correct_render;
    g_saved_aniso = s.aniso;
    g_cli_display_mode = g_cli_width = g_cli_height = g_cli_skip_launcher = false;
    g_cli_fps_cap = g_cli_vsync = g_cli_present_mode = g_cli_gpu_adapter = g_cli_hw_preset = false;
    g_cli_upscaler = g_cli_quality = g_cli_render_percent = g_cli_sharpness = g_cli_dlss_preset = false;
    g_cli_aspect_correct = g_cli_aniso = false;

#ifdef _WIN32
    if (const wchar_t* v = _wgetenv(L"XBE_FPS_CAP"); v && *v) {
        s.fps_cap = uint32_t(std::max(0, _wtoi(v)));
        g_cli_fps_cap = true;
    }
    if (const wchar_t* v = _wgetenv(L"XBE_VSYNC"); v && *v) {
        s.vsync = _wtoi(v) != 0;
        s.present_mode = s.vsync ? PresentMode::VSync : PresentMode::VrrAllowTearing;
        g_cli_vsync = true;
        g_cli_present_mode = true;
    }
    const wchar_t* cmd = GetCommandLineW();
    if (!cmd) return;
    std::vector<std::wstring> args;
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
    for (size_t i = 1; i < args.size(); ++i) {
        const std::wstring& a = args[i];
        auto take = [&](const wchar_t* flag, std::string& val) -> bool {
            size_t n = std::wcslen(flag);
            if (a == flag && i + 1 < args.size()) {
                val = WideToUtf8(args[++i].c_str());
                return true;
            }
            if (a.size() > n + 1 && a.compare(0, n, flag) == 0 && a[n] == L'=') {
                val = WideToUtf8(a.c_str() + n + 1);
                return true;
            }
            return false;
        };
        std::string v;
        if (take(L"--fps-cap", v)) {
            s.fps_cap = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_fps_cap = true;
        } else if (take(L"--vsync", v)) {
            s.vsync = std::atoi(v.c_str()) != 0;
            s.present_mode = s.vsync ? PresentMode::VSync : PresentMode::VrrAllowTearing;
            g_cli_vsync = true;
            g_cli_present_mode = true;
        } else if (take(L"--present-mode", v)) {
            if (ParseEnum(v, kPresentModes, s.present_mode)) {
                s.vsync = (s.present_mode == PresentMode::Auto || s.present_mode == PresentMode::VSync);
                g_cli_present_mode = true;
                g_cli_vsync = true;
            }
        } else if (take(L"--gpu-adapter", v)) {
            s.gpu_adapter = (LowerAscii(v) == "auto") ? std::string() : v;
            g_cli_gpu_adapter = true;
        } else if (take(L"--hw-preset", v)) {
            HardwarePreset hp = HardwarePreset::Custom;
            if (ParseEnum(v, kHwPresets, hp)) {
                ApplyHwPresetCli(s, hp);
                g_cli_hw_preset = g_cli_upscaler = g_cli_quality = g_cli_sharpness = true;
                g_cli_present_mode = g_cli_vsync = g_cli_aniso = true;
            }
        } else if (take(L"--upscaler", v)) {
            if (ParseEnum(v, kUpscalers, s.upscaler)) g_cli_upscaler = true;
        } else if (take(L"--upscale-quality", v)) {
            if (ParseEnum(v, kQualities, s.upscale_quality)) g_cli_quality = true;
        } else if (take(L"--render-percent", v)) {
            s.render_percent = std::clamp(uint32_t(std::max(1, std::atoi(v.c_str()))), 33u, 200u);
            s.upscale_quality = UpscaleQuality::Custom;
            g_cli_render_percent = true;
            g_cli_quality = true;
        } else if (take(L"--sharpness", v)) {
            s.upscale_sharpness = std::min(uint32_t(std::max(0, std::atoi(v.c_str()))), 100u);
            g_cli_sharpness = true;
        } else if (take(L"--dlss-preset", v)) {
            if (ParseEnum(v, kDlssPresets, s.dlss_preset)) g_cli_dlss_preset = true;
        } else if (take(L"--aspect-correct", v)) {
            s.aspect_correct_render = std::atoi(v.c_str()) != 0;
            g_cli_aspect_correct = true;
        } else if (take(L"--display-mode", v)) {
            if (ParseEnum(v, kModes, s.display_mode)) g_cli_display_mode = true;
        } else if (a == L"--windowed") {
            s.display_mode = DisplayMode::Windowed;
            g_cli_display_mode = true;
        } else if (a == L"--borderless") {
            s.display_mode = DisplayMode::Borderless;
            g_cli_display_mode = true;
        } else if (a == L"--fullscreen") {
            s.display_mode = DisplayMode::Fullscreen;
            g_cli_display_mode = true;
        } else if (take(L"--width", v)) {
            s.width = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_width = true;
        } else if (take(L"--height", v)) {
            s.height = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_height = true;
        } else if (a == L"--skip-launcher") {
            if (i + 1 < args.size() && (args[i + 1] == L"0" || args[i + 1] == L"1")) {
                s.skip_launcher = (args[++i] != L"0");
            } else {
                s.skip_launcher = true;
            }
            g_cli_skip_launcher = true;
        } else if (a.size() > 16 && a.compare(0, 16, L"--skip-launcher=") == 0) {
            v = WideToUtf8(a.c_str() + 16);
            s.skip_launcher = std::atoi(v.c_str()) != 0;
            g_cli_skip_launcher = true;
        }
    }
#else
    if (const char* v = std::getenv("XBE_FPS_CAP"); v && *v) {
        s.fps_cap = uint32_t(std::max(0, std::atoi(v)));
        g_cli_fps_cap = true;
    }
    if (const char* v = std::getenv("XBE_VSYNC"); v && *v) {
        s.vsync = std::atoi(v) != 0;
        s.present_mode = s.vsync ? PresentMode::VSync : PresentMode::VrrAllowTearing;
        g_cli_vsync = true;
        g_cli_present_mode = true;
    }
    std::vector<std::string> args = ReadLinuxCmdline();
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto take = [&](const char* flag, std::string& val) -> bool {
            size_t n = std::strlen(flag);
            if (a == flag && i + 1 < args.size()) {
                val = args[++i];
                return true;
            }
            if (a.size() > n + 1 && a.compare(0, n, flag) == 0 && a[n] == '=') {
                val = a.substr(n + 1);
                return true;
            }
            return false;
        };
        std::string v;
        if (take("--fps-cap", v)) {
            s.fps_cap = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_fps_cap = true;
        } else if (take("--vsync", v)) {
            s.vsync = std::atoi(v.c_str()) != 0;
            s.present_mode = s.vsync ? PresentMode::VSync : PresentMode::VrrAllowTearing;
            g_cli_vsync = true;
            g_cli_present_mode = true;
        } else if (take("--present-mode", v)) {
            if (ParseEnum(v, kPresentModes, s.present_mode)) {
                s.vsync = (s.present_mode == PresentMode::Auto || s.present_mode == PresentMode::VSync);
                g_cli_present_mode = true;
                g_cli_vsync = true;
            }
        } else if (take("--gpu-adapter", v)) {
            s.gpu_adapter = (LowerAscii(v) == "auto") ? std::string() : v;
            g_cli_gpu_adapter = true;
        } else if (take("--hw-preset", v)) {
            HardwarePreset hp = HardwarePreset::Custom;
            if (ParseEnum(v, kHwPresets, hp)) {
                ApplyHwPresetCli(s, hp);
                g_cli_hw_preset = g_cli_upscaler = g_cli_quality = g_cli_sharpness = true;
                g_cli_present_mode = g_cli_vsync = g_cli_aniso = true;
            }
        } else if (take("--upscaler", v)) {
            if (ParseEnum(v, kUpscalers, s.upscaler)) g_cli_upscaler = true;
        } else if (take("--upscale-quality", v)) {
            if (ParseEnum(v, kQualities, s.upscale_quality)) g_cli_quality = true;
        } else if (take("--render-percent", v)) {
            s.render_percent = std::clamp(uint32_t(std::max(1, std::atoi(v.c_str()))), 33u, 200u);
            s.upscale_quality = UpscaleQuality::Custom;
            g_cli_render_percent = true;
            g_cli_quality = true;
        } else if (take("--sharpness", v)) {
            s.upscale_sharpness = std::min(uint32_t(std::max(0, std::atoi(v.c_str()))), 100u);
            g_cli_sharpness = true;
        } else if (take("--dlss-preset", v)) {
            if (ParseEnum(v, kDlssPresets, s.dlss_preset)) g_cli_dlss_preset = true;
        } else if (take("--aspect-correct", v)) {
            s.aspect_correct_render = std::atoi(v.c_str()) != 0;
            g_cli_aspect_correct = true;
        } else if (take("--display-mode", v)) {
            if (ParseEnum(v, kModes, s.display_mode)) g_cli_display_mode = true;
        } else if (a == "--windowed") {
            s.display_mode = DisplayMode::Windowed;
            g_cli_display_mode = true;
        } else if (a == "--borderless") {
            s.display_mode = DisplayMode::Borderless;
            g_cli_display_mode = true;
        } else if (a == "--fullscreen") {
            s.display_mode = DisplayMode::Fullscreen;
            g_cli_display_mode = true;
        } else if (take("--width", v)) {
            s.width = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_width = true;
        } else if (take("--height", v)) {
            s.height = uint32_t(std::max(0, std::atoi(v.c_str())));
            g_cli_height = true;
        } else if (a == "--skip-launcher") {
            if (i + 1 < args.size() && (args[i + 1] == "0" || args[i + 1] == "1")) {
                s.skip_launcher = (args[++i] != "0");
            } else {
                s.skip_launcher = true;
            }
            g_cli_skip_launcher = true;
        } else if (a.size() > 16 && a.compare(0, 16, "--skip-launcher=") == 0) {
            v = a.substr(16);
            s.skip_launcher = std::atoi(v.c_str()) != 0;
            g_cli_skip_launcher = true;
        }
    }
#endif
}

}  // namespace

Settings& Get() {
    static Settings s;
    return s;
}

void MarkDisplayModeUserEdited() {
    g_cli_display_mode = false;
    g_saved_display_mode = Get().display_mode;
}

void MarkResolutionUserEdited() {
    g_cli_width = g_cli_height = false;
    g_saved_width = Get().width;
    g_saved_height = Get().height;
}

void MarkSkipLauncherUserEdited() {
    g_cli_skip_launcher = false;
    g_saved_skip_launcher = Get().skip_launcher;
}

void MarkFpsCapUserEdited() {
    g_cli_fps_cap = false;
    g_saved_fps_cap = Get().fps_cap;
}

void MarkVsyncUserEdited() {
    g_cli_vsync = false;
    g_saved_vsync = Get().vsync;
}

void MarkPresentModeUserEdited() {
    g_cli_present_mode = false;
    g_cli_vsync = false;
    g_saved_present_mode = Get().present_mode;
    g_saved_vsync = Get().vsync;
}

void MarkUpscalerUserEdited() {
    g_cli_upscaler = g_cli_quality = g_cli_render_percent = g_cli_sharpness = g_cli_dlss_preset = false;
    g_cli_aspect_correct = g_cli_aniso = false;
    const Settings& s = Get();
    g_saved_upscaler = s.upscaler;
    g_saved_quality = s.upscale_quality;
    g_saved_render_percent = s.render_percent;
    g_saved_sharpness = s.upscale_sharpness;
    g_saved_dlss_preset = s.dlss_preset;
    g_saved_aspect_correct = s.aspect_correct_render;
    g_saved_aniso = s.aniso;
}

void MarkGpuAdapterUserEdited() {
    g_cli_gpu_adapter = false;
    g_saved_gpu_adapter = Get().gpu_adapter;
}

void MarkHardwarePresetUserEdited() {
    g_cli_hw_preset = false;
    g_saved_hw_preset = Get().hardware_preset;
    MarkUpscalerUserEdited();
    MarkPresentModeUserEdited();
}

void Load() {
    Settings& s = Get();
    toml::table t;
    bool loaded = false;
    try {
        t = toml::parse_file(File().string());
        loaded = true;
    } catch (...) {
    }
    if (loaded) {
        std::string mode = t["display_mode"].value_or(std::string(kModes[uint32_t(s.display_mode)]));
        for (uint32_t i = 0; i < 3; i++)
            if (mode == kModes[i]) s.display_mode = DisplayMode(i);
        s.monitor = t["monitor"].value_or(s.monitor);
        s.gpu_adapter = t["gpu_adapter"].value_or(s.gpu_adapter);
        s.width = t["width"].value_or(s.width);
        s.height = t["height"].value_or(s.height);
        s.render_percent = std::clamp(t["render_percent"].value_or(s.render_percent), 33u, 200u);
        s.fps_cap = t["fps_cap"].value_or(s.fps_cap);
        s.vsync = t["vsync"].value_or(s.vsync);
        if (auto pm = t["present_mode"].value<std::string>()) {
            ParseEnum(*pm, kPresentModes, s.present_mode);
        } else {
            // Backward-compatible upgrade from v1.0.0 settings.toml (only had vsync bool)
            s.present_mode = s.vsync ? PresentMode::Auto : PresentMode::VrrAllowTearing;
        }
        if (auto hp = t["hardware_preset"].value<std::string>()) ParseEnum(*hp, kHwPresets, s.hardware_preset);
        if (auto up = t["upscaler"].value<std::string>()) ParseEnum(*up, kUpscalers, s.upscaler);
        if (auto uq = t["upscale_quality"].value<std::string>()) ParseEnum(*uq, kQualities, s.upscale_quality);
        else if (s.render_percent != 100u) s.upscale_quality = UpscaleQuality::Custom;
        s.upscale_sharpness = std::min(t["upscale_sharpness"].value_or(s.upscale_sharpness), 100u);
        if (auto dp = t["dlss_preset"].value<std::string>()) ParseEnum(*dp, kDlssPresets, s.dlss_preset);
        s.aspect_correct_render = t["aspect_correct_render"].value_or(s.aspect_correct_render);
        s.skip_launcher = t["skip_launcher"].value_or(s.skip_launcher);
        s.controller_xinput_compat = t["controller_xinput_compat"].value_or(s.controller_xinput_compat);
        s.aniso = t["anisotropic_filtering"].value_or(s.aniso);
        s.custom_textures = t["custom_textures"].value_or(s.custom_textures);
        s.dump_textures = t["dump_textures"].value_or(s.dump_textures);
        s.texture_dump_format = std::min(t["texture_dump_format"].value_or(s.texture_dump_format), 1u);
        s.join_ip = t["join_ip"].value_or(s.join_ip);
        s.iso_path = t["iso_path"].value_or(s.iso_path);
        s.audio_output = std::min(t["audio_output"].value_or(s.audio_output), audio::kOutputMono);
        s.master_volume = std::min(t["master_volume"].value_or(s.master_volume), 100u);
        s.audio_mute = t["audio_mute"].value_or(s.audio_mute);
        s.mute_unfocused = t["mute_unfocused"].value_or(s.mute_unfocused);
        for (const Option& o : kGame.options) {
            if (o.flag) *o.flag = t[o.key].value_or(*o.flag);
            else *o.value = t[o.key].value_or(*o.value);
        }
        if (kGame.load) kGame.load(&t);
    }
#ifndef _WIN32
    if (!loaded && IsSteamDeckHost()) {
        s.display_mode = DisplayMode::Borderless;
        ApplyHwPresetCli(s, HardwarePreset::HandheldIgpu);
    }
#endif
    ApplyCliOverrides(s);
    audio::SetOutputMode(s.audio_output);
    audio::SetMasterVolume(float(s.master_volume) / 100.0f);
    audio::SetMuted(s.audio_mute);
}

namespace {

toml::table Table() {
    const Settings& s = Get();
    DisplayMode save_dm = g_cli_display_mode ? g_saved_display_mode : s.display_mode;
    uint32_t save_w = g_cli_width ? g_saved_width : s.width;
    uint32_t save_h = g_cli_height ? g_saved_height : s.height;
    bool save_skip_launcher = g_cli_skip_launcher ? g_saved_skip_launcher : s.skip_launcher;
    uint32_t save_fps_cap = g_cli_fps_cap ? g_saved_fps_cap : s.fps_cap;
    bool save_vsync = g_cli_vsync ? g_saved_vsync : s.vsync;
    PresentMode save_pm = g_cli_present_mode ? g_saved_present_mode : s.present_mode;
    const std::string& save_gpu = g_cli_gpu_adapter ? g_saved_gpu_adapter : s.gpu_adapter;
    HardwarePreset save_hp = g_cli_hw_preset ? g_saved_hw_preset : s.hardware_preset;
    UpscalerMode save_up = g_cli_upscaler ? g_saved_upscaler : s.upscaler;
    UpscaleQuality save_uq = g_cli_quality ? g_saved_quality : s.upscale_quality;
    uint32_t save_rp = g_cli_render_percent ? g_saved_render_percent : s.render_percent;
    uint32_t save_sharp = g_cli_sharpness ? g_saved_sharpness : s.upscale_sharpness;
    DlssPreset save_dp = g_cli_dlss_preset ? g_saved_dlss_preset : s.dlss_preset;
    bool save_aspect = g_cli_aspect_correct ? g_saved_aspect_correct : s.aspect_correct_render;
    uint32_t save_aniso = g_cli_aniso ? g_saved_aniso : s.aniso;
    toml::table t{{"display_mode", kModes[uint32_t(save_dm)]},
                  {"monitor", s.monitor},
                  {"gpu_adapter", save_gpu},
                  {"width", int64_t(save_w)},
                  {"height", int64_t(save_h)},
                  {"render_percent", int64_t(save_rp)},
                  {"fps_cap", int64_t(save_fps_cap)},
                  {"vsync", save_vsync},
                  {"present_mode", kPresentModes[uint32_t(save_pm)]},
                  {"hardware_preset", kHwPresets[uint32_t(save_hp)]},
                  {"upscaler", kUpscalers[uint32_t(save_up)]},
                  {"upscale_quality", kQualities[uint32_t(save_uq)]},
                  {"upscale_sharpness", int64_t(save_sharp)},
                  {"dlss_preset", kDlssPresets[uint32_t(save_dp)]},
                  {"aspect_correct_render", save_aspect},
                  {"skip_launcher", save_skip_launcher},
                  {"controller_xinput_compat", s.controller_xinput_compat},
                  {"anisotropic_filtering", int64_t(save_aniso)},
                  {"custom_textures", s.custom_textures},
                  {"dump_textures", s.dump_textures},
                  {"texture_dump_format", int64_t(s.texture_dump_format)},
                  {"join_ip", s.join_ip},
                  {"iso_path", s.iso_path},
                  {"audio_output", int64_t(s.audio_output)},
                  {"master_volume", int64_t(s.master_volume)},
                  {"audio_mute", s.audio_mute},
                  {"mute_unfocused", s.mute_unfocused}};
    for (const Option& o : kGame.options) {
        if (o.flag) t.insert(o.key, *o.flag);
        else t.insert(o.key, int64_t(*o.value));
    }
    if (kGame.save) kGame.save(&t);
    return t;
}

}  // namespace

// written beside the real file and renamed over it, so a crash mid save keeps the old settings
void Save() {
    std::filesystem::path tmp = File();
    tmp += ".tmp";
    std::ofstream f(tmp);
    f << Table() << "\n";
    f.close();
    if (f) {
#ifdef _WIN32
        MoveFileExW(tmp.c_str(), File().c_str(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH);
#else
        std::error_code ec;
        std::filesystem::rename(tmp, File(), ec);
#endif
    }
}

void LogSettings() {
    std::ostringstream text;
    text << Table();
    std::istringstream lines(text.str());
    LOGR("Settings:");
    for (std::string line; std::getline(lines, line);)
        if (!line.empty()) LOGR("  %s", line.c_str());
}

std::vector<GpuAdapterInfo> EnumerateGpuAdapters() {
    std::vector<GpuAdapterInfo> out;
#ifdef _WIN32
    using Microsoft::WRL::ComPtr;
    ComPtr<IDXGIFactory4> factory;
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory))) || !factory) return out;

    ComPtr<IDXGIFactory6> f6;
    bool has_f6 = SUCCEEDED(factory.As(&f6)) && f6;
    std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> ordinal_map;

    auto add_adapter = [&](IDXGIAdapter1* ad) {
        DXGI_ADAPTER_DESC1 desc{};
        if (FAILED(ad->GetDesc1(&desc))) return;
        GpuAdapterInfo info;
        info.vendor_id = desc.VendorId;
        info.device_id = desc.DeviceId;
        info.subsys_id = desc.SubSysId;
        info.revision = desc.Revision;
        info.luid = (uint64_t(uint32_t(desc.AdapterLuid.HighPart)) << 32) | uint32_t(desc.AdapterLuid.LowPart);
        info.name = WideToUtf8(desc.Description);
        info.dedicated_vram = desc.DedicatedVideoMemory;
        info.shared_mem = desc.SharedSystemMemory;
        info.is_software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        info.likely_uma = !info.is_software && info.dedicated_vram < (512ull << 20) && info.shared_mem >= (1ull << 30);
        uint32_t ord = ordinal_map[{info.vendor_id, info.device_id, info.subsys_id}]++;
        char keybuf[64];
        std::snprintf(keybuf, sizeof(keybuf), "%04X:%04X:%08X:%u", info.vendor_id, info.device_id, info.subsys_id, ord);
        info.key = keybuf;
        info.d3d12_fl11 = SUCCEEDED(D3D12CreateDevice(ad, D3D_FEATURE_LEVEL_11_0, __uuidof(ID3D12Device), nullptr));
        if (info.d3d12_fl11) {
            static constexpr D3D_FEATURE_LEVEL kLevels[] = {
                D3D_FEATURE_LEVEL_12_2, D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_0,
                D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_11_0};
            info.max_feature_level = D3D_FEATURE_LEVEL_11_0;
            for (D3D_FEATURE_LEVEL fl : kLevels) {
                if (SUCCEEDED(D3D12CreateDevice(ad, fl, __uuidof(ID3D12Device), nullptr))) {
                    info.max_feature_level = uint32_t(fl);
                    break;
                }
            }
        }
        out.push_back(std::move(info));
    };

    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> ad;
        HRESULT hr = has_f6
                         ? f6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))
                         : factory->EnumAdapters1(i, &ad);
        if (FAILED(hr) || !ad) break;
        add_adapter(ad.Get());
    }
    if (!has_f6) {
        std::stable_sort(out.begin(), out.end(), [](const GpuAdapterInfo& a, const GpuAdapterInfo& b) {
            if (a.is_software != b.is_software) return !a.is_software;
            if (a.likely_uma != b.likely_uma) return !a.likely_uma;
            return a.dedicated_vram > b.dedicated_vram;
        });
    }
#else
    PFN_vkGetInstanceProcAddr get_proc = nullptr;
    void* vk_dl = nullptr;
    bool sdl_loaded = false;
    if (SDL_Vulkan_LoadLibrary(nullptr)) {
        sdl_loaded = true;
        get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
    }
    if (!get_proc) {
        vk_dl = dlopen("libvulkan.so.1", RTLD_LAZY | RTLD_LOCAL);
        if (vk_dl) get_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(dlsym(vk_dl, "vkGetInstanceProcAddr"));
    }
    if (get_proc) {
        auto create_inst = reinterpret_cast<PFN_vkCreateInstance>(get_proc(VK_NULL_HANDLE, "vkCreateInstance"));
        if (create_inst) {
            VkApplicationInfo app_info{};
            app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
            app_info.pApplicationName = "TheSufferingRecomp";
            app_info.apiVersion = VK_API_VERSION_1_2;
            VkInstanceCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
            ci.pApplicationInfo = &app_info;
            VkInstance inst = VK_NULL_HANDLE;
            if (create_inst(&ci, nullptr, &inst) != VK_SUCCESS) {
                app_info.apiVersion = VK_API_VERSION_1_0;
                create_inst(&ci, nullptr, &inst);
            }
            if (inst != VK_NULL_HANDLE) {
                auto enum_devs = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(get_proc(inst, "vkEnumeratePhysicalDevices"));
                auto get_props = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(get_proc(inst, "vkGetPhysicalDeviceProperties"));
                auto get_mem = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(get_proc(inst, "vkGetPhysicalDeviceMemoryProperties"));
                auto destroy_inst = reinterpret_cast<PFN_vkDestroyInstance>(get_proc(inst, "vkDestroyInstance"));
                uint32_t count = 0;
                if (enum_devs && get_props && get_mem && enum_devs(inst, &count, nullptr) == VK_SUCCESS && count > 0) {
                    std::vector<VkPhysicalDevice> devs(count);
                    if (enum_devs(inst, &count, devs.data()) == VK_SUCCESS) {
                        std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> ordinal_map;
                        for (VkPhysicalDevice pd : devs) {
                            VkPhysicalDeviceProperties props{};
                            VkPhysicalDeviceMemoryProperties mem{};
                            get_props(pd, &props);
                            get_mem(pd, &mem);
                            GpuAdapterInfo info;
                            info.vendor_id = props.vendorID;
                            info.device_id = props.deviceID;
                            info.subsys_id = 0;
                            info.revision = props.driverVersion;
                            info.luid = (uint64_t(props.vendorID) << 32) | uint64_t(props.deviceID);
                            info.name = props.deviceName;
                            for (uint32_t h = 0; h < mem.memoryHeapCount; ++h) {
                                if (mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                                    info.dedicated_vram += mem.memoryHeaps[h].size;
                                else
                                    info.shared_mem += mem.memoryHeaps[h].size;
                            }
                            info.is_software = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
                            info.likely_uma = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
                            info.d3d12_fl11 = true;  // Linux Vulkan capable; keeps shared UI filters enabled
                            info.max_feature_level = props.apiVersion;
                            uint32_t ord = ordinal_map[{info.vendor_id, info.device_id, info.subsys_id}]++;
                            char keybuf[64];
                            std::snprintf(keybuf, sizeof(keybuf), "%04X:%04X:%08X:%u", info.vendor_id, info.device_id,
                                          info.subsys_id, ord);
                            info.key = keybuf;
                            out.push_back(std::move(info));
                        }
                    }
                }
                if (destroy_inst) destroy_inst(inst, nullptr);
            }
        }
    }
    if (vk_dl) dlclose(vk_dl);
    if (sdl_loaded) SDL_Vulkan_UnloadLibrary();
    std::stable_sort(out.begin(), out.end(), [](const GpuAdapterInfo& a, const GpuAdapterInfo& b) {
        if (a.is_software != b.is_software) return !a.is_software;
        if (a.likely_uma != b.likely_uma) return !a.likely_uma;
        return a.dedicated_vram > b.dedicated_vram;
    });
#endif
    return out;
}

bool IsWineOrProton() {
#ifdef _WIN32
    static const bool wine = [] {
        HMODULE ntdll = GetModuleHandleW(L"ntdll.dll");
        return ntdll && GetProcAddress(ntdll, "wine_get_version") != nullptr;
    }();
    return wine;
#else
    return false;
#endif
}

uint32_t GuestCoreIndex() { return g_guest_core_idx.load(std::memory_order_relaxed); }
uint64_t GuestCoreMask() { return g_guest_core_mask.load(std::memory_order_relaxed); }
void SetGuestCoreInfo(uint32_t cpu_index, uint64_t mask) {
    g_guest_core_idx.store(cpu_index, std::memory_order_relaxed);
    g_guest_core_mask.store(mask, std::memory_order_relaxed);
}

std::vector<MonitorInfo> EnumerateMonitors() {
    std::vector<MonitorInfo> out;
#ifdef _WIN32
    struct Ctx {
        std::vector<MonitorInfo>* list;
        int index = 0;
    } ctx{&out, 0};
    EnumDisplayMonitors(
        nullptr, nullptr,
        [](HMONITOR hmon, HDC, LPRECT, LPARAM lp) -> BOOL {
            auto* c = reinterpret_cast<Ctx*>(lp);
            MONITORINFOEXW mi{};
            mi.cbSize = sizeof(mi);
            if (!GetMonitorInfoW(hmon, &mi)) return TRUE;
            c->index++;
            MonitorInfo info;
            info.device = WideToUtf8(mi.szDevice);
            info.primary = (mi.dwFlags & MONITORINFOF_PRIMARY) != 0;
            DEVMODEW dm{};
            dm.dmSize = sizeof(dm);
            if (EnumDisplaySettingsW(mi.szDevice, ENUM_CURRENT_SETTINGS, &dm) ||
                EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm)) {
                info.width = dm.dmPelsWidth;
                info.height = dm.dmPelsHeight;
                info.hz = dm.dmDisplayFrequency;
            }
            DISPLAY_DEVICEW dd{};
            dd.cb = sizeof(dd);
            std::string friendly;
            if (EnumDisplayDevicesW(mi.szDevice, 0, &dd, 0) && dd.DeviceString[0])
                friendly = WideToUtf8(dd.DeviceString);
            char buf[256];
            std::snprintf(buf, sizeof(buf), "Display %d: %ux%u @ %u Hz%s%s%s", c->index, info.width, info.height,
                          info.hz, info.primary ? " (Primary)" : "", friendly.empty() ? "" : " - ",
                          friendly.c_str());
            info.label = buf;
            c->list->push_back(std::move(info));
            return TRUE;
        },
        reinterpret_cast<LPARAM>(&ctx));
#else
    if (!SDL_WasInit(SDL_INIT_VIDEO)) return out;
    int count = 0;
    SDL_DisplayID primary = SDL_GetPrimaryDisplay();
    if (SDL_DisplayID* ids = SDL_GetDisplays(&count)) {
        for (int i = 0; i < count; ++i) {
            MonitorInfo info;
            info.device = std::to_string(ids[i]);
            info.primary = (ids[i] == primary);
            if (const SDL_DisplayMode* dm = SDL_GetDesktopDisplayMode(ids[i])) {
                info.width = uint32_t(std::max(0, dm->w));
                info.height = uint32_t(std::max(0, dm->h));
                info.hz = uint32_t(std::max(0L, std::lround(dm->refresh_rate)));
            }
            const char* name = SDL_GetDisplayName(ids[i]);
            char buf[256];
            std::snprintf(buf, sizeof(buf), "Display %d: %ux%u @ %u Hz%s%s%s", i + 1, info.width, info.height,
                          info.hz, info.primary ? " (Primary)" : "", (name && *name) ? " - " : "",
                          (name && *name) ? name : "");
            info.label = buf;
            out.push_back(std::move(info));
        }
        SDL_free(ids);
    }
#endif
    return out;
}

std::vector<Mode> EnumerateResolutions(const std::string& device) {
    std::set<std::pair<uint32_t, uint32_t>> uniq;
#ifdef _WIN32
    std::wstring dev_w = Utf8ToWide(device);
    if (dev_w.empty()) {
        MONITORINFOEXW mi{};
        mi.cbSize = sizeof(mi);
        if (GetMonitorInfoW(static_cast<HMONITOR>(TargetMonitor()), &mi)) dev_w = mi.szDevice;
    }
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    for (DWORD i = 0; EnumDisplaySettingsW(dev_w.empty() ? nullptr : dev_w.c_str(), i, &dm); ++i) {
        if (dm.dmBitsPerPel >= 32 && dm.dmPelsWidth >= 640 && dm.dmPelsHeight >= 480)
            uniq.emplace(dm.dmPelsWidth, dm.dmPelsHeight);
    }
#else
    if (SDL_WasInit(SDL_INIT_VIDEO)) {
        SDL_DisplayID did = 0;
        if (!device.empty()) did = SDL_DisplayID(std::strtoul(device.c_str(), nullptr, 10));
        if (!did) did = static_cast<SDL_DisplayID>(reinterpret_cast<uintptr_t>(TargetMonitor()));
        if (!did) did = SDL_GetPrimaryDisplay();
        int count = 0;
        if (SDL_DisplayMode** modes = SDL_GetFullscreenDisplayModes(did, &count)) {
            for (int i = 0; i < count; ++i) {
                if (modes[i] && modes[i]->w >= 640 && modes[i]->h >= 480)
                    uniq.emplace(uint32_t(modes[i]->w), uint32_t(modes[i]->h));
            }
            SDL_free(modes);
        }
    }
#endif
    // Always include common clean 16:9 / 16:10 / 4:3 windowed targets if not larger than desktop
    Mode desk = Desktop();
    static constexpr Mode kCommon[] = {{640, 480},   {960, 720},   {1280, 720},  {1280, 800},  {1600, 900},
                                       {1920, 1080}, {1920, 1200}, {2560, 1440}, {2560, 1600}, {3840, 2160}};
    for (Mode m : kCommon)
        if (m.width <= desk.width && m.height <= desk.height) uniq.emplace(m.width, m.height);
    if (desk.width >= 640 && desk.height >= 480) uniq.emplace(desk.width, desk.height);
    std::vector<Mode> out;
    out.reserve(uniq.size());
    for (auto [w, h] : uniq) out.push_back({w, h});
    return out;
}

void* TargetMonitor() {
#ifdef _WIN32
    const std::string& want = Get().monitor;
    if (!want.empty()) {
        std::wstring want_w = Utf8ToWide(want);
        struct FindCtx {
            const std::wstring* want;
            HMONITOR found = nullptr;
        } ctx{&want_w, nullptr};
        EnumDisplayMonitors(
            nullptr, nullptr,
            [](HMONITOR hmon, HDC, LPRECT, LPARAM lp) -> BOOL {
                auto* c = reinterpret_cast<FindCtx*>(lp);
                MONITORINFOEXW mi{};
                mi.cbSize = sizeof(mi);
                if (GetMonitorInfoW(hmon, &mi) && *c->want == mi.szDevice) {
                    c->found = hmon;
                    return FALSE;
                }
                return TRUE;
            },
            reinterpret_cast<LPARAM>(&ctx));
        if (ctx.found) return ctx.found;
    }
    return MonitorFromWindow(static_cast<HWND>(Window()), MONITOR_DEFAULTTOPRIMARY);
#else
    if (!SDL_WasInit(SDL_INIT_VIDEO)) return nullptr;
    const std::string& want = Get().monitor;
    if (!want.empty()) {
        SDL_DisplayID want_id = SDL_DisplayID(std::strtoul(want.c_str(), nullptr, 10));
        if (want_id && SDL_GetDesktopDisplayMode(want_id)) {
            return reinterpret_cast<void*>(uintptr_t(want_id));
        }
    }
    if (auto* win = static_cast<SDL_Window*>(Window())) {
        if (SDL_DisplayID did = SDL_GetDisplayForWindow(win)) {
            return reinterpret_cast<void*>(uintptr_t(did));
        }
    }
    return reinterpret_cast<void*>(uintptr_t(SDL_GetPrimaryDisplay()));
#endif
}

Mode Desktop() {
#ifdef _WIN32
    HMONITOR mon = static_cast<HMONITOR>(TargetMonitor());
    MONITORINFOEXW mi{};
    mi.cbSize = sizeof(mi);
    DEVMODEW dm{};
    dm.dmSize = sizeof(dm);
    if (GetMonitorInfoW(mon, &mi) && EnumDisplaySettingsW(mi.szDevice, ENUM_REGISTRY_SETTINGS, &dm))
        return {dm.dmPelsWidth, dm.dmPelsHeight};
    return {uint32_t(GetSystemMetrics(SM_CXSCREEN)), uint32_t(GetSystemMetrics(SM_CYSCREEN))};
#else
    if (SDL_WasInit(SDL_INIT_VIDEO)) {
        SDL_DisplayID did = static_cast<SDL_DisplayID>(reinterpret_cast<uintptr_t>(TargetMonitor()));
        if (!did) did = SDL_GetPrimaryDisplay();
        if (const SDL_DisplayMode* dm = SDL_GetDesktopDisplayMode(did); dm && dm->w > 0 && dm->h > 0) {
            return {uint32_t(dm->w), uint32_t(dm->h)};
        }
    }
    return IsSteamDeckHost() ? Mode{1280, 800} : Mode{1920, 1080};
#endif
}

Mode Output() {
    const Settings& s = Get();
    if (s.display_mode == DisplayMode::Borderless) return Desktop();
    if (s.width && s.height) return {s.width, s.height};
    return Desktop();
}

// Output for every frame: the desktop mode lookup reads the registry, so it runs again only when the resolution
// setting or the window's monitor changes
Mode CachedOutput() {
    struct Key {
        DisplayMode display_mode;
        uint32_t width;
        uint32_t height;
        void* monitor;
        bool operator==(const Key&) const = default;
    };
    static std::mutex lock;
    static Key key{};
    static Mode mode{};
    const Settings& s = Get();
    Key now{s.display_mode, s.width, s.height, TargetMonitor()};
    std::lock_guard<std::mutex> guard(lock);
    if (!(now == key) || !mode.height) {
        key = now;
        mode = Output();
    }
    return mode;
}

// asked per frame and per HUD quad: CachedOutput costs a monitor lookup, the registry only on a change
bool Widescreen() {
    Mode m = CachedOutput();
    return m.width * 2 >= m.height * 3;  // 3:2 or wider
}

float RenderScale(uint32_t guest_height) {
    float h = CachedOutput().height * (Get().render_percent / 100.0f);
    return guest_height ? std::max(h / guest_height, 0.1f) : 1.0f;
}

}  // namespace app
