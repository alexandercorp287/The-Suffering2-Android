#pragma once
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace input {
struct Pad;
}

// the host side: window, settings
namespace app {

enum class DisplayMode : uint32_t { Fullscreen, Borderless, Windowed };
enum class PresentMode : uint32_t { Auto = 0, VSync = 1, VrrAllowTearing = 2, TearFreeMailbox = 3 };
enum class HardwarePreset : uint32_t { Custom = 0, HandheldIgpu = 1, Mainstream1080p = 2, High1440p = 3, Ultra4k = 4 };
enum class UpscalerMode : uint32_t {
    Fsr1 = 0,
    Nis = 1,
    Cas = 2,
    Bicubic = 3,
    Integer = 4,
    Bilinear = 5,
    Dlss = 6,
    Fsr3 = 7,
    Xess = 8
};
enum class UpscaleQuality : uint32_t {
    NativeAA = 0,
    UltraQuality = 1,
    Quality = 2,
    Balanced = 3,
    Performance = 4,
    UltraPerformance = 5,
    Custom = 6
};
enum class DlssPreset : uint32_t { Auto = 0, PresetE = 1, PresetJ = 2, PresetK = 3 };
inline constexpr uint32_t kFpsCapRefresh = 1;  // fps_cap: the monitor's refresh rate

struct GpuAdapterInfo {
    std::string key;  // reboot-safe stable key: "VID:DID:SubSys:Ordinal"
    std::string name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t subsys_id = 0;
    uint32_t revision = 0;
    uint64_t luid = 0;
    uint64_t dedicated_vram = 0;
    uint64_t shared_mem = 0;
    bool is_software = false;
    bool likely_uma = false;
    bool d3d12_fl11 = false;
    uint32_t max_feature_level = 0;
};

struct Settings {
    DisplayMode display_mode = DisplayMode::Borderless;
    std::string monitor;             // "" = Primary/Auto, else Win32 szDevice (e.g. \\.\DISPLAY1)
    std::string gpu_adapter;         // "" = Auto High-Performance, else GpuAdapterInfo::key
    uint32_t width = 0, height = 0;  // 0 is the desktop mode
    uint32_t render_percent = 100;   // used when upscale_quality == Custom (33..200)
    uint32_t fps_cap = 60;           // 0 unlimited, kFpsCapRefresh the monitor's refresh rate
    bool vsync = true;               // legacy sync bool kept in sync with present_mode
    PresentMode present_mode = PresentMode::Auto;
    HardwarePreset hardware_preset = HardwarePreset::Custom;
    UpscalerMode upscaler = UpscalerMode::Fsr1;
    UpscaleQuality upscale_quality = UpscaleQuality::NativeAA;
    uint32_t upscale_sharpness = 35;  // 0..100
    DlssPreset dlss_preset = DlssPreset::PresetK;
    bool aspect_correct_render = true;  // true = square-pixel 16:9 internal targets; false = legacy 4:3 anamorphic
    bool skip_launcher = false;
    bool controller_xinput_compat = false;
    uint32_t aniso = 0;              // 0 as the game asks
    bool custom_textures = true;     // images in textures\replacement\ beside the exe replace the game's
    bool dump_textures = false;      // each texture once into textures\dumps\ beside the exe
    uint32_t texture_dump_format = 0;  // 0 PNG, 1 DDS
    uint32_t audio_output = 0;         // audio::kOutputAuto, Stereo, Surround or Mono
    uint32_t master_volume = 100;      // 0..100
    bool audio_mute = false;
    bool mute_unfocused = false;
    std::string join_ip;                   // co-op: a host past the LAN the system link search also asks
    std::string iso_path;                  // optional explicit path to an Xbox disc image (.iso / .xiso.iso)
};

Settings& Get();
void Load();
void Save();
void MarkDisplayModeUserEdited();
void MarkResolutionUserEdited();
void MarkSkipLauncherUserEdited();
void MarkFpsCapUserEdited();
void MarkVsyncUserEdited();
void MarkPresentModeUserEdited();
void MarkUpscalerUserEdited();
void MarkGpuAdapterUserEdited();
void MarkHardwarePresetUserEdited();
void LogSettings();  // every setting, as the settings file has them
void LogSystem();    // the machine and the settings, at a run's start
void ApplyDisplay();  // any thread
struct Mode {
    uint32_t width, height;
};
struct MonitorInfo {
    std::string device;
    std::string label;
    uint32_t width = 0, height = 0, hz = 0;
    bool primary = false;
};
std::vector<GpuAdapterInfo> EnumerateGpuAdapters();
std::vector<MonitorInfo> EnumerateMonitors();
std::vector<Mode> EnumerateResolutions(const std::string& device);
void* TargetMonitor();  // HMONITOR
Mode Desktop();
Mode Output();
float RenderScale(uint32_t guest_height);
// the output is 3:2 or wider: the console reports a widescreen TV and the frame is shown 16:9, else 4:3 as on a 4:3 TV
bool Widescreen();
bool IsWineOrProton();
bool IsReplayOrAutotestActive();
bool HasValidConfiguredGame();
uint32_t RecommendedCompileJobs();
uint32_t GuestCoreIndex();
uint64_t GuestCoreMask();
void SetGuestCoreInfo(uint32_t cpu_index, uint64_t mask);

std::filesystem::path ExeDir();
// The host process arguments (on Android: the list SDLActivity handed to SDL_main).
std::vector<std::string> HostArgs();
// deep read-only validation of an Xbox disc image (.xiso.iso / .iso)
struct DiscValidation {
    bool valid = false;
    std::string code;
    std::string error;
    std::string revision;
    uint32_t title_id = 0;
    std::string title_name;
    uint16_t xdk_build = 0;
    std::string sha1;
};
bool ValidateDiscImage(const std::filesystem::path& path, DiscValidation& out);
bool BrowseDiscImage(void* owner_hwnd, std::filesystem::path& picked);
bool CreateShortcut(const std::filesystem::path& target_dir, std::filesystem::path& out_lnk, std::string& err);
// the game in assets (game_files.cpp): its folder and this executable's xbe, from the extracted files or a disc
// image (.iso), which it mounts as D:; false after telling the player what is missing
struct GameFiles {
    std::filesystem::path dir;
    std::vector<uint8_t> xbe;
};
bool FindGame(GameFiles& game);
std::string Sha1(const std::vector<uint8_t>& data);  // lower case hex
// the recompiled code, <exe>.dll, built from the game in assets when missing or out of date (game_code.cpp) and
// loaded; false after telling the player why the game cannot start, or when they chose not to start it yet
bool PrepareGameCode(const GameFiles& game);
int Instance();  // --instance N on the command line, 0 without: a second copy on this PC for system link tests
void* Window();  // HWND
// boot splash: GameInfo::splash .bmp or .png beside the exe, up before the game window
bool OpenSplash();        // window thread, at launch; false without one, and the game window opens at once
void SplashFirstFrame();  // the game's first Swap: waits out the splash's minimum, then opens the game window
void CloseSplash();       // window thread
void OpenGameWindow(bool apply = true);  // any thread but the window thread's; returns once the window is up
// relaunched: the previous instance keeps its window up until this one has shown its first frames (handover.cpp)
bool StartHandover();   // window thread, at launch; true: the game window starts hidden
bool HandingOver();
void FinishHandover();  // any thread but the window thread's: opens the game window, lets the old instance go

// held around ImGui: the window thread's messages and the renderer's frame
std::recursive_mutex& UiLock();

// what the game repo defines once
struct Option {  // a setting in the settings file, flag or value
    const char* key;
    bool* flag;
    uint32_t* value;
};
struct GameInfo {
    const wchar_t* title;        // window and splash
    const wchar_t* short_title;  // message boxes
    const wchar_t* name;         // window classes, crash dumps, handover event
    const char* log;             // log prefix
    const char* settings;        // settings file beside the exe
    const wchar_t* splash;       // .bmp or .png beside the exe
    const wchar_t* missing;      // message when neither the game files nor a disc image are found
    std::vector<std::pair<const char*, const char*>> images;  // xbe file name, executable name
    std::vector<Option> options;
    // the settings file's toml::table, for what options cannot hold
    void (*load)(const void* table);
    void (*save)(void* table);
    void (*init)();                // after the settings load, before the window and boot
    void (*loaded)();              // image in memory, before its entry runs
    void (*window)(void* hwnd);    // the game window is up, before boot
    // window thread, each message after ImGui's; true returns result instead of the host's handling
    bool (*message)(void* hwnd, uint32_t msg, uintptr_t wp, intptr_t lp, intptr_t* result);
    void (*ui)(double fps);        // each frame inside the ImGui frame, UiLock held
    void (*pad)(int port, input::Pad& pad);  // a polled pad before the game gets it
    void (*rumble)(int port, uint16_t& left, uint16_t& right);
    // xbe file name, SHA-1: other releases the executable runs, each from its own [xbe] named config
    std::vector<std::pair<const char*, const char*>> releases;
    // optional expected Xbox Title ID (0 = do not enforce) for friendly disc image validation
    uint32_t expected_title_id = 0;
    // optional critical-section VA aliases {from_va, to_va} to break single-core Xbox AB-BA deadlocks on multi-core hosts
    std::vector<std::pair<uint32_t, uint32_t>> cs_aliases;
    // pin guest threads to one logical core (honoring guest thread priorities, matching single-core Original Xbox)
    bool single_core_guest = false;
    // optional pre-game graphical launcher run before FindGame / PrepareGameCode / kernel::Boot; false exits cleanly
    bool (*launcher)(void* hinstance) = nullptr;
};
extern const GameInfo kGame;

// sleeps out the rest of the frame for the fps cap
void Pace();
uint32_t DisplayRefreshHz();
void InvalidateRefreshCache();
void SetVsyncPacingActive(bool active);

}  // namespace app
