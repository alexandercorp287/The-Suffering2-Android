// controllers through SDL: Xbox, PlayStation and Switch pads read into the console controller's report
#include "core/input.h"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <mutex>
#include <utility>

#include <SDL3/SDL.h>

#include "app/app.h"
#include "core/log.h"

namespace input {

namespace {

// a controller takes the lowest free port when it is plugged in and keeps it until it is unplugged
std::mutex g_lock;
bool g_sdl = false;
#ifdef _WIN32
bool g_sdl_compat_xinput = false;
#endif
SDL_Gamepad* g_pads[4] = {};
bool g_vpad_active = false;
Pad g_vpad;  // Android touch controls / Java-forwarded controller

int16_t MergeAxis(int16_t a, int16_t b) { return (std::abs(int(a)) >= std::abs(int(b))) ? a : b; }

std::atomic<bool> g_touchpad_as_back{true};
#ifndef _WIN32
std::atomic<bool> g_hotplug_dirty{false};

bool SDLCALL PadEventWatch(void*, SDL_Event* e) {
    if (e && (e->type == SDL_EVENT_GAMEPAD_ADDED || e->type == SDL_EVENT_GAMEPAD_REMOVED)) {
        g_hotplug_dirty.store(true, std::memory_order_release);
    }
    return true;
}
#endif

void AddPad(SDL_JoystickID id) {
    for (SDL_Gamepad* pad : g_pads)
        if (pad && SDL_GetGamepadID(pad) == id) return;
    SDL_Gamepad** slot = std::find(std::begin(g_pads), std::end(g_pads), nullptr);
    if (slot == std::end(g_pads)) return;
    *slot = SDL_OpenGamepad(id);
    const char* name = *slot ? SDL_GetGamepadName(*slot) : SDL_GetError();
    LOGI("input: controller %d %s: %s", int(slot - g_pads) + 1, *slot ? "plugged in" : "failed to open", name ? name : "");
}

void RemovePad(SDL_JoystickID id) {
    for (int i = 0; i < 4; i++) {
        if (!g_pads[i] || SDL_GetGamepadID(g_pads[i]) != id) continue;
        SDL_CloseGamepad(g_pads[i]);
        g_pads[i] = nullptr;
        LOGI("input: controller %d unplugged", i + 1);
    }
}

// once a millisecond at most, however many ports and threads read
void UpdatePads() {
    static uint64_t last = 0;
    uint64_t now = SDL_GetTicks();
    if (!g_sdl || now == last) return;
    last = now;
#ifdef _WIN32
    SDL_PumpEvents();
    SDL_Event e;
    while (SDL_PeepEvents(&e, 1, SDL_GETEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) == 1) {
        if (e.type == SDL_EVENT_GAMEPAD_ADDED) AddPad(e.gdevice.which);
        else if (e.type == SDL_EVENT_GAMEPAD_REMOVED) RemovePad(e.gdevice.which);
    }
#else
    // On Linux NEVER call SDL_PumpEvents() or SDL_PeepEvents(FIRST..LAST) off the main thread!
    // When video is not active (headless), SDL_UpdateGamepads() safely refreshes joystick state.
    const bool has_video = (SDL_WasInit(SDL_INIT_VIDEO) != 0);
    if (!has_video) SDL_UpdateGamepads();
    static uint64_t last_scan = 0;
    if (g_hotplug_dirty.exchange(false, std::memory_order_acq_rel) || (!has_video && now - last_scan >= 250)) {
        last_scan = now;
        int count = 0;
        SDL_JoystickID* ids = SDL_GetGamepads(&count);
        for (int i = 0; i < 4; ++i) {
            if (!g_pads[i]) continue;
            SDL_JoystickID cur_id = SDL_GetGamepadID(g_pads[i]);
            bool present = false;
            if (ids) {
                for (int j = 0; j < count; ++j) {
                    if (ids[j] == cur_id) {
                        present = true;
                        break;
                    }
                }
            }
            if (!present || !SDL_GamepadConnected(g_pads[i])) RemovePad(cur_id);
        }
        if (ids) {
            for (int j = 0; j < count; ++j) AddPad(ids[j]);
            SDL_free(ids);
        }
    }
#endif
}

}  // namespace

void Init() {
#ifdef _WIN32
    bool is_wine = app::IsWineOrProton();
    bool compat_xinput = is_wine || app::Get().controller_xinput_compat;
    if (g_sdl) return;  // started already for the launcher or game code window
    // WGI reads triggers apart and HIDAPI takes PlayStation/Switch pads. On Wine/Proton or when XInput compat is
    // enabled (Steam Deck / Win10 LTSC / virtual pads), prefer XInput + HIDAPI over WGI.
    SDL_SetHint(SDL_HINT_JOYSTICK_THREAD, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_WGI, compat_xinput ? "0" : "1");
    SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "0");
    SDL_SetHint(SDL_HINT_XINPUT_ENABLED, compat_xinput ? "1" : "0");
    SDL_SetHint(SDL_HINT_JOYSTICK_DIRECTINPUT, "0");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL failed to start, no controllers: %s", SDL_GetError());
        return;
    }
    int v = SDL_GetVersion();
    g_sdl_compat_xinput = compat_xinput;
#else
    if (g_sdl) return;
    SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        LOGE("input: SDL failed to start gamepad subsystem, no controllers: %s", SDL_GetError());
        return;
    }
    SDL_AddEventWatch(PadEventWatch, nullptr);
    int v = SDL_GetVersion();
#endif
    LOGR("input: SDL %d.%d.%d backend=%s", SDL_VERSIONNUM_MAJOR(v), SDL_VERSIONNUM_MINOR(v), SDL_VERSIONNUM_MICRO(v),
         BackendLabel());
    std::lock_guard lock(g_lock);
    g_sdl = true;
    int count = 0;
    if (SDL_JoystickID* ids = SDL_GetGamepads(&count)) {
        for (int i = 0; i < count; i++) AddPad(ids[i]);
        SDL_free(ids);
    }
}

void ReinitIfNeeded() {
#ifdef _WIN32
    bool want = app::IsWineOrProton() || app::Get().controller_xinput_compat;
    if (!g_sdl || want == g_sdl_compat_xinput) return;
    {
        std::lock_guard lock(g_lock);
        for (int i = 0; i < 4; ++i) {
            if (g_pads[i]) {
                SDL_CloseGamepad(g_pads[i]);
                g_pads[i] = nullptr;
            }
        }
        g_sdl = false;
    }
    SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
    Init();
#endif
}

const char* BackendLabel() {
#ifdef _WIN32
    if (g_sdl_compat_xinput) return app::IsWineOrProton() ? "XInput + HIDAPI [Wine/Proton]" : "XInput + HIDAPI [Compat]";
    return "WGI + HIDAPI";
#else
    const char* deck = std::getenv("SteamDeck");
    if (deck && std::strcmp(deck, "1") == 0) return "SDL3 evdev + HIDAPI [Steam Deck]";
    return "SDL3 evdev + HIDAPI";
#endif
}

Pad Poll(int port) {
    Pad p;
    {
        std::lock_guard lock(g_lock);
        UpdatePads();
        if (SDL_Gamepad* pad = port >= 0 && port < 4 ? g_pads[port] : nullptr) {
            p.connected = true;
            constexpr SDL_GamepadButton kButtons[] = {
                SDL_GAMEPAD_BUTTON_DPAD_UP,   SDL_GAMEPAD_BUTTON_DPAD_DOWN,  SDL_GAMEPAD_BUTTON_DPAD_LEFT,
                SDL_GAMEPAD_BUTTON_DPAD_RIGHT, SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,
                SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK};
            for (int i = 0; i < 8; i++) p.buttons |= uint16_t(SDL_GetGamepadButton(pad, kButtons[i]) << i);
            if (g_touchpad_as_back.load(std::memory_order_relaxed) &&
                SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_TOUCHPAD))
                p.buttons |= uint16_t(1u << 5);  // Xbox BACK
            // A B X Y black white
            constexpr SDL_GamepadButton kAnalog[] = {SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST,
                                                     SDL_GAMEPAD_BUTTON_WEST,  SDL_GAMEPAD_BUTTON_NORTH,
                                                     SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER};
            for (int i = 0; i < 6; i++) p.analog[i] = SDL_GetGamepadButton(pad, kAnalog[i]) ? 0xFF : 0;
            auto axis = [&](SDL_GamepadAxis a) { return int(SDL_GetGamepadAxis(pad, a)); };
            // 0 to 32767 into 0 to 255
            p.analog[6] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_LEFT_TRIGGER), 0) >> 7);
            p.analog[7] = uint8_t(std::max(axis(SDL_GAMEPAD_AXIS_RIGHT_TRIGGER), 0) >> 7);
            // SDL's sticks have y down
            // not plain negation: -32768 has no positive
            p.lx = int16_t(axis(SDL_GAMEPAD_AXIS_LEFTX));
            p.ly = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_LEFTY));
            p.rx = int16_t(axis(SDL_GAMEPAD_AXIS_RIGHTX));
            p.ry = int16_t(-1 - axis(SDL_GAMEPAD_AXIS_RIGHTY));
        }
        if (port == 0 && g_vpad_active) {
            // Merge the Android touch/Java pad with a physical SDL pad on the same port.
            p.connected = true;
            p.buttons = uint16_t(p.buttons | g_vpad.buttons);
            for (int i = 0; i < 8; i++) p.analog[i] = std::max(p.analog[i], g_vpad.analog[i]);
            p.lx = MergeAxis(p.lx, g_vpad.lx);
            p.ly = MergeAxis(p.ly, g_vpad.ly);
            p.rx = MergeAxis(p.rx, g_vpad.rx);
            p.ry = MergeAxis(p.ry, g_vpad.ry);
        }
    }
    if (app::kGame.pad) app::kGame.pad(port, p);
    return p;
}

void SetVirtualPad(const Pad& pad) {
    std::lock_guard lock(g_lock);
    g_vpad = pad;
    g_vpad.connected = true;
    g_vpad_active = true;
}

void ClearVirtualPad() {
    std::lock_guard lock(g_lock);
    g_vpad_active = false;
    g_vpad = Pad{};
}

bool CopyVirtualPad(Pad& out) {
    std::lock_guard lock(g_lock);
    if (!g_vpad_active) return false;
    out = g_vpad;
    return true;
}

uint16_t HeldOnAnyController() {
    constexpr std::pair<SDL_GamepadButton, uint16_t> kFaceButtons[] = {
        {SDL_GAMEPAD_BUTTON_SOUTH, 0x1000}, {SDL_GAMEPAD_BUTTON_EAST, 0x2000},
        {SDL_GAMEPAD_BUTTON_WEST, 0x4000},  {SDL_GAMEPAD_BUTTON_NORTH, 0x8000}};
    std::lock_guard lock(g_lock);
    UpdatePads();
    uint16_t held = 0;
    for (SDL_Gamepad* pad : g_pads)
        for (auto [button, mask] : kFaceButtons)
            if (pad && SDL_GetGamepadButton(pad, button)) held |= mask;
    return held;
}

// the motors run until set again
void Rumble(int port, uint16_t left, uint16_t right) {
    if (app::kGame.rumble) app::kGame.rumble(port, left, right);
    std::lock_guard lock(g_lock);
    if (port >= 0 && port < 4 && g_pads[port])
        SDL_RumbleGamepad(g_pads[port], left, right, (left || right) ? 65535u : 0u);
}

DeviceInfo GetDeviceInfo(int port) {
    DeviceInfo info;
    std::lock_guard lock(g_lock);
    UpdatePads();
    if (port >= 0 && port < 4 && g_pads[port]) {
        SDL_Gamepad* pad = g_pads[port];
        info.connected = true;
        const char* name = SDL_GetGamepadName(pad);
        info.name = name ? name : "Gamepad";
        info.vid = SDL_GetGamepadVendor(pad);
        info.pid = SDL_GetGamepadProduct(pad);
        SDL_GamepadType gtype = SDL_GetGamepadType(pad);
        info.is_dualsense = (info.vid == 0x054Cu && (info.pid == 0x0CE6u || info.pid == 0x0DF2u)) ||
                            gtype == SDL_GAMEPAD_TYPE_PS5;
    }
    return info;
}

void SetTouchpadAsBack(bool enabled) { g_touchpad_as_back.store(enabled, std::memory_order_relaxed); }

}  // namespace input
