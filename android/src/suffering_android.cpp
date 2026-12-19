// JNI bridge for the Android port: touch controls and Java-forwarded physical controllers feed the Xbox pad
// state the recompiled runtime polls, and the activity reports lifecycle/status back to the game thread.
#include <jni.h>

#include <SDL3/SDL.h>

#include <cstring>

#include "app/app.h"
#include "common/mkb_input.h"
#include "core/input.h"
#include "core/log.h"
#include "game/cheats.h"
#include "gpu/backend.h"

namespace {

input::Pad MakePad(jint buttons, jint a, jint b, jint x, jint y, jint black, jint white, jint lx, jint ly, jint rx,
                   jint ry, jint lt, jint rt) {
    input::Pad p;
    p.connected = true;
    p.buttons = static_cast<uint16_t>(buttons & 0xFFFF);
    p.analog[0] = static_cast<uint8_t>(a);
    p.analog[1] = static_cast<uint8_t>(b);
    p.analog[2] = static_cast<uint8_t>(x);
    p.analog[3] = static_cast<uint8_t>(y);
    p.analog[4] = static_cast<uint8_t>(black);
    p.analog[5] = static_cast<uint8_t>(white);
    p.analog[6] = static_cast<uint8_t>(lt);
    p.analog[7] = static_cast<uint8_t>(rt);
    p.lx = static_cast<int16_t>(lx);
    p.ly = static_cast<int16_t>(ly);
    p.rx = static_cast<int16_t>(rx);
    p.ry = static_cast<int16_t>(ry);
    return p;
}

float g_touch_mx = 0.0f;
float g_touch_my = 0.0f;
bool g_touch_down = false;

void PushMouseEvent(const SDL_Event& ev) {
    SDL_PushEvent(const_cast<SDL_Event*>(&ev));
}

}  // namespace

extern "C" JNIEXPORT void JNICALL Java_com_suffering_recomp_GameActivity_nativeSetPad(
    JNIEnv*, jclass, jint buttons, jint a, jint b, jint x, jint y, jint black, jint white, jint lx, jint ly, jint rx,
    jint ry, jint lt, jint rt) {
    input::Pad p = MakePad(buttons, a, b, x, y, black, white, lx, ly, rx, ry, lt, rt);
    input::SetVirtualPad(p);
    static uint16_t lb = 0xFFFF;
    static uint8_t la[8] = {};
    if (p.buttons != lb || std::memcmp(p.analog, la, 8) != 0) {
        lb = p.buttons;
        std::memcpy(la, p.analog, 8);
        LOGI("pad: buttons=0x%04X analog=%u,%u,%u,%u,%u,%u,lt=%u,rt=%u", p.buttons, p.analog[0], p.analog[1],
             p.analog[2], p.analog[3], p.analog[4], p.analog[5], p.analog[6], p.analog[7]);
    }
}

extern "C" JNIEXPORT void JNICALL Java_com_suffering_recomp_GameActivity_nativeClearPad(JNIEnv*, jclass) {
    input::ClearVirtualPad();
}

extern "C" JNIEXPORT void JNICALL Java_com_suffering_recomp_GameActivity_nativeSetAimAssist(JNIEnv*, jclass,
                                                                                         jboolean enabled) {
    suffering::cheats::SetAimAssistEnabled(enabled == JNI_TRUE);
}

extern "C" JNIEXPORT void JNICALL Java_com_suffering_recomp_GameActivity_nativeSetBrightness(JNIEnv*, jclass,
                                                                                         jfloat gamma) {
    const float g = (gamma >= 1.0f && gamma <= 3.0f && gamma == gamma) ? gamma : 1.0f;
    gpu::g_host_gamma.store(g, std::memory_order_relaxed);
}

// True while the guest is in interactive 3D gameplay (world loaded, player spawned, not in a menu/cutscene/loading).
extern "C" JNIEXPORT jboolean JNICALL Java_com_suffering_recomp_GameActivity_nativeIsGameplay(JNIEnv*, jclass) {
    return gpu::Is3DGameplayActive() ? JNI_TRUE : JNI_FALSE;
}

// Synthesizes SDL mouse events from a finger touching the menu: the desktop menu-mouse engine in mkb_input
// (CUIMgr::Update hook) maps cursor hover + left click onto the guest's Riot Engine UI widgets.
// action: 0 = move, 1 = down, 2 = up/cancel, 3 = back (right click). Coordinates are view pixels (viewW x viewH).
extern "C" JNIEXPORT void JNICALL Java_com_suffering_recomp_GameActivity_nativeTouchMouse(
    JNIEnv*, jclass, jfloat x, jfloat y, jfloat viewW, jfloat viewH, jint action) {
    SDL_Window* win = static_cast<SDL_Window*>(app::Window());
    if (!win) return;
    int win_w = 0, win_h = 0;
    SDL_GetWindowSize(win, &win_w, &win_h);
    if (win_w <= 0 || win_h <= 0) return;
    float sx = (viewW > 0.0f) ? (float(win_w) / viewW) : 1.0f;
    float sy = (viewH > 0.0f) ? (float(win_h) / viewH) : 1.0f;
    float wx = x * sx;
    float wy = y * sy;
    float dx = wx - g_touch_mx;
    float dy = wy - g_touch_my;
    g_touch_mx = wx;
    g_touch_my = wy;

    SDL_WindowID wid = SDL_GetWindowID(win);
    if (action == 3) {
        // On-screen Back button: a right click makes the guest menu engine cancel/return from any screen.
        for (bool down : {true, false}) {
            SDL_Event btn{};
            btn.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
            btn.button.timestamp = SDL_GetTicksNS();
            btn.button.windowID = wid;
            btn.button.which = 0;
            btn.button.button = SDL_BUTTON_RIGHT;
            btn.button.down = down;
            btn.button.clicks = 1;
            btn.button.x = wx;
            btn.button.y = wy;
            PushMouseEvent(btn);
        }
        return;
    }
    SDL_MouseButtonFlags state = g_touch_down ? SDL_BUTTON_LMASK : 0;

    if (action == 0 || action == 1) {
        SDL_Event mv{};
        mv.type = SDL_EVENT_MOUSE_MOTION;
        mv.motion.timestamp = SDL_GetTicksNS();
        mv.motion.windowID = wid;
        mv.motion.which = 0;
        mv.motion.state = state;
        mv.motion.x = wx;
        mv.motion.y = wy;
        mv.motion.xrel = dx;
        mv.motion.yrel = dy;
        PushMouseEvent(mv);
    }
    if (action == 1 || action == 2) {
        bool down = (action == 1);
        if (down == g_touch_down && down) return;
        g_touch_down = down;
        SDL_Event btn{};
        btn.type = down ? SDL_EVENT_MOUSE_BUTTON_DOWN : SDL_EVENT_MOUSE_BUTTON_UP;
        btn.button.timestamp = SDL_GetTicksNS();
        btn.button.windowID = wid;
        btn.button.which = 0;
        btn.button.button = SDL_BUTTON_LEFT;
        btn.button.down = down;
        btn.button.clicks = 1;
        btn.button.x = wx;
        btn.button.y = wy;
        PushMouseEvent(btn);
    }
}
