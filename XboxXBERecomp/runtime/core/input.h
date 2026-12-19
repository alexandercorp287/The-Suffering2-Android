#pragma once
#include <cstdint>
#include <string>

namespace input {

// the console controller's report, analog buttons are 0-255
struct Pad {
    bool connected = false;
    uint16_t buttons = 0;  // dpad up/down/left/right, start, back, left thumb, right thumb
    uint8_t analog[8] = {};  // A B X Y black white left trigger right trigger
    int16_t lx = 0, ly = 0, rx = 0, ry = 0;
};

struct DeviceInfo {
    bool connected = false;
    std::string name;
    uint16_t vid = 0;
    uint16_t pid = 0;
    bool is_dualsense = false;
};

void Init();  // window thread, before boot; the game code window starts it earlier
void ReinitIfNeeded();  // re-initializes SDL gamepad backend when controller_xinput_compat changes in launcher
const char* BackendLabel();
uint16_t HeldOnAnyController();  // face buttons as XINPUT_GAMEPAD_A/B/X/Y masks, GameInfo::pad left out
// the controller on that port, then GameInfo::pad
Pad Poll(int port);
void Rumble(int port, uint16_t left, uint16_t right);
DeviceInfo GetDeviceInfo(int port);
void SetTouchpadAsBack(bool enabled);

// Android touch controls and Java-forwarded physical pads: the state replaces port 0 when active.
void SetVirtualPad(const Pad& pad);
void ClearVirtualPad();
bool CopyVirtualPad(Pad& out);  // returns true while a virtual/touch pad is active

}  // namespace input
