// the log's opening lines: what the game runs on and with which settings
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <intrin.h>
#else
#ifndef __ANDROID__
#include <cpuid.h>
#endif
#include <fstream>
#include <sys/sysinfo.h>
#include <sys/utsname.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

#include "app/app.h"
#include "core/log.h"
#include "image_symbols.h"

#ifdef _WIN32
#pragma comment(lib, "advapi32.lib")
#endif

namespace app {

namespace {

#ifdef _WIN32
std::string RegString(HKEY key, const char* name) {
    char text[256] = {};
    DWORD size = sizeof(text) - 1;
    if (RegQueryValueExA(key, name, nullptr, nullptr, reinterpret_cast<LPBYTE>(text), &size) != ERROR_SUCCESS) return {};
    return text;
}

std::string OsVersion() {
    HKEY key = nullptr;
    if (RegOpenKeyExA(HKEY_LOCAL_MACHINE, "SOFTWARE\\Microsoft\\Windows NT\\CurrentVersion", 0, KEY_READ | KEY_WOW64_64KEY,
                      &key) != ERROR_SUCCESS)
        return "unknown";
    std::string name = RegString(key, "ProductName"), display = RegString(key, "DisplayVersion"),
                build = RegString(key, "CurrentBuildNumber");
    DWORD ubr = 0, size = sizeof(ubr);
    RegQueryValueExA(key, "UBR", nullptr, nullptr, reinterpret_cast<LPBYTE>(&ubr), &size);
    RegCloseKey(key);
    // Windows 11 still names itself Windows 10 here, its build number tells
    if (auto ten = name.find("Windows 10"); ten != std::string::npos && std::atoi(build.c_str()) >= 22000)
        name.replace(ten, 10, "Windows 11");
    if (!display.empty()) name += " " + display;
    if (!build.empty()) name += " (build " + build + "." + std::to_string(ubr) + ")";
    using WineVersion = const char*(__cdecl*)();
    if (auto wine = reinterpret_cast<WineVersion>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "wine_get_version"))))
        name += std::string(" on Wine ") + wine();
    return name;
}

std::string CpuName() {
    int r[4] = {};
    __cpuid(r, int(0x80000000));
    if (uint32_t(r[0]) < 0x80000004) return "unknown";
    char brand[49] = {};
    for (int i = 0; i < 3; i++) {
        __cpuid(r, int(0x80000002 + i));
        std::memcpy(brand + i * 16, r, 16);
    }
    std::string s = brand;
    s.erase(0, s.find_first_not_of(' '));
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
}
#else
std::string WideToUtf8Simple(const wchar_t* w) {
    std::string out;
    if (!w) return out;
    for (; *w; ++w) {
        uint32_t cp = uint32_t(*w);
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

std::string OsVersion() {
    std::string distro = "Linux";
    if (std::ifstream f("/etc/os-release"); f) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("PRETTY_NAME=", 0) == 0) {
                distro = line.substr(12);
                if (distro.size() >= 2 && distro.front() == '"' && distro.back() == '"')
                    distro = distro.substr(1, distro.size() - 2);
                break;
            }
        }
    }
    utsname un{};
    if (uname(&un) == 0) {
        distro += std::string(" (") + un.sysname + " " + un.release + " " + un.machine + ")";
    }
    if (const char* deck = std::getenv("SteamDeck"); deck && std::strcmp(deck, "1") == 0) distro += " [Steam Deck]";
    if (std::getenv("GAMESCOPE_WAYLAND_DISPLAY")) distro += " [Gamescope]";
    return distro;
}

std::string CpuName() {
#ifdef __ANDROID__
    // ARM64 Android: the SoC name is in /proc/cpuinfo (Hardware / model name / Processor).
    if (std::ifstream f("/proc/cpuinfo"); f) {
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("Hardware", 0) == 0 || line.rfind("model name", 0) == 0 ||
                line.rfind("Processor", 0) == 0) {
                auto colon = line.find(':');
                if (colon != std::string::npos) {
                    std::string v = line.substr(colon + 1);
                    auto first = v.find_first_not_of(" \t");
                    if (first != std::string::npos) return v.substr(first);
                }
            }
        }
    }
    utsname un{};
    if (uname(&un) == 0) return std::string(un.machine);
    return "unknown";
#else
    unsigned int r[4] = {};
    __cpuid(0x80000000u, r[0], r[1], r[2], r[3]);
    if (r[0] < 0x80000004u) return "unknown";
    char brand[49] = {};
    for (unsigned int i = 0; i < 3; ++i) {
        __cpuid(0x80000002u + i, r[0], r[1], r[2], r[3]);
        std::memcpy(brand + i * 16, r, 16);
    }
    std::string s = brand;
    auto first = s.find_first_not_of(' ');
    if (first == std::string::npos) return "unknown";
    s.erase(0, first);
    s.erase(s.find_last_not_of(' ') + 1);
    return s;
#endif
}
#endif

}  // namespace

void LogSystem() {
    std::time_t now = std::time(nullptr);
    char date[32] = {};
    std::strftime(date, sizeof(date), "%Y-%m-%d %H:%M:%S", std::localtime(&now));
#ifdef _WIN32
    LOGR("%ls (%s), %s", kGame.title, IMAGE_XBE, date);
    LOGR("Path: %ls", ExeDir().c_str());
    LOGR("OS: %s", OsVersion().c_str());
    SYSTEM_INFO si{};
    GetNativeSystemInfo(&si);
    LOGR("CPU: %s (%lu threads)", CpuName().c_str(), si.dwNumberOfProcessors);
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    LOGR("RAM: %.1f GB", mem.ullTotalPhys / 1073741824.0);
    // one line per adapter, each monitor reports its own
    std::vector<std::string> seen;
    for (DWORD i = 0;; i++) {
        DISPLAY_DEVICEA dd{sizeof(dd)};
        if (!EnumDisplayDevicesA(nullptr, i, &dd, 0)) break;
        if (std::find(seen.begin(), seen.end(), dd.DeviceString) != seen.end()) continue;
        seen.emplace_back(dd.DeviceString);
        LOGR("GPU %zu: %s%s", seen.size(), dd.DeviceString, (dd.StateFlags & DISPLAY_DEVICE_PRIMARY_DEVICE) ? " (primary)" : "");
    }
#else
    LOGR("%s (%s), %s", WideToUtf8Simple(kGame.title).c_str(), IMAGE_XBE, date);
    LOGR("Path: %s", ExeDir().string().c_str());
    LOGR("OS: %s", OsVersion().c_str());
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    LOGR("CPU: %s (%ld threads)", CpuName().c_str(), ncpu > 0 ? ncpu : 1L);
    struct sysinfo si{};
    if (sysinfo(&si) == 0) {
        double gb = (double(si.totalram) * double(si.mem_unit)) / 1073741824.0;
        LOGR("RAM: %.1f GB", gb);
    }
    auto gpus = EnumerateGpuAdapters();
    for (size_t i = 0; i < gpus.size(); ++i) {
        LOGR("GPU %zu: %s (%s, %.0f MB VRAM)", i + 1, gpus[i].name.c_str(),
             gpus[i].is_software ? "software" : (gpus[i].likely_uma ? "iGPU/UMA" : "discrete"),
             gpus[i].dedicated_vram / 1048576.0);
    }
#endif
    Mode desk = Desktop();
    LOGR("Desktop: %ux%u", desk.width, desk.height);
    LogSettings();
}

}  // namespace app
