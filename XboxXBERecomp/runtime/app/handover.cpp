// A title may relaunch itself between the front end and a level (a quick reboot on the Xbox, a new process here).
// The old instance keeps its window up in kernel::Relaunch until this one has presented its first frames, so the
// kept picture stays on screen through the switch. Here the window is created hidden and opens at that point.
#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

#include <atomic>
#include <string>

#include "app/app.h"
#include "core/log.h"
#include "kernel/kernel.h"

namespace app {

namespace {
#ifdef _WIN32
HANDLE g_ready = nullptr;
#else
int g_ready_fd = -1;
#endif
std::atomic<bool> g_handing{false};
}  // namespace

bool StartHandover() {
#ifdef _WIN32
    g_ready = OpenEventW(EVENT_MODIFY_STATE, FALSE, kernel::HandoverEvent(GetCurrentProcessId()).c_str());
    g_handing = g_ready != nullptr;
#else
    std::wstring fifo_w = kernel::HandoverEvent(static_cast<unsigned long>(getpid()));
    std::string fifo(fifo_w.begin(), fifo_w.end());
    g_ready_fd = ::open(fifo.c_str(), O_WRONLY | O_NONBLOCK | O_CLOEXEC);
    g_handing = (g_ready_fd >= 0);
#endif
    if (g_handing) LOGI("handover: the previous instance waits for the first frames");
    return g_handing;
}

bool HandingOver() { return g_handing; }

void FinishHandover() {
    if (!g_handing.exchange(false)) return;
    OpenGameWindow(false);
#ifdef _WIN32
    SetEvent(g_ready);
    CloseHandle(g_ready);
#else
    if (g_ready_fd >= 0) {
        char done = 'R';
        (void)::write(g_ready_fd, &done, 1);
        ::close(g_ready_fd);
        g_ready_fd = -1;
    }
#endif
}

}  // namespace app
