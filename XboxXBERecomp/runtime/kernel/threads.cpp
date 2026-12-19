#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <utility>
#include <vector>

#include "app/app.h"
#include "kernel/kernel.h"

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <cerrno>
#include <ctime>
#include <fstream>
#include <pthread.h>
#include <sched.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

namespace kernel {

namespace {

#ifdef _WIN32
struct AutoHighResTimer {
    HANDLE h = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    ~AutoHighResTimer() {
        if (h) ::CloseHandle(h);
    }
};

DWORD_PTR SelectGuestCoreMask() {
    static std::once_flag once;
    static DWORD_PTR cached_mask = DWORD_PTR(1);
    std::call_once(once, [] {
        DWORD_PTR proc_mask = 0, sys_mask = 0;
        if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask) || !proc_mask) {
            cached_mask = DWORD_PTR(1);
            app::SetGuestCoreInfo(0, uint64_t(cached_mask));
            LOGR("threads: single_core_guest pinned to fallback logical CPU 0 (mask 0x1)");
            return;
        }
        auto lsb = [](DWORD_PTR m) -> DWORD_PTR { return m & (~m + 1); };
        auto bit_index = [](DWORD_PTR m) -> uint32_t {
            return m ? uint32_t(std::countr_zero(uint64_t(m))) : 0u;
        };
        if (std::popcount(uint64_t(proc_mask)) == 1) {
            cached_mask = proc_mask;
            uint32_t idx = bit_index(cached_mask);
            app::SetGuestCoreInfo(idx, uint64_t(cached_mask));
            LOGR("threads: single_core_guest pinned to logical CPU %u (mask 0x%llX, proc_mask=0x%llX)",
                 idx, (unsigned long long)cached_mask, (unsigned long long)proc_mask);
            return;
        }

        DWORD_PTR chosen = 0;
        uint8_t chosen_eff = 0;
        DWORD len = 0;
        GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
        if (len > 0) {
            std::vector<uint8_t> buf(len);
            if (GetLogicalProcessorInformationEx(
                    RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(buf.data()),
                    &len)) {
                struct Cand {
                    DWORD_PTR bit = 0;
                    uint32_t idx = 0;
                    uint8_t eff = 0;
                    bool shares_cpu0 = false;
                };
                std::vector<Cand> cands;
                uint8_t max_eff = 0;
                for (DWORD off = 0; off + sizeof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX) <= len;) {
                    auto* info = reinterpret_cast<const SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX*>(buf.data() + off);
                    if (info->Size == 0) break;
                    if (info->Relationship == RelationProcessorCore && info->Processor.GroupCount >= 1 &&
                        info->Processor.GroupMask[0].Group == 0) {
                        DWORD_PTR cmask = info->Processor.GroupMask[0].Mask;
                        DWORD_PTR avail = cmask & proc_mask;
                        if (avail != 0) {
                            DWORD_PTR b = lsb(avail);
                            uint8_t eff = info->Processor.EfficiencyClass;
                            if (eff > max_eff) max_eff = eff;
                            cands.push_back({b, bit_index(b), eff, (cmask & DWORD_PTR(1)) != 0});
                        }
                    }
                    off += info->Size;
                }
                std::vector<Cand> top;
                for (const Cand& c : cands)
                    if (c.eff == max_eff) top.push_back(c);
                bool has_non_cpu0 = false;
                for (const Cand& c : top)
                    if (!c.shares_cpu0) has_non_cpu0 = true;
                uint32_t best_idx = UINT32_MAX;
                for (const Cand& c : top) {
                    if (has_non_cpu0 && c.shares_cpu0) continue;
                    if (c.idx < best_idx) {
                        best_idx = c.idx;
                        chosen = c.bit;
                        chosen_eff = c.eff;
                    }
                }
            }
        }
        if (!chosen) {
            DWORD_PTR non0 = proc_mask & ~DWORD_PTR(1);
            if (std::popcount(uint64_t(proc_mask)) >= 4 && (proc_mask & ~DWORD_PTR(3)) != 0) {
                chosen = lsb(proc_mask & ~DWORD_PTR(3));
            } else if (non0 != 0) {
                chosen = lsb(non0);
            } else {
                chosen = lsb(proc_mask);
            }
        }
        cached_mask = chosen;
        uint32_t idx = bit_index(cached_mask);
        app::SetGuestCoreInfo(idx, uint64_t(cached_mask));
        LOGR("threads: single_core_guest pinned to logical CPU %u (mask 0x%llX, eff=%u, proc_mask=0x%llX)",
             idx, (unsigned long long)cached_mask, unsigned(chosen_eff), (unsigned long long)proc_mask);
    });
    return cached_mask;
}
#else
bool SiblingListContainsZero(const std::string& list) {
    size_t i = 0;
    while (i < list.size()) {
        while (i < list.size() && (list[i] == ',' || list[i] == ' ' || list[i] == '\n' || list[i] == '\r')) ++i;
        if (i >= list.size()) break;
        char* end = nullptr;
        long lo = std::strtol(list.c_str() + i, &end, 10);
        if (end == list.c_str() + i) break;
        long hi = lo;
        if (*end == '-') {
            char* end2 = nullptr;
            hi = std::strtol(end + 1, &end2, 10);
            end = end2;
        }
        if (lo <= 0 && 0 <= hi) return true;
        i = size_t(end - list.c_str());
    }
    return false;
}

uint32_t SelectGuestCoreCpu() {
    static std::once_flag once;
    static uint32_t cached_cpu = 0;
    std::call_once(once, [] {
        cpu_set_t proc_set;
        CPU_ZERO(&proc_set);
        if (sched_getaffinity(0, sizeof(proc_set), &proc_set) != 0) {
            cached_cpu = 0;
            app::SetGuestCoreInfo(0, 1ull);
            LOGR("threads: single_core_guest pinned to fallback logical CPU 0 (mask 0x1)");
            return;
        }
        struct Cand {
            uint32_t cpu = 0;
            uint64_t max_freq = 0;
            bool shares_cpu0 = false;
        };
        std::vector<Cand> cands;
        for (uint32_t c = 0; c < CPU_SETSIZE; ++c) {
            if (!CPU_ISSET(c, &proc_set)) continue;
            Cand item;
            item.cpu = c;
            item.shares_cpu0 = (c == 0);
            char path[128];
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/topology/thread_siblings_list", c);
            if (std::ifstream f(path); f) {
                std::string line;
                if (std::getline(f, line) && SiblingListContainsZero(line)) item.shares_cpu0 = true;
            }
            std::snprintf(path, sizeof(path), "/sys/devices/system/cpu/cpu%u/cpufreq/cpuinfo_max_freq", c);
            if (std::ifstream f(path); f) {
                f >> item.max_freq;
            }
            cands.push_back(item);
        }
        if (cands.empty()) {
            cached_cpu = 0;
            app::SetGuestCoreInfo(0, 1ull);
            return;
        }
        uint64_t best_freq = 0;
        for (const Cand& c : cands) best_freq = std::max(best_freq, c.max_freq);
        std::vector<Cand> top;
        for (const Cand& c : cands)
            if (c.max_freq == best_freq) top.push_back(c);
        bool has_non_cpu0 = false;
        for (const Cand& c : top)
            if (!c.shares_cpu0) has_non_cpu0 = true;
        uint32_t chosen = top.front().cpu;
        for (const Cand& c : top) {
            if (has_non_cpu0 && c.shares_cpu0) continue;
            chosen = c.cpu;
            break;
        }
        cached_cpu = chosen;
        uint64_t mask = chosen < 64 ? (1ull << chosen) : 0ull;
        app::SetGuestCoreInfo(chosen, mask);
        LOGR("threads: single_core_guest pinned to logical CPU %u (mask 0x%llX, max_freq=%llu kHz)",
             chosen, (unsigned long long)mask, (unsigned long long)best_freq);
    });
    return cached_cpu;
}
#endif

thread_local ThreadRef t_current;
std::mutex g_threads_lock;
std::vector<ThreadRef> g_threads;
std::unordered_map<Thread*, int> g_rel_prio;  // protected by g_threads_lock
std::atomic<uint32_t> g_next_id{0x10};
std::atomic<uint32_t> g_main_guest_tid{0};
std::atomic<uint32_t> g_main_host_tid{0};
std::atomic<int> g_main_rel_prio{0};
std::atomic<uint64_t> g_last_frame_progress_ns{0};
std::atomic<bool> g_main_boosted{false};

uint64_t SteadyNowNs() {
    return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now().time_since_epoch())
                        .count());
}

#ifdef _WIN32
void ApplyWinPriority(uint32_t host_tid, uint32_t guest_id, int prio) {
    if (!host_tid) return;
    int win_prio = THREAD_PRIORITY_NORMAL;
    if (app::kGame.single_core_guest) {
        // Strict monotonic Xbox priority hierarchy on the pinned single guest core:
        //   prio >= +2 (+2 HIGHEST, +16 TIME_CRITICAL) -> TIME_CRITICAL (15)
        //   prio == +1 (e.g. Surreal SRSC streaming worker) -> HIGHEST (10)
        //   prio ==  0 main guest thread (active frame progress) -> ABOVE_NORMAL (9)
        //   prio ==  0 unboosted main / background guest worker -> NORMAL (8)
        //   prio == -1 -> BELOW_NORMAL (7), <= -2 -> LOWEST (6), <= -15 -> IDLE (1)
        // Keep NT dynamic priority boost disabled on all single-core guest threads so wait
        // completions on the main thread never temporarily boost it above +1 streaming workers.
        if (prio >= 2) {
            win_prio = THREAD_PRIORITY_TIME_CRITICAL;
        } else if (prio == 1) {
            win_prio = THREAD_PRIORITY_HIGHEST;
        } else if (prio == 0) {
            bool is_main = (guest_id != 0 && guest_id == g_main_guest_tid.load(std::memory_order_acquire));
            bool boosted = is_main && g_main_boosted.load(std::memory_order_acquire);
            win_prio = boosted ? THREAD_PRIORITY_ABOVE_NORMAL : THREAD_PRIORITY_NORMAL;
        } else if (prio == -1) {
            win_prio = THREAD_PRIORITY_BELOW_NORMAL;
        } else if (prio <= -15) {
            win_prio = THREAD_PRIORITY_IDLE;
        } else {
            win_prio = THREAD_PRIORITY_LOWEST;
        }
    } else {
        if (prio >= 2) win_prio = THREAD_PRIORITY_TIME_CRITICAL;
        else if (prio == 1) win_prio = THREAD_PRIORITY_HIGHEST;
        else if (prio == -1) win_prio = THREAD_PRIORITY_BELOW_NORMAL;
        else if (prio <= -15) win_prio = THREAD_PRIORITY_IDLE;
        else if (prio <= -2) win_prio = THREAD_PRIORITY_LOWEST;
    }
    if (HANDLE h = OpenThread(THREAD_SET_INFORMATION, FALSE, host_tid)) {
        SetThreadPriority(h, win_prio);
        if (app::kGame.single_core_guest) SetThreadPriorityBoost(h, TRUE);
        ::CloseHandle(h);
    }
}
#else
std::atomic<int> g_linux_nice_shift{0};

int LinuxNiceForPrio(int prio, int shift, bool is_main, bool main_boosted) {
    if (app::kGame.single_core_guest) {
        if (shift > 0) {
            // Unprivileged Linux (no CAP_SYS_NICE): keep prio >= +1 workers and the main thread
            // at nice 0 (never penalize +1 streaming workers behind main, and keep main at nice 0
            // so child pthreads spawned by main do not inherit a raised nice ceiling).
            if (prio >= 1 || is_main) return 0;
            if (prio == 0) return std::min(shift, 19);
            if (prio == -1) return std::min(shift * 2, 19);
            if (prio <= -15) return 19;
            return std::min(shift * 3, 19);
        }
        // Privileged Linux: strict Xbox ordering (-8 < -5 < -2 < 0 < 5 < 10 < 19)
        if (prio >= 2) return -8;
        if (prio == 1) return -5;
        if (prio == 0) return (is_main && main_boosted) ? -2 : 0;
        if (prio == -1) return 5;
        if (prio <= -15) return 19;
        return 10;
    }
    if (shift > 0) {
        if (prio >= 1) return 0;
        if (prio == 0) return shift;
        if (prio == -1) return shift + 5;
        if (prio <= -15) return 19;
        return std::min(shift + 10, 19);
    }
    if (prio >= 2) return -8;
    if (prio == 1) return -5;
    if (prio == -1) return 5;
    if (prio <= -15) return 19;
    if (prio <= -2) return 10;
    return 0;
}

void ReapplyAllLinuxPriorities(int shift) {
    uint32_t main_id = g_main_guest_tid.load(std::memory_order_acquire);
    bool main_boosted = g_main_boosted.load(std::memory_order_acquire);
    struct Item {
        uint32_t htid;
        int prio;
        bool is_main;
    };
    std::vector<Item> items;
    {
        std::lock_guard<std::mutex> lock(g_threads_lock);
        for (const ThreadRef& r : g_threads) {
            if (!r) continue;
            uint32_t otid = r->host_tid.load(std::memory_order_acquire);
            if (!otid) continue;
            auto it = g_rel_prio.find(r.get());
            int oprio = (it != g_rel_prio.end()) ? it->second : r->priority;
            items.push_back({otid, oprio, r->id == main_id});
        }
    }
    for (const Item& it : items) {
        (void)setpriority(PRIO_PROCESS, id_t(it.htid), LinuxNiceForPrio(it.prio, shift, it.is_main, main_boosted));
    }
}
#endif

void SetMainGuestThreadBoosted(bool boosted) {
    if (!app::kGame.single_core_guest) return;
    bool prev = g_main_boosted.exchange(boosted, std::memory_order_acq_rel);
    if (prev == boosted) return;
    uint32_t htid = g_main_host_tid.load(std::memory_order_acquire);
    uint32_t gtid = g_main_guest_tid.load(std::memory_order_acquire);
    int mprio = g_main_rel_prio.load(std::memory_order_acquire);
    if (!htid || !gtid) return;
#ifdef _WIN32
    ApplyWinPriority(htid, gtid, mprio);
#else
    int shift = g_linux_nice_shift.load(std::memory_order_acquire);
    if (shift > 0) return;  // unprivileged Linux keeps main guest thread at nice 0
    int nice_val = LinuxNiceForPrio(mprio, shift, true, boosted);
    if (setpriority(PRIO_PROCESS, id_t(htid), nice_val) != 0 && boosted && nice_val < 0 &&
        (errno == EACCES || errno == EPERM)) {
        constexpr int kFallbackShift = 4;
        if (g_linux_nice_shift.exchange(kFallbackShift, std::memory_order_acq_rel) == 0) {
            LOGI("threads: unprivileged setpriority(%d) denied (errno=%d); shifting background guest threads to nice +%d/+%d/+%d",
                 nice_val, errno, kFallbackShift, kFallbackShift * 2, std::min(kFallbackShift * 3, 19));
        }
        ReapplyAllLinuxPriorities(kFallbackShift);
    }
#endif
}

// guest structures per thread
constexpr uint32_t kKpcrSize = 0x400;
constexpr uint32_t kEthreadSize = 0x200;

void SetupGuestBlocks(Thread& t, uint32_t stack_size, uint32_t tls_size) {
    stack_size = std::max<uint32_t>(stack_size, 0x10000);
    tls_size = (tls_size + 3) & ~3u;
    t.stack_top = mem::AllocStack(stack_size + tls_size + 0x1000);
    t.stack_size = stack_size;
    t.kpcr = mem::AllocSystem(kKpcrSize, 64);
    t.ethread = mem::AllocSystem(kEthreadSize, 64);
    // TLS sits at the top of the stack: StackBase + tls_index * 4 must equal TlsData
    t.tls = t.stack_top - tls_size;
    uint32_t k = t.kpcr;
    W32(k + 0x00, 0xFFFFFFFF);                  // NtTib.ExceptionList
    W32(k + 0x04, t.stack_top);                 // NtTib.StackBase
    W32(k + 0x08, t.stack_top - stack_size);    // NtTib.StackLimit
    W32(k + 0x18, k);                           // NtTib.Self
    W32(k + 0x1C, k);                           // SelfPcr
    W32(k + 0x20, k + 0x28);                    // Prcb
    G<uint8_t>(k + 0x24) = 0;                   // Irql
    W32(k + 0x28, t.ethread);                   // PrcbData.CurrentThread
    uint32_t e = t.ethread;
    G<uint8_t>(e + 0) = 6;                      // dispatcher type ThreadObject
    G<uint8_t>(e + 2) = uint8_t(kEthreadSize / 4);  // Header.Size in dwords
    W32(e + 0x1C, t.stack_top);                 // KTHREAD.StackBase
    W32(e + 0x20, t.stack_top - stack_size);    // KTHREAD.StackLimit
    W32(e + 0x28, t.tls);                       // KTHREAD.TlsData
    W32(e + 0x12C, t.id);                       // ETHREAD.UniqueThread
}

void InitContext(Thread& t, X86Context& ctx) {
    std::memset(&ctx, 0, sizeof(ctx));
    ctx.esp = (t.tls & ~15u) - 16;
    ctx.fs_base = t.kpcr;
    ctx.fcw = 0x27F;  // x87 53 bit precision, exceptions masked
    ctx.mxcsr = 0x1F80;  // SSE exceptions masked, round to nearest
    ctx.thread_handle = 0;
    t.ctx = &ctx;
}

void Register(const ThreadRef& t) {
    std::lock_guard<std::mutex> lock(g_threads_lock);
    g_threads.push_back(t);
    g_rel_prio[t.get()] = t->priority;
    if (g_main_guest_tid.load(std::memory_order_relaxed) == 0) {
        g_main_guest_tid.store(t->id, std::memory_order_release);
        g_main_rel_prio.store(t->priority, std::memory_order_release);
    }
}

void Unregister(Thread* t) {
    std::lock_guard<std::mutex> lock(g_threads_lock);
    g_threads.erase(std::remove_if(g_threads.begin(), g_threads.end(), [t](const ThreadRef& r) { return r.get() == t; }),
                    g_threads.end());
    g_rel_prio.erase(t);
    // Clear g_main_* atomically under g_threads_lock if an early bootstrap thread (e.g. XAPI
    // XapiInitProcess thread 0x10) exits after spawning the real main game thread (0x14).
    if (t->id != 0 && g_main_guest_tid.load(std::memory_order_relaxed) == t->id) {
        g_main_guest_tid.store(0, std::memory_order_release);
        g_main_host_tid.store(0, std::memory_order_release);
        g_main_rel_prio.store(0, std::memory_order_release);
        g_main_boosted.store(false, std::memory_order_release);
    }
}

void MarkExited(Thread& t, uint32_t code) {
    t.exit_code = code;
    std::lock_guard<std::mutex> lock(DispatchLock());
    SetSignal(t, 1);
    SignalChanged();
}

void NameHostThread(const char* name) {
#ifdef _WIN32
    wchar_t w[64];
    size_t i = 0;
    for (; name[i] && i < 63; i++) w[i] = wchar_t(name[i]);
    w[i] = 0;
    using Fn = HRESULT(WINAPI*)(HANDLE, PCWSTR);
    static Fn set = reinterpret_cast<Fn>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "SetThreadDescription")));
    if (set) set(GetCurrentThread(), w);
#else
    char buf[16];
    std::snprintf(buf, sizeof(buf), "%.15s", name ? name : "");
    pthread_setname_np(pthread_self(), buf);
#endif
}

// recompiled code nests host frames as deep as the guest's calls, give it room
void Spawn(std::function<void()> fn) {
    auto* f = new std::function<void()>(std::move(fn));
#ifdef _WIN32
    auto entry = [](void* p) -> DWORD {
        std::unique_ptr<std::function<void()>> g(static_cast<std::function<void()>*>(p));
        (*g)();
        return 0;
    };
    HANDLE h = ::CreateThread(nullptr, 64u << 20, entry, f, STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr);
    if (h) ::CloseHandle(h);
#else
    auto entry = [](void* p) -> void* {
        std::unique_ptr<std::function<void()>> g(static_cast<std::function<void()>*>(p));
        (*g)();
        return nullptr;
    };
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_setstacksize(&attr, 64u << 20);
    pthread_attr_setdetachstate(&attr, PTHREAD_CREATE_DETACHED);
    pthread_t tid{};
    int rc = pthread_create(&tid, &attr, entry, f);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
        LOGE("threads: pthread_create failed (%d)", rc);
        delete f;
    }
#endif
}

}  // namespace

Thread* Current() { return t_current.get(); }
ThreadRef CurrentRef() { return t_current; }
X86Context& CurrentContext() { return *t_current->ctx; }

std::vector<ThreadRef> Threads() {
    std::lock_guard<std::mutex> lock(g_threads_lock);
    return g_threads;
}

struct StartInfo {
    uint32_t system_routine, start_routine, start_context;
};
static std::unordered_map<Thread*, StartInfo> g_start;
static std::mutex g_start_lock;

ThreadRef CreateThread(uint32_t stack_size, uint32_t tls_size, uint32_t system_routine, uint32_t start_routine,
                       uint32_t start_context, bool suspended) {
    auto t = std::make_shared<Thread>();
    t->id = g_next_id.fetch_add(4);
    SetupGuestBlocks(*t, stack_size, tls_size);
    Bind(t, t->ethread);
    if (suspended) t->suspend = 1;
    std::lock_guard<std::mutex> lock(g_start_lock);
    g_start[t.get()] = {system_routine, start_routine, start_context};
    return t;
}

void ApplyThreadPriority(Thread& t, int prio) {
    {
        std::lock_guard<std::mutex> lock(g_threads_lock);
        g_rel_prio[&t] = prio;
        if (t.id != 0 && g_main_guest_tid.load(std::memory_order_relaxed) == t.id) {
            g_main_rel_prio.store(prio, std::memory_order_release);
        }
    }
    uint32_t tid = t.host_tid.load(std::memory_order_acquire);
    if (!tid) return;
#ifdef _WIN32
    ApplyWinPriority(tid, t.id, prio);
#else
    int shift = g_linux_nice_shift.load(std::memory_order_acquire);
    bool is_main = (t.id == g_main_guest_tid.load(std::memory_order_acquire));
    bool main_boosted = g_main_boosted.load(std::memory_order_acquire);
    int nice_val = LinuxNiceForPrio(prio, shift, is_main, main_boosted);
    if (setpriority(PRIO_PROCESS, id_t(tid), nice_val) != 0) {
        const int err = errno;
        if (shift == 0 && nice_val < 0 && (err == EACCES || err == EPERM)) {
            int fallback_shift = app::kGame.single_core_guest ? 4 : 8;
            int prev = g_linux_nice_shift.exchange(fallback_shift, std::memory_order_acq_rel);
            if (prev == 0) {
                LOGI("threads: unprivileged setpriority(%d) denied (errno=%d); shifting guest threads to fallback nice tier (+%d)",
                     nice_val, err, fallback_shift);
            }
            ReapplyAllLinuxPriorities(fallback_shift);
        }
    }
#endif
}

void NotifyGuestFrameProgress() {
    if (!app::kGame.single_core_guest) return;
    g_last_frame_progress_ns.store(SteadyNowNs(), std::memory_order_release);
    Thread* cur = Current();
    if (!cur) return;

    // Fast path: g_main_guest_tid is already bound to cur->id (zero locks / zero RMWs per frame).
    // Slow path: authoritatively bind g_main_* under g_threads_lock (serialized with Register/Unregister).
    uint32_t cur_htid = cur->host_tid.load(std::memory_order_acquire);
    if (g_main_guest_tid.load(std::memory_order_acquire) != cur->id) {
        ThreadRef prev_ref;
        int prev_prio = 0;
        int cur_prio = cur->priority;
        bool switched = false;
        {
            std::lock_guard<std::mutex> lock(g_threads_lock);
            uint32_t prev_gtid = g_main_guest_tid.load(std::memory_order_relaxed);
            if (prev_gtid != cur->id) {
                switched = true;
                auto it_cur = g_rel_prio.find(cur);
                if (it_cur != g_rel_prio.end()) cur_prio = it_cur->second;
                if (prev_gtid != 0) {
                    for (const ThreadRef& r : g_threads) {
                        if (r && r->id == prev_gtid) {
                            prev_ref = r;
                            auto it_prev = g_rel_prio.find(r.get());
                            prev_prio = (it_prev != g_rel_prio.end()) ? it_prev->second : r->priority;
                            break;
                        }
                    }
                }
                g_main_guest_tid.store(cur->id, std::memory_order_release);
                g_main_host_tid.store(cur_htid, std::memory_order_release);
                g_main_rel_prio.store(cur_prio, std::memory_order_release);
                g_main_boosted.store(true, std::memory_order_release);
            }
        }
        if (switched) {
            if (prev_ref) {
                ApplyThreadPriority(*prev_ref, prev_prio);
            }
            ApplyThreadPriority(*cur, cur_prio);
            return;
        }
    }

    if (cur_htid && g_main_host_tid.load(std::memory_order_acquire) != cur_htid) {
        std::lock_guard<std::mutex> lock(g_threads_lock);
        if (g_main_guest_tid.load(std::memory_order_relaxed) == cur->id) {
            g_main_host_tid.store(cur_htid, std::memory_order_release);
        }
    }
    if (!g_main_boosted.load(std::memory_order_acquire)) {
        SetMainGuestThreadBoosted(true);
    }
}

void TickGuestPriorityWatchdog() {
    if (!app::kGame.single_core_guest) return;
    if (!g_main_boosted.load(std::memory_order_acquire)) return;
    uint64_t last = g_last_frame_progress_ns.load(std::memory_order_acquire);
    if (last != 0 && SteadyNowNs() - last > 25'000'000ull) {
        SetMainGuestThreadBoosted(false);
    }
}

void StartThread(ThreadRef t) {
    Register(t);
    Spawn([t] {
        t_current = t;
#ifdef _WIN32
        uint32_t htid = GetCurrentThreadId();
        t->host_tid.store(htid, std::memory_order_release);
        if (app::kGame.single_core_guest) {
            DWORD_PTR mask = SelectGuestCoreMask();
            if (!SetThreadAffinityMask(GetCurrentThread(), mask)) {
                LOGW("threads: SetThreadAffinityMask(0x%llX) failed (err=%lu)", (unsigned long long)mask, GetLastError());
            }
            // Disable Windows dynamic priority boost on all single-core guest threads so strict
            // Xbox relative priority ordering is never inverted by NT wait boosts.
            SetThreadPriorityBoost(GetCurrentThread(), TRUE);
        }
#else
        uint32_t htid = uint32_t(syscall(SYS_gettid));
        t->host_tid.store(htid, std::memory_order_release);
        if (app::kGame.single_core_guest) {
            uint32_t cpu = SelectGuestCoreCpu();
            cpu_set_t set;
            CPU_ZERO(&set);
            CPU_SET(cpu, &set);
#ifdef __ANDROID__
            // bionic has no pthread_setaffinity_np; the raw syscall works for the calling thread.
            if (int rc = sched_setaffinity(0, sizeof(set), &set); rc != 0) {
                LOGW("threads: sched_setaffinity(cpu=%u) failed (%d)", cpu, rc);
            }
#else
            if (int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set); rc != 0) {
                LOGW("threads: pthread_setaffinity_np(cpu=%u) failed (%d)", cpu, rc);
            }
#endif
        }
#endif
        {
            int rel_prio = t->priority;
            {
                std::lock_guard<std::mutex> lock(g_threads_lock);
                if (g_main_guest_tid.load(std::memory_order_relaxed) == t->id) {
                    g_main_host_tid.store(htid, std::memory_order_release);
                }
                auto it = g_rel_prio.find(t.get());
                if (it != g_rel_prio.end()) rel_prio = it->second;
            }
#ifdef _WIN32
            if (app::kGame.single_core_guest || rel_prio != 0) ApplyThreadPriority(*t, rel_prio);
#else
            ApplyThreadPriority(*t, rel_prio);
#endif
        }
        char name[32];
        std::snprintf(name, sizeof(name), "guest %X", t->id);
        NameHostThread(name);
        X86Context ctx;
        InitContext(*t, ctx);
        {
            std::unique_lock<std::mutex> lock(t->apc_lock);
            t->resume_cv.wait(lock, [&] { return t->suspend.load() <= 0; });
        }
        StartInfo si;
        {
            std::lock_guard<std::mutex> lock(g_start_lock);
            si = g_start[t.get()];
            g_start.erase(t.get());
        }
        LOGI("thread %X starts at %08X (%08X, %08X)", t->id, si.system_routine ? si.system_routine : si.start_routine,
             si.start_routine, si.start_context);
        uint32_t code;
        if (si.system_routine)
            code = CallGuest(ctx, si.system_routine, {si.start_routine, si.start_context});
        else
            code = CallGuest(ctx, si.start_routine, {si.start_context});
        LOGI("thread %X returned %08X", t->id, code);
        MarkExited(*t, code);
        Unregister(t.get());
        t_current.reset();
    });
}

void StartHostThread(const char* name, std::function<void(X86Context&)> fn) {
    auto t = std::make_shared<Thread>();
    t->id = g_next_id.fetch_add(4);
    SetupGuestBlocks(*t, 0x20000, 0x100);
    Bind(t, t->ethread);
    std::string n = name;
    Spawn([t, fn, n] {
        t_current = t;
        NameHostThread(n.c_str());
        X86Context ctx;
        InitContext(*t, ctx);
        fn(ctx);
        t_current.reset();
    });
}

void ExitThread(uint32_t code) {
    Thread* t = Current();
    if (t) {
        LOGI("thread %X exits with %08X", t->id, code);
        MarkExited(*t, code);
        Unregister(t);
    }
    t_current.reset();
#ifdef _WIN32
    ::ExitThread(code);
#else
    pthread_exit(nullptr);
#endif
}

void Resume(Thread& t) {
    std::lock_guard<std::mutex> lock(t.apc_lock);
    if (t.suspend > 0) t.suspend--;
    t.resume_cv.notify_all();
}

uint32_t Suspend(Thread& t) {
    uint32_t prev = uint32_t(t.suspend++);
    if (&t == Current()) SuspendPoint();
    return prev;
}

void SuspendPoint() {
    Thread* t = Current();
    if (!t || t->suspend.load() <= 0) return;
    std::unique_lock<std::mutex> lock(t->apc_lock);
    t->resume_cv.wait(lock, [&] { return t->suspend.load() <= 0; });
}

void QueueApc(Thread& t, uint32_t routine, uint32_t a1, uint32_t a2, uint32_t a3) {
    {
        std::lock_guard<std::mutex> lock(t.apc_lock);
        t.apcs.push_back({routine, a1, a2, a3});
    }
    std::lock_guard<std::mutex> lock(DispatchLock());
    SignalChanged();
}

bool RunApcs(Thread& t) {
    bool ran = false;
    for (;;) {
        std::array<uint32_t, 4> a;
        {
            std::lock_guard<std::mutex> lock(t.apc_lock);
            if (t.apcs.empty()) break;
            a = t.apcs.front();
            t.apcs.pop_front();
        }
        CallGuest(*t.ctx, a[0], {a[1], a[2], a[3]});
        ran = true;
    }
    return ran;
}

void SleepHighResUs(int64_t us) {
#ifdef _WIN32
    thread_local AutoHighResTimer timer;
    if (timer.h && us > 0) {
        LARGE_INTEGER due{};
        due.QuadPart = -us * 10LL;
        if (SetWaitableTimerEx(timer.h, &due, 0, nullptr, nullptr, nullptr, 0)) {
            WaitForSingleObject(timer.h, INFINITE);
            return;
        }
    }
    std::this_thread::sleep_for(std::chrono::microseconds(us > 0 ? us : 500));
#else
    int64_t clamped = us > 0 ? us : 500;
    timespec req{time_t(clamped / 1000000), long((clamped % 1000000) * 1000)};
    while (clock_nanosleep(CLOCK_MONOTONIC, 0, &req, &req) == EINTR) {
    }
#endif
}

}  // namespace kernel
