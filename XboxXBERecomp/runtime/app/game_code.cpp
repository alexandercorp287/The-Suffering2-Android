// The recompiled game code is built on the player's PC, so a release carries none of it: xbe_recomp translates each
// xbe of GameInfo::images to C++, clang compiles that and lld links it into <exe>.dll (Win64) or lib<exe>.so (Linux)
// beside the executables, all from the compiler folder. The first start does this behind a progress window. Finished
// objects are kept, so a closed window or a crash loses only the files in progress and the next start carries on.
#if defined(__ANDROID__)
// Android: the recompiled game code is compiled into this shared library at APK build time.
#include <filesystem>

#include "app/app.h"
#include "core/log.h"

namespace dispatch {
bool Load(const std::filesystem::path& dll);
}

namespace app {

uint32_t RecommendedCompileJobs() { return 2; }

bool PrepareGameCode(const GameFiles& /*game*/) {
    if (!dispatch::Load(std::filesystem::path{})) {
        LOGE("Game code: the recompiled code tables are missing");
        return false;
    }
    return true;
}

}  // namespace app
#elif defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <xinput.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <fstream>
#include <string_view>
#include <thread>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "hook_exports.h"
#include "image_symbols.h"
#include "kernel/disc.h"
#include "xbe/xbe.h"

extern const char kImageSha1[];  // the xbe build.bat recompiled into this executable, written by CMake

namespace dispatch {
bool Load(const std::filesystem::path& dll);  // cpu/dispatch.cpp
}

namespace app {

namespace {

namespace fs = std::filesystem;

// an executable and the xbe recompiled into it, from GameInfo::images, with the config that names that xbe
struct Image {
    std::wstring exe;
    std::string xbe;
    fs::path config;
};

// as CMakePresets.json and CMakeLists.txt compile it for build.bat
constexpr wchar_t kClangFlags[] =
    L"-target x86_64-pc-windows-msvc -fms-compatibility-version=19.40 -std=c++20 -O2 -march=x86-64-v2 "
    L"-fno-strict-aliasing -DNDEBUG -DX86_GAME_CODE -nostdinc -nostdinc++ -w";
constexpr wchar_t kLinkFlags[] = L"/dll /Brepro /noentry /nodefaultlib /machine:x64 /opt:noicf";
constexpr uint64_t kJobMemory = 768ull << 20;     // conservative peak for Wave-1 largest partitions under LLVM -O2
constexpr uint64_t kMaxOsReserve = 2048ull << 20; // keep up to 2 GiB free for OS + UMA VRAM + UI + AV
constexpr size_t kMaxCompileSlots = 16;           // diminishing returns above 16 for 65 partitions
constexpr uint64_t kDiskNeeded = 1ull << 30;      // both images' sources, objects and DLLs, with room to spare

// the window's colours
constexpr COLORREF kBackground = RGB(10, 11, 10);
constexpr COLORREF kText = RGB(227, 232, 219);
constexpr COLORREF kDim = RGB(145, 153, 138);
constexpr COLORREF kBarEmpty = RGB(28, 33, 26);
constexpr COLORREF kBarFull = RGB(145, 158, 130);

enum class Stage { Translating, Compiling, Linking, Ready };

// written by the build thread, read by the window
struct Progress {
    std::atomic<Stage> stage{Stage::Translating};
    std::atomic<uint64_t> bytes_done{0};
    std::atomic<uint64_t> bytes_total{0};
    std::atomic<uint32_t> files_done{0};
    std::atomic<uint32_t> files_total{0};
    std::atomic<uint32_t> first_wave{1};  // files compiled before the time left is worth showing
    std::atomic<int64_t> compile_start{0};  // steady clock ms
    std::atomic<bool> cancel{false};
};

Progress g_progress;
std::wstring g_failure;  // the step that failed, written by the build thread before it ends
HWND g_window = nullptr;
bool g_start = false;  // the player picked Start once the game was ready
bool g_delete_compiler = false;  // ticked on the ready page
uint64_t g_compiler_bytes = 0;
constexpr UINT kBuildDone = WM_APP + 1;

int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

fs::path CompilerDir() { return ExeDir() / "compiler"; }

uint32_t EntryOf(const std::vector<uint8_t>& xbe) {
    xbe::Image image;
    std::string error;
    return image.Parse(xbe, error) ? image.entry : 0;
}

// the config in compiler\config whose [xbe] path is this xbe; an included one has no path. Releases of one xbe each
// have a config, told apart by the entry point xbe_symbols wrote into it.
fs::path ConfigFor(const std::string& xbe, const std::vector<uint8_t>& data = {}) {
    uint32_t entry = data.empty() ? 0 : EntryOf(data);
    fs::path first;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(CompilerDir() / "config", ec)) {
        try {
            toml::table t = toml::parse_file(e.path().string());
            if (fs::path(t["xbe"]["path"].value_or(std::string())).filename() != xbe) continue;
            if (entry && t["xbe"]["entry"].value_or(int64_t(0)) == entry) return e.path();
            if (first.empty()) first = e.path();
        } catch (const toml::parse_error&) {
        }
    }
    return first;
}

std::vector<Image> Images() {
    std::vector<Image> images;
    for (auto& [xbe, exe] : kGame.images) {
        std::string name = exe;
        images.push_back({std::wstring(name.begin(), name.end()), xbe, ConfigFor(xbe)});
    }
    return images;
}

fs::path WorkDir(const Image& image) { return CompilerDir() / "work" / image.exe; }
fs::path CodeDll(const Image& image) { return ExeDir() / (image.exe + L".dll"); }
fs::path StampFile(const Image& image) { return WorkDir(image) / "built.txt"; }
std::wstring Quote(const fs::path& path) { return L"\"" + path.wstring() + L"\""; }
fs::path CompileLog() { return ExeDir() / "logs" / "compile.log"; }

// keeps the failed step for the message the player sees; false, to return
bool RecordFailure(const std::wstring& what) {
    g_failure = what;
    LOGE("Game code: %ls", what.c_str());
    return false;
}

// an image to build, with what its finished DLL is stamped with
struct Target {
    const Image* image = nullptr;
    std::vector<uint8_t> xbe;
    std::string stamp;
};

// a DLL serves the executable it was linked against and the xbe it was translated from
bool StampFor(const Image& image, const std::vector<uint8_t>& xbe, std::string& stamp) {
    WIN32_FILE_ATTRIBUTE_DATA exe{};
    fs::path path = ExeDir() / (image.exe + L".exe");
    if (!GetFileAttributesExW(path.c_str(), GetFileExInfoStandard, &exe)) return false;
    uint64_t size = (uint64_t(exe.nFileSizeHigh) << 32) | exe.nFileSizeLow;
    uint64_t time = (uint64_t(exe.ftLastWriteTime.dwHighDateTime) << 32) | exe.ftLastWriteTime.dwLowDateTime;
    stamp = std::to_string(size) + " " + std::to_string(time) + " " + Sha1(xbe);
    return true;
}

// build.bat's DLL has no stamp: it is current when newer than the executable it was linked against and the game is
// the release it was built from
bool Current(const Target& target) {
    std::error_code ec;
    fs::file_time_type built = fs::last_write_time(CodeDll(*target.image), ec);
    if (ec) return false;
    std::ifstream f(StampFile(*target.image));
    bool built_release = target.image->xbe != IMAGE_XBE || Sha1(target.xbe) == kImageSha1;
    if (!f) return built_release && built > fs::last_write_time(ExeDir() / (target.image->exe + L".exe"), ec);
    std::string line;
    return std::getline(f, line) && line == target.stamp;
}

// an image's xbe from the game in assets: the extracted file, else the mounted disc image
bool ReadXbe(const GameFiles& game, const char* name, std::vector<uint8_t>& out) {
    if (std::string_view(name) == IMAGE_XBE) {
        out = game.xbe;
        return true;
    }
    std::ifstream f(game.dir / name, std::ios::binary);
    if (f) {
        out.assign(std::istreambuf_iterator<char>(f), {});
        return true;
    }
    const kernel::Disc* disc = kernel::MountedDisc();
    return disc && disc->Load(name, out);
}

std::vector<Target> StaleTargets(const GameFiles& game, std::vector<Image>& images) {
    std::vector<Target> stale;
    for (Image& image : images) {
        Target target{&image, {}, {}};
        if (!ReadXbe(game, image.xbe.c_str(), target.xbe)) {
            LOGR("Game code: no %s in the game files, %ls is not built", image.xbe.c_str(), image.exe.c_str());
            continue;
        }
        image.config = ConfigFor(image.xbe, target.xbe);
        if (!StampFor(image, target.xbe, target.stamp) || Current(target)) continue;
        stale.push_back(std::move(target));
    }
    return stale;
}

// a source to compile and the object it makes
struct Job {
    fs::path source;
    fs::path object;
    uint64_t bytes = 0;
};

uint32_t PartitionCount(const Image& image) {
    try {
        toml::table t = toml::parse_file(image.config.string());
        return uint32_t(t["xbe"]["partitions"].value_or(int64_t(0)));
    } catch (const toml::parse_error&) {
        return 0;
    }
}

// the newest of what every object of an image is built from besides its own source
fs::file_time_type SharedInputsTime(const Image& image) {
    std::error_code ec;
    fs::file_time_type newest = fs::last_write_time(WorkDir(image) / "x86_recomp_shared.h", ec);
    newest = std::max(newest, fs::last_write_time(CompilerDir() / "clang.exe", ec));
    for (auto& e : fs::recursive_directory_iterator(CompilerDir() / "include", ec))
        newest = std::max(newest, e.last_write_time(ec));
    return newest;
}

// the image's sources whose object is missing or older than what it is built from
void AddJobs(const Image& image, std::vector<Job>& jobs) {
    fs::path work = WorkDir(image);
    std::vector<std::string> names{"x86_func_mapping"};
    for (uint32_t i = 0; i < PartitionCount(image); i++) names.push_back("x86_recomp." + std::to_string(i));
    fs::file_time_type shared = SharedInputsTime(image);
    for (const std::string& name : names) {
        Job job{work / (name + ".cpp"), work / (name + ".obj")};
        std::error_code ec;
        job.bytes = fs::file_size(job.source, ec);
        fs::file_time_type built = fs::last_write_time(job.object, ec);
        if (!ec && built > shared && built > fs::last_write_time(job.source, ec)) continue;
        jobs.push_back(std::move(job));
    }
}

size_t CliOrEnvCompileJobs() {
    if (const wchar_t* v = _wgetenv(L"XBE_COMPILE_JOBS"); v && *v) {
        int n = _wtoi(v);
        if (n > 0) return size_t(n);
    }
    const wchar_t* cmd = GetCommandLineW();
    if (!cmd) return 0;
    const wchar_t* p = cmd;
    while (*p) {
        while (*p && iswspace(*p)) ++p;
        if (!*p) break;
        std::wstring a;
        bool q = false;
        while (*p && (q || !iswspace(*p))) {
            if (*p == L'"') q = !q;
            else a.push_back(*p);
            ++p;
        }
        if (a == L"--compile-jobs") {
            while (*p && iswspace(*p)) ++p;
            int n = _wtoi(p);
            if (n > 0) return size_t(n);
        } else if (a.rfind(L"--compile-jobs=", 0) == 0) {
            int n = _wtoi(a.c_str() + 15);
            if (n > 0) return size_t(n);
        }
    }
    return 0;
}

// RAM- and commit-aware compiler concurrency: leaves OS/UMA headroom and 1-2 UI threads free
size_t ComputeCompileSlots() {
    if (size_t ov = CliOrEnvCompileJobs(); ov > 0) return std::clamp<size_t>(ov, 1, MAXIMUM_WAIT_OBJECTS);
    MEMORYSTATUSEX mem{sizeof(mem)};
    GlobalMemoryStatusEx(&mem);
    uint64_t reserve = std::clamp<uint64_t>(mem.ullTotalPhys / 4, 512ull << 20, kMaxOsReserve);
    uint64_t avail = std::min(mem.ullAvailPhys, mem.ullAvailPageFile);
    uint64_t usable = avail > reserve ? (avail - reserve) : 0;
    size_t by_memory = std::max<size_t>(1, size_t(usable / kJobMemory));
    size_t cpus = GetActiveProcessorCount(ALL_PROCESSOR_GROUPS);
    size_t by_cpu = cpus <= 2 ? 1 : (cpus <= 6 ? cpus - 1 : cpus - 2);
    return std::clamp<size_t>(std::min(by_memory, by_cpu), 1, kMaxCompileSlots);
}

// starts and waits on the build's processes; closing the job, or this process ending, ends them all
class Processes {
public:
    Processes() {
        job_ = CreateJobObjectW(nullptr, nullptr);
        JOBOBJECT_EXTENDED_LIMIT_INFORMATION limit{};
        limit.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
        SetInformationJobObject(job_, JobObjectExtendedLimitInformation, &limit, sizeof(limit));
        SECURITY_ATTRIBUTES inherit{sizeof(inherit), nullptr, TRUE};
        DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE;
        DWORD attributes = FILE_ATTRIBUTE_NORMAL;
        log_ = CreateFileW(CompileLog().c_str(), FILE_APPEND_DATA, share, &inherit, CREATE_ALWAYS, attributes, nullptr);
    }
    ~Processes() {
        CloseHandle(job_);
        if (log_ != INVALID_HANDLE_VALUE) CloseHandle(log_);
    }

    // null when it did not start; its output goes to logs\compile.log
    HANDLE Start(std::wstring command, const fs::path& dir) {
        STARTUPINFOW si{sizeof(si)};
        si.dwFlags = STARTF_USESTDHANDLES;
        si.hStdOutput = log_;
        si.hStdError = log_;
        PROCESS_INFORMATION pi{};
        DWORD flags = CREATE_NO_WINDOW | CREATE_SUSPENDED | BELOW_NORMAL_PRIORITY_CLASS;
        if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, flags, nullptr, dir.c_str(), &si, &pi)) {
            LOGE("game code: could not start %ls (%lu)", command.c_str(), GetLastError());
            return nullptr;
        }
        AssignProcessToJobObject(job_, pi.hProcess);
        ResumeThread(pi.hThread);
        CloseHandle(pi.hThread);
        return pi.hProcess;
    }

    // closes the process; 0 when it exited cleanly
    static DWORD ExitCode(HANDLE process) {
        DWORD code = 1;
        GetExitCodeProcess(process, &code);
        CloseHandle(process);
        return code;
    }
    static bool Succeeded(HANDLE process) { return ExitCode(process) == 0; }

    // false when cancelled, which ends every process of the build
    bool WaitAll(std::vector<HANDLE>& processes) {
        while (WaitForMultipleObjects(DWORD(processes.size()), processes.data(), TRUE, 250) == WAIT_TIMEOUT)
            if (g_progress.cancel) return Cancel();
        return true;
    }

    bool Cancel() {
        TerminateJobObject(job_, 1);
        return false;
    }

private:
    HANDLE job_ = nullptr;
    HANDLE log_ = INVALID_HANDLE_VALUE;
};

// xbe_recomp writes each image's C++ into its work folder, the images side by side
bool Translate(std::vector<Target>& targets, Processes& run) {
    std::vector<HANDLE> processes;
    for (Target& target : targets) {
        fs::path work = WorkDir(*target.image);
        fs::path xbe = work / target.image->xbe;
        std::ofstream(xbe, std::ios::binary).write(reinterpret_cast<const char*>(target.xbe.data()), target.xbe.size());
        std::wstring command = Quote(CompilerDir() / "xbe_recomp.exe") + L" " + Quote(target.image->config);
        command += L" " + Quote(xbe) + L" " + Quote(work) + L" --xdk " + Quote(CompilerDir() / "xdk");
        HANDLE process = run.Start(command, work);
        if (!process) return RecordFailure(L"xbe_recomp.exe could not be started.");
        processes.push_back(process);
    }
    if (!run.WaitAll(processes)) return false;
    bool ok = true;
    constexpr DWORD kDllNotFound = 0xC0000135;  // STATUS_DLL_NOT_FOUND, the process never started
    const wchar_t* missing_runtime = L"xbe_recomp.exe needs msvcp140.dll and vcruntime140.dll beside it in the compiler folder. Extract the whole release again, then start the game.";
    for (size_t i = 0; i < processes.size(); i++) {
        DWORD code = Processes::ExitCode(processes[i]);
        const std::string& xbe = targets[i].image->xbe;
        if (code == kDllNotFound) ok = RecordFailure(missing_runtime);
        else if (code) ok = RecordFailure(L"Translating " + std::wstring(xbe.begin(), xbe.end()) + L" failed.");
    }
    return ok;
}

std::wstring CompileCommand(const Job& job) {
    fs::path include = CompilerDir() / "include";
    std::wstring command = Quote(CompilerDir() / "clang.exe") + L" " + kClangFlags;
    command += L" -isystem " + Quote(include / "freestanding") + L" -I" + Quote(include) + L" -c ";
    return command + job.source.filename().wstring() + L" -o " + job.object.filename().wstring() + L".tmp";
}

// an object is written beside its final name and moved there once whole
bool FinishJob(const Job& job, HANDLE process) {
    std::wstring name = job.source.parent_path().filename().wstring() + L"\\" + job.source.filename().wstring();
    if (!Processes::Succeeded(process)) return RecordFailure(L"Compiling " + name + L" failed.");
    fs::path temp = job.object;
    temp += ".tmp";
    std::error_code ec;
    fs::rename(temp, job.object, ec);
    if (ec) return RecordFailure(L"Saving the compiled " + name + L" failed.");
    g_progress.bytes_done += job.bytes;
    g_progress.files_done++;
    return true;
}

// the biggest files first, as many at once as ComputeCompileSlots and live memory allow
bool Compile(std::vector<Job>& jobs, Processes& run) {
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.bytes > b.bytes; });
    size_t slots = ComputeCompileSlots();
    MEMORYSTATUSEX init_mem{sizeof(init_mem)};
    GlobalMemoryStatusEx(&init_mem);
    LOGR("Game code: compiling %zu files, %zu at a time (avail_phys=%llu MB, avail_commit=%llu MB)",
         jobs.size(), slots, (unsigned long long)(init_mem.ullAvailPhys >> 20),
         (unsigned long long)(init_mem.ullAvailPageFile >> 20));
    for (const Job& job : jobs) g_progress.bytes_total += job.bytes;
    g_progress.files_total = uint32_t(jobs.size());
    g_progress.first_wave = uint32_t(std::min(slots, jobs.size()));
    g_progress.compile_start = NowMs();
    g_progress.stage = Stage::Compiling;

    std::vector<HANDLE> running;
    std::vector<const Job*> running_jobs;
    size_t next = 0;
    while (next < jobs.size() || !running.empty()) {
        for (; running.size() < slots && next < jobs.size(); next++) {
            if (!running.empty()) {
                MEMORYSTATUSEX live_mem{sizeof(live_mem)};
                if (GlobalMemoryStatusEx(&live_mem) &&
                    std::min(live_mem.ullAvailPhys, live_mem.ullAvailPageFile) < (1024ull << 20)) {
                    break;  // wait for an active clang.exe to release RAM before spawning more
                }
            }
            HANDLE process = run.Start(CompileCommand(jobs[next]), jobs[next].source.parent_path());
            if (!process) {
                RecordFailure(L"clang.exe could not be started.");
                return run.Cancel();
            }
            running.push_back(process);
            running_jobs.push_back(&jobs[next]);
        }
        DWORD wait = WaitForMultipleObjects(DWORD(running.size()), running.data(), FALSE, 250);
        if (g_progress.cancel) return run.Cancel();
        if (wait == WAIT_TIMEOUT) continue;
        size_t done = wait - WAIT_OBJECT_0;
        if (done >= running.size()) {
            RecordFailure(L"Waiting on the compilers failed.");
            return run.Cancel();
        }
        if (!FinishJob(*running_jobs[done], running[done])) return run.Cancel();
        running.erase(running.begin() + done);
        running_jobs.erase(running_jobs.begin() + done);
    }
    return true;
}

// lld links the objects against the executable's exports into the DLL, then the stamp says what it was built from
bool Link(const Target& target, Processes& run) {
    const Image& image = *target.image;
    fs::path work = WorkDir(image);
    std::wstring command = Quote(CompilerDir() / "lld-link.exe") + L" " + kLinkFlags + L" /def:exports.def";
    command += L" /implib:code.lib /out:" + Quote(CodeDll(image));
    command += L" " + Quote(CompilerDir() / (image.exe + L".lib")) + L" x86_func_mapping.obj";
    for (uint32_t i = 0; i < PartitionCount(image); i++) command += L" x86_recomp." + std::to_wstring(i) + L".obj";
    std::wstring dll = CodeDll(image).filename().wstring();
    std::vector<HANDLE> process{run.Start(command, work)};
    if (!process[0]) return RecordFailure(L"lld-link.exe could not be started.");
    if (!run.WaitAll(process)) return false;
    if (!Processes::Succeeded(process[0])) {
        std::wstring hint = L" If the game is already running, close it, then start it again.";
        return RecordFailure(L"Linking " + dll + L" failed." + hint);
    }
    std::ofstream(StampFile(image)) << target.stamp << "\n";
    return true;
}

bool Build(std::vector<Target>& targets) {
    Processes run;
    if (!Translate(targets, run)) return false;
    std::vector<Job> jobs;
    for (const Target& target : targets) AddJobs(*target.image, jobs);
    if (!Compile(jobs, run)) return false;
    g_progress.stage = Stage::Linking;
    for (const Target& target : targets)
        if (!Link(target, run)) return false;
    return true;
}

// what stops a build before it starts, for the player to fix; empty when nothing does
std::wstring Blocker(const std::vector<Target>& targets) {
    for (const wchar_t* tool : {L"clang.exe", L"lld-link.exe", L"xbe_recomp.exe"}) {
        std::error_code ec;
        if (!fs::exists(CompilerDir() / tool, ec))
            return L"The compiler folder is missing files. Extract the whole release again, then start the game.";
    }
    for (const Target& target : targets) {
        if (target.image->config.empty())
            return L"The compiler folder is missing files. Extract the whole release again, then start the game.";
        std::error_code ec;
        fs::create_directories(WorkDir(*target.image), ec);
        if (ec)
            return L"The game's folder cannot be written to. Move it somewhere you can write to, such as Documents.";
    }
    ULARGE_INTEGER free{};
    if (GetDiskFreeSpaceExW(CompilerDir().c_str(), &free, nullptr, nullptr) && free.QuadPart < kDiskNeeded)
        return L"Preparing the game needs 1 GB of free space on the drive it is on.";
    return {};
}

std::wstring StageText() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return L"Translating the game's code";
        case Stage::Compiling:
            return L"Compiling the game's code, file " +
                   std::to_wstring(std::min(g_progress.files_done + 1, g_progress.files_total.load())) + L" of " +
                   std::to_wstring(g_progress.files_total);
        case Stage::Linking:
            return L"Linking the game's code";
        default:
            return L"Start the game now?";
    }
}

// from the rate the files compiled so far went at, once every compiler has finished one
std::wstring TimeLeftText() {
    if (g_progress.stage != Stage::Compiling) return {};
    uint64_t done = g_progress.bytes_done;
    if (g_progress.files_done < g_progress.first_wave || !done) return L"Working out the time left";
    double elapsed = double(NowMs() - g_progress.compile_start);
    double left = elapsed * double(g_progress.bytes_total - done) / double(done);
    int minutes = int(left / 60000.0 + 0.5);
    if (minutes < 1) return L"Less than a minute left";
    return L"About " + std::to_wstring(minutes) + (minutes == 1 ? L" minute left" : L" minutes left");
}

float Fraction() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return 0.0f;
        case Stage::Compiling:
            return g_progress.bytes_total ? float(g_progress.bytes_done) / float(g_progress.bytes_total) : 0.0f;
        default:
            return 1.0f;
    }
}

void DrawLine(HDC dc, RECT row, const std::wstring& text, COLORREF color, UINT align) {
    SetTextColor(dc, color);
    DrawTextW(dc, text.c_str(), int(text.size()), &row, align | DT_SINGLELINE | DT_VCENTER | DT_NOPREFIX);
}

void FillBox(HDC dc, const RECT& box, COLORREF color) {
    HBRUSH brush = CreateSolidBrush(color);
    FillRect(dc, &box, brush);
    DeleteObject(brush);
}

// top to bottom: a heading, the stage, the bar, then the percentage and time left, or the buttons once ready
struct Layout {
    RECT heading;
    RECT stage;
    RECT bar;
    RECT bottom;
    RECT start;
    RECT exit;
    RECT delete_toggle;
};

Layout Arrange(const RECT& client, int unit) {
    Layout l;
    l.heading = {client.left + unit, client.top + unit, client.right - unit, client.top + unit * 3};
    l.stage = l.heading;
    OffsetRect(&l.stage, 0, unit * 2);
    l.bar = {l.stage.left, l.stage.bottom + unit / 2, l.stage.right, l.stage.bottom + unit / 2 + unit};
    l.bottom = {l.bar.left, l.bar.bottom + unit / 2, l.bar.right, l.bar.bottom + unit / 2 + unit * 2};
    l.exit = {l.bottom.right - unit * 8, l.bottom.top, l.bottom.right, l.bottom.bottom};
    l.start = {l.exit.left - unit * 9, l.bottom.top, l.exit.left - unit, l.bottom.bottom};
    l.delete_toggle = {l.bottom.left, l.bottom.top, l.start.left - unit, l.bottom.bottom};
    return l;
}

// the ready page's buttons, with the controller button that presses each
void PaintChoices(HDC dc, const Layout& l, int unit) {
    FillBox(dc, l.start, kBarFull);
    DrawLine(dc, l.start, L"Start (A)", kBackground, DT_CENTER);
    FillBox(dc, l.exit, kBarEmpty);
    DrawLine(dc, l.exit, L"Exit (B)", kText, DT_CENTER);
    int middle = (l.delete_toggle.top + l.delete_toggle.bottom) / 2;
    RECT box{l.delete_toggle.left, middle - unit / 2, l.delete_toggle.left + unit, middle + unit / 2};
    FillBox(dc, box, kBarEmpty);
    if (g_delete_compiler) InflateRect(&box, -unit / 4, -unit / 4);
    if (g_delete_compiler) FillBox(dc, box, kBarFull);
    RECT label = l.delete_toggle;
    label.left += unit * 3 / 2;
    std::wstring megabytes = std::to_wstring(g_compiler_bytes >> 20);
    DrawLine(dc, label, L"Delete the compiler files, " + megabytes + L" MB (X)", kText, DT_LEFT);
}

void Paint(HDC dc, const RECT& client, int unit) {
    Layout l = Arrange(client, unit);
    bool ready = g_progress.stage == Stage::Ready;
    FillBox(dc, client, kBackground);
    SetBkMode(dc, TRANSPARENT);
    const wchar_t* heading = ready ? L"The game is ready." : L"Preparing the game for this PC. This only happens once.";
    DrawLine(dc, l.heading, heading, kText, DT_LEFT);
    DrawLine(dc, l.stage, StageText(), kDim, DT_LEFT);
    FillBox(dc, l.bar, kBarEmpty);
    RECT filled = l.bar;
    filled.right = l.bar.left + LONG(float(l.bar.right - l.bar.left) * Fraction());
    FillBox(dc, filled, kBarFull);
    if (ready) {
        PaintChoices(dc, l, unit);
        return;
    }
    DrawLine(dc, l.bottom, std::to_wstring(int(Fraction() * 100.0f)) + L"%", kDim, DT_LEFT);
    DrawLine(dc, l.bottom, TimeLeftText(), kDim, DT_RIGHT);
}

int Unit(HWND hwnd) { return MulDiv(10, GetDpiForWindow(hwnd), 96); }

// painted off screen, then copied, so the bar does not flicker
void PaintWindow(HWND hwnd) {
    PAINTSTRUCT ps;
    HDC dc = BeginPaint(hwnd, &ps);
    RECT client;
    GetClientRect(hwnd, &client);
    HDC memory = CreateCompatibleDC(dc);
    HBITMAP bitmap = CreateCompatibleBitmap(dc, client.right, client.bottom);
    HGDIOBJ old_bitmap = SelectObject(memory, bitmap);
    HGDIOBJ old_font = SelectObject(memory, reinterpret_cast<HFONT>(GetWindowLongPtrW(hwnd, GWLP_USERDATA)));
    Paint(memory, client, Unit(hwnd));
    BitBlt(dc, 0, 0, client.right, client.bottom, memory, 0, 0, SRCCOPY);
    SelectObject(memory, old_font);
    SelectObject(memory, old_bitmap);
    DeleteObject(bitmap);
    DeleteDC(memory);
    EndPaint(hwnd, &ps);
}

// what the compiler folder holds, shown beside the delete box
uint64_t CompilerBytes() {
    uint64_t bytes = 0;
    std::error_code ec;
    for (auto& e : fs::recursive_directory_iterator(CompilerDir(), ec))
        if (e.is_regular_file(ec)) bytes += e.file_size(ec);
    return bytes;
}

// the game runs from the DLLs alone; a later release brings the compiler again
void DeleteCompiler() {
    std::error_code ec;
    fs::remove_all(CompilerDir(), ec);
    if (ec) LOGE("Game code: deleting the compiler folder failed: %s", ec.message().c_str());
    else LOGR("Game code: compiler folder deleted");
}

void CloseWindowWith(HWND hwnd, bool start) {
    g_start = start;
    if (g_progress.stage == Stage::Ready && g_delete_compiler) DeleteCompiler();
    DeleteObject(reinterpret_cast<HFONT>(GetWindowLongPtrW(hwnd, GWLP_USERDATA)));
    DestroyWindow(hwnd);
}

// once ready: Start or Enter starts the game, Exit, Escape or the close button leaves, Space ticks the delete box
void OnClick(HWND hwnd, LPARAM lp) {
    if (g_progress.stage != Stage::Ready) return;
    RECT client;
    GetClientRect(hwnd, &client);
    Layout l = Arrange(client, Unit(hwnd));
    POINT at{short(LOWORD(lp)), short(HIWORD(lp))};
    if (PtInRect(&l.start, at)) CloseWindowWith(hwnd, true);
    else if (PtInRect(&l.exit, at)) CloseWindowWith(hwnd, false);
    else if (PtInRect(&l.delete_toggle, at)) g_delete_compiler = !g_delete_compiler;
}

// a controller's A starts, B leaves and X ticks the delete box, once ready; on the press, not the hold
void PollController(HWND hwnd) {
    static uint16_t held = 0;
    uint16_t now = input::HeldOnAnyController();
    uint16_t pressed = now & ~held;
    held = now;
    if (g_progress.stage != Stage::Ready) return;
    if (pressed & XINPUT_GAMEPAD_X) g_delete_compiler = !g_delete_compiler;
    if (pressed & XINPUT_GAMEPAD_A) CloseWindowWith(hwnd, true);
    else if (pressed & XINPUT_GAMEPAD_B) CloseWindowWith(hwnd, false);
}

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
    bool ready = g_progress.stage == Stage::Ready;
    switch (msg) {
        case WM_PAINT:
            PaintWindow(hwnd);
            return 0;
        case WM_ERASEBKGND:
            return 1;
        case WM_TIMER:
            InvalidateRect(hwnd, nullptr, FALSE);
            PollController(hwnd);
            return 0;
        case WM_LBUTTONUP:
            OnClick(hwnd, lp);
            return 0;
        case WM_KEYDOWN:
            if (ready && wp == VK_SPACE) g_delete_compiler = !g_delete_compiler;
            if (ready && (wp == VK_RETURN || wp == VK_ESCAPE)) CloseWindowWith(hwnd, wp == VK_RETURN);
            InvalidateRect(hwnd, nullptr, FALSE);
            return 0;
        case WM_CLOSE: {
            if (ready) {
                CloseWindowWith(hwnd, false);
                return 0;
            }
            const wchar_t* question = L"Stop preparing the game? What is done so far is kept, and the next start carries on.";
            if (MessageBoxW(hwnd, question, kGame.title, MB_YESNO | MB_ICONQUESTION) == IDYES) g_progress.cancel = true;
            return 0;
        }
        case kBuildDone:
            if (!wp) {
                CloseWindowWith(hwnd, false);  // failed or stopped; ready stays up for the player's pick
                return 0;
            }
            g_compiler_bytes = CompilerBytes();
            {
                const wchar_t* cmd = GetCommandLineW();
                bool auto_start =
                    (cmd && (std::wcsstr(cmd, L"--auto-start") || std::wcsstr(cmd, L"--replay-input"))) ||
                    (_wgetenv(L"XBE_AUTO_START") && _wtoi(_wgetenv(L"XBE_AUTO_START")) != 0) ||
                    (_wgetenv(L"XBE_INPUT_REPLAY") && *_wgetenv(L"XBE_INPUT_REPLAY")) ||
                    (_wgetenv(L"SUFFERING_AUTOTEST") && *_wgetenv(L"SUFFERING_AUTOTEST"));
                if (auto_start) {
                    LOGR("game code: auto-starting after build");
                    CloseWindowWith(hwnd, true);
                    return 0;
                }
            }
            FlashWindow(hwnd, TRUE);
            return 0;
    }
    return DefWindowProcW(hwnd, msg, wp, lp);
}

// centred on the primary monitor, sized for its DPI, in the message font
HWND OpenWindow() {
    HINSTANCE inst = GetModuleHandleW(nullptr);
    WNDCLASSEXW wc{sizeof(wc)};
    wc.lpfnWndProc = WndProc;
    wc.hInstance = inst;
    wc.hIcon = LoadIconW(inst, MAKEINTRESOURCEW(1));
    wc.hCursor = LoadCursorW(nullptr, MAKEINTRESOURCEW(32512));  // IDC_ARROW
    std::wstring class_name = std::wstring(kGame.name) + L"GameCode";
    wc.lpszClassName = class_name.c_str();
    RegisterClassExW(&wc);
    UINT dpi = GetDpiForSystem();
    DWORD style = WS_OVERLAPPED | WS_CAPTION | WS_SYSMENU | WS_MINIMIZEBOX;
    RECT r{0, 0, MulDiv(520, dpi, 96), MulDiv(130, dpi, 96)};
    AdjustWindowRectExForDpi(&r, style, FALSE, 0, dpi);
    int w = r.right - r.left;
    int h = r.bottom - r.top;
    int x = (GetSystemMetrics(SM_CXSCREEN) - w) / 2;
    int y = (GetSystemMetrics(SM_CYSCREEN) - h) / 2;
    HWND hwnd = CreateWindowExW(0, wc.lpszClassName, kGame.title, style, x, y, w, h, nullptr, nullptr, inst, nullptr);
    NONCLIENTMETRICSW metrics{sizeof(metrics)};
    SystemParametersInfoForDpi(SPI_GETNONCLIENTMETRICS, sizeof(metrics), &metrics, 0, dpi);
    SetWindowLongPtrW(hwnd, GWLP_USERDATA, LONG_PTR(CreateFontIndirectW(&metrics.lfMessageFont)));
    SetTimer(hwnd, 1, 50, nullptr);  // the controller is read with each repaint
    ShowWindow(hwnd, SW_SHOW);
    return hwnd;
}

// the last lines of logs\compile.log, where a compiler's error is
std::wstring CompileLogTail() {
    constexpr size_t kTailBytes = 1500;
    std::ifstream f(CompileLog(), std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff size = f.tellg();
    std::streamoff start = size > std::streamoff(kTailBytes) ? size - std::streamoff(kTailBytes) : 0;
    std::string tail(size_t(size - start), '\0');
    f.seekg(start);
    f.read(tail.data(), std::streamsize(tail.size()));
    if (start) tail.erase(0, tail.find('\n') + 1);  // from a whole line
    int length = MultiByteToWideChar(CP_UTF8, 0, tail.data(), int(tail.size()), nullptr, 0);
    std::wstring text(size_t(length), L'\0');
    MultiByteToWideChar(CP_UTF8, 0, tail.data(), int(tail.size()), text.data(), length);
    return text;
}

void ShowFailure() {
    std::wstring text = L"Preparing the game failed. " + g_failure;
    if (std::wstring tail = CompileLogTail(); !tail.empty()) text += L"\n\nThe last lines of the log:\n\n" + tail;
    text += L"\n\nThe full details are in logs\\compile.log.";
    MessageBoxW(nullptr, text.c_str(), kGame.title, MB_ICONERROR);
}

// the build on its own thread, the window on this one; false when it failed, the player stopped it, or chose Exit
bool BuildWithWindow(std::vector<Target>& targets) {
    if (std::wstring blocker = Blocker(targets); !blocker.empty()) {
        MessageBoxW(nullptr, blocker.c_str(), kGame.title, MB_ICONERROR);
        return false;
    }
    SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED);  // no sleep while it works
    input::Init();
    g_window = OpenWindow();
    bool ok = false;
    std::thread worker([&] {
        ok = Build(targets);
        if (ok) g_progress.stage = Stage::Ready;
        PostMessageW(g_window, kBuildDone, ok, 0);
    });
    MSG msg;
    while (IsWindow(g_window) && GetMessageW(&msg, nullptr, 0, 0) > 0) {
        TranslateMessage(&msg);
        DispatchMessageW(&msg);
    }
    worker.join();
    SetThreadExecutionState(ES_CONTINUOUS);
    if (!ok && !g_progress.cancel) ShowFailure();
    return ok && g_start;
}

}  // namespace

uint32_t RecommendedCompileJobs() { return uint32_t(ComputeCompileSlots()); }

bool PrepareGameCode(const GameFiles& game) {
#if defined(X86_STATIC_CODE)
    (void)game;
    return dispatch::Load(std::filesystem::path{});
#else
    // one build at a time: a second copy of the game started meanwhile waits for it, then finds the DLL current
    std::wstring mutex_name = std::wstring(kGame.name) + L"-GameCode";
    HANDLE lock = CreateMutexW(nullptr, FALSE, mutex_name.c_str());
    WaitForSingleObject(lock, INFINITE);
    std::vector<Image> images = Images();
    std::vector<Target> stale = StaleTargets(game, images);
    for (const Target& target : stale) LOGR("Game code: building %ls.dll", target.image->exe.c_str());
    bool built = stale.empty() || BuildWithWindow(stale);
    ReleaseMutex(lock);
    CloseHandle(lock);
    if (!built) return false;
    for (const Image& image : images)
        if (image.xbe == IMAGE_XBE && dispatch::Load(CodeDll(image))) return true;
    MessageBoxW(nullptr, L"The game's code could not be loaded, see the log in the logs folder.", kGame.title,
                MB_ICONERROR);
    return false;
#endif
}

}  // namespace app
#else
#include <SDL3/SDL.h>
#include <backends/imgui_impl_sdl3.h>
#include <backends/imgui_impl_sdlrenderer3.h>
#include <imgui.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include <toml++/toml.hpp>

#include "app/app.h"
#include "core/input.h"
#include "core/log.h"
#include "hook_exports.h"
#include "image_symbols.h"
#include "kernel/disc.h"
#include "xbe/xbe.h"

extern const char kImageSha1[];

namespace dispatch {
bool Load(const std::filesystem::path& dll);
}

namespace app {

namespace {

namespace fs = std::filesystem;

struct Image {
    std::string exe;
    std::string xbe;
    fs::path config;
};

constexpr uint64_t kJobMemory = 768ull << 20;
constexpr uint64_t kMaxOsReserve = 2048ull << 20;
constexpr size_t kMaxCompileSlots = 16;
constexpr uint64_t kDiskNeeded = 1ull << 30;

enum class Stage { Translating, Compiling, Linking, Ready };

struct Progress {
    std::atomic<Stage> stage{Stage::Translating};
    std::atomic<uint64_t> bytes_done{0};
    std::atomic<uint64_t> bytes_total{0};
    std::atomic<uint32_t> files_done{0};
    std::atomic<uint32_t> files_total{0};
    std::atomic<uint32_t> first_wave{1};
    std::atomic<int64_t> compile_start{0};
    std::atomic<bool> cancel{false};
};

Progress g_progress;
std::string g_failure;
bool g_delete_compiler = false;
uint64_t g_compiler_bytes = 0;

int64_t NowMs() {
    using namespace std::chrono;
    return duration_cast<milliseconds>(steady_clock::now().time_since_epoch()).count();
}

std::string WideToUtf8Simple(const wchar_t* w) {
    std::string out;
    if (!w) return out;
    for (; *w; ++w) {
        uint32_t cp = uint32_t(*w);
        if (cp < 0x80) out.push_back(char(cp));
        else if (cp < 0x800) {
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

std::vector<std::string> ReadCmdline() {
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

bool AutoStartRequested() {
    for (const std::string& a : ReadCmdline()) {
        if (a == "--auto-start" || a == "--replay-input" || a.rfind("--replay-input=", 0) == 0) return true;
    }
    if (const char* v = std::getenv("XBE_AUTO_START"); v && *v && std::atoi(v) != 0) return true;
    if (const char* v = std::getenv("XBE_INPUT_REPLAY"); v && *v) return true;
    if (const char* v = std::getenv("SUFFERING_AUTOTEST"); v && *v) return true;
    return false;
}

bool HasDisplay() {
    const char* disp = std::getenv("DISPLAY");
    const char* wayland = std::getenv("WAYLAND_DISPLAY");
    return (disp && *disp) || (wayland && *wayland);
}

fs::path CompilerDir() { return ExeDir() / "compiler"; }
fs::path WorkDir(const Image& image) { return CompilerDir() / "work" / image.exe; }
fs::path CodeLib(const Image& image) { return ExeDir() / ("lib" + image.exe + ".so"); }
fs::path StampFile(const Image& image) { return WorkDir(image) / "built.txt"; }
fs::path CompileLog() { return ExeDir() / "logs" / "compile.log"; }

bool RecordFailure(const std::string& what) {
    g_failure = what;
    LOGE("Game code: %s", what.c_str());
    return false;
}

uint32_t EntryOf(const std::vector<uint8_t>& xbe) {
    xbe::Image image;
    std::string error;
    return image.Parse(xbe, error) ? image.entry : 0;
}

fs::path ConfigFor(const std::string& xbe, const std::vector<uint8_t>& data = {}) {
    uint32_t entry = data.empty() ? 0 : EntryOf(data);
    fs::path first;
    std::error_code ec;
    for (auto& e : fs::directory_iterator(CompilerDir() / "config", ec)) {
        try {
            toml::table t = toml::parse_file(e.path().string());
            if (fs::path(t["xbe"]["path"].value_or(std::string())).filename() != xbe) continue;
            if (entry && t["xbe"]["entry"].value_or(int64_t(0)) == entry) return e.path();
            if (first.empty()) first = e.path();
        } catch (const toml::parse_error&) {
        }
    }
    return first;
}

std::vector<Image> Images() {
    std::vector<Image> images;
    for (auto& [xbe, exe] : kGame.images) {
        images.push_back({exe, xbe, ConfigFor(xbe)});
    }
    return images;
}

struct Target {
    const Image* image = nullptr;
    std::vector<uint8_t> xbe;
    std::string stamp;
};

bool StampFor(const Image& image, const std::vector<uint8_t>& xbe, std::string& stamp) {
    struct stat st{};
    fs::path exe_path = ExeDir() / image.exe;
    if (::stat(exe_path.c_str(), &st) != 0) return false;
    uint64_t size = uint64_t(st.st_size);
    uint64_t mtime_ns = uint64_t(st.st_mtim.tv_sec) * 1000000000ull + uint64_t(st.st_mtim.tv_nsec);
    stamp = std::to_string(size) + " " + std::to_string(mtime_ns) + " " + Sha1(xbe);
    return true;
}

bool Current(const Target& target) {
    std::error_code ec;
    fs::file_time_type built = fs::last_write_time(CodeLib(*target.image), ec);
    if (ec) return false;
    std::ifstream f(StampFile(*target.image));
    bool built_release = target.image->xbe != IMAGE_XBE || Sha1(target.xbe) == kImageSha1;
    if (!f) return built_release && built > fs::last_write_time(ExeDir() / target.image->exe, ec);
    std::string line;
    return std::getline(f, line) && line == target.stamp;
}

bool ReadXbe(const GameFiles& game, const char* name, std::vector<uint8_t>& out) {
    if (std::string_view(name) == IMAGE_XBE) {
        out = game.xbe;
        return true;
    }
    if (!game.dir.empty()) {
        std::ifstream f(game.dir / name, std::ios::binary);
        if (f) {
            out.assign(std::istreambuf_iterator<char>(f), {});
            return true;
        }
    }
    const kernel::Disc* disc = kernel::MountedDisc();
    return disc && disc->Load(name, out);
}

std::vector<Target> StaleTargets(const GameFiles& game, std::vector<Image>& images) {
    std::vector<Target> stale;
    for (Image& image : images) {
        Target target{&image, {}, {}};
        if (!ReadXbe(game, image.xbe.c_str(), target.xbe)) {
            LOGR("Game code: no %s in the game files, %s is not built", image.xbe.c_str(), image.exe.c_str());
            continue;
        }
        image.config = ConfigFor(image.xbe, target.xbe);
        if (!StampFor(image, target.xbe, target.stamp) || Current(target)) continue;
        stale.push_back(std::move(target));
    }
    return stale;
}

struct Job {
    fs::path source;
    fs::path object;
    uint64_t bytes = 0;
};

uint32_t PartitionCount(const Image& image) {
    try {
        toml::table t = toml::parse_file(image.config.string());
        return uint32_t(t["xbe"]["partitions"].value_or(int64_t(0)));
    } catch (const toml::parse_error&) {
        return 0;
    }
}

fs::file_time_type SharedInputsTime(const Image& image) {
    std::error_code ec;
    fs::file_time_type newest = fs::last_write_time(WorkDir(image) / "x86_recomp_shared.h", ec);
    newest = std::max(newest, fs::last_write_time(CompilerDir() / "clang", ec));
    for (auto& e : fs::recursive_directory_iterator(CompilerDir() / "include", ec))
        newest = std::max(newest, e.last_write_time(ec));
    return newest;
}

void AddJobs(const Image& image, std::vector<Job>& jobs) {
    fs::path work = WorkDir(image);
    std::vector<std::string> names{"x86_func_mapping"};
    for (uint32_t i = 0; i < PartitionCount(image); ++i) names.push_back("x86_recomp." + std::to_string(i));
    fs::file_time_type shared = SharedInputsTime(image);
    for (const std::string& name : names) {
        Job job{work / (name + ".cpp"), work / (name + ".o")};
        std::error_code ec;
        job.bytes = fs::file_size(job.source, ec);
        fs::file_time_type built = fs::last_write_time(job.object, ec);
        if (!ec && built > shared && built > fs::last_write_time(job.source, ec)) continue;
        jobs.push_back(std::move(job));
    }
}

void ReadMemInfo(uint64_t& total_bytes, uint64_t& avail_bytes) {
    total_bytes = 0;
    avail_bytes = 0;
    std::ifstream f("/proc/meminfo");
    std::string line;
    while (std::getline(f, line)) {
        unsigned long long kb = 0;
        if (line.rfind("MemTotal:", 0) == 0 && std::sscanf(line.c_str() + 9, "%llu", &kb) == 1)
            total_bytes = kb * 1024ull;
        else if (line.rfind("MemAvailable:", 0) == 0 && std::sscanf(line.c_str() + 13, "%llu", &kb) == 1)
            avail_bytes = kb * 1024ull;
    }
    if (!total_bytes) total_bytes = 8ull << 30;
    if (!avail_bytes) avail_bytes = total_bytes / 2;
}

size_t CliOrEnvCompileJobs() {
    if (const char* v = std::getenv("XBE_COMPILE_JOBS"); v && *v) {
        int n = std::atoi(v);
        if (n > 0) return size_t(n);
    }
    auto args = ReadCmdline();
    for (size_t i = 1; i < args.size(); ++i) {
        if (args[i] == "--compile-jobs" && i + 1 < args.size()) {
            int n = std::atoi(args[i + 1].c_str());
            if (n > 0) return size_t(n);
        } else if (args[i].rfind("--compile-jobs=", 0) == 0) {
            int n = std::atoi(args[i].c_str() + 15);
            if (n > 0) return size_t(n);
        }
    }
    return 0;
}

size_t ComputeCompileSlots() {
    if (size_t ov = CliOrEnvCompileJobs(); ov > 0) return std::clamp<size_t>(ov, 1, 64);
    uint64_t total = 0, avail = 0;
    ReadMemInfo(total, avail);
    uint64_t reserve = std::clamp<uint64_t>(total / 4, 512ull << 20, kMaxOsReserve);
    uint64_t usable = avail > reserve ? (avail - reserve) : 0;
    size_t by_memory = std::max<size_t>(1, size_t(usable / kJobMemory));
    long ncpu = sysconf(_SC_NPROCESSORS_ONLN);
    size_t cpus = ncpu > 0 ? size_t(ncpu) : 1;
    size_t by_cpu = cpus <= 2 ? 1 : (cpus <= 6 ? cpus - 1 : cpus - 2);
    return std::clamp<size_t>(std::min(by_memory, by_cpu), 1, kMaxCompileSlots);
}

class Processes {
public:
    Processes() {
        std::error_code ec;
        fs::create_directories(CompileLog().parent_path(), ec);
        log_fd_ = ::open(CompileLog().c_str(), O_CREAT | O_WRONLY | O_TRUNC | O_APPEND | O_CLOEXEC, 0644);
    }
    ~Processes() {
        Cancel();
        if (log_fd_ >= 0) ::close(log_fd_);
    }

    pid_t Start(const std::vector<std::string>& argv, const fs::path& dir) {
        if (argv.empty()) return -1;
        pid_t pid = ::fork();
        if (pid < 0) {
            LOGE("game code: fork() failed for %s (%d)", argv[0].c_str(), errno);
            return -1;
        }
        if (pid == 0) {
            (void)::setpgid(0, 0);
            (void)::nice(5);
            if (!dir.empty() && ::chdir(dir.c_str()) != 0) _exit(126);
            if (log_fd_ >= 0) {
                (void)::dup2(log_fd_, STDOUT_FILENO);
                (void)::dup2(log_fd_, STDERR_FILENO);
                ::close(log_fd_);
            }
            std::vector<char*> ptrs;
            ptrs.reserve(argv.size() + 1);
            for (const std::string& a : argv) ptrs.push_back(const_cast<char*>(a.c_str()));
            ptrs.push_back(nullptr);
            ::execv(argv[0].c_str(), ptrs.data());
            _exit(127);
        }
        (void)::setpgid(pid, pid);
        active_.push_back(pid);
        return pid;
    }

    void Forget(pid_t pid) {
        active_.erase(std::remove(active_.begin(), active_.end(), pid), active_.end());
    }

    bool WaitAll(const std::vector<pid_t>& pids, std::vector<int>& exit_codes) {
        exit_codes.assign(pids.size(), -1);
        size_t remaining = pids.size();
        while (remaining > 0) {
            if (g_progress.cancel) return Cancel();
            bool any = false;
            for (size_t i = 0; i < pids.size(); ++i) {
                if (exit_codes[i] != -1) continue;
                int st = 0;
                pid_t r = ::waitpid(pids[i], &st, WNOHANG);
                if (r == pids[i]) {
                    exit_codes[i] = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
                    Forget(pids[i]);
                    remaining--;
                    any = true;
                }
            }
            if (!any && remaining > 0) std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        return true;
    }

    bool Cancel() {
        for (pid_t p : active_) (void)::kill(-p, SIGKILL);
        for (pid_t p : active_) {
            int st = 0;
            while (::waitpid(p, &st, 0) < 0 && errno == EINTR) {
            }
        }
        active_.clear();
        return false;
    }

private:
    int log_fd_ = -1;
    std::vector<pid_t> active_;
};

bool Translate(std::vector<Target>& targets, Processes& run) {
    std::vector<pid_t> pids;
    for (Target& target : targets) {
        fs::path work = WorkDir(*target.image);
        fs::path xbe = work / target.image->xbe;
        std::ofstream(xbe, std::ios::binary).write(reinterpret_cast<const char*>(target.xbe.data()), target.xbe.size());
        std::vector<std::string> argv = {
            (CompilerDir() / "xbe_recomp").string(),
            target.image->config.string(),
            xbe.string(),
            work.string(),
            "--xdk",
            (CompilerDir() / "xdk").string(),
        };
        pid_t pid = run.Start(argv, work);
        if (pid < 0) return RecordFailure("xbe_recomp could not be started.");
        pids.push_back(pid);
    }
    std::vector<int> codes;
    if (!run.WaitAll(pids, codes)) return false;
    bool ok = true;
    for (size_t i = 0; i < codes.size(); ++i) {
        if (codes[i] != 0) ok = RecordFailure("Translating " + targets[i].image->xbe + " failed.");
    }
    return ok;
}

std::vector<std::string> CompileArgv(const Job& job) {
    fs::path include = CompilerDir() / "include";
    return {
        (CompilerDir() / "clang").string(),
        "--target=x86_64-unknown-linux-gnu",
        "-std=c++20",
        "-O2",
        "-march=x86-64-v2",
        "-fPIC",
        "-fsemantic-interposition",
        "-fno-strict-aliasing",
        "-DNDEBUG",
        "-DX86_GAME_CODE",
        "-nostdinc",
        "-nostdinc++",
        "-w",
        "-isystem",
        (include / "freestanding").string(),
        "-I" + include.string(),
        "-c",
        job.source.filename().string(),
        "-o",
        job.object.filename().string() + ".tmp",
    };
}

bool FinishJob(const Job& job, int exit_code) {
    std::string name = job.source.parent_path().filename().string() + "/" + job.source.filename().string();
    if (exit_code != 0) return RecordFailure("Compiling " + name + " failed.");
    fs::path temp = job.object;
    temp += ".tmp";
    std::error_code ec;
    fs::rename(temp, job.object, ec);
    if (ec) return RecordFailure("Saving the compiled " + name + " failed.");
    g_progress.bytes_done += job.bytes;
    g_progress.files_done++;
    return true;
}

bool Compile(std::vector<Job>& jobs, Processes& run) {
    std::sort(jobs.begin(), jobs.end(), [](const Job& a, const Job& b) { return a.bytes > b.bytes; });
    size_t slots = ComputeCompileSlots();
    uint64_t total_mem = 0, avail_mem = 0;
    ReadMemInfo(total_mem, avail_mem);
    LOGR("Game code: compiling %zu files, %zu at a time (avail_mem=%llu MB)", jobs.size(), slots,
         (unsigned long long)(avail_mem >> 20));
    for (const Job& job : jobs) g_progress.bytes_total += job.bytes;
    g_progress.files_total = uint32_t(jobs.size());
    g_progress.first_wave = uint32_t(std::min(slots, jobs.size()));
    g_progress.compile_start = NowMs();
    g_progress.stage = Stage::Compiling;

    std::vector<pid_t> running;
    std::vector<const Job*> running_jobs;
    size_t next = 0;
    while (next < jobs.size() || !running.empty()) {
        for (; running.size() < slots && next < jobs.size(); ++next) {
            if (!running.empty()) {
                uint64_t t = 0, a = 0;
                ReadMemInfo(t, a);
                if (a < (1024ull << 20)) break;
            }
            pid_t pid = run.Start(CompileArgv(jobs[next]), jobs[next].source.parent_path());
            if (pid < 0) {
                RecordFailure("clang could not be started.");
                return run.Cancel();
            }
            running.push_back(pid);
            running_jobs.push_back(&jobs[next]);
        }
        if (g_progress.cancel) return run.Cancel();
        bool any = false;
        for (size_t i = 0; i < running.size();) {
            int st = 0;
            pid_t r = ::waitpid(running[i], &st, WNOHANG);
            if (r == running[i]) {
                int code = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
                run.Forget(running[i]);
                if (!FinishJob(*running_jobs[i], code)) return run.Cancel();
                running.erase(running.begin() + ptrdiff_t(i));
                running_jobs.erase(running_jobs.begin() + ptrdiff_t(i));
                any = true;
            } else {
                ++i;
            }
        }
        if (!any) std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    return true;
}

bool Link(const Target& target, Processes& run) {
    const Image& image = *target.image;
    fs::path work = WorkDir(image);
    fs::path out_so = CodeLib(image);
    std::vector<std::string> argv = {
        (CompilerDir() / "ld.lld").string(),
        "-shared",
        "-m",
        "elf_x86_64",
        "--eh-frame-hdr",
        "--allow-shlib-undefined",
        "--icf=none",
        "-o",
        out_so.string(),
        "x86_func_mapping.o",
    };
    for (uint32_t i = 0; i < PartitionCount(image); ++i)
        argv.push_back("x86_recomp." + std::to_string(i) + ".o");
    pid_t pid = run.Start(argv, work);
    if (pid < 0) return RecordFailure("ld.lld could not be started.");
    std::vector<int> codes;
    if (!run.WaitAll({pid}, codes)) return false;
    if (codes[0] != 0) return RecordFailure("Linking " + out_so.filename().string() + " failed.");
    std::ofstream(StampFile(image)) << target.stamp << "\n";
    return true;
}

bool Build(std::vector<Target>& targets) {
    Processes run;
    if (!Translate(targets, run)) return false;
    std::vector<Job> jobs;
    for (const Target& target : targets) AddJobs(*target.image, jobs);
    if (!Compile(jobs, run)) return false;
    g_progress.stage = Stage::Linking;
    for (const Target& target : targets)
        if (!Link(target, run)) return false;
    return true;
}

std::string Blocker(const std::vector<Target>& targets) {
    for (const char* tool : {"clang", "ld.lld", "xbe_recomp"}) {
        std::error_code ec;
        if (!fs::exists(CompilerDir() / tool, ec))
            return std::string("The compiler folder is missing ") + tool + ". Extract the whole release again, then start the game.";
    }
    for (const Target& target : targets) {
        if (target.image->config.empty())
            return "The compiler folder is missing config files. Extract the whole release again, then start the game.";
        std::error_code ec;
        fs::create_directories(WorkDir(*target.image), ec);
        if (ec)
            return "The game's folder cannot be written to. Move it somewhere writable.";
    }
    std::error_code ec;
    auto sp = fs::space(CompilerDir(), ec);
    if (!ec && sp.available < kDiskNeeded)
        return "Preparing the game needs 1 GB of free space on the drive it is on.";
    return {};
}

std::string StageText() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return "Translating the game's code";
        case Stage::Compiling:
            return "Compiling the game's code, file " +
                   std::to_string(std::min(g_progress.files_done.load() + 1, g_progress.files_total.load())) +
                   " of " + std::to_string(g_progress.files_total.load());
        case Stage::Linking:
            return "Linking the game's code";
        default:
            return "Start the game now?";
    }
}

std::string TimeLeftText() {
    if (g_progress.stage != Stage::Compiling) return {};
    uint64_t done = g_progress.bytes_done;
    if (g_progress.files_done < g_progress.first_wave || !done) return "Working out the time left...";
    double elapsed = double(NowMs() - g_progress.compile_start);
    double left = elapsed * double(g_progress.bytes_total - done) / double(done);
    int minutes = int(left / 60000.0 + 0.5);
    if (minutes < 1) return "Less than a minute left";
    return "About " + std::to_string(minutes) + (minutes == 1 ? " minute left" : " minutes left");
}

float Fraction() {
    switch (g_progress.stage.load()) {
        case Stage::Translating:
            return 0.0f;
        case Stage::Compiling:
            return g_progress.bytes_total ? float(g_progress.bytes_done) / float(g_progress.bytes_total) : 0.0f;
        default:
            return 1.0f;
    }
}

uint64_t CompilerBytes() {
    uint64_t bytes = 0;
    std::error_code ec;
    for (auto& e : fs::recursive_directory_iterator(CompilerDir(), ec))
        if (e.is_regular_file(ec)) bytes += e.file_size(ec);
    return bytes;
}

void DeleteCompiler() {
    std::error_code ec;
    fs::remove_all(CompilerDir(), ec);
    if (ec) LOGE("Game code: deleting the compiler folder failed: %s", ec.message().c_str());
    else LOGR("Game code: compiler folder deleted");
}

std::string CompileLogTail() {
    constexpr size_t kTailBytes = 1500;
    std::ifstream f(CompileLog(), std::ios::binary | std::ios::ate);
    if (!f) return {};
    std::streamoff size = f.tellg();
    std::streamoff start = size > std::streamoff(kTailBytes) ? size - std::streamoff(kTailBytes) : 0;
    std::string tail(size_t(size - start), '\0');
    f.seekg(start);
    f.read(tail.data(), std::streamsize(tail.size()));
    if (start) tail.erase(0, tail.find('\n') + 1);
    return tail;
}

void ShowFailure(bool interactive) {
    std::string text = "Preparing the game failed. " + g_failure;
    if (std::string tail = CompileLogTail(); !tail.empty()) text += "\n\nThe last lines of the log:\n\n" + tail;
    text += "\n\nThe full details are in logs/compile.log.";
    LOGE("%s", text.c_str());
    if (interactive) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, WideToUtf8Simple(kGame.title).c_str(), text.c_str(), nullptr);
    }
}

bool BuildWithWindow(std::vector<Target>& targets) {
    const bool auto_start = AutoStartRequested();
    const bool headless = auto_start || !HasDisplay();
    if (std::string blocker = Blocker(targets); !blocker.empty()) {
        LOGE("Game code: %s", blocker.c_str());
        if (!headless) {
            SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, WideToUtf8Simple(kGame.title).c_str(), blocker.c_str(), nullptr);
        }
        return false;
    }

    if (headless) {
        LOGR("Game code: building headless (auto_start=%d)", auto_start ? 1 : 0);
        bool ok = Build(targets);
        if (!ok && !g_progress.cancel) ShowFailure(false);
        return ok;
    }

    bool temp_video = false;
    if (!SDL_WasInit(SDL_INIT_VIDEO)) {
        if (!SDL_InitSubSystem(SDL_INIT_VIDEO)) {
            bool ok = Build(targets);
            if (!ok && !g_progress.cancel) ShowFailure(false);
            return ok;
        }
        temp_video = true;
    }
    input::Init();
    SDL_DisableScreenSaver();

    std::string title = WideToUtf8Simple(kGame.title);
    SDL_Window* win = SDL_CreateWindow(title.c_str(), 600, 190, SDL_WINDOW_HIGH_PIXEL_DENSITY);
    SDL_Renderer* ren = win ? SDL_CreateRenderer(win, nullptr) : nullptr;
    if (!ren && win) ren = SDL_CreateRenderer(win, "software");
    if (!win || !ren) {
        if (ren) SDL_DestroyRenderer(ren);
        if (win) SDL_DestroyWindow(win);
        SDL_EnableScreenSaver();
        if (temp_video) SDL_QuitSubSystem(SDL_INIT_VIDEO);
        bool ok = Build(targets);
        if (!ok && !g_progress.cancel) ShowFailure(false);
        return ok;
    }

    IMGUI_CHECKVERSION();
    ImGuiContext* ctx = ImGui::CreateContext();
    ImGui::SetCurrentContext(ctx);
    ImGui::StyleColorsDark();
    ImGuiStyle& st = ImGui::GetStyle();
    st.Colors[ImGuiCol_WindowBg] = ImVec4(10.0f / 255.0f, 11.0f / 255.0f, 10.0f / 255.0f, 1.0f);
    st.Colors[ImGuiCol_PlotHistogram] = ImVec4(145.0f / 255.0f, 158.0f / 255.0f, 130.0f / 255.0f, 1.0f);
    st.Colors[ImGuiCol_FrameBg] = ImVec4(28.0f / 255.0f, 33.0f / 255.0f, 26.0f / 255.0f, 1.0f);
    ImGui_ImplSDL3_InitForSDLRenderer(win, ren);
    ImGui_ImplSDL3_SetGamepadMode(ImGui_ImplSDL3_GamepadMode_Manual, nullptr, 0);
    ImGui_ImplSDLRenderer3_Init(ren);

    std::atomic<bool> done{false};
    bool ok = false;
    std::thread worker([&] {
        ok = Build(targets);
        if (ok) {
            g_compiler_bytes = CompilerBytes();
            g_progress.stage = Stage::Ready;
        }
        done.store(true, std::memory_order_release);
    });

    bool running = true;
    bool start_game = false;
    uint16_t prev_pad = 0;
    while (running) {
        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            ImGui_ImplSDL3_ProcessEvent(&ev);
            if (ev.type == SDL_EVENT_QUIT || ev.type == SDL_EVENT_WINDOW_CLOSE_REQUESTED) {
                if (g_progress.stage == Stage::Ready) {
                    start_game = false;
                    running = false;
                } else {
                    g_progress.cancel = true;
                }
            } else if (ev.type == SDL_EVENT_KEY_DOWN && g_progress.stage == Stage::Ready) {
                if (ev.key.key == SDLK_RETURN || ev.key.key == SDLK_KP_ENTER) {
                    start_game = true;
                    running = false;
                } else if (ev.key.key == SDLK_ESCAPE) {
                    start_game = false;
                    running = false;
                } else if (ev.key.key == SDLK_SPACE) {
                    g_delete_compiler = !g_delete_compiler;
                }
            }
        }

        if (done.load(std::memory_order_acquire) && !ok) {
            running = false;
            break;
        }
        if (g_progress.stage == Stage::Ready) {
            uint16_t now_pad = input::HeldOnAnyController();
            uint16_t pressed = now_pad & ~prev_pad;
            prev_pad = now_pad;
            if (pressed & 0x4000u) g_delete_compiler = !g_delete_compiler;  // X
            if (pressed & 0x1000u) {
                start_game = true;
                running = false;
            } else if (pressed & 0x2000u) {
                start_game = false;
                running = false;
            }
        }

        ImGui_ImplSDLRenderer3_NewFrame();
        ImGui_ImplSDL3_NewFrame();
        ImGui::NewFrame();

        int w = 0, h = 0;
        SDL_GetWindowSize(win, &w, &h);
        ImGui::SetNextWindowPos(ImVec2(0, 0));
        ImGui::SetNextWindowSize(ImVec2(float(w), float(h)));
        ImGui::Begin("##GameCodeProgress", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove | ImGuiWindowFlags_NoResize);
        bool ready = (g_progress.stage == Stage::Ready);
        ImGui::TextUnformatted(ready ? "The game is ready." : "Preparing the game for this PC. This only happens once.");
        ImGui::Spacing();
        ImGui::TextDisabled("%s", StageText().c_str());
        ImGui::Spacing();
        float frac = Fraction();
        char pct[32];
        std::snprintf(pct, sizeof(pct), "%d%%", int(frac * 100.0f));
        ImGui::ProgressBar(frac, ImVec2(-1.0f, 22.0f), pct);
        ImGui::Spacing();
        if (ready) {
            char del_lbl[96];
            std::snprintf(del_lbl, sizeof(del_lbl), "Delete compiler files (%llu MB) (X)",
                          (unsigned long long)(g_compiler_bytes >> 20));
            ImGui::Checkbox(del_lbl, &g_delete_compiler);
            ImGui::SameLine();
            if (ImGui::Button("Start (A)", ImVec2(110.0f, 34.0f))) {
                start_game = true;
                running = false;
            }
            ImGui::SameLine();
            if (ImGui::Button("Exit (B)", ImVec2(90.0f, 34.0f))) {
                start_game = false;
                running = false;
            }
        } else {
            ImGui::TextDisabled("%s", TimeLeftText().c_str());
        }
        ImGui::End();

        ImGui::Render();
        SDL_SetRenderDrawColor(ren, 10, 11, 10, 255);
        SDL_RenderClear(ren);
        ImGui_ImplSDLRenderer3_RenderDrawData(ImGui::GetDrawData(), ren);
        SDL_RenderPresent(ren);
        SDL_Delay(33);
    }

    worker.join();
    if (ok && g_delete_compiler) DeleteCompiler();

    ImGui_ImplSDLRenderer3_Shutdown();
    ImGui_ImplSDL3_Shutdown();
    ImGui::DestroyContext(ctx);
    SDL_DestroyRenderer(ren);
    SDL_DestroyWindow(win);
    SDL_EnableScreenSaver();
    if (temp_video) SDL_QuitSubSystem(SDL_INIT_VIDEO);

    if (!ok && !g_progress.cancel) ShowFailure(true);
    return ok && start_game;
}

}  // namespace

uint32_t RecommendedCompileJobs() { return uint32_t(ComputeCompileSlots()); }

bool PrepareGameCode(const GameFiles& game) {
    std::error_code ec;
    fs::create_directories(CompilerDir() / "work", ec);
    fs::path lock_path = CompilerDir() / "work" / ".build.lock";
    int lock_fd = ::open(lock_path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0644);
    if (lock_fd >= 0) (void)::flock(lock_fd, LOCK_EX);

    std::vector<Image> images = Images();
    std::vector<Target> stale = StaleTargets(game, images);
    for (const Target& target : stale) LOGR("Game code: building lib%s.so", target.image->exe.c_str());
    bool built = stale.empty() || BuildWithWindow(stale);

    if (lock_fd >= 0) {
        (void)::flock(lock_fd, LOCK_UN);
        ::close(lock_fd);
    }
    if (!built) return false;
    for (const Image& image : images)
        if (image.xbe == IMAGE_XBE && dispatch::Load(CodeLib(image))) return true;
    LOGE("Game code: the game's shared library could not be loaded.");
    if (HasDisplay() && !AutoStartRequested()) {
        SDL_ShowSimpleMessageBox(SDL_MESSAGEBOX_ERROR, WideToUtf8Simple(kGame.title).c_str(),
                                 "The game's code could not be loaded, see the log in the logs folder.", nullptr);
    }
    return false;
}

}  // namespace app
#endif  // __ANDROID__ / _WIN32 / POSIX
