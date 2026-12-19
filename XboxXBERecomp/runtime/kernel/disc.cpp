#include "kernel/disc.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <vector>

#include "core/perf.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kernel {

namespace {

constexpr uint32_t kSector = 2048;
// the game partition: at the start of an xiso, past the video partition of a whole original Xbox disc dump
constexpr uint64_t kPartitions[] = {0, 0x18300000};
// volume descriptor, sector 32 of the partition: magic, root table sector and size, FILETIME, magic again at +0x7EC
constexpr uint32_t kVolume = 32 * kSector;
constexpr char kMagic[] = "MICROSOFT*XBOX*MEDIA";
constexpr size_t kMagicSize = sizeof(kMagic) - 1;
// A folder is a table of entries in a binary tree: +0 left and +2 right entry (in 4-byte units, 0 for none),
// +4 sector, +8 size, +0xC attributes (0x10 folder), +0xD name length, +0xE name. A table of 0xFF is empty.
constexpr uint32_t kEntryHead = 0xE;
constexpr uint8_t kFolder = 0x10;
constexpr uint32_t kMaxTable = 16 << 20;

// 32-stripe x 8-way x 64 KiB = 16 MiB sharded read-ahead cache for small/sequential XISO reads
constexpr uint32_t kCacheBlockShift = 16;
constexpr uint32_t kCacheBlockSize = 1u << kCacheBlockShift;
constexpr uint32_t kCacheStripes = 32;
constexpr uint32_t kCacheWays = 8;
constexpr uint32_t kCacheBypassBytes = 256u * 1024u;

std::unique_ptr<Disc> g_mounted;

bool SameName(std::string_view a, std::string_view b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](char x, char y) {
               return std::toupper(uint8_t(x)) == std::toupper(uint8_t(y));
           });
}

std::string Upper(std::string s) {
    for (char& c : s) c = char(std::toupper(uint8_t(c)));
    return s;
}

#ifdef _WIN32
struct AutoEvent {
    HANDLE h = CreateEventW(nullptr, TRUE, FALSE, nullptr);
    ~AutoEvent() {
        if (h) CloseHandle(h);
    }
};
#endif

}  // namespace

struct Disc::BlockCache {
    struct Slot {
        uint64_t block_idx = ~uint64_t(0);
        uint32_t valid_len = 0;
        uint64_t last_used = 0;
        uint8_t data[kCacheBlockSize];
    };
    struct Stripe {
        std::mutex mtx;
        uint64_t clock = 0;
        std::array<Slot, kCacheWays> slots;
    };
    std::array<Stripe, kCacheStripes> stripes;
};

Disc::Disc() = default;

Disc::~Disc() {
    cache_.reset();
    if (file_ == -1) return;
#ifdef _WIN32
    CloseHandle(HANDLE(file_));
#else
    ::close(int(file_));
#endif
}

// each read carries its own position, so threads reading at once do not queue on one handle
uint32_t Disc::ReadRawAt(uint64_t at, void* out, uint32_t len) const {
    if (len == 0) return 0;
#ifdef _WIN32
    thread_local AutoEvent event;
    OVERLAPPED o{};
    o.Offset = DWORD(at);
    o.OffsetHigh = DWORD(at >> 32);
    o.hEvent = event.h;
    DWORD got = 0;
    if (!ReadFile(HANDLE(file_), out, len, nullptr, &o) && GetLastError() != ERROR_IO_PENDING) return 0;
    if (!GetOverlappedResult(HANDLE(file_), &o, &got, TRUE)) return 0;
    return uint32_t(got);
#else
    uint32_t got = 0;
    auto* dst = static_cast<uint8_t*>(out);
    while (got < len) {
        ssize_t r = ::pread(int(file_), dst + got, size_t(len - got), off_t(at + got));
        if (r > 0) {
            got += uint32_t(r);
        } else if (r == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            return 0;
        }
    }
    return got;
#endif
}

uint32_t Disc::ReadAt(uint64_t at, void* out, uint32_t len) const {
    auto t0 = perf::Enabled() ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (len == 0 || (size_ > 0 && at >= size_)) {
        if (perf::Enabled()) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            perf::RecordDiscRead(0, ms);
        }
        return 0;
    }
    if (size_ > 0 && uint64_t(len) > size_ - at) len = uint32_t(size_ - at);

    uint32_t total_got = 0;
    if (!cache_ || len >= kCacheBypassBytes) {
        total_got = ReadRawAt(at, out, len);
    } else {
        thread_local std::array<uint8_t, kCacheBlockSize> scratch;
        auto* dst = static_cast<uint8_t*>(out);
        uint64_t cur_at = at;
        uint32_t rem = len;
        while (rem > 0) {
            const uint64_t block_idx = cur_at >> kCacheBlockShift;
            const uint32_t off_in_block = uint32_t(cur_at & (kCacheBlockSize - 1u));
            const uint32_t chunk = std::min<uint32_t>(rem, kCacheBlockSize - off_in_block);
            BlockCache::Stripe& stripe = cache_->stripes[size_t(block_idx & (kCacheStripes - 1u))];

            bool hit = false;
            uint32_t avail = 0;
            {
                std::lock_guard<std::mutex> lock(stripe.mtx);
                for (BlockCache::Slot& slot : stripe.slots) {
                    if (slot.block_idx == block_idx) {
                        slot.last_used = ++stripe.clock;
                        if (off_in_block < slot.valid_len) {
                            avail = std::min<uint32_t>(chunk, slot.valid_len - off_in_block);
                            std::memcpy(dst + total_got, slot.data + off_in_block, avail);
                        }
                        hit = true;
                        break;
                    }
                }
            }
            if (hit) {
                total_got += avail;
                if (avail < chunk) break;
                cur_at += avail;
                rem -= avail;
                continue;
            }

            // Perform OS I/O outside the stripe mutex so concurrent threads never block on disk reads.
            const uint64_t block_off = block_idx << kCacheBlockShift;
            const uint32_t to_read =
                (size_ > block_off) ? uint32_t(std::min<uint64_t>(kCacheBlockSize, size_ - block_off)) : kCacheBlockSize;
            const uint32_t got_block = ReadRawAt(block_off, scratch.data(), to_read);
            if (got_block == 0) break;

            {
                std::lock_guard<std::mutex> lock(stripe.mtx);
                BlockCache::Slot* target = nullptr;
                for (BlockCache::Slot& slot : stripe.slots) {
                    if (slot.block_idx == block_idx) {
                        target = &slot;
                        break;
                    }
                }
                if (!target) {
                    target = &stripe.slots[0];
                    for (BlockCache::Slot& slot : stripe.slots) {
                        if (slot.block_idx == ~uint64_t(0)) {
                            target = &slot;
                            break;
                        }
                        if (slot.last_used < target->last_used) target = &slot;
                    }
                    std::memcpy(target->data, scratch.data(), got_block);
                    target->block_idx = block_idx;
                    target->valid_len = got_block;
                }
                target->last_used = ++stripe.clock;
            }

            if (off_in_block < got_block) {
                avail = std::min<uint32_t>(chunk, got_block - off_in_block);
                std::memcpy(dst + total_got, scratch.data() + off_in_block, avail);
            }
            total_got += avail;
            if (avail < chunk) break;
            cur_at += avail;
            rem -= avail;
        }
    }

    if (perf::Enabled()) {
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        perf::RecordDiscRead(total_got, ms);
    }
    return total_got;
}

bool Disc::Open(const std::filesystem::path& path, std::string& error) {
    if (file_ != -1) {
#ifdef _WIN32
        CloseHandle(HANDLE(file_));
#else
        ::close(int(file_));
#endif
        file_ = -1;
    }
    cache_.reset();
    size_ = 0;
    path_ = path;
#ifdef _WIN32
    file_ = intptr_t(CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                 FILE_FLAG_OVERLAPPED, nullptr));
#else
    file_ = intptr_t(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
#endif
    if (file_ == -1) {
        error = "cannot open the file";
        return false;
    }
#ifdef _WIN32
    LARGE_INTEGER li{};
    if (GetFileSizeEx(HANDLE(file_), &li) && li.QuadPart > 0) size_ = uint64_t(li.QuadPart);
#else
    struct stat st{};
    if (::fstat(int(file_), &st) == 0 && st.st_size > 0) size_ = uint64_t(st.st_size);
#endif
    cache_ = std::make_unique<BlockCache>();
    for (uint64_t base : kPartitions) {
        uint8_t volume[kSector];
        if (ReadAt(base + kVolume, volume, kSector) != kSector || std::memcmp(volume, kMagic, kMagicSize) != 0 ||
            std::memcmp(volume + 0x7EC, kMagic, kMagicSize) != 0)
            continue;
        base_ = base;
        uint32_t sector, size;
        std::memcpy(&sector, volume + 0x14, 4);
        std::memcpy(&size, volume + 0x18, 4);
        std::memcpy(&time_, volume + 0x1C, 8);
        root_ = {{}, base + uint64_t(sector) * kSector, size, true, {}};
        if (!ReadDir(root_, 0)) {
            error = "its folders cannot be read";
            cache_.reset();
            return false;
        }
        return true;
    }
    cache_.reset();
    error = "no Xbox disc image";
    return false;
}

bool Disc::ReadDir(Entry& dir, int depth) {
    if (!dir.size) return true;
    if (depth > 32 || dir.size > kMaxTable) return false;
    std::vector<uint8_t> table(dir.size);
    if (ReadAt(dir.offset, table.data(), dir.size) != dir.size) return false;
    std::vector<bool> seen(dir.size / 4 + 1);
    std::vector<uint32_t> todo{0};
    while (!todo.empty()) {
        uint32_t at = todo.back();
        todo.pop_back();
        if (at + kEntryHead > dir.size || seen[at / 4]) continue;
        seen[at / 4] = true;
        uint16_t left, right;
        uint32_t sector, size;
        std::memcpy(&left, &table[at], 2);
        std::memcpy(&right, &table[at + 2], 2);
        if (left == 0xFFFF) continue;
        std::memcpy(&sector, &table[at + 4], 4);
        std::memcpy(&size, &table[at + 8], 4);
        uint8_t attributes = table[at + 0xC], length = table[at + 0xD];
        if (at + kEntryHead + length > dir.size) continue;
        if (left) todo.push_back(uint32_t(left) * 4);
        if (right) todo.push_back(uint32_t(right) * 4);
        dir.children.push_back({std::string(reinterpret_cast<const char*>(&table[at + kEntryHead]), length),
                                base_ + uint64_t(sector) * kSector, size, (attributes & kFolder) != 0, {}});
    }
    std::sort(dir.children.begin(), dir.children.end(),
              [](const Entry& a, const Entry& b) { return Upper(a.name) < Upper(b.name); });
    for (Entry& child : dir.children)
        if (child.dir && !ReadDir(child, depth + 1)) return false;
    return true;
}

const Disc::Entry* Disc::Find(const std::vector<std::string>& parts) const {
    std::vector<const Entry*> path{&root_};
    for (const std::string& part : parts) {
        if (part.empty() || part == ".") continue;
        if (part == "..") {
            if (path.size() > 1) path.pop_back();
            continue;
        }
        const Entry* dir = path.back();
        auto it = std::find_if(dir->children.begin(), dir->children.end(), [&](const Entry& e) { return SameName(e.name, part); });
        if (it == dir->children.end()) return nullptr;
        path.push_back(&*it);
    }
    return path.back();
}

const Disc::Entry* Disc::Find(std::string_view path) const {
    std::vector<std::string> parts;
    size_t s = 0;
    while (s <= path.size()) {
        size_t e = std::min(path.find('\\', s), path.size());
        parts.emplace_back(path.substr(s, e - s));
        s = e + 1;
    }
    return Find(parts);
}

uint32_t Disc::Read(const Entry& file, uint64_t pos, void* out, uint32_t len) const {
    if (file.dir || pos >= file.size) return 0;
    return ReadAt(file.offset + pos, out, uint32_t(std::min<uint64_t>(len, file.size - pos)));
}

bool Disc::Load(std::string_view path, std::vector<uint8_t>& out) const {
    const Entry* e = Find(path);
    if (!e || e->dir) return false;
    out.resize(e->size);
    return Read(*e, 0, out.data(), e->size) == e->size;
}

void MountDisc(std::unique_ptr<Disc> disc) { g_mounted = std::move(disc); }

const Disc* MountedDisc() { return g_mounted.get(); }

}  // namespace kernel
