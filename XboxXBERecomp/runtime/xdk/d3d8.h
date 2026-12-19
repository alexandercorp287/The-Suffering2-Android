#pragma once
#include <cstdint>
#include <filesystem>
#include <mutex>

#include "gpu/state.h"

namespace d3d {

struct CacheStats {
    bool enabled = false;
    uint32_t shaders = 0;
    uint32_t psos = 0;
    uint64_t disk_bytes = 0;
};

gpu::State& State();
std::recursive_mutex& Lock();
void InvalidateContiguous(uint32_t va, uint32_t size);
void FlushCaches();
CacheStats GetCacheStats();
void RequestCacheReset();
void RequestBackbufferCapture(const std::filesystem::path& bmp_path);
uint32_t VBlankCount();
void WaitNextVBlank(uint32_t observed_vblank, uint32_t max_wait_us);

}  // namespace d3d
