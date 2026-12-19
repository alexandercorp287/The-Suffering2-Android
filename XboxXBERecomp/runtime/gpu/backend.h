#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <string>

#include "gpu/state.h"

namespace gpu {

// D3DCLEAR flags as the XDK defines them
enum : uint32_t {
    kClearTarget = 0xF0,  // ARGB channels
    kClearZ = 0x01,
    kClearStencil = 0x02,
};

struct CameraFrameData;

class Backend {
public:
    virtual ~Backend() = default;
    // the title's back buffer size, the output window may differ
    virtual bool Init(uint32_t width, uint32_t height) = 0;
    virtual void SetFrameCamera(const CameraFrameData& /*cam*/) {}
    // rects: count D3DRECTs (4 x int32), null for the whole viewport
    virtual void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                       uint32_t stencil) = 0;
    // indices: the title's 16 bit indices, null for non indexed draws, then start is the first vertex
    virtual void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) = 0;
    // src_kx, src_ky: the source's guest pixels per pixel of its image, above 1 where the console's frame buffer is
    // multisampled or drawn scaled down
    virtual void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects_va,
                      uint32_t dst_points_va, float src_kx, float src_ky) = 0;
    virtual void Present(const Surface& front) = 0;
    // the CPU is about to touch this resource's memory: write GPU results back first
    virtual void Sync(uint32_t data_va, uint32_t size) = 0;
    // a lock that does not wait for the GPU (NOOVERWRITE): a result a frame or two old is what the console gives too
    virtual void SyncLate(uint32_t data_va, uint32_t size = 0) = 0;
    // SyncLate in two for the render thread: DeliverLate (any thread) writes the newest finished copy to guest memory,
    // false when there is none recent; RecordLate (in order with the draws) starts a copy for a later lock
    virtual bool DeliverLate(uint32_t /*data_va*/, uint32_t /*size*/ = 0) { return false; }
    virtual void RecordLate(uint32_t) {}
    virtual void CancelLateRange(uint32_t /*va*/, uint32_t /*size*/) {}
    virtual void InvalidateRange(uint32_t /*va*/, uint32_t /*size*/) {}
    virtual void Flush() = 0;
    virtual void FlushCaches() {}
    virtual void PrewarmGuestShaders(const std::vector<VertexShader>& /*vs*/, const std::vector<PixelShader>& /*ps*/) {}
    virtual void SetGamma(const uint8_t* ramp /*3 x 256*/) = 0;
    // visibility tests: draws count passing pixels while simple[kMCountEnable / 4] is set, ClearReport zeroes the
    // count, GetReport writes it to a 16 byte report once the GPU is past those draws; without them it stays pending
    virtual void ClearReport() {}
    virtual void GetReport(uint32_t /*report*/) {}

    // the XDK's fences and busy checks against the render thread; a backend that draws at once is never behind
    virtual uint32_t Fence() { return ++fence_; }
    virtual bool FencePending(uint32_t) { return false; }
    virtual void WaitFence(uint32_t) {}
    virtual bool Busy(uint32_t /*resource*/) { return false; }
    virtual void WaitResource(uint32_t /*resource*/) {}
    // until the GPU has drawn present number n, counted from 0; any thread
    virtual void WaitGpuFrame(uint64_t /*n*/) {}

private:
    uint32_t fence_ = 0;
};

std::unique_ptr<Backend> CreateBackend();
// the same backend driven from a thread of its own: calls return once recorded
std::unique_ptr<Backend> CreateThreadedBackend(std::unique_ptr<Backend> inner);

// perf diagnostic: the title's thread recording for the render thread, and waiting on it
inline std::atomic<uint64_t> g_perf_capture_ns{0}, g_perf_wait_ns{0}, g_perf_waits{0};
inline std::atomic<uint64_t> g_perf_wait_kind_ns[6];  // read-back, resource, fence, flush, copy, next frame
inline std::atomic<uint64_t> g_perf_sync_late{0}, g_perf_sync_block{0};  // read-backs the title waited for, by cause

// F3: save the next frame, every draw and target, under diag::CaptureDir
inline std::atomic<bool> g_capture{false};

// Host-side display gamma applied on top of the title's D3D gamma ramp (1.0 = unchanged, >1 brightens midtones).
inline std::atomic<float> g_host_gamma{1.0f};

struct CacheStats {
    bool enabled = false;
    uint32_t shaders = 0;
    uint32_t psos = 0;
    uint64_t disk_bytes = 0;
};
CacheStats GetCacheStats();

struct ShaderWarmupStatus {
    bool active = false;
    bool completed = false;
    uint32_t done = 0;
    uint32_t total = 0;
    uint32_t compiled_new = 0;
    uint32_t cached_shaders = 0;
    uint32_t cached_psos = 0;
    double elapsed_ms = 0.0;
    uint64_t completed_ms = 0;
};
ShaderWarmupStatus GetShaderWarmupStatus();

void RequestCacheReset();
void RequestBackbufferCapture(const std::filesystem::path& bmp_path);

struct GpuCaps {
    std::string adapter_name;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
    uint32_t subsys_id = 0;
    uint32_t revision = 0;
    uint64_t dedicated_vram = 0;
    uint64_t shared_mem = 0;
    bool uma = false;
    bool cache_coherent_uma = false;
    bool tile_based = false;
    uint32_t max_feature_level = 0;
    uint32_t max_shader_model = 0;
    bool allow_tearing = false;
    uint64_t upload_ring_bytes = 0;
};

struct CameraFrameData {
    bool valid = false;
    bool is_3d_gameplay = false;
    float view[16] = {};
    float proj_rev[16] = {};
    float cam_pos[3] = {};
    float cam_fwd[3] = {};
    float near_plane = 32.0f;
    float fov_y_rad = 1.0f;
    float dt_ms = 16.667f;
    uint32_t guest_frame = 0;
    uint32_t session = 0;
    std::string level_path;
};

struct UpscalerStatus {
    uint32_t requested_mode = 0;
    uint32_t active_mode = 0;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t vp_w = 0;
    uint32_t vp_h = 0;
    uint32_t bb_w = 0;
    uint32_t bb_h = 0;
    bool temporal_active = false;
    bool fallback_active = false;
    bool dlss_available = false;
    bool fsr3_available = false;
    bool xess_available = false;
    std::string active_label;
    std::string status_detail;
};

struct UpscalerHostOps {
    void* ctx = nullptr;
    void (*transition)(void* ctx, void* res, uint32_t* cur_state, uint32_t want_state) = nullptr;
    void* (*compile)(void* ctx, const std::string& src, const char* entry, const char* profile, uint64_t* out_hash) = nullptr;
    bool (*create_or_load_compute_pso)(void* ctx, const wchar_t* name, const void* desc, void** out_pso) = nullptr;
    bool (*create_or_load_graphics_pso)(void* ctx, const wchar_t* name, const void* desc, void** out_pso) = nullptr;
    void (*flush)(void* ctx) = nullptr;
    bool (*upload)(void* ctx, uint64_t size, uint64_t align, void** out_res, uint64_t* out_off, uint8_t** out_cpu,
                   uint64_t* out_gpu) = nullptr;
    void* (*get_pipeline_library)(void* ctx) = nullptr;
};

struct UpscalerInitDesc {
    void* device = nullptr;
    void* queue = nullptr;
    void* cmd_list = nullptr;
    GpuCaps caps{};
    UpscalerHostOps host{};
};

struct UpscalerFrameDesc {
    void* cmd_list = nullptr;
    void* front_res = nullptr;
    void* front_view = nullptr;
    uint32_t* front_state = nullptr;
    uint32_t front_fmt = 0;
    void* scene_color_res = nullptr;
    uint32_t* scene_color_state = nullptr;
    uint32_t scene_color_fmt = 0;
    void* scene_depth_res = nullptr;
    uint32_t* scene_depth_state = nullptr;
    void* backbuffer_res = nullptr;
    uint32_t* backbuffer_state = nullptr;
    size_t backbuffer_rtv_ptr = 0;
    void* lut_res = nullptr;
    uint32_t* lut_state = nullptr;
    bool gamma = false;
    uint32_t render_w = 0;
    uint32_t render_h = 0;
    uint32_t vp_x = 0;
    uint32_t vp_y = 0;
    uint32_t vp_w = 0;
    uint32_t vp_h = 0;
    uint32_t bb_w = 0;
    uint32_t bb_h = 0;
    uint64_t frame_index = 0;
    bool jitter_active = false;
    float jitter_x = 0.0f;
    float jitter_y = 0.0f;
    CameraFrameData camera{};
};

class Upscaler {
public:
    virtual ~Upscaler() = default;
    virtual bool Init(const UpscalerInitDesc& desc) = 0;
    virtual void Shutdown() = 0;
    virtual void ResolveRenderSize(uint32_t vp_w, uint32_t vp_h, uint32_t guest_w, uint32_t guest_h, bool widescreen,
                                   uint32_t& out_render_w, uint32_t& out_render_h) = 0;
    virtual void BeginFrame(uint32_t render_w, uint32_t render_h, uint32_t vp_w, uint32_t vp_h,
                            const CameraFrameData& cam, bool& out_jitter_active, float& out_jitter_x,
                            float& out_jitter_y) = 0;
    virtual bool Execute(const UpscalerFrameDesc& frame) = 0;
    virtual void Prewarm(void* /*cmd_list*/, uint32_t /*render_w*/, uint32_t /*render_h*/, uint32_t /*vp_w*/,
                         uint32_t /*vp_h*/) {}
    virtual void ResetHistory() = 0;
    virtual UpscalerStatus GetStatus() const = 0;
};

using CameraCallback = CameraFrameData (*)();
void SetCameraCallback(CameraCallback cb);
CameraFrameData QueryCamera();
void SetUpscaler(Upscaler* upscaler);
Upscaler* GetUpscaler();
GpuCaps GetGpuCaps();
UpscalerStatus GetUpscalerStatus();

}  // namespace gpu
