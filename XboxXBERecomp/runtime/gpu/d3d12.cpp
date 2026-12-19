// The title's Direct3D 8 calls drawn with Direct3D 12
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <d3d12.h>
#include <d3d12sdklayers.h>
#include <d3dcompiler.h>
#include <dxgi1_6.h>
#include <wrl/client.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cwctype>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <imgui.h>
#include <backends/imgui_impl_dx12.h>
#include <backends/imgui_impl_win32.h>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "core/perf.h"
#include "gpu/backend.h"
#include "gpu/ext.h"
#include "gpu/shaders.h"
#include "gpu/texture.h"
#include "gpu/texturedumper.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

using Microsoft::WRL::ComPtr;

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;  // frames a target may go unused and still be read back
constexpr uint64_t kDefaultUploadSize = 64ull << 20;
constexpr uint64_t kDefaultUploadReserve = 8ull << 20;
constexpr uint32_t kSrvCount = 3 * 65536;
constexpr uint32_t kSamplerCount = 2048;
constexpr uint32_t kRtvCount = 1024;
constexpr uint32_t kDsvCount = 256;
constexpr DXGI_FORMAT kBgra = DXGI_FORMAT_B8G8R8A8_UNORM;
constexpr uint32_t kQueries = 8192;  // occlusion queries in flight, several frames of counted draws
constexpr uint32_t kNoQuery = ~0u;

// perf diagnostic: where a frame's time goes, logged once a second with diag::Perf
using PerfClock = std::chrono::steady_clock;
double PerfMs(PerfClock::time_point t) {
    return std::chrono::duration<double, std::milli>(PerfClock::now() - t).count();
}
struct Perf {
    // milliseconds
    double draw = 0;
    double assemble = 0;
    double bind = 0;
    double sig = 0;
    double texup = 0;
    double compile = 0;
    double clear = 0;
    double copy = 0;
    double present = 0;
    double wait = 0;
    double swap = 0;
    double sync = 0;
    // counts and bytes
    uint64_t draws = 0;
    uint64_t verts = 0;
    uint64_t upload = 0;
    uint64_t overflow = 0;
    uint64_t sigs = 0;
    uint64_t sig_bytes = 0;
    uint64_t texups = 0;
    uint64_t texup_bytes = 0;
    uint64_t newtex = 0;
    uint64_t targets = 0;
    uint64_t rtups = 0;
    uint64_t shrinks = 0;
    uint64_t syncs = 0;
    uint64_t psos = 0;
    uint64_t shaders = 0;
    uint64_t raw = 0;
    uint64_t lates = 0;
};
Perf g_perf;
Perf g_perf_prev;
struct PerfScope {
    double& acc;
    bool on = diag::Perf() || perf::Enabled();
    PerfClock::time_point t = on ? PerfClock::now() : PerfClock::time_point{};
    ~PerfScope() {
        if (on) acc += PerfMs(t);
    }
};

// F3 captures only with diag::CaptureDir set
bool CaptureOn() {
    if (diag::CaptureDir().empty()) LOG_FIRST(1, "capture: set XBE_CAPTURE_DIR");
    return !diag::CaptureDir().empty();
}

const char* kBlitHlsl = R"(
cbuffer B : register(b1) { float4 uvrect; float4 opts; };
Texture2D img : register(t0);
Texture2D lut : register(t1);
SamplerState ls : register(s0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    float2 t = float2((id << 1) & 2, id & 2);
    o.p = float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
    o.uv = uvrect.xy + t * uvrect.zw;
    return o;
}
float4 psmain(O i) : SV_Target {
    float4 c = 0;
    int n = max((int)opts.z, 1);
    float2 px = fwidth(i.uv);
    for (int y = 0; y < n; y++)
        for (int x = 0; x < n; x++) c += img.SampleLevel(ls, i.uv + px * ((float2(x, y) + 0.5) / n - 0.5), 0);
    c /= n * n;
    c.rgb *= opts.w;
    if (opts.x > 0) c.rgb = float3(lut.Sample(ps, float2(c.r, 0.5)).r, lut.Sample(ps, float2(c.g, 0.5)).g, lut.Sample(ps, float2(c.b, 0.5)).b);
    return float4(c.rgb, opts.y > 0 ? c.a : 1);
}
)";

// Depth is reversed in a 32 bit float buffer: 1 at the near clip, 0 at the far one, where a float keeps its finest
// steps; a 24 bit buffer storing z / w lost the steps that told distant surfaces apart
constexpr DXGI_FORMAT kDepthTypeless = DXGI_FORMAT_R32G8X24_TYPELESS;
constexpr DXGI_FORMAT kDepthFormat = DXGI_FORMAT_D32_FLOAT_S8X24_UINT;
constexpr DXGI_FORMAT kDepthRead = DXGI_FORMAT_R32_FLOAT_X8X24_TYPELESS;
constexpr float kDepthFar = 0;

const char* kDepthHlsl = R"(
Texture2D<float> img : register(t0);
SamplerState ps : register(s1);
struct O { float4 p : SV_Position; float2 uv : TEXCOORD0; };
O vs(uint id : SV_VertexID) {
    O o;
    o.uv = float2((id << 1) & 2, id & 2);
    o.p = float4(o.uv * float2(2, -2) + float2(-1, 1), 0, 1);
    return o;
}
float psmain(O i) : SV_Depth { return img.SampleLevel(ps, i.uv, 0); }
)";

const char* kClearHlsl = R"(
cbuffer B : register(b1) { float4 colour; };
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 t = float2((id << 1) & 2, id & 2);
    return float4(t * float2(2, -2) + float2(-1, 1), 0, 1);
}
float4 psmain() : SV_Target { return colour; }
)";

float Bits(uint32_t v) {
    float f;
    std::memcpy(&f, &v, 4);
    return f;
}

void Color(uint32_t argb, float* o) {
    o[0] = ((argb >> 16) & 255) / 255.0f;
    o[1] = ((argb >> 8) & 255) / 255.0f;
    o[2] = (argb & 255) / 255.0f;
    o[3] = (argb >> 24) / 255.0f;
}

// D3DBLEND, the console uses GL values
constexpr uint32_t kBlendDestColor = 0x306;  // D3DBLEND_DESTCOLOR

D3D12_BLEND Blend(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return D3D12_BLEND_ZERO;
        case 1: return D3D12_BLEND_ONE;
        case 0x300: return alpha ? D3D12_BLEND_SRC_ALPHA : D3D12_BLEND_SRC_COLOR;
        case 0x301: return alpha ? D3D12_BLEND_INV_SRC_ALPHA : D3D12_BLEND_INV_SRC_COLOR;
        case 0x302: return D3D12_BLEND_SRC_ALPHA;
        case 0x303: return D3D12_BLEND_INV_SRC_ALPHA;
        case 0x304: return D3D12_BLEND_DEST_ALPHA;
        case 0x305: return D3D12_BLEND_INV_DEST_ALPHA;
        case kBlendDestColor: return alpha ? D3D12_BLEND_DEST_ALPHA : D3D12_BLEND_DEST_COLOR;
        case 0x307: return alpha ? D3D12_BLEND_INV_DEST_ALPHA : D3D12_BLEND_INV_DEST_COLOR;
        case 0x308: return D3D12_BLEND_SRC_ALPHA_SAT;
        case 0x8001: case 0x8003: return D3D12_BLEND_BLEND_FACTOR;
        case 0x8002: case 0x8004: return D3D12_BLEND_INV_BLEND_FACTOR;
        default: return D3D12_BLEND_ONE;
    }
}

// D3DBLENDOP, GL values
D3D12_BLEND_OP BlendOp(uint32_t v) {
    switch (v) {
        case 0x800A: return D3D12_BLEND_OP_SUBTRACT;
        case 0x800B: return D3D12_BLEND_OP_REV_SUBTRACT;
        case 0x8007: return D3D12_BLEND_OP_MIN;
        case 0x8008: return D3D12_BLEND_OP_MAX;
        default: return D3D12_BLEND_OP_ADD;
    }
}

// D3DCMP_NEVER 0x200 to D3DCMP_ALWAYS 0x207, D3D12's order from 1
D3D12_COMPARISON_FUNC Cmp(uint32_t v) {
    uint32_t n = v >= 0x200 && v <= 0x207 ? v - 0x200 : 7;
    return D3D12_COMPARISON_FUNC(n + 1);
}

// D3DSTENCILOP, GL values
D3D12_STENCIL_OP StencilOp(uint32_t v) {
    switch (v) {
        case 0: return D3D12_STENCIL_OP_ZERO;
        case 0x1E01: return D3D12_STENCIL_OP_REPLACE;
        case 0x1E02: return D3D12_STENCIL_OP_INCR_SAT;
        case 0x1E03: return D3D12_STENCIL_OP_DECR_SAT;
        case 0x150A: return D3D12_STENCIL_OP_INVERT;
        case 0x8507: return D3D12_STENCIL_OP_INCR;
        case 0x8508: return D3D12_STENCIL_OP_DECR;
        default: return D3D12_STENCIL_OP_KEEP;
    }
}

// D3DTADDRESS: 1 wrap, 2 mirror, 3 clamp, 4 border, 5 clamp to edge
D3D12_TEXTURE_ADDRESS_MODE Address(uint32_t v) {
    switch (v) {
        case 2: return D3D12_TEXTURE_ADDRESS_MODE_MIRROR;
        case 3: case 5: return D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
        case 4: return D3D12_TEXTURE_ADDRESS_MODE_BORDER;
        default: return D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    }
}

DXGI_FORMAT HostFormat(Host h) {
    switch (h) {
        case Host::BC1: return DXGI_FORMAT_BC1_UNORM;
        case Host::BC2: return DXGI_FORMAT_BC2_UNORM;
        case Host::BC3: return DXGI_FORMAT_BC3_UNORM;
        case Host::R32F: return DXGI_FORMAT_R32_FLOAT;
        default: return DXGI_FORMAT_B8G8R8A8_UNORM;
    }
}

constexpr uint32_t kFmtD16 = 0x2C;     // D3DFMT_D16
constexpr uint32_t kFmtLinD16 = 0x30;  // D3DFMT_LIN_D16

// TexInfo::shadow of a depth texture
uint8_t ShadowDepthKind(uint32_t format) { return format == kFmtD16 || format == kFmtLinD16 ? 2 : 1; }

// bytes per row of a 32 bit surface in guest memory, rounded to 64
uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }

// rows of a texture upload start D3D12_TEXTURE_DATA_PITCH_ALIGNMENT apart
uint32_t UploadPitch(uint32_t row_bytes) { return (row_bytes + 255) & ~255u; }

D3D12_RESOURCE_DESC BufferDesc(uint64_t bytes) {
    D3D12_RESOURCE_DESC bd{};
    bd.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    bd.Width = bytes;
    bd.Height = 1;
    bd.DepthOrArraySize = 1;
    bd.MipLevels = 1;
    bd.SampleDesc.Count = 1;
    bd.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return bd;
}

// one level, one sample: callers set Flags where they differ
D3D12_RESOURCE_DESC Texture2DDesc(DXGI_FORMAT fmt, uint64_t w, uint32_t h) {
    D3D12_RESOURCE_DESC td{};
    td.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = 1;
    td.MipLevels = 1;
    td.Format = fmt;
    td.SampleDesc.Count = 1;
    return td;
}

// MemSig hashes a surface up to kSigWholeMax bytes whole (8-byte word lanes), larger ones on every 4 KB page
constexpr uint32_t kSigWholeMax = 524288;
constexpr uint32_t kSigPageStep = 4096;
constexpr uint32_t kSigPageSampleBytes = 256;

inline bool RangesOverlap(uint32_t a, uint32_t a_size, uint32_t b, uint32_t b_size) {
    if (!a_size || !b_size) return false;
    uint64_t a_end = uint64_t(a) + a_size;
    uint64_t b_end = uint64_t(b) + b_size;
    return uint64_t(a) < b_end && uint64_t(b) < a_end;
}

inline uint64_t Mix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return x;
}

uint64_t FastMemHash64(const uint8_t* p, size_t n, uint64_t seed) {
    constexpr uint64_t kP1 = 0x9E3779B185EBCA87ull;
    constexpr uint64_t kP2 = 0xC2B2AE3D27D4EB4Full;
    uint64_t h0 = seed ^ (kP1 + uint64_t(n));
    uint64_t h1 = seed ^ kP2;
    uint64_t h2 = seed + kP1;
    uint64_t h3 = seed - kP2;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, p + i + 0, 8);
        std::memcpy(&w1, p + i + 8, 8);
        std::memcpy(&w2, p + i + 16, 8);
        std::memcpy(&w3, p + i + 24, 8);
        h0 = (h0 ^ (w0 * kP2)) * kP1;
        h1 = (h1 ^ (w1 * kP2)) * kP1;
        h2 = (h2 ^ (w2 * kP2)) * kP1;
        h3 = (h3 ^ (w3 * kP2)) * kP1;
    }
    uint64_t h = Mix64(h0) ^ (Mix64(h1) * kP1) ^ Mix64(h2 + kP2) ^ Mix64(h3);
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        std::memcpy(&w, p + i, 8);
        h = Mix64(h ^ (w * kP2));
    }
    for (; i < n; ++i) {
        h = (h ^ p[i]) * 1099511628211ull;
    }
    return Mix64(h);
}

uint64_t MemSig(uint32_t data, uint32_t total) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(data));
    uint64_t sig = Mix64(0x9E3779B97F4A7C15ull ^ uint64_t(total));
    g_perf.sigs++;
    if (total <= kSigWholeMax) {
        g_perf.sig_bytes += total;
        return FastMemHash64(p, total, sig);
    }
    uint32_t hashed = 0;
    for (uint32_t off = 0; off < total; off += kSigPageStep) {
        uint32_t chunk = std::min<uint32_t>(kSigPageSampleBytes, total - off);
        sig = FastMemHash64(p + off, chunk, sig ^ off);
        hashed += chunk;
    }
    if (total > kSigPageSampleBytes) {
        sig = FastMemHash64(p + total - kSigPageSampleBytes, kSigPageSampleBytes, sig ^ total);
        hashed += kSigPageSampleBytes;
    }
    g_perf.sig_bytes += hashed;
    return sig;
}

// MemSig samples a big surface and misses small writes (XFONT text): after a Sync every byte is compared
bool Changed(const Target& t) {
    if (t.drawn || t.read.empty()) return false;
    uint32_t row = t.gw * 4;
    uint32_t pitch = GuestPitch(t.gw);
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++) {
        if (std::memcmp(p + size_t(y) * pitch, &t.read[size_t(y) * row], row)) return true;
    }
    return false;
}

// a lock alone proves nothing, reads lock too: only changed bytes mean the CPU wrote it
bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

struct Tex {
    ComPtr<ID3D12Resource> res;
    uint32_t slab_id = UINT32_MAX;
    uint64_t slab_off = 0;
    uint64_t slab_size = 0;
    bool needs_aliasing_barrier = false;
    TextureDesc d;
    DXGI_FORMAT fmt = DXGI_FORMAT_UNKNOWN;
    uint32_t levels = 1;
    uint64_t sig = 0;
    uint64_t epoch = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;  // hash of the colours a P8 texture was decoded with
    uint8_t flags = 0;  // Extension::Decoded's
    const Tex* swap = nullptr;  // the texture pack's image drawn in its place
    uint64_t pack_key = 0;      // its pack image is still loading
    uint32_t pack_gen = 0;      // texturedumper::Generation the key was taken at, 0 after new bytes
};

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];  // per register: DXGI format, buffer << 8, offset << 16
    uint32_t blend;
    uint32_t src;
    uint32_t dst;
    uint32_t op;
    uint32_t wmask;
    uint32_t zen;
    uint32_t zwrite;
    uint32_t zfunc;
    uint32_t sten;
    uint32_t sfunc;
    uint32_t smask;
    uint32_t swmask;
    uint32_t sfail;
    uint32_t szfail;
    uint32_t spass;
    uint32_t cull;
    uint32_t ccw;
    uint32_t fill;
    int32_t zbias;
    float zslope;
    uint32_t rtfmt;
    uint32_t sprite;  // DrawShaders::sprite
};

// Blit's settings past the source and its rectangle
struct BlitOptions {
    bool gamma = false;       // through the gamma lookup
    bool alpha = false;       // the source's alpha, else 1
    uint32_t taps = 1;        // n x n box filter per pixel
    float mul = 1;            // colour scale
    DXGI_FORMAT rtv = kBgra;  // the target's format
    bool over = false;        // premultiplied over the target, which keeps its alpha
};

// Shrink's settings past the source and the size
struct ShrinkOptions {
    uint32_t taps = 1;
    // into: a copy from an earlier call to draw over again, in state into_state
    ID3D12Resource* into = nullptr;
    D3D12_RESOURCE_STATES into_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    float mul = 1;
};

// a draw's four texture stages: BindStageTexturesAndTargets fills them, the constants, views and samplers read them
struct DrawTextures {
    TexInfo info[4];
    D3D12_SHADER_RESOURCE_VIEW_DESC sv[4];
    ID3D12Resource* res[4];
    bool rt[4] = {};            // stage samples a render target
    float k[4] = {1, 1, 1, 1};  // Extension::Sample's k
    float wide[4] = {};         // host texels per console texel of a target read into a smaller one, 0 otherwise
};

// what the last draw set on the command list, so the next one sets only what differs; anything else that sets them
// clears it
struct DrawBinds {
    ID3D12PipelineState* pso = nullptr;
    D3D_PRIMITIVE_TOPOLOGY topology = D3D_PRIMITIVE_TOPOLOGY_UNDEFINED;
    bool rasterizer = false;  // viewport and scissor hold
    D3D12_VIEWPORT viewport{};
    D3D12_RECT scissor{};
    bool output = false;  // blend and stencil hold
    float blend[4] = {};
    uint32_t stencil = 0;
    D3D12_GPU_VIRTUAL_ADDRESS vsc = 0;  // root constant buffers
    D3D12_GPU_VIRTUAL_ADDRESS dc = 0;
    uint32_t views = UINT32_MAX;  // root descriptor table slots
    uint32_t samplers = UINT32_MAX;
};

// the last targets EnsureTarget and FindTarget marked used, so target_used_ is written once a frame each
struct UsedTarget {
    uint32_t data = 0;
    uint64_t frame = UINT64_MAX;
};

// a draw's shaders: what they are made from, their cache keys, the hashes Compile returned and the compiled blobs
struct DrawShaders {
    bool prog = false;  // a vertex program, else the fixed function pipeline
    bool quad = false;
    bool fixed_transform = false;  // fixed function on untransformed vertices: the shader reads matrices and lights
    bool sprite = false;           // a program's points drawn as point sprites (SpriteHlsl)
    FixedKey fk;
    uint64_t vkey = 0;
    uint64_t vh = 0;
    uint64_t pkey = 0;
    uint64_t ph = 0;
    ID3DBlob* vs_code = nullptr;
    ID3DBlob* ps_code = nullptr;
};

// the render target's console size in pixels, or the depth buffer's without one
struct GuestExtent {
    uint32_t w;
    uint32_t h;
};

class D3D12Backend final : public Backend, public Context {
public:
    ~D3D12Backend() override;
    bool Init(uint32_t width, uint32_t height) override;
    void Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
               uint32_t stencil) override;
    void Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) override;
    void Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects, uint32_t dst_points,
              float src_kx, float src_ky) override;
    void Present(const Surface& front) override;
    void WaitGpuFrame(uint64_t n) override;
    void Sync(uint32_t data, uint32_t size) override;
    void SyncLate(uint32_t data, uint32_t size = 0) override;
    bool DeliverLate(uint32_t data, uint32_t size = 0) override;
    void RecordLate(uint32_t data) override;
    void CancelLateRange(uint32_t va, uint32_t size) override;
    void InvalidateRange(uint32_t va, uint32_t size) override;
    void Flush() override;
    void FlushCaches() override;
    void PrewarmGuestShaders(const std::vector<VertexShader>& vs, const std::vector<PixelShader>& ps) override;
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    // done once the list being recorded, the next fence value, has run
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_, fence_value_ + 1}); }
    void SetFrameCamera(const CameraFrameData& cam) override {
        queued_camera_ = cam;
        has_queued_camera_ = true;
    }

    ID3D12Device* Device() override { return dev_.Get(); }
    ID3D12GraphicsCommandList* List() override { return cl_.Get(); }
    void Release(ComPtr<ID3D12Resource> r) override { CurrentFrame().garbage.push_back(std::move(r)); }
    D3D12_CPU_DESCRIPTOR_HANDLE View(const Target& t) override { return Cpu(rtv_heap_.Get(), t.view, rtv_inc_); }
    void Unbind() override { bound_rt_ = bound_ds_ = nullptr; }
    void Capture(Target& t, const char* tag, float mul) override;
    float Scale() const override { return scale_; }
    void GuestSize(uint32_t& w, uint32_t& h) const override {
        w = guest_w_;
        h = guest_h_;
    }
    uint64_t Presents() const override { return presents_; }

private:
    struct SlabFree {
        uint64_t off = 0;
        uint64_t size = 0;
    };
    struct TexSlab {
        ComPtr<ID3D12Heap> heap;
        std::vector<SlabFree> free_list;
    };
    struct SlabRetire {
        uint32_t slab = UINT32_MAX;
        uint64_t off = 0;
        uint64_t size = 0;
    };
    struct SrcMetaEntry {
        uint64_t src_key = 0;
        uint64_t blob_hash = 0;
    };
    struct FixedVsRecipe {
        uint64_t vkey = 0;
        uint64_t decode = 0;
        FixedKey fk{};
        uint16_t regs = 0;
        uint8_t pretransformed = 0;
        uint8_t quad = 0;
        uint32_t pad = 0;
    };
    struct PixelRecipe {
        uint64_t key = 0;
        PixelKey pk{};
    };
    struct CacheSaveJob {
        std::filesystem::path dir;
        bool write_shaders = false;
        std::vector<uint8_t> shaders_bytes;
        bool write_pso = false;
        std::filesystem::path pso_path;
        std::vector<uint8_t> pso_bytes;
        bool write_meta = false;
        std::filesystem::path meta_path;
        std::vector<uint8_t> meta_bytes;
        bool write_recipes = false;
        std::vector<uint8_t> recipes_bytes;
    };
    struct Frame {
        ComPtr<ID3D12CommandAllocator> alloc;
        ComPtr<ID3D12Resource> upload;
        uint8_t* map = nullptr;
        uint64_t used = 0;
        uint64_t fence = 0;
        std::vector<ComPtr<ID3D12Resource>> garbage;
        std::vector<SlabRetire> slab_garbage;
        uint32_t srv = 0;
        bool ts_valid = false;
    };
    struct Alloc {
        ID3D12Resource* res;
        uint64_t off;
        uint8_t* cpu;
        D3D12_GPU_VIRTUAL_ADDRESS gpu;
    };

    Alloc Upload(uint64_t size, uint64_t align = 256);
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    uint32_t AllocSrvSlots(uint32_t n);
    D3D12_CPU_DESCRIPTOR_HANDLE Cpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto c = h->GetCPUDescriptorHandleForHeapStart();
        c.ptr += size_t(i) * inc;
        return c;
    }
    D3D12_GPU_DESCRIPTOR_HANDLE Gpu(ID3D12DescriptorHeap* h, uint32_t i, uint32_t inc) {
        auto g = h->GetGPUDescriptorHandleForHeapStart();
        g.ptr += uint64_t(i) * inc;
        return g;
    }
    void Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) override;
    void Begin();
    void Submit(bool wait);
    void WaitFence(uint64_t value);
    void SetFullViewport(uint32_t w, uint32_t h);
    void SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h);
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], bool gamma, bool alpha, uint32_t taps = 1,
              float mul = 1, DXGI_FORMAT rtv = kBgra) override {
        Blit(src, fmt, uvrect, BlitOptions{.gamma = gamma, .alpha = alpha, .taps = taps, .mul = mul, .rtv = rtv});
    }
    void Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o);
    uint32_t EnsureBlitSamplers();
    void DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                        std::optional<uint32_t> sampler_slot = {});
    ID3D12Resource* Feedback(Target& t) override;
    void Resolve(Target& t) {
        if (t.range != 1 && ext_) ext_->Resolve(*this, t);
    }
    // Pass, then its step
    void Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh, uint32_t w,
              uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3], const float p[8],
              float blend) override;
    ID3D12PipelineState* EnsurePassPipeline(const char* hlsl, const char* entry, DXGI_FORMAT rtv, float blend);
    // Draw, in call order, each callee right after its caller
    bool DepthCopy(const State& s);
    ID3D12PipelineState* EnsureDepthCopyPipeline();
    void DrawDepthCopy(Target& src, Target& dst, ID3D12PipelineState* pso);
    bool AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices,
                      Assembled& a);
    bool BindTargets(const State& s);
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    ID3D12Resource* BindTexture(const State& s, int stage, DrawTextures& stages);
    ID3D12Resource* BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                      DrawTextures& stages);
    ID3D12Resource* BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                     DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours,
                       bool same);
    void UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    void KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k);
    ID3D12PipelineState* EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps);
    void FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps, D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const;
    void ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, bool sprite);
    float TargetScale() const;  // host pixels per console pixel of the bound target (x)
    float TargetScaleY() const;
    float RenderTargetShiftX(const State& s, const DrawShaders& sh) const;
    float RenderTargetShiftY(const State& s, const DrawShaders& sh) const;
    void FillDepthConstants(const State& s, const DrawShaders& sh, const PsoKey& k, DrawConstants& c) const;
    uint8_t* UploadVertexConstants(const State& s);
    void UploadConstants(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k,
                         const DrawTextures& stages, GuestExtent size, DrawConstants& c);
    void FillTextureConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages, DrawConstants& c);
    void FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c);
    void CaptureDraw(const State& s, uint32_t prim, uint32_t count, const PsoKey& k, const DrawConstants& c,
                     const DrawTextures& stages);
    void CaptureTextures(const State& s, const DrawTextures& stages);
    void EndDrawCapture(const State& s, const Assembled& a, uint32_t count, const DrawConstants& c);
    void CaptureInputs(const State& s, const Assembled& a, const DrawConstants& c);
    void CaptureShaders(const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk);
    void CaptureShader(const char* kind, uint64_t key, const std::string& src);
    void SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawShaders& sh, DrawTextures& stages);
    uint32_t EnsureViewSet(const DrawTextures& stages);
    uint32_t EnsureStageSamplers(const State& s, const DrawTextures& stages, uint8_t clamp_mask);
    void SetViewportScissor(const State& s, GuestExtent size);
    void SetBlendFactorStencilRef(const State& s);
    void UpdateTargetUsed(uint32_t data);
    void DrawGeometry(const Assembled& a);
    void UploadVertexBuffers(const Assembled& a);
    // visibility tests
    bool EnsureQueries();
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();
    // shaders by source hash: Compile returns the bytecode and sets hash
    ID3DBlob* Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    // Blit's pipeline
    ID3D12PipelineState* EnsureBlitPipeline(DXGI_FORMAT rtv, bool over = false);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps, DXGI_FORMAT rtv) const;
    // Init, in order, each callee right after its caller
    bool CreateDevice();
    bool CreateSwapChain(HWND hwnd);
    bool CreateHeaps();
    uint32_t CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible, ComPtr<ID3D12DescriptorHeap>& out);
    void CreateBackBufferViews();
    bool CreateRootSignature();
    bool CreateFrames();
    bool CreateGammaLut();
    void LoadSettings();
    void ComputeRenderExtents(uint32_t& out_rw, uint32_t& out_rh, uint32_t& out_vpx, uint32_t& out_vpy,
                              uint32_t& out_vpw, uint32_t& out_vph) const;
    void InitUpscaler();
    void ParseCaptureCli();
    std::filesystem::path PsoCachePath() const;
    std::filesystem::path PsoMetaPath() const;
    bool AllocTexSlab(uint64_t size, uint64_t align, uint32_t& out_slab, uint64_t& out_off);
    void FreeSlabRange(uint32_t slab, uint64_t off, uint64_t size);
    void FreeSlabGarbage(Frame& f);
    void RetireTex(Tex& tx);
    void StartSaveThread();
    void DrainSaveThread();
    void StopSaveThread();
    void SaveWorkerLoop();
    // Present, in call order, each callee right after its caller; DrawFrame runs the two after it
    void FinishCapture(const Surface& front);
    void StartCapture();
    void ResizeSwap();
    void UploadGammaRamp();
    void DrawFrame(Target* t, uint32_t bi);
    void BlitFrame(Target& t);
    void RenderUi();
    void ReleaseOldTextures();
    void ResetFrame();
    void CountFps();
    void ApplySettings();
    ComPtr<ID3D12Resource> Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt, uint32_t w,
                                  uint32_t h, const ShrinkOptions& o = {});
    bool ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    void CapStep(const Surface& rt);
    // a resource CapSave shrinks to w x h and writes, in state *state, colour times mul
    struct CapImage {
        ID3D12Resource* res;
        D3D12_RESOURCE_STATES* state;
        DXGI_FORMAT fmt;
        uint32_t w;
        uint32_t h;
        float mul = 1;
    };
    void CapSave(const CapImage& img, const char* name);
    void CapSave(Target& t, const char* name);
    // a surface's place in targets_: its key, console size and entry, end when it has none
    struct TargetSlot {
        uint32_t data;
        uint64_t key;
        uint32_t gw;
        uint32_t gh;
        std::unordered_map<uint64_t, Target>::iterator it;
        bool sized;  // the entry is there at the surface's size
    };
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    // EnsureTarget's steps, in call order
    TargetSlot FindTargetSlot(const Surface& s, bool depth, uint64_t alt);
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    bool TargetStale(uint32_t data) const;
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    bool CreateTargetResource(Target& t, const Surface& s);
    bool CreateTargetView(Target& t);
    // UploadTarget, then its step
    void UploadTarget(Target& t, const Surface& s);
    ComPtr<ID3D12Resource> CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w, uint32_t h);
    // Clear's arguments past the state
    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };
    void ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs);
    void ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs);
    ID3D12PipelineState* EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask);
    // Copy's guest lists: count src_rects, dst_points 0 or one per rect
    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1, ky = 1;  // Copy's src_kx, src_ky
    };
    void CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                    const CopyList& l);
    void CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state, Target& dst_t,
                      const CopyList& l);
    // the target as a guest sized BGRA copy source, and the shrunk copy that holds it when it is not one already
    struct CopySource {
        ID3D12Resource* res;
        ComPtr<ID3D12Resource> down;
    };
    CopySource PrepareCopySource(Target& t, const ShrinkOptions& o);
    // RecordLate's steps, under late_lock_
    struct Late;
    void ResetLate(Late& l, const Target& t);
    ID3D12Resource* PrepareLateSource(Target& t, Late& l);
    void RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src);

    void InitCaches();
    void PrewarmBuiltinPipelines();
    size_t CompileBatchParallel(const std::vector<ShaderPrewarmItem>& batch);
    size_t BuildDeferredPsos();
    void DrainAsyncPrewarm(bool wait);
    void StopAsyncPrewarm();
    void LoadAndPrewarmRecipes();
    void PrewarmCachedPsos();
    void SaveCaches(bool sync = false, bool include_pso_lib = true);
    void ResetCaches();
    void PublishCacheStats();
    bool CreateOrLoadPso(const wchar_t* name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d,
                         ComPtr<ID3D12PipelineState>& out);
    bool CreateOrLoadComputePso(const wchar_t* name, const D3D12_COMPUTE_PIPELINE_STATE_DESC& d,
                                ComPtr<ID3D12PipelineState>& out);

    ComPtr<IDXGIFactory4> factory_;
    ComPtr<IDXGIAdapter3> adapter3_;
    ComPtr<ID3D12Device> dev_;
    ComPtr<ID3D12Device1> dev1_;
    DXGI_ADAPTER_DESC1 adapter_desc_{};
    GpuCaps caps_{};
    uint64_t total_sys_mem_ = 0;
    uint64_t upload_size_ = kDefaultUploadSize;
    uint64_t upload_reserve_ = kDefaultUploadReserve;
    bool cache_enabled_ = false;
    std::filesystem::path cache_dir_;
    std::mutex cache_lock_;
    std::vector<std::pair<uint64_t, std::vector<uint8_t>>> shader_cache_entries_;
    std::unordered_set<uint64_t> disk_blob_pending_;
    std::unordered_set<uint64_t> known_src_keys_;
    std::unordered_set<uint64_t> known_pso_keys_;
    std::unordered_set<uint64_t> known_fixed_vs_recipes_;
    std::unordered_set<uint64_t> known_pixel_ps_recipes_;
    std::vector<SrcMetaEntry> src_meta_entries_;
    std::vector<PsoKey> pso_meta_entries_;
    std::vector<PsoKey> deferred_pso_keys_;
    std::vector<FixedVsRecipe> fixed_vs_recipes_;
    std::vector<PixelRecipe> pixel_ps_recipes_;
    std::vector<uint8_t> pso_init_blob_;  // must outlive pso_lib_ per ID3D12Device1::CreatePipelineLibrary contract
    ComPtr<ID3D12PipelineLibrary> pso_lib_;
    bool shaders_dirty_ = false;
    bool pso_dirty_ = false;
    bool meta_dirty_ = false;
    bool recipes_dirty_ = false;
    uint64_t cache_dirty_frame_ = 0;
    std::mutex save_mtx_;
    std::condition_variable save_cv_;
    std::condition_variable save_done_cv_;
    std::thread save_thread_;
    bool save_stop_ = false;
    bool save_has_pending_ = false;
    bool save_writing_ = false;
    CacheSaveJob save_pending_{};
    struct AsyncReadyShader {
        uint64_t src_key = 0;
        uint64_t blob_hash = 0;
        ComPtr<ID3DBlob> blob;
    };
    std::mutex async_pw_mtx_;
    std::vector<AsyncReadyShader> async_pw_ready_;
    std::vector<std::pair<uint64_t, uint64_t>> async_pw_links_;
    std::thread async_pw_thread_;
    std::atomic<bool> async_pw_running_{false};
    std::atomic<bool> async_pw_done_flag_{false};
    std::atomic<bool> async_pw_stop_{false};
    PerfClock::time_point async_pw_t0_{};
    size_t async_pw_vs_in_ = 0;
    size_t async_pw_ps_in_ = 0;
    size_t async_pw_compiled_ = 0;
    std::vector<TexSlab> tex_slabs_;
    std::vector<uint8_t> upload_px_;
    ComPtr<ID3D12Resource> upload_tex_;
    uint32_t upload_tex_w_ = 0;
    uint32_t upload_tex_h_ = 0;
    D3D12_RESOURCE_STATES upload_tex_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    ComPtr<ID3D12Resource> rb_buf_;
    uint64_t rb_cap_ = 0;
    ComPtr<ID3D12Resource> sync_down_;
    uint32_t sync_down_w_ = 0;
    uint32_t sync_down_h_ = 0;
    D3D12_RESOURCE_STATES sync_down_state_ = D3D12_RESOURCE_STATE_COPY_SOURCE;
    ComPtr<ID3D12CommandQueue> queue_;
    ComPtr<IDXGISwapChain3> swap_;
    UINT swap_flags_ = 0;
    HANDLE swap_waitable_ = nullptr;
    ComPtr<ID3D12Resource> bb_[kFrames];
    ComPtr<ID3D12Fence> fence_;
    HANDLE event_ = nullptr;
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    ComPtr<ID3D12QueryHeap> ts_heap_;
    ComPtr<ID3D12Resource> ts_rb_;
    uint64_t* ts_map_ = nullptr;
    uint64_t ts_freq_ = 0;
    bool ts_started_ = false;
    double last_gpu_ms_ = 0.0;
    // texture view sets made since the descriptor ring last started over, by a hash of their resources and views, to
    // their first slot; resources freed in that time go to the frame's garbage, so no other one takes their address
    std::unordered_map<uint64_t, uint32_t> view_sets_;
    uint64_t view_sets_frame_ = UINT64_MAX;
    // the constants last uploaded in this command list, reused while a draw's are the same; 0 after a submit
    decltype(State::vsc) last_vsc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_vsc_gpu_ = 0;
    DrawConstants last_dc_{};
    D3D12_GPU_VIRTUAL_ADDRESS last_dc_gpu_ = 0;
    ComPtr<ID3D12GraphicsCommandList> cl_;
    ComPtr<ID3D12DescriptorHeap> srv_heap_;
    ComPtr<ID3D12DescriptorHeap> smp_heap_;
    ComPtr<ID3D12DescriptorHeap> rtv_heap_;
    ComPtr<ID3D12DescriptorHeap> dsv_heap_;
    ComPtr<ID3D12DescriptorHeap> ui_heap_;
    uint32_t srv_inc_ = 0;
    uint32_t smp_inc_ = 0;
    uint32_t rtv_inc_ = 0;
    uint32_t dsv_inc_ = 0;
    std::vector<uint32_t> free_rtv_;
    std::vector<uint32_t> free_dsv_;
    ComPtr<ID3D12RootSignature> root_;
    std::unordered_map<uint64_t, ComPtr<ID3DBlob>> blobs_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;  // vertex and pixel program keys to source hash
    std::unordered_map<uint64_t, uint16_t> vs_passthrough_tc_;
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> psos_;
    std::unordered_map<uint64_t, uint32_t> samplers_;
    uint32_t smp_used_ = 0;
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> target_used_;  // target address to the frame it was last used
    std::array<UsedTarget, 4> recent_used_{};
    uint32_t recent_used_next_ = 0;
    DrawBinds binds_;
    std::unordered_map<uint64_t, Tex> textures_;  // by data address, a P8 texture's with its palette's above
    std::unordered_map<uint64_t, Tex> pack_textures_;  // texture pack images by key, kept for the run
    std::unordered_map<uint64_t, ComPtr<ID3D12PipelineState>> blit_psos_;
    Extension* ext_ = nullptr;
    // one frame capture: every draw in a text file, each target as the frame leaves it, the textures it read
    FILE* cap_ = nullptr;
    std::filesystem::path cap_dir_;
    uint32_t cap_i_ = 0;
    uint32_t cap_rt_ = 0;
    std::unordered_set<uint32_t> cap_seen_;
    std::unordered_set<uint64_t> cap_sh_;
    struct CapTex {
        ComPtr<ID3D12Resource> res;
        DXGI_FORMAT fmt;
        uint32_t data;
        uint32_t w;
        uint32_t h;
    };
    std::vector<CapTex> cap_tex_;
    ComPtr<ID3D12Resource> lut_;
    D3D12_RESOURCE_STATES lut_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    uint8_t ramp_[768] = {};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;  // the draw's targets, the bound ones go when a texture's copy is drawn
    Target* draw_ds_ = nullptr;
    uint32_t guest_w_ = 640;
    uint32_t guest_h_ = 480;
    uint32_t bb_w_ = 0;
    uint32_t bb_h_ = 0;
    uint32_t vp_x_ = 0;
    uint32_t vp_y_ = 0;
    uint32_t vp_w_ = 0;
    uint32_t vp_h_ = 0;
    uint32_t render_w_ = 640;
    uint32_t render_h_ = 480;
    float scale_ = 1.0f;
    float scale_x_ = 1.0f;
    float scale_y_ = 1.0f;
    uint64_t last_scene_color_key_ = 0;
    uint64_t last_scene_depth_key_ = 0;
    bool upscaler_inited_ = false;
    bool frame_jitter_latched_ = false;
    bool frame_jitter_active_ = false;
    float frame_jitter_x_ = 0.0f;
    float frame_jitter_y_ = 0.0f;
    CameraFrameData frame_camera_{};
    CameraFrameData queued_camera_{};
    bool has_queued_camera_ = false;
    bool vram_pressure_high_ = false;
    uint64_t vram_query_frame_ = 0;
    app::UpscalerMode last_upscaler_mode_ = app::UpscalerMode::Fsr1;
    app::UpscaleQuality last_upscale_quality_ = app::UpscaleQuality::NativeAA;
    bool last_aspect_correct_ = true;
    // CLI deterministic backbuffer capture hooks (--capture-bmp / --capture-at-gframe / --capture-after-frames / --capture-exit)
    std::filesystem::path cli_cap_bmp_;
    uint32_t cli_cap_at_gframe_ = 0;
    uint64_t cli_cap_after_frames_ = 0;
    bool cli_cap_exit_ = false;
    bool cli_cap_done_ = false;
    bool cli_cap_exit_posted_ = false;
    uint64_t cli_cap_done_frame_ = 0;
    // surfaces locked without a wait: copies in flight, the newest finished one goes to guest memory
    struct Late {
        ComPtr<ID3D12Resource> rb[kFrames];
        ComPtr<ID3D12Resource> down;
        D3D12_RESOURCE_STATES down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
        uint64_t fence[kFrames] = {};
        uint64_t frame[kFrames] = {};
        uint64_t delivered = 0;
        uint32_t gw = 0;
        uint32_t gh = 0;
        uint32_t row_pitch = 0;
        uint32_t next = 0;
    };
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;                      // DeliverLate runs on the title's thread
    std::atomic<uint64_t> presents_seen_{0};    // presents_ for DeliverLate
    std::atomic<uint64_t> present_fence_[kFrames + 1] = {};  // by presents_, for WaitGpuFrame
    Assembled asm_;  // kept between draws for its buffers
    // visibility tests: an occlusion query per counted draw, summed into report memory once the GPU is done
    struct Query {
        uint32_t index;
        float samples_per_pixel;  // host samples one console pixel covers
    };
    struct Report {
        uint32_t va;
        std::vector<Query> queries;
        uint64_t fence;
    };
    ComPtr<ID3D12QueryHeap> query_heap_;
    ComPtr<ID3D12Resource> query_rb_;
    const uint64_t* query_counts_ = nullptr;
    uint32_t query_next_ = 0;
    std::vector<Query> counted_;  // since the last ClearReport
    std::deque<Report> reports_;
    bool tearing_ = false;
    uint64_t presents_ = 0;
    double fps_ = 0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

std::atomic<CameraCallback> g_camera_cb{nullptr};
std::atomic<Upscaler*> g_upscaler{nullptr};
std::mutex g_caps_lock;
GpuCaps g_gpu_caps{};

std::string WideToUtf8Local(const wchar_t* w) {
    if (!w || !*w) return {};
    int n = WideCharToMultiByte(CP_UTF8, 0, w, -1, nullptr, 0, nullptr, nullptr);
    if (n <= 1) return {};
    std::string s(size_t(n - 1), '\0');
    WideCharToMultiByte(CP_UTF8, 0, w, -1, s.data(), n, nullptr, nullptr);
    return s;
}

std::string LowerAsciiLocal(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

D3D12Backend::~D3D12Backend() {
    StopAsyncPrewarm();
    if (cache_enabled_) SaveCaches(true, true);
    StopSaveThread();
    if (dev_ && queue_ && fence_ && event_) Flush();
    if (upscaler_inited_) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire)) {
            u->Shutdown();
        }
        upscaler_inited_ = false;
    }
    textures_.clear();
    pack_textures_.clear();
    upload_tex_.Reset();
    rb_buf_.Reset();
    sync_down_.Reset();
    for (auto& f : frames_) {
        f.garbage.clear();
        f.slab_garbage.clear();
    }
    tex_slabs_.clear();
    if (swap_waitable_) {
        CloseHandle(swap_waitable_);
        swap_waitable_ = nullptr;
    }
    if (event_) {
        CloseHandle(event_);
        event_ = nullptr;
    }
}

bool D3D12Backend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    ParseCaptureCli();
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!CreateDevice()) return false;
    if (!CreateSwapChain(hwnd)) return false;
    if (!CreateHeaps()) return false;
    CreateBackBufferViews();
    if (!CreateRootSignature()) return false;
    InitCaches();
    if (!CreateFrames()) return false;
    if (!CreateGammaLut()) return false;
    ImGui_ImplDX12_Init(dev_.Get(), kFrames, DXGI_FORMAT_B8G8R8A8_UNORM, ui_heap_.Get(),
                        ui_heap_->GetCPUDescriptorHandleForHeapStart(), ui_heap_->GetGPUDescriptorHandleForHeapStart());
    Begin();
    InitUpscaler();
    LoadSettings();
    if (upscaler_inited_) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire)) {
            auto pw0 = PerfClock::now();
            u->Prewarm(cl_.Get(), render_w_, render_h_, vp_w_, vp_h_);
            Flush();
            LOGR("d3d12: upscaler prewarm complete (%.1f ms, %ux%u -> %ux%u)", PerfMs(pw0), render_w_, render_h_, vp_w_,
                 vp_h_);
        }
    }
    LOGR("d3d12: %ux%u guest, render=%ux%u -> vp=%ux%u (bb=%ux%u, scale=%.3fx%.3f, upload=%llu MiB, uma=%s, fl=0x%X, sm=0x%X)",
         width, height, render_w_, render_h_, vp_w_, vp_h_, bb_w_, bb_h_, scale_x_, scale_y_,
         (unsigned long long)(upload_size_ >> 20), caps_.uma ? "true" : "false", caps_.max_feature_level,
         caps_.max_shader_model);
    return true;
}

bool D3D12Backend::CreateDevice() {
    if (GetEnvironmentVariableW(L"XBE_D3D12_DEBUG", nullptr, 0)) {
        ComPtr<ID3D12Debug> dbg;
        if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&dbg)))) dbg->EnableDebugLayer();
    }
    if (FAILED(CreateDXGIFactory2(0, IID_PPV_ARGS(&factory_)))) return false;

    ComPtr<IDXGIFactory6> f6;
    bool has_f6 = SUCCEEDED(factory_.As(&f6)) && f6;
    struct Candidate {
        ComPtr<IDXGIAdapter1> ad;
        DXGI_ADAPTER_DESC1 desc{};
        std::string key;
        std::string name_utf8;
        bool is_sw = false;
    };
    std::vector<Candidate> cands;
    std::unordered_map<uint64_t, uint32_t> ord_map;
    for (UINT i = 0;; ++i) {
        ComPtr<IDXGIAdapter1> ad;
        HRESULT hr = has_f6
                         ? f6->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE, IID_PPV_ARGS(&ad))
                         : factory_->EnumAdapters1(i, &ad);
        if (FAILED(hr) || !ad) break;
        Candidate c;
        c.ad = ad;
        if (FAILED(ad->GetDesc1(&c.desc))) continue;
        c.is_sw = (c.desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
        c.name_utf8 = WideToUtf8Local(c.desc.Description);
        uint64_t k = (uint64_t(c.desc.VendorId) << 48) | (uint64_t(c.desc.DeviceId) << 32) | uint64_t(c.desc.SubSysId);
        uint32_t ord = ord_map[k]++;
        char keybuf[64];
        std::snprintf(keybuf, sizeof(keybuf), "%04X:%04X:%08X:%u", c.desc.VendorId, c.desc.DeviceId, c.desc.SubSysId, ord);
        c.key = keybuf;
        cands.push_back(std::move(c));
    }
    if (!has_f6) {
        std::stable_sort(cands.begin(), cands.end(), [](const Candidate& a, const Candidate& b) {
            if (a.is_sw != b.is_sw) return !a.is_sw;
            return a.desc.DedicatedVideoMemory > b.desc.DedicatedVideoMemory;
        });
    }

    ComPtr<IDXGIAdapter1> adapter;
    const std::string& want = app::Get().gpu_adapter;
    if (!want.empty() && LowerAsciiLocal(want) != "auto") {
        std::string want_low = LowerAsciiLocal(want);
        int match_idx = -1;
        for (size_t i = 0; i < cands.size(); ++i) {
            if (!cands[i].is_sw && LowerAsciiLocal(cands[i].key) == want_low) {
                match_idx = int(i);
                break;
            }
        }
        if (match_idx < 0) {
            for (size_t i = 0; i < cands.size(); ++i) {
                if (!cands[i].is_sw && LowerAsciiLocal(cands[i].name_utf8).find(want_low) != std::string::npos) {
                    match_idx = int(i);
                    break;
                }
            }
        }
        if (match_idx >= 0) {
            if (SUCCEEDED(D3D12CreateDevice(cands[size_t(match_idx)].ad.Get(), D3D_FEATURE_LEVEL_11_0,
                                            IID_PPV_ARGS(&dev_)))) {
                adapter = cands[size_t(match_idx)].ad;
                LOGR("d3d12: selected requested GPU adapter [%s] %s", cands[size_t(match_idx)].key.c_str(),
                     cands[size_t(match_idx)].name_utf8.c_str());
            } else {
                LOGW("d3d12: requested GPU adapter '%s' failed D3D12CreateDevice; falling back to auto", want.c_str());
            }
        } else {
            LOGW("d3d12: requested GPU adapter '%s' not found; falling back to auto", want.c_str());
        }
    }

    if (!dev_) {
        for (const Candidate& c : cands) {
            if (c.is_sw) continue;
            if (SUCCEEDED(D3D12CreateDevice(c.ad.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
                adapter = c.ad;
                break;
            }
        }
    }
    if (!dev_ && FAILED(D3D12CreateDevice(nullptr, D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
        if (GetEnvironmentVariableW(L"XBE_ALLOW_WARP", nullptr, 0)) {
            ComPtr<IDXGIAdapter1> warp;
            if (SUCCEEDED(factory_->EnumWarpAdapter(IID_PPV_ARGS(&warp))) &&
                SUCCEEDED(D3D12CreateDevice(warp.Get(), D3D_FEATURE_LEVEL_11_0, IID_PPV_ARGS(&dev_)))) {
                adapter = warp;
                LOGW("d3d12: using WARP software adapter (XBE_ALLOW_WARP=1)");
            }
        }
    }
    if (!dev_) {
        LOGE("d3d12: no compatible Direct3D 12 (FL 11_0+) GPU device found");
        return false;
    }

    // Populate adapter_desc_ authoritatively from the created device's LUID
    LUID luid = dev_->GetAdapterLuid();
    ComPtr<IDXGIAdapter1> actual;
    if (SUCCEEDED(factory_->EnumAdapterByLuid(luid, IID_PPV_ARGS(&actual))) && actual) {
        adapter = actual;
    }
    DXGI_ADAPTER_DESC1 ad{};
    if (adapter) {
        adapter->GetDesc1(&ad);
        adapter.As(&adapter3_);
    }
    adapter_desc_ = ad;

    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    if (FAILED(dev_->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue_)))) {
        LOGE("d3d12: CreateCommandQueue failed");
        return false;
    }

    ComPtr<IDXGIFactory5> f5;
    BOOL tear = FALSE;
    if (SUCCEEDED(factory_.As(&f5))) f5->CheckFeatureSupport(DXGI_FEATURE_PRESENT_ALLOW_TEARING, &tear, sizeof(tear));
    tearing_ = tear != FALSE;

    // Probe feature level, UMA architecture, shader model, and adaptive upload ring size
    caps_ = GpuCaps{};
    caps_.adapter_name = WideToUtf8Local(ad.Description);
    caps_.vendor_id = ad.VendorId;
    caps_.device_id = ad.DeviceId;
    caps_.subsys_id = ad.SubSysId;
    caps_.revision = ad.Revision;
    caps_.dedicated_vram = ad.DedicatedVideoMemory;
    caps_.shared_mem = ad.SharedSystemMemory;
    caps_.allow_tearing = tearing_;

    D3D12_FEATURE_DATA_ARCHITECTURE1 arch1{};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE1, &arch1, sizeof(arch1)))) {
        caps_.uma = arch1.UMA != FALSE;
        caps_.cache_coherent_uma = arch1.CacheCoherentUMA != FALSE;
        caps_.tile_based = arch1.TileBasedRenderer != FALSE;
    } else {
        D3D12_FEATURE_DATA_ARCHITECTURE arch0{};
        if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_ARCHITECTURE, &arch0, sizeof(arch0)))) {
            caps_.uma = arch0.UMA != FALSE;
            caps_.cache_coherent_uma = arch0.CacheCoherentUMA != FALSE;
            caps_.tile_based = arch0.TileBasedRenderer != FALSE;
        }
    }

    D3D_FEATURE_LEVEL fl_list[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_11_1, D3D_FEATURE_LEVEL_12_0,
                                   D3D_FEATURE_LEVEL_12_1, D3D_FEATURE_LEVEL_12_2};
    D3D12_FEATURE_DATA_FEATURE_LEVELS fl_data{UINT(std::size(fl_list)), fl_list, D3D_FEATURE_LEVEL_11_0};
    if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_FEATURE_LEVELS, &fl_data, sizeof(fl_data)))) {
        caps_.max_feature_level = uint32_t(fl_data.MaxSupportedFeatureLevel);
    } else {
        caps_.max_feature_level = uint32_t(D3D_FEATURE_LEVEL_11_0);
    }

    static constexpr D3D_SHADER_MODEL kModels[] = {
        D3D_SHADER_MODEL_6_6, D3D_SHADER_MODEL_6_5, D3D_SHADER_MODEL_6_4,
        D3D_SHADER_MODEL_6_2, D3D_SHADER_MODEL_6_0, D3D_SHADER_MODEL_5_1};
    caps_.max_shader_model = uint32_t(D3D_SHADER_MODEL_5_1);
    for (D3D_SHADER_MODEL sm : kModels) {
        D3D12_FEATURE_DATA_SHADER_MODEL smd{sm};
        if (SUCCEEDED(dev_->CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, &smd, sizeof(smd)))) {
            caps_.max_shader_model = uint32_t(smd.HighestShaderModel);
            break;
        }
    }

    MEMORYSTATUSEX ms{sizeof(ms)};
    GlobalMemoryStatusEx(&ms);
    total_sys_mem_ = ms.ullTotalPhys;
    if (caps_.uma && ms.ullTotalPhys >= (11ull << 30)) {
        upload_size_ = 32ull << 20;
        upload_reserve_ = 4ull << 20;
    } else if (caps_.uma || caps_.dedicated_vram < (3ull << 30) || ms.ullTotalPhys <= (8704ull << 20)) {
        upload_size_ = 16ull << 20;
        upload_reserve_ = 2ull << 20;
    } else if (caps_.dedicated_vram < (6ull << 30)) {
        upload_size_ = 32ull << 20;
        upload_reserve_ = 4ull << 20;
    } else {
        upload_size_ = 64ull << 20;
        upload_reserve_ = 8ull << 20;
    }
    caps_.upload_ring_bytes = upload_size_;
    {
        std::lock_guard<std::mutex> lock(g_caps_lock);
        g_gpu_caps = caps_;
    }

    LOGR("D3D12 adapter: %ls (VID=0x%04X DID=0x%04X VRAM=%llu MiB Shared=%llu MiB UMA=%s FL=0x%X SM=0x%X Tearing=%s)",
         ad.Description[0] ? ad.Description : L"default", ad.VendorId, ad.DeviceId,
         (unsigned long long)(ad.DedicatedVideoMemory >> 20), (unsigned long long)(ad.SharedSystemMemory >> 20),
         caps_.uma ? "true" : "false", caps_.max_feature_level, caps_.max_shader_model, tearing_ ? "true" : "false");
    return true;
}

bool D3D12Backend::CreateSwapChain(HWND hwnd) {
    RECT rc;
    GetClientRect(hwnd, &rc);
    bb_w_ = std::max<LONG>(rc.right - rc.left, 1);
    bb_h_ = std::max<LONG>(rc.bottom - rc.top, 1);
    DXGI_SWAP_CHAIN_DESC1 sd{};
    sd.Width = bb_w_;
    sd.Height = bb_h_;
    sd.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sd.SampleDesc.Count = 1;
    sd.BufferUsage = DXGI_USAGE_RENDER_TARGET_OUTPUT;
    sd.BufferCount = kFrames;
    sd.SwapEffect = DXGI_SWAP_EFFECT_FLIP_DISCARD;
    UINT base_flags = tearing_ ? DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING : 0u;
    UINT want_flags = base_flags | DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    sd.Flags = want_flags;
    ComPtr<IDXGISwapChain1> sc1;
    if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
        sd.Flags = base_flags;
        if (FAILED(factory_->CreateSwapChainForHwnd(queue_.Get(), hwnd, &sd, nullptr, nullptr, &sc1))) {
            LOGE("d3d12: no swap chain");
            return false;
        }
    }
    swap_flags_ = sd.Flags;
    factory_->MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER);
    sc1.As(&swap_);
    if ((swap_flags_ & DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT) != 0) {
        ComPtr<IDXGISwapChain2> sc2;
        if (SUCCEEDED(sc1.As(&sc2)) && sc2) {
            sc2->SetMaximumFrameLatency(2);
            swap_waitable_ = sc2->GetFrameLatencyWaitableObject();
        }
    }
    return true;
}

uint32_t D3D12Backend::CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE t, uint32_t n, bool visible,
                                  ComPtr<ID3D12DescriptorHeap>& out) {
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = t;
    hd.NumDescriptors = n;
    hd.Flags = visible ? D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE : D3D12_DESCRIPTOR_HEAP_FLAG_NONE;
    if (FAILED(dev_->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&out)))) return 0;
    return dev_->GetDescriptorHandleIncrementSize(t);
}

void D3D12Backend::CreateBackBufferViews() {
    for (int i = 0; i < kFrames; i++) {
        if (SUCCEEDED(swap_->GetBuffer(i, IID_PPV_ARGS(&bb_[i]))) && bb_[i]) {
            dev_->CreateRenderTargetView(bb_[i].Get(), nullptr, Cpu(rtv_heap_.Get(), kRtvCount + i, rtv_inc_));
        }
    }
}

bool D3D12Backend::CreateHeaps() {
    srv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, kSrvCount, true, srv_heap_);
    smp_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, kSamplerCount, true, smp_heap_);
    rtv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, kRtvCount + kFrames, false, rtv_heap_);
    dsv_inc_ = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_DSV, kDsvCount, false, dsv_heap_);
    uint32_t ui_inc = CreateHeap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 64, true, ui_heap_);
    if (!srv_heap_ || !smp_heap_ || !rtv_heap_ || !dsv_heap_ || !ui_heap_ || !ui_inc) {
        LOGE("d3d12: CreateDescriptorHeap failed");
        return false;
    }
    for (uint32_t i = kRtvCount; i-- > 0;) free_rtv_.push_back(i);
    for (uint32_t i = kDsvCount; i-- > 0;) free_dsv_.push_back(i);
    return true;
}

bool D3D12Backend::CreateRootSignature() {
    D3D12_DESCRIPTOR_RANGE ranges[2] = {};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SAMPLER;
    ranges[1].NumDescriptors = 4;
    D3D12_ROOT_PARAMETER params[4] = {};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[0].Descriptor.ShaderRegister = 0;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_CBV;
    params[1].Descriptor.ShaderRegister = 1;
    for (int i = 0; i < 2; i++) {
        params[2 + i].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
        params[2 + i].DescriptorTable.NumDescriptorRanges = 1;
        params[2 + i].DescriptorTable.pDescriptorRanges = &ranges[i];
        params[2 + i].ShaderVisibility = D3D12_SHADER_VISIBILITY_PIXEL;
    }
    D3D12_ROOT_SIGNATURE_DESC rsd{};
    rsd.NumParameters = 4;
    rsd.pParameters = params;
    rsd.Flags = D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT;
    ComPtr<ID3DBlob> rs;
    ComPtr<ID3DBlob> err;
    if (FAILED(D3D12SerializeRootSignature(&rsd, D3D_ROOT_SIGNATURE_VERSION_1, &rs, &err))) return false;
    return SUCCEEDED(dev_->CreateRootSignature(0, rs->GetBufferPointer(), rs->GetBufferSize(), IID_PPV_ARGS(&root_)));
}

bool D3D12Backend::CreateFrames() {
    static constexpr uint64_t kSizes[] = {64ull << 20, 32ull << 20, 16ull << 20, 8ull << 20};
    bool allocated = false;
    for (uint64_t try_sz : kSizes) {
        if (try_sz > upload_size_) continue;
        bool ok = true;
        for (auto& f : frames_) {
            f.alloc.Reset();
            f.upload.Reset();
            f.map = nullptr;
            if (FAILED(dev_->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&f.alloc)))) {
                ok = false;
                break;
            }
            D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
            D3D12_RESOURCE_DESC bd = BufferDesc(try_sz);
            if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                     nullptr, IID_PPV_ARGS(&f.upload))) ||
                FAILED(f.upload->Map(0, nullptr, reinterpret_cast<void**>(&f.map))) || !f.map) {
                ok = false;
                break;
            }
        }
        if (ok) {
            upload_size_ = try_sz;
            upload_reserve_ = std::max<uint64_t>(1ull << 20, try_sz / 8);
            caps_.upload_ring_bytes = upload_size_;
            {
                std::lock_guard<std::mutex> lock(g_caps_lock);
                g_gpu_caps.upload_ring_bytes = upload_size_;
            }
            allocated = true;
            break;
        }
    }
    if (!allocated) {
        LOGE("d3d12: failed to allocate frame upload ring buffers");
        return false;
    }
    if (FAILED(dev_->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence_)))) return false;
    event_ = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!event_) return false;
    if (FAILED(dev_->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, frames_[0].alloc.Get(), nullptr,
                                       IID_PPV_ARGS(&cl_))))
        return false;
    if (SUCCEEDED(queue_->GetTimestampFrequency(&ts_freq_)) && ts_freq_ > 0) {
        D3D12_QUERY_HEAP_DESC qd{};
        qd.Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP;
        qd.Count = uint32_t(kFrames * 2);
        if (SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&ts_heap_)))) {
            D3D12_HEAP_PROPERTIES rhp{D3D12_HEAP_TYPE_READBACK};
            D3D12_RESOURCE_DESC rbd = BufferDesc(uint64_t(kFrames * 2) * sizeof(uint64_t));
            if (SUCCEEDED(dev_->CreateCommittedResource(&rhp, D3D12_HEAP_FLAG_NONE, &rbd,
                                                        D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                        IID_PPV_ARGS(&ts_rb_)))) {
                ts_rb_->Map(0, nullptr, reinterpret_cast<void**>(&ts_map_));
            }
        }
    }
    return true;
}

// gamma ramp as a 256 x 1 lookup
bool D3D12Backend::CreateGammaLut() {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&lut_)))) {
        LOGE("d3d12: CreateGammaLut failed");
        return false;
    }
    return true;
}

void D3D12Backend::ParseCaptureCli() {
    const wchar_t* cmd = GetCommandLineW();
    if (!cmd) return;
    std::vector<std::wstring> args;
    const wchar_t* p = cmd;
    while (*p) {
        while (*p && std::iswspace(*p)) ++p;
        if (!*p) break;
        std::wstring a;
        bool q = false;
        while (*p && (q || !std::iswspace(*p))) {
            if (*p == L'"') q = !q;
            else a.push_back(*p);
            ++p;
        }
        args.push_back(std::move(a));
    }
    for (size_t i = 1; i < args.size(); ++i) {
        const std::wstring& a = args[i];
        auto take = [&](const wchar_t* flag, std::wstring& val) -> bool {
            size_t n = std::wcslen(flag);
            if (a == flag && i + 1 < args.size()) {
                val = args[++i];
                return true;
            }
            if (a.size() > n + 1 && a.compare(0, n, flag) == 0 && a[n] == L'=') {
                val = a.substr(n + 1);
                return true;
            }
            return false;
        };
        std::wstring v;
        if (take(L"--capture-bmp", v)) cli_cap_bmp_ = std::filesystem::path(v);
        else if (take(L"--capture-at-gframe", v)) cli_cap_at_gframe_ = uint32_t(std::max(0, _wtoi(v.c_str())));
        else if (take(L"--capture-after-frames", v)) cli_cap_after_frames_ = uint64_t(std::max(0, _wtoi(v.c_str())));
        else if (a == L"--capture-exit") cli_cap_exit_ = true;
    }
}

void D3D12Backend::ComputeRenderExtents(uint32_t& out_rw, uint32_t& out_rh, uint32_t& out_vpx, uint32_t& out_vpy,
                                        uint32_t& out_vpw, uint32_t& out_vph) const {
    bool wide = app::Widescreen();
    float aspect = wide ? 16.0f / 9.0f : 4.0f / 3.0f;
    float w = float(std::max(bb_w_, 1u));
    float h = float(std::max(bb_h_, 1u));
    float vw = std::min(w, h * aspect);
    float vh = vw / aspect;
    out_vpw = std::max(1u, uint32_t(std::lround(vw)));
    out_vph = std::max(1u, uint32_t(std::lround(vh)));
    out_vpx = (bb_w_ > out_vpw) ? (bb_w_ - out_vpw) / 2u : 0u;
    out_vpy = (bb_h_ > out_vph) ? (bb_h_ - out_vph) / 2u : 0u;

    const app::Settings& s = app::Get();
    if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
        u->ResolveRenderSize(out_vpw, out_vph, guest_w_, guest_h_, wide, out_rw, out_rh);
    } else {
        float factor = std::clamp(float(s.render_percent) / 100.0f, 0.33f, 2.0f);
        if (s.aspect_correct_render) {
            out_rw = std::max(320u, uint32_t(std::lround(out_vpw * factor)) & ~1u);
            out_rh = std::max(240u, uint32_t(std::lround(out_vph * factor)) & ~1u);
        } else {
            float sc = std::max((out_vph * factor) / float(guest_h_), 0.5f);
            out_rw = std::max(320u, uint32_t(std::lround(guest_w_ * sc)) & ~1u);
            out_rh = std::max(240u, uint32_t(std::lround(guest_h_ * sc)) & ~1u);
        }
    }
    out_rw = std::max(320u, out_rw & ~1u);
    out_rh = std::max(240u, out_rh & ~1u);
}

void D3D12Backend::InitUpscaler() {
    Upscaler* u = g_upscaler.load(std::memory_order_acquire);
    if (!u) return;
    UpscalerInitDesc desc{};
    desc.device = dev_.Get();
    desc.queue = queue_.Get();
    desc.cmd_list = cl_.Get();
    desc.caps = caps_;
    desc.host.ctx = this;
    desc.host.transition = [](void* ctx, void* res, uint32_t* cur_state, uint32_t want_state) {
        auto* self = static_cast<D3D12Backend*>(ctx);
        D3D12_RESOURCE_STATES st = static_cast<D3D12_RESOURCE_STATES>(*cur_state);
        self->Transition(static_cast<ID3D12Resource*>(res), st, static_cast<D3D12_RESOURCE_STATES>(want_state));
        *cur_state = uint32_t(st);
    };
    desc.host.compile = [](void* ctx, const std::string& src, const char* entry, const char* profile,
                           uint64_t* out_hash) -> void* {
        auto* self = static_cast<D3D12Backend*>(ctx);
        uint64_t h = 0;
        ID3DBlob* b = self->Compile(src, entry, profile, h);
        if (out_hash) *out_hash = h;
        return b;
    };
    desc.host.create_or_load_compute_pso = [](void* ctx, const wchar_t* name, const void* d, void** out_pso) -> bool {
        auto* self = static_cast<D3D12Backend*>(ctx);
        ComPtr<ID3D12PipelineState> pso;
        bool ok = self->CreateOrLoadComputePso(name, *static_cast<const D3D12_COMPUTE_PIPELINE_STATE_DESC*>(d), pso);
        if (ok && out_pso) *out_pso = pso.Detach();
        return ok;
    };
    desc.host.create_or_load_graphics_pso = [](void* ctx, const wchar_t* name, const void* d, void** out_pso) -> bool {
        auto* self = static_cast<D3D12Backend*>(ctx);
        ComPtr<ID3D12PipelineState> pso;
        bool ok = self->CreateOrLoadPso(name, *static_cast<const D3D12_GRAPHICS_PIPELINE_STATE_DESC*>(d), pso);
        if (ok && out_pso) *out_pso = pso.Detach();
        return ok;
    };
    desc.host.flush = [](void* ctx) { static_cast<D3D12Backend*>(ctx)->Flush(); };
    desc.host.upload = [](void* ctx, uint64_t size, uint64_t align, void** out_res, uint64_t* out_off,
                          uint8_t** out_cpu, uint64_t* out_gpu) -> bool {
        auto* self = static_cast<D3D12Backend*>(ctx);
        Alloc a = self->Upload(size, align);
        if (!a.res || !a.cpu) return false;
        if (out_res) *out_res = a.res;
        if (out_off) *out_off = a.off;
        if (out_cpu) *out_cpu = a.cpu;
        if (out_gpu) *out_gpu = a.gpu;
        return true;
    };
    desc.host.get_pipeline_library = [](void* ctx) -> void* {
        return static_cast<D3D12Backend*>(ctx)->pso_lib_.Get();
    };
    upscaler_inited_ = u->Init(desc);
}

void D3D12Backend::LoadSettings() {
    ComputeRenderExtents(render_w_, render_h_, vp_x_, vp_y_, vp_w_, vp_h_);
    scale_x_ = float(render_w_) / float(guest_w_);
    scale_y_ = float(render_h_) / float(guest_h_);
    scale_ = scale_y_;
    const app::Settings& s = app::Get();
    last_upscaler_mode_ = s.upscaler;
    last_upscale_quality_ = s.upscale_quality;
    last_aspect_correct_ = s.aspect_correct_render;
    texturedumper::Update();
    ext_ = g_extension.get();
    if (ext_) {
        ext_->Settings();
        ext_->Reset(*this);
    }
}

void D3D12Backend::Begin() {
    if (ts_heap_ && !ts_started_) {
        cl_->EndQuery(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, uint32_t(frame_ % kFrames) * 2u);
        ts_started_ = true;
    }
    ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
    cl_->SetDescriptorHeaps(2, heaps);
    cl_->SetGraphicsRootSignature(root_.Get());
    bound_rt_ = bound_ds_ = nullptr;
    binds_ = {};
}

void D3D12Backend::Submit(bool wait) {
    last_vsc_gpu_ = 0;
    last_dc_gpu_ = 0;
    cl_->Close();
    ID3D12CommandList* lists[] = {cl_.Get()};
    queue_->ExecuteCommandLists(1, lists);
    queue_->Signal(fence_.Get(), ++fence_value_);
    Frame& f = CurrentFrame();
    f.fence = fence_value_;
    if (wait) {
        WaitFence(fence_value_);
        f.alloc->Reset();
        f.garbage.clear();
        FreeSlabGarbage(f);
        f.used = 0;
        f.srv = 0;
        view_sets_.clear();
        cl_->Reset(f.alloc.Get(), nullptr);
        Begin();
    }
}

// Persistent on-disk DXBC shader cache (cache/shaders.bin) and D3D12 pipeline library cache (cache/psos.bin)
namespace {

struct ShaderCacheHeader {
    char magic[4];
    uint32_t version;
    uint32_t ptr_size;
    uint32_t reserved;
};

struct PsoCacheHeader {
    char magic[4];
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t subsys_id;
    uint32_t revision;
    uint32_t blob_size;
    uint32_t reserved;
};

struct PsoMetaHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t sizeof_pso_key;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t subsys_id;
    uint32_t revision;
    uint32_t src_count;
    uint32_t pso_count;
    uint32_t reserved;
};

constexpr uint32_t kPsoMetaMagic = 0x50534F4Du;
constexpr uint32_t kPsoMetaVersion = 2u;
constexpr uint32_t kRecipeCacheMagic = 0x43524258u;  // 'XBRC'
constexpr uint32_t kRecipeCacheVersion = 2u;
constexpr uint64_t kTexSlabSize = 32ull << 20;
constexpr uint64_t kTexSlabMaxAlloc = 8ull << 20;

struct RecipeCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t sizeof_fixed_vs;
    uint32_t sizeof_pixel_ps;
    uint32_t fixed_vs_count;
    uint32_t pixel_ps_count;
};

uint64_t NowMonoMs() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

void WriteAtomicFile(const std::filesystem::path& dst, const std::vector<uint8_t>& bytes) {
    if (bytes.empty()) return;
    std::filesystem::path tmp = dst;
    tmp += ".tmp";
    if (FILE* f = _wfopen(tmp.c_str(), L"wb")) {
        bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fflush(f);
        std::fclose(f);
        if (ok) MoveFileExW(tmp.c_str(), dst.c_str(), MOVEFILE_REPLACE_EXISTING);
    }
}

bool NoShaderCacheFlag() {
    if (const wchar_t* v = _wgetenv(L"XBE_NO_SHADER_CACHE"); v && *v && _wtoi(v) != 0) return true;
    const wchar_t* cmd = GetCommandLineW();
    return cmd && std::wcsstr(cmd, L"--no-shader-cache") != nullptr;
}

std::atomic<bool> g_cache_enabled_stat{false};
std::atomic<uint32_t> g_cache_shaders_stat{0};
std::atomic<uint32_t> g_cache_psos_stat{0};
std::atomic<uint64_t> g_cache_bytes_stat{0};
std::atomic<bool> g_cache_reset_requested{false};

std::atomic<bool> g_warmup_active{false};
std::atomic<bool> g_warmup_completed{false};
std::atomic<uint32_t> g_warmup_done{0};
std::atomic<uint32_t> g_warmup_total{0};
std::atomic<uint32_t> g_warmup_compiled_new{0};
std::atomic<uint64_t> g_warmup_elapsed_us{0};
std::atomic<uint64_t> g_warmup_completed_ms{0};

std::mutex g_bb_cap_lock;
std::filesystem::path g_bb_cap_path;

bool TakeBackbufferCapture(std::filesystem::path& out) {
    std::lock_guard<std::mutex> lock(g_bb_cap_lock);
    if (g_bb_cap_path.empty()) return false;
    out = std::move(g_bb_cap_path);
    g_bb_cap_path.clear();
    return true;
}

bool WriteBmp32(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& px) {
    if (!w || !h || px.size() < size_t(w) * h * 4) return false;
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    uint8_t hd[54] = {'B', 'M'};
    auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    uint32_t img_bytes = uint32_t(size_t(w) * h * 4);
    put(2, 54u + img_bytes);
    put(10, 54u);
    put(14, 40u);
    put(18, w);
    put(22, uint32_t(-int32_t(h)));
    hd[26] = 1;
    hd[28] = 32;
    put(34, img_bytes);
    bool ok = std::fwrite(hd, 1, 54, f) == 54 && std::fwrite(px.data(), 1, img_bytes, f) == img_bytes;
    std::fclose(f);
    return ok;
}

}  // namespace

std::filesystem::path D3D12Backend::PsoCachePath() const {
    char name[64];
    std::snprintf(name, sizeof(name), "psos_%04X_%04X.bin", adapter_desc_.VendorId, adapter_desc_.DeviceId);
    return cache_dir_ / name;
}

std::filesystem::path D3D12Backend::PsoMetaPath() const {
    char name[64];
    std::snprintf(name, sizeof(name), "pso_meta_%04X_%04X.bin", adapter_desc_.VendorId, adapter_desc_.DeviceId);
    return cache_dir_ / name;
}

bool D3D12Backend::AllocTexSlab(uint64_t size, uint64_t align, uint32_t& out_slab, uint64_t& out_off) {
    if (size == 0 || size > kTexSlabMaxAlloc) return false;
    align = std::max<uint64_t>(align, D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT);
    for (uint32_t si = 0; si < tex_slabs_.size(); ++si) {
        auto& fl = tex_slabs_[si].free_list;
        for (size_t i = 0; i < fl.size(); ++i) {
            uint64_t aligned = (fl[i].off + align - 1) & ~(align - 1);
            uint64_t pad = aligned - fl[i].off;
            if (fl[i].size < pad + size) continue;
            uint64_t tail_off = aligned + size;
            uint64_t tail_size = (fl[i].off + fl[i].size) - tail_off;
            if (pad > 0 && tail_size > 0) {
                fl[i].size = pad;
                fl.insert(fl.begin() + ptrdiff_t(i + 1), SlabFree{tail_off, tail_size});
            } else if (pad > 0) {
                fl[i].size = pad;
            } else if (tail_size > 0) {
                fl[i].off = tail_off;
                fl[i].size = tail_size;
            } else {
                fl.erase(fl.begin() + ptrdiff_t(i));
            }
            out_slab = si;
            out_off = aligned;
            return true;
        }
    }
    D3D12_HEAP_DESC hd{};
    hd.SizeInBytes = kTexSlabSize;
    hd.Properties = D3D12_HEAP_PROPERTIES{D3D12_HEAP_TYPE_DEFAULT};
    hd.Alignment = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    hd.Flags = D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
    ComPtr<ID3D12Heap> heap;
    if (FAILED(dev_->CreateHeap(&hd, IID_PPV_ARGS(&heap))) || !heap) return false;
    uint32_t si = uint32_t(tex_slabs_.size());
    TexSlab slab;
    slab.heap = std::move(heap);
    if (kTexSlabSize > size) slab.free_list.push_back(SlabFree{size, kTexSlabSize - size});
    tex_slabs_.push_back(std::move(slab));
    out_slab = si;
    out_off = 0;
    return true;
}

void D3D12Backend::FreeSlabRange(uint32_t slab, uint64_t off, uint64_t size) {
    if (slab >= tex_slabs_.size() || size == 0) return;
    auto& fl = tex_slabs_[slab].free_list;
    auto it = std::lower_bound(fl.begin(), fl.end(), off,
                               [](const SlabFree& a, uint64_t b) { return a.off < b; });
    it = fl.insert(it, SlabFree{off, size});
    if (it + 1 != fl.end() && it->off + it->size == (it + 1)->off) {
        it->size += (it + 1)->size;
        fl.erase(it + 1);
    }
    if (it != fl.begin()) {
        auto prev = it - 1;
        if (prev->off + prev->size == it->off) {
            prev->size += it->size;
            fl.erase(it);
        }
    }
}

void D3D12Backend::FreeSlabGarbage(Frame& f) {
    for (const auto& r : f.slab_garbage) FreeSlabRange(r.slab, r.off, r.size);
    f.slab_garbage.clear();
}

void D3D12Backend::RetireTex(Tex& tx) {
    if (tx.res) CurrentFrame().garbage.push_back(std::move(tx.res));
    if (tx.slab_id != UINT32_MAX) {
        CurrentFrame().slab_garbage.push_back(SlabRetire{tx.slab_id, tx.slab_off, tx.slab_size});
        tx.slab_id = UINT32_MAX;
        tx.slab_off = 0;
        tx.slab_size = 0;
    }
}

void D3D12Backend::StartSaveThread() {
    std::lock_guard<std::mutex> lock(save_mtx_);
    if (save_thread_.joinable()) return;
    save_stop_ = false;
    save_thread_ = std::thread([this] { SaveWorkerLoop(); });
}

void D3D12Backend::DrainSaveThread() {
    std::unique_lock<std::mutex> lock(save_mtx_);
    save_done_cv_.wait(lock, [this] { return !save_has_pending_ && !save_writing_; });
}

void D3D12Backend::StopSaveThread() {
    {
        std::lock_guard<std::mutex> lock(save_mtx_);
        save_stop_ = true;
    }
    save_cv_.notify_all();
    if (save_thread_.joinable()) save_thread_.join();
}

void D3D12Backend::SaveWorkerLoop() {
    for (;;) {
        CacheSaveJob job{};
        {
            std::unique_lock<std::mutex> lock(save_mtx_);
            save_cv_.wait(lock, [this] { return save_has_pending_ || save_stop_; });
            if (!save_has_pending_) {
                if (save_stop_) break;
                continue;
            }
            job = std::move(save_pending_);
            save_pending_ = CacheSaveJob{};
            save_has_pending_ = false;
            save_writing_ = true;
        }
        std::error_code ec;
        std::filesystem::create_directories(job.dir, ec);
        if (job.write_shaders) WriteAtomicFile(job.dir / "shaders.bin", job.shaders_bytes);
        if (job.write_pso) WriteAtomicFile(job.pso_path, job.pso_bytes);
        if (job.write_meta) WriteAtomicFile(job.meta_path, job.meta_bytes);
        if (job.write_recipes) WriteAtomicFile(job.dir / "shader_recipes.bin", job.recipes_bytes);
        {
            std::lock_guard<std::mutex> lock(save_mtx_);
            save_writing_ = false;
        }
        save_done_cv_.notify_all();
    }
}

void D3D12Backend::PublishCacheStats() {
    g_cache_enabled_stat.store(cache_enabled_, std::memory_order_relaxed);
    g_cache_shaders_stat.store(uint32_t(shader_cache_entries_.size()), std::memory_order_relaxed);
    g_cache_psos_stat.store(uint32_t(psos_.size() + blit_psos_.size()), std::memory_order_relaxed);
    uint64_t bytes = 0;
    if (cache_enabled_ && !cache_dir_.empty()) {
        std::error_code ec;
        auto ssz = std::filesystem::file_size(cache_dir_ / "shaders.bin", ec);
        if (!ec) bytes += ssz;
        ec.clear();
        auto psz = std::filesystem::file_size(PsoCachePath(), ec);
        if (!ec) bytes += psz;
        ec.clear();
        auto msz = std::filesystem::file_size(PsoMetaPath(), ec);
        if (!ec) bytes += msz;
        ec.clear();
        auto rsz = std::filesystem::file_size(cache_dir_ / "shader_recipes.bin", ec);
        if (!ec) bytes += rsz;
    }
    g_cache_bytes_stat.store(bytes, std::memory_order_relaxed);
}

void D3D12Backend::ResetCaches() {
    StopAsyncPrewarm();
    Flush();
    DrainSaveThread();
    {
        std::lock_guard<std::mutex> lock(cache_lock_);
        shader_cache_entries_.clear();
        disk_blob_pending_.clear();
        known_src_keys_.clear();
        known_pso_keys_.clear();
        known_fixed_vs_recipes_.clear();
        known_pixel_ps_recipes_.clear();
        src_meta_entries_.clear();
        pso_meta_entries_.clear();
        deferred_pso_keys_.clear();
        fixed_vs_recipes_.clear();
        pixel_ps_recipes_.clear();
        shaders_dirty_ = false;
        pso_dirty_ = false;
        meta_dirty_ = false;
        recipes_dirty_ = false;
        pso_lib_.Reset();
        pso_init_blob_.clear();
        if (!cache_dir_.empty()) {
            std::error_code ec;
            std::filesystem::remove(cache_dir_ / "shaders.bin", ec);
            std::filesystem::remove(cache_dir_ / "shaders.bin.tmp", ec);
            std::filesystem::remove(cache_dir_ / "shader_recipes.bin", ec);
            std::filesystem::remove(cache_dir_ / "shader_recipes.bin.tmp", ec);
            std::filesystem::remove(cache_dir_ / "psos.bin", ec);
            std::filesystem::remove(cache_dir_ / "psos.bin.tmp", ec);
            for (auto& e : std::filesystem::directory_iterator(cache_dir_, ec)) {
                std::string fn = e.path().filename().string();
                if (fn.rfind("psos_", 0) == 0 || fn.rfind("pso_meta_", 0) == 0) std::filesystem::remove(e.path(), ec);
            }
        }
        if (cache_enabled_ && dev1_) {
            if (FAILED(dev1_->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&pso_lib_)))) pso_lib_.Reset();
        }
    }
    PublishCacheStats();
    LOGR("d3d12: shader/PSO disk cache cleared by user");
}

void D3D12Backend::InitCaches() {
    cache_enabled_ = !NoShaderCacheFlag();
    perf::SetShaderCacheEnabled(cache_enabled_);
    if (!cache_enabled_) {
        LOGR("d3d12: shader/PSO disk cache disabled (--no-shader-cache)");
        auto boot_t0 = PerfClock::now();
        g_warmup_active.store(true, std::memory_order_release);
        PrewarmBuiltinPipelines();
        LoadAndPrewarmRecipes();
        g_warmup_elapsed_us.fetch_add(uint64_t(PerfMs(boot_t0) * 1000.0), std::memory_order_relaxed);
        g_warmup_active.store(false, std::memory_order_release);
        g_warmup_completed.store(true, std::memory_order_release);
        g_warmup_completed_ms.store(NowMonoMs(), std::memory_order_release);
        PublishCacheStats();
        return;
    }
    cache_dir_ = app::ExeDir() / "cache";

    // 1. Load DXBC shader blob cache (v2: DrawConstants includes rtshift_x/y + jitter)
    size_t loaded_shaders = 0;
    if (FILE* sf = _wfopen((cache_dir_ / "shaders.bin").c_str(), L"rb")) {
        ShaderCacheHeader hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, sf) == 1 && std::memcmp(hdr.magic, "XBSC", 4) == 0 && hdr.version == 2 &&
            hdr.ptr_size == sizeof(void*)) {
            while (true) {
                uint64_t hash = 0;
                uint32_t len = 0;
                if (std::fread(&hash, sizeof(hash), 1, sf) != 1 || std::fread(&len, sizeof(len), 1, sf) != 1) break;
                if (len == 0 || len > (16u << 20)) break;
                std::vector<uint8_t> data(len);
                if (std::fread(data.data(), 1, len, sf) != len) break;
                ComPtr<ID3DBlob> code;
                if (SUCCEEDED(D3DCreateBlob(len, &code))) {
                    std::memcpy(code->GetBufferPointer(), data.data(), len);
                    blobs_[hash] = code;
                    disk_blob_pending_.insert(hash);
                    shader_cache_entries_.emplace_back(hash, std::move(data));
                    loaded_shaders++;
                }
            }
        }
        std::fclose(sf);
    }

    // 2. Load per-adapter D3D12 Pipeline Library cache (v2)
    bool loaded_pso_lib = false;
    if (SUCCEEDED(dev_.As(&dev1_)) && dev1_) {
        if (FILE* pf = _wfopen(PsoCachePath().c_str(), L"rb")) {
            PsoCacheHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, pf) == 1 && std::memcmp(hdr.magic, "XBPL", 4) == 0 &&
                hdr.version == 2 && hdr.vendor_id == adapter_desc_.VendorId &&
                hdr.device_id == adapter_desc_.DeviceId && hdr.subsys_id == adapter_desc_.SubSysId &&
                hdr.revision == adapter_desc_.Revision && hdr.blob_size > 0 && hdr.blob_size < (256u << 20)) {
                pso_init_blob_.resize(hdr.blob_size);
                if (std::fread(pso_init_blob_.data(), 1, hdr.blob_size, pf) == hdr.blob_size) {
                    HRESULT hr = dev1_->CreatePipelineLibrary(pso_init_blob_.data(), pso_init_blob_.size(),
                                                              IID_PPV_ARGS(&pso_lib_));
                    if (SUCCEEDED(hr)) {
                        loaded_pso_lib = true;
                    } else {
                        LOGR("d3d12: discarding stale PSO cache (hr=0x%08lX); rebuilding cleanly", (unsigned long)hr);
                        pso_init_blob_.clear();
                    }
                } else {
                    pso_init_blob_.clear();
                }
            }
            std::fclose(pf);
        }
        if (!pso_lib_) {
            HRESULT hr = dev1_->CreatePipelineLibrary(nullptr, 0, IID_PPV_ARGS(&pso_lib_));
            if (FAILED(hr)) {
                LOGR("d3d12: CreatePipelineLibrary unavailable (hr=0x%08lX)", (unsigned long)hr);
                pso_lib_.Reset();
            }
        }
    }
    LOGR("d3d12: cache initialized (shaders_loaded=%zu, pso_library_loaded=%s, pso_file=%s)", loaded_shaders,
         loaded_pso_lib ? "true" : "false", PsoCachePath().filename().string().c_str());
    auto boot_t0 = PerfClock::now();
    g_warmup_active.store(true, std::memory_order_release);
    PrewarmBuiltinPipelines();
    PrewarmCachedPsos();
    LoadAndPrewarmRecipes();
    g_warmup_elapsed_us.fetch_add(uint64_t(PerfMs(boot_t0) * 1000.0), std::memory_order_relaxed);
    g_warmup_active.store(false, std::memory_order_release);
    g_warmup_completed.store(true, std::memory_order_release);
    g_warmup_completed_ms.store(NowMonoMs(), std::memory_order_release);
    if (shaders_dirty_ || pso_dirty_ || meta_dirty_ || recipes_dirty_) SaveCaches(false, true);
    PublishCacheStats();
}

void D3D12Backend::SaveCaches(bool sync, bool include_pso_lib) {
    if (!cache_enabled_) return;
    CacheSaveJob job{};
    job.dir = cache_dir_;
    {
        std::lock_guard<std::mutex> lock(cache_lock_);
        bool want_pso = pso_dirty_ && (include_pso_lib || sync);
        if (!shaders_dirty_ && !want_pso && !meta_dirty_ && !recipes_dirty_) {
            if (sync) {
                // fall through to drain any in-flight background write
            } else {
                return;
            }
        } else {
            cache_dirty_frame_ = presents_;
            if (shaders_dirty_) {
                ShaderCacheHeader hdr{{'X', 'B', 'S', 'C'}, 2u, uint32_t(sizeof(void*)), 0u};
                size_t total = sizeof(hdr);
                for (const auto& [h, data] : shader_cache_entries_) total += sizeof(uint64_t) + sizeof(uint32_t) + data.size();
                job.shaders_bytes.resize(total);
                uint8_t* p = job.shaders_bytes.data();
                std::memcpy(p, &hdr, sizeof(hdr));
                p += sizeof(hdr);
                for (const auto& [h, data] : shader_cache_entries_) {
                    uint32_t len = uint32_t(data.size());
                    std::memcpy(p, &h, sizeof(h));
                    p += sizeof(h);
                    std::memcpy(p, &len, sizeof(len));
                    p += sizeof(len);
                    std::memcpy(p, data.data(), len);
                    p += len;
                }
                job.write_shaders = true;
                shaders_dirty_ = false;
            }
            if (want_pso) {
                if (pso_lib_) {
                    SIZE_T sz = pso_lib_->GetSerializedSize();
                    if (sz > 0 && sz < (256u << 20)) {
                        job.pso_bytes.resize(sizeof(PsoCacheHeader) + sz);
                        HRESULT hr = pso_lib_->Serialize(job.pso_bytes.data() + sizeof(PsoCacheHeader), sz);
                        if (SUCCEEDED(hr)) {
                            PsoCacheHeader hdr{{'X', 'B', 'P', 'L'},
                                               2u,
                                               adapter_desc_.VendorId,
                                               adapter_desc_.DeviceId,
                                               adapter_desc_.SubSysId,
                                               adapter_desc_.Revision,
                                               uint32_t(sz),
                                               0u};
                            std::memcpy(job.pso_bytes.data(), &hdr, sizeof(hdr));
                            job.pso_path = PsoCachePath();
                            job.write_pso = true;
                        } else {
                            LOG_FIRST(1, "d3d12: pipeline library Serialize failed (hr=0x%08lX); disabling PSO save",
                                      (unsigned long)hr);
                            job.pso_bytes.clear();
                            if (hr == E_NOTIMPL || hr == DXGI_ERROR_UNSUPPORTED) pso_lib_.Reset();
                        }
                    } else {
                        LOG_FIRST(1, "d3d12: pipeline library serialization empty/oversized (sz=%zu); skipping save",
                                  size_t(sz));
                    }
                }
                pso_dirty_ = false;
            }
            if (meta_dirty_) {
                PsoMetaHeader hdr{};
                hdr.magic = kPsoMetaMagic;
                hdr.version = kPsoMetaVersion;
                hdr.sizeof_pso_key = uint32_t(sizeof(PsoKey));
                hdr.vendor_id = adapter_desc_.VendorId;
                hdr.device_id = adapter_desc_.DeviceId;
                hdr.subsys_id = adapter_desc_.SubSysId;
                hdr.revision = adapter_desc_.Revision;
                hdr.src_count = uint32_t(src_meta_entries_.size());
                hdr.pso_count = uint32_t(pso_meta_entries_.size());
                size_t src_bytes = src_meta_entries_.size() * sizeof(SrcMetaEntry);
                size_t pso_bytes = pso_meta_entries_.size() * sizeof(PsoKey);
                job.meta_bytes.resize(sizeof(hdr) + src_bytes + pso_bytes);
                uint8_t* p = job.meta_bytes.data();
                std::memcpy(p, &hdr, sizeof(hdr));
                p += sizeof(hdr);
                if (src_bytes) {
                    std::memcpy(p, src_meta_entries_.data(), src_bytes);
                    p += src_bytes;
                }
                if (pso_bytes) std::memcpy(p, pso_meta_entries_.data(), pso_bytes);
                job.meta_path = PsoMetaPath();
                job.write_meta = true;
                meta_dirty_ = false;
            }
            if (recipes_dirty_) {
                RecipeCacheHeader rh{};
                rh.magic = kRecipeCacheMagic;
                rh.version = kRecipeCacheVersion;
                rh.sizeof_fixed_vs = uint32_t(sizeof(FixedVsRecipe));
                rh.sizeof_pixel_ps = uint32_t(sizeof(PixelRecipe));
                rh.fixed_vs_count = uint32_t(fixed_vs_recipes_.size());
                rh.pixel_ps_count = uint32_t(pixel_ps_recipes_.size());
                size_t fv_bytes = fixed_vs_recipes_.size() * sizeof(FixedVsRecipe);
                size_t pp_bytes = pixel_ps_recipes_.size() * sizeof(PixelRecipe);
                job.recipes_bytes.resize(sizeof(rh) + fv_bytes + pp_bytes);
                uint8_t* p = job.recipes_bytes.data();
                std::memcpy(p, &rh, sizeof(rh));
                p += sizeof(rh);
                if (fv_bytes) {
                    std::memcpy(p, fixed_vs_recipes_.data(), fv_bytes);
                    p += fv_bytes;
                }
                if (pp_bytes) std::memcpy(p, pixel_ps_recipes_.data(), pp_bytes);
                job.write_recipes = true;
                recipes_dirty_ = false;
            }
        }
    }
    if (job.write_shaders || job.write_pso || job.write_meta || job.write_recipes) {
        StartSaveThread();
        {
            std::lock_guard<std::mutex> lock(save_mtx_);
            save_pending_.dir = job.dir;
            if (job.write_shaders) {
                save_pending_.write_shaders = true;
                save_pending_.shaders_bytes = std::move(job.shaders_bytes);
            }
            if (job.write_pso) {
                save_pending_.write_pso = true;
                save_pending_.pso_path = std::move(job.pso_path);
                save_pending_.pso_bytes = std::move(job.pso_bytes);
            }
            if (job.write_meta) {
                save_pending_.write_meta = true;
                save_pending_.meta_path = std::move(job.meta_path);
                save_pending_.meta_bytes = std::move(job.meta_bytes);
            }
            if (job.write_recipes) {
                save_pending_.write_recipes = true;
                save_pending_.recipes_bytes = std::move(job.recipes_bytes);
            }
            save_has_pending_ = true;
        }
        save_cv_.notify_one();
    }
    if (sync) DrainSaveThread();
}

void D3D12Backend::FlushCaches() {
    DrainAsyncPrewarm(true);
    SaveCaches(true, true);
    PublishCacheStats();
}

bool D3D12Backend::CreateOrLoadPso(const wchar_t* name, const D3D12_GRAPHICS_PIPELINE_STATE_DESC& d,
                                   ComPtr<ID3D12PipelineState>& out) {
    if (cache_enabled_ && pso_lib_) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        if (SUCCEEDED(pso_lib_->LoadGraphicsPipeline(name, &d, IID_PPV_ARGS(&out)))) {
            if (perf::Enabled()) perf::RecordPsoCacheHit();
            return true;
        }
    }
    auto pt0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
    HRESULT hr = dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&out));
    if (perf::Enabled()) perf::RecordPsoCreate(PerfMs(pt0));
    if (FAILED(hr)) return false;
    if (cache_enabled_ && pso_lib_) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        HRESULT shr = pso_lib_->StorePipeline(name, out.Get());
        if (SUCCEEDED(shr)) {
            pso_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
    }
    return true;
}

bool D3D12Backend::CreateOrLoadComputePso(const wchar_t* name, const D3D12_COMPUTE_PIPELINE_STATE_DESC& d,
                                          ComPtr<ID3D12PipelineState>& out) {
    if (cache_enabled_ && pso_lib_) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        if (SUCCEEDED(pso_lib_->LoadComputePipeline(name, &d, IID_PPV_ARGS(&out)))) {
            if (perf::Enabled()) perf::RecordPsoCacheHit();
            return true;
        }
    }
    auto pt0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
    HRESULT hr = dev_->CreateComputePipelineState(&d, IID_PPV_ARGS(&out));
    if (perf::Enabled()) perf::RecordPsoCreate(PerfMs(pt0));
    if (FAILED(hr)) return false;
    if (cache_enabled_ && pso_lib_) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        HRESULT shr = pso_lib_->StorePipeline(name, out.Get());
        if (SUCCEEDED(shr)) {
            pso_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
    }
    return true;
}

// the GPU is idle after it: every report asked for so far is written, as a title waiting on one expects
void D3D12Backend::Flush() {
    Submit(true);
    DeliverReports();
}

void D3D12Backend::WaitFence(uint64_t value) {
    fence_->SetEventOnCompletion(value, event_);
    WaitForSingleObject(event_, INFINITE);
}

void D3D12Backend::SetFullViewport(uint32_t w, uint32_t h) {
    D3D12_VIEWPORT vp{0, 0, float(w), float(h), 0, 1};
    D3D12_RECT scissor{0, 0, LONG(w), LONG(h)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
}

// one w x h colour target for a Blit, the draw's bound targets forgotten
void D3D12Backend::SetBlitTarget(D3D12_CPU_DESCRIPTOR_HANDLE rtv, uint32_t w, uint32_t h) {
    cl_->OMSetRenderTargets(1, &rtv, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    SetFullViewport(w, h);
}

D3D12Backend::Alloc D3D12Backend::Upload(uint64_t size, uint64_t align) {
    Frame& f = CurrentFrame();
    g_perf.upload += size;
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= upload_size_) {
        f.used = o + size;
        return {f.upload.Get(), o, f.map + o, f.upload->GetGPUVirtualAddress() + o};
    }
    // too big for the ring: a buffer of its own, released with the frame
    g_perf.overflow++;
    ComPtr<ID3D12Resource> r;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_UPLOAD};
    constexpr uint64_t kOwnAlign = 0x10000;  // a committed buffer's size granularity
    D3D12_RESOURCE_DESC bd = BufferDesc((size + kOwnAlign - 1) & ~(kOwnAlign - 1));
    uint8_t* p = nullptr;
    if (SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_GENERIC_READ,
                                                nullptr, IID_PPV_ARGS(&r))) &&
        r && SUCCEEDED(r->Map(0, nullptr, reinterpret_cast<void**>(&p))) && p) {
        f.garbage.push_back(r);
        return {r.Get(), 0, p, r->GetGPUVirtualAddress()};
    }
    // OOM fallback: flush in-flight frame to reclaim upload ring and retry from offset 0
    if (size <= upload_size_) {
        Submit(true);
        Frame& f2 = CurrentFrame();
        f2.used = size;
        return {f2.upload.Get(), 0, f2.map, f2.upload->GetGPUVirtualAddress()};
    }
    LOGE("d3d12: upload allocation failed (%llu bytes)", (unsigned long long)size);
    return {nullptr, 0, nullptr, 0};
}

uint32_t D3D12Backend::AllocSrvSlots(uint32_t n) {
    Frame& f = CurrentFrame();
    const uint32_t per = kSrvCount / kFrames;
    if (f.srv + n > per) {
        LOG_FIRST(4, "d3d12: descriptor ring wrapped within a frame");
        f.srv = 0;
        view_sets_.clear();
    }
    uint32_t i = uint32_t(frame_ % kFrames) * per + f.srv;
    f.srv += n;
    return i;
}

void D3D12Backend::Transition(ID3D12Resource* r, D3D12_RESOURCE_STATES& cur, D3D12_RESOURCE_STATES want) {
    if (cur == want) return;
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = cur;
    b.Transition.StateAfter = want;
    cl_->ResourceBarrier(1, &b);
    cur = want;
}

// a resized target gives back its view and its resources
void D3D12Backend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    if (bound_rt_ == &it->second || bound_ds_ == &it->second) bound_rt_ = bound_ds_ = nullptr;
    (it->second.depth ? free_dsv_ : free_rtv_).push_back(it->second.view);
    CurrentFrame().garbage.push_back(it->second.res);
    if (it->second.fb) CurrentFrame().garbage.push_back(it->second.fb);
    targets_.erase(it);
}

// the host texture of a new target, at decoupled square-pixel render size for fullscreen targets
bool D3D12Backend::CreateTargetResource(Target& t, const Surface& s) {
    float sc = scale_y_;
    if (ext_) ext_->MakeTarget(s, t.depth, t.gw, t.gh, sc, t.fmt);
    if (!ext_ && t.gw == guest_w_ && t.gh == guest_h_) {
        t.w = render_w_;
        t.h = render_h_;
    } else {
        t.w = std::max(1u, uint32_t(std::lround(t.gw * sc)));
        t.h = std::max(1u, uint32_t(std::lround(t.gh * sc)));
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_UNKNOWN, t.w, t.h);
    D3D12_CLEAR_VALUE cv{};
    if (t.depth) {
        td.Format = kDepthTypeless;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL;
        cv.Format = kDepthFormat;
        cv.DepthStencil.Depth = kDepthFar;
        t.state = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    } else {
        td.Format = t.fmt;
        td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
        cv.Format = td.Format;
        t.state = D3D12_RESOURCE_STATE_RENDER_TARGET;
    }
    return SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.state, &cv,
                                                   IID_PPV_ARGS(&t.res)));
}

// a view from the free pool, cleared; false when the pool is empty
bool D3D12Backend::CreateTargetView(Target& t) {
    auto& pool = t.depth ? free_dsv_ : free_rtv_;
    if (pool.empty()) return false;
    t.view = pool.back();
    pool.pop_back();
    if (t.depth) {
        D3D12_DEPTH_STENCIL_VIEW_DESC dv{};
        dv.Format = kDepthFormat;
        dv.ViewDimension = D3D12_DSV_DIMENSION_TEXTURE2D;
        dev_->CreateDepthStencilView(t.res.Get(), &dv, Cpu(dsv_heap_.Get(), t.view, dsv_inc_));
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_),
                                   D3D12_CLEAR_FLAG_DEPTH | D3D12_CLEAR_FLAG_STENCIL, kDepthFar, 0, 0, nullptr);
    } else {
        dev_->CreateRenderTargetView(t.res.Get(), nullptr, Cpu(rtv_heap_.Get(), t.view, rtv_inc_));
        float black[4] = {0, 0, 0, 0};
        cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), black, 0, nullptr);
    }
    return true;
}

// targets_ key of a surface's colour or depth target
uint64_t TargetMapKey(uint32_t data, bool depth) { return uint64_t(data) << 1 | (depth ? 1 : 0); }

// a smaller depth surface's console size, above the address bits
constexpr int kKeyWidthShift = 34;
constexpr int kKeyHeightShift = 48;

// a smaller depth surface laid on the depth buffer's memory is a target of its own
uint64_t D3D12Backend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | uint64_t(gw) << kKeyWidthShift | uint64_t(gh) << kKeyHeightShift;
}

// alt: the extension's bits of the key
D3D12Backend::TargetSlot D3D12Backend::FindTargetSlot(const Surface& s, bool depth, uint64_t alt) {
    TargetSlot slot;
    slot.data = mem::VirtualFromPhysical(s.data);
    SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh) | alt;
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}

// the surface's target at its size, null when there is none
Target* D3D12Backend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    if (!slot.sized) return nullptr;
    UpdateTargetUsed(slot.data);
    return &slot.it->second;
}

// the surface's target, made again at its size when that changed
Target* D3D12Backend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    uint64_t alt = 0;
    if (ext_ && !ext_->TargetKey(s, depth, alt)) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth, alt);
    UpdateTargetUsed(slot.data);
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);
    Target t;
    t.depth = depth;
    t.gw = slot.gw;
    t.gh = slot.gh;
    if (!CreateTargetResource(t, s)) return nullptr;
    g_perf.targets++;
    // an empty pool drops the new resource with t
    if (!CreateTargetView(t)) return nullptr;
    t.data = slot.data;
    t.bytes = GuestPitch(slot.gw) * slot.gh;
    if (depth) t.bytes = slot.gw * slot.gh * 4;
    t.epoch = DirtyEpoch(slot.data);
    t.sig = MemSig(slot.data, t.bytes);
    auto& ref = targets_[slot.key] = std::move(t);
    return &ref;
}

void D3D12Backend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == frame_) return;
    }
    target_used_[data] = frame_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, frame_};
}

bool D3D12Backend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = s.rs[kRsZEnable] || s.rs[kRsStencilEnable] ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        Transition(rt->res.Get(), rt->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        rt->drawn = true;
    }
    if (ds) {
        Transition(ds->res.Get(), ds->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        ds->drawn = true;
    }
    if (rt && ds && rt->gw == guest_w_ && rt->gh == guest_h_) {
        last_scene_color_key_ = SizedTargetKey(rt->data, false, rt->gw, rt->gh);
        last_scene_depth_key_ = SizedTargetKey(ds->data, true, ds->gw, ds->gh);
    }
    if (rt != bound_rt_ || ds != bound_ds_) {
        D3D12_CPU_DESCRIPTOR_HANDLE rh = rt ? Cpu(rtv_heap_.Get(), rt->view, rtv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        D3D12_CPU_DESCRIPTOR_HANDLE dh = ds ? Cpu(dsv_heap_.Get(), ds->view, dsv_inc_) : D3D12_CPU_DESCRIPTOR_HANDLE{};
        cl_->OMSetRenderTargets(rt ? 1 : 0, rt ? &rh : nullptr, FALSE, ds ? &dh : nullptr);
        bound_rt_ = rt;
        bound_ds_ = ds;
    }
    return true;
}

constexpr uint64_t kDepthCopyKey = ~0ull;  // DepthCopy's pipeline in blit_psos_

// DepthCopy's pipeline, kept in blit_psos_: writes depth only, always passing; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureDepthCopyPipeline() {
    auto& pso = blit_psos_[kDepthCopyKey];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kDepthHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kDepthHlsl, "psmain", "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC p{};
    p.pRootSignature = root_.Get();
    p.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    p.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    p.SampleMask = UINT_MAX;
    p.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    p.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    p.RasterizerState.DepthClipEnable = TRUE;
    p.DepthStencilState.DepthEnable = TRUE;
    p.DepthStencilState.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ALL;
    p.DepthStencilState.DepthFunc = D3D12_COMPARISON_FUNC_ALWAYS;
    p.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    p.DSVFormat = kDepthFormat;
    p.SampleDesc.Count = 1;
    if (!CreateOrLoadPso(L"depth_copy", p, pso)) return nullptr;
    return pso.Get();
}

// src's depth drawn into dst's depth buffer
void D3D12Backend::DrawDepthCopy(Target& src, Target& dst, ID3D12PipelineState* pso) {
    if (cap_) fprintf(cap_, "%04u depth copy %08X to %08X\n", cap_i_++, src.data, dst.data);
    Transition(src.res.Get(), src.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst.res.Get(), dst.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    D3D12_CPU_DESCRIPTOR_HANDLE dh = Cpu(dsv_heap_.Get(), dst.view, dsv_inc_);
    cl_->OMSetRenderTargets(0, nullptr, FALSE, &dh);
    SetFullViewport(dst.w, dst.h);
    uint32_t slot = AllocSrvSlots(1);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = kDepthRead;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src.res.Get(), &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    Alloc cb = Upload(256, 256);
    DrawFullScreen(pso, cb.gpu, slot);
    dst.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// a depth buffer drawn as colour into another depth buffer's memory: copied as depth
bool D3D12Backend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1) {
        return false;
    }
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    Target& dst = di->second;
    Target& src = si->second;
    ID3D12PipelineState* pso = EnsureDepthCopyPipeline();
    if (!pso) return false;
    DrawDepthCopy(src, dst, pso);
    return true;
}

// the pixels the CPU changed since the last Sync, opaque, the rest 0; t.read takes them
std::vector<uint8_t> LatchCpuChanges(Target& t) {
    std::vector<uint8_t> px(t.read.size(), 0);
    uint32_t guest_pitch = GuestPitch(t.gw);
    const uint8_t* guest = static_cast<const uint8_t*>(kernel::HostPtr(t.data));
    for (uint32_t y = 0; y < t.gh; y++) {
        for (uint32_t x = 0; x < t.gw; x++) {
            const uint8_t* c = guest + size_t(y) * guest_pitch + x * 4;
            size_t i = (size_t(y) * t.gw + x) * 4;
            if (!std::memcmp(c, &t.read[i], 4)) continue;
            std::memcpy(&t.read[i], c, 4);
            std::memcpy(&px[i], c, 3);
            px[i + 3] = 255;
        }
    }
    return px;
}

// BGRA pixels into a new w x h texture, left as a shader resource
ComPtr<ID3D12Resource> D3D12Backend::CreatePixelTexture(const std::vector<uint8_t>& px, uint32_t pitch, uint32_t w,
                                                        uint32_t h) {
    ComPtr<ID3D12Resource> tex;
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&tex))))
        return nullptr;
    uint32_t row = UploadPitch(w * 4);
    Alloc a = Upload(uint64_t(row) * h, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    if (!a.res || !a.cpu) return nullptr;
    for (uint32_t y = 0; y < h; y++) std::memcpy(a.cpu + size_t(y) * row, &px[size_t(y) * pitch], w * 4);
    D3D12_TEXTURE_COPY_LOCATION dst{tex.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, w, h, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tex.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return tex;
}

// CPU pixels of a color surface into its host target, scaled
void D3D12Backend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    uint32_t pitch;
    // after a Sync only the pixels the CPU changed go over the picture, which stays at render scale
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        LOG_FIRST(4, "d3d12: CPU pixels drawn over target %08X", t.data);
        pitch = t.gw * 4;
        upload_px_ = LatchCpuChanges(t);
    } else {
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, upload_px_, pitch);
    }
    if (!upload_tex_ || upload_tex_w_ != d.width || upload_tex_h_ != d.height) {
        if (upload_tex_) CurrentFrame().garbage.push_back(std::move(upload_tex_));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, d.width, d.height);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&upload_tex_)))) {
            upload_tex_w_ = upload_tex_h_ = 0;
            return;
        }
        upload_tex_w_ = d.width;
        upload_tex_h_ = d.height;
        upload_tex_state_ = D3D12_RESOURCE_STATE_COPY_DEST;
    } else {
        Transition(upload_tex_.Get(), upload_tex_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    }
    uint32_t row = UploadPitch(d.width * 4);
    Alloc a = Upload(uint64_t(row) * d.height, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    if (!a.res || !a.cpu) return;
    for (uint32_t y = 0; y < d.height; y++)
        std::memcpy(a.cpu + size_t(y) * row, &upload_px_[size_t(y) * pitch], size_t(d.width) * 4);
    D3D12_TEXTURE_COPY_LOCATION dst{upload_tex_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION src{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    src.PlacedFootprint.Offset = a.off;
    src.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, d.width, d.height, 1, row};
    cl_->CopyTextureRegion(&dst, 0, 0, 0, &src, nullptr);
    Transition(upload_tex_.Get(), upload_tex_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    float uv[4] = {0, 0, 1, 1};
    float mul = 1 / t.range;
    Blit(upload_tex_.Get(), kBgra, uv, {.alpha = true, .mul = mul, .rtv = t.fmt, .over = over});
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

// samplers_ key of the full screen passes' samplers, apart from the stage samplers' hashed keys
constexpr uint64_t kBlitSamplerKey = 0xB117;

// four clamp samplers: linear at slot 0, point at slots 1 to 3
uint32_t D3D12Backend::EnsureBlitSamplers() {
    uint64_t key = kBlitSamplerKey;
    auto it = samplers_.find(key);
    uint32_t si;
    if (it == samplers_.end()) {
        if (smp_used_ + 4 > kSamplerCount) {
            samplers_.clear();
            smp_used_ = 0;
        }
        si = smp_used_;
        smp_used_ += 4;
        for (int i = 0; i < 4; i++) {
            D3D12_SAMPLER_DESC sd{};
            sd.Filter = i == 0 ? D3D12_FILTER_MIN_MAG_MIP_LINEAR : D3D12_FILTER_MIN_MAG_MIP_POINT;
            sd.AddressU = sd.AddressV = sd.AddressW = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
            sd.MaxLOD = D3D12_FLOAT32_MAX;
            dev_->CreateSampler(&sd, Cpu(smp_heap_.Get(), si + i, smp_inc_));
        }
        samplers_[key] = si;
    } else {
        si = it->second;
    }
    return si;
}

// the full screen triangle: cb at b0 and b1, views at srv_slot; without a sampler slot EnsureBlitSamplers gives it
void D3D12Backend::DrawFullScreen(ID3D12PipelineState* pso, D3D12_GPU_VIRTUAL_ADDRESS cb, uint32_t srv_slot,
                                  std::optional<uint32_t> sampler_slot) {
    binds_ = {};
    cl_->SetPipelineState(pso);
    cl_->SetGraphicsRootConstantBufferView(0, cb);
    cl_->SetGraphicsRootConstantBufferView(1, cb);
    cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), srv_slot, srv_inc_));
    // without a slot the passes take the blit samplers, looked up at this point as they always were
    uint32_t si = sampler_slot ? *sampler_slot : EnsureBlitSamplers();
    cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), si, smp_inc_));
    cl_->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    cl_->DrawInstanced(3, 1, 0, 0);
}

void D3D12Backend::Blit(ID3D12Resource* src, DXGI_FORMAT fmt, const float uvrect[4], const BlitOptions& o) {
    uint32_t slot = AllocSrvSlots(2);
    D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
    sv.Format = fmt;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.Texture2D.MipLevels = 1;
    dev_->CreateShaderResourceView(src, &sv, Cpu(srv_heap_.Get(), slot, srv_inc_));
    sv.Format = kBgra;
    dev_->CreateShaderResourceView(lut_.Get(), &sv, Cpu(srv_heap_.Get(), slot + 1, srv_inc_));
    uint32_t si = EnsureBlitSamplers();
    Alloc cb = Upload(256, 256);
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    std::memcpy(cb.cpu, c, sizeof(c));
    DrawFullScreen(EnsureBlitPipeline(o.rtv, o.over), cb.gpu, slot, si);
}

ID3DBlob* D3D12Backend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
    // one source can hold several entry points
    uint64_t profile_seed = Hash(profile, std::strlen(profile));
    uint64_t entry_seed = Hash(entry, std::strlen(entry), profile_seed);
    hash = Hash(src.data(), src.size(), entry_seed);
    auto it = blobs_.find(hash);
    if (it != blobs_.end()) {
        if (disk_blob_pending_.erase(hash) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return it->second.Get();
    }
    ComPtr<ID3DBlob> code;
    ComPtr<ID3DBlob> err;
    PerfScope perf_compile{g_perf.compile};
    g_perf.shaders++;
    auto ct0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
    HRESULT hr = D3DCompile(src.data(), src.size(), nullptr, nullptr, nullptr, entry, profile,
                            D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &code, &err);
    if (perf::Enabled()) perf::RecordShaderCompile(PerfMs(ct0));
    if (FAILED(hr)) {
        LOGE("d3d12: %s compile failed: %s", profile, err ? static_cast<const char*>(err->GetBufferPointer()) : "?");
        LOGE("%s", src.c_str());
        blobs_[hash] = nullptr;
        return nullptr;
    }
    blobs_[hash] = code;
    if (cache_enabled_ && code && code->GetBufferSize() > 0) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        const uint8_t* ptr = static_cast<const uint8_t*>(code->GetBufferPointer());
        shader_cache_entries_.emplace_back(hash, std::vector<uint8_t>(ptr, ptr + code->GetBufferSize()));
        shaders_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    return code.Get();
}

// a full screen pass's pipeline: solid, no culling, one target, writing all channels; callers set the blend
D3D12_GRAPHICS_PIPELINE_STATE_DESC D3D12Backend::FullScreenPipelineDesc(ID3DBlob* vs, ID3DBlob* ps,
                                                                        DXGI_FORMAT rtv) const {
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL;
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.DepthClipEnable = TRUE;
    d.PrimitiveTopologyType = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    d.NumRenderTargets = 1;
    d.RTVFormats[0] = rtv;
    d.SampleDesc.Count = 1;
    return d;
}

ID3D12PipelineState* D3D12Backend::EnsureBlitPipeline(DXGI_FORMAT rtv, bool over) {
    uint64_t key = uint64_t(rtv) | uint64_t(over) << 32;
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kBlitHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kBlitHlsl, "psmain", "ps_5_0", h);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv);
    if (over) {
        auto& blend = d.BlendState.RenderTarget[0];
        // premultiplied colour, the target keeps its alpha
        blend.BlendEnable = TRUE;
        blend.SrcBlend = D3D12_BLEND_ONE;
        blend.DestBlend = D3D12_BLEND_INV_SRC_ALPHA;
        blend.SrcBlendAlpha = D3D12_BLEND_ZERO;
        blend.DestBlendAlpha = D3D12_BLEND_ONE;
        blend.BlendOp = blend.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    wchar_t wname[32];
    std::swprintf(wname, 32, L"blit_%016llX", (unsigned long long)key);
    CreateOrLoadPso(wname, d, pso);
    return pso.Get();
}

// Pass's pipeline for the shader, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsurePassPipeline(const char* hlsl, const char* entry, DXGI_FORMAT rtv,
                                                      float blend) {
    uint64_t seed = uint64_t(rtv) << 1 | (blend >= 0 ? 1 : 0);
    uint64_t source_seed = Hash(hlsl, std::strlen(hlsl), seed);
    uint64_t key = Hash(entry, std::strlen(entry), source_seed);
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(hlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(hlsl, entry, "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv);
    if (blend >= 0) {
        auto& b = d.BlendState.RenderTarget[0];
        b.BlendEnable = TRUE;
        b.SrcBlend = b.SrcBlendAlpha = D3D12_BLEND_BLEND_FACTOR;
        b.DestBlend = b.DestBlendAlpha = D3D12_BLEND_INV_BLEND_FACTOR;
        b.BlendOp = b.BlendOpAlpha = D3D12_BLEND_OP_ADD;
    }
    wchar_t wname[32];
    std::swprintf(wname, 32, L"pass_%016llX", (unsigned long long)key);
    if (!CreateOrLoadPso(wname, d, pso)) return nullptr;
    return pso.Get();
}

void D3D12Backend::Pass(const char* hlsl, const char* entry, DXGI_FORMAT rtv, D3D12_CPU_DESCRIPTOR_HANDLE rh,
                        uint32_t w, uint32_t h, ID3D12Resource* const src[3], const DXGI_FORMAT fmt[3],
                        const float p[8], float blend) {
    ID3D12PipelineState* pso = EnsurePassPipeline(hlsl, entry, rtv, blend);
    if (!pso) return;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        D3D12_SHADER_RESOURCE_VIEW_DESC sv{};
        sv.Format = i < 3 && src[i] ? fmt[i] : kBgra;
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        sv.Texture2D.MipLevels = 1;
        dev_->CreateShaderResourceView(i < 3 ? src[i] : nullptr, &sv, Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, p, 8 * sizeof(float));
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    SetFullViewport(w, h);
    if (blend >= 0) {
        float f[4] = {blend, blend, blend, blend};
        cl_->OMSetBlendFactor(f);
        binds_ = {};
    }
    DrawFullScreen(pso, cb.gpu, slot);
    bound_rt_ = bound_ds_ = nullptr;
}

// a copy of the target to read while drawing to it
ID3D12Resource* D3D12Backend::Feedback(Target& t) {
    if (!t.fb) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
        D3D12_RESOURCE_DESC td = t.res->GetDesc();
        td.Flags = D3D12_RESOURCE_FLAG_NONE;
        t.fb_state = D3D12_RESOURCE_STATE_COPY_DEST;
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, t.fb_state, nullptr,
                                                 IID_PPV_ARGS(&t.fb)))) {
            return nullptr;
        }
    }
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_COPY_DEST);
    cl_->CopyResource(t.fb.Get(), t.res.Get());
    Transition(t.fb.Get(), t.fb_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    return t.fb.Get();
}

// the key's vertex attributes, ATTR0 to ATTR15 in register order; returns how many
uint32_t FillInputLayout(const PsoKey& k, D3D12_INPUT_ELEMENT_DESC el[16]) {
    uint32_t n = 0;
    for (uint32_t r = 0; r < 16; r++) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        el[n++] = {"ATTR", r, DXGI_FORMAT(e & 0xFF), (e >> 8) & 0xFF, e >> 16,
                   D3D12_INPUT_CLASSIFICATION_PER_VERTEX_DATA, 0};
    }
    return n;
}

D3D12_PRIMITIVE_TOPOLOGY_TYPE TopologyType(uint32_t topo) {
    switch (topo) {
        case 0: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_POINT;
        case 1: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_LINE;
        default: return D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
    }
}

constexpr uint32_t kFillWireframe = 0x1B01;  // D3DFILL_WIREFRAME
constexpr uint32_t kCullCw = 0x900;          // D3DCULL_CW

// a D3DCMP test on reversed depth: less and greater trade places
D3D12_COMPARISON_FUNC ReversedCmp(uint32_t v) {
    static const uint8_t mirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return D3D12_COMPARISON_FUNC(mirror[Cmp(v) - 1] + 1);
}

void FillDepthStencilDesc(const PsoKey& k, D3D12_DEPTH_STENCIL_DESC& ds) {
    ds.DepthEnable = k.zen;
    ds.DepthWriteMask = k.zwrite ? D3D12_DEPTH_WRITE_MASK_ALL : D3D12_DEPTH_WRITE_MASK_ZERO;
    ds.DepthFunc = ReversedCmp(k.zfunc);
    ds.StencilEnable = k.sten;
    ds.StencilReadMask = UINT8(k.smask);
    ds.StencilWriteMask = UINT8(k.swmask);
    D3D12_DEPTH_STENCILOP_DESC so{StencilOp(k.sfail), StencilOp(k.szfail), StencilOp(k.spass), Cmp(k.sfunc)};
    ds.FrontFace = ds.BackFace = so;
}

// everything of the pipeline but its input layout
void D3D12Backend::FillPipelineDesc(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps,
                                    D3D12_GRAPHICS_PIPELINE_STATE_DESC& d) const {
    d.pRootSignature = root_.Get();
    d.VS = {vs->GetBufferPointer(), vs->GetBufferSize()};
    d.PS = {ps->GetBufferPointer(), ps->GetBufferSize()};
    auto& b = d.BlendState.RenderTarget[0];
    b.BlendEnable = k.blend;
    b.SrcBlend = Blend(k.src, false);
    b.DestBlend = Blend(k.dst, false);
    b.BlendOp = BlendOp(k.op);
    b.SrcBlendAlpha = Blend(k.src, true);
    b.DestBlendAlpha = Blend(k.dst, true);
    b.BlendOpAlpha = BlendOp(k.op);
    b.RenderTargetWriteMask = UINT8(k.wmask);
    d.SampleMask = UINT_MAX;
    d.RasterizerState.FillMode = k.fill == kFillWireframe ? D3D12_FILL_MODE_WIREFRAME : D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = k.cull ? D3D12_CULL_MODE_BACK : D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = k.ccw;
    d.RasterizerState.DepthBias = k.zbias;
    d.RasterizerState.SlopeScaledDepthBias = k.zslope;
    d.RasterizerState.DepthClipEnable = TRUE;
    FillDepthStencilDesc(k, d.DepthStencilState);
    d.PrimitiveTopologyType = TopologyType(k.topo);
    d.NumRenderTargets = k.has_rt ? 1 : 0;
    d.RTVFormats[0] = k.has_rt ? DXGI_FORMAT(k.rtfmt) : DXGI_FORMAT_UNKNOWN;
    d.DSVFormat = k.has_ds ? kDepthFormat : DXGI_FORMAT_UNKNOWN;
    d.SampleDesc.Count = 1;
}

// A point sprite is a square of the program's point size in console pixels (oPts, which SpriteSizeHlsl passes in
// tc3.x) with the sprite's coordinates across it, 0 to 1 from the top left, as the console makes them for stage 3.
std::string SpriteHlsl() {
    std::string s = PointHlsl();
    s.erase(s.find("[maxvertexcount"));
    return s + R"([maxvertexcount(4)]
void main(point VOut v[1], inout TriangleStream<VOut> strip) {
    float2 half_size = v[0].tc3.x * v[0].pos.w / surf.xy;  // in clip units, the target spans 2 across surf.xy pixels
    for (int i = 0; i < 4; i++) {
        VOut o = v[0];
        float2 corner = float2(i & 1, i >> 1);
        o.pos.x += (corner.x * 2 - 1) * half_size.x;
        o.pos.y -= (corner.y * 2 - 1) * half_size.y;
        o.tc0 = float4(corner, 0, 1);  // stage 3 drawn as stage 0 (SpriteStageZero)
        o.tc3 = o.tc0;
        strip.Append(o);
    }
}
)";
}

// a point is drawn as its whole console pixel, or a sprite as its square, by a geometry shader, solid, front facing
// and never culled
void D3D12Backend::ExpandPoints(D3D12_GRAPHICS_PIPELINE_STATE_DESC& d, bool sprite) {
    uint64_t hash;
    ID3DBlob* gs = Compile(sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_5_0", hash);
    if (!gs) return;
    d.GS = {gs->GetBufferPointer(), gs->GetBufferSize()};
    d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
    d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
    d.RasterizerState.FrontCounterClockwise = FALSE;
}

float D3D12Backend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw) return 1;
    return float(t->w) / float(t->gw);
}

float D3D12Backend::TargetScaleY() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gh) return 1;
    return float(t->h) / float(t->gh);
}

// the XDK's screen space offset puts the console's positions half a pixel right and down of the host's, unless a
// program writes them without c-37; render target reads move back that far (TexUv)
float D3D12Backend::RenderTargetShiftX(const State& s, const DrawShaders& sh) const {
    bool offset = !sh.prog || ReadsViewportOffset(s.vs->program);
    return offset ? -0.5f * TargetScale() : 0.0f;
}

float D3D12Backend::RenderTargetShiftY(const State& s, const DrawShaders& sh) const {
    bool offset = !sh.prog || ReadsViewportOffset(s.vs->program);
    return offset ? -0.5f * TargetScaleY() : 0.0f;
}

ID3D12PipelineState* D3D12Backend::EnsurePipeline(const PsoKey& k, ID3DBlob* vs, ID3DBlob* ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second.Get();
    D3D12_INPUT_ELEMENT_DESC el[16];
    uint32_t n = FillInputLayout(k, el);
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
    d.InputLayout = {el, n};
    FillPipelineDesc(k, vs, ps, d);
    if (k.topo == uint32_t(Topology::Points)) ExpandPoints(d, k.sprite);
    ComPtr<ID3D12PipelineState> pso;
    g_perf.psos++;
    wchar_t wname[32];
    std::swprintf(wname, 32, L"draw_%016llX", (unsigned long long)h);
    if (!CreateOrLoadPso(wname, d, pso)) LOGE("d3d12: pipeline creation failed");
    psos_[h] = pso;
    if (cache_enabled_ && pso) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        if (known_pso_keys_.insert(h).second) {
            pso_meta_entries_.push_back(k);
            meta_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
    }
    return pso.Get();
}

void D3D12Backend::PrewarmBuiltinPipelines() {
    if (!dev_ || !root_) return;
    EnsureBlitPipeline(DXGI_FORMAT_B8G8R8A8_UNORM, false);
    EnsureBlitPipeline(DXGI_FORMAT_B8G8R8A8_UNORM, true);
    EnsureBlitPipeline(DXGI_FORMAT_R8G8B8A8_UNORM, false);
    EnsureBlitPipeline(DXGI_FORMAT_R8G8B8A8_UNORM, true);
    EnsureDepthCopyPipeline();
    for (uint8_t mask : {uint8_t(0x7), uint8_t(0x8), uint8_t(0x1), uint8_t(0x2), uint8_t(0x4)}) {
        EnsureClearPipeline(DXGI_FORMAT_B8G8R8A8_UNORM, mask);
    }
    uint64_t gh = 0;
    Compile(PointHlsl(), "main", "gs_5_0", gh);
    Compile(SpriteHlsl(), "main", "gs_5_0", gh);
}

size_t D3D12Backend::CompileBatchParallel(const std::vector<ShaderPrewarmItem>& batch) {
    struct WorkItem {
        uint64_t src_key = 0;
        uint64_t blob_hash = 0;
        bool is_pixel = false;
        const std::string* hlsl = nullptr;
    };
    std::vector<WorkItem> work;
    work.reserve(batch.size());
    std::unordered_set<uint64_t> queued_blobs;
    std::vector<std::pair<uint64_t, uint64_t>> already_cached_links;

    for (const auto& item : batch) {
        if (shader_src_.count(item.src_key)) continue;
        const char* profile = item.is_pixel ? "ps_5_0" : "vs_5_0";
        uint64_t pseed = Hash(profile, std::strlen(profile));
        uint64_t eseed = Hash("main", 4, pseed);
        uint64_t bhash = Hash(item.hlsl.data(), item.hlsl.size(), eseed);
        auto bit = blobs_.find(bhash);
        if (bit != blobs_.end() && bit->second) {
            already_cached_links.emplace_back(item.src_key, bhash);
            continue;
        }
        if (queued_blobs.insert(bhash).second) {
            work.push_back(WorkItem{item.src_key, bhash, item.is_pixel, &item.hlsl});
        } else {
            already_cached_links.emplace_back(item.src_key, bhash);
        }
    }

    for (const auto& [skey, bhash] : already_cached_links) {
        if (blobs_.count(bhash) && blobs_[bhash]) {
            shader_src_[skey] = bhash;
            if (cache_enabled_) {
                std::lock_guard<std::mutex> lock(cache_lock_);
                if (known_src_keys_.insert(skey).second) {
                    src_meta_entries_.push_back(SrcMetaEntry{skey, bhash});
                    meta_dirty_ = true;
                    cache_dirty_frame_ = presents_;
                }
            }
        }
    }

    if (work.empty()) return 0;

    g_warmup_total.fetch_add(uint32_t(work.size()), std::memory_order_relaxed);
    std::vector<ComPtr<ID3DBlob>> out_blobs(work.size());
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(work.size())});

    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= work.size()) break;
            const WorkItem& w = work[idx];
            const char* profile = w.is_pixel ? "ps_5_0" : "vs_5_0";
            ComPtr<ID3DBlob> code;
            ComPtr<ID3DBlob> err;
            HRESULT hr = D3DCompile(w.hlsl->data(), w.hlsl->size(), nullptr, nullptr, nullptr, "main", profile,
                                    D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &code, &err);
            if (SUCCEEDED(hr) && code && code->GetBufferSize() > 0) {
                out_blobs[idx] = std::move(code);
            }
            g_warmup_done.fetch_add(1u, std::memory_order_relaxed);
        }
    };

    std::vector<std::thread> pool;
    pool.reserve(n_threads > 1 ? n_threads - 1 : 0);
    for (uint32_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();

    size_t compiled = 0;
    for (size_t i = 0; i < work.size(); ++i) {
        if (!out_blobs[i]) continue;
        const WorkItem& w = work[i];
        blobs_[w.blob_hash] = out_blobs[i];
        shader_src_[w.src_key] = w.blob_hash;
        ++compiled;
        if (cache_enabled_) {
            std::lock_guard<std::mutex> lock(cache_lock_);
            const uint8_t* ptr = static_cast<const uint8_t*>(out_blobs[i]->GetBufferPointer());
            shader_cache_entries_.emplace_back(w.blob_hash, std::vector<uint8_t>(ptr, ptr + out_blobs[i]->GetBufferSize()));
            shaders_dirty_ = true;
            if (known_src_keys_.insert(w.src_key).second) {
                src_meta_entries_.push_back(SrcMetaEntry{w.src_key, w.blob_hash});
                meta_dirty_ = true;
            }
            cache_dirty_frame_ = presents_;
        }
    }
    // Link any secondary src_keys that shared a newly compiled blob_hash
    for (const auto& [skey, bhash] : already_cached_links) {
        auto bit = blobs_.find(bhash);
        if (bit != blobs_.end() && bit->second && !shader_src_.count(skey)) {
            shader_src_[skey] = bhash;
            if (cache_enabled_) {
                std::lock_guard<std::mutex> lock(cache_lock_);
                if (known_src_keys_.insert(skey).second) {
                    src_meta_entries_.push_back(SrcMetaEntry{skey, bhash});
                    meta_dirty_ = true;
                }
            }
        }
    }
    g_warmup_compiled_new.fetch_add(uint32_t(compiled), std::memory_order_relaxed);
    return compiled;
}

void D3D12Backend::LoadAndPrewarmRecipes() {
    constexpr uint64_t kSalt = 0x9E3779B97F4A7C15ull;
    std::vector<ShaderPrewarmItem> batch;

    if (cache_enabled_ && !cache_dir_.empty()) {
        std::filesystem::path rpath = cache_dir_ / "shader_recipes.bin";
        std::error_code ec;
        auto fsize = std::filesystem::file_size(rpath, ec);
        if (!ec && fsize >= sizeof(RecipeCacheHeader)) {
            if (FILE* f = _wfopen(rpath.c_str(), L"rb")) {
                RecipeCacheHeader rh{};
                bool ok = std::fread(&rh, sizeof(rh), 1, f) == 1 && rh.magic == kRecipeCacheMagic &&
                          rh.version == kRecipeCacheVersion && rh.sizeof_fixed_vs == sizeof(FixedVsRecipe) &&
                          rh.sizeof_pixel_ps == sizeof(PixelRecipe) && rh.fixed_vs_count <= 65536u &&
                          rh.pixel_ps_count <= 65536u;
                uint64_t expect = uint64_t(sizeof(rh)) + uint64_t(rh.fixed_vs_count) * sizeof(FixedVsRecipe) +
                                  uint64_t(rh.pixel_ps_count) * sizeof(PixelRecipe);
                if (ok && expect == fsize) {
                    std::vector<FixedVsRecipe> fv(rh.fixed_vs_count);
                    std::vector<PixelRecipe> pp(rh.pixel_ps_count);
                    if (rh.fixed_vs_count && std::fread(fv.data(), sizeof(FixedVsRecipe), rh.fixed_vs_count, f) != rh.fixed_vs_count)
                        ok = false;
                    if (ok && rh.pixel_ps_count && std::fread(pp.data(), sizeof(PixelRecipe), rh.pixel_ps_count, f) != rh.pixel_ps_count)
                        ok = false;
                    if (ok) {
                        for (const auto& r : fv) {
                            if (known_fixed_vs_recipes_.insert(r.vkey).second) fixed_vs_recipes_.push_back(r);
                            if (!shader_src_.count(r.vkey)) {
                                std::string hlsl = ReversedDepthHlsl(
                                    FixedVertexHlsl(r.regs, r.pretransformed != 0, r.decode, r.fk));
                                batch.push_back(ShaderPrewarmItem{
                                    r.vkey, false, r.quad ? QuadHlsl(std::move(hlsl)) : std::move(hlsl)});
                            }
                        }
                        for (const auto& r : pp) {
                            if (known_pixel_ps_recipes_.insert(r.key).second) pixel_ps_recipes_.push_back(r);
                            if (!shader_src_.count(r.key)) {
                                batch.push_back(ShaderPrewarmItem{r.key, true, PixelHlsl(r.pk)});
                            }
                        }
                    }
                }
                std::fclose(f);
            }
        }
    }

    auto seeds = BuildCommonFixedShaderPrewarmBatch(kSalt);
    for (auto& s : seeds) {
        if (!shader_src_.count(s.src_key)) batch.push_back(std::move(s));
    }
    if (!batch.empty()) {
        auto t0 = PerfClock::now();
        size_t n = CompileBatchParallel(batch);
        if (n > 0) {
            LOGR("d3d12: pre-compiled %zu fixed/recipe shaders at startup in %.1f ms", n, PerfMs(t0));
        }
    }
}

size_t D3D12Backend::BuildDeferredPsos() {
    if (deferred_pso_keys_.empty()) return 0;
    std::vector<PsoKey> remaining;
    uint64_t gh = 0;
    ID3DBlob* point_gs = Compile(PointHlsl(), "main", "gs_5_0", gh);
    ID3DBlob* sprite_gs = Compile(SpriteHlsl(), "main", "gs_5_0", gh);
    struct DeferredItem {
        uint64_t hash;
        PsoKey k;
        ID3DBlob* vs;
        ID3DBlob* ps;
        ID3DBlob* gs;
    };
    std::vector<DeferredItem> ready;
    for (const auto& k : deferred_pso_keys_) {
        uint64_t h = Hash(&k, sizeof(k));
        if (psos_.count(h)) continue;
        auto vit = blobs_.find(k.vs);
        auto pit = blobs_.find(k.ps);
        if (vit == blobs_.end() || !vit->second || pit == blobs_.end() || !pit->second) {
            remaining.push_back(k);
            continue;
        }
        ID3DBlob* gs = (k.topo == uint32_t(Topology::Points)) ? (k.sprite ? sprite_gs : point_gs) : nullptr;
        ready.push_back(DeferredItem{h, k, vit->second.Get(), pit->second.Get(), gs});
    }
    deferred_pso_keys_ = std::move(remaining);
    if (ready.empty()) return 0;

    std::vector<ComPtr<ID3D12PipelineState>> out_psos(ready.size());
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(ready.size())});
    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= ready.size()) break;
            const auto& it = ready[idx];
            D3D12_INPUT_ELEMENT_DESC el[16];
            uint32_t n = FillInputLayout(it.k, el);
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
            d.InputLayout = {el, n};
            FillPipelineDesc(it.k, it.vs, it.ps, d);
            if (it.gs) {
                d.GS = {it.gs->GetBufferPointer(), it.gs->GetBufferSize()};
                d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                d.RasterizerState.FrontCounterClockwise = FALSE;
            }
            ComPtr<ID3D12PipelineState> pso;
            if (SUCCEEDED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso))) && pso) {
                out_psos[idx] = std::move(pso);
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n_threads > 1 ? n_threads - 1 : 0);
    for (uint32_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();

    size_t deferred_built = 0;
    for (size_t i = 0; i < ready.size(); ++i) {
        if (!out_psos[i]) continue;
        psos_[ready[i].hash] = out_psos[i];
        if (known_pso_keys_.insert(ready[i].hash).second) pso_meta_entries_.push_back(ready[i].k);
        if (pso_lib_) {
            wchar_t wname[32];
            std::swprintf(wname, 32, L"draw_%016llX", (unsigned long long)ready[i].hash);
            if (SUCCEEDED(pso_lib_->StorePipeline(wname, out_psos[i].Get()))) pso_dirty_ = true;
        }
        ++deferred_built;
    }
    return deferred_built;
}

void D3D12Backend::DrainAsyncPrewarm(bool wait) {
    if (!async_pw_running_.load(std::memory_order_acquire)) return;
    if (wait && async_pw_thread_.joinable()) async_pw_thread_.join();

    std::vector<AsyncReadyShader> ready;
    {
        std::lock_guard<std::mutex> lock(async_pw_mtx_);
        ready.swap(async_pw_ready_);
    }
    for (auto& r : ready) {
        if (!r.blob) continue;
        bool new_blob = !blobs_.count(r.blob_hash) || !blobs_[r.blob_hash];
        if (new_blob) blobs_[r.blob_hash] = r.blob;
        shader_src_[r.src_key] = r.blob_hash;
        if (new_blob) {
            ++async_pw_compiled_;
            g_warmup_compiled_new.fetch_add(1u, std::memory_order_relaxed);
        }
        if (cache_enabled_) {
            std::lock_guard<std::mutex> lock(cache_lock_);
            if (new_blob) {
                const uint8_t* ptr = static_cast<const uint8_t*>(r.blob->GetBufferPointer());
                shader_cache_entries_.emplace_back(r.blob_hash, std::vector<uint8_t>(ptr, ptr + r.blob->GetBufferSize()));
                shaders_dirty_ = true;
            }
            if (known_src_keys_.insert(r.src_key).second) {
                src_meta_entries_.push_back(SrcMetaEntry{r.src_key, r.blob_hash});
                meta_dirty_ = true;
            }
            cache_dirty_frame_ = presents_;
        }
    }

    if (wait || async_pw_done_flag_.load(std::memory_order_acquire)) {
        if (async_pw_thread_.joinable()) async_pw_thread_.join();
        std::vector<AsyncReadyShader> tail;
        {
            std::lock_guard<std::mutex> lock(async_pw_mtx_);
            tail.swap(async_pw_ready_);
        }
        for (auto& r : tail) {
            if (!r.blob) continue;
            bool new_blob = !blobs_.count(r.blob_hash) || !blobs_[r.blob_hash];
            if (new_blob) blobs_[r.blob_hash] = r.blob;
            shader_src_[r.src_key] = r.blob_hash;
            if (new_blob) {
                ++async_pw_compiled_;
                g_warmup_compiled_new.fetch_add(1u, std::memory_order_relaxed);
            }
            if (cache_enabled_) {
                std::lock_guard<std::mutex> lock(cache_lock_);
                if (new_blob) {
                    const uint8_t* ptr = static_cast<const uint8_t*>(r.blob->GetBufferPointer());
                    shader_cache_entries_.emplace_back(r.blob_hash,
                                                       std::vector<uint8_t>(ptr, ptr + r.blob->GetBufferSize()));
                    shaders_dirty_ = true;
                }
                if (known_src_keys_.insert(r.src_key).second) {
                    src_meta_entries_.push_back(SrcMetaEntry{r.src_key, r.blob_hash});
                    meta_dirty_ = true;
                }
                cache_dirty_frame_ = presents_;
            }
        }
        for (const auto& [skey, bhash] : async_pw_links_) {
            auto bit = blobs_.find(bhash);
            if (bit != blobs_.end() && bit->second && !shader_src_.count(skey)) {
                shader_src_[skey] = bhash;
                if (cache_enabled_) {
                    std::lock_guard<std::mutex> lock(cache_lock_);
                    if (known_src_keys_.insert(skey).second) {
                        src_meta_entries_.push_back(SrcMetaEntry{skey, bhash});
                        meta_dirty_ = true;
                    }
                }
            }
        }
        async_pw_links_.clear();
        async_pw_running_.store(false, std::memory_order_release);
        size_t deferred_built = BuildDeferredPsos();
        double ms = PerfMs(async_pw_t0_);
        g_warmup_elapsed_us.fetch_add(uint64_t(ms * 1000.0), std::memory_order_relaxed);
        g_warmup_active.store(false, std::memory_order_release);
        g_warmup_completed.store(true, std::memory_order_release);
        g_warmup_completed_ms.store(NowMonoMs(), std::memory_order_release);
        if (async_pw_compiled_ > 0 || deferred_built > 0) {
            LOGR("d3d12: guest shader prewarm done in %.1f ms (async, vs_in=%zu, ps_in=%zu, compiled_new=%zu, deferred_psos=%zu, total_shaders=%zu)",
                 ms, async_pw_vs_in_, async_pw_ps_in_, async_pw_compiled_, deferred_built,
                 shader_cache_entries_.size());
            SaveCaches(false, !frame_camera_.is_3d_gameplay);
        }
        PublishCacheStats();
    }
}

void D3D12Backend::StopAsyncPrewarm() {
    if (!async_pw_running_.load(std::memory_order_acquire) && !async_pw_thread_.joinable()) return;
    async_pw_stop_.store(true, std::memory_order_release);
    DrainAsyncPrewarm(true);
    async_pw_stop_.store(false, std::memory_order_release);
}

void D3D12Backend::PrewarmGuestShaders(const std::vector<VertexShader>& vs_list,
                                       const std::vector<PixelShader>& ps_list) {
    if (vs_list.empty() && ps_list.empty()) return;
    if (async_pw_running_.load(std::memory_order_acquire)) DrainAsyncPrewarm(true);
    constexpr uint64_t kSalt = 0x9E3779B97F4A7C15ull;
    auto t0 = PerfClock::now();
    auto batch = BuildGuestShaderPrewarmBatch(vs_list, ps_list, kSalt);

    // Check how many shaders actually need compilation vs already cached in blobs_
    struct AsyncWorkItem {
        uint64_t src_key = 0;
        uint64_t blob_hash = 0;
        bool is_pixel = false;
        std::string hlsl;
    };
    std::vector<AsyncWorkItem> work;
    std::unordered_set<uint64_t> queued_blobs;
    std::vector<std::pair<uint64_t, uint64_t>> cached_links;
    std::vector<std::pair<uint64_t, uint64_t>> secondary_links;

    for (auto& item : batch) {
        if (shader_src_.count(item.src_key)) continue;
        const char* profile = item.is_pixel ? "ps_5_0" : "vs_5_0";
        uint64_t pseed = Hash(profile, std::strlen(profile));
        uint64_t eseed = Hash("main", 4, pseed);
        uint64_t bhash = Hash(item.hlsl.data(), item.hlsl.size(), eseed);
        auto bit = blobs_.find(bhash);
        if (bit != blobs_.end() && bit->second) {
            cached_links.emplace_back(item.src_key, bhash);
            continue;
        }
        if (queued_blobs.insert(bhash).second) {
            work.push_back(AsyncWorkItem{item.src_key, bhash, item.is_pixel, std::move(item.hlsl)});
        } else {
            secondary_links.emplace_back(item.src_key, bhash);
        }
    }

    for (const auto& [skey, bhash] : cached_links) {
        shader_src_[skey] = bhash;
        if (cache_enabled_) {
            std::lock_guard<std::mutex> lock(cache_lock_);
            if (known_src_keys_.insert(skey).second) {
                src_meta_entries_.push_back(SrcMetaEntry{skey, bhash});
                meta_dirty_ = true;
                cache_dirty_frame_ = presents_;
            }
        }
    }

    bool sync_mode = !cli_cap_bmp_.empty() || app::IsReplayOrAutotestActive() || work.size() <= 32;
    if (!work.empty() && !sync_mode) {
        g_warmup_active.store(true, std::memory_order_release);
        g_warmup_total.fetch_add(uint32_t(work.size()), std::memory_order_relaxed);
        async_pw_t0_ = t0;
        async_pw_vs_in_ = vs_list.size();
        async_pw_ps_in_ = ps_list.size();
        async_pw_compiled_ = 0;
        async_pw_links_ = std::move(secondary_links);
        async_pw_done_flag_.store(false, std::memory_order_release);
        async_pw_stop_.store(false, std::memory_order_release);
        async_pw_running_.store(true, std::memory_order_release);

        uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
        uint32_t n_threads = std::min<uint32_t>({10u, max_jobs, uint32_t(work.size())});
        async_pw_thread_ = std::thread([this, wlist = std::move(work), n_threads]() {
            std::atomic<size_t> cursor{0};
            auto worker = [&] {
                for (;;) {
                    if (async_pw_stop_.load(std::memory_order_relaxed)) break;
                    size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
                    if (idx >= wlist.size()) break;
                    const auto& w = wlist[idx];
                    const char* profile = w.is_pixel ? "ps_5_0" : "vs_5_0";
                    ComPtr<ID3DBlob> code;
                    ComPtr<ID3DBlob> err;
                    HRESULT hr = D3DCompile(w.hlsl.data(), w.hlsl.size(), nullptr, nullptr, nullptr, "main", profile,
                                            D3DCOMPILE_OPTIMIZATION_LEVEL1, 0, &code, &err);
                    if (SUCCEEDED(hr) && code && code->GetBufferSize() > 0) {
                        std::lock_guard<std::mutex> lock(async_pw_mtx_);
                        async_pw_ready_.push_back(AsyncReadyShader{w.src_key, w.blob_hash, std::move(code)});
                    }
                    g_warmup_done.fetch_add(1u, std::memory_order_relaxed);
                }
            };
            std::vector<std::thread> pool;
            pool.reserve(n_threads > 1 ? n_threads - 1 : 0);
            for (uint32_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
            worker();
            for (auto& th : pool) th.join();
            async_pw_done_flag_.store(true, std::memory_order_release);
        });
        return;
    }

    size_t compiled = 0;
    if (!work.empty()) {
        g_warmup_active.store(true, std::memory_order_release);
        std::vector<ShaderPrewarmItem> sync_batch;
        sync_batch.reserve(work.size() + secondary_links.size());
        for (auto& w : work) sync_batch.push_back(ShaderPrewarmItem{w.src_key, w.is_pixel, std::move(w.hlsl)});
        compiled = CompileBatchParallel(sync_batch);
        for (const auto& [skey, bhash] : secondary_links) {
            auto bit = blobs_.find(bhash);
            if (bit != blobs_.end() && bit->second && !shader_src_.count(skey)) {
                shader_src_[skey] = bhash;
                if (cache_enabled_) {
                    std::lock_guard<std::mutex> lock(cache_lock_);
                    if (known_src_keys_.insert(skey).second) {
                        src_meta_entries_.push_back(SrcMetaEntry{skey, bhash});
                        meta_dirty_ = true;
                    }
                }
            }
        }
    }

    size_t deferred_built = BuildDeferredPsos();
    double ms = PerfMs(t0);
    g_warmup_elapsed_us.fetch_add(uint64_t(ms * 1000.0), std::memory_order_relaxed);
    g_warmup_active.store(false, std::memory_order_release);
    g_warmup_completed.store(true, std::memory_order_release);
    g_warmup_completed_ms.store(NowMonoMs(), std::memory_order_release);

    if (compiled > 0 || deferred_built > 0) {
        LOGR("d3d12: guest shader prewarm done in %.1f ms (vs_in=%zu, ps_in=%zu, compiled_new=%zu, deferred_psos=%zu, total_shaders=%zu)",
             ms, vs_list.size(), ps_list.size(), compiled, deferred_built, shader_cache_entries_.size());
        SaveCaches(false, presents_ == 0 || !frame_camera_.is_3d_gameplay);
    }
    PublishCacheStats();
}

void D3D12Backend::PrewarmCachedPsos() {
    if (!cache_enabled_ || cache_dir_.empty()) return;
    std::filesystem::path meta_path = PsoMetaPath();
    std::error_code ec;
    auto fsize = std::filesystem::file_size(meta_path, ec);
    if (ec || fsize < sizeof(PsoMetaHeader)) return;
    FILE* f = _wfopen(meta_path.c_str(), L"rb");
    if (!f) return;
    PsoMetaHeader hdr{};
    bool ok = std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == kPsoMetaMagic && hdr.version == kPsoMetaVersion &&
              hdr.sizeof_pso_key == sizeof(PsoKey) && hdr.src_count <= 65536u && hdr.pso_count <= 65536u;
    uint64_t expect = uint64_t(sizeof(PsoMetaHeader)) + uint64_t(hdr.src_count) * sizeof(SrcMetaEntry) +
                      uint64_t(hdr.pso_count) * sizeof(PsoKey);
    if (!ok || expect != fsize) {
        std::fclose(f);
        return;
    }
    std::vector<SrcMetaEntry> src_loaded(hdr.src_count);
    std::vector<PsoKey> pso_loaded(hdr.pso_count);
    if (hdr.src_count && std::fread(src_loaded.data(), sizeof(SrcMetaEntry), hdr.src_count, f) != hdr.src_count) ok = false;
    if (ok && hdr.pso_count && std::fread(pso_loaded.data(), sizeof(PsoKey), hdr.pso_count, f) != hdr.pso_count) ok = false;
    std::fclose(f);
    if (!ok) return;

    auto t0 = PerfClock::now();
    size_t restored_src = 0;
    for (const auto& e : src_loaded) {
        auto bit = blobs_.find(e.blob_hash);
        if (bit != blobs_.end() && bit->second) {
            shader_src_[e.src_key] = e.blob_hash;
            if (known_src_keys_.insert(e.src_key).second) src_meta_entries_.push_back(e);
            restored_src++;
        }
    }

    // Single-threaded prep: pre-compile point/sprite GS if needed before spawning workers
    bool need_point_gs = false, need_sprite_gs = false;
    for (const auto& k : pso_loaded) {
        if (k.topo == uint32_t(Topology::Points)) {
            if (k.sprite) need_sprite_gs = true;
            else need_point_gs = true;
        }
    }
    ID3DBlob* point_gs = nullptr;
    ID3DBlob* sprite_gs = nullptr;
    if (need_point_gs) {
        uint64_t gh = 0;
        point_gs = Compile(PointHlsl(), "main", "gs_5_0", gh);
    }
    if (need_sprite_gs) {
        uint64_t gh = 0;
        sprite_gs = Compile(SpriteHlsl(), "main", "gs_5_0", gh);
    }

    struct PrepItem {
        uint64_t hash = 0;
        PsoKey k{};
        ID3DBlob* vs = nullptr;
        ID3DBlob* ps = nullptr;
        ID3DBlob* gs = nullptr;
    };
    std::vector<PrepItem> items;
    items.reserve(pso_loaded.size());
    std::unordered_set<uint64_t> seen_hashes;
    for (const auto& k : pso_loaded) {
        uint64_t h = Hash(&k, sizeof(k));
        if (psos_.count(h) || !seen_hashes.insert(h).second) continue;
        auto vit = blobs_.find(k.vs);
        auto pit = blobs_.find(k.ps);
        if (vit == blobs_.end() || !vit->second || pit == blobs_.end() || !pit->second) {
            deferred_pso_keys_.push_back(k);
            continue;
        }
        ID3DBlob* gs = nullptr;
        if (k.topo == uint32_t(Topology::Points)) {
            gs = k.sprite ? sprite_gs : point_gs;
            if (!gs) continue;
        }
        items.push_back(PrepItem{h, k, vit->second.Get(), pit->second.Get(), gs});
    }
    if (items.empty()) {
        LOGR("d3d12: metadata restored (%zu src mappings, 0 PSOs to prewarm)", restored_src);
        return;
    }

    struct PrepOut {
        ComPtr<ID3D12PipelineState> pso;
        bool lib_hit = false;
        bool lib_miss = false;
    };
    std::vector<PrepOut> results(items.size());
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(items.size())});
    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= items.size()) break;
            const PrepItem& it = items[idx];
            D3D12_INPUT_ELEMENT_DESC el[16];
            uint32_t n = FillInputLayout(it.k, el);
            D3D12_GRAPHICS_PIPELINE_STATE_DESC d{};
            d.InputLayout = {el, n};
            FillPipelineDesc(it.k, it.vs, it.ps, d);
            if (it.gs) {
                d.GS = {it.gs->GetBufferPointer(), it.gs->GetBufferSize()};
                d.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
                d.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
                d.RasterizerState.FrontCounterClockwise = FALSE;
            }
            wchar_t wname[32];
            std::swprintf(wname, 32, L"draw_%016llX", (unsigned long long)it.hash);
            ComPtr<ID3D12PipelineState> pso;
            if (pso_lib_ && SUCCEEDED(pso_lib_->LoadGraphicsPipeline(wname, &d, IID_PPV_ARGS(&pso))) && pso) {
                results[idx].pso = std::move(pso);
                results[idx].lib_hit = true;
            } else if (SUCCEEDED(dev_->CreateGraphicsPipelineState(&d, IID_PPV_ARGS(&pso))) && pso) {
                results[idx].pso = std::move(pso);
                results[idx].lib_miss = true;
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n_threads > 1 ? n_threads - 1 : 0);
    for (uint32_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();

    size_t hits = 0, misses = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (!results[i].pso) continue;
        const PrepItem& it = items[i];
        psos_[it.hash] = results[i].pso;
        if (known_pso_keys_.insert(it.hash).second) pso_meta_entries_.push_back(it.k);
        if (results[i].lib_hit) {
            hits++;
            if (perf::Enabled()) perf::RecordPsoCacheHit();
        } else if (results[i].lib_miss) {
            misses++;
            if (pso_lib_) {
                wchar_t wname[32];
                std::swprintf(wname, 32, L"draw_%016llX", (unsigned long long)it.hash);
                if (SUCCEEDED(pso_lib_->StorePipeline(wname, results[i].pso.Get()))) {
                    pso_dirty_ = true;
                    cache_dirty_frame_ = presents_;
                }
            }
        }
    }
    LOGR("d3d12: startup prewarm done in %.1f ms (src=%zu, psos=%zu/%zu, hits=%zu, misses=%zu, threads=%u)",
         PerfMs(t0), restored_src, hits + misses, items.size(), hits, misses, n_threads);
}

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

constexpr float kUpscaledMin = 1.01f;  // host texels per console texel past rounding: the target is upscaled

ID3D12Resource* D3D12Backend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, bool box,
                                                DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    if (&t == draw_ds_) return nullptr;
    bool feedback = &t == draw_rt_;
    stages.rt[stage] = true;
    info.flags |= kTexTarget;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su;
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    // a pass shrinking it averages each tap over a console texel, else upscaled taps skip texels and ghost
    Target* rt = FindTarget(s.rt, false);
    float kx = float(t.w) / (t.gw * stages.k[stage]);
    float ky = float(t.h) / (t.gh * stages.k[stage]);
    float k = std::max(kx, ky);
    if (!t.depth && box && k > kUpscaledMin && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    if (ext_) ext_->Sampled(d, &t, 0, info);
    sv.Format = t.depth ? kDepthRead : t.fmt;
    // the console reads the pixels it is about to overwrite: give the draw a copy
    if (feedback) return Feedback(t);
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    info.kind = kTex2D;
    return t.res.Get();
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.res && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

// false when the texture could not be made, its entry dropped
bool D3D12Backend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    RetireTex(tx);
    tx = Tex{};
    tx.d = d;
    tx.fmt = HostFormat(fi.host);
    bool bc = fi.compressed;
    uint32_t w = d.width;
    uint32_t h = d.height;
    tx.levels = d.levels;
    if (bc && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    D3D12_RESOURCE_DESC td{};
    td.Dimension = d.depth > 1 ? D3D12_RESOURCE_DIMENSION_TEXTURE3D : D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    td.Width = w;
    td.Height = h;
    td.DepthOrArraySize = UINT16(d.cube ? 6 : d.depth);
    td.MipLevels = UINT16(tx.levels);
    td.Format = tx.fmt;
    td.SampleDesc.Count = 1;
    D3D12_RESOURCE_ALLOCATION_INFO ai = dev_->GetResourceAllocationInfo(0, 1, &td);
    if (ai.SizeInBytes > 0 && ai.SizeInBytes <= kTexSlabMaxAlloc) {
        uint32_t slab_id = UINT32_MAX;
        uint64_t slab_off = 0;
        if (AllocTexSlab(ai.SizeInBytes, ai.Alignment, slab_id, slab_off)) {
            if (SUCCEEDED(dev_->CreatePlacedResource(tex_slabs_[slab_id].heap.Get(), slab_off, &td,
                                                     D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                                     IID_PPV_ARGS(&tx.res))) &&
                tx.res) {
                tx.slab_id = slab_id;
                tx.slab_off = slab_off;
                tx.slab_size = ai.SizeInBytes;
                tx.needs_aliasing_barrier = true;
                return true;
            }
            FreeSlabRange(slab_id, slab_off, ai.SizeInBytes);
        }
    }
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&tx.res)))) {
        textures_.erase(key);
        return false;
    }
    return true;
}

void CopyLevelRows(uint8_t* out, const D3D12_PLACED_SUBRESOURCE_FOOTPRINT& fp, UINT rows, UINT64 row_size,
                   const std::vector<uint8_t>& px, uint32_t pitch) {
    uint32_t slices = fp.Footprint.Depth;
    size_t src_rows = pitch ? px.size() / pitch / std::max(slices, 1u) : 0;
    for (uint32_t z = 0; z < slices; z++) {
        for (uint32_t y = 0; y < rows; y++) {
            uint8_t* dst = out + (size_t(z) * rows + y) * fp.Footprint.RowPitch;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, row_size));
            } else {
                std::memset(dst, 0, size_t(row_size));
            }
        }
    }
}

void D3D12Backend::UploadTextureLevel(Tex& tx, uint32_t f, uint32_t l, const std::vector<uint8_t>& px,
                                      uint32_t pitch) {
    D3D12_RESOURCE_DESC rd = tx.res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    uint32_t sub = f * tx.levels + l;
    dev_->GetCopyableFootprints(&rd, sub, 1, 0, &fp, &rows, &row_size, &bytes);
    Alloc a = Upload(bytes, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    CopyLevelRows(a.cpu, fp, rows, row_size, px, pitch);
    fp.Offset = a.off;
    D3D12_TEXTURE_COPY_LOCATION dl{tx.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    dl.SubresourceIndex = sub;
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint = fp;
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p,
                                 const uint32_t* colours, bool same) {
    if (tx.needs_aliasing_barrier) {
        D3D12_RESOURCE_BARRIER ab{};
        ab.Type = D3D12_RESOURCE_BARRIER_TYPE_ALIASING;
        ab.Aliasing.pResourceBefore = nullptr;
        ab.Aliasing.pResourceAfter = tx.res.Get();
        cl_->ResourceBarrier(1, &ab);
        tx.needs_aliasing_barrier = false;
    }
    D3D12_RESOURCE_STATES st = same ? D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE : D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_COPY_DEST);
    uint32_t faces = d.cube ? 6 : 1;
    for (uint32_t f = 0; f < faces; f++) {
        for (uint32_t l = 0; l < tx.levels; l++) {
            uint32_t pitch;
            upload_px_.clear();
            DecodeLevel(d, l, f, p, colours, upload_px_, pitch);
            if (ext_) ext_->Decoded(d, fi, f, l, upload_px_, pitch, tx.flags);
            UploadTextureLevel(tx, f, l, upload_px_, pitch);
        }
    }
    Transition(tx.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

void FillTextureView(const Tex& tx, const TextureDesc& d, D3D12_SHADER_RESOURCE_VIEW_DESC& sv) {
    sv.Format = tx.fmt;
    if (d.cube) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURECUBE;
        sv.TextureCube.MipLevels = tx.levels;
    } else if (d.depth > 1) {
        sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE3D;
        sv.Texture3D.MipLevels = tx.levels;
    } else {
        sv.Texture2D.MipLevels = tx.levels;
    }
}

// a P8 texture's palette: its colours, their address (part of the texture's key) and their hash, all 0 without one
struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

// a P8 texture is decoded with the stage's palette: 256 colours, fewer by the size code in the top two bits
void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B;          // D3DFMT_P8
    constexpr uint32_t kPaletteCommon = 0;     // D3DPalette: Common, its top two bits the size code
    constexpr uint32_t kPaletteData = 4;       // D3DPalette: Data, physical address of the colours
    constexpr uint32_t kPaletteSizeShift = 30;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + kPaletteData));
    uint32_t size_code = kernel::R32(header + kPaletteCommon) >> kPaletteSizeShift;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = Hash(palette.colours, sizeof(palette.colours));
}

// a texture in guest memory: made again when its layout changed, uploaded again when its bytes did
ID3D12Resource* D3D12Backend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                               DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = uint64_t(palette.va) << 32 | d.data;
    const uint32_t* colours = palette.va ? palette.colours : nullptr;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return nullptr;
    // cheap change check once per frame, or immediately when a mid-frame LockRect bumped DirtyEpoch
    uint64_t epoch = DirtyEpoch(d.data);
    if (tx.frame != presents_ + 1 || !same || tx.epoch != epoch || tx.palette != palette.hash) {
        tx.frame = presents_ + 1;
        tx.epoch = epoch;
        tx.palette = palette.hash;
        const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
        auto perf_t = PerfClock::now();
        uint64_t sig = MemSig(d.data, total) ^ epoch ^ palette.hash;
        g_perf.sig += PerfMs(perf_t);
        if (sig != tx.sig || !same) {
            PerfScope perf_up{g_perf.texup};
            g_perf.texups++;
            g_perf.texup_bytes += total;
            tx.sig = sig;
            UploadTexture(tx, d, fi, p, colours, same);
            tx.pack_gen = 0;
        }
    }
    if (tx.pack_gen != texturedumper::Generation()) LatchPackKey(tx, d, fi, colours);
    if (tx.pack_key) LatchPackImage(tx);
    const Tex& drawn = tx.swap ? *tx.swap : tx;
    FillTextureView(drawn, d, stages.sv[stage]);
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    if (ext_) ext_->Sampled(d, nullptr, tx.flags, info);
    return drawn.res.Get();
}

// after new bytes or a texture setting change: the name the pack and the dumps know the bytes by
void D3D12Backend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    tx.pack_gen = texturedumper::Generation();
    tx.swap = nullptr;
    uint64_t key = texturedumper::Key(d, fi, p, colours);
    texturedumper::Dump(key, d, p, colours);
    // dumping alone keys the bytes too: the pack image is not drawn then
    tx.pack_key = texturedumper::Replacing() ? key : 0;
}

// the pack image for tx's bytes once it has loaded; textures with the same bytes share its GPU copy
void D3D12Backend::LatchPackImage(Tex& tx) {
    auto it = pack_textures_.find(tx.pack_key);
    if (it == pack_textures_.end()) {
        texturedumper::Image img;
        texturedumper::Lookup got = texturedumper::Take(tx.pack_key, img);
        if (got == texturedumper::Lookup::Loading) return;
        if (got == texturedumper::Lookup::None) {
            tx.pack_key = 0;
            return;
        }
        it = pack_textures_.emplace(tx.pack_key, Tex{}).first;
        CreatePackTexture(it->second, img);
    }
    if (it->second.res) tx.swap = &it->second;
    tx.pack_key = 0;
}

void D3D12Backend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.fmt = img.format;
    r.levels = uint32_t(img.levels.size());
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(r.fmt, img.width, img.height);
    td.MipLevels = UINT16(r.levels);
    if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&r.res)))) {
        LOGE("texture pack: a %ux%u image could not be made", img.width, img.height);
        return;
    }
    for (uint32_t l = 0; l < r.levels; l++) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_COPY_DEST;
    Transition(r.res.Get(), st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
}

// the pack's files changed: each image is made again when next drawn; Generation moved on, so every texture lets
// go of its old copy before it draws
void D3D12Backend::ReleasePackTextures() {
    for (auto& entry : pack_textures_) CurrentFrame().garbage.push_back(entry.second.res);
    pack_textures_.clear();
}

// Paletted, YUV and block-compressed formats cannot be GPU render targets, and a swizzled texture's Morton layout
// only matches a target of the exact same dimensions (linear aliases such as MSAA resolve proxies may scale).
bool CanSampleAsTarget(const TextureDesc& d, const FormatInfo& fi, const Target& t) {
    constexpr uint32_t kFmtP8 = 0x0B;
    constexpr uint32_t kFmtYuy2 = 0x24;
    constexpr uint32_t kFmtUyvy = 0x25;
    if (d.cube || d.depth != 1 || fi.compressed) return false;
    if (d.format == kFmtP8 || d.format == kFmtYuy2 || d.format == kFmtUyvy) return false;
    if (!d.linear && (d.width != t.gw || d.height != t.gh)) return false;
    return true;
}

ID3D12Resource* D3D12Backend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    D3D12_SHADER_RESOURCE_VIEW_DESC& sv = stages.sv[stage];
    info = {};
    sv = {};
    stages.rt[stage] = false;
    stages.k[stage] = 1;
    stages.wide[stage] = 0;
    sv.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
    sv.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
    sv.Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    sv.Texture2D.MipLevels = 1;
    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return nullptr;
    const FormatInfo& fi = Format(d.format);
    info.kind = TextureKind(d);
    info.rect = d.linear;

    // rendered by the GPU: sample the target itself; guest texture data loaded over a freed target's memory is not it
    uint64_t alt = 0;
    bool box = true;
    if (ext_) ext_->Sample(d.data, fi.depth, stage, alt, stages.k[stage], box);
    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height) | alt);
    if (tit != targets_.end()) {
        Target& t = tit->second;
        bool compat = CanSampleAsTarget(d, fi, t);
        bool overwritten = !t.depth && (TargetStale(d.data) || d.levels > 1 || !compat) && LatchCpuWrite(t);
        if (!compat || overwritten) {
            if ((overwritten || TargetStale(d.data)) && &t != draw_rt_ && &t != draw_ds_ && &t != bound_rt_ &&
                &t != bound_ds_) {
                ReleaseTarget(tit);
            }
            return BindGuestTexture(s, stage, d, fi, stages);
        }
        return BindTargetTexture(s, stage, d, t, box, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}

// D3DTEXF: 1 point, 2 linear, 3 anisotropic
constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;
// D3DTADDRESS values the samplers test
constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;

D3D12_SAMPLER_DESC StageSampler(const State& s, int i, const DrawTextures& stages, bool clamp, uint32_t aniso) {
    D3D12_SAMPLER_DESC sd = {};
    const auto& t = s.tss[size_t(i)];
    uint32_t mag = t[kTssMagFilter];
    uint32_t min = t[kTssMinFilter];
    uint32_t mip = t[kTssMipFilter];
    auto lin = [](uint32_t f) { return f >= kTexfLinear; };
    D3D12_FILTER_TYPE fmin = lin(min) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmag = lin(mag) ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    D3D12_FILTER_TYPE fmip = mip == kTexfLinear ? D3D12_FILTER_TYPE_LINEAR : D3D12_FILTER_TYPE_POINT;
    sd.Filter = D3D12_FILTER(fmin << 4 | fmag << 2 | fmip);
    bool anisotropic = min == kTexfAnisotropic || mag == kTexfAnisotropic;
    uint32_t an = anisotropic ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
    // forced only where the title filters across mip levels and the texture has them
    if (aniso && lin(min) && mip && stages.sv[i].Texture2D.MipLevels > 1 && !stages.info[i].shadow) an = aniso;
    if (an > 1) {
        sd.Filter = D3D12_FILTER_ANISOTROPIC;
        sd.MaxAnisotropy = std::min<uint32_t>(an, 16);
    }
    // clamp: this stage's output coordinates genuinely lie in 0..1 without matrix/program scrolling or texgen
    sd.AddressU = Address(clamp && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
    sd.AddressV = Address(clamp && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
    sd.AddressW = Address(t[kTssAddressW]);
    // the title can ask past the range the hardware takes
    sd.MipLODBias = std::clamp(Bits(t[kTssMipLodBias]), D3D12_MIP_LOD_BIAS_MIN, D3D12_MIP_LOD_BIAS_MAX);
    sd.MinLOD = float(t[kTssMaxMipLevel]);
    sd.MaxLOD = mip ? D3D12_FLOAT32_MAX : sd.MinLOD;
    Color(t[kTssBorderColor], sd.BorderColor);
    if (stages.info[i].shadow) {
        // the console tests texel OP r, D3D12 tests r OP texel; with both reversed (g_reversed_depth) it is the same OP
        sd.Filter = lin(min) || lin(mag) ? D3D12_FILTER_COMPARISON_MIN_MAG_LINEAR_MIP_POINT
                                         : D3D12_FILTER_COMPARISON_MIN_MAG_MIP_POINT;
        sd.ComparisonFunc = Cmp(s.rs[kRsShadowFunc]);
        sd.MaxAnisotropy = 0;
    }
    return sd;
}

uint32_t D3D12Backend::EnsureStageSamplers(const State& s, const DrawTextures& stages, uint8_t clamp_mask) {
    D3D12_SAMPLER_DESC sd[4];
    uint32_t aniso = app::Get().aniso;
    for (int i = 0; i < 4; i++) sd[i] = StageSampler(s, i, stages, ((clamp_mask >> i) & 1u) != 0, aniso);
    uint64_t key = Hash(sd, sizeof(sd));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;
    if (smp_used_ + 4 > kSamplerCount) {
        samplers_.clear();
        smp_used_ = 0;
    }
    uint32_t base = smp_used_;
    smp_used_ += 4;
    for (int i = 0; i < 4; i++) dev_->CreateSampler(&sd[i], Cpu(smp_heap_.Get(), base + i, smp_inc_));
    samplers_[key] = base;
    return base;
}

uint32_t SimpleState(const State& s, uint32_t method) {
    return s.simple[method >> 2];
}

constexpr uint32_t kQuadVertices = 6;  // a quad drawn as two triangles

DrawShaders ClassifyShaders(const State& s, const Assembled& a, uint32_t count) {
    DrawShaders sh;
    // a shader made from a declaration alone (no program) is the fixed function pipeline on those inputs
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    // up to a quad with no depth test: it may be a pass over the whole target, see QuadHlsl; points never are
    bool points = a.topology == Topology::Points;
    sh.quad = count <= kQuadVertices && !s.rs[kRsZEnable] && !points;
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    sh.sprite = points && sh.prog && s.rs[kRsPointSpriteEnable];
    if (!sh.prog) sh.fk = MakeFixedKey(s);
    return sh;
}

// the program's hash is cached in the guest shader object
void EnsureProgramHash(const State& s) {
    if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
}

// vertex shader cache key salts
constexpr uint64_t kDeclarationSalt = 0x10000;    // fixed function seed, above the 16 bit register mask
constexpr uint64_t kPretransformedSalt = 0x5A5A;  // screen space fixed function vertices, apart from untransformed
constexpr uint64_t kQuadSalt = 0xC3C30000;        // the QuadHlsl variant, apart from the plain shader
constexpr uint64_t kSpriteSalt = 0x3C3C0000;      // the SpriteSizeHlsl variant

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (sh.quad) vkey ^= kQuadSalt;
    if (sh.sprite) vkey ^= kSpriteSalt;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    return vkey;
}

// a point sprite's program hands its point size to SpriteHlsl in tc3, whose coordinates the sprite makes
std::string SpriteSizeHlsl(std::string s) {
    const char* tc3 = "    o.tc3 = oT3;\n";
    size_t at = s.find(tc3);
    if (at == std::string::npos) {
        LOGE("d3d12: a vertex shader no longer fits SpriteSizeHlsl");
        return s;
    }
    s.replace(at, std::strlen(tc3), "    o.tc3 = oPts;\n");
    return s;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
    if (sh.prog) {
        std::string src = VertexProgramHlsl(s.vs->program, a.regs, a.decode);
        return sh.sprite ? SpriteSizeHlsl(std::move(src)) : src;
    }
    return FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
}

// sets sh.vh and sh.vs_code, compiling the shader on a cache miss
void D3D12Backend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit == shader_src_.end() && async_pw_running_.load(std::memory_order_acquire)) {
        DrainAsyncPrewarm(false);
        vit = shader_src_.find(sh.vkey);
    }
    if (vit != shader_src_.end()) {
        sh.vs_code = blobs_[vit->second].Get();
        sh.vh = vit->second;
        if (disk_blob_pending_.erase(sh.vh) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    sh.vs_code = Compile(sh.quad ? QuadHlsl(std::move(src)) : src, "main", "vs_5_0", sh.vh);
    shader_src_[sh.vkey] = sh.vh;
    if (cache_enabled_ && sh.vs_code) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        if (known_src_keys_.insert(sh.vkey).second) {
            src_meta_entries_.push_back(SrcMetaEntry{sh.vkey, sh.vh});
            meta_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
        if (!sh.prog && known_fixed_vs_recipes_.insert(sh.vkey).second) {
            fixed_vs_recipes_.push_back(FixedVsRecipe{sh.vkey, a.decode, sh.fk, a.regs, uint8_t(a.pretransformed),
                                                      uint8_t(sh.quad), 0u});
            recipes_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
    }
}

bool D3D12Backend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < 4; i++) stages.res[i] = BindTexture(s, i, stages);
    }
    // textures may have recorded copies that unbound the targets or moved them out of their target states
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    if (bound_rt_) Transition(bound_rt_->res.Get(), bound_rt_->state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    if (bound_ds_) Transition(bound_ds_->res.Get(), bound_ds_->state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
    return true;
}

constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;

// sets sh.ph and sh.ps_code, compiling the shader on a cache miss
void D3D12Backend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    // pixel shaders share the map with vertex shaders, the salt keeps their keys apart
    uint64_t key = sh.pkey ^ kPixelKeySalt;
    auto pit = shader_src_.find(key);
    if (pit == shader_src_.end() && async_pw_running_.load(std::memory_order_acquire)) {
        DrainAsyncPrewarm(false);
        pit = shader_src_.find(key);
    }
    if (pit != shader_src_.end()) {
        sh.ps_code = blobs_[pit->second].Get();
        sh.ph = pit->second;
        if (disk_blob_pending_.erase(sh.ph) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return;
    }
    sh.ps_code = Compile(PixelHlsl(pk), "main", "ps_5_0", sh.ph);
    shader_src_[key] = sh.ph;
    if (cache_enabled_ && sh.ps_code) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        if (known_src_keys_.insert(key).second) {
            src_meta_entries_.push_back(SrcMetaEntry{key, sh.ph});
            meta_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
        if (known_pixel_ps_recipes_.insert(key).second) {
            pixel_ps_recipes_.push_back(PixelRecipe{key, pk});
            recipes_dirty_ = true;
            cache_dirty_frame_ = presents_;
        }
    }
}

void KeyBlend(const State& s, PsoKey& k) {
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) {
        k.src = SimpleState(s, kMSrcBlend);
        k.dst = SimpleState(s, kMDestBlend);
        k.op = SimpleState(s, kMBlendOp);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    // console ARGB bytes to D3D12 RGBA bits
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
}

constexpr uint32_t kZUseW = 2;  // D3DZB_USEW

bool OffsetsPolygons(const State& s, Topology topology) {
    return topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable);
}

// polygon offset slopes are per console pixel, an upscaled target's pixels are smaller
float HostSlopeScale(const State& s, const Target* ds) {
    float sc = ds ? std::sqrt((float(ds->w) / ds->gw) * (float(ds->h) / ds->gh)) : 1.0f;
    return Bits(SimpleState(s, kMSlopeScale)) * sc;
}

void D3D12Backend::KeyDepthStencil(const State& s, const Assembled& a, PsoKey& k) {
    k.zen = s.rs[kRsZEnable] != 0;
    if (k.zen) {
        k.zwrite = SimpleState(s, kMZWriteEnable) != 0;
        k.zfunc = SimpleState(s, kMZFunc);
    }
    k.sten = s.rs[kRsStencilEnable] != 0;
    if (k.sten) {
        k.sfunc = SimpleState(s, kMStencilFunc);
        k.smask = SimpleState(s, kMStencilMask) & 0xFF;
        k.swmask = SimpleState(s, kMStencilWriteMask) & 0xFF;
        k.sfail = s.rs[kRsStencilFail];
        k.szfail = SimpleState(s, kMStencilZFail);
        k.spass = SimpleState(s, kMStencilPass);
    }
    // polygon offset: the slope here, toward the camera is up on reversed depth; the units are in ReversedDepthHlsl
    if (OffsetsPolygons(s, a.topology)) k.zslope = -HostSlopeScale(s, bound_ds_);
}

void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k) {
    uint32_t cull = s.rs[kRsCullMode];
    k.cull = cull != 0 && a.topology == Topology::Triangles;
    k.ccw = cull == kCullCw;  // culling clockwise leaves counter clockwise as the front
    k.fill = s.rs[kRsFillMode];
}

void D3D12Backend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; r++) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | uint32_t(e.buffer) << 8 | uint32_t(e.offset) << 16;
        }
    }
    k.topo = uint32_t(a.topology);
    k.has_rt = bound_rt_ != nullptr;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? bound_rt_->fmt : 0;
    KeyBlend(s, k);
    if (k.has_ds) KeyDepthStencil(s, a, k);
    KeyRasterizer(s, a, k);
}

// alpha test off: compare always, in Cmp() minus 1 terms like the enabled test
constexpr float kAlphaTestAlways = float(D3D12_COMPARISON_FUNC_ALWAYS - 1);

// D3DRS_FOGTABLEMODE values
constexpr uint32_t kFogTableNone = 0;
constexpr float kFogTableLinear = 3.0f;

// table mode none: oFog is the vertex blend factor (program output or fixed-function specular alpha), passed on as
// linear fog from 1 to 0
void FillFogConstants(const State& s, bool /*vertex_program*/, DrawConstants& c) {
    if (!s.rs[kRsFogEnable]) return;
    if (s.rs[kRsFogTableMode] == kFogTableNone) {
        c.fog[0] = 1.0f;
        c.fog[1] = 0.0f;
        c.fog[2] = 0.0f;
        c.fog[3] = kFogTableLinear;
        return;
    }
    c.fog[0] = Bits(s.rs[kRsFogStart]);
    c.fog[1] = Bits(s.rs[kRsFogEnd]);
    c.fog[2] = Bits(s.rs[kRsFogDensity]);
    c.fog[3] = float(s.rs[kRsFogTableMode]);
}

void FillSurfaceConstants(const State& s, GuestExtent size, DrawConstants& c) {
    c.surf[0] = float(size.w);
    c.surf[1] = float(size.h);
    c.surf[2] = 1.0f / s.zscale;
    Color(s.rs[kRsFogColor], c.fog_color);
    c.misc[0] = float(SimpleState(s, kMAlphaRef) & 0xFF);
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(Cmp(SimpleState(s, kMAlphaFunc)) - 1) : kAlphaTestAlways;
    c.misc[2] = float(Cmp(s.rs[kRsShadowFunc]) - 1);
    c.misc[3] = s.rs[kRsSpecularEnable] ? 1.0f : 0.0f;
}

void FillCombinerConstants(const State& s, DrawConstants& c) {
    for (int i = 0; i < 8; i++) {
        Color(SimpleState(s, kMPsConstant0 + i * 4), c.pc[i * 2]);
        Color(SimpleState(s, kMPsConstant1 + i * 4), c.pc[i * 2 + 1]);
    }
    Color(SimpleState(s, kMPsFinalConstant0), c.pc[16]);
    Color(SimpleState(s, kMPsFinalConstant1), c.pc[17]);
    Color(s.rs[kRsTextureFactor], c.tfactor);
}

constexpr float kGlowBoxTexels = 3.0f;  // console texels across the box each wide tap averages

void D3D12Backend::FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c) {
    c.texsize[i][0] = float(d.width);
    c.texsize[i][1] = float(d.height);
    if (!stages.rt[i]) return;
    float k = stages.k[i];
    // a 3 console texel box per tap keeps the console chain's glow width and brightness
    if (stages.wide[i] > 0) {
        float n = std::ceil(kGlowBoxTexels * stages.wide[i] * 0.5f);
        c.spread[i][0] = kGlowBoxTexels / (n * float(d.width) * k);
        c.spread[i][1] = kGlowBoxTexels / (n * float(d.height) * k);
        c.spread[i][2] = n;
    }
}

void D3D12Backend::FillTextureConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages,
                                        DrawConstants& c) {
    for (int i = 0; i < 4; i++) {
        TextureDesc d;
        if (s.textures[size_t(i)] && Describe(s.textures[size_t(i)], d)) FillTexelConstants(i, d, stages, c);
        if (stages.rt[i]) {
            c.rtshift_x[i] = RenderTargetShiftX(s, sh);
            c.rtshift_y[i] = RenderTargetShiftY(s, sh);
        }
        const auto& t = s.tss[size_t(i)];
        c.bump[i][0] = Bits(t[kTssBumpEnvMat00]);
        c.bump[i][1] = Bits(t[kTssBumpEnvMat01]);
        c.bump[i][2] = Bits(t[kTssBumpEnvMat10]);
        c.bump[i][3] = Bits(t[kTssBumpEnvMat11]);
        c.bumpl[i][0] = Bits(t[kTssBumpEnvLScale]);
        c.bumpl[i][1] = Bits(t[kTssBumpEnvLOffset]);
    }
}

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) {
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
        }
    }
}

// HLSL mul(row vector, matrix) with column major packing wants the transpose
void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
    }
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++) {
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3;
            int r2 = (r + 2) % 3;
            int c1 = (col + 1) % 3;
            int c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
    }
}

// D3DTRANSFORMSTATETYPE indices into s.transforms
constexpr size_t kTsView = 2;
constexpr size_t kTsProjection = 3;
constexpr size_t kTsTexture0 = 16;
constexpr size_t kTsWorld = 256;

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c) {
    uint32_t gw = size.w;
    uint32_t gh = size.h;
    // world, view, projection, then the viewport inside the target
    float wv[16];
    float wvp[16];
    MatMul(s.transforms[kTsWorld].data(), s.transforms[kTsView].data(), wv);
    MatMul(wv, s.transforms[kTsProjection].data(), wvp);
    const auto& v = s.viewport;
    float sx = float(v.w) / gw;
    float sy = float(v.h) / gh;
    float ox = (2.0f * v.x + v.w) / gw - 1;
    float oy = 1 - (2.0f * v.y + v.h) / gh;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    // normals take the inverse transpose of the upper 3x3
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[kTsTexture0 + size_t(t)].data(), c.tm[t]);
}

// D3DLIGHT8 as floats: Type, Diffuse[4], Specular[4], Ambient[4], Position[3], Direction[3], Range, Falloff,
// Attenuation0 to 2, Theta, Phi
constexpr int kLightFloats = 26;
constexpr int kLightDiffuse = 1;
constexpr int kLightSpecular = 5;
constexpr int kLightAmbient = 9;
constexpr int kLightPosition = 13;
constexpr int kLightDirection = 16;
constexpr int kLightRange = 19;
constexpr int kLightFalloff = 20;
constexpr int kLightAttenuation0 = 21;
constexpr int kLightAttenuation1 = 22;
constexpr int kLightAttenuation2 = 23;
constexpr int kLightTheta = 24;
constexpr int kLightPhi = 25;

void LightToView(const std::array<uint32_t, kLightFloats>& l, const float* vm, float (&o)[7][4]) {
    float f[kLightFloats];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[kLightDiffuse + j];
        o[1][j] = f[kLightSpecular + j];
        o[2][j] = f[kLightAmbient + j];
    }
    const float* pos = f + kLightPosition;
    const float* dir = f + kLightDirection;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[kLightRange];
    o[4][3] = f[kLightFalloff];
    o[5][0] = f[kLightAttenuation0];
    o[5][1] = f[kLightAttenuation1];
    o[5][2] = f[kLightAttenuation2];
    o[6][0] = std::cos(f[kLightTheta] * 0.5f);
    o[6][1] = std::cos(f[kLightPhi] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    // lights to view space
    const float* vm = s.transforms[kTsView].data();
    for (int i = 0; i < 8; i++) {
        if (!((fk.types >> (i * 2)) & 3)) continue;
        LightToView(s.lights[size_t(i)], vm, c.lt[i]);
    }
}

// a w buffer's clip range in the units of a draw's clip w
struct WRange {
    float near_w;
    float far_w;
};

// the projection's near and far clip w as D3DDevice_SetTransform finds them
WRange ProjectionWRange(const float* m) {
    float m33 = m[10];
    float m34 = m[11];
    float m43 = m[14];
    float m44 = m[15];
    if (m33 == m34 || m33 == 0) return {0, 1};
    return {m44 - m43 / m33 * m34, (m44 - m43) / (m33 - m34) * m34 + m44};
}

// NV097_SET_CLIP_MIN and MAX in buffer units, sent by D3DDevice_SetDepthClipPlanes
constexpr uint32_t kMClipMin = 0x394;
constexpr uint32_t kMClipMax = 0x398;
constexpr float kFallbackNear = 1.0f / 65536;  // of the far w, when no range is known

// Fixed function clip w is the host's view depth over the projection's range; a program's is in buffer units up to
// zscale, its near end the clip minimum the title sent
WRange DrawWRange(const State& s, bool program) {
    WRange r{0, s.zscale};
    if (!program) {
        r = ProjectionWRange(s.transforms[kTsProjection].data());
    } else if (SimpleState(s, kMClipMax)) {
        r.near_w = Bits(SimpleState(s, kMClipMin));
    }
    if (r.near_w <= 0 || r.near_w >= r.far_w) r.near_w = r.far_w * kFallbackNear;
    return r;
}

// ReversedDepthHlsl's zparams: x the w buffer's scale (0 for a z buffer), y its far w, z the polygon offset in units of
// the clip w for a w buffer, of depth for a z buffer
void D3D12Backend::FillDepthConstants(const State& s, const DrawShaders& sh, const PsoKey& k, DrawConstants& c) const {
    bool offset = OffsetsPolygons(s, Topology(k.topo));
    float units = offset ? Bits(SimpleState(s, kMDepthOffset)) : 0;
    if (s.rs[kRsZEnable] != kZUseW) {
        c.zparams[2] = units / s.zscale;
        return;
    }
    WRange r = DrawWRange(s, sh.prog);
    c.zparams[0] = r.near_w / (r.far_w - r.near_w);
    c.zparams[1] = r.far_w;
    c.zparams[2] = sh.prog ? units : units * r.far_w / s.zscale;
}

// a fresh copy of the draw's vertex constants, kept as the last upload
uint8_t* D3D12Backend::UploadVertexConstants(const State& s) {
    Alloc vc = Upload(sizeof(s.vsc), 256);
    std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
    std::memcpy(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    last_vsc_gpu_ = vc.gpu;
    return vc.cpu;
}

void D3D12Backend::UploadConstants(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k,
                                   const DrawTextures& stages, GuestExtent size, DrawConstants& c) {
    // the extension edits the uploaded copy, so its draws always get their own
    bool same = !ext_ && last_vsc_gpu_ && !std::memcmp(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
    uint8_t* vsc = same ? nullptr : UploadVertexConstants(s);
    FillSurfaceConstants(s, size, c);
    // points: host pixels per console pixel, also keeps them off the far edge pull out of screen passes
    if (k.topo == uint32_t(Topology::Points)) c.surf[3] = TargetScale();
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    if (ext_) ext_->Constants(reinterpret_cast<float(*)[4]>(vsc), c.ext, bound_rt_, k.blend ? k.src : 1);
    FillDepthConstants(s, sh, k, c);
    FillTextureConstants(s, sh, stages, c);
    // 3D-only sub-pixel Halton jitter for temporal upscalers (never applied to 2D UI, shadow maps, quads, or FMVs)
    if (bound_rt_ && bound_ds_ && bound_rt_->gw == guest_w_ && bound_rt_->gh == guest_h_ && !sh.quad &&
        !a.pretransformed) {
        if (!frame_jitter_latched_) {
            frame_jitter_latched_ = true;
            frame_camera_ = has_queued_camera_ ? queued_camera_ : QueryCamera();
            frame_jitter_active_ = false;
            frame_jitter_x_ = 0.0f;
            frame_jitter_y_ = 0.0f;
            if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
                u->BeginFrame(render_w_, render_h_, vp_w_, vp_h_, frame_camera_, frame_jitter_active_, frame_jitter_x_,
                              frame_jitter_y_);
            }
        }
        if (frame_jitter_active_ && render_w_ > 0 && render_h_ > 0) {
            c.jitter[0] = +2.0f * frame_jitter_x_ / float(render_w_);
            c.jitter[1] = -2.0f * frame_jitter_y_ / float(render_h_);
        }
    }
    if (sh.fixed_transform) {
        FillTransformConstants(s, size, c);
        FillLightConstants(s, sh.fk, c);
    }
    if (!last_dc_gpu_ || std::memcmp(&last_dc_, &c, sizeof(c))) {
        Alloc dc = Upload(sizeof(DrawConstants), 256);
        std::memcpy(dc.cpu, &c, sizeof(c));
        last_dc_ = c;
        last_dc_gpu_ = dc.gpu;
    }
    if (last_vsc_gpu_ != binds_.vsc) cl_->SetGraphicsRootConstantBufferView(0, last_vsc_gpu_);
    if (last_dc_gpu_ != binds_.dc) cl_->SetGraphicsRootConstantBufferView(1, last_dc_gpu_);
    binds_.vsc = last_vsc_gpu_;
    binds_.dc = last_dc_gpu_;
}

void D3D12Backend::CaptureTextures(const State& s, const DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        ID3D12Resource* res = stages.res[i];
        TextureDesc d;
        if (!s.textures[size_t(i)] || !Describe(s.textures[size_t(i)], d)) continue;
        bool tg = stages.rt[i];
        fprintf(cap_, " | t%d %08X fmt %X %ux%u%s%s", i, d.data, d.format, d.width, d.height, tg ? " target" : "",
                res ? "" : " unbound");
        if (res && !tg && stages.info[i].kind == kTex2D && cap_seen_.insert(d.data).second) {
            cap_tex_.push_back({res, stages.sv[i].Format, d.data, d.width, d.height});
        }
    }
}

// s.vsc holds the 192 vertex shader constants in hardware order: D3D register + 96
constexpr int kVsConstants = 192;
constexpr int kVsConstantBias = 96;

void D3D12Backend::CaptureInputs(const State& s, const Assembled& a, const DrawConstants& c) {
    fprintf(cap_, "\n     verts");
    uint32_t n = 0;
    for (int r = 0; r < 16; r++) n += (a.regs >> r) & 1;
    for (size_t v = 0; v < std::min<size_t>(4, n ? a.vertices.size() / (n * 4) : 0); v++) {
        fprintf(cap_, " [");
        for (uint32_t k = 0; k < n * 4; k++) fprintf(cap_, " %g", a.vertices[v * n * 4 + k]);
        fprintf(cap_, " ]");
    }
    for (int r = 0; r < kVsConstants; r++) {
        const auto& v = s.vsc[r];
        if (v[0] || v[1] || v[2] || v[3]) {
            fprintf(cap_, "\n     c%d %g %g %g %g", r - kVsConstantBias, v[0], v[1], v[2], v[3]);
        }
    }
    fprintf(cap_, "\n     pc");
    for (size_t r = 0; r < std::size(c.pc); r++) {
        fprintf(cap_, " (%.3f %.3f %.3f %.3f)", c.pc[r][0], c.pc[r][1], c.pc[r][2], c.pc[r][3]);
    }
}

// the draw's line: its state, then its textures
void D3D12Backend::CaptureDraw(const State& s, uint32_t prim, uint32_t count, const PsoKey& k, const DrawConstants& c,
                               const DrawTextures& stages) {
    fprintf(cap_,
            "%04u draw rt %08X ds %08X prim %u count %u vs %08X ps %08X blend %u %X %X zen %u %X zwrite %u "
            "zbias %d %.2f cull %u cw %X c0 %.3f %.3f %.3f %.3f",
            cap_i_++, s.rt.data, bound_ds_ ? s.zs.data : 0, prim, count, s.vs_handle, s.ps ? s.ps->handle : 0, k.blend,
            k.src, k.dst, k.zen, k.zfunc, k.zwrite, k.zbias, k.zslope, k.cull, k.wmask, c.pc[0][0], c.pc[0][1],
            c.pc[0][2], c.pc[0][3]);
    CaptureTextures(s, stages);
}

// small draws: their inputs and constants; then ends the draw's line
void D3D12Backend::EndDrawCapture(const State& s, const Assembled& a, uint32_t count, const DrawConstants& c) {
    if (count <= kQuadVertices) CaptureInputs(s, a, c);
    fputc('\n', cap_);
}

// each shader once, as translated
void D3D12Backend::CaptureShader(const char* kind, uint64_t key, const std::string& src) {
    if (!cap_sh_.insert(key).second) return;
    char name[48];
    snprintf(name, sizeof(name), "%s_%016llX.hlsl", kind, (unsigned long long)key);
    if (FILE* f = _wfopen((cap_dir_ / name).c_str(), L"w")) {
        fwrite(src.data(), 1, src.size(), f);
        fclose(f);
    }
    fprintf(cap_, "     %s\n", name);
}

void D3D12Backend::CaptureShaders(const State& s, const Assembled& a, const DrawShaders& sh, const PixelKey& pk) {
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    CaptureShader("vs", sh.vkey, sh.quad ? QuadHlsl(std::move(src)) : src);
    CaptureShader("ps", sh.pkey, PixelHlsl(pk));
}

D3D12_SRV_DIMENSION NullViewDimension(uint8_t kind) {
    if (kind == kTexCube) return D3D12_SRV_DIMENSION_TEXTURECUBE;
    if (kind == kTex3D) return D3D12_SRV_DIMENSION_TEXTURE3D;
    return D3D12_SRV_DIMENSION_TEXTURE2D;
}

// Per stage (4 bits each, input register 1..15, 0 when transformed or unwritten): the vertex input register an NV2A
// vertex program copies straight into oT0..oT3.xy without scaling, scrolling, swizzling, negation, or projection.
uint16_t PassthroughTexcoords(const std::vector<uint32_t>& prog) {
    auto field = [](const uint32_t* t, int sub, int bit, int len) -> uint32_t {
        return (t[sub] >> bit) & ((1u << len) - 1u);
    };
    bool bad[4] = {};
    uint8_t wrote_xy[4] = {};
    int src_reg[4] = {-1, -1, -1, -1};
    for (size_t n = 0; n + 4 <= prog.size(); n += 4) {
        const uint32_t* t = &prog[n];
        uint32_t mac = field(t, 1, 21, 4);
        uint32_t ilu = field(t, 1, 25, 3);
        uint32_t omask = field(t, 3, 12, 4);
        bool use_ilu = field(t, 3, 2, 1) == 1u;
        if (omask && field(t, 3, 11, 1) && ((use_ilu && ilu) || (!use_ilu && mac && mac != 13u))) {
            uint32_t o = field(t, 3, 3, 8) & 0xFu;
            if (o >= 9u && o <= 12u) {
                uint32_t s = o - 9u;
                bool is_mov = use_ilu ? (ilu == 1u) : (mac == 1u);
                uint32_t mux = use_ilu ? field(t, 3, 28, 2) : field(t, 2, 26, 2);
                uint32_t neg = use_ilu ? field(t, 2, 10, 1) : field(t, 1, 8, 1);
                uint32_t sw0 = use_ilu ? field(t, 2, 8, 2) : field(t, 1, 6, 2);
                uint32_t sw1 = use_ilu ? field(t, 2, 6, 2) : field(t, 1, 4, 2);
                uint32_t sw2 = use_ilu ? field(t, 2, 4, 2) : field(t, 1, 2, 2);
                uint32_t sw3 = use_ilu ? field(t, 2, 2, 2) : field(t, 1, 0, 2);
                uint32_t vin = field(t, 1, 9, 4);
                bool ok = is_mov && mux == 2u && neg == 0u && vin >= 1u && vin <= 15u &&
                          (!(omask & 8u) || sw0 == 0u) && (!(omask & 4u) || sw1 == 1u) &&
                          (!(omask & 2u) || sw2 == 2u) && (!(omask & 1u) || sw3 == 3u) &&
                          (src_reg[s] < 0 || src_reg[s] == int(vin));
                if (!ok) {
                    bad[s] = true;
                } else {
                    src_reg[s] = int(vin);
                    wrote_xy[s] |= uint8_t(omask & 0xCu);
                }
            }
        }
        if (field(t, 3, 0, 1)) break;
    }
    uint16_t out = 0;
    for (int s = 0; s < 4; ++s) {
        if (!bad[s] && wrote_xy[s] == 0xCu && src_reg[s] > 0) {
            out |= uint16_t(uint32_t(src_reg[s]) << (s * 4));
        }
    }
    return out;
}

// Bitmask of non-position float2 vertex input registers whose coordinates all lie in 0..1 on a small draw.
uint16_t UnitTexcoordRegs(const Assembled& a) {
    constexpr float kLo = -1e-4f;
    constexpr float kHi = 1.0001f;
    constexpr uint32_t kSmallDrawVertices = 4096;  // most vertices a small draw has
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > kSmallDrawVertices) return 0;
    uint16_t mask = 0;
    constexpr int kPositionRegister = 0;  // D3DVSDE_POSITION; 2D sprites send x, y in pixels as FLOAT2
    for (int r = kPositionRegister + 1; r < 16; r++) {
        const VertexElement& e = a.elements[size_t(r)];
        if (!(a.regs >> r & 1) || e.format != DXGI_FORMAT_R32G32_FLOAT) continue;
        const VertexBuffer& vb = a.buffers[e.buffer];
        if (!vb.src || !vb.stride || uint64_t(a.vertex_count) * vb.stride > vb.bytes) continue;
        bool unit = true;
        for (uint32_t v = 0; v < a.vertex_count; v++) {
            float uv[2];
            std::memcpy(uv, vb.src + size_t(v) * vb.stride + e.offset, sizeof(uv));
            if (!(uv[0] >= kLo && uv[0] <= kHi && uv[1] >= kLo && uv[1] <= kHi)) {
                unit = false;
                break;
            }
        }
        if (unit) mask |= uint16_t(1u << r);
    }
    return mask;
}

// UnitTexcoordRegs only changes stages that wrap
bool AnyStageWraps(const State& s) {
    for (const auto& t : s.tss) {
        if (t[kTssAddressU] == kTaddressWrap || t[kTssAddressV] == kTaddressWrap) return true;
    }
    return false;
}

uint8_t StageClampMask(const State& s, const Assembled& a, const DrawShaders& sh, uint16_t pass_tc) {
    if (!AnyStageWraps(s)) return 0;
    uint16_t unit_regs = UnitTexcoordRegs(a);
    if (!unit_regs) return 0;
    uint8_t mask = 0;
    if (sh.prog) {
        if (sh.sprite) return 0;
        for (int i = 0; i < 4; ++i) {
            uint32_t r = (pass_tc >> (i * 4)) & 0xFu;
            if (r && ((unit_regs >> r) & 1u)) mask |= uint8_t(1u << i);
        }
        return mask;
    }
    for (int i = 0; i < 4; ++i) {
        const auto& t = s.tss[size_t(i)];
        bool transformed = !a.pretransformed && (((t[kTssTexCoordIndex] >> 16) & 7u) || (t[kTssTextureTransformFlags] & 7u));
        uint32_t r = 9u + (t[kTssTexCoordIndex] & 3u);
        if (!transformed && ((unit_regs >> r) & 1u)) mask |= uint8_t(1u << i);
    }
    return mask;
}

// the first slot of the stages' four views, made only when this frame has not made the same set yet
uint32_t D3D12Backend::EnsureViewSet(const DrawTextures& stages) {
    if (view_sets_frame_ != frame_) {
        view_sets_.clear();
        view_sets_frame_ = frame_;
    }
    uint64_t key = Hash(stages.sv, sizeof(stages.sv), Hash(stages.res, sizeof(stages.res)));
    auto it = view_sets_.find(key);
    if (it != view_sets_.end()) return it->second;
    uint32_t slot = AllocSrvSlots(4);
    for (int i = 0; i < 4; i++) {
        dev_->CreateShaderResourceView(stages.res[i], &stages.sv[i], Cpu(srv_heap_.Get(), slot + i, srv_inc_));
    }
    view_sets_[key] = slot;
    return slot;
}

// a stage without a texture gets a null view of its kind; the samplers read the views after
void D3D12Backend::SetTextureViewsAndSamplers(const State& s, const Assembled& a, const DrawShaders& sh,
                                              DrawTextures& stages) {
    for (int i = 0; i < 4; i++) {
        if (stages.res[i]) continue;
        stages.sv[i].ViewDimension = NullViewDimension(stages.info[i].kind);
        stages.sv[i].Format = DXGI_FORMAT_B8G8R8A8_UNORM;
    }
    uint32_t views = EnsureViewSet(stages);
    if (views != binds_.views) cl_->SetGraphicsRootDescriptorTable(2, Gpu(srv_heap_.Get(), views, srv_inc_));
    binds_.views = views;
    uint16_t pass_tc = 0;
    if (sh.prog && s.vs) {
        auto [it, inserted] = vs_passthrough_tc_.emplace(s.vs->hash, uint16_t(0));
        if (inserted) it->second = PassthroughTexcoords(s.vs->program);
        pass_tc = it->second;
    }
    uint32_t samplers = EnsureStageSamplers(s, stages, StageClampMask(s, a, sh, pass_tc));
    if (samplers != binds_.samplers) cl_->SetGraphicsRootDescriptorTable(3, Gpu(smp_heap_.Get(), samplers, smp_inc_));
    binds_.samplers = samplers;
}

// viewport covers the target, the guest viewport is in the shader; scissor clips to it
void D3D12Backend::SetViewportScissor(const State& s, GuestExtent size) {
    float W = float(bound_rt_ ? bound_rt_->w : bound_ds_->w);
    float H = float(bound_rt_ ? bound_rt_->h : bound_ds_->h);
    D3D12_VIEWPORT vp{0, 0, W, H, 0, 1};
    float sc_x = size.w ? (W / float(size.w)) : 1.0f;
    float sc_y = size.h ? (H / float(size.h)) : 1.0f;
    LONG x0 = LONG(s.viewport.x * sc_x);
    LONG y0 = LONG(s.viewport.y * sc_y);
    LONG x1 = LONG((s.viewport.x + s.viewport.w) * sc_x);
    LONG y1 = LONG((s.viewport.y + s.viewport.h) * sc_y);
    if (s.scissor_count) {
        x0 = std::max(x0, LONG(s.scissors[0] * sc_x));
        y0 = std::max(y0, LONG(s.scissors[1] * sc_y));
        x1 = std::min(x1, LONG(s.scissors[2] * sc_x));
        y1 = std::min(y1, LONG(s.scissors[3] * sc_y));
    }
    D3D12_RECT rect{std::clamp<LONG>(x0, 0, LONG(W)), std::clamp<LONG>(y0, 0, LONG(H)),
                    std::clamp<LONG>(x1, 0, LONG(W)), std::clamp<LONG>(y1, 0, LONG(H))};
    bool same = binds_.rasterizer && !std::memcmp(&vp, &binds_.viewport, sizeof(vp)) &&
                !std::memcmp(&rect, &binds_.scissor, sizeof(rect));
    if (same) return;
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &rect);
    binds_.rasterizer = true;
    binds_.viewport = vp;
    binds_.scissor = rect;
}

void D3D12Backend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    uint32_t ref = SimpleState(s, kMStencilRef) & 0xFF;
    if (binds_.output && !std::memcmp(bf, binds_.blend, sizeof(bf)) && ref == binds_.stencil) return;
    cl_->OMSetBlendFactor(bf);
    cl_->OMSetStencilRef(ref);
    binds_.output = true;
    std::memcpy(binds_.blend, bf, sizeof(bf));
    binds_.stencil = ref;
}

D3D_PRIMITIVE_TOPOLOGY PrimitiveTopology(const Assembled& a) {
    if (a.topology == Topology::Points) return D3D_PRIMITIVE_TOPOLOGY_POINTLIST;
    if (a.topology == Topology::Lines) {
        return a.strip ? D3D_PRIMITIVE_TOPOLOGY_LINESTRIP : D3D_PRIMITIVE_TOPOLOGY_LINELIST;
    }
    return a.strip ? D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP : D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST;
}

void D3D12Backend::UploadVertexBuffers(const Assembled& a) {
    D3D12_VERTEX_BUFFER_VIEW vbv[16];
    for (uint32_t i = 0; i < a.buffer_count; i++) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        std::memcpy(vb.cpu, b.src, b.bytes);
        vbv[i] = {vb.gpu, b.bytes, b.stride};
    }
    cl_->IASetVertexBuffers(0, a.buffer_count, vbv);
}

void D3D12Backend::DrawGeometry(const Assembled& a) {
    UploadVertexBuffers(a);
    D3D_PRIMITIVE_TOPOLOGY topology = PrimitiveTopology(a);
    if (topology != binds_.topology) cl_->IASetPrimitiveTopology(topology);
    binds_.topology = topology;
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2 : 4);
        Alloc ib = Upload(ibytes, 4);
        std::memcpy(ib.cpu, a.index_src, ibytes);
        D3D12_INDEX_BUFFER_VIEW ibv{ib.gpu, ibytes, a.index16 ? DXGI_FORMAT_R16_UINT : DXGI_FORMAT_R32_UINT};
        cl_->IASetIndexBuffer(&ibv);
        cl_->DrawIndexedInstanced(a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        cl_->DrawInstanced(a.draw_count, 1, 0, 0);
    }
}

// calls the extension's EndDraw on every return from Draw once made
struct DrawEnd {
    Extension* e;
    ~DrawEnd() {
        if (e) e->EndDraw();
    }
};

// Assemble, timed and counted
bool D3D12Backend::AssembleDraw(const State& s, uint32_t prim, uint32_t start, uint32_t count,
                                const uint8_t* indices, Assembled& a) {
    bool assembled;
    {
        PerfScope perf_assemble{g_perf.assemble};
        assembled = Assemble(s, prim, start, count, indices, a);
    }
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    return assembled;
}

bool D3D12Backend::EnsureQueries() {
    if (query_counts_) return true;
    D3D12_QUERY_HEAP_DESC qd{D3D12_QUERY_HEAP_TYPE_OCCLUSION, kQueries, 0};
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
    D3D12_RESOURCE_DESC bd = BufferDesc(uint64_t(kQueries) * sizeof(uint64_t));
    void* p = nullptr;
    bool made = SUCCEEDED(dev_->CreateQueryHeap(&qd, IID_PPV_ARGS(&query_heap_))) &&
                SUCCEEDED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                        nullptr, IID_PPV_ARGS(&query_rb_))) &&
                SUCCEEDED(query_rb_->Map(0, nullptr, &p));
    if (!made) {
        LOG_FIRST(1, "d3d12: no occlusion queries, visibility tests stay pending");
        return false;
    }
    query_counts_ = static_cast<const uint64_t*>(p);
    return true;
}

// a draw while the title counts visible pixels gets an occlusion query of its own, kNoQuery otherwise
uint32_t D3D12Backend::BeginCountedDraw(const State& s) {
    if (!s.simple[kMCountEnable >> 2] || !EnsureQueries()) return kNoQuery;
    uint32_t query = query_next_++ % kQueries;
    cl_->BeginQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    return query;
}

void D3D12Backend::EndCountedDraw(uint32_t query) {
    if (query == kNoQuery) return;
    cl_->EndQuery(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query);
    uint64_t at = uint64_t(query) * sizeof(uint64_t);
    cl_->ResolveQueryData(query_heap_.Get(), D3D12_QUERY_TYPE_OCCLUSION, query, 1, query_rb_.Get(), at);
    counted_.push_back({query, SamplesPerPixel()});
}

// the console counts its own pixels: the bound target's scale and multisampling come out
float D3D12Backend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1;
    float area = float(t->w) * float(t->h) / (float(t->gw) * float(t->gh));
    return area * float(t->res->GetDesc().SampleDesc.Count);
}

// reports whose draws the GPU has finished, written as the console's GPU writes them: time, count, then 0 for done
void D3D12Backend::DeliverReports() {
    constexpr uint32_t kTime = 0;
    constexpr uint32_t kTimeHigh = 4;
    constexpr uint32_t kCount = 8;
    constexpr uint32_t kStatus = 12;
    uint64_t done = fence_->GetCompletedValue();
    while (!reports_.empty() && reports_.front().fence <= done) {
        const Report& r = reports_.front();
        double pixels = 0;
        for (const Query& q : r.queries) pixels += double(query_counts_[q.index]) / q.samples_per_pixel;
        kernel::W32(r.va + kTime, uint32_t(presents_));
        kernel::W32(r.va + kTimeHigh, 0);
        kernel::W32(r.va + kCount, uint32_t(std::lround(pixels)));
        std::atomic_thread_fence(std::memory_order_release);
        kernel::W32(r.va + kStatus, 0);
        reports_.pop_front();
    }
}

constexpr uint32_t kPointList = 1;   // D3DPT_POINTLIST
constexpr uint32_t kTopDisable = 1;  // the XDK's D3DTOP_DISABLE
constexpr int kSpriteStage = 3;

// a program's point sprites under the fixed function stages: the XDK builds their combiners from stage 3 alone,
// the stage with the sprite's coordinates; a pixel shader reads t3 itself. SpriteStageZero disables stage 3.
bool SpriteOnStage3(const State& s, uint32_t prim) {
    bool prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    bool stage3 = s.tss[kSpriteStage][kTssColorOp] != kTopDisable;
    return prim == kPointList && prog && !s.ps && s.rs[kRsPointSpriteEnable] && stage3;
}

// stage 3 drawn as stage 0, the only stage
State SpriteStageZero(const State& s) {
    State moved = s;
    moved.tss[0] = s.tss[kSpriteStage];
    moved.textures[0] = s.textures[kSpriteStage];
    moved.palettes[0] = s.palettes[kSpriteStage];
    for (int i = 1; i < 4; i++) {
        moved.tss[i][kTssColorOp] = kTopDisable;
        moved.tss[i][kTssAlphaOp] = kTopDisable;
        moved.textures[i] = 0;
    }
    return moved;
}

void D3D12Backend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (SpriteOnStage3(s, prim)) {
        Draw(SpriteStageZero(s), prim, start, count, indices);
        return;
    }
    PerfScope perf_draw{g_perf.draw};
    g_perf.draws++;
    if (cap_) CapStep(s.rt);
    if (DepthCopy(s)) return;
    DrawEnd draw_end{ext_};
    if (ext_) ext_->BeginDraw(s);
    Assembled& a = asm_;
    if (!AssembleDraw(s, prim, start, count, indices, a)) return;
    if (!BindTargets(s)) return;
    if (ext_ && ext_->Bound(*this, s, bound_rt_, bound_ds_, a.pretransformed) && !BindTargets(s)) return;

    // vertex shader
    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    EnsureVertexShader(s, a, sh);

    // stage textures, then the pixel shader made for them
    DrawTextures stages;
    if (!BindStageTexturesAndTargets(s, stages)) return;
    PixelKey pk = MakePixelKey(s, stages.info);
    pk.quad = sh.quad;
    sh.pkey = Hash(&pk, sizeof(pk));
    EnsurePixelShader(pk, sh);
    if (!sh.vs_code || !sh.ps_code) return;

    // pipeline
    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite;
    ID3D12PipelineState* pso = EnsurePipeline(k, sh.vs_code, sh.ps_code);
    if (!pso) return;
    if (ext_) binds_ = {};  // the extension may set anything
    if (pso != binds_.pso) cl_->SetPipelineState(pso);
    binds_.pso = pso;

    // constants
    GuestExtent size;
    SurfaceSize(bound_rt_ ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    UploadConstants(s, a, sh, k, stages, size, c);
    if (ext_) binds_ = {};

    if (cap_) {
        CaptureDraw(s, prim, count, k, c, stages);
        EndDrawCapture(s, a, count, c);
        CaptureShaders(s, a, sh, pk);
    }

    // texture views and samplers, viewport and scissor, blend factor and stencil reference
    SetTextureViewsAndSamplers(s, a, sh, stages);
    SetViewportScissor(s, size);
    SetBlendFactorStencilRef(s);

    // geometry, counted while the title runs a visibility test
    uint32_t query = BeginCountedDraw(s);
    DrawGeometry(a);
    EndCountedDraw(query);
}

// a guest rect scaled to the target and clamped to it
D3D12_RECT ScaledRect(const Target& t, int x0, int y0, int x1, int y1) {
    float sc_x = float(t.w) / t.gw;
    float sc_y = float(t.h) / t.gh;
    return {std::clamp<LONG>(LONG(x0 * sc_x), 0, t.w), std::clamp<LONG>(LONG(y0 * sc_y), 0, t.h),
            std::clamp<LONG>(LONG(x1 * sc_x), 0, t.w), std::clamp<LONG>(LONG(y1 * sc_y), 0, t.h)};
}

// rs: the rects buffer, reused across targets
void D3D12Backend::ClearTarget(Target& t, const State& s, const ClearArgs& c, std::vector<D3D12_RECT>& rs) {
    rs.clear();
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; i++) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * sizeof(r), sizeof(r));
            rs.push_back(ScaledRect(t, r[0], r[1], r[2], r[3]));
        }
    } else {
        const auto& v = s.viewport;
        rs.push_back(ScaledRect(t, int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h)));
    }
    if (t.depth) {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        D3D12_CLEAR_FLAGS cf = D3D12_CLEAR_FLAGS(((c.flags & kClearZ) ? D3D12_CLEAR_FLAG_DEPTH : 0) |
                                                 ((c.flags & kClearStencil) ? D3D12_CLEAR_FLAG_STENCIL : 0));
        float reversed = 1 - std::clamp(c.z, 0.0f, 1.0f);
        cl_->ClearDepthStencilView(Cpu(dsv_heap_.Get(), t.view, dsv_inc_), cf, reversed, UINT8(c.stencil),
                                   UINT(rs.size()), rs.data());
    } else {
        // pixels the CPU wrote before this clear go in first, a later upload would paint over the clear
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
        float col[4];
        Color(c.color, col);
        for (int i = 0; t.range != 1 && i < 3; i++) col[i] /= t.range;
        // D3DCLEAR_TARGET_R/G/B/A are bits 4 to 7, D3D12's write mask has the same order
        uint8_t mask = uint8_t((c.flags & kClearTarget) >> 4);
        if (mask == D3D12_COLOR_WRITE_ENABLE_ALL) {
            cl_->ClearRenderTargetView(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), col, UINT(rs.size()), rs.data());
        } else {
            ClearChannels(t, col, mask, rs);
        }
    }
    t.drawn = true;
}

// ClearChannels' pipeline for the target format and channel mask, kept in blit_psos_; null when it can't be made
ID3D12PipelineState* D3D12Backend::EnsureClearPipeline(DXGI_FORMAT rtv, uint8_t mask) {
    uint64_t seed = uint64_t(rtv) << 8 | mask;
    uint64_t key = Hash(kClearHlsl, std::strlen(kClearHlsl), seed);
    auto& pso = blit_psos_[key];
    if (pso) return pso.Get();
    uint64_t h;
    ID3DBlob* vs = Compile(kClearHlsl, "vs", "vs_5_0", h);
    ID3DBlob* ps = Compile(kClearHlsl, "psmain", "ps_5_0", h);
    if (!vs || !ps) return nullptr;
    D3D12_GRAPHICS_PIPELINE_STATE_DESC d = FullScreenPipelineDesc(vs, ps, rtv);
    d.BlendState.RenderTarget[0].RenderTargetWriteMask = mask;
    wchar_t wname[32];
    std::swprintf(wname, 32, L"clear_%016llX", (unsigned long long)key);
    if (!CreateOrLoadPso(wname, d, pso)) return nullptr;
    return pso.Get();
}

// a clear of some colour channels: drawn over each rect writing only those
void D3D12Backend::ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<D3D12_RECT>& rs) {
    ID3D12PipelineState* pso = EnsureClearPipeline(t.fmt, mask);
    if (!pso) {
        LOG_FIRST(4, "d3d12: channel clear pipeline failed, mask %X", mask);
        return;
    }
    SetBlitTarget(Cpu(rtv_heap_.Get(), t.view, rtv_inc_), t.w, t.h);
    Alloc cb = Upload(256, 256);
    std::memcpy(cb.cpu, col, 4 * sizeof(float));
    uint32_t slot = AllocSrvSlots(1);
    for (const D3D12_RECT& r : rs) {
        cl_->RSSetScissorRects(1, &r);
        binds_ = {};
        DrawFullScreen(pso, cb.gpu, slot);
    }
}

void D3D12Backend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                         uint32_t stencil) {
    PerfScope perf_clear{g_perf.clear};
    if (cap_) {
        CapStep(s.rt);
        fprintf(cap_, "%04u clear rt %08X ds %08X flags %X color %08X z %.3f\n", cap_i_++, s.rt.data, s.zs.data, flags,
                color, z);
    }
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    uint32_t gw;
    uint32_t gh;
    SurfaceSize(rt ? s.rt : s.zs, gw, gh);
    std::vector<D3D12_RECT> rs;
    ClearArgs c{.count = count, .rects = rects, .flags = flags, .color = color, .z = z, .stencil = stencil};
    for (Target* t : {rt, ds}) {
        if (t) ClearTarget(*t, s, c, rs);
    }
}

// CopyRects' guest lists: src_rects RECTs, dst_points POINTs, all int32
constexpr uint32_t kGuestRectBytes = 16;
constexpr uint32_t kRectLeft = 0;
constexpr uint32_t kRectTop = 4;
constexpr uint32_t kRectRight = 8;
constexpr uint32_t kRectBottom = 12;
constexpr uint32_t kGuestPointBytes = 8;
constexpr uint32_t kPointX = 0;
constexpr uint32_t kPointY = 4;

struct GuestRect {
    int32_t left;
    int32_t top;
    int32_t right;
    int32_t bottom;
};

struct GuestPoint {
    int32_t x;
    int32_t y;
};

GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * kGuestRectBytes;
    GuestRect g;
    g.left = int32_t(kernel::R32(r + kRectLeft));
    g.top = int32_t(kernel::R32(r + kRectTop));
    g.right = int32_t(kernel::R32(r + kRectRight));
    g.bottom = int32_t(kernel::R32(r + kRectBottom));
    return g;
}

GuestPoint ReadGuestPoint(uint32_t points, uint32_t i) {
    uint32_t p = points + i * kGuestPointBytes;
    GuestPoint g;
    g.x = int32_t(kernel::R32(p + kPointX));
    g.y = int32_t(kernel::R32(p + kPointY));
    return g;
}

// a drawn copy's rect in guest pixels: the source corners and where it lands
struct DrawnRect {
    float x0 = 0;
    float y0 = 0;
    float x1 = 0;
    float y1 = 0;
    float dx = 0;
    float dy = 0;
};

// without dst_points the rect lands where it is
DrawnRect ReadDrawnRect(uint32_t src_rects, uint32_t dst_points, uint32_t i) {
    GuestRect g = ReadGuestRect(src_rects, i);
    DrawnRect r;
    r.x0 = float(g.left);
    r.y0 = float(g.top);
    r.x1 = float(g.right);
    r.y1 = float(g.bottom);
    r.dx = r.x0;
    r.dy = r.y0;
    if (dst_points) {
        GuestPoint p = ReadGuestPoint(dst_points, i);
        r.dx = float(p.x);
        r.dy = float(p.y);
    }
    return r;
}

// a guest coordinate read as unsigned, times the host scale
UINT ScaleUnsigned(int32_t v, float sc) { return UINT(uint32_t(v) * sc); }

// a drawn copy's taps round down a ratio a hair over a whole number
constexpr float kTapsSlack = 1e-3f;

// one Blit per rect: for formats that differ
void D3D12Backend::CopyByDraw(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                              Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), dst_t.view, rtv_inc_);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    float gw = src_t.gw * l.kx, gh = src_t.gh * l.ky;  // the source in the guest pixels the rects use
    float src_sx = float(src_t.w) / gw;
    float src_sy = float(src_t.h) / gh;
    float dst_sx = float(dst_t.w) / dst_t.gw;
    float dst_sy = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        float whole_w = std::min(gw, float(dst_t.gw));
        float whole_h = std::min(gh, float(dst_t.gh));
        DrawnRect r{.x0 = 0, .y0 = 0, .x1 = whole_w, .y1 = whole_h};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        D3D12_VIEWPORT vp{r.dx * dst_sx, r.dy * dst_sy, (r.x1 - r.x0) * dst_sx, (r.y1 - r.y0) * dst_sy, 0, 1};
        LONG right = std::min(LONG(vp.TopLeftX + vp.Width), LONG(dst_t.w));
        LONG bottom = std::min(LONG(vp.TopLeftY + vp.Height), LONG(dst_t.h));
        D3D12_RECT scissor{LONG(vp.TopLeftX), LONG(vp.TopLeftY), right, bottom};
        if (scissor.right <= scissor.left || scissor.bottom <= scissor.top) continue;
        cl_->RSSetViewports(1, &vp);
        cl_->RSSetScissorRects(1, &scissor);
        binds_ = {};
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(std::max(src_sx / dst_sx, src_sy / dst_sy), 1.0f) - kTapsSlack));
        float mul = 1 / dst_t.range;
        BlitOptions o{.alpha = true, .taps = taps, .mul = mul, .rtv = dst_t.fmt};
        Blit(src_res, src_t.fmt, uv, o);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

// one CopyTextureRegion per rect, clamped to both targets
void D3D12Backend::CopyByRegion(const Target& src_t, ID3D12Resource* src_res, D3D12_RESOURCE_STATES& src_state,
                                Target& dst_t, const CopyList& l) {
    Transition(src_res, src_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    Transition(dst_t.res.Get(), dst_t.state, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{dst_t.res.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{src_res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    float dst_sx = float(dst_t.w) / dst_t.gw;
    float dst_sy = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; i++) {
        D3D12_BOX b{0, 0, 0, std::min(src_t.w, dst_t.w), std::min(src_t.h, dst_t.h), 1};
        uint32_t dx = 0;
        uint32_t dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            b.left = ScaleUnsigned(r.left, dst_sx);
            b.top = ScaleUnsigned(r.top, dst_sy);
            b.right = std::min(ScaleUnsigned(r.right, dst_sx), src_t.w);
            b.bottom = std::min(ScaleUnsigned(r.bottom, dst_sy), src_t.h);
            dx = b.left;
            dy = b.top;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = ScaleUnsigned(p.x, dst_sx);
                dy = ScaleUnsigned(p.y, dst_sy);
            }
        }
        if (b.right <= b.left || b.bottom <= b.top || dx >= dst_t.w || dy >= dst_t.h) continue;
        b.right = std::min<UINT>(b.right, b.left + dst_t.w - dx);
        b.bottom = std::min<UINT>(b.bottom, b.top + dst_t.h - dy);
        cl_->CopyTextureRegion(&dl, dx, dy, 0, &sl, &b);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void D3D12Backend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                        uint32_t dst_points, float src_kx, float src_ky) {
    PerfScope perf_copy{g_perf.copy};
    Target* src_t = FindTarget(src, false);
    if (cap_) {
        const char* from = "memory";
        if (src_t) from = src_t->drawn ? "target" : "idle target";
        fprintf(cap_, "%04u copy %08X %s to %08X\n", cap_i_++, src.data, from, dst.data);
    }
    // pixels the CPU made: the copy happens in memory, textures and targets pick it up from there
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "d3d12: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Resolve(*src_t);
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    CopyList l{.count = count, .src_rects = src_rects, .dst_points = dst_points, .kx = src_kx, .ky = src_ky};
    if (src_t->fmt != dst_t->fmt || src_kx != 1 || src_ky != 1) {
        // formats or scales differ: drawn across
        CopyByDraw(*src_t, src_t->res.Get(), src_t->state, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, src_t->res.Get(), src_t->state, *dst_t, l);
    if (cap_) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_copy_%08X", cap_i_, dst_t->data);
        CapSave(*dst_t, name);
    }
}

void D3D12Backend::ResizeSwap() {
    HWND hwnd = static_cast<HWND>(app::Window());
    if (!hwnd || IsIconic(hwnd)) return;
    RECT rc;
    if (!GetClientRect(hwnd, &rc)) return;
    if (rc.right <= rc.left || rc.bottom <= rc.top) return;
    uint32_t w = uint32_t(rc.right - rc.left);
    uint32_t h = uint32_t(rc.bottom - rc.top);
    if (w == bb_w_ && h == bb_h_) return;
    Flush();
    for (auto& f : frames_) {
        if (f.fence) WaitFence(f.fence);
    }
    for (auto& b : bb_) b.Reset();
    HRESULT hr =
        swap_->ResizeBuffers(kFrames, w, h, DXGI_FORMAT_B8G8R8A8_UNORM, swap_flags_);
    if (FAILED(hr)) {
        HRESULT reason = dev_ ? dev_->GetDeviceRemovedReason() : S_OK;
        LOGE("d3d12: ResizeBuffers(%ux%u) failed (hr=0x%08lX, removed=0x%08lX)", w, h, (unsigned long)hr,
             (unsigned long)reason);
        return;
    }
    CreateBackBufferViews();
    bb_w_ = w;
    bb_h_ = h;
    // Keep the scene extents until ApplySettings() after this frame is presented.
    // It detects the resize, waits for GPU use, then rebuilds targets and upscaler history.
}

void D3D12Backend::FinishCapture(const Surface& front) {
    CapStep(Surface{});
    if (Target* f = FindTarget(front, false)) CapSave(*f, "final");
    for (auto& t : cap_tex_) {
        char name[32];
        snprintf(name, sizeof(name), "tex_%08X", t.data);
        D3D12_RESOURCE_STATES st = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
        CapSave({.res = t.res.Get(), .state = &st, .fmt = t.fmt, .w = t.w, .h = t.h}, name);
    }
    fclose(cap_);
    cap_ = nullptr;
    cap_tex_.clear();
    LOGI("d3d12: frame captured to %s", cap_dir_.string().c_str());
}

void D3D12Backend::StartCapture() {
    SYSTEMTIME tm;
    GetLocalTime(&tm);
    char stamp[32];
    snprintf(stamp, sizeof(stamp), "%02u%02u%02u", tm.wHour, tm.wMinute, tm.wSecond);
    std::error_code ec;
    cap_dir_ = std::filesystem::weakly_canonical(app::ExeDir() / diag::CaptureDir() / stamp, ec);
    std::filesystem::create_directories(cap_dir_, ec);
    cap_ = _wfopen((cap_dir_ / "frame.txt").c_str(), L"w");
    cap_i_ = cap_rt_ = 0;
    cap_seen_.clear();
    cap_sh_.clear();
}

// ramp_ holds the red, green and blue ramps, 256 entries each
constexpr int kRampRed = 0;
constexpr int kRampGreen = 256;
constexpr int kRampBlue = 512;

void D3D12Backend::UploadGammaRamp() {
    constexpr uint32_t kRampBytes = 256 * 4;  // one BGRA texel per ramp entry
    ramp_dirty_ = false;
    Alloc a = Upload(kRampBytes + D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT, D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT);
    bool identity = true;
    for (int i = 0; i < 256; i++) {
        uint8_t* p = a.cpu + i * 4;
        p[0] = ramp_[kRampBlue + i];
        p[1] = ramp_[kRampGreen + i];
        p[2] = ramp_[kRampRed + i];
        p[3] = 255;
        identity &= ramp_[kRampRed + i] == i && ramp_[kRampGreen + i] == i && ramp_[kRampBlue + i] == i;
    }
    gamma_ = !identity;
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_COPY_DEST);
    D3D12_TEXTURE_COPY_LOCATION dl{lut_.Get(), D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    D3D12_TEXTURE_COPY_LOCATION sl{a.res, D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    sl.PlacedFootprint.Offset = a.off;
    sl.PlacedFootprint.Footprint = {DXGI_FORMAT_B8G8R8A8_UNORM, 256, 1, 1, kRampBytes};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
}

void D3D12Backend::BlitFrame(Target& t) {
    // 16:9 when the console reports a widescreen display, else 4:3
    bool wide = app::Widescreen();
    float aspect = wide ? 16.0f / 9.0f : 4.0f / 3.0f;
    float w = float(bb_w_);
    float h = float(bb_h_);
    float vw = std::min(w, h * aspect);
    float vh = vw / aspect;
    float uv[4] = {0, 0, 1, 1};
    D3D12_VIEWPORT vp{(w - vw) / 2, (h - vh) / 2, vw, vh, 0, 1};
    D3D12_RECT scissor{0, 0, LONG(bb_w_), LONG(bb_h_)};
    cl_->RSSetViewports(1, &vp);
    cl_->RSSetScissorRects(1, &scissor);
    binds_ = {};
    Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    Blit(t.res.Get(), t.fmt, uv, {.gamma = gamma_});
}

void D3D12Backend::RenderUi() {
    std::lock_guard lock(app::UiLock());
    ImGui_ImplDX12_NewFrame();
    ImGui_ImplWin32_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();
    ID3D12DescriptorHeap* uh[] = {ui_heap_.Get()};
    cl_->SetDescriptorHeaps(1, uh);
    ImGui_ImplDX12_RenderDrawData(ImGui::GetDrawData(), cl_.Get());
}

void D3D12Backend::DrawFrame(Target* t, uint32_t bi) {
    if (!bb_[bi]) return;
    D3D12_RESOURCE_STATES bs = D3D12_RESOURCE_STATE_PRESENT;
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), kRtvCount + bi, rtv_inc_);
    float black[4] = {0, 0, 0, 1};
    cl_->ClearRenderTargetView(rh, black, 0, nullptr);
    cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
    bound_rt_ = bound_ds_ = nullptr;
    bool upscaled = false;
    if (t) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
            if (!frame_jitter_latched_) {
                frame_camera_ = has_queued_camera_ ? queued_camera_ : QueryCamera();
                frame_jitter_active_ = false;
                frame_jitter_x_ = 0.0f;
                frame_jitter_y_ = 0.0f;
            }
            UpscalerFrameDesc fd{};
            fd.cmd_list = cl_.Get();
            fd.front_res = t->res.Get();
            uint32_t front_st = uint32_t(t->state);
            fd.front_state = &front_st;
            fd.front_fmt = uint32_t(t->fmt);

            uint32_t scene_color_st = 0;
            Target* scene_color = nullptr;
            if (last_scene_color_key_) {
                auto it = targets_.find(last_scene_color_key_);
                if (it != targets_.end() && &it->second != t && it->second.w == t->w && it->second.h == t->h) {
                    scene_color = &it->second;
                    scene_color_st = uint32_t(scene_color->state);
                    fd.scene_color_res = scene_color->res.Get();
                    fd.scene_color_state = &scene_color_st;
                    fd.scene_color_fmt = uint32_t(scene_color->fmt);
                }
            }
            uint32_t scene_depth_st = 0;
            Target* scene_depth = nullptr;
            if (last_scene_depth_key_) {
                auto it = targets_.find(last_scene_depth_key_);
                if (it != targets_.end() && it->second.w == t->w && it->second.h == t->h) {
                    scene_depth = &it->second;
                    scene_depth_st = uint32_t(scene_depth->state);
                    fd.scene_depth_res = scene_depth->res.Get();
                    fd.scene_depth_state = &scene_depth_st;
                }
            }

            uint32_t bb_st = uint32_t(bs);
            uint32_t lut_st = uint32_t(lut_state_);
            fd.backbuffer_res = bb_[bi].Get();
            fd.backbuffer_state = &bb_st;
            fd.backbuffer_rtv_ptr = rh.ptr;
            fd.lut_res = lut_.Get();
            fd.lut_state = &lut_st;
            fd.gamma = gamma_;
            fd.render_w = t->w;
            fd.render_h = t->h;
            fd.vp_x = vp_x_;
            fd.vp_y = vp_y_;
            fd.vp_w = vp_w_;
            fd.vp_h = vp_h_;
            fd.bb_w = bb_w_;
            fd.bb_h = bb_h_;
            fd.frame_index = presents_;
            fd.jitter_active = frame_jitter_active_;
            fd.jitter_x = frame_jitter_x_;
            fd.jitter_y = frame_jitter_y_;
            fd.camera = frame_camera_;

            upscaled = u->Execute(fd);
            t->state = static_cast<D3D12_RESOURCE_STATES>(front_st);
            if (scene_color) scene_color->state = static_cast<D3D12_RESOURCE_STATES>(scene_color_st);
            if (scene_depth) scene_depth->state = static_cast<D3D12_RESOURCE_STATES>(scene_depth_st);
            bs = static_cast<D3D12_RESOURCE_STATES>(bb_st);
            lut_state_ = static_cast<D3D12_RESOURCE_STATES>(lut_st);

            // Restore D3D12Backend's standard heaps, root signature, RTV, and bind cache before RenderUi()
            Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_RENDER_TARGET);
            ID3D12DescriptorHeap* heaps[] = {srv_heap_.Get(), smp_heap_.Get()};
            cl_->SetDescriptorHeaps(2, heaps);
            cl_->SetGraphicsRootSignature(root_.Get());
            cl_->OMSetRenderTargets(1, &rh, FALSE, nullptr);
            D3D12_VIEWPORT full_vp{0, 0, float(bb_w_), float(bb_h_), 0, 1};
            D3D12_RECT full_sc{0, 0, LONG(bb_w_), LONG(bb_h_)};
            cl_->RSSetViewports(1, &full_vp);
            cl_->RSSetScissorRects(1, &full_sc);
            binds_ = {};
        }
        if (!upscaled) BlitFrame(*t);
    }
    RenderUi();
    // Automated CLI backbuffer capture trigger (--capture-bmp + --capture-at-gframe / --capture-after-frames)
    if (!cli_cap_bmp_.empty() && !cli_cap_done_) {
        bool fire = false;
        if (cli_cap_at_gframe_ > 0) {
            CameraFrameData cam = frame_jitter_latched_ ? frame_camera_ : (has_queued_camera_ ? queued_camera_ : QueryCamera());
            if (cam.guest_frame >= cli_cap_at_gframe_) fire = true;
        } else if (cli_cap_after_frames_ > 0) {
            if (presents_ >= cli_cap_after_frames_) fire = true;
        } else if (presents_ >= 90) {
            fire = true;
        }
        if (fire) {
            cli_cap_done_ = true;
            cli_cap_done_frame_ = presents_;
            RequestBackbufferCapture(cli_cap_bmp_);
        }
    } else if (cli_cap_done_ && cli_cap_exit_ && !cli_cap_exit_posted_ && presents_ >= cli_cap_done_frame_ + 4) {
        cli_cap_exit_posted_ = true;
        if (HWND hwnd = static_cast<HWND>(app::Window())) PostMessageW(hwnd, WM_CLOSE, 0, 0);
    }
    if (std::filesystem::path bb_cap; TakeBackbufferCapture(bb_cap)) {
        Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_COPY_SOURCE);
        std::vector<uint8_t> px;
        if (ReadBack(bb_[bi].Get(), bb_w_, bb_h_, px)) {
            bool ok = WriteBmp32(bb_cap, bb_w_, bb_h_, px);
            LOGR("d3d12: backbuffer capture %s (%ux%u, %s)", bb_cap.string().c_str(), bb_w_, bb_h_, ok ? "ok" : "failed");
        }
    }
    Transition(bb_[bi].Get(), bs, D3D12_RESOURCE_STATE_PRESENT);
}

void D3D12Backend::ReleaseOldTextures() {
    constexpr uint64_t kSweepEvery = 60;  // presents between sweeps
    if (presents_ % kSweepEvery != 0) return;
    if (textures_.size() <= 256) return;
    size_t kept = 2048;
    uint64_t idle_frames = 600;
    if (caps_.uma && total_sys_mem_ >= (11ull << 30)) {
        kept = 1536;
        idle_frames = 1800;
    } else if (caps_.uma || caps_.dedicated_vram <= (2560ull << 20)) {
        kept = 512;
        idle_frames = 300;
    } else if (caps_.dedicated_vram < (6ull << 30)) {
        kept = 1024;
        idle_frames = 450;
    }
    constexpr uint64_t kVramQueryEvery = 300;  // ~5s at 60 FPS; avoids 1.0s DXGI budget query spikes
    if (adapter3_ && (vram_query_frame_ == 0 || presents_ >= vram_query_frame_ + kVramQueryEvery)) {
        vram_query_frame_ = presents_;
        DXGI_QUERY_VIDEO_MEMORY_INFO vmi{};
        vram_pressure_high_ =
            SUCCEEDED(adapter3_->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &vmi)) && vmi.Budget > 0 &&
            vmi.CurrentUsage * 100ull > vmi.Budget * 85ull;
    }
    if (vram_pressure_high_) {
        kept = std::min<size_t>(kept, 256);
        idle_frames = 120;
    }
    if (textures_.size() <= kept) return;
    for (auto it = textures_.begin(); it != textures_.end();) {
        if (it->second.frame + idle_frames < presents_) {
            RetireTex(it->second);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

void D3D12Backend::ResetFrame() {
    Frame& f = CurrentFrame();
    if (f.fence && fence_->GetCompletedValue() < f.fence) {
        auto perf_wait = PerfClock::now();
        WaitFence(f.fence);
        g_perf.wait += PerfMs(perf_wait);
    }
    if (f.ts_valid && ts_map_ && ts_freq_) {
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint64_t t0 = ts_map_[slot * 2];
        uint64_t t1 = ts_map_[slot * 2 + 1];
        if (t1 >= t0) last_gpu_ms_ = double(t1 - t0) * 1000.0 / double(ts_freq_);
        f.ts_valid = false;
    }
    f.alloc->Reset();
    f.garbage.clear();
    FreeSlabGarbage(f);
    f.used = 0;
    f.srv = 0;
    cl_->Reset(f.alloc.Get(), nullptr);
    Begin();
}

void D3D12Backend::CountFps() {
    fps_n_++;
    auto now = std::chrono::steady_clock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void LogPerf() {
    static PerfClock::time_point perf_start = PerfClock::now();
    static uint64_t perf_frames = 0;
    perf_frames++;
    double el = PerfMs(perf_start);
    if (el >= 1000.0) {
        Perf& p = g_perf;
        double n = double(perf_frames);
        double host = p.draw + p.clear + p.copy + p.present + p.sync;
        LOGI("perf: %.1f fps %.2f ms/frame | host %.2f (draw %.2f: assemble %.2f bind %.2f [check %.2f, upload %.2f] "
             "compile %.2f; clear %.2f copy %.2f sync %.2f present %.2f [swap %.2f wait %.2f]) other %.2f",
             n * 1000.0 / el, el / n, host / n, p.draw / n, p.assemble / n, p.bind / n, p.sig / n, p.texup / n,
             p.compile / n, p.clear / n, p.copy / n, p.sync / n, p.present / n, p.swap / n, p.wait / n,
             (el - host) / n);
        LOGI("perf: title thread per frame: recording %.2f ms, waiting %.2f ms (%.1f waits: read-back %.2f "
             "resource %.2f fence %.2f flush %.2f copy %.2f, next frame %.2f) | read-backs waited for: %.1f lock, "
             "%.1f NOOVERWRITE",
             g_perf_capture_ns.exchange(0) / n / 1e6, g_perf_wait_ns.exchange(0) / n / 1e6,
             g_perf_waits.exchange(0) / n, g_perf_wait_kind_ns[0].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[1].exchange(0) / n / 1e6, g_perf_wait_kind_ns[2].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[3].exchange(0) / n / 1e6, g_perf_wait_kind_ns[4].exchange(0) / n / 1e6,
             g_perf_wait_kind_ns[5].exchange(0) / n / 1e6, g_perf_sync_block.exchange(0) / n,
             g_perf_sync_late.exchange(0) / n);
        LOGI("perf: per frame %.0f draws (%.0f raw) %.0fk verts %.1f MB upload %.1f overflow | %.0f checks %.2f MB "
             "hashed | %.1f tex uploads %.2f MB, %.1f new tex, %.1f new targets, %.1f target uploads, %.1f shrinks, "
             "%.1f read-backs %.1f late | %llu shaders %llu psos this second",
             p.draws / n, p.raw / n, p.verts / n / 1000.0, p.upload / n / 1048576.0, p.overflow / n, p.sigs / n,
             p.sig_bytes / n / 1048576.0, p.texups / n, p.texup_bytes / n / 1048576.0, p.newtex / n,
             p.targets / n, p.rtups / n, p.shrinks / n, p.syncs / n, p.lates / n,
             (unsigned long long)p.shaders, (unsigned long long)p.psos);
        g_perf = Perf{};
        g_perf_prev = Perf{};
        perf_start = PerfClock::now();
        perf_frames = 0;
    }
}

void D3D12Backend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    if (cap_) {
        FinishCapture(front);
    } else if (g_capture.exchange(false) && CaptureOn()) {
        StartCapture();
    }
    ResizeSwap();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    if (t) Resolve(*t);
    if (ramp_dirty_) UploadGammaRamp();
    Transition(lut_.Get(), lut_state_, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);

    if (swap_waitable_) WaitForSingleObjectEx(swap_waitable_, 100, FALSE);
    uint32_t bi = swap_->GetCurrentBackBufferIndex();
    DrawFrame(t, bi);
    if (ts_heap_ && ts_started_) {
        uint32_t slot = uint32_t(frame_ % kFrames);
        cl_->EndQuery(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u + 1u);
        cl_->ResolveQueryData(ts_heap_.Get(), D3D12_QUERY_TYPE_TIMESTAMP, slot * 2u, 2u, ts_rb_.Get(),
                              uint64_t(slot * 2u) * sizeof(uint64_t));
        ts_started_ = false;
        frames_[slot].ts_valid = true;
    }
    uint64_t cur_upload_used = CurrentFrame().used;
    Submit(false);
    present_fence_[presents_ % (kFrames + 1)].store(fence_value_);
    DeliverReports();
    // Smart PresentMode dispatch: integer-multiple VSync on 60/120/180/240 Hz, VRR ALLOW_TEARING / tear-free Mailbox on non-multiples
    const app::Settings& cfg = app::Get();
    uint32_t hz = app::DisplayRefreshHz();
    bool uncapped = (cfg.fps_cap == 0);
    uint32_t cap = cfg.fps_cap == app::kFpsCapRefresh ? hz : cfg.fps_cap;
    uint32_t mult = (!uncapped && hz > 1 && cap > 0) ? uint32_t(std::lround(double(hz) / double(cap))) : 0;
    bool exact_multiple = (!uncapped && mult >= 1 && mult <= 4) &&
                          (std::fabs(double(hz) - double(mult * cap)) <= std::max(1.5, double(hz) * 0.015));
    bool can_tear_now = tearing_ && cfg.display_mode != app::DisplayMode::Windowed;
    UINT sync_interval = 0;
    UINT present_flags = 0;
    switch (cfg.present_mode) {
        case app::PresentMode::Auto:
            if (exact_multiple) {
                sync_interval = mult;
            } else {
                sync_interval = 0;
                present_flags = can_tear_now ? DXGI_PRESENT_ALLOW_TEARING : 0;
            }
            break;
        case app::PresentMode::VSync:
            if (uncapped) {
                sync_interval = 1;
            } else if (exact_multiple) {
                sync_interval = mult;
            } else {
                // Non-divisor refresh (e.g. 60 FPS on 165 Hz / 144 Hz): tear-free FLIP_DISCARD mailbox
                // lets app::Pace() hit exact 16.667 ms without colliding with Present(1, 0) into 34 ms beat drops.
                sync_interval = 0;
                present_flags = 0;
            }
            break;
        case app::PresentMode::VrrAllowTearing:
            sync_interval = 0;
            present_flags = can_tear_now ? DXGI_PRESENT_ALLOW_TEARING : 0;
            break;
        case app::PresentMode::TearFreeMailbox:
            sync_interval = 0;
            present_flags = 0;
            break;
    }
    auto perf_swap = PerfClock::now();
    HRESULT phr = swap_->Present(sync_interval, present_flags);
    g_perf.swap += PerfMs(perf_swap);
    app::SetVsyncPacingActive((exact_multiple || uncapped) && sync_interval >= 1 && phr != DXGI_STATUS_OCCLUDED);
    if (FAILED(phr)) {
        HRESULT reason = dev_ ? dev_->GetDeviceRemovedReason() : S_OK;
        LOG_FIRST(4, "d3d12: Present failed (hr=0x%08lX, removed=0x%08lX)", (unsigned long)phr, (unsigned long)reason);
    }

    bool in_3d = frame_camera_.is_3d_gameplay;
    frame_jitter_latched_ = false;
    has_queued_camera_ = false;
    presents_++;
    presents_seen_.store(presents_);
    frame_++;
    if (async_pw_running_.load(std::memory_order_acquire)) DrainAsyncPrewarm(false);
    if (cache_enabled_) {
        if (!in_3d && (shaders_dirty_ || pso_dirty_ || meta_dirty_ || recipes_dirty_) &&
            presents_ >= cache_dirty_frame_ + 30) {
            SaveCaches(false, true);
            PublishCacheStats();
        } else if (in_3d && (shaders_dirty_ || meta_dirty_ || recipes_dirty_) &&
                   presents_ >= cache_dirty_frame_ + 300) {
            // Checkpoint lightweight shader/meta/recipe caches (< 0.2 ms) without stalling 3D gameplay on PSO Serialize
            SaveCaches(false, false);
            PublishCacheStats();
        } else if ((presents_ % 60) == 0) {
            g_cache_shaders_stat.store(uint32_t(shader_cache_entries_.size()), std::memory_order_relaxed);
            g_cache_psos_stat.store(uint32_t(psos_.size() + blit_psos_.size()), std::memory_order_relaxed);
        }
    }
    ResetFrame();
    ReleaseOldTextures();
    CountFps();
    if (perf::Enabled()) {
        perf::PresentMetrics pm{};
        pm.draw_ms = std::max(0.0, g_perf.draw - g_perf_prev.draw);
        pm.assemble_ms = std::max(0.0, g_perf.assemble - g_perf_prev.assemble);
        pm.bind_ms = std::max(0.0, g_perf.bind - g_perf_prev.bind);
        pm.sig_ms = std::max(0.0, g_perf.sig - g_perf_prev.sig);
        pm.texup_ms = std::max(0.0, g_perf.texup - g_perf_prev.texup);
        pm.clear_ms = std::max(0.0, g_perf.clear - g_perf_prev.clear);
        pm.copy_ms = std::max(0.0, g_perf.copy - g_perf_prev.copy);
        pm.sync_ms = std::max(0.0, g_perf.sync - g_perf_prev.sync);
        pm.present_ms = perf_present.on ? PerfMs(perf_present.t) : 0.0;
        pm.swap_call_ms = std::max(0.0, g_perf.swap - g_perf_prev.swap);
        pm.fence_wait_ms = std::max(0.0, g_perf.wait - g_perf_prev.wait);
        pm.gpu_ms = last_gpu_ms_;
        pm.draws = uint32_t(g_perf.draws - g_perf_prev.draws);
        pm.raw_draws = uint32_t(g_perf.raw - g_perf_prev.raw);
        pm.verts = g_perf.verts - g_perf_prev.verts;
        pm.upload_bytes = g_perf.upload - g_perf_prev.upload;
        pm.upload_overflows = uint32_t(g_perf.overflow - g_perf_prev.overflow);
        pm.upload_ring_cap = upload_size_;
        pm.upload_ring_used = cur_upload_used;
        pm.textures = uint32_t(textures_.size());
        pm.targets = uint32_t(targets_.size());
        pm.window_w = bb_w_;
        pm.window_h = bb_h_;
        pm.render_scale = scale_y_;
        g_perf_prev = g_perf;
        perf::RecordPresent(pm);
    }
    if (diag::Perf()) LogPerf();
    ApplySettings();
}

// the slot is not reused before the caller's wait: the title runs at most one present ahead
void D3D12Backend::WaitGpuFrame(uint64_t n) {
    uint64_t fence = present_fence_[n % (kFrames + 1)].load();
    if (fence > fence_->GetCompletedValue()) fence_->SetEventOnCompletion(fence, nullptr);
}

void D3D12Backend::ApplySettings() {
    if (g_cache_reset_requested.exchange(false, std::memory_order_acq_rel)) ResetCaches();
    if (texturedumper::Update()) ReleasePackTextures();
    uint32_t want_rw = 0, want_rh = 0, want_vpx = 0, want_vpy = 0, want_vpw = 0, want_vph = 0;
    ComputeRenderExtents(want_rw, want_rh, want_vpx, want_vpy, want_vpw, want_vph);
    const app::Settings& s = app::Get();
    bool remake = ext_ && ext_->Settings();
    bool size_changed = (want_rw != render_w_ || want_rh != render_h_ || want_vpw != vp_w_ || want_vph != vp_h_ ||
                         want_vpx != vp_x_ || want_vpy != vp_y_);
    bool mode_changed = (s.upscaler != last_upscaler_mode_ || s.upscale_quality != last_upscale_quality_ ||
                         s.aspect_correct_render != last_aspect_correct_);
    if (size_changed || mode_changed || remake) {
        Flush();
        if (size_changed || remake) {
            for (auto& [key, tg] : targets_) (tg.depth ? free_dsv_ : free_rtv_).push_back(tg.view);
            targets_.clear();
            last_scene_color_key_ = 0;
            last_scene_depth_key_ = 0;
        }
        render_w_ = want_rw;
        render_h_ = want_rh;
        vp_x_ = want_vpx;
        vp_y_ = want_vpy;
        vp_w_ = want_vpw;
        vp_h_ = want_vph;
        scale_x_ = float(render_w_) / float(guest_w_);
        scale_y_ = float(render_h_) / float(guest_h_);
        scale_ = scale_y_;
        last_upscaler_mode_ = s.upscaler;
        last_upscale_quality_ = s.upscale_quality;
        last_aspect_correct_ = s.aspect_correct_render;
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
            u->ResetHistory();
            u->Prewarm(cl_.Get(), render_w_, render_h_, vp_w_, vp_h_);
            Flush();
        }
        if (ext_) ext_->Reset(*this);
        bound_rt_ = bound_ds_ = nullptr;
        LOGR("d3d12: resized render=%ux%u -> vp=%ux%u (bb=%ux%u, upscaler=%u, quality=%u)", render_w_, render_h_,
             vp_w_, vp_h_, bb_w_, bb_h_, uint32_t(s.upscaler), uint32_t(s.upscale_quality));
    }
}

// the target resolved, then shrunk with o when it is not guest sized BGRA; res null on failure
D3D12Backend::CopySource D3D12Backend::PrepareCopySource(Target& t, const ShrinkOptions& o) {
    Resolve(t);
    CopySource out{t.res.Get(), nullptr};
    if (t.w != t.gw || t.h != t.gh || t.fmt != kBgra) {
        out.down = Shrink(t.res.Get(), t.state, t.fmt, t.gw, t.gh, o);
        out.res = out.down.Get();
    } else {
        Transition(t.res.Get(), t.state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    }
    return out;
}

// long unused: the title freed it and other data is at this address now
bool D3D12Backend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}

// the CPU reads a surface the GPU drew: bring the pixels back
void D3D12Backend::Sync(uint32_t data, uint32_t size) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    if (size && it->second.bytes > size) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    if (diag::Perf()) {
        LOG_FIRST(16, "perf: read-back of %08X (%ux%u guest, %ux%u host)", data, it->second.gw, it->second.gh,
                  it->second.w, it->second.h);
    }
    Target& t = it->second;
    ShrinkOptions shrink_opt{};
    if (sync_down_ && sync_down_w_ == t.gw && sync_down_h_ == t.gh) {
        shrink_opt.into = sync_down_.Get();
        shrink_opt.into_state = sync_down_state_;
    }
    // src.down, when there is one, stays alive until ReadBack is done
    CopySource src = PrepareCopySource(t, shrink_opt);
    if (!src.res) return;
    if (src.down && src.down.Get() != sync_down_.Get()) {
        if (sync_down_) CurrentFrame().garbage.push_back(std::move(sync_down_));
        sync_down_ = src.down;
        sync_down_w_ = t.gw;
        sync_down_h_ = t.gh;
    }
    if (src.down) sync_down_state_ = D3D12_RESOURCE_STATE_COPY_SOURCE;
    std::vector<uint8_t> px;
    if (!ReadBack(src.res, t.gw, t.gh, px)) return;
    // color targets are 32 bit linear in guest memory, the pitch rounds to 64 bytes
    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; y++) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

// A NOOVERWRITE lock: the console reads whatever the GPU has finished, so a surface locked every frame gets the newest
// finished copy (a frame or two old) and the CPU never waits on the GPU; one locked now and then still waits in Sync
void D3D12Backend::SyncLate(uint32_t data, uint32_t size) {
    if (!DeliverLate(data, size)) Sync(data, size);
    RecordLate(data);
}

bool D3D12Backend::DeliverLate(uint32_t data, uint32_t size) {
    std::lock_guard lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint32_t pitch = GuestPitch(l.gw);
    uint64_t copy_bytes = uint64_t(pitch) * l.gh;
    if (!l.gw || !l.gh || (size && copy_bytes > size)) return false;
    uint64_t done = fence_->GetCompletedValue();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; i++) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) {
        if (diag::Perf()) {
            LOG_FIRST(16, "perf: late %08X nothing finished: done %llu now %llu, slots %llu/%llu %llu/%llu %llu/%llu",
                      data, (unsigned long long)done, (unsigned long long)now, (unsigned long long)l.fence[0],
                      (unsigned long long)l.frame[0], (unsigned long long)l.fence[1], (unsigned long long)l.frame[1],
                      (unsigned long long)l.fence[2], (unsigned long long)l.frame[2]);
        }
        return false;
    }
    if (l.fence[best] > l.delivered) {
        uint8_t* p = nullptr;
        // the last row is not padded to the pitch: a range to the end of the pitch fails to map
        D3D12_RANGE rr{0, size_t(l.row_pitch) * (l.gh - 1) + l.gw * 4};
        if (FAILED(l.rb[best]->Map(0, &rr, reinterpret_cast<void**>(&p)))) return false;
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; y++) std::memcpy(dst + size_t(y) * pitch, p + size_t(y) * l.row_pitch, l.gw * 4);
        D3D12_RANGE none{0, 0};
        l.rb[best]->Unmap(0, &none);
        l.delivered = l.fence[best];
    }
    return true;
}

void D3D12Backend::CancelLateRange(uint32_t va, uint32_t size) {
    if (!va || !size) return;
    std::lock_guard lock(late_lock_);
    for (auto& [addr, l] : late_) {
        uint32_t l_bytes = std::max<uint32_t>(1u, GuestPitch(l.gw) * l.gh);
        if (RangesOverlap(addr, l_bytes, va, size)) {
            for (int i = 0; i < kFrames; ++i) l.fence[i] = 0;
            l.delivered = 0;
        }
    }
}

void D3D12Backend::InvalidateRange(uint32_t va, uint32_t size) {
    if (!va || !size) return;
    {
        std::lock_guard lock(late_lock_);
        auto& garbage = CurrentFrame().garbage;
        for (auto it = late_.begin(); it != late_.end();) {
            uint32_t l_bytes = std::max<uint32_t>(1u, GuestPitch(it->second.gw) * it->second.gh);
            if (RangesOverlap(it->first, l_bytes, va, size)) {
                for (auto& r : it->second.rb) {
                    if (r) garbage.push_back(std::move(r));
                }
                if (it->second.down) garbage.push_back(std::move(it->second.down));
                it = late_.erase(it);
            } else {
                ++it;
            }
        }
    }
    std::vector<uint64_t> drop_targets;
    for (const auto& [k, t] : targets_) {
        if (RangesOverlap(t.data, std::max<uint32_t>(1u, t.bytes), va, size)) drop_targets.push_back(k);
    }
    for (uint64_t k : drop_targets) {
        auto it = targets_.find(k);
        if (it == targets_.end()) continue;
        if (draw_rt_ == &it->second) draw_rt_ = nullptr;
        if (draw_ds_ == &it->second) draw_ds_ = nullptr;
        if (last_scene_color_key_ == k) last_scene_color_key_ = 0;
        if (last_scene_depth_key_ == k) last_scene_depth_key_ = 0;
        ReleaseTarget(it);
    }
    uint64_t end = uint64_t(va) + size;
    for (auto it = target_used_.begin(); it != target_used_.end();) {
        if (it->first >= va && uint64_t(it->first) < end) {
            it = target_used_.erase(it);
        } else {
            ++it;
        }
    }
    for (UsedTarget& u : recent_used_) {
        if (u.data >= va && uint64_t(u.data) < end) u = {};
    }
    for (auto it = textures_.begin(); it != textures_.end();) {
        uint32_t tex_bytes = std::max<uint32_t>(1u, TotalSize(it->second.d));
        uint32_t pal_va = uint32_t(it->first >> 32);
        if (RangesOverlap(it->second.d.data, tex_bytes, va, size) ||
            (pal_va && RangesOverlap(pal_va, 1024u, va, size))) {
            RetireTex(it->second);
            it = textures_.erase(it);
        } else {
            ++it;
        }
    }
}

// a slot set for another size: its buffers go with the frame
void D3D12Backend::ResetLate(Late& l, const Target& t) {
    auto& garbage = CurrentFrame().garbage;
    for (auto& r : l.rb) {
        if (r) garbage.push_back(r);
    }
    if (l.down) garbage.push_back(l.down);
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

// the target as a guest sized BGRA copy source, shrunk into l.down when it is not one already
ID3D12Resource* D3D12Backend::PrepareLateSource(Target& t, Late& l) {
    ShrinkOptions reuse{.into = l.down.Get(), .into_state = l.down_state};
    CopySource src = PrepareCopySource(t, reuse);
    if (src.down) {
        l.down = src.down;
        l.down_state = D3D12_RESOURCE_STATE_COPY_SOURCE;
    }
    return src.res;
}

// src into the readback buffer of the slot, made on first use
void D3D12Backend::RecordLateCopy(Late& l, uint32_t slot, ID3D12Resource* src) {
    D3D12_RESOURCE_DESC rd = src->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    if (!l.rb[slot]) {
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&l.rb[slot])))) {
            return;
        }
    }
    D3D12_TEXTURE_COPY_LOCATION dl{l.rb[slot].Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{src, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    l.row_pitch = fp.Footprint.RowPitch;
    l.fence[slot] = fence_value_ + 1;  // the next Submit carries it
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

void D3D12Backend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second;
    PerfScope perf_sync{g_perf.sync};
    g_perf.lates++;
    // what DeliverLate or Sync left in guest memory is no CPU write to upload back
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) {
        if (diag::Perf()) LOG_FIRST(16, "perf: late %08X ring reset, %ux%u -> %ux%u", data, l.gw, l.gh, t.gw, t.gh);
        ResetLate(l, t);
    }
    // a copy for a later lock, unless the GPU is a whole ring behind
    uint32_t slot = l.next;
    if (l.fence[slot] > fence_->GetCompletedValue()) return;
    ID3D12Resource* src = PrepareLateSource(t, l);
    if (!src) return;
    RecordLateCopy(l, slot, src);
}

// filters src into a new w x h target, left as a copy source
ComPtr<ID3D12Resource> D3D12Backend::Shrink(ID3D12Resource* src, D3D12_RESOURCE_STATES& st, DXGI_FORMAT fmt,
                                            uint32_t w, uint32_t h, const ShrinkOptions& o) {
    D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_DEFAULT};
    D3D12_RESOURCE_DESC td = Texture2DDesc(DXGI_FORMAT_B8G8R8A8_UNORM, w, h);
    td.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
    D3D12_CLEAR_VALUE cv{};
    cv.Format = td.Format;
    ComPtr<ID3D12Resource> down = o.into;
    D3D12_RESOURCE_STATES down_state = o.into ? o.into_state : D3D12_RESOURCE_STATE_RENDER_TARGET;
    g_perf.shrinks++;
    if (free_rtv_.empty()) return nullptr;
    if (down) {
        Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_RENDER_TARGET);
    } else if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &td,
                                                    D3D12_RESOURCE_STATE_RENDER_TARGET, &cv, IID_PPV_ARGS(&down)))) {
        return nullptr;
    }
    // borrows the next free view without taking it, only for this recording
    D3D12_CPU_DESCRIPTOR_HANDLE rh = Cpu(rtv_heap_.Get(), free_rtv_.back(), rtv_inc_);
    dev_->CreateRenderTargetView(down.Get(), nullptr, rh);
    Transition(src, st, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE);
    SetBlitTarget(rh, w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src, fmt, uv, {.alpha = true, .taps = o.taps, .mul = o.mul});
    Transition(down.Get(), down_state, D3D12_RESOURCE_STATE_COPY_SOURCE);
    return down;
}

// a BGRA copy source to the CPU, rows packed; waits for the GPU
bool D3D12Backend::ReadBack(ID3D12Resource* res, uint32_t w, uint32_t h, std::vector<uint8_t>& out) {
    D3D12_RESOURCE_DESC rd = res->GetDesc();
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT fp;
    UINT rows;
    UINT64 row_size;
    UINT64 bytes;
    dev_->GetCopyableFootprints(&rd, 0, 1, 0, &fp, &rows, &row_size, &bytes);
    if (!rb_buf_ || rb_cap_ < bytes) {
        if (rb_buf_) CurrentFrame().garbage.push_back(std::move(rb_buf_));
        D3D12_HEAP_PROPERTIES hp{D3D12_HEAP_TYPE_READBACK};
        D3D12_RESOURCE_DESC bd = BufferDesc(bytes);
        if (FAILED(dev_->CreateCommittedResource(&hp, D3D12_HEAP_FLAG_NONE, &bd, D3D12_RESOURCE_STATE_COPY_DEST,
                                                 nullptr, IID_PPV_ARGS(&rb_buf_)))) {
            rb_cap_ = 0;
            return false;
        }
        rb_cap_ = bytes;
    }
    D3D12_TEXTURE_COPY_LOCATION dl{rb_buf_.Get(), D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT};
    dl.PlacedFootprint = fp;
    D3D12_TEXTURE_COPY_LOCATION sl{res, D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX};
    cl_->CopyTextureRegion(&dl, 0, 0, 0, &sl, nullptr);
    Flush();
    uint8_t* p = nullptr;
    if (FAILED(rb_buf_->Map(0, nullptr, reinterpret_cast<void**>(&p))) || !p) return false;
    out.resize(size_t(w) * h * 4);
    for (uint32_t y = 0; y < h; y++) std::memcpy(&out[size_t(y) * w * 4], p + size_t(y) * fp.Footprint.RowPitch, w * 4);
    rb_buf_->Unmap(0, nullptr);
    return true;
}

// BMP file and info header: byte offsets of the fields CapSave writes
constexpr int kBmpHeaderBytes = 54;
constexpr int kBmpFileSize = 2;
constexpr int kBmpPixelOffset = 10;
constexpr int kBmpInfoSize = 14;
constexpr int kBmpWidth = 18;
constexpr int kBmpHeight = 22;  // negative: rows top down
constexpr int kBmpPlanes = 26;
constexpr int kBmpBitCount = 28;
constexpr int kBmpImageSize = 34;
constexpr uint32_t kBmpInfoBytes = 40;

void D3D12Backend::CapSave(const CapImage& img, const char* name) {
    ComPtr<ID3D12Resource> down = Shrink(img.res, *img.state, img.fmt, img.w, img.h, {.mul = img.mul});
    std::vector<uint8_t> px;
    if (!down || !ReadBack(down.Get(), img.w, img.h, px)) return;
    FILE* f = _wfopen((cap_dir_ / (std::string(name) + ".bmp")).c_str(), L"wb");
    if (!f) return;
    uint8_t hd[kBmpHeaderBytes] = {'B', 'M'};  // BITMAPFILEHEADER and BITMAPINFOHEADER, top down 32 bit
    auto put = [&](int o, uint32_t v) { std::memcpy(hd + o, &v, 4); };
    put(kBmpFileSize, kBmpHeaderBytes + uint32_t(px.size()));
    put(kBmpPixelOffset, kBmpHeaderBytes);
    put(kBmpInfoSize, kBmpInfoBytes);
    put(kBmpWidth, img.w);
    put(kBmpHeight, uint32_t(-int32_t(img.h)));
    hd[kBmpPlanes] = 1;
    hd[kBmpBitCount] = 32;
    put(kBmpImageSize, uint32_t(px.size()));
    fwrite(hd, 1, kBmpHeaderBytes, f);
    fwrite(px.data(), 1, px.size(), f);
    fclose(f);
}

void D3D12Backend::CapSave(Target& t, const char* name) {
    DXGI_FORMAT fmt = t.depth ? kDepthRead : t.fmt;
    float mul = t.depth ? 1 : t.range;
    CapSave({.res = t.res.Get(), .state = &t.state, .fmt = fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

// the frame moves to another target: save the one it leaves
void D3D12Backend::CapStep(const Surface& rt) {
    uint32_t d = rt.header ? mem::VirtualFromPhysical(rt.data) : 0;
    if (d == cap_rt_) return;
    auto it = targets_.find(TargetMapKey(cap_rt_, false));
    if (cap_rt_ && it != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X", cap_i_, cap_rt_);
        CapSave(it->second, name);
    }
    auto z = targets_.find(TargetMapKey(cap_rt_, true));
    if (cap_rt_ && z != targets_.end()) {
        char name[32];
        snprintf(name, sizeof(name), "%04u_%08X_z", cap_i_, cap_rt_);
        CapSave(z->second, name);
    }
    cap_rt_ = d;
}

void D3D12Backend::Capture(Target& t, const char* tag, float mul) {
    if (!cap_) return;
    char name[32];
    snprintf(name, sizeof(name), "%04u_%s_%08X", cap_i_, tag, t.data);
    CapSave({.res = t.res.Get(), .state = &t.state, .fmt = t.fmt, .w = t.gw, .h = t.gh, .mul = mul}, name);
}

void D3D12Backend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<D3D12Backend>(); }

CacheStats GetCacheStats() {
    return {g_cache_enabled_stat.load(std::memory_order_relaxed),
            g_cache_shaders_stat.load(std::memory_order_relaxed),
            g_cache_psos_stat.load(std::memory_order_relaxed),
            g_cache_bytes_stat.load(std::memory_order_relaxed)};
}

ShaderWarmupStatus GetShaderWarmupStatus() {
    ShaderWarmupStatus s{};
    s.active = g_warmup_active.load(std::memory_order_acquire);
    s.completed = g_warmup_completed.load(std::memory_order_acquire);
    s.done = g_warmup_done.load(std::memory_order_relaxed);
    s.total = g_warmup_total.load(std::memory_order_relaxed);
    s.compiled_new = g_warmup_compiled_new.load(std::memory_order_relaxed);
    s.cached_shaders = g_cache_shaders_stat.load(std::memory_order_relaxed);
    s.cached_psos = g_cache_psos_stat.load(std::memory_order_relaxed);
    s.elapsed_ms = double(g_warmup_elapsed_us.load(std::memory_order_relaxed)) / 1000.0;
    s.completed_ms = g_warmup_completed_ms.load(std::memory_order_acquire);
    return s;
}

void RequestCacheReset() { g_cache_reset_requested.store(true, std::memory_order_release); }

void RequestBackbufferCapture(const std::filesystem::path& bmp_path) {
    std::lock_guard<std::mutex> lock(g_bb_cap_lock);
    g_bb_cap_path = bmp_path;
}

void SetCameraCallback(CameraCallback cb) { g_camera_cb.store(cb, std::memory_order_release); }

CameraFrameData QueryCamera() {
    if (CameraCallback cb = g_camera_cb.load(std::memory_order_acquire)) return cb();
    return {};
}

void SetUpscaler(Upscaler* upscaler) { g_upscaler.store(upscaler, std::memory_order_release); }

Upscaler* GetUpscaler() { return g_upscaler.load(std::memory_order_acquire); }

GpuCaps GetGpuCaps() {
    std::lock_guard<std::mutex> lock(g_caps_lock);
    return g_gpu_caps;
}

UpscalerStatus GetUpscalerStatus() {
    if (Upscaler* u = g_upscaler.load(std::memory_order_acquire)) return u->GetStatus();
    return {};
}

}  // namespace gpu
