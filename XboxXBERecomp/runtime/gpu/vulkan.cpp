// Native Vulkan 1.2 backend for Linux x86_64 & Steam Deck (RADV / NVIDIA / Intel ANV / Mesa llvmpipe).
// Implements 100% parity with d3d12.cpp: reversed-Z D32_SFLOAT_S8_UINT, SizedTargetKey Swap(2)/Swap(4),
// glslang HLSL->SPIR-V compiler with persistent vk_shaders.bin & vk_psos_*.bin caches, negative-height
// viewport matching D3D12 clip-Y & winding, Sync/SyncLate 3-slot ring, occlusion queries resolved outside
// render passes, 16:10 Steam Deck viewport centering, BMP capture, and render-thread-safe ImGui_ImplVulkan.

#ifndef ENABLE_HLSL
#define ENABLE_HLSL
#endif
#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#ifndef IMGUI_IMPL_VULKAN_NO_PROTOTYPES
#define IMGUI_IMPL_VULKAN_NO_PROTOTYPES
#endif

#include <glslang/Include/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <glslang/SPIRV/GlslangToSpv.h>

#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#include <vulkan/vulkan.h>

#include <imgui.h>
#include <backends/imgui_impl_vulkan.h>

#include <sys/sysinfo.h>
#include <unistd.h>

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
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "app/app.h"
#include "core/diag.h"
#include "core/log.h"
#include "core/perf.h"
#include "gpu/backend.h"
#include "gpu/dxgi_compat.h"
#include "gpu/shaders.h"
#include "gpu/texture.h"
#include "gpu/texturedumper.h"
#include "gpu/vertex.h"
#include "kernel/kernel.h"

namespace gpu {

namespace {

constexpr int kFrames = 3;
constexpr uint64_t kStaleFrames = 8;
constexpr uint64_t kDefaultUploadSize = 64ull << 20;
constexpr uint64_t kDefaultUploadReserve = 8ull << 20;
constexpr uint32_t kDescSetsPerFrame = 8192;
constexpr uint32_t kQueries = 8192;
constexpr uint32_t kNoQuery = ~0u;
constexpr float kDepthFar = 0.0f;

using PerfClock = std::chrono::steady_clock;
double PerfMs(PerfClock::time_point t) {
    return std::chrono::duration<double, std::milli>(PerfClock::now() - t).count();
}

struct Perf {
    double draw = 0, assemble = 0, bind = 0, sig = 0, texup = 0, compile = 0;
    double clear = 0, copy = 0, present = 0, wait = 0, swap = 0, sync = 0;
    uint64_t draws = 0, verts = 0, upload = 0, overflow = 0, sigs = 0, sig_bytes = 0;
    uint64_t texups = 0, texup_bytes = 0, newtex = 0, targets = 0, rtups = 0;
    uint64_t shrinks = 0, syncs = 0, psos = 0, shaders = 0, raw = 0, lates = 0;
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

// Dynamic Vulkan function table (VK_NO_PROTOTYPES via SDL_Vulkan_GetVkGetInstanceProcAddr)
struct VkApi {
    PFN_vkGetInstanceProcAddr get_inst_proc = nullptr;
    PFN_vkGetDeviceProcAddr get_dev_proc = nullptr;

    // Global
    PFN_vkCreateInstance create_instance = nullptr;
    PFN_vkEnumerateInstanceExtensionProperties enum_inst_exts = nullptr;
    PFN_vkEnumerateInstanceLayerProperties enum_inst_layers = nullptr;

    // Instance
    PFN_vkDestroyInstance destroy_instance = nullptr;
    PFN_vkEnumeratePhysicalDevices enum_phys_devs = nullptr;
    PFN_vkGetPhysicalDeviceProperties get_phys_props = nullptr;
    PFN_vkGetPhysicalDeviceProperties2 get_phys_props2 = nullptr;
    PFN_vkGetPhysicalDeviceFeatures get_phys_feats = nullptr;
    PFN_vkGetPhysicalDeviceFeatures2 get_phys_feats2 = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_phys_mem = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties2 get_phys_mem2 = nullptr;
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_fams = nullptr;
    PFN_vkGetPhysicalDeviceFormatProperties get_fmt_props = nullptr;
    PFN_vkEnumerateDeviceExtensionProperties enum_dev_exts = nullptr;
    PFN_vkCreateDevice create_device = nullptr;
    PFN_vkDestroySurfaceKHR destroy_surface = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceSupportKHR get_surf_support = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR get_surf_caps = nullptr;
    PFN_vkGetPhysicalDeviceSurfaceFormatsKHR get_surf_fmts = nullptr;
    PFN_vkGetPhysicalDeviceSurfacePresentModesKHR get_surf_modes = nullptr;

    // Device
    PFN_vkDestroyDevice destroy_device = nullptr;
    PFN_vkGetDeviceQueue get_queue = nullptr;
    PFN_vkDeviceWaitIdle dev_wait_idle = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkQueuePresentKHR queue_present = nullptr;
    PFN_vkCreateSwapchainKHR create_swapchain = nullptr;
    PFN_vkDestroySwapchainKHR destroy_swapchain = nullptr;
    PFN_vkGetSwapchainImagesKHR get_swapchain_images = nullptr;
    PFN_vkAcquireNextImageKHR acquire_next_image = nullptr;
    PFN_vkCreateCommandPool create_cmd_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_cmd_pool = nullptr;
    PFN_vkResetCommandPool reset_cmd_pool = nullptr;
    PFN_vkAllocateCommandBuffers alloc_cmd_bufs = nullptr;
    PFN_vkBeginCommandBuffer begin_cmd_buf = nullptr;
    PFN_vkEndCommandBuffer end_cmd_buf = nullptr;
    PFN_vkCreateSemaphore create_sem = nullptr;
    PFN_vkDestroySemaphore destroy_sem = nullptr;
    PFN_vkGetSemaphoreCounterValue get_sem_val = nullptr;
    PFN_vkWaitSemaphores wait_sems = nullptr;
    PFN_vkCreateBuffer create_buf = nullptr;
    PFN_vkDestroyBuffer destroy_buf = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buf_mem_req = nullptr;
    PFN_vkBindBufferMemory bind_buf_mem = nullptr;
    PFN_vkCreateImage create_img = nullptr;
    PFN_vkDestroyImage destroy_img = nullptr;
    PFN_vkGetImageMemoryRequirements get_img_mem_req = nullptr;
    PFN_vkBindImageMemory bind_img_mem = nullptr;
    PFN_vkCreateImageView create_img_view = nullptr;
    PFN_vkDestroyImageView destroy_img_view = nullptr;
    PFN_vkAllocateMemory alloc_mem = nullptr;
    PFN_vkFreeMemory free_mem = nullptr;
    PFN_vkMapMemory map_mem = nullptr;
    PFN_vkUnmapMemory unmap_mem = nullptr;
    PFN_vkInvalidateMappedMemoryRanges inv_mem_ranges = nullptr;
    PFN_vkFlushMappedMemoryRanges flush_mem_ranges = nullptr;
    PFN_vkCreateSampler create_sampler = nullptr;
    PFN_vkDestroySampler destroy_sampler = nullptr;
    PFN_vkCreateRenderPass create_rp = nullptr;
    PFN_vkDestroyRenderPass destroy_rp = nullptr;
    PFN_vkCreateFramebuffer create_fb = nullptr;
    PFN_vkDestroyFramebuffer destroy_fb = nullptr;
    PFN_vkCreateShaderModule create_shader = nullptr;
    PFN_vkDestroyShaderModule destroy_shader = nullptr;
    PFN_vkCreateDescriptorSetLayout create_dsl = nullptr;
    PFN_vkDestroyDescriptorSetLayout destroy_dsl = nullptr;
    PFN_vkCreatePipelineLayout create_pipe_layout = nullptr;
    PFN_vkDestroyPipelineLayout destroy_pipe_layout = nullptr;
    PFN_vkCreatePipelineCache create_pipe_cache = nullptr;
    PFN_vkDestroyPipelineCache destroy_pipe_cache = nullptr;
    PFN_vkGetPipelineCacheData get_pipe_cache_data = nullptr;
    PFN_vkCreateGraphicsPipelines create_gfx_pipes = nullptr;
    PFN_vkCreateComputePipelines create_comp_pipes = nullptr;
    PFN_vkDestroyPipeline destroy_pipe = nullptr;
    PFN_vkCreateDescriptorPool create_desc_pool = nullptr;
    PFN_vkDestroyDescriptorPool destroy_desc_pool = nullptr;
    PFN_vkResetDescriptorPool reset_desc_pool = nullptr;
    PFN_vkAllocateDescriptorSets alloc_desc_sets = nullptr;
    PFN_vkUpdateDescriptorSets update_desc_sets = nullptr;
    PFN_vkCreateQueryPool create_query_pool = nullptr;
    PFN_vkDestroyQueryPool destroy_query_pool = nullptr;
    PFN_vkGetQueryPoolResults get_query_results = nullptr;
    PFN_vkCmdPipelineBarrier cmd_barrier = nullptr;
    PFN_vkCmdBeginRenderPass cmd_begin_rp = nullptr;
    PFN_vkCmdEndRenderPass cmd_end_rp = nullptr;
    PFN_vkCmdBindPipeline cmd_bind_pipe = nullptr;
    PFN_vkCmdBindDescriptorSets cmd_bind_ds = nullptr;
    PFN_vkCmdSetViewport cmd_set_vp = nullptr;
    PFN_vkCmdSetScissor cmd_set_sc = nullptr;
    PFN_vkCmdSetBlendConstants cmd_set_blend = nullptr;
    PFN_vkCmdSetStencilReference cmd_set_sten_ref = nullptr;
    PFN_vkCmdBindVertexBuffers cmd_bind_vbs = nullptr;
    PFN_vkCmdBindIndexBuffer cmd_bind_ib = nullptr;
    PFN_vkCmdDraw cmd_draw = nullptr;
    PFN_vkCmdDrawIndexed cmd_draw_indexed = nullptr;
    PFN_vkCmdClearAttachments cmd_clear_att = nullptr;
    PFN_vkCmdClearColorImage cmd_clear_color = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buf_to_img = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_img_to_buf = nullptr;
    PFN_vkCmdCopyImage cmd_copy_img = nullptr;
    PFN_vkCmdResetQueryPool cmd_reset_qp = nullptr;
    PFN_vkCmdBeginQuery cmd_begin_q = nullptr;
    PFN_vkCmdEndQuery cmd_end_q = nullptr;
    PFN_vkCmdCopyQueryPoolResults cmd_copy_qp_res = nullptr;
    PFN_vkCmdWriteTimestamp cmd_write_ts = nullptr;

    bool LoadGlobal() {
        get_inst_proc = reinterpret_cast<PFN_vkGetInstanceProcAddr>(SDL_Vulkan_GetVkGetInstanceProcAddr());
        if (!get_inst_proc) return false;
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(get_inst_proc(VK_NULL_HANDLE, name));
            return fn != nullptr;
        };
        return load(create_instance, "vkCreateInstance") &&
               load(enum_inst_exts, "vkEnumerateInstanceExtensionProperties") &&
               load(enum_inst_layers, "vkEnumerateInstanceLayerProperties");
    }

    bool LoadInstance(VkInstance inst) {
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(get_inst_proc(inst, name));
            return fn != nullptr;
        };
        bool ok = true;
        ok &= load(destroy_instance, "vkDestroyInstance");
        ok &= load(enum_phys_devs, "vkEnumeratePhysicalDevices");
        ok &= load(get_phys_props, "vkGetPhysicalDeviceProperties");
        ok &= load(get_phys_props2, "vkGetPhysicalDeviceProperties2");
        ok &= load(get_phys_feats, "vkGetPhysicalDeviceFeatures");
        ok &= load(get_phys_feats2, "vkGetPhysicalDeviceFeatures2");
        ok &= load(get_phys_mem, "vkGetPhysicalDeviceMemoryProperties");
        ok &= load(get_phys_mem2, "vkGetPhysicalDeviceMemoryProperties2");
        ok &= load(get_queue_fams, "vkGetPhysicalDeviceQueueFamilyProperties");
        ok &= load(get_fmt_props, "vkGetPhysicalDeviceFormatProperties");
        ok &= load(enum_dev_exts, "vkEnumerateDeviceExtensionProperties");
        ok &= load(create_device, "vkCreateDevice");
        ok &= load(get_dev_proc, "vkGetDeviceProcAddr");
        ok &= load(destroy_surface, "vkDestroySurfaceKHR");
        ok &= load(get_surf_support, "vkGetPhysicalDeviceSurfaceSupportKHR");
        ok &= load(get_surf_caps, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR");
        ok &= load(get_surf_fmts, "vkGetPhysicalDeviceSurfaceFormatsKHR");
        ok &= load(get_surf_modes, "vkGetPhysicalDeviceSurfacePresentModesKHR");
        return ok;
    }

    bool LoadDevice(VkDevice dev) {
        auto load = [&](auto& fn, const char* name) {
            fn = reinterpret_cast<std::remove_reference_t<decltype(fn)>>(get_dev_proc(dev, name));
            return fn != nullptr;
        };
        bool ok = true;
        ok &= load(destroy_device, "vkDestroyDevice");
        ok &= load(get_queue, "vkGetDeviceQueue");
        ok &= load(dev_wait_idle, "vkDeviceWaitIdle");
        ok &= load(queue_submit, "vkQueueSubmit");
        ok &= load(queue_present, "vkQueuePresentKHR");
        ok &= load(create_swapchain, "vkCreateSwapchainKHR");
        ok &= load(destroy_swapchain, "vkDestroySwapchainKHR");
        ok &= load(get_swapchain_images, "vkGetSwapchainImagesKHR");
        ok &= load(acquire_next_image, "vkAcquireNextImageKHR");
        ok &= load(create_cmd_pool, "vkCreateCommandPool");
        ok &= load(destroy_cmd_pool, "vkDestroyCommandPool");
        ok &= load(reset_cmd_pool, "vkResetCommandPool");
        ok &= load(alloc_cmd_bufs, "vkAllocateCommandBuffers");
        ok &= load(begin_cmd_buf, "vkBeginCommandBuffer");
        ok &= load(end_cmd_buf, "vkEndCommandBuffer");
        ok &= load(create_sem, "vkCreateSemaphore");
        ok &= load(destroy_sem, "vkDestroySemaphore");
        ok &= load(get_sem_val, "vkGetSemaphoreCounterValue");
        ok &= load(wait_sems, "vkWaitSemaphores");
        ok &= load(create_buf, "vkCreateBuffer");
        ok &= load(destroy_buf, "vkDestroyBuffer");
        ok &= load(get_buf_mem_req, "vkGetBufferMemoryRequirements");
        ok &= load(bind_buf_mem, "vkBindBufferMemory");
        ok &= load(create_img, "vkCreateImage");
        ok &= load(destroy_img, "vkDestroyImage");
        ok &= load(get_img_mem_req, "vkGetImageMemoryRequirements");
        ok &= load(bind_img_mem, "vkBindImageMemory");
        ok &= load(create_img_view, "vkCreateImageView");
        ok &= load(destroy_img_view, "vkDestroyImageView");
        ok &= load(alloc_mem, "vkAllocateMemory");
        ok &= load(free_mem, "vkFreeMemory");
        ok &= load(map_mem, "vkMapMemory");
        ok &= load(unmap_mem, "vkUnmapMemory");
        ok &= load(inv_mem_ranges, "vkInvalidateMappedMemoryRanges");
        ok &= load(flush_mem_ranges, "vkFlushMappedMemoryRanges");
        ok &= load(create_sampler, "vkCreateSampler");
        ok &= load(destroy_sampler, "vkDestroySampler");
        ok &= load(create_rp, "vkCreateRenderPass");
        ok &= load(destroy_rp, "vkDestroyRenderPass");
        ok &= load(create_fb, "vkCreateFramebuffer");
        ok &= load(destroy_fb, "vkDestroyFramebuffer");
        ok &= load(create_shader, "vkCreateShaderModule");
        ok &= load(destroy_shader, "vkDestroyShaderModule");
        ok &= load(create_dsl, "vkCreateDescriptorSetLayout");
        ok &= load(destroy_dsl, "vkDestroyDescriptorSetLayout");
        ok &= load(create_pipe_layout, "vkCreatePipelineLayout");
        ok &= load(destroy_pipe_layout, "vkDestroyPipelineLayout");
        ok &= load(create_pipe_cache, "vkCreatePipelineCache");
        ok &= load(destroy_pipe_cache, "vkDestroyPipelineCache");
        ok &= load(get_pipe_cache_data, "vkGetPipelineCacheData");
        ok &= load(create_gfx_pipes, "vkCreateGraphicsPipelines");
        ok &= load(create_comp_pipes, "vkCreateComputePipelines");
        ok &= load(destroy_pipe, "vkDestroyPipeline");
        ok &= load(create_desc_pool, "vkCreateDescriptorPool");
        ok &= load(destroy_desc_pool, "vkDestroyDescriptorPool");
        ok &= load(reset_desc_pool, "vkResetDescriptorPool");
        ok &= load(alloc_desc_sets, "vkAllocateDescriptorSets");
        ok &= load(update_desc_sets, "vkUpdateDescriptorSets");
        ok &= load(create_query_pool, "vkCreateQueryPool");
        ok &= load(destroy_query_pool, "vkDestroyQueryPool");
        ok &= load(get_query_results, "vkGetQueryPoolResults");
        ok &= load(cmd_barrier, "vkCmdPipelineBarrier");
        ok &= load(cmd_begin_rp, "vkCmdBeginRenderPass");
        ok &= load(cmd_end_rp, "vkCmdEndRenderPass");
        ok &= load(cmd_bind_pipe, "vkCmdBindPipeline");
        ok &= load(cmd_bind_ds, "vkCmdBindDescriptorSets");
        ok &= load(cmd_set_vp, "vkCmdSetViewport");
        ok &= load(cmd_set_sc, "vkCmdSetScissor");
        ok &= load(cmd_set_blend, "vkCmdSetBlendConstants");
        ok &= load(cmd_set_sten_ref, "vkCmdSetStencilReference");
        ok &= load(cmd_bind_vbs, "vkCmdBindVertexBuffers");
        ok &= load(cmd_bind_ib, "vkCmdBindIndexBuffer");
        ok &= load(cmd_draw, "vkCmdDraw");
        ok &= load(cmd_draw_indexed, "vkCmdDrawIndexed");
        ok &= load(cmd_clear_att, "vkCmdClearAttachments");
        ok &= load(cmd_clear_color, "vkCmdClearColorImage");
        ok &= load(cmd_copy_buf_to_img, "vkCmdCopyBufferToImage");
        ok &= load(cmd_copy_img_to_buf, "vkCmdCopyImageToBuffer");
        ok &= load(cmd_copy_img, "vkCmdCopyImage");
        ok &= load(cmd_reset_qp, "vkCmdResetQueryPool");
        ok &= load(cmd_begin_q, "vkCmdBeginQuery");
        ok &= load(cmd_end_q, "vkCmdEndQuery");
        ok &= load(cmd_copy_qp_res, "vkCmdCopyQueryPoolResults");
        ok &= load(cmd_write_ts, "vkCmdWriteTimestamp");
        return ok;
    }
};

// --- HLSL built-in helper shaders (identical logic to d3d12.cpp) ---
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

std::string SpriteHlsl() {
    std::string s = PointHlsl();
    size_t pos = s.find("[maxvertexcount");
    if (pos != std::string::npos) s.erase(pos);
    return s + R"([maxvertexcount(4)]
void main(point VOut v[1], inout TriangleStream<VOut> strip) {
    float2 half_size = v[0].tc3.x * v[0].pos.w / surf.xy;
    for (int i = 0; i < 4; i++) {
        VOut o = v[0];
        float2 corner = float2(i & 1, i >> 1);
        o.pos.x += (corner.x * 2 - 1) * half_size.x;
        o.pos.y -= (corner.y * 2 - 1) * half_size.y;
        o.tc0 = float4(corner, 0, 1);
        o.tc3 = o.tc0;
        strip.Append(o);
    }
}
)";
}

// --- glslang 11.8.0 Resource Limits & Deterministic HLSL Sanitizer ---
const TBuiltInResource& GlslangDefaultResources() {
    static const TBuiltInResource r = [] {
        TBuiltInResource b{};
        b.maxLights = 32;
        b.maxClipPlanes = 6;
        b.maxTextureUnits = 32;
        b.maxTextureCoords = 32;
        b.maxVertexAttribs = 64;
        b.maxVertexUniformComponents = 4096;
        b.maxVaryingFloats = 64;
        b.maxVertexTextureImageUnits = 32;
        b.maxCombinedTextureImageUnits = 80;
        b.maxTextureImageUnits = 32;
        b.maxFragmentUniformComponents = 4096;
        b.maxDrawBuffers = 32;
        b.maxVertexUniformVectors = 128;
        b.maxVaryingVectors = 16;
        b.maxFragmentUniformVectors = 128;
        b.maxVertexOutputVectors = 16;
        b.maxFragmentInputVectors = 16;
        b.minProgramTexelOffset = -8;
        b.maxProgramTexelOffset = 7;
        b.maxClipDistances = 8;
        b.maxComputeWorkGroupCountX = 65535;
        b.maxComputeWorkGroupCountY = 65535;
        b.maxComputeWorkGroupCountZ = 65535;
        b.maxComputeWorkGroupSizeX = 1024;
        b.maxComputeWorkGroupSizeY = 1024;
        b.maxComputeWorkGroupSizeZ = 64;
        b.maxComputeUniformComponents = 1024;
        b.maxComputeTextureImageUnits = 16;
        b.maxComputeImageUniforms = 8;
        b.maxComputeAtomicCounters = 8;
        b.maxComputeAtomicCounterBuffers = 1;
        b.maxVaryingComponents = 64;
        b.maxVertexOutputComponents = 64;
        b.maxGeometryInputComponents = 64;
        b.maxGeometryOutputComponents = 128;
        b.maxFragmentInputComponents = 128;
        b.maxImageUnits = 8;
        b.maxCombinedImageUnitsAndFragmentOutputs = 8;
        b.maxCombinedShaderOutputResources = 8;
        b.maxImageSamples = 0;
        b.maxVertexImageUniforms = 0;
        b.maxTessControlImageUniforms = 0;
        b.maxTessEvaluationImageUniforms = 0;
        b.maxGeometryImageUniforms = 0;
        b.maxFragmentImageUniforms = 8;
        b.maxCombinedImageUniforms = 8;
        b.maxGeometryTextureImageUnits = 16;
        b.maxGeometryOutputVertices = 256;
        b.maxGeometryTotalOutputComponents = 1024;
        b.maxGeometryUniformComponents = 1024;
        b.maxGeometryVaryingComponents = 64;
        b.maxTessControlInputComponents = 128;
        b.maxTessControlOutputComponents = 128;
        b.maxTessControlTextureImageUnits = 16;
        b.maxTessControlUniformComponents = 1024;
        b.maxTessControlTotalOutputComponents = 4096;
        b.maxTessEvaluationInputComponents = 128;
        b.maxTessEvaluationOutputComponents = 128;
        b.maxTessEvaluationTextureImageUnits = 16;
        b.maxTessEvaluationUniformComponents = 1024;
        b.maxTessPatchComponents = 120;
        b.maxPatchVertices = 32;
        b.maxTessGenLevel = 64;
        b.maxViewports = 16;
        b.maxVertexAtomicCounters = 0;
        b.maxTessControlAtomicCounters = 0;
        b.maxTessEvaluationAtomicCounters = 0;
        b.maxGeometryAtomicCounters = 0;
        b.maxFragmentAtomicCounters = 8;
        b.maxCombinedAtomicCounters = 8;
        b.maxAtomicCounterBindings = 1;
        b.maxVertexAtomicCounterBuffers = 0;
        b.maxTessControlAtomicCounterBuffers = 0;
        b.maxTessEvaluationAtomicCounterBuffers = 0;
        b.maxGeometryAtomicCounterBuffers = 0;
        b.maxFragmentAtomicCounterBuffers = 1;
        b.maxCombinedAtomicCounterBuffers = 1;
        b.maxAtomicCounterBufferSize = 16384;
        b.maxTransformFeedbackBuffers = 4;
        b.maxTransformFeedbackInterleavedComponents = 64;
        b.maxCullDistances = 8;
        b.maxCombinedClipAndCullDistances = 8;
        b.maxSamples = 4;
        b.maxMeshOutputVerticesNV = 256;
        b.maxMeshOutputPrimitivesNV = 512;
        b.maxMeshWorkGroupSizeX_NV = 32;
        b.maxMeshWorkGroupSizeY_NV = 1;
        b.maxMeshWorkGroupSizeZ_NV = 1;
        b.maxTaskWorkGroupSizeX_NV = 32;
        b.maxTaskWorkGroupSizeY_NV = 1;
        b.maxTaskWorkGroupSizeZ_NV = 1;
        b.maxMeshViewCountNV = 4;
        b.maxDualSourceDrawBuffersEXT = 1;
        b.limits.nonInductiveForLoops = true;
        b.limits.whileLoops = true;
        b.limits.doWhileLoops = true;
        b.limits.generalUniformIndexing = true;
        b.limits.generalAttributeMatrixVectorIndexing = true;
        b.limits.generalVaryingIndexing = true;
        b.limits.generalSamplerIndexing = true;
        b.limits.generalVariableIndexing = true;
        b.limits.generalConstantMatrixVectorIndexing = true;
        return b;
    }();
    return r;
}

void ReplaceAll(std::string& s, const char* from, const char* to) {
    size_t flen = std::strlen(from);
    size_t tlen = std::strlen(to);
    size_t pos = 0;
    while ((pos = s.find(from, pos)) != std::string::npos) {
        s.replace(pos, flen, to);
        pos += tlen;
    }
}

std::string SanitizeHlslForGlslang(std::string s) {
    // 1. FXC-only INF literals
    ReplaceAll(s, "-1.#INF", "asfloat(0xFF800000u)");
    ReplaceAll(s, "1.#INF", "asfloat(0x7F800000u)");

    // 2. Vector bool4 || bool4 in mac_mul
    ReplaceAll(s,
               "float4 mac_mul(float4 a, float4 b) { return (a == 0 || b == 0) ? (float4)0 : a * b; }",
               "float4 mac_mul(float4 a, float4 b) { return float4((a.x == 0.0 || b.x == 0.0) ? 0.0 : a.x * b.x, "
               "(a.y == 0.0 || b.y == 0.0) ? 0.0 : a.y * b.y, (a.z == 0.0 || b.z == 0.0) ? 0.0 : a.z * b.z, "
               "(a.w == 0.0 || b.w == 0.0) ? 0.0 : a.w * b.w); }");

    // 3. UnpackNp3 implicit int -> float3 max()
    ReplaceAll(s, "max(float3(v) / float3(1023, 1023, 511), -1)",
               "max(float3(v) / float3(1023.0, 1023.0, 511.0), float3(-1.0, -1.0, -1.0))");

    // 4. QuadHlsl unstretch float ternary + scalar 0 branch
    ReplaceAll(s,
               "return t + (d.x ? d.x / g.x * ddx(t) : 0) + (d.y ? d.y / g.y * ddy(t) : 0);",
               "return t + (d.x != 0.0 ? (d.x / g.x) * ddx(t) : float4(0.0, 0.0, 0.0, 0.0)) + "
               "(d.y != 0.0 ? (d.y / g.y) * ddy(t) : float4(0.0, 0.0, 0.0, 0.0));");

    // 5. sbyte vector ternary with scalar branches
    ReplaceAll(s,
               "float3 sbyte(float3 u, float lo, float hi, float d) { float3 b = u * 255; return (b - (b >= 128 ? hi : lo)) / d; }",
               "float3 sbyte(float3 u, float lo, float hi, float d) { float3 b = u * 255.0; return (b - "
               "float3(b.x >= 128.0 ? hi : lo, b.y >= 128.0 ? hi : lo, b.z >= 128.0 ? hi : lo)) / d; }");

    // 6. Macro-inline shadow() to eliminate opaque Texture2D/SamplerComparisonState function parameters
    const char* kShadowRev =
        "float4 shadow(Texture2D<float> t, SamplerComparisonState s, float2 uv, float z, int fmt, float2 px, float2 size) {\n"
        "    float mx = fmt == 2 ? 65535.0 : 16777215.0;\n"
        "    return t.SampleCmpLevelZero(s, uv, 1 - clamp(z, 0, mx) / mx).xxxx;\n"
        "}";
    const char* kShadowRevRepl =
        "float _shadow_ref(float z, int fmt) { float mx = fmt == 2 ? 65535.0 : 16777215.0; return 1.0 - clamp(z, 0.0, mx) / mx; }\n"
        "#define shadow(t, s, uv, z, fmt, px, size) ((t).SampleCmpLevelZero((s), (uv), _shadow_ref((z), (fmt))).xxxx)";
    ReplaceAll(s, kShadowRev, kShadowRevRepl);

    // 7. Specialize spreadtap() per stage (eliminates opaque Texture2D/SamplerState function parameters)
    const char* kSpreadDef =
        "float4 spreadtap(Texture2D t, SamplerState s, float2 uv, float4 w, float m) {\n"
        "    float4 c = 0;\n"
        "    int n = (int)w.z;\n"
        "    for (int y = 0; y < n; y++)\n"
        "        for (int x = 0; x < n; x++) {\n"
        "            float4 v = t.SampleLevel(s, uv + w.xy * (float2(x, y) - (n - 1) * 0.5), 0);\n"
        "            c += float4(saturate(v.rgb * m), v.a);\n"
        "        }\n"
        "    return c / (n * n);\n"
        "}\n";
    if (size_t sp_pos = s.find(kSpreadDef); sp_pos != std::string::npos) {
        s.erase(sp_pos, std::strlen(kSpreadDef));
        std::string helpers;
        for (int i = 0; i < 4; ++i) {
            char call[32];
            std::snprintf(call, sizeof(call), "spreadtap(tex%d, smp%d, ", i, i);
            if (s.find(call) != std::string::npos) {
                char repl[32];
                std::snprintf(repl, sizeof(repl), "spreadtap_%d(", i);
                ReplaceAll(s, call, repl);
                char fn[512];
                std::snprintf(fn, sizeof(fn),
                              "float4 spreadtap_%d(float2 uv, float4 w, float m) {\n"
                              "    float4 c = float4(0.0, 0.0, 0.0, 0.0);\n"
                              "    int n = (int)w.z;\n"
                              "    for (int y = 0; y < n; y++)\n"
                              "        for (int x = 0; x < n; x++) {\n"
                              "            float4 v = tex%d.SampleLevel(smp%d, uv + w.xy * (float2(x, y) - (n - 1) * 0.5), 0);\n"
                              "            c += float4(saturate(v.rgb * m), v.a);\n"
                              "        }\n"
                              "    return c / float(n * n);\n"
                              "}\n",
                              i, i, i);
                helpers += fn;
            }
        }
        if (!helpers.empty()) {
            size_t main_pos = s.find("float4 main(");
            if (main_pos != std::string::npos) s.insert(main_pos, helpers);
        }
    }

    // 8. (shaderStorageImageWriteWithoutFormat is enabled on VkDevice; no [[vk::image_format]] needed for glslang 11.8)

    // 9. Inject explicit [[vk::location(N)]] on sparse ATTR0..15 and fixed VOut/O/VSOut varyings
    for (int r = 0; r < 16; ++r) {
        const char* types[3] = {"float4", "int4", "uint"};
        for (const char* ty : types) {
            char from[64], to[96];
            std::snprintf(from, sizeof(from), "    %s v%d : ATTR%d;", ty, r, r);
            std::snprintf(to, sizeof(to), "    [[vk::location(%d)]] %s v%d : ATTR%d;", r, ty, r, r);
            ReplaceAll(s, from, to);
        }
    }
    struct SemLoc {
        const char* pat;
        const char* repl;
    };
    static constexpr SemLoc kVaryings[] = {
        {"    float4 d0 : COLOR0;", "    [[vk::location(0)]] float4 d0 : COLOR0;"},
        {"    float4 d1 : COLOR1;", "    [[vk::location(1)]] float4 d1 : COLOR1;"},
        {"    float4 b0 : COLOR2;", "    [[vk::location(2)]] float4 b0 : COLOR2;"},
        {"    float4 b1 : COLOR3;", "    [[vk::location(3)]] float4 b1 : COLOR3;"},
        {"    float4 tc0 : TEXCOORD0;", "    [[vk::location(4)]] float4 tc0 : TEXCOORD0;"},
        {"    float4 tc1 : TEXCOORD1;", "    [[vk::location(5)]] float4 tc1 : TEXCOORD1;"},
        {"    float4 tc2 : TEXCOORD2;", "    [[vk::location(6)]] float4 tc2 : TEXCOORD2;"},
        {"    float4 tc3 : TEXCOORD3;", "    [[vk::location(7)]] float4 tc3 : TEXCOORD3;"},
        {"    float fogamt : TEXCOORD4;", "    [[vk::location(8)]] float fogamt : TEXCOORD4;"},
        {"    noperspective float4 e : TEXCOORD5;", "    [[vk::location(9)]] noperspective float4 e : TEXCOORD5;"},
        {"float2 uv : TEXCOORD0;", "[[vk::location(4)]] float2 uv : TEXCOORD0;"},
    };
    for (const auto& sl : kVaryings) ReplaceAll(s, sl.pat, sl.repl);

    return s;
}

EShLanguage ProfileToStage(const char* profile) {
    if (!profile || !profile[0]) return EShLangFragment;
    if (profile[0] == 'v' || profile[0] == 'V') return EShLangVertex;
    if (profile[0] == 'p' || profile[0] == 'P') return EShLangFragment;
    if (profile[0] == 'g' || profile[0] == 'G') return EShLangGeometry;
    if (profile[0] == 'c' || profile[0] == 'C') return EShLangCompute;
    return EShLangFragment;
}

bool CompileHlslToSpirv(const std::string& raw_src, const char* entry, const char* profile,
                        std::vector<uint32_t>& out_spv, std::string& out_err) {
    static std::once_flag init_once;
    std::call_once(init_once, [] { glslang::InitializeProcess(); });

    std::string src = SanitizeHlslForGlslang(raw_src);
    EShLanguage stage = ProfileToStage(profile);
    glslang::TShader shader(stage);
    const char* strs[1] = {src.c_str()};
    int lens[1] = {int(src.size())};
    shader.setStringsWithLengths(strs, lens, 1);
    shader.setEntryPoint("main");
    shader.setSourceEntryPoint(entry);
    shader.setEnvInput(glslang::EShSourceHlsl, stage, glslang::EShClientVulkan, 100);
    shader.setEnvClient(glslang::EShClientVulkan, glslang::EShTargetVulkan_1_2);
    shader.setEnvTarget(glslang::EShTargetSpv, glslang::EShTargetSpv_1_5);
    shader.setHlslIoMapping(true);
    shader.setAutoMapBindings(true);
    shader.setAutoMapLocations(true);
    shader.setShiftBinding(glslang::EResUbo, 0);
    shader.setShiftBinding(glslang::EResTexture, 4);
    shader.setShiftBinding(glslang::EResSampler, 12);
    shader.setShiftBinding(glslang::EResUav, 20);
    shader.setShiftBinding(glslang::EResImage, 20);

    EShMessages msgs = static_cast<EShMessages>(EShMsgSpvRules | EShMsgVulkanRules | EShMsgReadHlsl |
                                                EShMsgHlslOffsets | EShMsgHlslLegalization);
    if (!shader.parse(&GlslangDefaultResources(), 100, false, msgs)) {
        out_err = shader.getInfoLog();
        return false;
    }

    glslang::TProgram program;
    program.addShader(&shader);
    if (!program.link(msgs) || !program.mapIO()) {
        out_err = program.getInfoLog();
        return false;
    }

    glslang::TIntermediate* inter = program.getIntermediate(stage);
    if (!inter) {
        out_err = "glslang: missing intermediate representation";
        return false;
    }

    spv::SpvBuildLogger logger;
    glslang::SpvOptions opts{};
    opts.disableOptimizer = true;
    opts.optimizeSize = false;
    opts.validate = false;
    out_spv.clear();
    glslang::GlslangToSpv(*inter, out_spv, &logger, &opts);
    if (out_spv.empty()) {
        out_err = logger.getAllMessages();
        return false;
    }
    return true;
}

// --- Format & State Mapping Helpers ---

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

VkFormat DxgiToVkFormat(DXGI_FORMAT f) {
    switch (f) {
        case DXGI_FORMAT_R32_FLOAT: return VK_FORMAT_R32_SFLOAT;
        case DXGI_FORMAT_R32G32_FLOAT: return VK_FORMAT_R32G32_SFLOAT;
        case DXGI_FORMAT_R32G32B32_FLOAT: return VK_FORMAT_R32G32B32_SFLOAT;
        case DXGI_FORMAT_R32G32B32A32_FLOAT: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case DXGI_FORMAT_B8G8R8A8_UNORM: return VK_FORMAT_B8G8R8A8_UNORM;
        case DXGI_FORMAT_R8G8B8A8_UNORM: return VK_FORMAT_R8G8B8A8_UNORM;
        case DXGI_FORMAT_R16_SNORM: return VK_FORMAT_R16_SNORM;
        case DXGI_FORMAT_R16G16_SNORM: return VK_FORMAT_R16G16_SNORM;
        case DXGI_FORMAT_R16G16B16A16_SNORM: return VK_FORMAT_R16G16B16A16_SNORM;
        case DXGI_FORMAT_R8_UNORM: return VK_FORMAT_R8_UNORM;
        case DXGI_FORMAT_R8G8_UNORM: return VK_FORMAT_R8G8_UNORM;
        case DXGI_FORMAT_R16_SINT: return VK_FORMAT_R16_SINT;
        case DXGI_FORMAT_R16G16_SINT: return VK_FORMAT_R16G16_SINT;
        case DXGI_FORMAT_R16G16B16A16_SINT: return VK_FORMAT_R16G16B16A16_SINT;
        case DXGI_FORMAT_R32_UINT: return VK_FORMAT_R32_UINT;
        case DXGI_FORMAT_R16_UNORM: return VK_FORMAT_R16_UNORM;
        case DXGI_FORMAT_R16_UINT: return VK_FORMAT_R16_UINT;
        case DXGI_FORMAT_R16G16_FLOAT: return VK_FORMAT_R16G16_SFLOAT;
        case DXGI_FORMAT_BC1_UNORM: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case DXGI_FORMAT_BC2_UNORM: return VK_FORMAT_BC2_UNORM_BLOCK;
        case DXGI_FORMAT_BC3_UNORM: return VK_FORMAT_BC3_UNORM_BLOCK;
        case DXGI_FORMAT_BC7_UNORM: return VK_FORMAT_BC7_UNORM_BLOCK;
        default: return VK_FORMAT_B8G8R8A8_UNORM;
    }
}

VkFormat HostVkFormat(Host h) {
    switch (h) {
        case Host::BC1: return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;  // 1-bit alpha cutouts preserved!
        case Host::BC2: return VK_FORMAT_BC2_UNORM_BLOCK;
        case Host::BC3: return VK_FORMAT_BC3_UNORM_BLOCK;
        case Host::R32F: return VK_FORMAT_R32_SFLOAT;
        default: return VK_FORMAT_B8G8R8A8_UNORM;
    }
}

bool IsBlockCompressed(VkFormat f) {
    return f == VK_FORMAT_BC1_RGBA_UNORM_BLOCK || f == VK_FORMAT_BC2_UNORM_BLOCK ||
           f == VK_FORMAT_BC3_UNORM_BLOCK || f == VK_FORMAT_BC7_UNORM_BLOCK;
}

uint32_t VkFormatTexelOrBlockBytes(VkFormat f) {
    switch (f) {
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK: return 8;
        case VK_FORMAT_BC2_UNORM_BLOCK:
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC7_UNORM_BLOCK: return 16;
        case VK_FORMAT_R32_SFLOAT: return 4;
        case VK_FORMAT_R16_UNORM: return 2;
        default: return 4;
    }
}

VkBlendFactor BlendFactor(uint32_t v, bool alpha) {
    switch (v) {
        case 0: return VK_BLEND_FACTOR_ZERO;
        case 1: return VK_BLEND_FACTOR_ONE;
        case 0x300: return alpha ? VK_BLEND_FACTOR_SRC_ALPHA : VK_BLEND_FACTOR_SRC_COLOR;
        case 0x301: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
        case 0x302: return VK_BLEND_FACTOR_SRC_ALPHA;
        case 0x303: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        case 0x304: return VK_BLEND_FACTOR_DST_ALPHA;
        case 0x305: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
        case 0x306: return alpha ? VK_BLEND_FACTOR_DST_ALPHA : VK_BLEND_FACTOR_DST_COLOR;
        case 0x307: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
        case 0x308: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
        case 0x8001: return alpha ? VK_BLEND_FACTOR_CONSTANT_ALPHA : VK_BLEND_FACTOR_CONSTANT_COLOR;
        case 0x8002: return alpha ? VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA : VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
        case 0x8003: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
        case 0x8004: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
        default: return VK_BLEND_FACTOR_ONE;
    }
}

VkBlendOp BlendOpVk(uint32_t v) {
    switch (v) {
        case 0x800A: return VK_BLEND_OP_SUBTRACT;
        case 0x800B: return VK_BLEND_OP_REVERSE_SUBTRACT;
        case 0x8007: return VK_BLEND_OP_MIN;
        case 0x8008: return VK_BLEND_OP_MAX;
        default: return VK_BLEND_OP_ADD;
    }
}

// D3DCMP_NEVER 0x200..0x207 -> 0..7 matching VkCompareOp order identically!
VkCompareOp CmpVk(uint32_t v) {
    uint32_t n = (v >= 0x200 && v <= 0x207) ? (v - 0x200) : 7;
    return static_cast<VkCompareOp>(n);
}

VkCompareOp ReversedCmpVk(uint32_t v) {
    static constexpr uint8_t kMirror[8] = {0, 4, 2, 6, 1, 5, 3, 7};
    return static_cast<VkCompareOp>(kMirror[uint32_t(CmpVk(v))]);
}

VkStencilOp StencilOpVk(uint32_t v) {
    switch (v) {
        case 0: return VK_STENCIL_OP_ZERO;
        case 0x1E01: return VK_STENCIL_OP_REPLACE;
        case 0x1E02: return VK_STENCIL_OP_INCREMENT_AND_CLAMP;
        case 0x1E03: return VK_STENCIL_OP_DECREMENT_AND_CLAMP;
        case 0x150A: return VK_STENCIL_OP_INVERT;
        case 0x8507: return VK_STENCIL_OP_INCREMENT_AND_WRAP;
        case 0x8508: return VK_STENCIL_OP_DECREMENT_AND_WRAP;
        default: return VK_STENCIL_OP_KEEP;
    }
}

VkSamplerAddressMode AddressVk(uint32_t v) {
    switch (v) {
        case 2: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
        case 3:
        case 5: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        case 4: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
        default: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    }
}

constexpr uint32_t kFmtD16 = 0x2C;
constexpr uint32_t kFmtLinD16 = 0x30;
uint8_t ShadowDepthKind(uint32_t format) { return (format == kFmtD16 || format == kFmtLinD16) ? 2 : 1; }
uint32_t GuestPitch(uint32_t width) { return (width * 4 + 63) & ~63u; }
uint32_t SimpleState(const State& s, uint32_t method) { return s.simple[method >> 2]; }

// Read Linux /proc/self/cmdline into argv strings
std::vector<std::string> ReadProcCmdline() {
    std::vector<std::string> args;
    std::ifstream f("/proc/self/cmdline", std::ios::binary);
    if (!f) return args;
    std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    size_t pos = 0;
    while (pos < raw.size()) {
        size_t end = raw.find('\0', pos);
        if (end == std::string::npos) end = raw.size();
        args.push_back(raw.substr(pos, end - pos));
        pos = end + 1;
    }
    return args;
}

bool NoShaderCacheFlag() {
    if (const char* v = std::getenv("XBE_NO_SHADER_CACHE"); v && *v && std::atoi(v) != 0) return true;
    for (const auto& a : ReadProcCmdline()) {
        if (a == "--no-shader-cache") return true;
    }
    return false;
}

std::string LowerAscii(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

uint64_t TotalSystemRamBytes() {
    struct sysinfo si{};
    if (sysinfo(&si) == 0) return uint64_t(si.totalram) * uint64_t(si.mem_unit);
    return 16ull << 30;
}

// --- Data Structures ---

struct Target {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView att_view = VK_NULL_HANDLE;  // COLOR for RT, DEPTH|STENCIL for DS
    VkImageView srv_view = VK_NULL_HANDLE;  // COLOR for RT, DEPTH only for DS
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkFormat vk_fmt = VK_FORMAT_B8G8R8A8_UNORM;

    // Self-sampling feedback copy
    VkImage fb_img = VK_NULL_HANDLE;
    VkDeviceMemory fb_mem = VK_NULL_HANDLE;
    VkImageView fb_view = VK_NULL_HANDLE;
    VkImageLayout fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    uint32_t data = 0;
    uint32_t gw = 0, gh = 0;
    uint32_t w = 0, h = 0;
    uint32_t bytes = 0;
    uint64_t epoch = 0;
    uint64_t sig = 0;
    bool depth = false;
    bool drawn = false;
    float range = 1.0f;
    std::vector<uint8_t> read;
};

struct Tex {
    VkImage img = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint32_t slab_id = UINT32_MAX;
    VkDeviceSize slab_off = 0;
    VkDeviceSize slab_size = 0;
    bool needs_aliasing_barrier = false;
    VkImageView view = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkFormat vk_fmt = VK_FORMAT_B8G8R8A8_UNORM;
    TextureDesc d{};
    uint32_t levels = 1;
    uint32_t width = 0, height = 0;
    uint64_t sig = 0;
    uint64_t epoch = 0;
    uint64_t frame = 0;
    uint64_t palette = 0;
    const Tex* swap = nullptr;
    uint64_t pack_key = 0;
    uint32_t pack_gen = 0;
};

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

bool LatchCpuWrite(Target& t) {
    uint64_t e = DirtyEpoch(t.data);
    if (e <= t.epoch) return false;
    t.epoch = e;
    uint64_t sig = MemSig(t.data, t.bytes);
    if (sig == t.sig && !Changed(t)) return false;
    t.sig = sig;
    return true;
}

struct PsoKey {
    uint64_t vs;
    uint64_t ps;
    uint32_t regs;
    uint32_t topo;
    uint32_t strip;
    uint32_t has_rt;
    uint32_t has_ds;
    uint32_t elements[16];
    uint16_t strides[16];
    uint32_t buf_count;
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
    uint32_t sprite;
};

struct BlitOptions {
    bool gamma = false;
    bool alpha = false;
    uint32_t taps = 1;
    float mul = 1.0f;
    VkFormat rtv = VK_FORMAT_B8G8R8A8_UNORM;
    bool over = false;
};

struct DrawTextures {
    TexInfo info[4]{};
    VkImageView views[4]{};
    VkImage imgs[4]{};
    VkFormat fmts[4]{};
    uint32_t mips[4] = {1, 1, 1, 1};
    bool rt[4] = {};
    float k[4] = {1, 1, 1, 1};
    float wide[4] = {};
};

struct DrawShaders {
    bool prog = false;
    bool quad = false;
    bool fixed_transform = false;
    bool sprite = false;
    FixedKey fk{};
    uint64_t vkey = 0, vh = 0;
    uint64_t pkey = 0, ph = 0;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModule ps_mod = VK_NULL_HANDLE;
};

struct GuestExtent {
    uint32_t w;
    uint32_t h;
};

struct UsedTarget {
    uint32_t data = 0;
    uint64_t frame = UINT64_MAX;
};

struct DeferredDestroy {
    VkImage img = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkFramebuffer fb = VK_NULL_HANDLE;
    uint32_t slab_id = UINT32_MAX;
    VkDeviceSize slab_off = 0;
    VkDeviceSize slab_size = 0;
};

struct DrawBinds {
    VkPipeline pso = VK_NULL_HANDLE;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    uint32_t dyn_off[2] = {UINT32_MAX, UINT32_MAX};
    bool has_vp = false;
    VkViewport vp{};
    bool has_sc = false;
    VkRect2D sc{};
    bool has_blend = false;
    float blend[4] = {};
    bool has_sten = false;
    uint32_t sten_ref = 0;
};

// Global shared state (matches d3d12.cpp API surface)
std::atomic<CameraCallback> g_camera_cb{nullptr};
std::atomic<Upscaler*> g_upscaler{nullptr};
std::mutex g_caps_lock;
GpuCaps g_gpu_caps{};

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

uint64_t NowMonoMs() {
    return uint64_t(
        std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
            .count());
}

std::mutex g_bb_cap_lock;
std::filesystem::path g_bb_cap_path;

bool TakeBackbufferCapture(std::filesystem::path& out) {
    std::lock_guard<std::mutex> lock(g_bb_cap_lock);
    if (g_bb_cap_path.empty()) return false;
    out = std::move(g_bb_cap_path);
    g_bb_cap_path.clear();
    return true;
}

bool WriteBmp32(const std::filesystem::path& path, uint32_t w, uint32_t h, const std::vector<uint8_t>& px,
                bool swizzle_rb) {
    if (!w || !h || px.size() < size_t(w) * h * 4) return false;
    std::error_code ec;
    if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), ec);
    FILE* f = std::fopen(path.c_str(), "wb");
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
    bool ok = std::fwrite(hd, 1, 54, f) == 54;
    if (ok) {
        if (!swizzle_rb) {
            ok = std::fwrite(px.data(), 1, img_bytes, f) == img_bytes;
        } else {
            std::vector<uint8_t> bgra(img_bytes);
            for (size_t i = 0; i < img_bytes; i += 4) {
                bgra[i + 0] = px[i + 2];
                bgra[i + 1] = px[i + 1];
                bgra[i + 2] = px[i + 0];
                bgra[i + 3] = px[i + 3];
            }
            ok = std::fwrite(bgra.data(), 1, img_bytes, f) == img_bytes;
        }
    }
    std::fclose(f);
    return ok;
}

// Persistent disk cache headers
struct VkShaderCacheHeader {
    char magic[4];
    uint32_t version;
    uint32_t abi;
    uint32_t reserved;
};

struct VkPsoCacheHeader {
    char magic[4];
    uint32_t version;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint8_t uuid[VK_UUID_SIZE];
    uint32_t blob_size;
    uint32_t reserved;
};

struct VkPsoMetaHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t sizeof_pso_key;
    uint32_t vendor_id;
    uint32_t device_id;
    uint32_t driver_version;
    uint8_t uuid[VK_UUID_SIZE];
    uint32_t src_count;
    uint32_t pso_count;
};

constexpr uint32_t kVkPsoMetaMagic = 0x50534F4Du;
constexpr uint32_t kVkPsoMetaVersion = 2u;
constexpr uint32_t kRecipeCacheMagic = 0x43524258u;  // 'XBRC'
constexpr uint32_t kRecipeCacheVersion = 2u;
constexpr VkDeviceSize kVkTexSlabSize = 32ull << 20;
constexpr VkDeviceSize kVkTexSlabMaxAlloc = 8ull << 20;

struct RecipeCacheHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t sizeof_fixed_vs;
    uint32_t sizeof_pixel_ps;
    uint32_t fixed_vs_count;
    uint32_t pixel_ps_count;
};

void WriteAtomicFilePosix(const std::filesystem::path& dst, const std::vector<uint8_t>& bytes) {
    if (bytes.empty()) return;
    std::filesystem::path tmp = dst;
    tmp += ".tmp";
    if (FILE* f = std::fopen(tmp.c_str(), "wb")) {
        bool ok = std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size();
        std::fflush(f);
        std::fclose(f);
        if (ok) {
            std::error_code ec;
            std::filesystem::rename(tmp, dst, ec);
        }
    }
}

// Transition stage/access masks by VkImageLayout
void LayoutStageAccess(VkImageLayout layout, VkPipelineStageFlags& stage, VkAccessFlags& access) {
    switch (layout) {
        case VK_IMAGE_LAYOUT_UNDEFINED:
            stage = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
            access = 0;
            break;
        case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
            access = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
            stage = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
            access = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
            stage = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            access = VK_ACCESS_SHADER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_GENERAL:
            stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
            access = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
            stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            access = VK_ACCESS_TRANSFER_READ_BIT;
            break;
        case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
            stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
            access = VK_ACCESS_TRANSFER_WRITE_BIT;
            break;
        case VK_IMAGE_LAYOUT_PRESENT_SRC_KHR:
            stage = VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT;
            access = 0;
            break;
        default:
            stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
            access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            break;
    }
}

uint64_t TargetMapKey(uint32_t data, bool depth) { return (uint64_t(data) << 1) | (depth ? 1u : 0u); }
constexpr int kKeyWidthShift = 34;
constexpr int kKeyHeightShift = 48;

TexKind TextureKind(const TextureDesc& d) {
    if (d.cube) return kTexCube;
    if (d.depth > 1) return kTex3D;
    return kTex2D;
}

bool SameTexture(const Tex& tx, const TextureDesc& d) {
    return tx.img != VK_NULL_HANDLE && tx.d.format == d.format && tx.d.width == d.width && tx.d.height == d.height &&
           tx.d.depth == d.depth && tx.d.levels == d.levels && tx.d.cube == d.cube && tx.d.pitch == d.pitch;
}

constexpr uint32_t kFillWireframe = 0x1B01;
constexpr uint32_t kCullCw = 0x900;
constexpr uint32_t kTexfLinear = 2;
constexpr uint32_t kTexfAnisotropic = 3;
constexpr uint32_t kTaddressWrap = 1;
constexpr uint32_t kTaddressClamp = 3;
constexpr uint32_t kQuadVertices = 6;
constexpr uint64_t kDeclarationSalt = 0x10000;
constexpr uint64_t kPretransformedSalt = 0x5A5A;
constexpr uint64_t kQuadSalt = 0xC3C30000;
constexpr uint64_t kSpriteSalt = 0x3C3C0000;
constexpr uint64_t kPixelKeySalt = 0x9E3779B97F4A7C15ull;
constexpr uint32_t kZUseW = 2;
constexpr float kAlphaTestAlways = 7.0f;
constexpr uint32_t kFogTableNone = 0;
constexpr float kFogTableLinear = 3.0f;
constexpr float kGlowBoxTexels = 3.0f;
constexpr float kUpscaledMin = 1.01f;
constexpr uint32_t kPointList = 1;
constexpr uint32_t kTopDisable = 1;
constexpr int kSpriteStage = 3;
constexpr float kTapsSlack = 1e-3f;

struct StagePalette {
    uint32_t colours[256] = {};
    uint32_t va = 0;
    uint64_t hash = 0;
};

void ReadStagePalette(const State& s, int stage, const TextureDesc& d, StagePalette& palette) {
    constexpr uint32_t kFmtP8 = 0x0B;
    if (d.format != kFmtP8 || !s.palettes[size_t(stage)]) return;
    uint32_t header = s.palettes[size_t(stage)];
    palette.va = mem::VirtualFromPhysical(kernel::R32(header + 4));
    uint32_t size_code = kernel::R32(header) >> 30;
    size_t bytes = (std::size(palette.colours) >> size_code) * sizeof(uint32_t);
    std::memcpy(palette.colours, kernel::HostPtr(palette.va), bytes);
    palette.hash = Hash(palette.colours, sizeof(palette.colours));
}

DrawShaders ClassifyShaders(const State& s, const Assembled& a, uint32_t count) {
    DrawShaders sh;
    sh.prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    bool points = a.topology == Topology::Points;
    sh.quad = count <= kQuadVertices && !s.rs[kRsZEnable] && !points;
    sh.fixed_transform = !sh.prog && !a.pretransformed;
    sh.sprite = points && sh.prog && s.rs[kRsPointSpriteEnable];
    if (!sh.prog) sh.fk = MakeFixedKey(s);
    return sh;
}

void EnsureProgramHash(const State& s) {
    if (!s.vs->hash) s.vs->hash = Hash(s.vs->program.data(), s.vs->program.size() * 4) | 1;
}

uint64_t VertexKey(const State& s, const Assembled& a, const DrawShaders& sh) {
    uint64_t seed = sh.prog ? s.vs->hash ^ a.regs : Hash(&s.vs_handle, 4, a.regs | kDeclarationSalt);
    uint64_t vkey = Hash(&a.decode, 8, seed);
    if (!sh.prog && a.pretransformed) vkey ^= kPretransformedSalt;
    if (sh.quad) vkey ^= kQuadSalt;
    if (sh.sprite) vkey ^= kSpriteSalt;
    if (!sh.prog) vkey = Hash(&sh.fk, sizeof(sh.fk), vkey);
    return vkey;
}

std::string SpriteSizeHlsl(std::string s) {
    const char* tc3 = "    o.tc3 = oT3;\n";
    size_t at = s.find(tc3);
    if (at != std::string::npos) s.replace(at, std::strlen(tc3), "    o.tc3 = oPts;\n");
    return s;
}

std::string VertexHlsl(const State& s, const Assembled& a, const DrawShaders& sh) {
    if (sh.prog) {
        std::string src = VertexProgramHlsl(s.vs->program, a.regs, a.decode);
        return sh.sprite ? SpriteSizeHlsl(std::move(src)) : src;
    }
    return FixedVertexHlsl(a.regs, a.pretransformed, a.decode, sh.fk);
}

bool OffsetsPolygons(const State& s, Topology topology) {
    return topology == Topology::Triangles && SimpleState(s, kMSolidOffsetEnable);
}

float HostSlopeScale(const State& s, const Target* ds) {
    float sc = ds ? std::sqrt((float(ds->w) / ds->gw) * (float(ds->h) / ds->gh)) : 1.0f;
    return Bits(SimpleState(s, kMSlopeScale)) * sc;
}

void KeyBlend(const State& s, PsoKey& k) {
    k.blend = SimpleState(s, kMBlendEnable) != 0;
    if (k.blend) {
        k.src = SimpleState(s, kMSrcBlend);
        k.dst = SimpleState(s, kMDestBlend);
        k.op = SimpleState(s, kMBlendOp);
    }
    uint32_t cw = SimpleState(s, kMColorWriteEnable);
    k.wmask = ((cw >> 16) & 1) | ((cw >> 8) & 1) << 1 | (cw & 1) << 2 | ((cw >> 24) & 1) << 3;
}

void KeyRasterizer(const State& s, const Assembled& a, PsoKey& k) {
    uint32_t cull = s.rs[kRsCullMode];
    k.cull = cull != 0 && a.topology == Topology::Triangles;
    k.ccw = cull == kCullCw;
    k.fill = s.rs[kRsFillMode];
}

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
    c.misc[1] = SimpleState(s, kMAlphaTestEnable) ? float(uint32_t(CmpVk(SimpleState(s, kMAlphaFunc)))) : kAlphaTestAlways;
    c.misc[2] = float(uint32_t(CmpVk(s.rs[kRsShadowFunc])));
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

void MatMul(const float* x, const float* y, float* o) {
    for (int r = 0; r < 4; r++) {
        for (int col = 0; col < 4; col++) {
            o[r * 4 + col] = x[r * 4] * y[col] + x[r * 4 + 1] * y[4 + col] + x[r * 4 + 2] * y[8 + col] +
                             x[r * 4 + 3] * y[12 + col];
        }
    }
}

void Transpose(const float* m, float* o) {
    for (int r = 0; r < 4; r++)
        for (int col = 0; col < 4; col++) o[col * 4 + r] = m[r * 4 + col];
}

void InverseTranspose3x3(const float* wv, float* n) {
    float det = wv[0] * (wv[5] * wv[10] - wv[6] * wv[9]) - wv[1] * (wv[4] * wv[10] - wv[6] * wv[8]) +
                wv[2] * (wv[4] * wv[9] - wv[5] * wv[8]);
    float id = det != 0 ? 1.0f / det : 0.0f;
    for (int r = 0; r < 3; r++) {
        for (int col = 0; col < 3; col++) {
            int r1 = (r + 1) % 3, r2 = (r + 2) % 3;
            int c1 = (col + 1) % 3, c2 = (col + 2) % 3;
            n[r * 4 + col] = (wv[r1 * 4 + c1] * wv[r2 * 4 + c2] - wv[r1 * 4 + c2] * wv[r2 * 4 + c1]) * id;
        }
    }
}

void FillTransformConstants(const State& s, GuestExtent size, DrawConstants& c) {
    float wv[16], wvp[16];
    MatMul(s.transforms[256].data(), s.transforms[2].data(), wv);
    MatMul(wv, s.transforms[3].data(), wvp);
    const auto& v = s.viewport;
    float sx = float(v.w) / size.w, sy = float(v.h) / size.h;
    float ox = (2.0f * v.x + v.w) / size.w - 1.0f;
    float oy = 1.0f - (2.0f * v.y + v.h) / size.h;
    float vpm[16] = {sx, 0, 0, 0, 0, sy, 0, 0, 0, 0, v.max_z - v.min_z, 0, ox, oy, v.min_z, 1};
    float full[16];
    MatMul(wvp, vpm, full);
    Transpose(full, c.wvp);
    Transpose(wv, c.wv);
    float n[16] = {};
    InverseTranspose3x3(wv, n);
    Transpose(n, c.wvn);
    for (int t = 0; t < 4; t++) Transpose(s.transforms[16 + size_t(t)].data(), c.tm[t]);
}

void LightToView(const std::array<uint32_t, 26>& l, const float* vm, float (&o)[7][4]) {
    float f[26];
    std::memcpy(f, l.data(), sizeof(f));
    for (int j = 0; j < 4; j++) {
        o[0][j] = f[1 + j];
        o[1][j] = f[5 + j];
        o[2][j] = f[9 + j];
    }
    const float* pos = f + 13;
    const float* dir = f + 16;
    for (int j = 0; j < 3; j++) {
        o[3][j] = pos[0] * vm[j] + pos[1] * vm[4 + j] + pos[2] * vm[8 + j] + vm[12 + j];
        o[4][j] = dir[0] * vm[j] + dir[1] * vm[4 + j] + dir[2] * vm[8 + j];
    }
    o[3][3] = f[19];
    o[4][3] = f[20];
    o[5][0] = f[21];
    o[5][1] = f[22];
    o[5][2] = f[23];
    o[6][0] = std::cos(f[24] * 0.5f);
    o[6][1] = std::cos(f[25] * 0.5f);
}

void FillLightConstants(const State& s, const FixedKey& fk, DrawConstants& c) {
    std::memcpy(c.mat, s.material.data(), sizeof(float) * 16);
    c.mat[4][0] = s.material[16];
    Color(s.rs[kRsAmbient], c.amb);
    const float* vm = s.transforms[2].data();
    for (int i = 0; i < 8; i++) {
        if (!((fk.types >> (i * 2)) & 3)) continue;
        LightToView(s.lights[size_t(i)], vm, c.lt[i]);
    }
}

struct WRange {
    float near_w;
    float far_w;
};

WRange ProjectionWRange(const float* m) {
    float m33 = m[10], m34 = m[11], m43 = m[14], m44 = m[15];
    if (m33 == m34 || m33 == 0) return {0, 1};
    return {m44 - m43 / m33 * m34, (m44 - m43) / (m33 - m34) * m34 + m44};
}

WRange DrawWRange(const State& s, bool program) {
    WRange r{0, s.zscale};
    if (!program) {
        r = ProjectionWRange(s.transforms[3].data());
    } else if (SimpleState(s, 0x398)) {
        r.near_w = Bits(SimpleState(s, 0x394));
    }
    if (r.near_w <= 0 || r.near_w >= r.far_w) r.near_w = r.far_w * (1.0f / 65536.0f);
    return r;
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

uint16_t UnitTexcoordRegs(const Assembled& a) {
    constexpr float kLo = -1e-4f, kHi = 1.0001f;
    constexpr uint32_t kSmallDrawVertices = 4096;
    if (!a.vertices.empty() || !a.vertex_count || a.vertex_count > kSmallDrawVertices) return 0;
    uint16_t mask = 0;
    for (int r = 1; r < 16; r++) {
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

bool AnyStageWraps(const State& s) {
    for (const auto& t : s.tss)
        if (t[kTssAddressU] == kTaddressWrap || t[kTssAddressV] == kTaddressWrap) return true;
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

bool SpriteOnStage3(const State& s, uint32_t prim) {
    bool prog = (s.vs_handle & 1) && s.vs && !s.vs->program.empty();
    bool stage3 = s.tss[kSpriteStage][kTssColorOp] != kTopDisable;
    return prim == kPointList && prog && !s.ps && s.rs[kRsPointSpriteEnable] && stage3;
}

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

struct GuestRect { int32_t left, top, right, bottom; };
struct GuestPoint { int32_t x, y; };
struct DrawnRect { float x0 = 0, y0 = 0, x1 = 0, y1 = 0, dx = 0, dy = 0; };

GuestRect ReadGuestRect(uint32_t rects, uint32_t i) {
    uint32_t r = rects + i * 16;
    return {int32_t(kernel::R32(r)), int32_t(kernel::R32(r + 4)), int32_t(kernel::R32(r + 8)), int32_t(kernel::R32(r + 12))};
}

GuestPoint ReadGuestPoint(uint32_t points, uint32_t i) {
    uint32_t p = points + i * 8;
    return {int32_t(kernel::R32(p)), int32_t(kernel::R32(p + 4))};
}

DrawnRect ReadDrawnRect(uint32_t src_rects, uint32_t dst_points, uint32_t i) {
    GuestRect g = ReadGuestRect(src_rects, i);
    DrawnRect r{float(g.left), float(g.top), float(g.right), float(g.bottom), float(g.left), float(g.top)};
    if (dst_points) {
        GuestPoint p = ReadGuestPoint(dst_points, i);
        r.dx = float(p.x);
        r.dy = float(p.y);
    }
    return r;
}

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
        g_perf = Perf{};
        g_perf_prev = Perf{};
        perf_start = PerfClock::now();
        perf_frames = 0;
    }
}

// Helper for ImGui_ImplVulkan_LoadFunctions
struct ImGuiVkLoaderCtx {
    PFN_vkGetInstanceProcAddr get_inst_proc = nullptr;
    VkInstance instance = VK_NULL_HANDLE;
};
ImGuiVkLoaderCtx g_imgui_vk_loader{};

PFN_vkVoidFunction ImGuiVkLoadFunc(const char* name, void* /*ud*/) {
    PFN_vkVoidFunction fn = g_imgui_vk_loader.get_inst_proc(g_imgui_vk_loader.instance, name);
    if (!fn) fn = g_imgui_vk_loader.get_inst_proc(VK_NULL_HANDLE, name);
    return fn;
}

// --- VulkanBackend ---

class VulkanBackend final : public Backend {
public:
    ~VulkanBackend() override;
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
    void SetGamma(const uint8_t* ramp) override;
    void ClearReport() override { counted_.clear(); }
    void GetReport(uint32_t report) override { reports_.push_back({report, counted_, fence_value_ + 1}); }
    void SetFrameCamera(const CameraFrameData& cam) override {
        queued_camera_ = cam;
        has_queued_camera_ = true;
    }
    void PrewarmGuestShaders(const std::vector<VertexShader>& vs, const std::vector<PixelShader>& ps) override;

private:
    struct Frame {
        VkCommandPool cmd_pool = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkDescriptorPool desc_pool = VK_NULL_HANDLE;
        VkBuffer upload_buf = VK_NULL_HANDLE;
        VkDeviceMemory upload_mem = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        uint64_t used = 0;
        uint64_t fence = 0;
        std::vector<DeferredDestroy> garbage;
        std::vector<uint32_t> queries_used;
        std::vector<VkDescriptorPool> extra_desc_pools;
        std::unordered_map<uint64_t, VkDescriptorSet> desc_cache;
        bool ts_valid = false;
    };

    struct VkSlabFree {
        VkDeviceSize off = 0;
        VkDeviceSize size = 0;
    };
    struct VkTexSlab {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t mem_type = ~0u;
        std::vector<VkSlabFree> free_list;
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

    struct Alloc {
        VkBuffer buf = VK_NULL_HANDLE;
        uint64_t off = 0;
        uint8_t* cpu = nullptr;
    };

    struct DummyTex {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
    };

    struct Late {
        VkBuffer rb[kFrames]{};
        VkDeviceMemory rb_mem[kFrames]{};
        uint8_t* rb_map[kFrames]{};
        bool rb_coherent[kFrames]{};
        VkDeviceSize rb_size[kFrames]{};
        VkImage down_img = VK_NULL_HANDLE;
        VkDeviceMemory down_mem = VK_NULL_HANDLE;
        VkImageView down_view = VK_NULL_HANDLE;
        VkImageLayout down_layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t fence[kFrames]{};
        uint64_t frame[kFrames]{};
        uint64_t delivered = 0;
        uint32_t gw = 0, gh = 0;
        uint32_t row_pitch = 0;
        uint32_t next = 0;
    };

    struct Query {
        uint32_t index;
        float samples_per_pixel;
    };
    struct Report {
        uint32_t va;
        std::vector<Query> queries;
        uint64_t fence;
    };

    struct TargetSlot {
        uint32_t data = 0;
        uint64_t key = 0;
        uint32_t gw = 0, gh = 0;
        std::unordered_map<uint64_t, Target>::iterator it;
        bool sized = false;
    };

    struct ClearArgs {
        uint32_t count;
        const uint8_t* rects;
        uint32_t flags;
        uint32_t color;
        float z;
        uint32_t stencil;
    };

    struct CopyList {
        uint32_t count;
        uint32_t src_rects;
        uint32_t dst_points;
        float kx = 1.0f, ky = 1.0f;
    };

    struct ShrinkTex {
        VkImage img = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool owned = false;
    };

    // Init helpers
    bool CreateInstanceAndDevice();
    bool CreateSwapchain(uint32_t w, uint32_t h);
    void DestroySwapchain();
    bool CreatePipelineLayout();
    bool CreateFrames();
    bool CreateDummyTextures();
    bool CreateGammaLut();
    bool CreateQueries();
    bool InitImGui();
    void InitUpscaler();
    void ParseCaptureCli();
    void LoadSettings();

    // Memory / resource helpers
    uint32_t FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags props) const;
    bool CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props, VkBuffer& buf,
                      VkDeviceMemory& mem, uint8_t** mapped = nullptr, bool* coherent = nullptr);
    bool CreateImage(uint32_t w, uint32_t h, uint32_t depth, uint32_t layers, uint32_t mips, VkFormat fmt,
                     VkImageType type, VkImageCreateFlags flags, VkImageUsageFlags usage, VkImage& img,
                     VkDeviceMemory& mem);
    bool CreateTexImage(uint32_t w, uint32_t h, uint32_t depth, uint32_t layers, uint32_t mips, VkFormat fmt,
                        VkImageType type, VkImageCreateFlags flags, VkImageUsageFlags usage, Tex& tx);
    bool AllocTexSlab(uint32_t mem_type, VkDeviceSize size, VkDeviceSize align, uint32_t& out_slab,
                      VkDeviceSize& out_off);
    void FreeSlabRange(uint32_t slab, VkDeviceSize off, VkDeviceSize size);
    void RetireTex(Tex& tx);
    VkDescriptorPool CreateGraphicsDescPool();
    VkImageView CreateImageView(VkImage img, VkImageViewType view_type, VkFormat fmt, VkImageAspectFlags aspect,
                                uint32_t mips = 1, uint32_t layers = 1);
    void FreeDeferred(std::vector<DeferredDestroy>& list);

    // Synchronization & recording
    Frame& CurrentFrame() { return frames_[frame_ % kFrames]; }
    uint64_t GetCompletedValue() const;
    void WaitTimeline(uint64_t value);
    void Begin();
    void Submit(bool wait);
    void SubmitPresent(uint32_t bi);
    void ResetFrame();
    Alloc Upload(uint64_t size, uint64_t align = 256);

    // RenderPass / Framebuffer / Barriers
    VkRenderPass GetRenderPass(VkFormat color_fmt, VkFormat depth_fmt);
    VkFramebuffer GetFramebuffer(VkRenderPass rp, VkImageView color_v, VkImageView depth_v, uint32_t w, uint32_t h);
    void InvalidateFramebuffersForView(VkImageView v);
    void EnsureRenderPass(Target* rt, Target* ds);
    void EnsureRawRenderPass(VkRenderPass rp, VkFramebuffer fb, uint32_t w, uint32_t h);
    void EndRenderPass();
    void FlushPendingQueryResolves();
    void TransitionImage(VkImage img, VkImageLayout& cur, VkImageLayout want, VkImageAspectFlags aspect,
                         uint32_t mips = 1, uint32_t layers = 1);

    // Shaders & Pipelines & Caches
    std::filesystem::path PsoCachePath() const;
    std::filesystem::path PsoMetaPath() const;
    void InitCaches();
    void PrewarmBuiltinPipelines();
    size_t CompileBatchParallel(const std::vector<ShaderPrewarmItem>& batch);
    size_t BuildDeferredPsos();
    void DrainAsyncPrewarm(bool wait);
    void StopAsyncPrewarm();
    void LoadAndPrewarmRecipes();
    void PrewarmCachedPsos();
    void SaveCaches(bool sync = false, bool include_pso_lib = true);
    void StartSaveThread();
    void DrainSaveThread();
    void StopSaveThread();
    void SaveWorkerLoop();
    void ResetCaches();
    void PublishCacheStats();
    VkShaderModule Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash);
    VkPipeline EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps);
    VkPipeline EnsureBlitPipeline(VkFormat rtv, bool over);
    VkPipeline EnsureClearPipeline(VkFormat rtv, uint8_t mask);
    VkPipeline EnsureDepthCopyPipeline();
    VkSampler GetOrCreateSampler(const VkSamplerCreateInfo& ci, const float border_rgba[4], bool custom_border);
    void EnsureBlitSamplers(VkSampler out[4]);
    void EnsureStageSamplers(const State& s, const DrawTextures& stages, uint8_t clamp_mask, VkSampler out[4]);
    VkDescriptorSet GetGraphicsDescSet(VkBuffer vsc_buf, VkBuffer dc_buf, const VkImageView views[4],
                                       const VkSampler samplers[4]);

    // Targets & Textures
    uint64_t SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const;
    TargetSlot FindTargetSlot(const Surface& s, bool depth);
    Target* FindTarget(const Surface& s, bool depth);
    Target* EnsureTarget(const Surface& s, bool depth);
    void ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it);
    void UpdateTargetUsed(uint32_t data);
    bool TargetStale(uint32_t data) const;
    bool BindTargets(const State& s);
    VkImageView FeedbackView(Target& t);
    void UploadTarget(Target& t, const Surface& s);
    bool DepthCopy(const State& s);

    VkImageView BindTexture(const State& s, int stage, DrawTextures& stages);
    VkImageView BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t, DrawTextures& stages);
    VkImageView BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                 DrawTextures& stages);
    bool CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key);
    void UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint8_t* p, const uint32_t* colours);
    void UploadTextureLevel(Tex& tx, uint32_t face, uint32_t level, const std::vector<uint8_t>& px, uint32_t pitch);
    void LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours);
    void LatchPackImage(Tex& tx);
    void CreatePackTexture(Tex& r, const texturedumper::Image& img);
    void ReleasePackTextures();
    void ReleaseOldTextures();

    // Draw / Clear / Copy / Blit
    void EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh);
    void EnsurePixelShader(const PixelKey& pk, DrawShaders& sh);
    bool BindStageTexturesAndTargets(const State& s, DrawTextures& stages);
    void BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k);
    float TargetScale() const;
    float TargetScaleY() const;
    float RenderTargetShiftX(const State& s, const DrawShaders& sh) const;
    float RenderTargetShiftY(const State& s, const DrawShaders& sh) const;
    void FillDepthConstants(const State& s, const DrawShaders& sh, const PsoKey& k, DrawConstants& c) const;
    void FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c);
    void FillTextureConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages, DrawConstants& c);
    void UploadConstants(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k,
                         const DrawTextures& stages, GuestExtent size, DrawConstants& c, VkBuffer& vsc_buf,
                         uint32_t& vsc_off, VkBuffer& dc_buf, uint32_t& dc_off);
    void SetViewportScissor(const State& s, GuestExtent size);
    void SetBlendFactorStencilRef(const State& s);
    void DrawGeometry(const Assembled& a);
    void Blit(VkImageView src_view, VkFormat rtv_fmt, const float uvrect[4], const BlitOptions& o, uint32_t dst_x,
              uint32_t dst_y, uint32_t dst_w, uint32_t dst_h, uint32_t sc_w, uint32_t sc_h);
    void ClearTarget(Target& t, const State& s, const ClearArgs& c);
    void ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<VkRect2D>& rs);
    void CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l);
    void CopyByRegion(Target& src_t, Target& dst_t, const CopyList& l);

    // Readback & Queries
    uint32_t BeginCountedDraw(const State& s);
    void EndCountedDraw(uint32_t query);
    float SamplesPerPixel() const;
    void DeliverReports();
    ShrinkTex Shrink(VkImage src_img, VkImageView src_view, VkImageLayout& src_layout, uint32_t w, uint32_t h,
                     VkImage reuse_img, VkImageView reuse_view, VkImageLayout reuse_layout, uint32_t taps = 1,
                     float mul = 1.0f);
    bool ReadBackImage(VkImage img, VkImageLayout& layout, uint32_t w, uint32_t h, std::vector<uint8_t>& out);
    void ResetLate(Late& l, const Target& t);

    // Present & Settings
    void ComputeRenderExtents(uint32_t& out_rw, uint32_t& out_rh, uint32_t& out_vpx, uint32_t& out_vpy,
                              uint32_t& out_vpw, uint32_t& out_vph) const;
    void ResizeSwap();
    void UploadGammaRamp();
    void DrawFrame(Target* t, uint32_t bi);
    void BlitFrame(Target& t, uint32_t bi);
    void RenderUi(uint32_t bi);
    void CountFps();
    void ApplySettings();

    // Vulkan core objects
    VkApi vk_{};
    VkInstance instance_ = VK_NULL_HANDLE;
    VkSurfaceKHR surface_ = VK_NULL_HANDLE;
    VkPhysicalDevice phys_ = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties phys_props_{};
    VkPhysicalDeviceMemoryProperties mem_props_{};
    uint32_t queue_family_ = 0;
    VkDevice dev_ = VK_NULL_HANDLE;
    VkQueue queue_ = VK_NULL_HANDLE;
    VkFormat depth_fmt_ = VK_FORMAT_D32_SFLOAT_S8_UINT;
    bool has_custom_border_ = false;
    bool has_mem_budget_ = false;
    bool fill_non_solid_ = false;
    bool has_immediate_ = false;
    bool has_mailbox_ = false;
    VkPresentModeKHR active_present_mode_ = VK_PRESENT_MODE_FIFO_KHR;
    app::PresentMode last_present_mode_req_ = app::PresentMode::Auto;
    uint32_t last_fps_cap_req_ = 60;
    uint32_t last_display_hz_ = 0;
    uint64_t total_sys_mem_ = 0;
    GpuCaps caps_{};

    // Swapchain
    VkSwapchainKHR swapchain_ = VK_NULL_HANDLE;
    VkFormat swap_fmt_ = VK_FORMAT_B8G8R8A8_UNORM;
    std::vector<VkImage> swap_images_;
    std::vector<VkImageView> swap_views_;
    std::vector<VkFramebuffer> swap_fbs_;
    std::vector<VkSemaphore> render_done_sems_;
    VkSemaphore img_avail_sems_[kFrames]{};
    VkRenderPass present_rp_ = VK_NULL_HANDLE;
    bool swapchain_dirty_ = false;
    bool rotate_present_ = false;
    bool swap_acquired_ = false;
    struct PendingBbCapture {
        std::filesystem::path path;
        VkBuffer buf = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t* map = nullptr;
        bool coherent = false;
        uint32_t w = 0, h = 0;
    };
    PendingBbCapture pending_bb_cap_{};

    // Timeline semaphore & frames
    VkSemaphore timeline_sem_ = VK_NULL_HANDLE;
    uint64_t fence_value_ = 0;
    Frame frames_[kFrames];
    uint64_t frame_ = 0;
    VkCommandBuffer cmd_ = VK_NULL_HANDLE;
    uint64_t upload_size_ = kDefaultUploadSize;
    uint64_t upload_reserve_ = kDefaultUploadReserve;
    uint64_t ubo_align_ = 256;

    // RenderPass & Framebuffer caches
    std::unordered_map<uint64_t, VkRenderPass> rp_cache_;
    struct FbKey {
        VkRenderPass rp;
        VkImageView color;
        VkImageView depth;
        uint32_t w, h;
        bool operator==(const FbKey&) const = default;
    };
    struct FbKeyHash {
        size_t operator()(const FbKey& k) const { return size_t(Hash(&k, sizeof(k))); }
    };
    std::unordered_map<FbKey, VkFramebuffer, FbKeyHash> fb_cache_;
    bool in_render_pass_ = false;
    Target* rp_rt_ = nullptr;
    Target* rp_ds_ = nullptr;

    // Layouts, dummy textures, gamma LUT, ImGui
    VkDescriptorSetLayout gfx_dsl_ = VK_NULL_HANDLE;
    VkPipelineLayout gfx_layout_ = VK_NULL_HANDLE;
    VkDescriptorPool ui_pool_ = VK_NULL_HANDLE;
    bool imgui_inited_ = false;
    std::chrono::steady_clock::time_point last_ui_tp_{};
    bool has_ui_tp_ = false;

    DummyTex dummy_2d_{}, dummy_3d_{}, dummy_cube_{}, dummy_depth_2d_{};
    VkImage lut_img_ = VK_NULL_HANDLE;
    VkDeviceMemory lut_mem_ = VK_NULL_HANDLE;
    VkImageView lut_view_ = VK_NULL_HANDLE;
    VkImageLayout lut_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    uint8_t ramp_[768]{};
    bool ramp_dirty_ = false;
    bool gamma_ = false;
    float host_gamma_applied_ = 1.0f;

    // Shader / Pipeline / Sampler / Cache state
    bool cache_enabled_ = false;
    std::filesystem::path cache_dir_;
    std::mutex cache_lock_;
    std::vector<std::pair<uint64_t, std::vector<uint32_t>>> shader_cache_entries_;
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
    VkPipelineCache pipe_cache_ = VK_NULL_HANDLE;
    bool pso_cache_loaded_ = false;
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
        std::vector<uint32_t> spv;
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

    std::unordered_map<uint64_t, VkShaderModule> shader_mods_;
    std::unordered_map<uint64_t, uint64_t> shader_src_;
    std::unordered_map<uint64_t, uint16_t> vs_passthrough_tc_;
    std::unordered_map<uint64_t, VkPipeline> psos_;
    std::unordered_map<uint64_t, VkPipeline> blit_psos_;
    std::unordered_map<uint64_t, VkSampler> samplers_;
    DrawBinds binds_{};

    // Texture memory slabs & pooled staging/readback resources
    std::vector<VkTexSlab> tex_slabs_;
    VkImage upload_tex_img_ = VK_NULL_HANDLE;
    VkDeviceMemory upload_tex_mem_ = VK_NULL_HANDLE;
    VkImageView upload_tex_view_ = VK_NULL_HANDLE;
    VkImageLayout upload_tex_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t upload_tex_w_ = 0, upload_tex_h_ = 0;
    VkBuffer rb_buf_ = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem_ = VK_NULL_HANDLE;
    uint8_t* rb_map_ = nullptr;
    bool rb_coherent_ = false;
    VkDeviceSize rb_cap_ = 0;
    VkImage sync_down_img_ = VK_NULL_HANDLE;
    VkDeviceMemory sync_down_mem_ = VK_NULL_HANDLE;
    VkImageView sync_down_view_ = VK_NULL_HANDLE;
    VkImageLayout sync_down_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    uint32_t sync_down_w_ = 0, sync_down_h_ = 0;

    // Constant reuse within command buffer
    decltype(State::vsc) last_vsc_{};
    VkBuffer last_vsc_buf_ = VK_NULL_HANDLE;
    uint32_t last_vsc_off_ = 0;
    DrawConstants last_dc_{};
    VkBuffer last_dc_buf_ = VK_NULL_HANDLE;
    uint32_t last_dc_off_ = 0;

    // Targets & textures
    std::unordered_map<uint64_t, Target> targets_;
    std::unordered_map<uint32_t, uint64_t> target_used_;
    std::array<UsedTarget, 4> recent_used_{};
    uint32_t recent_used_next_ = 0;
    std::unordered_map<uint64_t, Tex> textures_;
    std::unordered_map<uint64_t, Tex> pack_textures_;
    std::vector<uint8_t> upload_px_;
    Target* bound_rt_ = nullptr;
    Target* bound_ds_ = nullptr;
    Target* draw_rt_ = nullptr;
    Target* draw_ds_ = nullptr;

    // Extents & upscaler state
    uint32_t guest_w_ = 640, guest_h_ = 480;
    uint32_t bb_w_ = 0, bb_h_ = 0;
    uint32_t vp_x_ = 0, vp_y_ = 0, vp_w_ = 0, vp_h_ = 0;
    uint32_t render_w_ = 640, render_h_ = 480;
    float scale_ = 1.0f, scale_x_ = 1.0f, scale_y_ = 1.0f;
    bool upscaler_inited_ = false;
    bool frame_jitter_latched_ = false;
    bool frame_jitter_active_ = false;
    float frame_jitter_x_ = 0.0f, frame_jitter_y_ = 0.0f;
    CameraFrameData frame_camera_{};
    CameraFrameData queued_camera_{};
    bool has_queued_camera_ = false;
    app::UpscalerMode last_upscaler_mode_ = app::UpscalerMode::Fsr1;
    app::UpscaleQuality last_upscale_quality_ = app::UpscaleQuality::NativeAA;
    bool last_aspect_correct_ = true;

    // CLI capture hooks
    std::filesystem::path cli_cap_bmp_;
    uint32_t cli_cap_at_gframe_ = 0;
    uint64_t cli_cap_after_frames_ = 0;
    uint64_t cli_cap_after_3d_frames_ = 0;
    uint64_t cli_cap_3d_frames_seen_ = 0;
    double cli_cap_min_3d_ms_ = 0.0;
    double cli_cap_3d_ms_seen_ = 0.0;
    bool cli_cap_exit_ = false;
    bool cli_cap_done_ = false;
    bool cli_cap_exit_posted_ = false;
    uint64_t cli_cap_done_frame_ = 0;

    // Late readback ring
    std::unordered_map<uint32_t, Late> late_;
    std::mutex late_lock_;
    std::atomic<uint64_t> presents_seen_{0};
    std::atomic<uint64_t> present_fence_[kFrames + 1]{};
    Assembled asm_{};

    // Occlusion & Timestamp queries
    VkQueryPool occ_pool_ = VK_NULL_HANDLE;
    VkBuffer occ_rb_ = VK_NULL_HANDLE;
    VkDeviceMemory occ_rb_mem_ = VK_NULL_HANDLE;
    const uint64_t* occ_counts_ = nullptr;
    bool occ_coherent_ = false;
    uint32_t query_next_ = 0;
    std::vector<uint32_t> pending_query_resolves_;
    std::vector<Query> counted_;
    std::deque<Report> reports_;

    VkQueryPool ts_pool_ = VK_NULL_HANDLE;
    bool ts_started_ = false;
    double last_gpu_ms_ = 0.0;

    uint64_t presents_ = 0;
    double fps_ = 0.0;
    std::chrono::steady_clock::time_point fps_t_ = std::chrono::steady_clock::now();
    uint64_t fps_n_ = 0;
};

VulkanBackend::~VulkanBackend() {
    StopAsyncPrewarm();
    if (dev_ != VK_NULL_HANDLE) {
        vk_.dev_wait_idle(dev_);
    }
    if (upscaler_inited_) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire)) u->Shutdown();
        upscaler_inited_ = false;
    }
    FlushCaches();
    StopSaveThread();
    if (imgui_inited_) {
        ImGui_ImplVulkan_Shutdown();
        imgui_inited_ = false;
    }
    if (dev_ != VK_NULL_HANDLE) {
        for (auto& f : frames_) {
            FreeDeferred(f.garbage);
            if (f.upload_buf != VK_NULL_HANDLE) vk_.destroy_buf(dev_, f.upload_buf, nullptr);
            if (f.upload_mem != VK_NULL_HANDLE) vk_.free_mem(dev_, f.upload_mem, nullptr);
            if (f.desc_pool != VK_NULL_HANDLE) vk_.destroy_desc_pool(dev_, f.desc_pool, nullptr);
            for (VkDescriptorPool ep : f.extra_desc_pools) {
                if (ep != VK_NULL_HANDLE) vk_.destroy_desc_pool(dev_, ep, nullptr);
            }
            f.extra_desc_pools.clear();
            if (f.cmd_pool != VK_NULL_HANDLE) vk_.destroy_cmd_pool(dev_, f.cmd_pool, nullptr);
        }
        for (auto& s : img_avail_sems_)
            if (s != VK_NULL_HANDLE) vk_.destroy_sem(dev_, s, nullptr);
        if (timeline_sem_ != VK_NULL_HANDLE) vk_.destroy_sem(dev_, timeline_sem_, nullptr);

        if (upload_tex_view_ != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, upload_tex_view_, nullptr);
        if (upload_tex_img_ != VK_NULL_HANDLE) vk_.destroy_img(dev_, upload_tex_img_, nullptr);
        if (upload_tex_mem_ != VK_NULL_HANDLE) vk_.free_mem(dev_, upload_tex_mem_, nullptr);
        if (rb_buf_ != VK_NULL_HANDLE) vk_.destroy_buf(dev_, rb_buf_, nullptr);
        if (rb_mem_ != VK_NULL_HANDLE) vk_.free_mem(dev_, rb_mem_, nullptr);
        if (sync_down_view_ != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, sync_down_view_, nullptr);
        if (sync_down_img_ != VK_NULL_HANDLE) vk_.destroy_img(dev_, sync_down_img_, nullptr);
        if (sync_down_mem_ != VK_NULL_HANDLE) vk_.free_mem(dev_, sync_down_mem_, nullptr);

        for (auto& [k, t] : targets_) {
            if (t.att_view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, t.att_view, nullptr);
            if (t.srv_view != VK_NULL_HANDLE && t.srv_view != t.att_view) vk_.destroy_img_view(dev_, t.srv_view, nullptr);
            if (t.img != VK_NULL_HANDLE) vk_.destroy_img(dev_, t.img, nullptr);
            if (t.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, t.mem, nullptr);
            if (t.fb_view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, t.fb_view, nullptr);
            if (t.fb_img != VK_NULL_HANDLE) vk_.destroy_img(dev_, t.fb_img, nullptr);
            if (t.fb_mem != VK_NULL_HANDLE) vk_.free_mem(dev_, t.fb_mem, nullptr);
        }
        targets_.clear();

        auto destroy_tex = [&](Tex& tx) {
            if (tx.view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, tx.view, nullptr);
            if (tx.img != VK_NULL_HANDLE) vk_.destroy_img(dev_, tx.img, nullptr);
            if (tx.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, tx.mem, nullptr);
        };
        for (auto& [k, tx] : textures_) destroy_tex(tx);
        for (auto& [k, tx] : pack_textures_) destroy_tex(tx);
        textures_.clear();
        pack_textures_.clear();
        for (auto& slab : tex_slabs_) {
            if (slab.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, slab.mem, nullptr);
        }
        tex_slabs_.clear();

        for (auto& [k, l] : late_) {
            for (int i = 0; i < kFrames; ++i) {
                if (l.rb[i] != VK_NULL_HANDLE) vk_.destroy_buf(dev_, l.rb[i], nullptr);
                if (l.rb_mem[i] != VK_NULL_HANDLE) vk_.free_mem(dev_, l.rb_mem[i], nullptr);
            }
            if (l.down_view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, l.down_view, nullptr);
            if (l.down_img != VK_NULL_HANDLE) vk_.destroy_img(dev_, l.down_img, nullptr);
            if (l.down_mem != VK_NULL_HANDLE) vk_.free_mem(dev_, l.down_mem, nullptr);
        }
        late_.clear();

        auto destroy_dummy = [&](DummyTex& d) {
            if (d.view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, d.view, nullptr);
            if (d.img != VK_NULL_HANDLE) vk_.destroy_img(dev_, d.img, nullptr);
            if (d.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, d.mem, nullptr);
        };
        destroy_dummy(dummy_2d_);
        destroy_dummy(dummy_3d_);
        destroy_dummy(dummy_cube_);
        destroy_dummy(dummy_depth_2d_);

        if (lut_view_ != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, lut_view_, nullptr);
        if (lut_img_ != VK_NULL_HANDLE) vk_.destroy_img(dev_, lut_img_, nullptr);
        if (lut_mem_ != VK_NULL_HANDLE) vk_.free_mem(dev_, lut_mem_, nullptr);

        if (occ_pool_ != VK_NULL_HANDLE) vk_.destroy_query_pool(dev_, occ_pool_, nullptr);
        if (occ_rb_ != VK_NULL_HANDLE) vk_.destroy_buf(dev_, occ_rb_, nullptr);
        if (occ_rb_mem_ != VK_NULL_HANDLE) vk_.free_mem(dev_, occ_rb_mem_, nullptr);
        if (ts_pool_ != VK_NULL_HANDLE) vk_.destroy_query_pool(dev_, ts_pool_, nullptr);

        for (auto& [k, p] : psos_)
            if (p != VK_NULL_HANDLE) vk_.destroy_pipe(dev_, p, nullptr);
        for (auto& [k, p] : blit_psos_)
            if (p != VK_NULL_HANDLE) vk_.destroy_pipe(dev_, p, nullptr);
        for (auto& [k, m] : shader_mods_)
            if (m != VK_NULL_HANDLE) vk_.destroy_shader(dev_, m, nullptr);
        for (auto& [k, s] : samplers_)
            if (s != VK_NULL_HANDLE) vk_.destroy_sampler(dev_, s, nullptr);
        for (auto& [k, fb] : fb_cache_)
            if (fb != VK_NULL_HANDLE) vk_.destroy_fb(dev_, fb, nullptr);
        for (auto& [k, rp] : rp_cache_)
            if (rp != VK_NULL_HANDLE) vk_.destroy_rp(dev_, rp, nullptr);

        DestroySwapchain();
        if (present_rp_ != VK_NULL_HANDLE) vk_.destroy_rp(dev_, present_rp_, nullptr);
        if (pipe_cache_ != VK_NULL_HANDLE) vk_.destroy_pipe_cache(dev_, pipe_cache_, nullptr);
        if (ui_pool_ != VK_NULL_HANDLE) vk_.destroy_desc_pool(dev_, ui_pool_, nullptr);
        if (gfx_layout_ != VK_NULL_HANDLE) vk_.destroy_pipe_layout(dev_, gfx_layout_, nullptr);
        if (gfx_dsl_ != VK_NULL_HANDLE) vk_.destroy_dsl(dev_, gfx_dsl_, nullptr);
        vk_.destroy_device(dev_, nullptr);
        dev_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vk_.destroy_surface(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vk_.destroy_instance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

bool VulkanBackend::Init(uint32_t width, uint32_t height) {
    g_reversed_depth = true;
    guest_w_ = width;
    guest_h_ = height;
    ParseCaptureCli();

    if (!SDL_Vulkan_LoadLibrary(nullptr)) {
        LOGE("vulkan: SDL_Vulkan_LoadLibrary failed: %s", SDL_GetError());
        return false;
    }
    if (!vk_.LoadGlobal()) {
        LOGE("vulkan: failed to load global Vulkan symbols");
        return false;
    }
    if (!CreateInstanceAndDevice()) return false;

    int win_w = 1280, win_h = 720;
    if (auto* win = static_cast<SDL_Window*>(app::Window())) {
        SDL_GetWindowSizeInPixels(win, &win_w, &win_h);
    }
    if (!CreateSwapchain(uint32_t(std::max(win_w, 1)), uint32_t(std::max(win_h, 1)))) return false;
    if (!CreatePipelineLayout()) return false;
    InitCaches();
    if (!CreateFrames()) return false;
    if (!CreateQueries()) return false;
    if (!CreateDummyTextures()) return false;
    if (!CreateGammaLut()) return false;
    if (!InitImGui()) return false;

    Begin();
    // Initialize dummy textures & occlusion query pool on first command buffer
    if (occ_pool_ != VK_NULL_HANDLE) vk_.cmd_reset_qp(cmd_, occ_pool_, 0, kQueries);
    {
        VkImageLayout l = VK_IMAGE_LAYOUT_UNDEFINED;
        TransitionImage(dummy_2d_.img, l, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        l = VK_IMAGE_LAYOUT_UNDEFINED;
        TransitionImage(dummy_3d_.img, l, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        l = VK_IMAGE_LAYOUT_UNDEFINED;
        TransitionImage(dummy_cube_.img, l, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, 1, 6);
        l = VK_IMAGE_LAYOUT_UNDEFINED;
        TransitionImage(dummy_depth_2d_.img, l, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        TransitionImage(lut_img_, lut_layout_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    }
    InitUpscaler();
    LoadSettings();
    if (upscaler_inited_) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire)) {
            auto pw0 = PerfClock::now();
            u->Prewarm(reinterpret_cast<void*>(cmd_), render_w_, render_h_, vp_w_, vp_h_);
            LOGR("vulkan: upscaler prewarm complete (%.1f ms, %ux%u -> %ux%u)", PerfMs(pw0), render_w_, render_h_, vp_w_,
                 vp_h_);
        }
    }

    LOGR("vulkan: %ux%u guest, render=%ux%u -> vp=%ux%u (bb=%ux%u, scale=%.3fx%.3f, upload=%llu MiB, uma=%s, api=%u.%u)",
         width, height, render_w_, render_h_, vp_w_, vp_h_, bb_w_, bb_h_, scale_x_, scale_y_,
         (unsigned long long)(upload_size_ >> 20), caps_.uma ? "true" : "false",
         VK_API_VERSION_MAJOR(phys_props_.apiVersion), VK_API_VERSION_MINOR(phys_props_.apiVersion));
    return true;
}

bool VulkanBackend::CreateInstanceAndDevice() {
    auto* win = static_cast<SDL_Window*>(app::Window());
    if (!win) {
        LOGE("vulkan: app::Window() is null");
        return false;
    }

    uint32_t sdl_ext_count = 0;
    const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);
    std::vector<const char*> inst_exts;
    for (uint32_t i = 0; i < sdl_ext_count; ++i) inst_exts.push_back(sdl_exts[i]);

    bool want_debug = std::getenv("XBE_VK_DEBUG") != nullptr;
    std::vector<const char*> layers;
    if (want_debug) {
        uint32_t lc = 0;
        vk_.enum_inst_layers(&lc, nullptr);
        std::vector<VkLayerProperties> lprops(lc);
        vk_.enum_inst_layers(&lc, lprops.data());
        for (const auto& lp : lprops) {
            if (std::strcmp(lp.layerName, "VK_LAYER_KHRONOS_validation") == 0) {
                layers.push_back("VK_LAYER_KHRONOS_validation");
                break;
            }
        }
    }

    VkApplicationInfo app_info{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app_info.pApplicationName = "The Suffering Recomp";
    app_info.applicationVersion = VK_MAKE_VERSION(1, 3, 0);
    app_info.pEngineName = "XboxXBERecomp";
    app_info.engineVersion = VK_MAKE_VERSION(1, 3, 0);
    app_info.apiVersion = VK_API_VERSION_1_2;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app_info;
    ici.enabledExtensionCount = uint32_t(inst_exts.size());
    ici.ppEnabledExtensionNames = inst_exts.data();
    ici.enabledLayerCount = uint32_t(layers.size());
    ici.ppEnabledLayerNames = layers.data();

    if (vk_.create_instance(&ici, nullptr, &instance_) != VK_SUCCESS) {
        LOGE("vulkan: vkCreateInstance failed");
        return false;
    }
    if (!vk_.LoadInstance(instance_)) {
        LOGE("vulkan: failed to load instance functions");
        return false;
    }
    if (!SDL_Vulkan_CreateSurface(win, instance_, nullptr, &surface_)) {
        LOGE("vulkan: SDL_Vulkan_CreateSurface failed: %s", SDL_GetError());
        return false;
    }

    uint32_t dev_count = 0;
    vk_.enum_phys_devs(instance_, &dev_count, nullptr);
    if (dev_count == 0) {
        LOGE("vulkan: no Vulkan physical devices found");
        return false;
    }
    std::vector<VkPhysicalDevice> phys_list(dev_count);
    vk_.enum_phys_devs(instance_, &dev_count, phys_list.data());

    struct Cand {
        VkPhysicalDevice pd = VK_NULL_HANDLE;
        VkPhysicalDeviceProperties props{};
        VkPhysicalDeviceFeatures feats{};
        VkPhysicalDeviceVulkan12Features vk12{};
        VkPhysicalDeviceMemoryProperties mem{};
        uint32_t qfam = ~0u;
        uint64_t vram = 0;
        std::string key;
        bool is_sw = false;
        bool has_custom_border = false;
        bool has_mem_budget = false;
        int priority = 0;
    };
    std::vector<Cand> cands;
    std::unordered_map<uint64_t, uint32_t> ord_map;
    for (VkPhysicalDevice pd : phys_list) {
        Cand c;
        c.pd = pd;
        vk_.get_phys_props(pd, &c.props);
        VkPhysicalDeviceFeatures2 f2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
        c.vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        f2.pNext = &c.vk12;
        vk_.get_phys_feats2(pd, &f2);
        c.feats = f2.features;
        LOGR("vulkan: device '%s' api=%u.%u type=%d: timeline=%d geom=%d fillNonSolid=%d aniso=%d bc=%d samplerMirror=%d depthClamp=%d",
             c.props.deviceName, VK_API_VERSION_MAJOR(c.props.apiVersion), VK_API_VERSION_MINOR(c.props.apiVersion),
             int(c.props.deviceType), int(c.vk12.timelineSemaphore), int(c.feats.geometryShader),
             int(c.feats.fillModeNonSolid), int(c.feats.samplerAnisotropy), int(c.feats.textureCompressionBC),
             int(c.vk12.samplerMirrorClampToEdge), int(c.feats.depthClamp));
        if (c.props.apiVersion < VK_API_VERSION_1_2) {
            LOGW("vulkan: skipped: API below 1.2");
            continue;
        }
        // fillModeNonSolid (wireframe) and textureCompressionBC are optional: wireframe falls back to fill and
        // DXT textures are decoded on the CPU when the GPU has no BCn support (most mobile GPUs).
        if (!c.vk12.timelineSemaphore || !c.feats.geometryShader || !c.feats.samplerAnisotropy) {
            LOGW("vulkan: skipped: missing features (timeline=%d geom=%d aniso=%d)",
                 int(c.vk12.timelineSemaphore), int(c.feats.geometryShader), int(c.feats.samplerAnisotropy));
            continue;
        }

        uint32_t qcount = 0;
        vk_.get_queue_fams(pd, &qcount, nullptr);
        std::vector<VkQueueFamilyProperties> qprops(qcount);
        vk_.get_queue_fams(pd, &qcount, qprops.data());
        for (uint32_t q = 0; q < qcount; ++q) {
            VkBool32 sup = VK_FALSE;
            vk_.get_surf_support(pd, q, surface_, &sup);
            if ((qprops[q].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
                    (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT) &&
                sup) {
                c.qfam = q;
                break;
            }
        }
        if (c.qfam == ~0u) continue;

        uint32_t ecount = 0;
        vk_.enum_dev_exts(pd, nullptr, &ecount, nullptr);
        std::vector<VkExtensionProperties> eprops(ecount);
        vk_.enum_dev_exts(pd, nullptr, &ecount, eprops.data());
        bool has_swap = false;
        for (const auto& ep : eprops) {
            if (std::strcmp(ep.extensionName, VK_KHR_SWAPCHAIN_EXTENSION_NAME) == 0) has_swap = true;
            if (std::strcmp(ep.extensionName, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) == 0) c.has_custom_border = true;
            if (std::strcmp(ep.extensionName, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME) == 0) c.has_mem_budget = true;
        }
        if (!has_swap) continue;

        vk_.get_phys_mem(pd, &c.mem);
        for (uint32_t h = 0; h < c.mem.memoryHeapCount; ++h) {
            if (c.mem.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) c.vram += c.mem.memoryHeaps[h].size;
        }
        c.is_sw = (c.props.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU);
        switch (c.props.deviceType) {
            case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: c.priority = 4; break;
            case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: c.priority = 3; break;
            case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: c.priority = 2; break;
            case VK_PHYSICAL_DEVICE_TYPE_CPU: c.priority = 1; break;
            default: c.priority = 0; break;
        }
        uint64_t k = (uint64_t(c.props.vendorID) << 32) | uint64_t(c.props.deviceID);
        uint32_t ord = ord_map[k]++;
        char keybuf[64];
        std::snprintf(keybuf, sizeof(keybuf), "%04X:%04X:%08X:%u", c.props.vendorID, c.props.deviceID, 0u, ord);
        c.key = keybuf;
        cands.push_back(std::move(c));
    }

    if (cands.empty()) {
        LOGE("vulkan: no Vulkan 1.2 device with required features found");
        return false;
    }

    std::stable_sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.priority != b.priority) return a.priority > b.priority;
        return a.vram > b.vram;
    });

    int chosen = -1;
    const std::string& want = app::Get().gpu_adapter;
    if (!want.empty() && LowerAscii(want) != "auto") {
        std::string wlow = LowerAscii(want);
        for (size_t i = 0; i < cands.size(); ++i) {
            if (LowerAscii(cands[i].key) == wlow || LowerAscii(cands[i].props.deviceName).find(wlow) != std::string::npos) {
                chosen = int(i);
                break;
            }
        }
    }
    if (chosen < 0) chosen = 0;

    const Cand& sel = cands[size_t(chosen)];
    phys_ = sel.pd;
    phys_props_ = sel.props;
    mem_props_ = sel.mem;
    queue_family_ = sel.qfam;
    has_custom_border_ = sel.has_custom_border;
    has_mem_budget_ = sel.has_mem_budget;
    ubo_align_ = std::max<uint64_t>(256, phys_props_.limits.minUniformBufferOffsetAlignment);

    // Check preferred depth format
    VkFormatProperties fp{};
    vk_.get_fmt_props(phys_, VK_FORMAT_D32_SFLOAT_S8_UINT, &fp);
    VkFormatFeatureFlags need_ds = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((fp.optimalTilingFeatures & need_ds) == need_ds) {
        depth_fmt_ = VK_FORMAT_D32_SFLOAT_S8_UINT;
    } else {
        depth_fmt_ = VK_FORMAT_D24_UNORM_S8_UINT;
    }

    float qprio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = queue_family_;
    qci.queueCount = 1;
    qci.pQueuePriorities = &qprio;

    std::vector<const char*> dev_exts = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    if (has_custom_border_) dev_exts.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    if (has_mem_budget_) dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);

    fill_non_solid_ = sel.feats.fillModeNonSolid != 0;
    gpu::SetHostBcSupported(sel.feats.textureCompressionBC != 0);

    VkPhysicalDeviceFeatures enabled_feats{};
    enabled_feats.geometryShader = VK_TRUE;
    enabled_feats.fillModeNonSolid = fill_non_solid_ ? VK_TRUE : VK_FALSE;
    enabled_feats.samplerAnisotropy = VK_TRUE;
    enabled_feats.textureCompressionBC = sel.feats.textureCompressionBC;
    enabled_feats.occlusionQueryPrecise = sel.feats.occlusionQueryPrecise;
    enabled_feats.shaderStorageImageWriteWithoutFormat = sel.feats.shaderStorageImageWriteWithoutFormat;

    VkPhysicalDeviceVulkan12Features enabled_vk12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    enabled_vk12.timelineSemaphore = VK_TRUE;

    VkPhysicalDeviceCustomBorderColorFeaturesEXT border_feats{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT};
    if (has_custom_border_) {
        border_feats.customBorderColors = VK_TRUE;
        border_feats.customBorderColorWithoutFormat = VK_TRUE;
        enabled_vk12.pNext = &border_feats;
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &enabled_vk12;
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = uint32_t(dev_exts.size());
    dci.ppEnabledExtensionNames = dev_exts.data();
    dci.pEnabledFeatures = &enabled_feats;

    if (vk_.create_device(phys_, &dci, nullptr, &dev_) != VK_SUCCESS) {
        LOGE("vulkan: vkCreateDevice failed for %s", phys_props_.deviceName);
        return false;
    }
    if (!vk_.LoadDevice(dev_)) {
        LOGE("vulkan: failed to load device functions");
        return false;
    }
    vk_.get_queue(dev_, queue_family_, 0, &queue_);

    // Probe present modes
    uint32_t pm_count = 0;
    vk_.get_surf_modes(phys_, surface_, &pm_count, nullptr);
    std::vector<VkPresentModeKHR> pms(pm_count);
    vk_.get_surf_modes(phys_, surface_, &pm_count, pms.data());
    for (auto m : pms) {
        if (m == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate_ = true;
        if (m == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox_ = true;
    }

    // Populate GpuCaps & adaptive upload ring size
    bool all_host_vis = true;
    uint64_t shared_mem = 0;
    for (uint32_t h = 0; h < mem_props_.memoryHeapCount; ++h) {
        if (!(mem_props_.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) {
            shared_mem += mem_props_.memoryHeaps[h].size;
        }
    }
    for (uint32_t t = 0; t < mem_props_.memoryTypeCount; ++t) {
        if ((mem_props_.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            !(mem_props_.memoryTypes[t].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            all_host_vis = false;
            break;
        }
    }
    bool uma = (phys_props_.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ||
               (phys_props_.deviceType == VK_PHYSICAL_DEVICE_TYPE_CPU) || all_host_vis;

    caps_ = GpuCaps{};
    caps_.adapter_name = phys_props_.deviceName;
    caps_.vendor_id = phys_props_.vendorID;
    caps_.device_id = phys_props_.deviceID;
    caps_.subsys_id = 0;
    caps_.revision = phys_props_.driverVersion;
    caps_.dedicated_vram = sel.vram;
    caps_.shared_mem = shared_mem;
    caps_.uma = uma;
    caps_.cache_coherent_uma = uma;
    caps_.max_feature_level = phys_props_.apiVersion;
    caps_.max_shader_model = 0x65;
    caps_.allow_tearing = has_immediate_;

    uint64_t total_ram = TotalSystemRamBytes();
    total_sys_mem_ = total_ram;
    if (caps_.uma && total_ram >= (11ull << 30)) {
        upload_size_ = 32ull << 20;
        upload_reserve_ = 4ull << 20;
    } else if (caps_.uma || caps_.dedicated_vram < (3ull << 30) || total_ram <= (8704ull << 20)) {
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

    LOGR("Vulkan adapter: %s (VID=0x%04X DID=0x%04X VRAM=%llu MiB UMA=%s SW=%s Immediate=%s Mailbox=%s)",
         caps_.adapter_name.c_str(), caps_.vendor_id, caps_.device_id,
         (unsigned long long)(caps_.dedicated_vram >> 20), caps_.uma ? "true" : "false", sel.is_sw ? "true" : "false",
         has_immediate_ ? "true" : "false", has_mailbox_ ? "true" : "false");
    return true;
}

bool VulkanBackend::CreateSwapchain(uint32_t w, uint32_t h) {
    VkSurfaceCapabilitiesKHR caps{};
    if (vk_.get_surf_caps(phys_, surface_, &caps) != VK_SUCCESS) return false;

    uint32_t fmt_count = 0;
    vk_.get_surf_fmts(phys_, surface_, &fmt_count, nullptr);
    std::vector<VkSurfaceFormatKHR> fmts(fmt_count);
    vk_.get_surf_fmts(phys_, surface_, &fmt_count, fmts.data());
    if (fmts.empty()) return false;

    VkSurfaceFormatKHR chosen_fmt = fmts[0];
    for (const auto& f : fmts) {
        if (f.format == VK_FORMAT_B8G8R8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
            chosen_fmt = f;
            break;
        }
    }
    if (chosen_fmt.format != VK_FORMAT_B8G8R8A8_UNORM) {
        for (const auto& f : fmts) {
            if (f.format == VK_FORMAT_R8G8B8A8_UNORM && f.colorSpace == VK_COLOR_SPACE_SRGB_NONLINEAR_KHR) {
                chosen_fmt = f;
                break;
            }
        }
    }

    // Choose present mode from settings
    const app::Settings& cfg = app::Get();
    last_present_mode_req_ = cfg.present_mode;
    last_fps_cap_req_ = cfg.fps_cap;
    uint32_t hz = app::DisplayRefreshHz();
    last_display_hz_ = hz;
    uint32_t cap = cfg.fps_cap == app::kFpsCapRefresh ? hz : cfg.fps_cap;
    VkPresentModeKHR pm = VK_PRESENT_MODE_FIFO_KHR;
    switch (cfg.present_mode) {
        case app::PresentMode::VSync:
            if (cap > 0 && hz > 0 && std::fabs(double(hz) - double(cap)) > 1.5 && has_mailbox_) {
                pm = VK_PRESENT_MODE_MAILBOX_KHR;
            } else {
                pm = VK_PRESENT_MODE_FIFO_KHR;
            }
            break;
        case app::PresentMode::VrrAllowTearing:
            pm = has_immediate_ ? VK_PRESENT_MODE_IMMEDIATE_KHR
                                : (has_mailbox_ ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR);
            break;
        case app::PresentMode::TearFreeMailbox:
            pm = has_mailbox_ ? VK_PRESENT_MODE_MAILBOX_KHR : VK_PRESENT_MODE_FIFO_KHR;
            break;
        case app::PresentMode::Auto:
        default: {
            bool match_hz = (cap > 0 && hz > 0 && std::fabs(double(hz) - double(cap)) <= 1.5);
            if (match_hz) pm = VK_PRESENT_MODE_FIFO_KHR;
            else if (has_mailbox_) pm = VK_PRESENT_MODE_MAILBOX_KHR;
            else if (has_immediate_) pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
            else pm = VK_PRESENT_MODE_FIFO_KHR;
            break;
        }
    }
    active_present_mode_ = pm;

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX && caps.currentExtent.width > 0 && caps.currentExtent.height > 0) {
        extent = caps.currentExtent;
    } else {
        extent.width = std::clamp(w, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(h, caps.minImageExtent.height, caps.maxImageExtent.height);
    }
    if (extent.width == 0 || extent.height == 0) return false;

    uint32_t img_count = std::max(uint32_t(kFrames), caps.minImageCount);
    if (caps.maxImageCount > 0 && img_count > caps.maxImageCount) img_count = caps.maxImageCount;

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkSwapchainCreateInfoKHR sci{VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = surface_;
    sci.minImageCount = img_count;
    sci.imageFormat = chosen_fmt.format;
    sci.imageColorSpace = chosen_fmt.colorSpace;
    sci.imageExtent = extent;
    sci.imageArrayLayers = 1;
    sci.imageUsage = usage;
    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    // Android rotates the activity when the phone turns landscape, so the surface reports a non-identity
    // currentTransform. We always render in the display's current orientation, so ask the compositor not
    // to rotate our buffers again when the surface supports identity; otherwise keep the current transform
    // and rotate the final present blit ourselves below.
    VkSurfaceTransformFlagBitsKHR pre_transform = caps.currentTransform;
    const bool rotate_present = (pre_transform == VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR ||
                                 pre_transform == VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
    if (caps.supportedTransforms & VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR) {
        pre_transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
    }
    LOGR("vulkan: surface caps extent=%ux%u min=%ux%u max=%ux%u transform=0x%x supported=0x%x using=0x%x",
         caps.currentExtent.width, caps.currentExtent.height, caps.minImageExtent.width, caps.minImageExtent.height,
         caps.maxImageExtent.width, caps.maxImageExtent.height, uint32_t(caps.currentTransform),
         uint32_t(caps.supportedTransforms), uint32_t(pre_transform));
    rotate_present_ = rotate_present && (pre_transform != VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR);
    if (rotate_present_) {
        // Swapchain images are stored pre-rotated in the display's natural orientation.
        std::swap(extent.width, extent.height);
    }
    sci.preTransform = pre_transform;
    sci.compositeAlpha = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR)
                             ? VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR
                             : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    sci.presentMode = pm;
    sci.clipped = VK_TRUE;
    sci.oldSwapchain = swapchain_;

    VkSwapchainKHR new_sc = VK_NULL_HANDLE;
    if (vk_.create_swapchain(dev_, &sci, nullptr, &new_sc) != VK_SUCCESS) {
        LOGE("vulkan: vkCreateSwapchainKHR(%ux%u) failed", extent.width, extent.height);
        return false;
    }
    DestroySwapchain();
    swapchain_ = new_sc;
    swap_fmt_ = chosen_fmt.format;
    bb_w_ = extent.width;
    bb_h_ = extent.height;

    if (present_rp_ != VK_NULL_HANDLE) {
        vk_.destroy_rp(dev_, present_rp_, nullptr);
        present_rp_ = VK_NULL_HANDLE;
    }
    {
        VkAttachmentDescription att{};
        att.format = swap_fmt_;
        att.samples = VK_SAMPLE_COUNT_1_BIT;
        att.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        att.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        att.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        att.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        VkAttachmentReference ref{0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sub{};
        sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
        sub.colorAttachmentCount = 1;
        sub.pColorAttachments = &ref;
        // Upscaling, fallback blits, and UI can each load/write this attachment in
        // separate passes without changing its layout. Preserve their memory dependency.
        VkSubpassDependency dep{};
        dep.srcSubpass = VK_SUBPASS_EXTERNAL;
        dep.dstSubpass = 0;
        dep.srcStageMask = dep.dstStageMask = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;
        VkRenderPassCreateInfo rpi{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
        rpi.attachmentCount = 1;
        rpi.pAttachments = &att;
        rpi.subpassCount = 1;
        rpi.pSubpasses = &sub;
        rpi.dependencyCount = 1;
        rpi.pDependencies = &dep;
        if (vk_.create_rp(dev_, &rpi, nullptr, &present_rp_) != VK_SUCCESS) return false;
    }

    uint32_t sc_cnt = 0;
    vk_.get_swapchain_images(dev_, swapchain_, &sc_cnt, nullptr);
    swap_images_.resize(sc_cnt);
    vk_.get_swapchain_images(dev_, swapchain_, &sc_cnt, swap_images_.data());
    swap_views_.resize(sc_cnt, VK_NULL_HANDLE);
    swap_fbs_.resize(sc_cnt, VK_NULL_HANDLE);
    render_done_sems_.resize(sc_cnt, VK_NULL_HANDLE);
    for (uint32_t i = 0; i < sc_cnt; ++i) {
        swap_views_[i] = CreateImageView(swap_images_[i], VK_IMAGE_VIEW_TYPE_2D, swap_fmt_, VK_IMAGE_ASPECT_COLOR_BIT);
        VkFramebufferCreateInfo fbi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
        fbi.renderPass = present_rp_;
        fbi.attachmentCount = 1;
        fbi.pAttachments = &swap_views_[i];
        fbi.width = bb_w_;
        fbi.height = bb_h_;
        fbi.layers = 1;
        if (vk_.create_fb(dev_, &fbi, nullptr, &swap_fbs_[i]) != VK_SUCCESS) return false;
        VkSemaphoreCreateInfo smi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vk_.create_sem(dev_, &smi, nullptr, &render_done_sems_[i]) != VK_SUCCESS) return false;
    }
    swapchain_dirty_ = false;
    return true;
}

void VulkanBackend::DestroySwapchain() {
    for (auto s : render_done_sems_)
        if (s != VK_NULL_HANDLE) vk_.destroy_sem(dev_, s, nullptr);
    render_done_sems_.clear();
    for (auto fb : swap_fbs_)
        if (fb != VK_NULL_HANDLE) vk_.destroy_fb(dev_, fb, nullptr);
    swap_fbs_.clear();
    for (auto v : swap_views_)
        if (v != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, v, nullptr);
    swap_views_.clear();
    swap_images_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vk_.destroy_swapchain(dev_, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
}

bool VulkanBackend::CreatePipelineLayout() {
    // Set 0: b0..b1 (dynamic UBOs 0..1), t0..t3 (sampled images 4..7), s0..s3 (samplers 12..15)
    VkDescriptorSetLayoutBinding b[10]{};
    b[0] = {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL_GRAPHICS, nullptr};
    b[1] = {1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, 1, VK_SHADER_STAGE_ALL_GRAPHICS, nullptr};
    for (uint32_t i = 0; i < 4; ++i)
        b[2 + i] = {4 + i, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};
    for (uint32_t i = 0; i < 4; ++i)
        b[6 + i] = {12 + i, VK_DESCRIPTOR_TYPE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, nullptr};

    VkDescriptorSetLayoutCreateInfo dci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dci.bindingCount = 10;
    dci.pBindings = b;
    if (vk_.create_dsl(dev_, &dci, nullptr, &gfx_dsl_) != VK_SUCCESS) return false;

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &gfx_dsl_;
    return vk_.create_pipe_layout(dev_, &plci, nullptr, &gfx_layout_) == VK_SUCCESS;
}

uint32_t VulkanBackend::FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags props) const {
    for (uint32_t i = 0; i < mem_props_.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) && (mem_props_.memoryTypes[i].propertyFlags & props) == props) return i;
    }
    return ~0u;
}

bool VulkanBackend::CreateBuffer(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags props,
                                 VkBuffer& buf, VkDeviceMemory& mem, uint8_t** mapped, bool* coherent) {
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = usage;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk_.create_buf(dev_, &bci, nullptr, &buf) != VK_SUCCESS) return false;
    VkMemoryRequirements mr{};
    vk_.get_buf_mem_req(dev_, buf, &mr);
    uint32_t mt = FindMemoryType(mr.memoryTypeBits, props);
    if (mt == ~0u && (props & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) {
        mt = FindMemoryType(mr.memoryTypeBits, props & ~VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    }
    if (mt == ~0u && (props & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
        mt = FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    }
    if (mt == ~0u) {
        vk_.destroy_buf(dev_, buf, nullptr);
        buf = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    if (vk_.alloc_mem(dev_, &ai, nullptr, &mem) != VK_SUCCESS || vk_.bind_buf_mem(dev_, buf, mem, 0) != VK_SUCCESS) {
        vk_.destroy_buf(dev_, buf, nullptr);
        if (mem != VK_NULL_HANDLE) vk_.free_mem(dev_, mem, nullptr);
        buf = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        return false;
    }
    if (coherent) *coherent = (mem_props_.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
    if (mapped) {
        void* p = nullptr;
        if (vk_.map_mem(dev_, mem, 0, VK_WHOLE_SIZE, 0, &p) != VK_SUCCESS || !p) return false;
        *mapped = static_cast<uint8_t*>(p);
    }
    return true;
}

bool VulkanBackend::CreateImage(uint32_t w, uint32_t h, uint32_t depth, uint32_t layers, uint32_t mips, VkFormat fmt,
                                VkImageType type, VkImageCreateFlags flags, VkImageUsageFlags usage, VkImage& img,
                                VkDeviceMemory& mem) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = flags;
    ci.imageType = type;
    ci.format = fmt;
    ci.extent = {std::max(w, 1u), std::max(h, 1u), std::max(depth, 1u)};
    ci.mipLevels = std::max(mips, 1u);
    ci.arrayLayers = std::max(layers, 1u);
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_.create_img(dev_, &ci, nullptr, &img) != VK_SUCCESS) return false;

    VkMemoryRequirements mr{};
    vk_.get_img_mem_req(dev_, img, &mr);
    uint32_t mt = FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == ~0u) mt = FindMemoryType(mr.memoryTypeBits, 0);
    if (mt == ~0u) {
        vk_.destroy_img(dev_, img, nullptr);
        img = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    if (vk_.alloc_mem(dev_, &ai, nullptr, &mem) != VK_SUCCESS || vk_.bind_img_mem(dev_, img, mem, 0) != VK_SUCCESS) {
        vk_.destroy_img(dev_, img, nullptr);
        if (mem != VK_NULL_HANDLE) vk_.free_mem(dev_, mem, nullptr);
        img = VK_NULL_HANDLE;
        mem = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

bool VulkanBackend::AllocTexSlab(uint32_t mem_type, VkDeviceSize size, VkDeviceSize align, uint32_t& out_slab,
                                 VkDeviceSize& out_off) {
    if (size == 0 || size > kVkTexSlabMaxAlloc) return false;
    align = std::max<VkDeviceSize>(align, 256);
    for (uint32_t si = 0; si < tex_slabs_.size(); ++si) {
        if (tex_slabs_[si].mem_type != mem_type) continue;
        auto& fl = tex_slabs_[si].free_list;
        for (size_t i = 0; i < fl.size(); ++i) {
            VkDeviceSize aligned = (fl[i].off + align - 1) & ~(align - 1);
            VkDeviceSize pad = aligned - fl[i].off;
            if (fl[i].size < pad + size) continue;
            VkDeviceSize tail_off = aligned + size;
            VkDeviceSize tail_size = (fl[i].off + fl[i].size) - tail_off;
            if (pad > 0 && tail_size > 0) {
                fl[i].size = pad;
                fl.insert(fl.begin() + ptrdiff_t(i + 1), VkSlabFree{tail_off, tail_size});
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
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = kVkTexSlabSize;
    ai.memoryTypeIndex = mem_type;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (vk_.alloc_mem(dev_, &ai, nullptr, &mem) != VK_SUCCESS || mem == VK_NULL_HANDLE) return false;
    uint32_t si = uint32_t(tex_slabs_.size());
    VkTexSlab slab;
    slab.mem = mem;
    slab.mem_type = mem_type;
    if (kVkTexSlabSize > size) slab.free_list.push_back(VkSlabFree{size, kVkTexSlabSize - size});
    tex_slabs_.push_back(std::move(slab));
    out_slab = si;
    out_off = 0;
    return true;
}

void VulkanBackend::FreeSlabRange(uint32_t slab, VkDeviceSize off, VkDeviceSize size) {
    if (slab >= tex_slabs_.size() || size == 0) return;
    auto& fl = tex_slabs_[slab].free_list;
    auto it = std::lower_bound(fl.begin(), fl.end(), off,
                               [](const VkSlabFree& a, VkDeviceSize b) { return a.off < b; });
    it = fl.insert(it, VkSlabFree{off, size});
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

bool VulkanBackend::CreateTexImage(uint32_t w, uint32_t h, uint32_t depth, uint32_t layers, uint32_t mips, VkFormat fmt,
                                   VkImageType type, VkImageCreateFlags flags, VkImageUsageFlags usage, Tex& tx) {
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.flags = flags;
    ci.imageType = type;
    ci.format = fmt;
    ci.extent = {std::max(w, 1u), std::max(h, 1u), std::max(depth, 1u)};
    ci.mipLevels = std::max(mips, 1u);
    ci.arrayLayers = std::max(layers, 1u);
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_.create_img(dev_, &ci, nullptr, &tx.img) != VK_SUCCESS) return false;

    VkMemoryRequirements mr{};
    vk_.get_img_mem_req(dev_, tx.img, &mr);
    uint32_t mt = FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == ~0u) mt = FindMemoryType(mr.memoryTypeBits, 0);
    if (mt == ~0u) {
        vk_.destroy_img(dev_, tx.img, nullptr);
        tx.img = VK_NULL_HANDLE;
        return false;
    }
    if (mr.size > 0 && mr.size <= kVkTexSlabMaxAlloc) {
        uint32_t slab_id = UINT32_MAX;
        VkDeviceSize slab_off = 0;
        if (AllocTexSlab(mt, mr.size, mr.alignment, slab_id, slab_off)) {
            if (vk_.bind_img_mem(dev_, tx.img, tex_slabs_[slab_id].mem, slab_off) == VK_SUCCESS) {
                tx.slab_id = slab_id;
                tx.slab_off = slab_off;
                tx.slab_size = mr.size;
                tx.needs_aliasing_barrier = true;
                tx.mem = VK_NULL_HANDLE;
                return true;
            }
            FreeSlabRange(slab_id, slab_off, mr.size);
        }
    }
    VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    if (vk_.alloc_mem(dev_, &ai, nullptr, &tx.mem) != VK_SUCCESS ||
        vk_.bind_img_mem(dev_, tx.img, tx.mem, 0) != VK_SUCCESS) {
        vk_.destroy_img(dev_, tx.img, nullptr);
        if (tx.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, tx.mem, nullptr);
        tx.img = VK_NULL_HANDLE;
        tx.mem = VK_NULL_HANDLE;
        return false;
    }
    return true;
}

void VulkanBackend::RetireTex(Tex& tx) {
    if (tx.img != VK_NULL_HANDLE || tx.view != VK_NULL_HANDLE || tx.mem != VK_NULL_HANDLE || tx.slab_id != UINT32_MAX) {
        CurrentFrame().garbage.push_back(
            DeferredDestroy{tx.img, tx.view, VK_NULL_HANDLE, tx.mem, VK_NULL_HANDLE, tx.slab_id, tx.slab_off, tx.slab_size});
        tx.img = VK_NULL_HANDLE;
        tx.view = VK_NULL_HANDLE;
        tx.mem = VK_NULL_HANDLE;
        tx.slab_id = UINT32_MAX;
        tx.slab_off = 0;
        tx.slab_size = 0;
    }
}

VkDescriptorPool VulkanBackend::CreateGraphicsDescPool() {
    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kDescSetsPerFrame * 2},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kDescSetsPerFrame * 4},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kDescSetsPerFrame * 4},
    };
    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.maxSets = kDescSetsPerFrame;
    dpci.poolSizeCount = 3;
    dpci.pPoolSizes = psizes;
    VkDescriptorPool pool = VK_NULL_HANDLE;
    if (vk_.create_desc_pool(dev_, &dpci, nullptr, &pool) != VK_SUCCESS) return VK_NULL_HANDLE;
    return pool;
}

VkImageView VulkanBackend::CreateImageView(VkImage img, VkImageViewType view_type, VkFormat fmt,
                                           VkImageAspectFlags aspect, uint32_t mips, uint32_t layers) {
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img;
    vi.viewType = view_type;
    vi.format = fmt;
    vi.subresourceRange = {aspect, 0, mips, 0, layers};
    VkImageView v = VK_NULL_HANDLE;
    vk_.create_img_view(dev_, &vi, nullptr, &v);
    return v;
}

void VulkanBackend::FreeDeferred(std::vector<DeferredDestroy>& list) {
    for (auto& d : list) {
        if (d.fb != VK_NULL_HANDLE) vk_.destroy_fb(dev_, d.fb, nullptr);
        if (d.view != VK_NULL_HANDLE) vk_.destroy_img_view(dev_, d.view, nullptr);
        if (d.img != VK_NULL_HANDLE) vk_.destroy_img(dev_, d.img, nullptr);
        if (d.buf != VK_NULL_HANDLE) vk_.destroy_buf(dev_, d.buf, nullptr);
        if (d.mem != VK_NULL_HANDLE) vk_.free_mem(dev_, d.mem, nullptr);
        if (d.slab_id != UINT32_MAX) FreeSlabRange(d.slab_id, d.slab_off, d.slab_size);
    }
    list.clear();
}

bool VulkanBackend::CreateFrames() {
    VkSemaphoreTypeCreateInfo tci{VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
    tci.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    tci.initialValue = 0;
    VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, &tci};
    if (vk_.create_sem(dev_, &sci, nullptr, &timeline_sem_) != VK_SUCCESS) return false;

    for (int i = 0; i < kFrames; ++i) {
        VkSemaphoreCreateInfo bsi{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (vk_.create_sem(dev_, &bsi, nullptr, &img_avail_sems_[i]) != VK_SUCCESS) return false;
    }

    static constexpr uint64_t kSizes[] = {64ull << 20, 32ull << 20, 16ull << 20, 8ull << 20};
    VkBufferUsageFlags up_usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                                  VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VkMemoryPropertyFlags up_props = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;

    bool allocated = false;
    for (uint64_t try_sz : kSizes) {
        if (try_sz > upload_size_) continue;
        bool ok = true;
        for (auto& f : frames_) {
            if (f.upload_buf != VK_NULL_HANDLE) { vk_.destroy_buf(dev_, f.upload_buf, nullptr); f.upload_buf = VK_NULL_HANDLE; }
            if (f.upload_mem != VK_NULL_HANDLE) { vk_.free_mem(dev_, f.upload_mem, nullptr); f.upload_mem = VK_NULL_HANDLE; }
            f.map = nullptr;
            if (!CreateBuffer(try_sz, up_usage, up_props, f.upload_buf, f.upload_mem, &f.map)) {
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
    if (!allocated) return false;

    VkDescriptorPoolSize psizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC, kDescSetsPerFrame * 2},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, kDescSetsPerFrame * 4},
        {VK_DESCRIPTOR_TYPE_SAMPLER, kDescSetsPerFrame * 4},
    };
    for (auto& f : frames_) {
        VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
        cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
        cpci.queueFamilyIndex = queue_family_;
        if (vk_.create_cmd_pool(dev_, &cpci, nullptr, &f.cmd_pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cbai.commandPool = f.cmd_pool;
        cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cbai.commandBufferCount = 1;
        if (vk_.alloc_cmd_bufs(dev_, &cbai, &f.cmd) != VK_SUCCESS) return false;

        VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
        dpci.maxSets = kDescSetsPerFrame;
        dpci.poolSizeCount = 3;
        dpci.pPoolSizes = psizes;
        if (vk_.create_desc_pool(dev_, &dpci, nullptr, &f.desc_pool) != VK_SUCCESS) return false;
    }
    cmd_ = frames_[0].cmd;
    return true;
}

bool VulkanBackend::CreateDummyTextures() {
    auto make = [&](DummyTex& d, VkImageType type, VkImageViewType vtype, VkFormat fmt, uint32_t layers,
                    VkImageCreateFlags flags, VkImageAspectFlags aspect, VkImageUsageFlags usage) -> bool {
        if (!CreateImage(1, 1, 1, layers, 1, fmt, type, flags, usage, d.img, d.mem)) return false;
        d.view = CreateImageView(d.img, vtype, fmt, aspect, 1, layers);
        return d.view != VK_NULL_HANDLE;
    };
    return make(dummy_2d_, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, 1, 0,
                VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
           make(dummy_3d_, VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, VK_FORMAT_B8G8R8A8_UNORM, 1, 0,
                VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
           make(dummy_cube_, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, VK_FORMAT_B8G8R8A8_UNORM, 6,
                VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT) &&
           make(dummy_depth_2d_, VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, depth_fmt_, 1, 0, VK_IMAGE_ASPECT_DEPTH_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT);
}

bool VulkanBackend::CreateGammaLut() {
    if (!CreateImage(256, 1, 1, 1, 1, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_TYPE_2D, 0,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, lut_img_, lut_mem_)) {
        return false;
    }
    lut_view_ = CreateImageView(lut_img_, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
    lut_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
    return lut_view_ != VK_NULL_HANDLE;
}

bool VulkanBackend::CreateQueries() {
    VkQueryPoolCreateInfo oci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    oci.queryType = VK_QUERY_TYPE_OCCLUSION;
    oci.queryCount = kQueries;
    if (vk_.create_query_pool(dev_, &oci, nullptr, &occ_pool_) == VK_SUCCESS) {
        uint8_t* mapped = nullptr;
        if (CreateBuffer(uint64_t(kQueries) * sizeof(uint64_t), VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         occ_rb_, occ_rb_mem_, &mapped, &occ_coherent_)) {
            occ_counts_ = reinterpret_cast<const uint64_t*>(mapped);
        }
    }
    if (phys_props_.limits.timestampComputeAndGraphics && phys_props_.limits.timestampPeriod > 0.0f) {
        VkQueryPoolCreateInfo tci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        tci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        tci.queryCount = uint32_t(kFrames * 2);
        vk_.create_query_pool(dev_, &tci, nullptr, &ts_pool_);
    }
    return true;
}

bool VulkanBackend::InitImGui() {
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
    };
    VkDescriptorPoolCreateInfo pci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    pci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pci.maxSets = 64;
    pci.poolSizeCount = 1;
    pci.pPoolSizes = pool_sizes;
    if (vk_.create_desc_pool(dev_, &pci, nullptr, &ui_pool_) != VK_SUCCESS) return false;

    g_imgui_vk_loader = {vk_.get_inst_proc, instance_};
    if (!ImGui_ImplVulkan_LoadFunctions(ImGuiVkLoadFunc, nullptr)) {
        LOGE("vulkan: ImGui_ImplVulkan_LoadFunctions failed");
        return false;
    }

    ImGui_ImplVulkan_InitInfo ii{};
    ii.Instance = instance_;
    ii.PhysicalDevice = phys_;
    ii.Device = dev_;
    ii.QueueFamily = queue_family_;
    ii.Queue = queue_;
    ii.DescriptorPool = ui_pool_;
    ii.RenderPass = present_rp_;
    ii.MinImageCount = uint32_t(std::max<size_t>(2, swap_images_.size()));
    ii.ImageCount = uint32_t(std::max<size_t>(2, swap_images_.size()));
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.PipelineCache = pipe_cache_;
    if (!ImGui_ImplVulkan_Init(&ii)) {
        LOGE("vulkan: ImGui_ImplVulkan_Init failed");
        return false;
    }
    imgui_inited_ = true;
    return true;
}

void VulkanBackend::ParseCaptureCli() {
    auto args = ReadProcCmdline();
    for (size_t i = 1; i < args.size(); ++i) {
        const std::string& a = args[i];
        auto take = [&](const char* flag, std::string& val) -> bool {
            size_t n = std::strlen(flag);
            if (a == flag && i + 1 < args.size()) {
                val = args[++i];
                return true;
            }
            if (a.size() > n + 1 && a.compare(0, n, flag) == 0 && a[n] == '=') {
                val = a.substr(n + 1);
                return true;
            }
            return false;
        };
        std::string v;
        if (take("--capture-bmp", v)) cli_cap_bmp_ = std::filesystem::path(v);
        else if (take("--capture-at-gframe", v)) cli_cap_at_gframe_ = uint32_t(std::max(0, std::atoi(v.c_str())));
        else if (take("--capture-after-frames", v)) cli_cap_after_frames_ = uint64_t(std::max(0, std::atoi(v.c_str())));
        else if (take("--capture-after-3d-frames", v))
            cli_cap_after_3d_frames_ = uint64_t(std::max(0, std::atoi(v.c_str())));
        else if (take("--capture-min-3d-ms", v))
            cli_cap_min_3d_ms_ = double(std::max(0, std::atoi(v.c_str())));
        else if (a == "--capture-exit") cli_cap_exit_ = true;
    }
}

void VulkanBackend::ComputeRenderExtents(uint32_t& out_rw, uint32_t& out_rh, uint32_t& out_vpx, uint32_t& out_vpy,
                                         uint32_t& out_vpw, uint32_t& out_vph) const {
#ifdef __ANDROID__
    // Phones/tablets have every kind of aspect ratio: stretch the guest image across the whole screen so
    // there are never pillarbox or letterbox bars.
    out_vpx = 0;
    out_vpy = 0;
    out_vpw = std::max(bb_w_, 1u);
    out_vph = std::max(bb_h_, 1u);
    const app::Settings& as = app::Get();
    if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
        u->ResolveRenderSize(out_vpw, out_vph, guest_w_, guest_h_, true, out_rw, out_rh);
    } else {
        float factor = std::clamp(float(as.render_percent) / 100.0f, 0.33f, 2.0f);
        out_rw = std::max(320u, uint32_t(std::lround(out_vpw * factor)) & ~1u);
        out_rh = std::max(240u, uint32_t(std::lround(out_vph * factor)) & ~1u);
    }
    out_rw = std::max(320u, out_rw & ~1u);
    out_rh = std::max(240u, out_rh & ~1u);
    return;
#endif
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

void VulkanBackend::InitUpscaler() {
    Upscaler* u = g_upscaler.load(std::memory_order_acquire);
    if (!u) return;
    UpscalerInitDesc desc{};
    desc.device = reinterpret_cast<void*>(dev_);
    desc.queue = reinterpret_cast<void*>(phys_);
    desc.cmd_list = reinterpret_cast<void*>(cmd_);
    desc.caps = caps_;
    desc.host.ctx = this;
    desc.host.transition = [](void* ctx, void* res, uint32_t* cur_state, uint32_t want_state) {
        auto* self = static_cast<VulkanBackend*>(ctx);
        if (!res || !cur_state) return;
        VkImageLayout st = static_cast<VkImageLayout>(*cur_state);
        self->TransitionImage(reinterpret_cast<VkImage>(res), st, static_cast<VkImageLayout>(want_state),
                              VK_IMAGE_ASPECT_COLOR_BIT);
        *cur_state = uint32_t(st);
    };
    desc.host.compile = [](void* ctx, const std::string& src, const char* entry, const char* profile,
                           uint64_t* out_hash) -> void* {
        auto* self = static_cast<VulkanBackend*>(ctx);
        uint64_t h = 0;
        VkShaderModule mod = self->Compile(src, entry, profile, h);
        if (out_hash) *out_hash = h;
        return reinterpret_cast<void*>(mod);
    };
    desc.host.create_or_load_compute_pso = [](void* ctx, const wchar_t* /*name*/, const void* d, void** out_pso) -> bool {
        auto* self = static_cast<VulkanBackend*>(ctx);
        if (!d || !out_pso) return false;
        VkPipeline pipe = VK_NULL_HANDLE;
        auto pt0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
        VkResult r = self->vk_.create_comp_pipes(self->dev_, self->pipe_cache_, 1,
                                                 static_cast<const VkComputePipelineCreateInfo*>(d), nullptr, &pipe);
        if (perf::Enabled()) perf::RecordPsoCreate(PerfMs(pt0));
        if (r != VK_SUCCESS) return false;
        self->pso_dirty_ = true;
        self->cache_dirty_frame_ = self->presents_;
        *out_pso = reinterpret_cast<void*>(pipe);
        return true;
    };
    desc.host.create_or_load_graphics_pso = [](void* ctx, const wchar_t* name, const void* d, void** out_pso) -> bool {
        auto* self = static_cast<VulkanBackend*>(ctx);
        if (!out_pso) return false;
        // Special query: name == nullptr && desc == nullptr returns swapchain present VkRenderPass
        if (!name && !d) {
            *out_pso = reinterpret_cast<void*>(self->present_rp_);
            return self->present_rp_ != VK_NULL_HANDLE;
        }
        if (!d) return false;
        VkGraphicsPipelineCreateInfo ci = *static_cast<const VkGraphicsPipelineCreateInfo*>(d);
        if (ci.renderPass == VK_NULL_HANDLE) ci.renderPass = self->present_rp_;
        VkPipeline pipe = VK_NULL_HANDLE;
        auto pt0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
        VkResult r = self->vk_.create_gfx_pipes(self->dev_, self->pipe_cache_, 1, &ci, nullptr, &pipe);
        if (perf::Enabled()) perf::RecordPsoCreate(PerfMs(pt0));
        if (r != VK_SUCCESS) return false;
        self->pso_dirty_ = true;
        self->cache_dirty_frame_ = self->presents_;
        *out_pso = reinterpret_cast<void*>(pipe);
        return true;
    };
    desc.host.flush = [](void* ctx) { static_cast<VulkanBackend*>(ctx)->Flush(); };
    desc.host.upload = [](void* ctx, uint64_t size, uint64_t align, void** out_res, uint64_t* out_off, uint8_t** out_cpu,
                          uint64_t* out_gpu) -> bool {
        auto* self = static_cast<VulkanBackend*>(ctx);
        Alloc a = self->Upload(size, align);
        if (a.buf == VK_NULL_HANDLE || !a.cpu) return false;
        if (out_res) *out_res = reinterpret_cast<void*>(a.buf);
        if (out_off) *out_off = a.off;
        if (out_cpu) *out_cpu = a.cpu;
        if (out_gpu) *out_gpu = a.off;
        return true;
    };
    desc.host.get_pipeline_library = [](void* ctx) -> void* {
        return reinterpret_cast<void*>(static_cast<VulkanBackend*>(ctx)->instance_);
    };
    upscaler_inited_ = u->Init(desc);
}

void VulkanBackend::LoadSettings() {
    ComputeRenderExtents(render_w_, render_h_, vp_x_, vp_y_, vp_w_, vp_h_);
    scale_x_ = float(render_w_) / float(guest_w_);
    scale_y_ = float(render_h_) / float(guest_h_);
    scale_ = scale_y_;
    const app::Settings& s = app::Get();
    last_upscaler_mode_ = s.upscaler;
    last_upscale_quality_ = s.upscale_quality;
    last_aspect_correct_ = s.aspect_correct_render;
    texturedumper::Update();
}

// --- Synchronization, Recording, RenderPasses & Barriers ---

uint64_t VulkanBackend::GetCompletedValue() const {
    uint64_t v = 0;
    if (timeline_sem_ != VK_NULL_HANDLE) vk_.get_sem_val(dev_, timeline_sem_, &v);
    return v;
}

void VulkanBackend::WaitTimeline(uint64_t value) {
    if (value == 0 || GetCompletedValue() >= value) return;
    VkSemaphoreWaitInfo wi{VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO};
    wi.semaphoreCount = 1;
    wi.pSemaphores = &timeline_sem_;
    wi.pValues = &value;
    vk_.wait_sems(dev_, &wi, UINT64_MAX);
}

void VulkanBackend::WaitGpuFrame(uint64_t n) {
    uint64_t fence = present_fence_[n % (kFrames + 1)].load();
    if (fence) WaitTimeline(fence);
}

void VulkanBackend::Begin() {
    Frame& f = CurrentFrame();
    cmd_ = f.cmd;
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vk_.begin_cmd_buf(cmd_, &bi);
    if (ts_pool_ != VK_NULL_HANDLE && !ts_started_) {
        uint32_t slot = uint32_t(frame_ % kFrames);
        vk_.cmd_reset_qp(cmd_, ts_pool_, slot * 2u, 2u);
        vk_.cmd_write_ts(cmd_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, ts_pool_, slot * 2u);
        ts_started_ = true;
    }
    if (!f.queries_used.empty() && occ_pool_ != VK_NULL_HANDLE) {
        for (uint32_t q : f.queries_used) vk_.cmd_reset_qp(cmd_, occ_pool_, q, 1);
        f.queries_used.clear();
    }
    bound_rt_ = bound_ds_ = nullptr;
    in_render_pass_ = false;
    rp_rt_ = rp_ds_ = nullptr;
    binds_ = {};
}

void VulkanBackend::Submit(bool wait) {
    EndRenderPass();
    FlushPendingQueryResolves();
    last_vsc_buf_ = VK_NULL_HANDLE;
    last_dc_buf_ = VK_NULL_HANDLE;
    vk_.end_cmd_buf(cmd_);

    uint64_t sig_val = ++fence_value_;
    uint32_t slot = uint32_t(frame_ % kFrames);
    uint64_t wait_val = 0;
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;

    VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tsi.signalSemaphoreValueCount = 1;
    tsi.pSignalSemaphoreValues = &sig_val;

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi};
    if (swap_acquired_) {
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = &wait_val;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail_sems_[slot];
        si.pWaitDstStageMask = &wait_stage;
        swap_acquired_ = false;
    }
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &timeline_sem_;
    vk_.queue_submit(queue_, 1, &si, VK_NULL_HANDLE);

    Frame& f = CurrentFrame();
    f.fence = sig_val;
    if (wait) {
        WaitTimeline(sig_val);
        vk_.reset_cmd_pool(dev_, f.cmd_pool, 0);
        vk_.reset_desc_pool(dev_, f.desc_pool, 0);
        for (VkDescriptorPool ep : f.extra_desc_pools) vk_.reset_desc_pool(dev_, ep, 0);
        f.desc_cache.clear();
        FreeDeferred(f.garbage);
        f.used = 0;
        Begin();
    }
}

void VulkanBackend::SubmitPresent(uint32_t bi) {
    EndRenderPass();
    FlushPendingQueryResolves();
    last_vsc_buf_ = VK_NULL_HANDLE;
    last_dc_buf_ = VK_NULL_HANDLE;
    vk_.end_cmd_buf(cmd_);

    uint64_t sig_val = ++fence_value_;
    uint32_t slot = uint32_t(frame_ % kFrames);

    uint64_t wait_vals[1] = {0};
    uint64_t sig_vals[2] = {0, sig_val};
    VkTimelineSemaphoreSubmitInfo tsi{VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO};
    tsi.signalSemaphoreValueCount = 2;
    tsi.pSignalSemaphoreValues = sig_vals;

    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
    VkSemaphore sig_sems[2] = {render_done_sems_[bi], timeline_sem_};

    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO, &tsi};
    if (swap_acquired_) {
        tsi.waitSemaphoreValueCount = 1;
        tsi.pWaitSemaphoreValues = wait_vals;
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail_sems_[slot];
        si.pWaitDstStageMask = &wait_stage;
        swap_acquired_ = false;
    }
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd_;
    si.signalSemaphoreCount = 2;
    si.pSignalSemaphores = sig_sems;
    vk_.queue_submit(queue_, 1, &si, VK_NULL_HANDLE);

    CurrentFrame().fence = sig_val;
}

void VulkanBackend::ResetFrame() {
    Frame& f = CurrentFrame();
    if (f.fence && GetCompletedValue() < f.fence) {
        auto perf_wait = PerfClock::now();
        WaitTimeline(f.fence);
        g_perf.wait += PerfMs(perf_wait);
    }
    if (f.ts_valid && ts_pool_ != VK_NULL_HANDLE) {
        uint32_t slot = uint32_t(frame_ % kFrames);
        uint64_t ts[2] = {};
        if (vk_.get_query_results(dev_, ts_pool_, slot * 2u, 2, sizeof(ts), ts, sizeof(uint64_t),
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS &&
            ts[1] >= ts[0]) {
            last_gpu_ms_ = double(ts[1] - ts[0]) * double(phys_props_.limits.timestampPeriod) / 1e6;
        }
        f.ts_valid = false;
    }
    vk_.reset_cmd_pool(dev_, f.cmd_pool, 0);
    vk_.reset_desc_pool(dev_, f.desc_pool, 0);
    for (VkDescriptorPool ep : f.extra_desc_pools) vk_.reset_desc_pool(dev_, ep, 0);
    f.desc_cache.clear();
    FreeDeferred(f.garbage);
    f.used = 0;
    Begin();
}

VulkanBackend::Alloc VulkanBackend::Upload(uint64_t size, uint64_t align) {
    align = std::max<uint64_t>(align, 16);
    Frame& f = CurrentFrame();
    g_perf.upload += size;
    uint64_t o = (f.used + align - 1) & ~(align - 1);
    if (o + size <= upload_size_) {
        f.used = o + size;
        return {f.upload_buf, o, f.map + o};
    }
    g_perf.overflow++;
    constexpr uint64_t kOwnAlign = 0x10000;
    uint64_t alloc_sz = (std::max<uint64_t>(size, sizeof(DrawConstants)) + kOwnAlign - 1) & ~(kOwnAlign - 1);
    VkBuffer buf = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    uint8_t* p = nullptr;
    VkBufferUsageFlags usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
                               VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (CreateBuffer(alloc_sz, usage, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT, buf,
                     mem, &p) &&
        p) {
        f.garbage.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, buf, mem, VK_NULL_HANDLE});
        return {buf, 0, p};
    }
    if (size <= upload_size_) {
        Submit(true);
        Frame& f2 = CurrentFrame();
        f2.used = size;
        return {f2.upload_buf, 0, f2.map};
    }
    LOGE("vulkan: upload allocation failed (%llu bytes)", (unsigned long long)size);
    return {};
}

VkRenderPass VulkanBackend::GetRenderPass(VkFormat color_fmt, VkFormat depth_fmt) {
    uint64_t key = (uint64_t(color_fmt) << 32) | uint64_t(depth_fmt);
    auto it = rp_cache_.find(key);
    if (it != rp_cache_.end()) return it->second;

    VkAttachmentDescription atts[2]{};
    uint32_t att_count = 0;
    VkAttachmentReference color_ref{}, depth_ref{};
    bool has_c = (color_fmt != VK_FORMAT_UNDEFINED);
    bool has_d = (depth_fmt != VK_FORMAT_UNDEFINED);

    if (has_c) {
        auto& a = atts[att_count];
        a.format = color_fmt;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
        a.initialLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        a.finalLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        color_ref = {att_count++, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
    }
    if (has_d) {
        auto& a = atts[att_count];
        a.format = depth_fmt;
        a.samples = VK_SAMPLE_COUNT_1_BIT;
        a.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.stencilLoadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
        a.stencilStoreOp = VK_ATTACHMENT_STORE_OP_STORE;
        a.initialLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        a.finalLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        depth_ref = {att_count++, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL};
    }

    VkSubpassDescription sub{};
    sub.pipelineBindPoint = VK_PIPELINE_BIND_POINT_GRAPHICS;
    sub.colorAttachmentCount = has_c ? 1u : 0u;
    sub.pColorAttachments = has_c ? &color_ref : nullptr;
    sub.pDepthStencilAttachment = has_d ? &depth_ref : nullptr;

    // Re-entering a pass with LOAD still needs a memory dependency when the
    // previous pass left the color/depth attachment in exactly the same layout.
    VkSubpassDependency dep{};
    dep.srcSubpass = VK_SUBPASS_EXTERNAL;
    dep.dstSubpass = 0;
    if (has_c) {
        dep.srcStageMask |= VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        dep.srcAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask |= VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    }
    if (has_d) {
        dep.srcStageMask |= VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
        dep.srcAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
        dep.dstAccessMask |= VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
    }
    dep.dstStageMask = dep.srcStageMask;
    dep.dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT;

    VkRenderPassCreateInfo ci{VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO};
    ci.attachmentCount = att_count;
    ci.pAttachments = atts;
    ci.subpassCount = 1;
    ci.pSubpasses = &sub;
    ci.dependencyCount = (has_c || has_d) ? 1u : 0u;
    ci.pDependencies = &dep;
    VkRenderPass rp = VK_NULL_HANDLE;
    vk_.create_rp(dev_, &ci, nullptr, &rp);
    rp_cache_[key] = rp;
    return rp;
}

VkFramebuffer VulkanBackend::GetFramebuffer(VkRenderPass rp, VkImageView color_v, VkImageView depth_v, uint32_t w,
                                            uint32_t h) {
    FbKey k{rp, color_v, depth_v, w, h};
    auto it = fb_cache_.find(k);
    if (it != fb_cache_.end()) return it->second;

    VkImageView atts[2]{};
    uint32_t n = 0;
    if (color_v != VK_NULL_HANDLE) atts[n++] = color_v;
    if (depth_v != VK_NULL_HANDLE) atts[n++] = depth_v;

    VkFramebufferCreateInfo fbi{VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO};
    fbi.renderPass = rp;
    fbi.attachmentCount = n;
    fbi.pAttachments = atts;
    fbi.width = w;
    fbi.height = h;
    fbi.layers = 1;
    VkFramebuffer fb = VK_NULL_HANDLE;
    vk_.create_fb(dev_, &fbi, nullptr, &fb);
    fb_cache_[k] = fb;
    return fb;
}

void VulkanBackend::InvalidateFramebuffersForView(VkImageView v) {
    if (v == VK_NULL_HANDLE) return;
    for (auto it = fb_cache_.begin(); it != fb_cache_.end();) {
        if (it->first.color == v || it->first.depth == v) {
            CurrentFrame().garbage.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, it->second});
            it = fb_cache_.erase(it);
        } else {
            ++it;
        }
    }
}

void VulkanBackend::EnsureRenderPass(Target* rt, Target* ds) {
    if (in_render_pass_ && rp_rt_ == rt && rp_ds_ == ds) return;
    EndRenderPass();
    if (!rt && !ds) return;
    if (rt) TransitionImage(rt->img, rt->layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    if (ds) {
        TransitionImage(ds->img, ds->layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    }
    VkFormat cf = rt ? rt->vk_fmt : VK_FORMAT_UNDEFINED;
    VkFormat df = ds ? ds->vk_fmt : VK_FORMAT_UNDEFINED;
    VkRenderPass rp = GetRenderPass(cf, df);
    uint32_t w = rt ? rt->w : ds->w;
    uint32_t h = rt ? rt->h : ds->h;
    VkFramebuffer fb = GetFramebuffer(rp, rt ? rt->att_view : VK_NULL_HANDLE, ds ? ds->att_view : VK_NULL_HANDLE, w, h);

    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = {{0, 0}, {w, h}};
    vk_.cmd_begin_rp(cmd_, &bi, VK_SUBPASS_CONTENTS_INLINE);
    in_render_pass_ = true;
    rp_rt_ = rt;
    rp_ds_ = ds;
}

void VulkanBackend::EnsureRawRenderPass(VkRenderPass rp, VkFramebuffer fb, uint32_t w, uint32_t h) {
    EndRenderPass();
    VkRenderPassBeginInfo bi{VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO};
    bi.renderPass = rp;
    bi.framebuffer = fb;
    bi.renderArea = {{0, 0}, {w, h}};
    vk_.cmd_begin_rp(cmd_, &bi, VK_SUBPASS_CONTENTS_INLINE);
    in_render_pass_ = true;
    rp_rt_ = nullptr;
    rp_ds_ = nullptr;
}

void VulkanBackend::EndRenderPass() {
    if (!in_render_pass_) return;
    vk_.cmd_end_rp(cmd_);
    in_render_pass_ = false;
    rp_rt_ = rp_ds_ = nullptr;
    binds_ = {};
    FlushPendingQueryResolves();
}

void VulkanBackend::FlushPendingQueryResolves() {
    if (pending_query_resolves_.empty() || occ_pool_ == VK_NULL_HANDLE || occ_rb_ == VK_NULL_HANDLE) return;
    for (uint32_t q : pending_query_resolves_) {
        vk_.cmd_copy_qp_res(cmd_, occ_pool_, q, 1, occ_rb_, VkDeviceSize(q) * sizeof(uint64_t), sizeof(uint64_t),
                            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    }
    pending_query_resolves_.clear();
}

void VulkanBackend::TransitionImage(VkImage img, VkImageLayout& cur, VkImageLayout want, VkImageAspectFlags aspect,
                                    uint32_t mips, uint32_t layers) {
    if (cur == want && want != VK_IMAGE_LAYOUT_GENERAL) return;
    EndRenderPass();
    VkPipelineStageFlags src_stage = 0, dst_stage = 0;
    VkAccessFlags src_acc = 0, dst_acc = 0;
    LayoutStageAccess(cur, src_stage, src_acc);
    LayoutStageAccess(want, dst_stage, dst_acc);

    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_acc;
    b.dstAccessMask = dst_acc;
    b.oldLayout = cur;
    b.newLayout = want;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {aspect, 0, mips, 0, layers};
    vk_.cmd_barrier(cmd_, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &b);
    cur = want;
}

// --- Persistent Disk Caches (cache/vk_shaders.bin & cache/vk_psos_<VID>_<DID>.bin) ---

std::filesystem::path VulkanBackend::PsoCachePath() const {
    char name[64];
    std::snprintf(name, sizeof(name), "vk_psos_%04X_%04X.bin", phys_props_.vendorID, phys_props_.deviceID);
    return cache_dir_ / name;
}

std::filesystem::path VulkanBackend::PsoMetaPath() const {
    char name[64];
    std::snprintf(name, sizeof(name), "vk_pso_meta_%04X_%04X.bin", phys_props_.vendorID, phys_props_.deviceID);
    return cache_dir_ / name;
}

void VulkanBackend::StartSaveThread() {
    std::lock_guard<std::mutex> lock(save_mtx_);
    if (save_thread_.joinable()) return;
    save_stop_ = false;
    save_thread_ = std::thread([this] { SaveWorkerLoop(); });
}

void VulkanBackend::DrainSaveThread() {
    std::unique_lock<std::mutex> lock(save_mtx_);
    save_done_cv_.wait(lock, [this] { return !save_has_pending_ && !save_writing_; });
}

void VulkanBackend::StopSaveThread() {
    {
        std::lock_guard<std::mutex> lock(save_mtx_);
        save_stop_ = true;
    }
    save_cv_.notify_all();
    if (save_thread_.joinable()) save_thread_.join();
}

void VulkanBackend::SaveWorkerLoop() {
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
        if (job.write_shaders) WriteAtomicFilePosix(job.dir / "vk_shaders.bin", job.shaders_bytes);
        if (job.write_pso) WriteAtomicFilePosix(job.pso_path, job.pso_bytes);
        if (job.write_meta) WriteAtomicFilePosix(job.meta_path, job.meta_bytes);
        if (job.write_recipes) WriteAtomicFilePosix(job.dir / "shader_recipes.bin", job.recipes_bytes);
        {
            std::lock_guard<std::mutex> lock(save_mtx_);
            save_writing_ = false;
        }
        save_done_cv_.notify_all();
    }
}

void VulkanBackend::PublishCacheStats() {
    g_cache_enabled_stat.store(cache_enabled_, std::memory_order_relaxed);
    g_cache_shaders_stat.store(uint32_t(shader_cache_entries_.size()), std::memory_order_relaxed);
    g_cache_psos_stat.store(uint32_t(psos_.size() + blit_psos_.size()), std::memory_order_relaxed);
    uint64_t bytes = 0;
    if (cache_enabled_ && !cache_dir_.empty()) {
        std::error_code ec;
        auto ssz = std::filesystem::file_size(cache_dir_ / "vk_shaders.bin", ec);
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

void VulkanBackend::InitCaches() {
    cache_enabled_ = !NoShaderCacheFlag();
    perf::SetShaderCacheEnabled(cache_enabled_);
    cache_dir_ = app::ExeDir() / "cache";

    size_t loaded_shaders = 0;
    std::vector<uint8_t> pso_init_data;
    if (cache_enabled_) {
        if (FILE* sf = std::fopen((cache_dir_ / "vk_shaders.bin").c_str(), "rb")) {
            VkShaderCacheHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, sf) == 1 && std::memcmp(hdr.magic, "VKSC", 4) == 0 &&
                hdr.version == 1 && hdr.abi == 1) {
                while (true) {
                    uint64_t h = 0;
                    uint32_t wc = 0;
                    if (std::fread(&h, sizeof(h), 1, sf) != 1 || std::fread(&wc, sizeof(wc), 1, sf) != 1) break;
                    if (wc == 0 || wc > (4u << 20)) break;
                    std::vector<uint32_t> words(wc);
                    if (std::fread(words.data(), sizeof(uint32_t), wc, sf) != wc) break;
                    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                    smci.codeSize = words.size() * sizeof(uint32_t);
                    smci.pCode = words.data();
                    VkShaderModule mod = VK_NULL_HANDLE;
                    if (vk_.create_shader(dev_, &smci, nullptr, &mod) == VK_SUCCESS) {
                        shader_mods_[h] = mod;
                        disk_blob_pending_.insert(h);
                        shader_cache_entries_.emplace_back(h, std::move(words));
                        loaded_shaders++;
                    }
                }
            }
            std::fclose(sf);
        }

        if (FILE* pf = std::fopen(PsoCachePath().c_str(), "rb")) {
            VkPsoCacheHeader hdr{};
            if (std::fread(&hdr, sizeof(hdr), 1, pf) == 1 && std::memcmp(hdr.magic, "VKPC", 4) == 0 &&
                hdr.version == 1 && hdr.vendor_id == phys_props_.vendorID && hdr.device_id == phys_props_.deviceID &&
                hdr.driver_version == phys_props_.driverVersion &&
                std::memcmp(hdr.uuid, phys_props_.pipelineCacheUUID, VK_UUID_SIZE) == 0 && hdr.blob_size > 0 &&
                hdr.blob_size < (256u << 20)) {
                pso_init_data.resize(hdr.blob_size);
                if (std::fread(pso_init_data.data(), 1, hdr.blob_size, pf) != hdr.blob_size) pso_init_data.clear();
            }
            std::fclose(pf);
        }
    }

    pso_cache_loaded_ = !pso_init_data.empty();
    VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    pcci.initialDataSize = pso_init_data.size();
    pcci.pInitialData = pso_init_data.empty() ? nullptr : pso_init_data.data();
    vk_.create_pipe_cache(dev_, &pcci, nullptr, &pipe_cache_);

    LOGR("vulkan: cache initialized (enabled=%s, shaders_loaded=%zu, pso_blob=%zu B)",
         cache_enabled_ ? "true" : "false", loaded_shaders, pso_init_data.size());
    auto boot_t0 = PerfClock::now();
    g_warmup_active.store(true, std::memory_order_release);
    PrewarmBuiltinPipelines();
    PrewarmCachedPsos();
    LoadAndPrewarmRecipes();
    g_warmup_elapsed_us.fetch_add(uint64_t(PerfMs(boot_t0) * 1000.0), std::memory_order_relaxed);
    g_warmup_active.store(false, std::memory_order_release);
    g_warmup_completed.store(true, std::memory_order_release);
    g_warmup_completed_ms.store(NowMonoMs(), std::memory_order_release);
    if (cache_enabled_ && (shaders_dirty_ || pso_dirty_ || meta_dirty_ || recipes_dirty_)) SaveCaches(false, true);
    PublishCacheStats();
}

void VulkanBackend::SaveCaches(bool sync, bool include_pso_lib) {
    if (!cache_enabled_) return;
    CacheSaveJob job{};
    job.dir = cache_dir_;
    {
        std::lock_guard<std::mutex> lock(cache_lock_);
        bool want_pso = pso_dirty_ && (include_pso_lib || sync);
        if (!shaders_dirty_ && !want_pso && !meta_dirty_ && !recipes_dirty_) {
            if (!sync) return;
        } else {
            cache_dirty_frame_ = presents_;
            if (shaders_dirty_) {
                VkShaderCacheHeader hdr{{'V', 'K', 'S', 'C'}, 1u, 1u, 0u};
                size_t total = sizeof(hdr);
                for (const auto& [h, words] : shader_cache_entries_)
                    total += sizeof(uint64_t) + sizeof(uint32_t) + words.size() * sizeof(uint32_t);
                job.shaders_bytes.resize(total);
                uint8_t* p = job.shaders_bytes.data();
                std::memcpy(p, &hdr, sizeof(hdr));
                p += sizeof(hdr);
                for (const auto& [h, words] : shader_cache_entries_) {
                    uint32_t wc = uint32_t(words.size());
                    size_t wbytes = size_t(wc) * sizeof(uint32_t);
                    std::memcpy(p, &h, sizeof(h));
                    p += sizeof(h);
                    std::memcpy(p, &wc, sizeof(wc));
                    p += sizeof(wc);
                    if (wbytes) {
                        std::memcpy(p, words.data(), wbytes);
                        p += wbytes;
                    }
                }
                job.write_shaders = true;
                shaders_dirty_ = false;
            }
            if (want_pso && pipe_cache_ != VK_NULL_HANDLE) {
                size_t sz = 0;
                if (vk_.get_pipe_cache_data(dev_, pipe_cache_, &sz, nullptr) == VK_SUCCESS && sz > 0 &&
                    sz < (256u << 20)) {
                    job.pso_bytes.resize(sizeof(VkPsoCacheHeader) + sz);
                    if (vk_.get_pipe_cache_data(dev_, pipe_cache_, &sz, job.pso_bytes.data() + sizeof(VkPsoCacheHeader)) ==
                        VK_SUCCESS) {
                        job.pso_bytes.resize(sizeof(VkPsoCacheHeader) + sz);
                        VkPsoCacheHeader hdr{{'V', 'K', 'P', 'C'}, 1u, phys_props_.vendorID, phys_props_.deviceID,
                                             phys_props_.driverVersion, {}, uint32_t(sz), 0u};
                        std::memcpy(hdr.uuid, phys_props_.pipelineCacheUUID, VK_UUID_SIZE);
                        std::memcpy(job.pso_bytes.data(), &hdr, sizeof(hdr));
                        job.pso_path = PsoCachePath();
                        job.write_pso = true;
                    } else {
                        job.pso_bytes.clear();
                    }
                }
                pso_dirty_ = false;
            } else if (want_pso) {
                pso_dirty_ = false;
            }
            if (meta_dirty_) {
                VkPsoMetaHeader hdr{};
                hdr.magic = kVkPsoMetaMagic;
                hdr.version = kVkPsoMetaVersion;
                hdr.sizeof_pso_key = uint32_t(sizeof(PsoKey));
                hdr.vendor_id = phys_props_.vendorID;
                hdr.device_id = phys_props_.deviceID;
                hdr.driver_version = phys_props_.driverVersion;
                std::memcpy(hdr.uuid, phys_props_.pipelineCacheUUID, VK_UUID_SIZE);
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

void VulkanBackend::ResetCaches() {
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
        if (pipe_cache_ != VK_NULL_HANDLE) {
            vk_.destroy_pipe_cache(dev_, pipe_cache_, nullptr);
            pipe_cache_ = VK_NULL_HANDLE;
        }
        if (!cache_dir_.empty()) {
            std::error_code ec;
            std::filesystem::remove(cache_dir_ / "vk_shaders.bin", ec);
            std::filesystem::remove(cache_dir_ / "vk_shaders.bin.tmp", ec);
            std::filesystem::remove(cache_dir_ / "shader_recipes.bin", ec);
            std::filesystem::remove(cache_dir_ / "shader_recipes.bin.tmp", ec);
            for (auto& e : std::filesystem::directory_iterator(cache_dir_, ec)) {
                std::string fn = e.path().filename().string();
                if (fn.rfind("vk_psos_", 0) == 0 || fn.rfind("vk_pso_meta_", 0) == 0)
                    std::filesystem::remove(e.path(), ec);
            }
        }
        VkPipelineCacheCreateInfo pcci{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
        vk_.create_pipe_cache(dev_, &pcci, nullptr, &pipe_cache_);
    }
    PublishCacheStats();
    LOGR("vulkan: shader/PSO disk cache cleared by user");
}

void VulkanBackend::FlushCaches() {
    DrainAsyncPrewarm(true);
    SaveCaches(true, true);
    PublishCacheStats();
}

void VulkanBackend::Flush() {
    Submit(true);
    DeliverReports();
}

// --- Shaders, Pipelines, Samplers, Descriptors ---

VkShaderModule VulkanBackend::Compile(const std::string& src, const char* entry, const char* profile, uint64_t& hash) {
    uint64_t profile_seed = Hash(profile, std::strlen(profile));
    uint64_t entry_seed = Hash(entry, std::strlen(entry), profile_seed);
    hash = Hash(src.data(), src.size(), entry_seed);
    auto it = shader_mods_.find(hash);
    if (it != shader_mods_.end()) {
        if (disk_blob_pending_.erase(hash) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return it->second;
    }
    PerfScope perf_compile{g_perf.compile};
    g_perf.shaders++;
    auto ct0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
    std::vector<uint32_t> spv;
    std::string err;
    bool ok = CompileHlslToSpirv(src, entry, profile, spv, err);
    if (perf::Enabled()) perf::RecordShaderCompile(PerfMs(ct0));
    if (!ok) {
        LOGE("vulkan: %s (%s) compile failed: %s", profile, entry, err.c_str());
        shader_mods_[hash] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    ci.codeSize = spv.size() * sizeof(uint32_t);
    ci.pCode = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vk_.create_shader(dev_, &ci, nullptr, &mod) != VK_SUCCESS) {
        shader_mods_[hash] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    shader_mods_[hash] = mod;
    if (cache_enabled_) {
        std::lock_guard<std::mutex> lock(cache_lock_);
        shader_cache_entries_.emplace_back(hash, std::move(spv));
        shaders_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    return mod;
}

VkPrimitiveTopology VkTopologyOf(uint32_t topo, uint32_t strip) {
    if (topo == uint32_t(Topology::Points)) return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    if (topo == uint32_t(Topology::Lines)) {
        return strip ? VK_PRIMITIVE_TOPOLOGY_LINE_STRIP : VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    }
    return strip ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
}

VkPipeline VulkanBackend::EnsurePipeline(const PsoKey& k, VkShaderModule vs, VkShaderModule ps) {
    uint64_t h = Hash(&k, sizeof(k));
    auto it = psos_.find(h);
    if (it != psos_.end()) return it->second;

    VkPipelineShaderStageCreateInfo stages[3]{};
    uint32_t stage_cnt = 0;
    stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                           VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr};
    bool expanded_points = false;
    if (k.topo == uint32_t(Topology::Points)) {
        uint64_t gh = 0;
        VkShaderModule gs = Compile(k.sprite ? SpriteHlsl() : PointHlsl(), "main", "gs_5_0", gh);
        if (gs != VK_NULL_HANDLE) {
            stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                   VK_SHADER_STAGE_GEOMETRY_BIT, gs, "main", nullptr};
            expanded_points = true;
        }
    }
    stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                           VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main", nullptr};

    VkVertexInputBindingDescription vbinds[16]{};
    for (uint32_t i = 0; i < k.buf_count; ++i) {
        vbinds[i] = {i, k.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
    }
    VkVertexInputAttributeDescription vattrs[16]{};
    uint32_t attr_cnt = 0;
    for (uint32_t r = 0; r < 16; ++r) {
        if (!((k.regs >> r) & 1)) continue;
        uint32_t e = k.elements[r];
        vattrs[attr_cnt++] = {r, (e >> 8) & 0xFF, DxgiToVkFormat(DXGI_FORMAT(e & 0xFF)), e >> 16};
    }

    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    vi.vertexBindingDescriptionCount = k.buf_count;
    vi.pVertexBindingDescriptions = vbinds;
    vi.vertexAttributeDescriptionCount = attr_cnt;
    vi.pVertexAttributeDescriptions = vattrs;

    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VkTopologyOf(k.topo, k.strip);
    ia.primitiveRestartEnable = VK_FALSE;

    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;

    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = (fill_non_solid_ && !expanded_points && k.fill == kFillWireframe) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
    rs.cullMode = (!expanded_points && k.cull) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
    // Negative-height VkViewport preserves exact D3D12 screen winding!
    rs.frontFace = (!expanded_points && k.ccw) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
    rs.depthBiasEnable = (k.zbias != 0 || k.zslope != 0.0f) ? VK_TRUE : VK_FALSE;
    rs.depthBiasConstantFactor = float(k.zbias);
    rs.depthBiasSlopeFactor = k.zslope;
    rs.lineWidth = 1.0f;

    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = k.zen ? VK_TRUE : VK_FALSE;
    ds.depthWriteEnable = k.zwrite ? VK_TRUE : VK_FALSE;
    ds.depthCompareOp = ReversedCmpVk(k.zfunc);
    ds.stencilTestEnable = k.sten ? VK_TRUE : VK_FALSE;
    VkStencilOpState sop{};
    sop.failOp = StencilOpVk(k.sfail);
    sop.passOp = StencilOpVk(k.spass);
    sop.depthFailOp = StencilOpVk(k.szfail);
    sop.compareOp = CmpVk(k.sfunc);
    sop.compareMask = k.smask;
    sop.writeMask = k.swmask;
    ds.front = ds.back = sop;

    VkPipelineColorBlendAttachmentState ba{};
    ba.blendEnable = k.blend ? VK_TRUE : VK_FALSE;
    ba.srcColorBlendFactor = BlendFactor(k.src, false);
    ba.dstColorBlendFactor = BlendFactor(k.dst, false);
    ba.colorBlendOp = BlendOpVk(k.op);
    ba.srcAlphaBlendFactor = BlendFactor(k.src, true);
    ba.dstAlphaBlendFactor = BlendFactor(k.dst, true);
    ba.alphaBlendOp = BlendOpVk(k.op);
    ba.colorWriteMask = k.wmask & 0xF;

    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = k.has_rt ? 1u : 0u;
    cb.pAttachments = k.has_rt ? &ba : nullptr;

    VkDynamicState dyn_states[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                    VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 4;
    dyn.pDynamicStates = dyn_states;

    VkRenderPass rp = GetRenderPass(k.has_rt ? VkFormat(k.rtfmt) : VK_FORMAT_UNDEFINED,
                                    k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);

    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = stage_cnt;
    gi.pStages = stages;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    gi.layout = gfx_layout_;
    gi.renderPass = rp;
    gi.subpass = 0;

    VkPipeline pipe = VK_NULL_HANDLE;
    g_perf.psos++;
    auto pt0 = perf::Enabled() ? PerfClock::now() : PerfClock::time_point{};
    VkResult r = vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe);
    if (r != VK_SUCCESS) {
        if (perf::Enabled()) perf::RecordPsoCreate(PerfMs(pt0));
        LOGE("vulkan: graphics pipeline creation failed (%d)", int(r));
    } else if (cache_enabled_) {
        bool is_new = false;
        {
            std::lock_guard<std::mutex> lock(cache_lock_);
            is_new = known_pso_keys_.insert(h).second;
            if (is_new) {
                pso_meta_entries_.push_back(k);
                pso_dirty_ = true;
                meta_dirty_ = true;
                cache_dirty_frame_ = presents_;
            }
        }
        if (perf::Enabled()) {
            if (is_new) perf::RecordPsoCreate(PerfMs(pt0));
            else perf::RecordPsoCacheHit();
        }
    } else if (perf::Enabled()) {
        perf::RecordPsoCreate(PerfMs(pt0));
    }
    psos_[h] = pipe;
    return pipe;
}

void VulkanBackend::PrewarmBuiltinPipelines() {
    VkFormat fmts[3] = {swap_fmt_, VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM};
    for (VkFormat fmt : fmts) {
        if (fmt == VK_FORMAT_UNDEFINED) continue;
        EnsureBlitPipeline(fmt, false);
        EnsureBlitPipeline(fmt, true);
        static constexpr uint8_t kClearMasks[] = {0x7, 0x8, 0x1, 0x2, 0x4};
        for (uint8_t m : kClearMasks) EnsureClearPipeline(fmt, m);
    }
    EnsureDepthCopyPipeline();
    uint64_t gh = 0;
    Compile(PointHlsl(), "main", "gs_5_0", gh);
    Compile(SpriteHlsl(), "main", "gs_5_0", gh);
}

size_t VulkanBackend::CompileBatchParallel(const std::vector<ShaderPrewarmItem>& batch) {
    if (batch.empty()) return 0;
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
        auto bit = shader_mods_.find(bhash);
        if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE) {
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
        auto bit = shader_mods_.find(bhash);
        if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE) {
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

    // Ensure glslang is initialized once before worker threads run
    {
        std::vector<uint32_t> dummy_spv;
        std::string dummy_err;
        static bool glslang_ready = false;
        if (!glslang_ready) {
            glslang_ready = true;
            CompileHlslToSpirv("float4 main() : SV_Target { return 0; }", "main", "ps_5_0", dummy_spv, dummy_err);
        }
    }

    g_warmup_total.fetch_add(uint32_t(work.size()), std::memory_order_relaxed);
    std::vector<std::vector<uint32_t>> out_spv(work.size());
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(work.size())});

    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= work.size()) break;
            const WorkItem& w = work[idx];
            const char* profile = w.is_pixel ? "ps_5_0" : "vs_5_0";
            std::vector<uint32_t> spv;
            std::string err;
            if (CompileHlslToSpirv(*w.hlsl, "main", profile, spv, err) && !spv.empty()) {
                out_spv[idx] = std::move(spv);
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
        if (out_spv[i].empty()) continue;
        const WorkItem& w = work[i];
        VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        ci.codeSize = out_spv[i].size() * sizeof(uint32_t);
        ci.pCode = out_spv[i].data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vk_.create_shader(dev_, &ci, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) continue;
        shader_mods_[w.blob_hash] = mod;
        shader_src_[w.src_key] = w.blob_hash;
        ++compiled;
        if (cache_enabled_) {
            std::lock_guard<std::mutex> lock(cache_lock_);
            shader_cache_entries_.emplace_back(w.blob_hash, std::move(out_spv[i]));
            shaders_dirty_ = true;
            if (known_src_keys_.insert(w.src_key).second) {
                src_meta_entries_.push_back(SrcMetaEntry{w.src_key, w.blob_hash});
                meta_dirty_ = true;
            }
            cache_dirty_frame_ = presents_;
        }
    }
    for (const auto& [skey, bhash] : already_cached_links) {
        auto bit = shader_mods_.find(bhash);
        if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE && !shader_src_.count(skey)) {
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

void VulkanBackend::LoadAndPrewarmRecipes() {
    constexpr uint64_t kSalt = 0x9E3779B97F4A7C15ull;
    std::vector<ShaderPrewarmItem> batch;

    if (cache_enabled_ && !cache_dir_.empty()) {
        std::filesystem::path rpath = cache_dir_ / "shader_recipes.bin";
        std::error_code ec;
        auto fsize = std::filesystem::file_size(rpath, ec);
        if (!ec && fsize >= sizeof(RecipeCacheHeader)) {
            if (FILE* f = std::fopen(rpath.c_str(), "rb")) {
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
                    if (rh.fixed_vs_count &&
                        std::fread(fv.data(), sizeof(FixedVsRecipe), rh.fixed_vs_count, f) != rh.fixed_vs_count)
                        ok = false;
                    if (ok && rh.pixel_ps_count &&
                        std::fread(pp.data(), sizeof(PixelRecipe), rh.pixel_ps_count, f) != rh.pixel_ps_count)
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
            LOGR("vulkan: pre-compiled %zu fixed/recipe shaders at startup in %.1f ms", n, PerfMs(t0));
        }
    }
}

size_t VulkanBackend::BuildDeferredPsos() {
    if (deferred_pso_keys_.empty()) return 0;
    std::vector<PsoKey> remaining;
    uint64_t gh = 0;
    VkShaderModule point_gs = Compile(PointHlsl(), "main", "gs_5_0", gh);
    VkShaderModule sprite_gs = Compile(SpriteHlsl(), "main", "gs_5_0", gh);
    struct DeferredItem {
        uint64_t hash = 0;
        PsoKey k{};
        VkShaderModule vs = VK_NULL_HANDLE;
        VkShaderModule ps = VK_NULL_HANDLE;
        VkShaderModule gs = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
    };
    std::vector<DeferredItem> ready;
    for (const auto& k : deferred_pso_keys_) {
        uint64_t h = Hash(&k, sizeof(k));
        if (psos_.count(h)) continue;
        auto vit = shader_mods_.find(k.vs);
        auto pit = shader_mods_.find(k.ps);
        if (vit == shader_mods_.end() || vit->second == VK_NULL_HANDLE || pit == shader_mods_.end() ||
            pit->second == VK_NULL_HANDLE) {
            remaining.push_back(k);
            continue;
        }
        VkShaderModule gs =
            (k.topo == uint32_t(Topology::Points)) ? (k.sprite ? sprite_gs : point_gs) : VK_NULL_HANDLE;
        VkRenderPass rp = GetRenderPass(k.has_rt ? VkFormat(k.rtfmt) : VK_FORMAT_UNDEFINED,
                                        k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);
        if (rp == VK_NULL_HANDLE) continue;
        ready.push_back(DeferredItem{h, k, vit->second, pit->second, gs, rp});
    }
    deferred_pso_keys_ = std::move(remaining);
    if (ready.empty()) return 0;

    std::vector<VkPipeline> out_pipes(ready.size(), VK_NULL_HANDLE);
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(ready.size())});
    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= ready.size()) break;
            const auto& it = ready[idx];
            const PsoKey& k = it.k;
            VkPipelineShaderStageCreateInfo stages[3]{};
            uint32_t stage_cnt = 0;
            stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                   VK_SHADER_STAGE_VERTEX_BIT, it.vs, "main", nullptr};
            bool expanded_points = false;
            if (k.topo == uint32_t(Topology::Points) && it.gs != VK_NULL_HANDLE) {
                stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                       VK_SHADER_STAGE_GEOMETRY_BIT, it.gs, "main", nullptr};
                expanded_points = true;
            }
            stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                   VK_SHADER_STAGE_FRAGMENT_BIT, it.ps, "main", nullptr};
            VkVertexInputBindingDescription vbinds[16]{};
            for (uint32_t i = 0; i < k.buf_count && i < 16; ++i)
                vbinds[i] = {i, k.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription vattrs[16]{};
            uint32_t attr_cnt = 0;
            for (uint32_t r = 0; r < 16; ++r) {
                if (!((k.regs >> r) & 1)) continue;
                uint32_t e = k.elements[r];
                vattrs[attr_cnt++] = {r, (e >> 8) & 0xFF, DxgiToVkFormat(DXGI_FORMAT(e & 0xFF)), e >> 16};
            }
            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi.vertexBindingDescriptionCount = std::min<uint32_t>(k.buf_count, 16u);
            vi.pVertexBindingDescriptions = vbinds;
            vi.vertexAttributeDescriptionCount = attr_cnt;
            vi.pVertexAttributeDescriptions = vattrs;
            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VkTopologyOf(k.topo, k.strip);
            VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp.viewportCount = 1;
            vp.scissorCount = 1;
            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = (fill_non_solid_ && !expanded_points && k.fill == kFillWireframe) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
            rs.cullMode = (!expanded_points && k.cull) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
            rs.frontFace = (!expanded_points && k.ccw) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
            rs.depthBiasEnable = (k.zbias != 0 || k.zslope != 0.0f) ? VK_TRUE : VK_FALSE;
            rs.depthBiasConstantFactor = float(k.zbias);
            rs.depthBiasSlopeFactor = k.zslope;
            rs.lineWidth = 1.0f;
            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = k.zen ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = k.zwrite ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = ReversedCmpVk(k.zfunc);
            ds.stencilTestEnable = k.sten ? VK_TRUE : VK_FALSE;
            VkStencilOpState sop{};
            sop.failOp = StencilOpVk(k.sfail);
            sop.passOp = StencilOpVk(k.spass);
            sop.depthFailOp = StencilOpVk(k.szfail);
            sop.compareOp = CmpVk(k.sfunc);
            sop.compareMask = k.smask;
            sop.writeMask = k.swmask;
            ds.front = ds.back = sop;
            VkPipelineColorBlendAttachmentState ba{};
            ba.blendEnable = k.blend ? VK_TRUE : VK_FALSE;
            ba.srcColorBlendFactor = BlendFactor(k.src, false);
            ba.dstColorBlendFactor = BlendFactor(k.dst, false);
            ba.colorBlendOp = BlendOpVk(k.op);
            ba.srcAlphaBlendFactor = BlendFactor(k.src, true);
            ba.dstAlphaBlendFactor = BlendFactor(k.dst, true);
            ba.alphaBlendOp = BlendOpVk(k.op);
            ba.colorWriteMask = k.wmask & 0xF;
            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = k.has_rt ? 1u : 0u;
            cb.pAttachments = k.has_rt ? &ba : nullptr;
            VkDynamicState dyn_states[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                            VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
            VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn.dynamicStateCount = 4;
            dyn.pDynamicStates = dyn_states;
            VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gi.stageCount = stage_cnt;
            gi.pStages = stages;
            gi.pVertexInputState = &vi;
            gi.pInputAssemblyState = &ia;
            gi.pViewportState = &vp;
            gi.pRasterizationState = &rs;
            gi.pMultisampleState = &ms;
            gi.pDepthStencilState = &ds;
            gi.pColorBlendState = &cb;
            gi.pDynamicState = &dyn;
            gi.layout = gfx_layout_;
            gi.renderPass = it.rp;
            gi.subpass = 0;
            VkPipeline pipe = VK_NULL_HANDLE;
            if (vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe) == VK_SUCCESS) {
                out_pipes[idx] = pipe;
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
        if (out_pipes[i] == VK_NULL_HANDLE) continue;
        psos_[ready[i].hash] = out_pipes[i];
        if (known_pso_keys_.insert(ready[i].hash).second) pso_meta_entries_.push_back(ready[i].k);
        pso_dirty_ = true;
        ++deferred_built;
    }
    return deferred_built;
}

void VulkanBackend::DrainAsyncPrewarm(bool wait) {
    if (!async_pw_running_.load(std::memory_order_acquire)) return;
    if (wait && async_pw_thread_.joinable()) async_pw_thread_.join();

    auto ingest = [&](std::vector<AsyncReadyShader>& list) {
        for (auto& r : list) {
            if (r.spv.empty()) continue;
            bool new_mod = !shader_mods_.count(r.blob_hash) || shader_mods_[r.blob_hash] == VK_NULL_HANDLE;
            if (new_mod) {
                VkShaderModuleCreateInfo ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
                ci.codeSize = r.spv.size() * sizeof(uint32_t);
                ci.pCode = r.spv.data();
                VkShaderModule mod = VK_NULL_HANDLE;
                if (vk_.create_shader(dev_, &ci, nullptr, &mod) != VK_SUCCESS || mod == VK_NULL_HANDLE) continue;
                shader_mods_[r.blob_hash] = mod;
                ++async_pw_compiled_;
                g_warmup_compiled_new.fetch_add(1u, std::memory_order_relaxed);
            }
            shader_src_[r.src_key] = r.blob_hash;
            if (cache_enabled_) {
                std::lock_guard<std::mutex> lock(cache_lock_);
                if (new_mod) {
                    shader_cache_entries_.emplace_back(r.blob_hash, std::move(r.spv));
                    shaders_dirty_ = true;
                }
                if (known_src_keys_.insert(r.src_key).second) {
                    src_meta_entries_.push_back(SrcMetaEntry{r.src_key, r.blob_hash});
                    meta_dirty_ = true;
                }
                cache_dirty_frame_ = presents_;
            }
        }
    };

    std::vector<AsyncReadyShader> ready;
    {
        std::lock_guard<std::mutex> lock(async_pw_mtx_);
        ready.swap(async_pw_ready_);
    }
    ingest(ready);

    if (wait || async_pw_done_flag_.load(std::memory_order_acquire)) {
        if (async_pw_thread_.joinable()) async_pw_thread_.join();
        std::vector<AsyncReadyShader> tail;
        {
            std::lock_guard<std::mutex> lock(async_pw_mtx_);
            tail.swap(async_pw_ready_);
        }
        ingest(tail);
        for (const auto& [skey, bhash] : async_pw_links_) {
            auto bit = shader_mods_.find(bhash);
            if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE && !shader_src_.count(skey)) {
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
            LOGR("vulkan: guest shader prewarm done in %.1f ms (async, vs_in=%zu, ps_in=%zu, compiled_new=%zu, deferred_psos=%zu, total_shaders=%zu)",
                 ms, async_pw_vs_in_, async_pw_ps_in_, async_pw_compiled_, deferred_built,
                 shader_cache_entries_.size());
            SaveCaches(false, !frame_camera_.is_3d_gameplay);
        }
        PublishCacheStats();
    }
}

void VulkanBackend::StopAsyncPrewarm() {
    if (!async_pw_running_.load(std::memory_order_acquire) && !async_pw_thread_.joinable()) return;
    async_pw_stop_.store(true, std::memory_order_release);
    DrainAsyncPrewarm(true);
    async_pw_stop_.store(false, std::memory_order_release);
}

void VulkanBackend::PrewarmGuestShaders(const std::vector<VertexShader>& vs_list,
                                        const std::vector<PixelShader>& ps_list) {
    if (vs_list.empty() && ps_list.empty()) return;
    if (async_pw_running_.load(std::memory_order_acquire)) DrainAsyncPrewarm(true);
    constexpr uint64_t kSalt = 0x9E3779B97F4A7C15ull;
    auto t0 = PerfClock::now();
    auto batch = BuildGuestShaderPrewarmBatch(vs_list, ps_list, kSalt);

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
        auto bit = shader_mods_.find(bhash);
        if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE) {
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
        {
            std::vector<uint32_t> dummy_spv;
            std::string dummy_err;
            CompileHlslToSpirv("float4 main() : SV_Target { return 0; }", "main", "ps_5_0", dummy_spv, dummy_err);
        }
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
                    std::vector<uint32_t> spv;
                    std::string err;
                    if (CompileHlslToSpirv(w.hlsl, "main", profile, spv, err) && !spv.empty()) {
                        std::lock_guard<std::mutex> lock(async_pw_mtx_);
                        async_pw_ready_.push_back(AsyncReadyShader{w.src_key, w.blob_hash, std::move(spv)});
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
        sync_batch.reserve(work.size());
        for (auto& w : work) sync_batch.push_back(ShaderPrewarmItem{w.src_key, w.is_pixel, std::move(w.hlsl)});
        compiled = CompileBatchParallel(sync_batch);
        for (const auto& [skey, bhash] : secondary_links) {
            auto bit = shader_mods_.find(bhash);
            if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE && !shader_src_.count(skey)) {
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
        LOGR("vulkan: guest shader prewarm done in %.1f ms (vs_in=%zu, ps_in=%zu, compiled_new=%zu, deferred_psos=%zu, total_shaders=%zu)",
             ms, vs_list.size(), ps_list.size(), compiled, deferred_built, shader_cache_entries_.size());
        SaveCaches(false, presents_ == 0 || !frame_camera_.is_3d_gameplay);
    }
    PublishCacheStats();
}

void VulkanBackend::PrewarmCachedPsos() {
    if (!cache_enabled_ || cache_dir_.empty()) return;
    std::filesystem::path meta_path = PsoMetaPath();
    std::error_code ec;
    auto fsize = std::filesystem::file_size(meta_path, ec);
    if (ec || fsize < sizeof(VkPsoMetaHeader)) return;
    FILE* f = std::fopen(meta_path.c_str(), "rb");
    if (!f) return;
    VkPsoMetaHeader hdr{};
    // Note: PsoKey & SrcMetaEntry are driver-version/UUID independent, so we keep prewarming PSOs across Mesa/driver updates!
    bool ok = std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.magic == kVkPsoMetaMagic &&
              hdr.version == kVkPsoMetaVersion && hdr.sizeof_pso_key == sizeof(PsoKey) &&
              hdr.src_count <= 65536u && hdr.pso_count <= 65536u;
    uint64_t expect = uint64_t(sizeof(VkPsoMetaHeader)) + uint64_t(hdr.src_count) * sizeof(SrcMetaEntry) +
                      uint64_t(hdr.pso_count) * sizeof(PsoKey);
    if (!ok || expect != fsize) {
        std::fclose(f);
        return;
    }
    std::vector<SrcMetaEntry> src_loaded(hdr.src_count);
    std::vector<PsoKey> pso_loaded(hdr.pso_count);
    if (hdr.src_count && std::fread(src_loaded.data(), sizeof(SrcMetaEntry), hdr.src_count, f) != hdr.src_count)
        ok = false;
    if (ok && hdr.pso_count && std::fread(pso_loaded.data(), sizeof(PsoKey), hdr.pso_count, f) != hdr.pso_count)
        ok = false;
    std::fclose(f);
    if (!ok) return;

    auto t0 = PerfClock::now();
    size_t restored_src = 0;
    for (const auto& e : src_loaded) {
        auto bit = shader_mods_.find(e.blob_hash);
        if (bit != shader_mods_.end() && bit->second != VK_NULL_HANDLE) {
            shader_src_[e.src_key] = e.blob_hash;
            if (known_src_keys_.insert(e.src_key).second) src_meta_entries_.push_back(e);
            restored_src++;
        }
    }

    // Single-threaded prep: pre-compile point/sprite GS and pre-create all VkRenderPasses before worker spawn
    bool need_point_gs = false, need_sprite_gs = false;
    for (const auto& k : pso_loaded) {
        if (k.topo == uint32_t(Topology::Points)) {
            if (k.sprite) need_sprite_gs = true;
            else need_point_gs = true;
        }
    }
    VkShaderModule point_gs = VK_NULL_HANDLE;
    VkShaderModule sprite_gs = VK_NULL_HANDLE;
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
        VkShaderModule vs = VK_NULL_HANDLE;
        VkShaderModule ps = VK_NULL_HANDLE;
        VkShaderModule gs = VK_NULL_HANDLE;
        VkRenderPass rp = VK_NULL_HANDLE;
    };
    std::vector<PrepItem> items;
    items.reserve(pso_loaded.size());
    std::unordered_set<uint64_t> seen_hashes;
    for (const auto& k : pso_loaded) {
        uint64_t h = Hash(&k, sizeof(k));
        if (psos_.count(h) || !seen_hashes.insert(h).second) continue;
        auto vit = shader_mods_.find(k.vs);
        auto pit = shader_mods_.find(k.ps);
        if (vit == shader_mods_.end() || vit->second == VK_NULL_HANDLE || pit == shader_mods_.end() ||
            pit->second == VK_NULL_HANDLE) {
            deferred_pso_keys_.push_back(k);
            continue;
        }
        VkShaderModule gs = VK_NULL_HANDLE;
        if (k.topo == uint32_t(Topology::Points)) {
            gs = k.sprite ? sprite_gs : point_gs;
        }
        VkRenderPass rp = GetRenderPass(k.has_rt ? VkFormat(k.rtfmt) : VK_FORMAT_UNDEFINED,
                                        k.has_ds ? depth_fmt_ : VK_FORMAT_UNDEFINED);
        if (rp == VK_NULL_HANDLE) continue;
        items.push_back(PrepItem{h, k, vit->second, pit->second, gs, rp});
    }
    if (items.empty()) {
        LOGR("vulkan: metadata restored (%zu src mappings, 0 PSOs to prewarm)", restored_src);
        return;
    }

    std::vector<VkPipeline> results(items.size(), VK_NULL_HANDLE);
    std::atomic<size_t> cursor{0};
    uint32_t max_jobs = std::max<uint32_t>(1u, app::RecommendedCompileJobs());
    uint32_t n_threads = std::min<uint32_t>({12u, max_jobs, uint32_t(items.size())});
    auto worker = [&] {
        for (;;) {
            size_t idx = cursor.fetch_add(1, std::memory_order_relaxed);
            if (idx >= items.size()) break;
            const PrepItem& it = items[idx];
            const PsoKey& k = it.k;

            VkPipelineShaderStageCreateInfo stages[3]{};
            uint32_t stage_cnt = 0;
            stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                   VK_SHADER_STAGE_VERTEX_BIT, it.vs, "main", nullptr};
            bool expanded_points = false;
            if (k.topo == uint32_t(Topology::Points) && it.gs != VK_NULL_HANDLE) {
                stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                       VK_SHADER_STAGE_GEOMETRY_BIT, it.gs, "main", nullptr};
                expanded_points = true;
            }
            stages[stage_cnt++] = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
                                   VK_SHADER_STAGE_FRAGMENT_BIT, it.ps, "main", nullptr};

            VkVertexInputBindingDescription vbinds[16]{};
            for (uint32_t i = 0; i < k.buf_count && i < 16; ++i) {
                vbinds[i] = {i, k.strides[i], VK_VERTEX_INPUT_RATE_VERTEX};
            }
            VkVertexInputAttributeDescription vattrs[16]{};
            uint32_t attr_cnt = 0;
            for (uint32_t r = 0; r < 16; ++r) {
                if (!((k.regs >> r) & 1)) continue;
                uint32_t e = k.elements[r];
                vattrs[attr_cnt++] = {r, (e >> 8) & 0xFF, DxgiToVkFormat(DXGI_FORMAT(e & 0xFF)), e >> 16};
            }

            VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
            vi.vertexBindingDescriptionCount = std::min<uint32_t>(k.buf_count, 16u);
            vi.pVertexBindingDescriptions = vbinds;
            vi.vertexAttributeDescriptionCount = attr_cnt;
            vi.pVertexAttributeDescriptions = vattrs;

            VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
            ia.topology = VkTopologyOf(k.topo, k.strip);
            ia.primitiveRestartEnable = VK_FALSE;

            VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
            vp.viewportCount = 1;
            vp.scissorCount = 1;

            VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.polygonMode = (fill_non_solid_ && !expanded_points && k.fill == kFillWireframe) ? VK_POLYGON_MODE_LINE : VK_POLYGON_MODE_FILL;
            rs.cullMode = (!expanded_points && k.cull) ? VK_CULL_MODE_BACK_BIT : VK_CULL_MODE_NONE;
            rs.frontFace = (!expanded_points && k.ccw) ? VK_FRONT_FACE_COUNTER_CLOCKWISE : VK_FRONT_FACE_CLOCKWISE;
            rs.depthBiasEnable = (k.zbias != 0 || k.zslope != 0.0f) ? VK_TRUE : VK_FALSE;
            rs.depthBiasConstantFactor = float(k.zbias);
            rs.depthBiasSlopeFactor = k.zslope;
            rs.lineWidth = 1.0f;

            VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
            ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

            VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            ds.depthTestEnable = k.zen ? VK_TRUE : VK_FALSE;
            ds.depthWriteEnable = k.zwrite ? VK_TRUE : VK_FALSE;
            ds.depthCompareOp = ReversedCmpVk(k.zfunc);
            ds.stencilTestEnable = k.sten ? VK_TRUE : VK_FALSE;
            VkStencilOpState sop{};
            sop.failOp = StencilOpVk(k.sfail);
            sop.passOp = StencilOpVk(k.spass);
            sop.depthFailOp = StencilOpVk(k.szfail);
            sop.compareOp = CmpVk(k.sfunc);
            sop.compareMask = k.smask;
            sop.writeMask = k.swmask;
            ds.front = ds.back = sop;

            VkPipelineColorBlendAttachmentState ba{};
            ba.blendEnable = k.blend ? VK_TRUE : VK_FALSE;
            ba.srcColorBlendFactor = BlendFactor(k.src, false);
            ba.dstColorBlendFactor = BlendFactor(k.dst, false);
            ba.colorBlendOp = BlendOpVk(k.op);
            ba.srcAlphaBlendFactor = BlendFactor(k.src, true);
            ba.dstAlphaBlendFactor = BlendFactor(k.dst, true);
            ba.alphaBlendOp = BlendOpVk(k.op);
            ba.colorWriteMask = k.wmask & 0xF;

            VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
            cb.attachmentCount = k.has_rt ? 1u : 0u;
            cb.pAttachments = k.has_rt ? &ba : nullptr;

            VkDynamicState dyn_states[4] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                            VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_STENCIL_REFERENCE};
            VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
            dyn.dynamicStateCount = 4;
            dyn.pDynamicStates = dyn_states;

            VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
            gi.stageCount = stage_cnt;
            gi.pStages = stages;
            gi.pVertexInputState = &vi;
            gi.pInputAssemblyState = &ia;
            gi.pViewportState = &vp;
            gi.pRasterizationState = &rs;
            gi.pMultisampleState = &ms;
            gi.pDepthStencilState = &ds;
            gi.pColorBlendState = &cb;
            gi.pDynamicState = &dyn;
            gi.layout = gfx_layout_;
            gi.renderPass = it.rp;
            gi.subpass = 0;

            VkPipeline pipe = VK_NULL_HANDLE;
            if (vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe) == VK_SUCCESS) {
                results[idx] = pipe;
            }
        }
    };
    std::vector<std::thread> pool;
    pool.reserve(n_threads > 1 ? n_threads - 1 : 0);
    for (uint32_t t = 1; t < n_threads; ++t) pool.emplace_back(worker);
    worker();
    for (auto& th : pool) th.join();

    size_t built = 0;
    for (size_t i = 0; i < items.size(); ++i) {
        if (results[i] == VK_NULL_HANDLE) continue;
        psos_[items[i].hash] = results[i];
        if (known_pso_keys_.insert(items[i].hash).second) pso_meta_entries_.push_back(items[i].k);
        if (perf::Enabled()) perf::RecordPsoCacheHit();
        built++;
    }
    if (built > 0 && !pso_cache_loaded_) {
        pso_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    LOGR("vulkan: startup prewarm done in %.1f ms (src=%zu, psos=%zu/%zu, threads=%u)", PerfMs(t0), restored_src, built,
         items.size(), n_threads);
}

VkPipeline VulkanBackend::EnsureBlitPipeline(VkFormat rtv, bool over) {
    uint64_t key = (uint64_t(rtv) << 2) | (over ? 1u : 0u);
    auto it = blit_psos_.find(key);
    if (it != blit_psos_.end()) return it->second;

    uint64_t hv = 0, hp = 0;
    VkShaderModule vs = Compile(kBlitHlsl, "vs", "vs_5_0", hv);
    VkShaderModule ps = Compile(kBlitHlsl, "psmain", "ps_5_0", hp);
    if (vs == VK_NULL_HANDLE || ps == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main", nullptr},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask = 0xF;
    if (over) {
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    gi.layout = gfx_layout_;
    gi.renderPass = GetRenderPass(rtv, VK_FORMAT_UNDEFINED);

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe) == VK_SUCCESS) {
        pso_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    blit_psos_[key] = pipe;
    return pipe;
}

VkPipeline VulkanBackend::EnsureClearPipeline(VkFormat rtv, uint8_t mask) {
    uint64_t key = 0x4000000000000000ull | (uint64_t(rtv) << 8) | mask;
    auto it = blit_psos_.find(key);
    if (it != blit_psos_.end()) return it->second;

    uint64_t hv = 0, hp = 0;
    VkShaderModule vs = Compile(kClearHlsl, "vs", "vs_5_0", hv);
    VkShaderModule ps = Compile(kClearHlsl, "psmain", "ps_5_0", hp);
    if (vs == VK_NULL_HANDLE || ps == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main", nullptr},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState ba{};
    ba.colorWriteMask = mask & 0xF;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    cb.attachmentCount = 1;
    cb.pAttachments = &ba;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    gi.layout = gfx_layout_;
    gi.renderPass = GetRenderPass(rtv, VK_FORMAT_UNDEFINED);

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe) == VK_SUCCESS) {
        pso_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    blit_psos_[key] = pipe;
    return pipe;
}

VkPipeline VulkanBackend::EnsureDepthCopyPipeline() {
    constexpr uint64_t kDepthCopyKey = ~0ull;
    auto it = blit_psos_.find(kDepthCopyKey);
    if (it != blit_psos_.end()) return it->second;

    uint64_t hv = 0, hp = 0;
    VkShaderModule vs = Compile(kDepthHlsl, "vs", "vs_5_0", hv);
    VkShaderModule ps = Compile(kDepthHlsl, "psmain", "ps_5_0", hp);
    if (vs == VK_NULL_HANDLE || ps == VK_NULL_HANDLE) return VK_NULL_HANDLE;

    VkPipelineShaderStageCreateInfo stages[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT, vs, "main", nullptr},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main", nullptr},
    };
    VkPipelineVertexInputStateCreateInfo vi{VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia{VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineDepthStencilStateCreateInfo ds{VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    ds.depthTestEnable = VK_TRUE;
    ds.depthWriteEnable = VK_TRUE;
    ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    VkPipelineColorBlendStateCreateInfo cb{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gi{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
    gi.stageCount = 2;
    gi.pStages = stages;
    gi.pVertexInputState = &vi;
    gi.pInputAssemblyState = &ia;
    gi.pViewportState = &vp;
    gi.pRasterizationState = &rs;
    gi.pMultisampleState = &ms;
    gi.pDepthStencilState = &ds;
    gi.pColorBlendState = &cb;
    gi.pDynamicState = &dyn;
    gi.layout = gfx_layout_;
    gi.renderPass = GetRenderPass(VK_FORMAT_UNDEFINED, depth_fmt_);

    VkPipeline pipe = VK_NULL_HANDLE;
    if (vk_.create_gfx_pipes(dev_, pipe_cache_, 1, &gi, nullptr, &pipe) == VK_SUCCESS) {
        pso_dirty_ = true;
        cache_dirty_frame_ = presents_;
    }
    blit_psos_[kDepthCopyKey] = pipe;
    return pipe;
}

VkSampler VulkanBackend::GetOrCreateSampler(const VkSamplerCreateInfo& ci, const float border_rgba[4],
                                            bool custom_border) {
    struct KeyData {
        VkFilter mag, min;
        VkSamplerMipmapMode mip;
        VkSamplerAddressMode u, v, w;
        float lod_bias, max_aniso, min_lod, max_lod;
        VkBool32 aniso, cmp;
        VkCompareOp cmp_op;
        VkBorderColor border;
        float rgba[4];
        uint32_t custom;
    } kd;
    std::memset(&kd, 0, sizeof(kd));
    kd.mag = ci.magFilter;
    kd.min = ci.minFilter;
    kd.mip = ci.mipmapMode;
    kd.u = ci.addressModeU;
    kd.v = ci.addressModeV;
    kd.w = ci.addressModeW;
    kd.lod_bias = ci.mipLodBias;
    kd.max_aniso = ci.maxAnisotropy;
    kd.min_lod = ci.minLod;
    kd.max_lod = ci.maxLod;
    kd.aniso = ci.anisotropyEnable;
    kd.cmp = ci.compareEnable;
    kd.cmp_op = ci.compareOp;
    kd.border = ci.borderColor;
    kd.custom = custom_border ? 1u : 0u;
    if (custom_border && border_rgba) std::memcpy(kd.rgba, border_rgba, 16);
    uint64_t key = Hash(&kd, sizeof(kd));
    auto it = samplers_.find(key);
    if (it != samplers_.end()) return it->second;

    VkSamplerCreateInfo local = ci;
    VkSamplerCustomBorderColorCreateInfoEXT cbci{VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
    if (custom_border && has_custom_border_ && border_rgba) {
        local.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        std::memcpy(cbci.customBorderColor.float32, border_rgba, 16);
        cbci.format = VK_FORMAT_UNDEFINED;
        local.pNext = &cbci;
    }
    VkSampler smp = VK_NULL_HANDLE;
    vk_.create_sampler(dev_, &local, nullptr, &smp);
    samplers_[key] = smp;
    return smp;
}

void VulkanBackend::EnsureBlitSamplers(VkSampler out[4]) {
    for (int i = 0; i < 4; ++i) {
        VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        ci.magFilter = (i == 0) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.minFilter = (i == 0) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.mipmapMode = (i == 0) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        ci.addressModeU = ci.addressModeV = ci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        ci.maxLod = VK_LOD_CLAMP_NONE;
        out[i] = GetOrCreateSampler(ci, nullptr, false);
    }
}

void VulkanBackend::EnsureStageSamplers(const State& s, const DrawTextures& stages, uint8_t clamp_mask,
                                        VkSampler out[4]) {
    uint32_t aniso_setting = app::Get().aniso;
    float max_bias = phys_props_.limits.maxSamplerLodBias;
    float max_aniso_hw = phys_props_.limits.maxSamplerAnisotropy;
    for (int i = 0; i < 4; ++i) {
        const auto& t = s.tss[size_t(i)];
        uint32_t mag = t[kTssMagFilter], min = t[kTssMinFilter], mip = t[kTssMipFilter];
        auto lin = [](uint32_t f) { return f >= kTexfLinear; };
        VkSamplerCreateInfo ci{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        ci.minFilter = lin(min) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.magFilter = lin(mag) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        ci.mipmapMode = (mip == kTexfLinear) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;

        bool aniso_req = (min == kTexfAnisotropic || mag == kTexfAnisotropic);
        uint32_t an = aniso_req ? std::max<uint32_t>(t[kTssMaxAnisotropy], 1) : 1;
        if (aniso_setting && lin(min) && mip && stages.mips[i] > 1 && !stages.info[i].shadow) an = aniso_setting;
        if (an > 1 && !stages.info[i].shadow) {
            ci.anisotropyEnable = VK_TRUE;
            ci.maxAnisotropy = std::min(float(an), max_aniso_hw);
            ci.minFilter = VK_FILTER_LINEAR;
            ci.magFilter = VK_FILTER_LINEAR;
        }

        bool c = ((clamp_mask >> i) & 1u) != 0;
        ci.addressModeU = AddressVk(c && t[kTssAddressU] == kTaddressWrap ? kTaddressClamp : t[kTssAddressU]);
        ci.addressModeV = AddressVk(c && t[kTssAddressV] == kTaddressWrap ? kTaddressClamp : t[kTssAddressV]);
        ci.addressModeW = AddressVk(t[kTssAddressW]);
        ci.mipLodBias = std::clamp(Bits(t[kTssMipLodBias]), -max_bias, max_bias);
        ci.minLod = float(t[kTssMaxMipLevel]);
        ci.maxLod = mip ? VK_LOD_CLAMP_NONE : ci.minLod;

        float bc[4]{};
        Color(t[kTssBorderColor], bc);
        bool uses_border = (ci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                            ci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                            ci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
        if (bc[0] > 0.5f && bc[1] > 0.5f && bc[2] > 0.5f) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
        else if (bc[3] > 0.5f) ci.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
        else ci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;

        if (stages.info[i].shadow) {
            ci.minFilter = ci.magFilter = (lin(min) || lin(mag)) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
            ci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
            ci.compareEnable = VK_TRUE;
            ci.compareOp = CmpVk(s.rs[kRsShadowFunc]);
            ci.anisotropyEnable = VK_FALSE;
            ci.maxAnisotropy = 1.0f;
        }
        out[i] = GetOrCreateSampler(ci, bc, uses_border && has_custom_border_);
    }
}

VkDescriptorSet VulkanBackend::GetGraphicsDescSet(VkBuffer vsc_buf, VkBuffer dc_buf, const VkImageView views[4],
                                                  const VkSampler samplers[4]) {
    Frame& f = CurrentFrame();
    struct DsKey {
        VkBuffer b0, b1;
        VkImageView v[4];
        VkSampler s[4];
    } dk{vsc_buf, dc_buf, {views[0], views[1], views[2], views[3]}, {samplers[0], samplers[1], samplers[2], samplers[3]}};
    uint64_t h = Hash(&dk, sizeof(dk));
    auto it = f.desc_cache.find(h);
    if (it != f.desc_cache.end()) return it->second;

    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = f.extra_desc_pools.empty() ? f.desc_pool : f.extra_desc_pools.back();
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &gfx_dsl_;
    VkDescriptorSet ds = VK_NULL_HANDLE;
    if (vk_.alloc_desc_sets(dev_, &ai, &ds) != VK_SUCCESS) {
        // Pool exhausted in huge frame: grow with a reusable overflow pool instead of stalling GPU!
        VkDescriptorPool extra = CreateGraphicsDescPool();
        if (extra == VK_NULL_HANDLE) return VK_NULL_HANDLE;
        f.extra_desc_pools.push_back(extra);
        ai.descriptorPool = extra;
        if (vk_.alloc_desc_sets(dev_, &ai, &ds) != VK_SUCCESS) return VK_NULL_HANDLE;
    }

    VkDescriptorBufferInfo bi[2] = {
        {vsc_buf, 0, sizeof(State::vsc)},
        {dc_buf, 0, sizeof(DrawConstants)},
    };
    VkDescriptorImageInfo vi[4]{};
    VkDescriptorImageInfo si[4]{};
    for (int i = 0; i < 4; ++i) {
        vi[i] = {VK_NULL_HANDLE, views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        si[i] = {samplers[i], VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
    }

    VkWriteDescriptorSet wr[10]{};
    wr[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 0, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
             nullptr, &bi[0], nullptr};
    wr[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 1, 0, 1, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC,
             nullptr, &bi[1], nullptr};
    for (uint32_t i = 0; i < 4; ++i) {
        wr[2 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 4 + i, 0, 1,
                     VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &vi[i], nullptr, nullptr};
        wr[6 + i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, ds, 12 + i, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLER,
                     &si[i], nullptr, nullptr};
    }
    vk_.update_desc_sets(dev_, 10, wr, 0, nullptr);
    CurrentFrame().desc_cache[h] = ds;
    return ds;
}

// --- Targets (exact SizedTargetKey parity for Swap(2)/Swap(4)) ---

uint64_t VulkanBackend::SizedTargetKey(uint32_t data, bool depth, uint32_t gw, uint32_t gh) const {
    uint64_t key = TargetMapKey(data, depth);
    bool small_depth = depth && (gw != guest_w_ || gh != guest_h_);
    if (!small_depth) return key;
    return key | (uint64_t(gw) << kKeyWidthShift) | (uint64_t(gh) << kKeyHeightShift);
}

VulkanBackend::TargetSlot VulkanBackend::FindTargetSlot(const Surface& s, bool depth) {
    TargetSlot slot;
    slot.data = mem::VirtualFromPhysical(s.data);
    SurfaceSize(s, slot.gw, slot.gh);
    slot.key = SizedTargetKey(slot.data, depth, slot.gw, slot.gh);
    slot.it = targets_.find(slot.key);
    slot.sized = slot.it != targets_.end() && slot.it->second.gw == slot.gw && slot.it->second.gh == slot.gh;
    return slot;
}

void VulkanBackend::UpdateTargetUsed(uint32_t data) {
    for (const UsedTarget& u : recent_used_) {
        if (u.data == data && u.frame == frame_) return;
    }
    target_used_[data] = frame_;
    recent_used_[recent_used_next_++ % recent_used_.size()] = {data, frame_};
}

bool VulkanBackend::TargetStale(uint32_t data) const {
    auto it = target_used_.find(data);
    uint64_t used = it == target_used_.end() ? 0 : it->second;
    return frame_ - used > kStaleFrames;
}

Target* VulkanBackend::FindTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth);
    if (!slot.sized) return nullptr;
    UpdateTargetUsed(slot.data);
    return &slot.it->second;
}

void VulkanBackend::ReleaseTarget(std::unordered_map<uint64_t, Target>::iterator it) {
    Target& t = it->second;
    if (bound_rt_ == &t || bound_ds_ == &t) bound_rt_ = bound_ds_ = nullptr;
    if (rp_rt_ == &t || rp_ds_ == &t) EndRenderPass();
    InvalidateFramebuffersForView(t.att_view);
    auto& g = CurrentFrame().garbage;
    if (t.srv_view != VK_NULL_HANDLE && t.srv_view != t.att_view) {
        g.push_back({VK_NULL_HANDLE, t.srv_view, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE});
    }
    if (t.att_view != VK_NULL_HANDLE || t.img != VK_NULL_HANDLE) {
        g.push_back({t.img, t.att_view, VK_NULL_HANDLE, t.mem, VK_NULL_HANDLE});
    }
    if (t.fb_img != VK_NULL_HANDLE) {
        g.push_back({t.fb_img, t.fb_view, VK_NULL_HANDLE, t.fb_mem, VK_NULL_HANDLE});
    }
    targets_.erase(it);
}

Target* VulkanBackend::EnsureTarget(const Surface& s, bool depth) {
    if (!s.header) return nullptr;
    TargetSlot slot = FindTargetSlot(s, depth);
    UpdateTargetUsed(slot.data);
    if (slot.sized) return &slot.it->second;
    if (slot.it != targets_.end()) ReleaseTarget(slot.it);

    Target t;
    t.depth = depth;
    t.gw = slot.gw;
    t.gh = slot.gh;
    if (t.gw == guest_w_ && t.gh == guest_h_) {
        t.w = render_w_;
        t.h = render_h_;
    } else {
        t.w = std::max(1u, uint32_t(std::lround(t.gw * scale_y_)));
        t.h = std::max(1u, uint32_t(std::lround(t.gh * scale_y_)));
    }
    t.vk_fmt = depth ? depth_fmt_ : VK_FORMAT_B8G8R8A8_UNORM;
    VkImageUsageFlags usage = depth ? (VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT)
                                    : (VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                       VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    if (!CreateImage(t.w, t.h, 1, 1, 1, t.vk_fmt, VK_IMAGE_TYPE_2D, 0, usage, t.img, t.mem)) return nullptr;
    g_perf.targets++;

    if (depth) {
        t.att_view = CreateImageView(t.img, VK_IMAGE_VIEW_TYPE_2D, t.vk_fmt,
                                     VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        t.srv_view = CreateImageView(t.img, VK_IMAGE_VIEW_TYPE_2D, t.vk_fmt, VK_IMAGE_ASPECT_DEPTH_BIT);
        TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                        VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
        // Initial reversed-Z clear (far = 0.0, stencil = 0)
        EnsureRenderPass(nullptr, &t);
        VkClearAttachment ca{};
        ca.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
        ca.clearValue.depthStencil = {kDepthFar, 0};
        VkClearRect cr{{{0, 0}, {t.w, t.h}}, 0, 1};
        vk_.cmd_clear_att(cmd_, 1, &ca, 1, &cr);
        EndRenderPass();
    } else {
        t.att_view = CreateImageView(t.img, VK_IMAGE_VIEW_TYPE_2D, t.vk_fmt, VK_IMAGE_ASPECT_COLOR_BIT);
        t.srv_view = t.att_view;
        TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        VkClearColorValue cv{{0.0f, 0.0f, 0.0f, 0.0f}};
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vk_.cmd_clear_color(cmd_, t.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &rng);
        TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    }

    t.data = slot.data;
    t.bytes = depth ? (slot.gw * slot.gh * 4) : (GuestPitch(slot.gw) * slot.gh);
    t.epoch = DirtyEpoch(slot.data);
    t.sig = MemSig(slot.data, t.bytes);
    auto& ref = targets_[slot.key] = std::move(t);
    return &ref;
}

bool VulkanBackend::BindTargets(const State& s) {
    Target* rt = EnsureTarget(s.rt, false);
    Target* ds = (s.rs[kRsZEnable] || s.rs[kRsStencilEnable]) ? EnsureTarget(s.zs, true) : nullptr;
    if (rt && ds && (rt->w != ds->w || rt->h != ds->h)) ds = nullptr;
    if (!rt && !ds) return false;
    if (rt) {
        if (LatchCpuWrite(*rt)) UploadTarget(*rt, s.rt);
        rt->drawn = true;
    }
    if (ds) ds->drawn = true;
    bound_rt_ = rt;
    bound_ds_ = ds;
    return true;
}

VkImageView VulkanBackend::FeedbackView(Target& t) {
    if (t.fb_img == VK_NULL_HANDLE) {
        if (!CreateImage(t.w, t.h, 1, 1, 1, t.vk_fmt, VK_IMAGE_TYPE_2D, 0,
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, t.fb_img, t.fb_mem)) {
            return dummy_2d_.view;
        }
        t.fb_view = CreateImageView(t.fb_img, VK_IMAGE_VIEW_TYPE_2D, t.vk_fmt, VK_IMAGE_ASPECT_COLOR_BIT);
        t.fb_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    }
    TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    TransitionImage(t.fb_img, t.fb_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    VkImageCopy ic{};
    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    ic.extent = {t.w, t.h, 1};
    vk_.cmd_copy_img(cmd_, t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t.fb_img,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    TransitionImage(t.fb_img, t.fb_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    return t.fb_view;
}

void VulkanBackend::UploadTarget(Target& t, const Surface& s) {
    g_perf.rtups++;
    TextureDesc d;
    if (!Describe(s.header, d) || Format(d.format).depth) return;
    uint32_t pitch = 0;
    bool over = !t.drawn && d.width == t.gw && d.height == t.gh && t.read.size() == size_t(t.gw) * t.gh * 4;
    if (over) {
        pitch = t.gw * 4;
        upload_px_ = LatchCpuChanges(t);
    } else {
        upload_px_.clear();
        DecodeLevel(d, 0, 0, static_cast<const uint8_t*>(kernel::HostPtr(d.data)), nullptr, upload_px_, pitch);
    }

    if (upload_tex_img_ == VK_NULL_HANDLE || upload_tex_w_ != d.width || upload_tex_h_ != d.height) {
        if (upload_tex_img_ != VK_NULL_HANDLE || upload_tex_view_ != VK_NULL_HANDLE) {
            CurrentFrame().garbage.push_back(
                {upload_tex_img_, upload_tex_view_, VK_NULL_HANDLE, upload_tex_mem_, VK_NULL_HANDLE});
            upload_tex_img_ = VK_NULL_HANDLE;
            upload_tex_view_ = VK_NULL_HANDLE;
            upload_tex_mem_ = VK_NULL_HANDLE;
            upload_tex_w_ = upload_tex_h_ = 0;
        }
        if (!CreateImage(d.width, d.height, 1, 1, 1, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_TYPE_2D, 0,
                         VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, upload_tex_img_,
                         upload_tex_mem_)) {
            return;
        }
        upload_tex_view_ =
            CreateImageView(upload_tex_img_, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
        upload_tex_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
        upload_tex_w_ = d.width;
        upload_tex_h_ = d.height;
    }

    uint32_t row_bytes = d.width * 4;
    Alloc a = Upload(uint64_t(row_bytes) * d.height, 16);
    if (a.buf != VK_NULL_HANDLE && a.cpu) {
        for (uint32_t y = 0; y < d.height; ++y) {
            std::memcpy(a.cpu + size_t(y) * row_bytes, &upload_px_[size_t(y) * pitch], row_bytes);
        }
        TransitionImage(upload_tex_img_, upload_tex_layout_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_IMAGE_ASPECT_COLOR_BIT);
        VkBufferImageCopy bic{};
        bic.bufferOffset = a.off;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        bic.imageExtent = {d.width, d.height, 1};
        vk_.cmd_copy_buf_to_img(cmd_, a.buf, upload_tex_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
        TransitionImage(upload_tex_img_, upload_tex_layout_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_IMAGE_ASPECT_COLOR_BIT);

        EnsureRenderPass(&t, nullptr);
        float uv[4] = {0, 0, 1, 1};
        Blit(upload_tex_view_, t.vk_fmt, uv, {.alpha = true, .mul = 1.0f / t.range, .rtv = t.vk_fmt, .over = over}, 0,
             0, t.w, t.h, t.w, t.h);
        EndRenderPass();
    }
    t.epoch = DirtyEpoch(t.data);
    t.sig = MemSig(t.data, t.bytes);
}

bool VulkanBackend::DepthCopy(const State& s) {
    TextureDesc d;
    if (!s.rt.header || !s.textures[0] || !Describe(s.textures[0], d) || Format(d.format).depth || d.cube ||
        d.depth != 1) {
        return false;
    }
    uint32_t gw, gh;
    SurfaceSize(s.rt, gw, gh);
    auto di = targets_.find(SizedTargetKey(mem::VirtualFromPhysical(s.rt.data), true, gw, gh));
    auto si = targets_.find(SizedTargetKey(d.data, true, d.width, d.height));
    if (di == targets_.end() || si == targets_.end() || di == si) return false;
    Target& dst = di->second;
    Target& src = si->second;
    VkPipeline pso = EnsureDepthCopyPipeline();
    if (pso == VK_NULL_HANDLE) return false;

    TransitionImage(src.img, src.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    EnsureRenderPass(nullptr, &dst);

    Alloc cb = Upload(sizeof(DrawConstants), ubo_align_);
    std::memset(cb.cpu, 0, 256);
    VkImageView views[4] = {src.srv_view, dummy_2d_.view, dummy_2d_.view, dummy_2d_.view};
    VkSampler smps[4];
    EnsureBlitSamplers(smps);
    VkDescriptorSet ds = GetGraphicsDescSet(cb.buf, cb.buf, views, smps);
    uint32_t dyn_offs[2] = {uint32_t(cb.off), uint32_t(cb.off)};

    VkViewport vp{0.0f, float(dst.h), float(dst.w), -float(dst.h), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {dst.w, dst.h}};
    vk_.cmd_set_vp(cmd_, 0, 1, &vp);
    vk_.cmd_set_sc(cmd_, 0, 1, &sc);
    vk_.cmd_bind_pipe(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pso);
    vk_.cmd_bind_ds(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_layout_, 0, 1, &ds, 2, dyn_offs);
    vk_.cmd_draw(cmd_, 3, 1, 0, 0);
    binds_ = {};
    EndRenderPass();
    dst.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
    return true;
}

// --- Guest Textures & Texture Packs ---

bool VulkanBackend::CreateTexture(Tex& tx, const TextureDesc& d, const FormatInfo& fi, uint64_t key) {
    g_perf.newtex++;
    RetireTex(tx);
    tx = Tex{};
    tx.d = d;
    tx.vk_fmt = HostVkFormat(fi.host);
    uint32_t w = d.width, h = d.height;
    tx.levels = d.levels;
    if (fi.compressed && fi.host != Host::BGRA8 && ((w & 3) || (h & 3))) {
        w = (w + 3) & ~3u;
        h = (h + 3) & ~3u;
        tx.levels = 1;
    }
    tx.width = w;
    tx.height = h;
    VkImageType type = (d.depth > 1) ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    VkImageViewType vtype = d.cube ? VK_IMAGE_VIEW_TYPE_CUBE : (d.depth > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D);
    uint32_t layers = d.cube ? 6u : 1u;
    VkImageCreateFlags flags = d.cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0u;
    if (!CreateTexImage(w, h, d.depth > 1 ? d.depth : 1u, layers, tx.levels, tx.vk_fmt, type, flags,
                        VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, tx)) {
        textures_.erase(key);
        return false;
    }
    tx.view = CreateImageView(tx.img, vtype, tx.vk_fmt, VK_IMAGE_ASPECT_COLOR_BIT, tx.levels, layers);
    tx.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return tx.view != VK_NULL_HANDLE;
}

void VulkanBackend::UploadTextureLevel(Tex& tx, uint32_t face, uint32_t level, const std::vector<uint8_t>& px,
                                       uint32_t pitch) {
    uint32_t lw = std::max(tx.width >> level, 1u);
    uint32_t lh = std::max(tx.height >> level, 1u);
    uint32_t ld = (tx.d.depth > 1) ? std::max(tx.d.depth >> level, 1u) : 1u;
    bool bc = IsBlockCompressed(tx.vk_fmt);
    uint32_t row_elems = bc ? std::max(1u, (lw + 3) / 4) : lw;
    uint32_t rows = bc ? std::max(1u, (lh + 3) / 4) : lh;
    uint32_t bpe = VkFormatTexelOrBlockBytes(tx.vk_fmt);
    uint32_t dst_pitch = row_elems * bpe;
    uint64_t total_bytes = uint64_t(dst_pitch) * rows * ld;
    Alloc a = Upload(total_bytes, 16);
    if (a.buf == VK_NULL_HANDLE || !a.cpu) return;

    size_t src_rows = pitch ? (px.size() / pitch / std::max(ld, 1u)) : 0;
    for (uint32_t z = 0; z < ld; ++z) {
        for (uint32_t y = 0; y < rows; ++y) {
            uint8_t* dst = a.cpu + (size_t(z) * rows + y) * dst_pitch;
            if (y < src_rows) {
                std::memcpy(dst, &px[(size_t(z) * src_rows + y) * pitch], std::min<size_t>(pitch, dst_pitch));
            } else {
                std::memset(dst, 0, dst_pitch);
            }
        }
    }

    VkBufferImageCopy bic{};
    bic.bufferOffset = a.off;
    bic.bufferRowLength = 0;
    bic.bufferImageHeight = 0;
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, face, 1};
    bic.imageExtent = {lw, lh, ld};
    vk_.cmd_copy_buf_to_img(cmd_, a.buf, tx.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
}

void VulkanBackend::UploadTexture(Tex& tx, const TextureDesc& d, const FormatInfo& /*fi*/, const uint8_t* p,
                                  const uint32_t* colours) {
    uint32_t layers = d.cube ? 6u : 1u;
    if (tx.needs_aliasing_barrier) {
        EndRenderPass();
        VkImageMemoryBarrier ab{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
        ab.srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        ab.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ab.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        ab.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        ab.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ab.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        ab.image = tx.img;
        ab.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, tx.levels, 0, layers};
        vk_.cmd_barrier(cmd_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                        nullptr, 1, &ab);
        tx.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        tx.needs_aliasing_barrier = false;
    } else {
        TransitionImage(tx.img, tx.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, tx.levels,
                        layers);
    }
    for (uint32_t f = 0; f < layers; ++f) {
        for (uint32_t l = 0; l < tx.levels; ++l) {
            uint32_t pitch = 0;
            upload_px_.clear();
            DecodeLevel(d, l, f, p, colours, upload_px_, pitch);
            UploadTextureLevel(tx, f, l, upload_px_, pitch);
        }
    }
    TransitionImage(tx.img, tx.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, tx.levels,
                    layers);
}

void VulkanBackend::LatchPackKey(Tex& tx, const TextureDesc& d, const FormatInfo& fi, const uint32_t* colours) {
    const uint8_t* p = static_cast<const uint8_t*>(kernel::HostPtr(d.data));
    tx.pack_gen = texturedumper::Generation();
    tx.swap = nullptr;
    uint64_t key = texturedumper::Key(d, fi, p, colours);
    texturedumper::Dump(key, d, p, colours);
    tx.pack_key = texturedumper::Replacing() ? key : 0;
}

void VulkanBackend::CreatePackTexture(Tex& r, const texturedumper::Image& img) {
    r.vk_fmt = DxgiToVkFormat(img.format);
    r.levels = uint32_t(img.levels.size());
    r.width = img.width;
    r.height = img.height;
    r.d.depth = 1;
    r.d.cube = false;
    if (!CreateImage(img.width, img.height, 1, 1, r.levels, r.vk_fmt, VK_IMAGE_TYPE_2D, 0,
                     VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT, r.img, r.mem)) {
        return;
    }
    r.view = CreateImageView(r.img, VK_IMAGE_VIEW_TYPE_2D, r.vk_fmt, VK_IMAGE_ASPECT_COLOR_BIT, r.levels, 1);
    r.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    TransitionImage(r.img, r.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, r.levels, 1);
    for (uint32_t l = 0; l < r.levels; ++l) UploadTextureLevel(r, 0, l, img.levels[l].px, img.levels[l].pitch);
    TransitionImage(r.img, r.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT, r.levels, 1);
}

void VulkanBackend::LatchPackImage(Tex& tx) {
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
    if (it->second.img != VK_NULL_HANDLE) tx.swap = &it->second;
    tx.pack_key = 0;
}

void VulkanBackend::ReleasePackTextures() {
    for (auto& [k, tx] : pack_textures_) {
        RetireTex(tx);
    }
    pack_textures_.clear();
}

void VulkanBackend::ReleaseOldTextures() {
    if (presents_ % 60 != 0) return;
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
    if (has_mem_budget_) {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT mb{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &mb};
        vk_.get_phys_mem2(phys_, &mp2);
        for (uint32_t h = 0; h < mp2.memoryProperties.memoryHeapCount; ++h) {
            if ((mp2.memoryProperties.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) &&
                mb.heapBudget[h] > 0 && mb.heapUsage[h] * 100ull > mb.heapBudget[h] * 85ull) {
                kept = std::min<size_t>(kept, 256);
                idle_frames = 120;
                break;
            }
        }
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

VkImageView VulkanBackend::BindTargetTexture(const State& s, int stage, const TextureDesc& d, Target& t,
                                             DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    if (&t == draw_ds_) return VK_NULL_HANDLE;
    bool feedback = (&t == draw_rt_);
    stages.rt[stage] = true;
    info.flags |= kTexTarget;
    if (!t.depth && LatchCpuWrite(t)) {
        Surface su{};
        su.header = s.textures[size_t(stage)];
        UploadTarget(t, su);
    }
    info.kind = kTex2D;
    Target* rt = FindTarget(s.rt, false);
    float kx = float(t.w) / (t.gw * stages.k[stage]);
    float ky = float(t.h) / (t.gh * stages.k[stage]);
    float k = std::max(kx, ky);
    if (!t.depth && k > kUpscaledMin && rt && rt != &t && (t.gw > rt->gw || t.gh > rt->gh)) {
        stages.wide[stage] = k;
        info.flags |= kTexWide;
    }
    stages.fmts[stage] = t.vk_fmt;
    stages.mips[stage] = 1;
    if (feedback) return FeedbackView(t);
    TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    t.depth ? (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT);
    if (t.depth) info.shadow = ShadowDepthKind(d.format);
    stages.imgs[stage] = t.img;
    return t.srv_view;
}

VkImageView VulkanBackend::BindGuestTexture(const State& s, int stage, const TextureDesc& d, const FormatInfo& fi,
                                            DrawTextures& stages) {
    TexInfo& info = stages.info[stage];
    StagePalette palette;
    ReadStagePalette(s, stage, d, palette);
    const uint64_t key = (uint64_t(palette.va) << 32) | d.data;
    const uint32_t* colours = palette.va ? palette.colours : nullptr;
    Tex& tx = textures_[key];
    uint32_t total = TotalSize(d);
    bool same = SameTexture(tx, d);
    if (!same && !CreateTexture(tx, d, fi, key)) return VK_NULL_HANDLE;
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
            UploadTexture(tx, d, fi, p, colours);
            tx.pack_gen = 0;
        }
    }
    if (tx.pack_gen != texturedumper::Generation()) LatchPackKey(tx, d, fi, colours);
    if (tx.pack_key) LatchPackImage(tx);
    const Tex& drawn = tx.swap ? *tx.swap : tx;
    stages.imgs[stage] = drawn.img;
    stages.fmts[stage] = drawn.vk_fmt;
    stages.mips[stage] = drawn.levels;
    if (fi.depth) info.shadow = ShadowDepthKind(d.format);
    return drawn.view;
}

bool CanSampleAsTarget(const TextureDesc& d, const FormatInfo& fi, const Target& t) {
    constexpr uint32_t kFmtP8 = 0x0B;
    constexpr uint32_t kFmtYuy2 = 0x24;
    constexpr uint32_t kFmtUyvy = 0x25;
    if (d.cube || d.depth != 1 || fi.compressed) return false;
    if (d.format == kFmtP8 || d.format == kFmtYuy2 || d.format == kFmtUyvy) return false;
    if (!d.linear && (d.width != t.gw || d.height != t.gh)) return false;
    return true;
}

VkImageView VulkanBackend::BindTexture(const State& s, int stage, DrawTextures& stages) {
    stages.info[stage] = {};
    stages.views[stage] = VK_NULL_HANDLE;
    stages.imgs[stage] = VK_NULL_HANDLE;
    stages.fmts[stage] = VK_FORMAT_B8G8R8A8_UNORM;
    stages.mips[stage] = 1;
    stages.rt[stage] = false;
    stages.k[stage] = 1.0f;
    stages.wide[stage] = 0.0f;

    TextureDesc d;
    if (!s.textures[size_t(stage)] || !Describe(s.textures[size_t(stage)], d)) return VK_NULL_HANDLE;
    const FormatInfo& fi = Format(d.format);
    stages.info[stage].kind = TextureKind(d);
    stages.info[stage].rect = d.linear;

    auto tit = targets_.find(SizedTargetKey(d.data, fi.depth, d.width, d.height));
    if (tit != targets_.end()) {
        Target& t = tit->second;
        bool compat = CanSampleAsTarget(d, fi, t);
        bool overwritten = !t.depth && (TargetStale(d.data) || d.levels > 1 || !compat) && LatchCpuWrite(t);
        if (!compat || overwritten) {
            if ((overwritten || TargetStale(d.data)) && &t != draw_rt_ && &t != draw_ds_ && &t != bound_rt_ &&
                &t != bound_ds_ && &t != rp_rt_ && &t != rp_ds_) {
                ReleaseTarget(tit);
            }
            return BindGuestTexture(s, stage, d, fi, stages);
        }
        return BindTargetTexture(s, stage, d, t, stages);
    }
    return BindGuestTexture(s, stage, d, fi, stages);
}

bool VulkanBackend::BindStageTexturesAndTargets(const State& s, DrawTextures& stages) {
    draw_rt_ = bound_rt_;
    draw_ds_ = bound_ds_;
    {
        PerfScope perf_bind{g_perf.bind};
        for (int i = 0; i < 4; ++i) stages.views[i] = BindTexture(s, i, stages);
    }
    if (bound_rt_ != draw_rt_ || bound_ds_ != draw_ds_) return BindTargets(s);
    for (int i = 0; i < 4; ++i) {
        if (stages.views[i] != VK_NULL_HANDLE) continue;
        if (stages.info[i].shadow) stages.views[i] = dummy_depth_2d_.view;
        else if (stages.info[i].kind == kTexCube) stages.views[i] = dummy_cube_.view;
        else if (stages.info[i].kind == kTex3D) stages.views[i] = dummy_3d_.view;
        else stages.views[i] = dummy_2d_.view;
    }
    return true;
}

// --- Draw, Clear, Copy, Occlusion Queries ---

void VulkanBackend::EnsureVertexShader(const State& s, const Assembled& a, DrawShaders& sh) {
    auto vit = shader_src_.find(sh.vkey);
    if (vit == shader_src_.end() && async_pw_running_.load(std::memory_order_acquire)) {
        DrainAsyncPrewarm(false);
        vit = shader_src_.find(sh.vkey);
    }
    if (vit != shader_src_.end()) {
        sh.vs_mod = shader_mods_[vit->second];
        sh.vh = vit->second;
        if (disk_blob_pending_.erase(sh.vh) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return;
    }
    std::string src = ReversedDepthHlsl(VertexHlsl(s, a, sh));
    sh.vs_mod = Compile(sh.quad ? QuadHlsl(std::move(src)) : src, "main", "vs_5_0", sh.vh);
    shader_src_[sh.vkey] = sh.vh;
    if (cache_enabled_ && sh.vs_mod != VK_NULL_HANDLE) {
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

void VulkanBackend::EnsurePixelShader(const PixelKey& pk, DrawShaders& sh) {
    uint64_t key = sh.pkey ^ kPixelKeySalt;
    auto pit = shader_src_.find(key);
    if (pit == shader_src_.end() && async_pw_running_.load(std::memory_order_acquire)) {
        DrainAsyncPrewarm(false);
        pit = shader_src_.find(key);
    }
    if (pit != shader_src_.end()) {
        sh.ps_mod = shader_mods_[pit->second];
        sh.ph = pit->second;
        if (disk_blob_pending_.erase(sh.ph) > 0 && perf::Enabled()) perf::RecordShaderCacheHit();
        return;
    }
    sh.ps_mod = Compile(PixelHlsl(pk), "main", "ps_5_0", sh.ph);
    shader_src_[key] = sh.ph;
    if (cache_enabled_ && sh.ps_mod != VK_NULL_HANDLE) {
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

void VulkanBackend::BuildPipelineKey(const State& s, const Assembled& a, uint64_t vh, uint64_t ph, PsoKey& k) {
    std::memset(&k, 0, sizeof(k));
    k.vs = vh;
    k.ps = ph;
    k.regs = a.regs;
    for (int r = 0; r < 16; ++r) {
        if ((a.regs >> r) & 1) {
            const VertexElement& e = a.elements[size_t(r)];
            k.elements[r] = e.format | (uint32_t(e.buffer) << 8) | (uint32_t(e.offset) << 16);
        }
    }
    k.buf_count = a.buffer_count;
    for (uint32_t i = 0; i < a.buffer_count && i < 16; ++i) k.strides[i] = uint16_t(a.buffers[i].stride);
    k.topo = uint32_t(a.topology);
    k.strip = a.strip ? 1u : 0u;
    k.has_rt = bound_rt_ != nullptr;
    k.has_ds = bound_ds_ != nullptr;
    k.rtfmt = bound_rt_ ? uint32_t(bound_rt_->vk_fmt) : 0u;
    KeyBlend(s, k);
    if (k.has_ds) {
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
        if (OffsetsPolygons(s, a.topology)) k.zslope = -HostSlopeScale(s, bound_ds_);
    }
    KeyRasterizer(s, a, k);
}

float VulkanBackend::TargetScale() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    return (t && t->gw) ? (float(t->w) / float(t->gw)) : 1.0f;
}

float VulkanBackend::TargetScaleY() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    return (t && t->gh) ? (float(t->h) / float(t->gh)) : 1.0f;
}

float VulkanBackend::RenderTargetShiftX(const State& s, const DrawShaders& sh) const {
    bool offset = !sh.prog || ReadsViewportOffset(s.vs->program);
    return offset ? -0.5f * TargetScale() : 0.0f;
}

float VulkanBackend::RenderTargetShiftY(const State& s, const DrawShaders& sh) const {
    bool offset = !sh.prog || ReadsViewportOffset(s.vs->program);
    return offset ? -0.5f * TargetScaleY() : 0.0f;
}

void VulkanBackend::FillDepthConstants(const State& s, const DrawShaders& sh, const PsoKey& k, DrawConstants& c) const {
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

void VulkanBackend::FillTexelConstants(int i, const TextureDesc& d, const DrawTextures& stages, DrawConstants& c) {
    c.texsize[i][0] = float(d.width);
    c.texsize[i][1] = float(d.height);
    if (!stages.rt[i]) return;
    float k = stages.k[i];
    if (stages.wide[i] > 0) {
        float n = std::ceil(kGlowBoxTexels * stages.wide[i] * 0.5f);
        c.spread[i][0] = kGlowBoxTexels / (n * float(d.width) * k);
        c.spread[i][1] = kGlowBoxTexels / (n * float(d.height) * k);
        c.spread[i][2] = n;
    }
}

void VulkanBackend::FillTextureConstants(const State& s, const DrawShaders& sh, const DrawTextures& stages,
                                         DrawConstants& c) {
    for (int i = 0; i < 4; ++i) {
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

void VulkanBackend::UploadConstants(const State& s, const Assembled& a, const DrawShaders& sh, const PsoKey& k,
                                    const DrawTextures& stages, GuestExtent size, DrawConstants& c, VkBuffer& vsc_buf,
                                    uint32_t& vsc_off, VkBuffer& dc_buf, uint32_t& dc_off) {
    if (last_vsc_buf_ == VK_NULL_HANDLE || std::memcmp(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc)) != 0) {
        Alloc vc = Upload(sizeof(s.vsc), ubo_align_);
        if (vc.cpu) std::memcpy(vc.cpu, s.vsc.data(), sizeof(s.vsc));
        std::memcpy(last_vsc_.data(), s.vsc.data(), sizeof(s.vsc));
        last_vsc_buf_ = vc.buf;
        last_vsc_off_ = uint32_t(vc.off);
    }
    FillSurfaceConstants(s, size, c);
    if (k.topo == uint32_t(Topology::Points)) c.surf[3] = TargetScale();
    FillFogConstants(s, sh.prog, c);
    FillCombinerConstants(s, c);
    FillDepthConstants(s, sh, k, c);
    FillTextureConstants(s, sh, stages, c);
    if (bound_rt_ && bound_ds_ && bound_rt_->gw == guest_w_ && bound_rt_->gh == guest_h_ && !sh.quad &&
        !a.pretransformed) {
        if (!frame_jitter_latched_) {
            frame_jitter_latched_ = true;
            frame_camera_ = has_queued_camera_ ? queued_camera_ : QueryCamera();
            frame_jitter_active_ = false;
            frame_jitter_x_ = frame_jitter_y_ = 0.0f;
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
    if (last_dc_buf_ == VK_NULL_HANDLE || std::memcmp(&last_dc_, &c, sizeof(c)) != 0) {
        Alloc dc = Upload(sizeof(DrawConstants), ubo_align_);
        if (dc.cpu) std::memcpy(dc.cpu, &c, sizeof(c));
        last_dc_ = c;
        last_dc_buf_ = dc.buf;
        last_dc_off_ = uint32_t(dc.off);
    }
    vsc_buf = last_vsc_buf_;
    vsc_off = last_vsc_off_;
    dc_buf = last_dc_buf_;
    dc_off = last_dc_off_;
}

void VulkanBackend::SetViewportScissor(const State& s, GuestExtent size) {
    uint32_t W = bound_rt_ ? bound_rt_->w : bound_ds_->w;
    uint32_t H = bound_rt_ ? bound_rt_->h : bound_ds_->h;
    // Negative-height VkViewport matches D3D12 clip-Y orientation 1-to-1!
    VkViewport vp{0.0f, float(H), float(W), -float(H), 0.0f, 1.0f};
    float sc_x = size.w ? (float(W) / float(size.w)) : 1.0f;
    float sc_y = size.h ? (float(H) / float(size.h)) : 1.0f;
    int32_t x0 = int32_t(s.viewport.x * sc_x);
    int32_t y0 = int32_t(s.viewport.y * sc_y);
    int32_t x1 = int32_t((s.viewport.x + s.viewport.w) * sc_x);
    int32_t y1 = int32_t((s.viewport.y + s.viewport.h) * sc_y);
    if (s.scissor_count) {
        x0 = std::max(x0, int32_t(s.scissors[0] * sc_x));
        y0 = std::max(y0, int32_t(s.scissors[1] * sc_y));
        x1 = std::min(x1, int32_t(s.scissors[2] * sc_x));
        y1 = std::min(y1, int32_t(s.scissors[3] * sc_y));
    }
    x0 = std::clamp<int32_t>(x0, 0, int32_t(W));
    y0 = std::clamp<int32_t>(y0, 0, int32_t(H));
    x1 = std::clamp<int32_t>(x1, x0, int32_t(W));
    y1 = std::clamp<int32_t>(y1, y0, int32_t(H));
    VkRect2D sc{{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
    if (!binds_.has_vp || std::memcmp(&binds_.vp, &vp, sizeof(vp)) != 0) {
        vk_.cmd_set_vp(cmd_, 0, 1, &vp);
        binds_.vp = vp;
        binds_.has_vp = true;
    }
    if (!binds_.has_sc || std::memcmp(&binds_.sc, &sc, sizeof(sc)) != 0) {
        vk_.cmd_set_sc(cmd_, 0, 1, &sc);
        binds_.sc = sc;
        binds_.has_sc = true;
    }
}

void VulkanBackend::SetBlendFactorStencilRef(const State& s) {
    float bf[4];
    Color(SimpleState(s, kMBlendColor), bf);
    uint32_t ref = SimpleState(s, kMStencilRef) & 0xFF;
    if (!binds_.has_blend || std::memcmp(binds_.blend, bf, sizeof(bf)) != 0) {
        vk_.cmd_set_blend(cmd_, bf);
        std::memcpy(binds_.blend, bf, sizeof(bf));
        binds_.has_blend = true;
    }
    if (!binds_.has_sten || binds_.sten_ref != ref) {
        vk_.cmd_set_sten_ref(cmd_, VK_STENCIL_FACE_FRONT_AND_BACK, ref);
        binds_.sten_ref = ref;
        binds_.has_sten = true;
    }
}

void VulkanBackend::DrawGeometry(const Assembled& a) {
    VkBuffer vbs[16]{};
    VkDeviceSize offs[16]{};
    for (uint32_t i = 0; i < a.buffer_count; ++i) {
        const VertexBuffer& b = a.buffers[i];
        Alloc vb = Upload(b.bytes, 16);
        if (!vb.cpu) return;
        std::memcpy(vb.cpu, b.src, b.bytes);
        vbs[i] = vb.buf;
        offs[i] = vb.off;
    }
    if (a.buffer_count) vk_.cmd_bind_vbs(cmd_, 0, a.buffer_count, vbs, offs);
    if (a.index_count) {
        uint32_t ibytes = a.index_count * (a.index16 ? 2u : 4u);
        Alloc ib = Upload(ibytes, 4);
        if (!ib.cpu) return;
        std::memcpy(ib.cpu, a.index_src, ibytes);
        vk_.cmd_bind_ib(cmd_, ib.buf, ib.off, a.index16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
        vk_.cmd_draw_indexed(cmd_, a.index_count, 1, 0, a.base_vertex, 0);
    } else {
        vk_.cmd_draw(cmd_, a.draw_count, 1, 0, 0);
    }
}

uint32_t VulkanBackend::BeginCountedDraw(const State& s) {
    if (!s.simple[kMCountEnable >> 2] || occ_pool_ == VK_NULL_HANDLE || !occ_counts_) return kNoQuery;
    uint32_t q = query_next_++ % kQueries;
    vk_.cmd_begin_q(cmd_, occ_pool_, q, VK_QUERY_CONTROL_PRECISE_BIT);
    return q;
}

void VulkanBackend::EndCountedDraw(uint32_t query) {
    if (query == kNoQuery) return;
    vk_.cmd_end_q(cmd_, occ_pool_, query);
    // Queue resolve strictly OUTSIDE render pass (EndRenderPass/Submit will execute vkCmdCopyQueryPoolResults!)
    pending_query_resolves_.push_back(query);
    CurrentFrame().queries_used.push_back(query);
    counted_.push_back({query, SamplesPerPixel()});
}

float VulkanBackend::SamplesPerPixel() const {
    const Target* t = bound_rt_ ? bound_rt_ : bound_ds_;
    if (!t || !t->gw || !t->gh) return 1.0f;
    return float(t->w) * float(t->h) / (float(t->gw) * float(t->gh));
}

void VulkanBackend::DeliverReports() {
    uint64_t done = GetCompletedValue();
    if (!reports_.empty() && !occ_coherent_ && occ_rb_mem_ != VK_NULL_HANDLE) {
        VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, occ_rb_mem_, 0, VK_WHOLE_SIZE};
        vk_.inv_mem_ranges(dev_, 1, &mr);
    }
    while (!reports_.empty() && reports_.front().fence <= done) {
        const Report& r = reports_.front();
        double pixels = 0.0;
        if (occ_counts_) {
            for (const Query& q : r.queries) pixels += double(occ_counts_[q.index]) / q.samples_per_pixel;
        }
        kernel::W32(r.va + 0, uint32_t(presents_));
        kernel::W32(r.va + 4, 0);
        kernel::W32(r.va + 8, uint32_t(std::lround(pixels)));
        std::atomic_thread_fence(std::memory_order_release);
        kernel::W32(r.va + 12, 0);
        reports_.pop_front();
    }
}

void VulkanBackend::Draw(const State& s, uint32_t prim, uint32_t start, uint32_t count, const uint8_t* indices) {
    if (SpriteOnStage3(s, prim)) {
        Draw(SpriteStageZero(s), prim, start, count, indices);
        return;
    }
    PerfScope perf_draw{g_perf.draw};
    g_perf.draws++;
    if (DepthCopy(s)) return;
    Assembled& a = asm_;
    {
        PerfScope perf_assemble{g_perf.assemble};
        if (!Assemble(s, prim, start, count, indices, a)) return;
    }
    g_perf.verts += a.vertex_count;
    g_perf.raw += a.vertices.empty();
    if (!BindTargets(s)) return;

    DrawShaders sh = ClassifyShaders(s, a, count);
    if (sh.prog) EnsureProgramHash(s);
    sh.vkey = VertexKey(s, a, sh);
    EnsureVertexShader(s, a, sh);

    DrawTextures stages;
    if (!BindStageTexturesAndTargets(s, stages)) return;
    PixelKey pk = MakePixelKey(s, stages.info);
    pk.quad = sh.quad;
    sh.pkey = Hash(&pk, sizeof(pk));
    EnsurePixelShader(pk, sh);
    if (sh.vs_mod == VK_NULL_HANDLE || sh.ps_mod == VK_NULL_HANDLE) return;

    PsoKey k;
    BuildPipelineKey(s, a, sh.vh, sh.ph, k);
    k.sprite = sh.sprite ? 1u : 0u;
    VkPipeline pso = EnsurePipeline(k, sh.vs_mod, sh.ps_mod);
    if (pso == VK_NULL_HANDLE) return;

    GuestExtent size;
    SurfaceSize(bound_rt_ ? s.rt : s.zs, size.w, size.h);
    DrawConstants c{};
    VkBuffer vsc_buf = VK_NULL_HANDLE, dc_buf = VK_NULL_HANDLE;
    uint32_t vsc_off = 0, dc_off = 0;
    UploadConstants(s, a, sh, k, stages, size, c, vsc_buf, vsc_off, dc_buf, dc_off);

    uint16_t pass_tc = 0;
    if (sh.prog && s.vs) {
        auto [it, inserted] = vs_passthrough_tc_.emplace(s.vs->hash, uint16_t(0));
        if (inserted) it->second = PassthroughTexcoords(s.vs->program);
        pass_tc = it->second;
    }
    VkSampler smps[4];
    EnsureStageSamplers(s, stages, StageClampMask(s, a, sh, pass_tc), smps);
    VkDescriptorSet ds = GetGraphicsDescSet(vsc_buf, dc_buf, stages.views, smps);
    if (ds == VK_NULL_HANDLE) return;

    EnsureRenderPass(bound_rt_, bound_ds_);
    if (pso != binds_.pso) {
        vk_.cmd_bind_pipe(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pso);
        binds_.pso = pso;
    }
    uint32_t dyn_offs[2] = {vsc_off, dc_off};
    if (ds != binds_.ds || dyn_offs[0] != binds_.dyn_off[0] || dyn_offs[1] != binds_.dyn_off[1]) {
        vk_.cmd_bind_ds(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_layout_, 0, 1, &ds, 2, dyn_offs);
        binds_.ds = ds;
        binds_.dyn_off[0] = dyn_offs[0];
        binds_.dyn_off[1] = dyn_offs[1];
    }
    SetViewportScissor(s, size);
    SetBlendFactorStencilRef(s);

    uint32_t query = BeginCountedDraw(s);
    DrawGeometry(a);
    EndCountedDraw(query);
}

void VulkanBackend::Blit(VkImageView src_view, VkFormat rtv_fmt, const float uvrect[4], const BlitOptions& o,
                         uint32_t dst_x, uint32_t dst_y, uint32_t dst_w, uint32_t dst_h, uint32_t sc_w, uint32_t sc_h) {
    VkPipeline pso = EnsureBlitPipeline(rtv_fmt, o.over);
    if (pso == VK_NULL_HANDLE) return;
    Alloc cb = Upload(sizeof(DrawConstants), ubo_align_);
    if (!cb.cpu) return;
    float c[8] = {uvrect[0], uvrect[1], uvrect[2], uvrect[3],
                  o.gamma ? 1.0f : 0.0f, o.alpha ? 1.0f : 0.0f, float(o.taps), o.mul};
    std::memcpy(cb.cpu, c, sizeof(c));
    VkImageView views[4] = {src_view, lut_view_, dummy_2d_.view, dummy_2d_.view};
    VkSampler smps[4];
    EnsureBlitSamplers(smps);
    VkDescriptorSet ds = GetGraphicsDescSet(cb.buf, cb.buf, views, smps);
    if (ds == VK_NULL_HANDLE) return;
    uint32_t dyn_offs[2] = {uint32_t(cb.off), uint32_t(cb.off)};

    VkViewport vp{float(dst_x), float(dst_y + dst_h), float(dst_w), -float(dst_h), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {sc_w, sc_h}};
    vk_.cmd_set_vp(cmd_, 0, 1, &vp);
    vk_.cmd_set_sc(cmd_, 0, 1, &sc);
    vk_.cmd_bind_pipe(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pso);
    vk_.cmd_bind_ds(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_layout_, 0, 1, &ds, 2, dyn_offs);
    vk_.cmd_draw(cmd_, 3, 1, 0, 0);
    binds_ = {};
}

void VulkanBackend::ClearChannels(Target& t, const float col[4], uint8_t mask, const std::vector<VkRect2D>& rs) {
    VkPipeline pso = EnsureClearPipeline(t.vk_fmt, mask);
    if (pso == VK_NULL_HANDLE) return;
    Alloc cb = Upload(sizeof(DrawConstants), ubo_align_);
    if (!cb.cpu) return;
    std::memcpy(cb.cpu, col, 16);
    VkImageView views[4] = {dummy_2d_.view, dummy_2d_.view, dummy_2d_.view, dummy_2d_.view};
    VkSampler smps[4];
    EnsureBlitSamplers(smps);
    VkDescriptorSet ds = GetGraphicsDescSet(cb.buf, cb.buf, views, smps);
    if (ds == VK_NULL_HANDLE) return;
    uint32_t dyn_offs[2] = {uint32_t(cb.off), uint32_t(cb.off)};

    EnsureRenderPass(&t, nullptr);
    VkViewport vp{0.0f, float(t.h), float(t.w), -float(t.h), 0.0f, 1.0f};
    vk_.cmd_set_vp(cmd_, 0, 1, &vp);
    vk_.cmd_bind_pipe(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, pso);
    vk_.cmd_bind_ds(cmd_, VK_PIPELINE_BIND_POINT_GRAPHICS, gfx_layout_, 0, 1, &ds, 2, dyn_offs);
    for (const VkRect2D& r : rs) {
        vk_.cmd_set_sc(cmd_, 0, 1, &r);
        vk_.cmd_draw(cmd_, 3, 1, 0, 0);
    }
    binds_ = {};
}

void VulkanBackend::ClearTarget(Target& t, const State& s, const ClearArgs& c) {
    auto scale_rect = [&](int x0, int y0, int x1, int y1, std::vector<VkRect2D>& out) {
        float sc_x = float(t.w) / float(t.gw);
        float sc_y = float(t.h) / float(t.gh);
        int32_t lx0 = std::clamp<int32_t>(int32_t(x0 * sc_x), 0, int32_t(t.w));
        int32_t ly0 = std::clamp<int32_t>(int32_t(y0 * sc_y), 0, int32_t(t.h));
        int32_t lx1 = std::clamp<int32_t>(int32_t(x1 * sc_x), 0, int32_t(t.w));
        int32_t ly1 = std::clamp<int32_t>(int32_t(y1 * sc_y), 0, int32_t(t.h));
        // Vulkan forbids zero-area clear rects!
        if (lx1 > lx0 && ly1 > ly0) out.push_back({{lx0, ly0}, {uint32_t(lx1 - lx0), uint32_t(ly1 - ly0)}});
    };

    std::vector<VkRect2D> rs;
    if (c.count && c.rects) {
        for (uint32_t i = 0; i < c.count; ++i) {
            int32_t r[4];
            std::memcpy(r, c.rects + size_t(i) * 16, 16);
            scale_rect(r[0], r[1], r[2], r[3], rs);
        }
    } else {
        const auto& v = s.viewport;
        scale_rect(int(v.x), int(v.y), int(v.x + v.w), int(v.y + v.h), rs);
    }
    if (rs.empty()) return;

    if (t.depth) {
        EnsureRenderPass(nullptr, &t);
        VkClearAttachment ca{};
        ca.aspectMask = ((c.flags & kClearZ) ? VK_IMAGE_ASPECT_DEPTH_BIT : 0u) |
                        ((c.flags & kClearStencil) ? VK_IMAGE_ASPECT_STENCIL_BIT : 0u);
        ca.clearValue.depthStencil = {1.0f - std::clamp(c.z, 0.0f, 1.0f), c.stencil & 0xFF};
        std::vector<VkClearRect> crs;
        crs.reserve(rs.size());
        for (const auto& r : rs) crs.push_back({r, 0, 1});
        vk_.cmd_clear_att(cmd_, 1, &ca, uint32_t(crs.size()), crs.data());
    } else {
        if (LatchCpuWrite(t)) UploadTarget(t, s.rt);
        float col[4];
        Color(c.color, col);
        uint8_t mask = uint8_t((c.flags & kClearTarget) >> 4);
        if (mask == 0xF) {
            EnsureRenderPass(&t, nullptr);
            VkClearAttachment ca{};
            ca.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
            ca.colorAttachment = 0;
            std::memcpy(ca.clearValue.color.float32, col, 16);
            std::vector<VkClearRect> crs;
            crs.reserve(rs.size());
            for (const auto& r : rs) crs.push_back({r, 0, 1});
            vk_.cmd_clear_att(cmd_, 1, &ca, uint32_t(crs.size()), crs.data());
        } else {
            ClearChannels(t, col, mask, rs);
        }
    }
    t.drawn = true;
}

void VulkanBackend::Clear(const State& s, uint32_t count, const uint8_t* rects, uint32_t flags, uint32_t color, float z,
                          uint32_t stencil) {
    PerfScope perf_clear{g_perf.clear};
    Target* rt = (flags & kClearTarget) ? EnsureTarget(s.rt, false) : nullptr;
    Target* ds = (flags & (kClearZ | kClearStencil)) ? EnsureTarget(s.zs, true) : nullptr;
    ClearArgs c{count, rects, flags, color, z, stencil};
    if (rt) ClearTarget(*rt, s, c);
    if (ds) ClearTarget(*ds, s, c);
}

void VulkanBackend::CopyByDraw(Target& src_t, Target& dst_t, const CopyList& l) {
    TransitionImage(src_t.img, src_t.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    EnsureRenderPass(&dst_t, nullptr);
    float gw = src_t.gw * l.kx, gh = src_t.gh * l.ky;
    float src_sx = float(src_t.w) / gw, src_sy = float(src_t.h) / gh;
    float dst_sx = float(dst_t.w) / dst_t.gw, dst_sy = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; ++i) {
        DrawnRect r{0, 0, std::min(gw, float(dst_t.gw)), std::min(gh, float(dst_t.gh)), 0, 0};
        if (listed) r = ReadDrawnRect(l.src_rects, l.dst_points, i);
        if (r.x1 <= r.x0 || r.y1 <= r.y0) continue;
        int32_t vx = int32_t(r.dx * dst_sx), vy = int32_t(r.dy * dst_sy);
        int32_t vw = int32_t((r.x1 - r.x0) * dst_sx), vh = int32_t((r.y1 - r.y0) * dst_sy);
        if (vw <= 0 || vh <= 0 || vx >= int32_t(dst_t.w) || vy >= int32_t(dst_t.h)) continue;
        float uv[4] = {r.x0 / gw, r.y0 / gh, (r.x1 - r.x0) / gw, (r.y1 - r.y0) / gh};
        uint32_t taps = uint32_t(std::ceil(std::max(std::max(src_sx / dst_sx, src_sy / dst_sy), 1.0f) - kTapsSlack));
        Blit(src_t.srv_view, dst_t.vk_fmt, uv, {.alpha = true, .taps = taps, .mul = 1.0f, .rtv = dst_t.vk_fmt},
             uint32_t(std::max(vx, 0)), uint32_t(std::max(vy, 0)), uint32_t(vw), uint32_t(vh), dst_t.w, dst_t.h);
    }
    EndRenderPass();
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void VulkanBackend::CopyByRegion(Target& src_t, Target& dst_t, const CopyList& l) {
    TransitionImage(src_t.img, src_t.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    TransitionImage(dst_t.img, dst_t.layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    float dst_sx = float(dst_t.w) / dst_t.gw, dst_sy = float(dst_t.h) / dst_t.gh;
    bool listed = l.count && l.src_rects;
    uint32_t n = listed ? l.count : 1;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t sx = 0, sy = 0, sw = std::min(src_t.w, dst_t.w), sh = std::min(src_t.h, dst_t.h);
        uint32_t dx = 0, dy = 0;
        if (listed) {
            GuestRect r = ReadGuestRect(l.src_rects, i);
            uint32_t x0 = uint32_t(uint32_t(r.left) * dst_sx);
            uint32_t y0 = uint32_t(uint32_t(r.top) * dst_sy);
            uint32_t x1 = std::min(uint32_t(uint32_t(r.right) * dst_sx), src_t.w);
            uint32_t y1 = std::min(uint32_t(uint32_t(r.bottom) * dst_sy), src_t.h);
            if (x1 <= x0 || y1 <= y0) continue;
            sx = x0; sy = y0; sw = x1 - x0; sh = y1 - y0;
            dx = x0; dy = y0;
            if (l.dst_points) {
                GuestPoint p = ReadGuestPoint(l.dst_points, i);
                dx = uint32_t(uint32_t(p.x) * dst_sx);
                dy = uint32_t(uint32_t(p.y) * dst_sy);
            }
        }
        if (dx >= dst_t.w || dy >= dst_t.h) continue;
        sw = std::min(sw, dst_t.w - dx);
        sh = std::min(sh, dst_t.h - dy);
        if (!sw || !sh) continue;
        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.srcOffset = {int32_t(sx), int32_t(sy), 0};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        ic.dstOffset = {int32_t(dx), int32_t(dy), 0};
        ic.extent = {sw, sh, 1};
        vk_.cmd_copy_img(cmd_, src_t.img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, dst_t.img,
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
    }
    dst_t.drawn = true;
    bound_rt_ = bound_ds_ = nullptr;
}

void VulkanBackend::Copy(const Surface& src, const Surface& dst, uint32_t count, uint32_t src_rects,
                         uint32_t dst_points, float src_kx, float src_ky) {
    PerfScope perf_copy{g_perf.copy};
    Target* src_t = FindTarget(src, false);
    if (!src_t || !src_t->drawn) {
        if (!CopySurfaceMemory(src, dst, count, src_rects, dst_points)) {
            LOG_FIRST(8, "vulkan: CopyRects %08X to %08X skipped", src.data, dst.data);
        } else if (Target* dst_t = FindTarget(dst, false)) {
            UploadTarget(*dst_t, dst);
        }
        return;
    }
    Target* dst_t = EnsureTarget(dst, false);
    if (!dst_t || src_t == dst_t) return;
    CopyList l{count, src_rects, dst_points, src_kx, src_ky};
    if (src_t->vk_fmt != dst_t->vk_fmt || src_kx != 1.0f || src_ky != 1.0f) {
        CopyByDraw(*src_t, *dst_t, l);
        return;
    }
    CopyByRegion(*src_t, *dst_t, l);
}

// --- Readbacks (Shrink, Sync, SyncLate / DeliverLate / RecordLate) ---

VulkanBackend::ShrinkTex VulkanBackend::Shrink(VkImage src_img, VkImageView src_view, VkImageLayout& src_layout,
                                               uint32_t w, uint32_t h, VkImage reuse_img, VkImageView reuse_view,
                                               VkImageLayout reuse_layout, uint32_t taps, float mul) {
    g_perf.shrinks++;
    ShrinkTex out{};
    if (reuse_img != VK_NULL_HANDLE && reuse_view != VK_NULL_HANDLE) {
        out.img = reuse_img;
        out.view = reuse_view;
        out.layout = reuse_layout;
        out.owned = false;
    } else {
        if (!CreateImage(w, h, 1, 1, 1, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_TYPE_2D, 0,
                         VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT, out.img, out.mem)) {
            return {};
        }
        out.view = CreateImageView(out.img, VK_IMAGE_VIEW_TYPE_2D, VK_FORMAT_B8G8R8A8_UNORM, VK_IMAGE_ASPECT_COLOR_BIT);
        out.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        out.owned = true;
    }

    TransitionImage(src_img, src_layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    TransitionImage(out.img, out.layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);

    VkRenderPass rp = GetRenderPass(VK_FORMAT_B8G8R8A8_UNORM, VK_FORMAT_UNDEFINED);
    VkFramebuffer fb = GetFramebuffer(rp, out.view, VK_NULL_HANDLE, w, h);
    EnsureRawRenderPass(rp, fb, w, h);
    float uv[4] = {0, 0, 1, 1};
    Blit(src_view, VK_FORMAT_B8G8R8A8_UNORM, uv, {.alpha = true, .taps = taps, .mul = mul}, 0, 0, w, h, w, h);
    EndRenderPass();
    TransitionImage(out.img, out.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    return out;
}

bool VulkanBackend::ReadBackImage(VkImage img, VkImageLayout& layout, uint32_t w, uint32_t h,
                                  std::vector<uint8_t>& out) {
    uint64_t bytes = uint64_t(w) * h * 4;
    if (rb_buf_ == VK_NULL_HANDLE || rb_cap_ < bytes) {
        if (rb_buf_ != VK_NULL_HANDLE || rb_mem_ != VK_NULL_HANDLE) {
            CurrentFrame().garbage.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, rb_buf_, rb_mem_, VK_NULL_HANDLE});
            rb_buf_ = VK_NULL_HANDLE;
            rb_mem_ = VK_NULL_HANDLE;
            rb_map_ = nullptr;
            rb_cap_ = 0;
        }
        if (!CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          rb_buf_, rb_mem_, &rb_map_, &rb_coherent_)) {
            return false;
        }
        rb_cap_ = bytes;
    }
    TransitionImage(img, layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {w, h, 1};
    vk_.cmd_copy_img_to_buf(cmd_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf_, 1, &bic);
    Flush();
    if (!rb_coherent_) {
        VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, rb_mem_, 0, VK_WHOLE_SIZE};
        vk_.inv_mem_ranges(dev_, 1, &mr);
    }
    out.resize(size_t(bytes));
    std::memcpy(out.data(), rb_map_, size_t(bytes));
    return true;
}

void VulkanBackend::Sync(uint32_t data, uint32_t size) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || !it->second.drawn || TargetStale(data)) return;
    if (size && it->second.bytes > size) return;
    PerfScope perf_sync{g_perf.sync};
    g_perf.syncs++;
    Target& t = it->second;

    VkImage src_img = t.img;
    VkImageLayout src_layout = t.layout;
    bool used_down = false;
    if (t.w != t.gw || t.h != t.gh || t.vk_fmt != VK_FORMAT_B8G8R8A8_UNORM) {
        if (sync_down_img_ != VK_NULL_HANDLE && (sync_down_w_ != t.gw || sync_down_h_ != t.gh)) {
            InvalidateFramebuffersForView(sync_down_view_);
            CurrentFrame().garbage.push_back(
                {sync_down_img_, sync_down_view_, VK_NULL_HANDLE, sync_down_mem_, VK_NULL_HANDLE});
            sync_down_img_ = VK_NULL_HANDLE;
            sync_down_view_ = VK_NULL_HANDLE;
            sync_down_mem_ = VK_NULL_HANDLE;
            sync_down_layout_ = VK_IMAGE_LAYOUT_UNDEFINED;
            sync_down_w_ = sync_down_h_ = 0;
        }
        ShrinkTex sh = Shrink(t.img, t.srv_view, t.layout, t.gw, t.gh, sync_down_img_, sync_down_view_,
                              sync_down_layout_);
        if (sh.img == VK_NULL_HANDLE) return;
        if (sh.owned) {
            sync_down_img_ = sh.img;
            sync_down_mem_ = sh.mem;
            sync_down_view_ = sh.view;
            sync_down_w_ = t.gw;
            sync_down_h_ = t.gh;
        }
        sync_down_layout_ = sh.layout;
        src_img = sync_down_img_;
        src_layout = sync_down_layout_;
        used_down = true;
    }
    std::vector<uint8_t> px;
    bool ok = ReadBackImage(src_img, src_layout, t.gw, t.gh, px);
    if (used_down) {
        sync_down_layout_ = src_layout;
    } else {
        t.layout = src_layout;
    }
    if (!ok) return;

    uint32_t pitch = GuestPitch(t.gw);
    uint8_t* guest = static_cast<uint8_t*>(kernel::HostPtr(data));
    for (uint32_t y = 0; y < t.gh; ++y) std::memcpy(guest + size_t(y) * pitch, &px[size_t(y) * t.gw * 4], t.gw * 4);
    t.read = std::move(px);
    t.drawn = false;
    t.sig = MemSig(t.data, t.bytes);
}

void VulkanBackend::SyncLate(uint32_t data, uint32_t size) {
    if (!DeliverLate(data, size)) Sync(data, size);
    RecordLate(data);
}

bool VulkanBackend::DeliverLate(uint32_t data, uint32_t size) {
    std::lock_guard<std::mutex> lock(late_lock_);
    auto it = late_.find(data);
    if (it == late_.end()) return false;
    Late& l = it->second;
    uint32_t pitch = GuestPitch(l.gw);
    uint64_t copy_bytes = uint64_t(pitch) * l.gh;
    if (!l.gw || !l.gh || (size && copy_bytes > size)) return false;
    uint64_t done = GetCompletedValue();
    uint64_t now = presents_seen_.load();
    int best = -1;
    for (int i = 0; i < kFrames; ++i) {
        bool finished = l.fence[i] && l.fence[i] <= done;
        bool recent = now - l.frame[i] <= uint64_t(kFrames) + 1;
        bool newest = best < 0 || l.fence[i] > l.fence[best];
        if (finished && recent && newest) best = i;
    }
    if (best < 0) return false;
    if (l.fence[best] > l.delivered && l.rb_map[best]) {
        if (!l.rb_coherent[best]) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, l.rb_mem[best], 0, VK_WHOLE_SIZE};
            vk_.inv_mem_ranges(dev_, 1, &mr);
        }
        uint8_t* dst = static_cast<uint8_t*>(kernel::HostPtr(data));
        for (uint32_t y = 0; y < l.gh; ++y) {
            std::memcpy(dst + size_t(y) * pitch, l.rb_map[best] + size_t(y) * l.row_pitch, l.gw * 4);
        }
        l.delivered = l.fence[best];
    }
    return true;
}

void VulkanBackend::CancelLateRange(uint32_t va, uint32_t size) {
    if (!va || !size) return;
    std::lock_guard<std::mutex> lock(late_lock_);
    for (auto& [addr, l] : late_) {
        uint32_t l_bytes = std::max<uint32_t>(1u, GuestPitch(l.gw) * l.gh);
        if (RangesOverlap(addr, l_bytes, va, size)) {
            for (int i = 0; i < kFrames; ++i) l.fence[i] = 0;
            l.delivered = 0;
        }
    }
}

void VulkanBackend::InvalidateRange(uint32_t va, uint32_t size) {
    if (!va || !size) return;
    {
        std::lock_guard<std::mutex> lock(late_lock_);
        auto& g = CurrentFrame().garbage;
        for (auto it = late_.begin(); it != late_.end();) {
            uint32_t l_bytes = std::max<uint32_t>(1u, GuestPitch(it->second.gw) * it->second.gh);
            if (RangesOverlap(it->first, l_bytes, va, size)) {
                for (int i = 0; i < kFrames; ++i) {
                    if (it->second.rb[i] != VK_NULL_HANDLE) {
                        g.push_back(
                            {VK_NULL_HANDLE, VK_NULL_HANDLE, it->second.rb[i], it->second.rb_mem[i], VK_NULL_HANDLE});
                    }
                }
                if (it->second.down_img != VK_NULL_HANDLE) {
                    InvalidateFramebuffersForView(it->second.down_view);
                    g.push_back(
                        {it->second.down_img, it->second.down_view, VK_NULL_HANDLE, it->second.down_mem, VK_NULL_HANDLE});
                }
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

void VulkanBackend::ResetLate(Late& l, const Target& t) {
    auto& g = CurrentFrame().garbage;
    for (int i = 0; i < kFrames; ++i) {
        if (l.rb[i] != VK_NULL_HANDLE) g.push_back({VK_NULL_HANDLE, VK_NULL_HANDLE, l.rb[i], l.rb_mem[i], VK_NULL_HANDLE});
    }
    if (l.down_img != VK_NULL_HANDLE) {
        InvalidateFramebuffersForView(l.down_view);
        g.push_back({l.down_img, l.down_view, VK_NULL_HANDLE, l.down_mem, VK_NULL_HANDLE});
    }
    l = Late{};
    l.gw = t.gw;
    l.gh = t.gh;
}

void VulkanBackend::RecordLate(uint32_t data) {
    auto it = targets_.find(TargetMapKey(data, false));
    if (it == targets_.end() || TargetStale(data)) return;
    Target& t = it->second;
    PerfScope perf_sync{g_perf.sync};
    g_perf.lates++;
    t.sig = MemSig(t.data, t.bytes);
    t.read.clear();
    std::lock_guard<std::mutex> lock(late_lock_);
    Late& l = late_[data];
    if (l.gw != t.gw || l.gh != t.gh) ResetLate(l, t);
    uint32_t slot = l.next;
    if (l.fence[slot] > GetCompletedValue()) return;

    VkImage src_img = t.img;
    if (t.w != t.gw || t.h != t.gh || t.vk_fmt != VK_FORMAT_B8G8R8A8_UNORM) {
        ShrinkTex sh = Shrink(t.img, t.srv_view, t.layout, t.gw, t.gh, l.down_img, l.down_view, l.down_layout);
        if (sh.img == VK_NULL_HANDLE) return;
        if (sh.owned) {
            l.down_img = sh.img;
            l.down_mem = sh.mem;
            l.down_view = sh.view;
        }
        l.down_layout = sh.layout;
        src_img = l.down_img;
    } else {
        TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    }

    uint64_t bytes = uint64_t(t.gw) * t.gh * 4;
    if (l.rb[slot] == VK_NULL_HANDLE) {
        if (!CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                          VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                              VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                          l.rb[slot], l.rb_mem[slot], &l.rb_map[slot], &l.rb_coherent[slot])) {
            return;
        }
        l.rb_size[slot] = bytes;
    }
    VkBufferImageCopy bic{};
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {t.gw, t.gh, 1};
    vk_.cmd_copy_img_to_buf(cmd_, src_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, l.rb[slot], 1, &bic);
    l.row_pitch = t.gw * 4;
    l.fence[slot] = fence_value_ + 1;
    l.frame[slot] = presents_;
    l.next = (slot + 1) % kFrames;
}

// --- Present, Gamma, Resize, ImGui, Settings ---

void VulkanBackend::SetGamma(const uint8_t* ramp) {
    std::memcpy(ramp_, ramp, sizeof(ramp_));
    ramp_dirty_ = true;
}

void VulkanBackend::UploadGammaRamp() {
    ramp_dirty_ = false;
    Alloc a = Upload(256 * 4, 16);
    if (!a.cpu) return;
    const float host_gamma = std::clamp(gpu::g_host_gamma.load(std::memory_order_relaxed), 1.0f, 3.0f);
    host_gamma_applied_ = host_gamma;
    const bool host_identity = std::fabs(host_gamma - 1.0f) < 1.0e-3f;
    const auto boost = [host_gamma, host_identity](uint8_t v) -> uint8_t {
        if (host_identity) return v;
        const float x = float(v) * (1.0f / 255.0f);
        const float y = std::pow(x, 1.0f / host_gamma);
        return uint8_t(std::clamp(long(std::lround(y * 255.0f)), 0L, 255L));
    };
    bool identity = host_identity;
    for (int i = 0; i < 256; ++i) {
        uint8_t* p = a.cpu + i * 4;
        const uint8_t r = boost(ramp_[i]);
        const uint8_t g = boost(ramp_[256 + i]);
        const uint8_t b = boost(ramp_[512 + i]);
        p[0] = b;
        p[1] = g;
        p[2] = r;
        p[3] = 255;
        if (host_identity) identity &= (r == i && g == i && b == i);
    }
    gamma_ = !identity;
    TransitionImage(lut_img_, lut_layout_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    VkBufferImageCopy bic{};
    bic.bufferOffset = a.off;
    bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    bic.imageExtent = {256, 1, 1};
    vk_.cmd_copy_buf_to_img(cmd_, a.buf, lut_img_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bic);
    TransitionImage(lut_img_, lut_layout_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
}

void VulkanBackend::ResizeSwap() {
    auto* win = static_cast<SDL_Window*>(app::Window());
    if (!win) return;
    if (SDL_GetWindowFlags(win) & SDL_WINDOW_MINIMIZED) return;
    int w = 0, h = 0;
    SDL_GetWindowSizeInPixels(win, &w, &h);
    if (w <= 0 || h <= 0) return;
    const app::Settings& cfg = app::Get();
    bool mode_changed = (cfg.present_mode != last_present_mode_req_);
    bool hz_changed =
        ((cfg.present_mode == app::PresentMode::Auto || cfg.present_mode == app::PresentMode::VSync) &&
         (app::DisplayRefreshHz() != last_display_hz_ || cfg.fps_cap != last_fps_cap_req_));
    if (!swapchain_dirty_ && !mode_changed && !hz_changed && uint32_t(w) == bb_w_ && uint32_t(h) == bb_h_) return;
    LOGR("vulkan: ResizeSwap w=%d h=%d bb=%ux%u dirty=%d mode=%d hz=%d hz_now=%u hz_last=%u", w, h, bb_w_, bb_h_,
         int(swapchain_dirty_), int(mode_changed), int(hz_changed), app::DisplayRefreshHz(), last_display_hz_);

    Flush();
    vk_.dev_wait_idle(dev_);
    if (!CreateSwapchain(uint32_t(w), uint32_t(h))) return;
    if (imgui_inited_) ImGui_ImplVulkan_SetMinImageCount(uint32_t(std::max<size_t>(2, swap_images_.size())));
    // ApplySettings() after presentation detects the changed extents and safely
    // releases scene targets, updates coordinate scales, and prewarms the upscaler.
    // Defer this even on an acquire retry, which can still hold a front Target*.
}

void VulkanBackend::BlitFrame(Target& t, uint32_t bi) {
    TransitionImage(t.img, t.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    EnsureRawRenderPass(present_rp_, swap_fbs_[bi], bb_w_, bb_h_);
    float uv[4] = {0, 0, 1, 1};
    Blit(t.srv_view, swap_fmt_, uv, {.gamma = gamma_, .rtv = swap_fmt_}, vp_x_, vp_y_, vp_w_, vp_h_, bb_w_, bb_h_);
    EndRenderPass();
}

void VulkanBackend::RenderUi(uint32_t bi) {
    if (!imgui_inited_) return;
    std::lock_guard<std::recursive_mutex> lock(app::UiLock());
    // Render-thread-safe ImGui frame: NEVER call ImGui_ImplSDL3_NewFrame() off the main thread!
    ImGuiIO& io = ImGui::GetIO();
    io.DisplaySize = ImVec2(float(bb_w_), float(bb_h_));
    io.DisplayFramebufferScale = ImVec2(1.0f, 1.0f);
    auto now = PerfClock::now();
    float dt = has_ui_tp_ ? float(std::chrono::duration<double>(now - last_ui_tp_).count()) : (1.0f / 60.0f);
    last_ui_tp_ = now;
    has_ui_tp_ = true;
    io.DeltaTime = std::clamp(dt, 1.0f / 1000.0f, 0.25f);

    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    if (app::kGame.ui) app::kGame.ui(fps_);
    ImGui::Render();

    ImDrawData* dd = ImGui::GetDrawData();
    if (!dd || dd->CmdListsCount == 0) return;
    EnsureRawRenderPass(present_rp_, swap_fbs_[bi], bb_w_, bb_h_);
    ImGui_ImplVulkan_RenderDrawData(dd, cmd_);
    EndRenderPass();
}

void VulkanBackend::DrawFrame(Target* t, uint32_t bi) {
    EndRenderPass();
    VkImage bb = swap_images_[bi];
    VkImageLayout bb_layout = VK_IMAGE_LAYOUT_UNDEFINED;

    // Clear full swapchain backbuffer to opaque black (gives crisp letterbox bars on Steam Deck 1280x800 16:10!)
    TransitionImage(bb, bb_layout, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
    VkClearColorValue black{{0.0f, 0.0f, 0.0f, 1.0f}};
    VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk_.cmd_clear_color(cmd_, bb, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &black, 1, &rng);
    TransitionImage(bb, bb_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);

    bool upscaled = false;
    if (t) {
        if (Upscaler* u = g_upscaler.load(std::memory_order_acquire); u && upscaler_inited_) {
            if (!frame_jitter_latched_) {
                frame_camera_ = has_queued_camera_ ? queued_camera_ : QueryCamera();
                frame_jitter_active_ = false;
                frame_jitter_x_ = frame_jitter_y_ = 0.0f;
            }
            UpscalerFrameDesc fd{};
            fd.cmd_list = reinterpret_cast<void*>(cmd_);
            fd.front_res = reinterpret_cast<void*>(t->img);
            fd.front_view = reinterpret_cast<void*>(t->srv_view);
            uint32_t front_st = uint32_t(t->layout);
            fd.front_state = &front_st;
            fd.front_fmt = uint32_t(t->vk_fmt);
            uint32_t bb_st = uint32_t(bb_layout);
            uint32_t lut_st = uint32_t(lut_layout_);
            fd.backbuffer_res = reinterpret_cast<void*>(bb);
            fd.backbuffer_state = &bb_st;
            fd.backbuffer_rtv_ptr = size_t(swap_fbs_[bi]);
            fd.lut_res = reinterpret_cast<void*>(lut_img_);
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
            t->layout = static_cast<VkImageLayout>(front_st);
            bb_layout = static_cast<VkImageLayout>(bb_st);
            lut_layout_ = static_cast<VkImageLayout>(lut_st);
            TransitionImage(bb, bb_layout, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
        }
        if (!upscaled) BlitFrame(*t, bi);
    }

    RenderUi(bi);

    // Automated CLI backbuffer capture trigger (--capture-bmp / --capture-at-gframe / --capture-after-3d-frames / --capture-after-frames / --capture-exit)
    if (!cli_cap_bmp_.empty() && !cli_cap_done_) {
        bool fire = false;
        CameraFrameData cap_cam{};
        if (cli_cap_after_3d_frames_ > 0) {
            cap_cam = frame_jitter_latched_ ? frame_camera_ : (has_queued_camera_ ? queued_camera_ : QueryCamera());
            if (cap_cam.is_3d_gameplay) {
                ++cli_cap_3d_frames_seen_;
                cli_cap_3d_ms_seen_ += double(cap_cam.dt_ms);
                if (cli_cap_3d_frames_seen_ >= cli_cap_after_3d_frames_ && cli_cap_3d_ms_seen_ >= cli_cap_min_3d_ms_) {
                    fire = true;
                }
            }
        } else if (cli_cap_at_gframe_ > 0) {
            cap_cam = frame_jitter_latched_ ? frame_camera_ : (has_queued_camera_ ? queued_camera_ : QueryCamera());
            if (cap_cam.guest_frame >= cli_cap_at_gframe_) fire = true;
        } else if (cli_cap_after_frames_ > 0) {
            if (presents_ >= cli_cap_after_frames_) fire = true;
        } else if (presents_ >= 90) {
            fire = true;
        }
        if (fire) {
            cli_cap_done_ = true;
            cli_cap_done_frame_ = presents_;
            LOGR("vulkan: capture triggered (presents=%llu 3d_frames=%llu gframe=%u session=%u level=%s cam=%.1f,%.1f,%.1f shaders=%zu)",
                 (unsigned long long)presents_, (unsigned long long)cli_cap_3d_frames_seen_, cap_cam.guest_frame,
                 cap_cam.session, cap_cam.level_path.c_str(), cap_cam.cam_pos[0], cap_cam.cam_pos[1],
                 cap_cam.cam_pos[2], shader_mods_.size());
            RequestBackbufferCapture(cli_cap_bmp_);
        }
    } else if (cli_cap_done_ && cli_cap_exit_ && !cli_cap_exit_posted_ && presents_ >= cli_cap_done_frame_ + 4) {
        cli_cap_exit_posted_ = true;
        SDL_Event qev{};
        qev.type = SDL_EVENT_QUIT;
        SDL_PushEvent(&qev);
    }

    if (std::filesystem::path bb_cap; TakeBackbufferCapture(bb_cap)) {
        uint64_t bytes = uint64_t(bb_w_) * bb_h_ * 4;
        VkBuffer rb = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint8_t* p = nullptr;
        bool coherent = false;
        if (CreateBuffer(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                             VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                         rb, mem, &p, &coherent)) {
            TransitionImage(bb, bb_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);
            VkBufferImageCopy bic{};
            bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            bic.imageExtent = {bb_w_, bb_h_, 1};
            vk_.cmd_copy_img_to_buf(cmd_, bb, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb, 1, &bic);
            pending_bb_cap_ = {std::move(bb_cap), rb, mem, p, coherent, bb_w_, bb_h_};
        }
    }

    TransitionImage(bb, bb_layout, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR, VK_IMAGE_ASPECT_COLOR_BIT);
}

void VulkanBackend::Present(const Surface& front) {
    PerfScope perf_present{g_perf.present};
    ResizeSwap();
    Target* t = EnsureTarget(front, false);
    if (t && LatchCpuWrite(*t)) UploadTarget(*t, front);
    {
        const float host_gamma = std::clamp(gpu::g_host_gamma.load(std::memory_order_relaxed), 1.0f, 3.0f);
        if (std::fabs(host_gamma - host_gamma_applied_) > 1.0e-3f) ramp_dirty_ = true;
    }
    if (ramp_dirty_) UploadGammaRamp();
    TransitionImage(lut_img_, lut_layout_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_ASPECT_COLOR_BIT);

    uint32_t slot = uint32_t(frame_ % kFrames);
    uint32_t bi = 0;
    VkResult ar = VK_SUCCESS;
    {
        PerfScope perf_acq{g_perf.swap};
        ar = vk_.acquire_next_image(dev_, swapchain_, UINT64_MAX, img_avail_sems_[slot], VK_NULL_HANDLE, &bi);
        if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
            swapchain_dirty_ = true;
            ResizeSwap();
            ar = vk_.acquire_next_image(dev_, swapchain_, UINT64_MAX, img_avail_sems_[slot], VK_NULL_HANDLE, &bi);
        }
    }
    if (ar != VK_SUCCESS && ar != VK_SUBOPTIMAL_KHR) {
        Submit(false);
        present_fence_[presents_ % (kFrames + 1)].store(fence_value_);
        DeliverReports();
        frame_jitter_latched_ = false;
        has_queued_camera_ = false;
        presents_++;
        presents_seen_.store(presents_);
        frame_++;
        ResetFrame();
        return;
    }
    swap_acquired_ = true;
#ifndef __ANDROID__
    if (ar == VK_SUBOPTIMAL_KHR) swapchain_dirty_ = true;
#else
    // Mali returns SUBOPTIMAL whenever the swapchain preTransform differs from the surface rotation, but an
    // identity swapchain still presents correctly; rebuilding it every frame would tank performance.
    (void)0;
#endif

    DrawFrame(t, bi);
    if (ts_pool_ != VK_NULL_HANDLE && ts_started_) {
        vk_.cmd_write_ts(cmd_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, ts_pool_, slot * 2u + 1u);
        ts_started_ = false;
        frames_[slot].ts_valid = true;
    }
    uint64_t cur_upload_used = CurrentFrame().used;
    SubmitPresent(bi);
    present_fence_[presents_ % (kFrames + 1)].store(fence_value_);
    DeliverReports();

    auto perf_swap = PerfClock::now();
    VkPresentInfoKHR pi{VK_STRUCTURE_TYPE_PRESENT_INFO_KHR};
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &render_done_sems_[bi];
    pi.swapchainCount = 1;
    pi.pSwapchains = &swapchain_;
    pi.pImageIndices = &bi;
    VkResult pr = vk_.queue_present(queue_, &pi);
    g_perf.swap += PerfMs(perf_swap);
#ifndef __ANDROID__
    if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) swapchain_dirty_ = true;
#else
    if (pr == VK_ERROR_OUT_OF_DATE_KHR) swapchain_dirty_ = true;
#endif

    // Complete any pending backbuffer BMP capture after GPU finishes the submitted frame
    if (pending_bb_cap_.buf != VK_NULL_HANDLE) {
        WaitTimeline(fence_value_);
        if (!pending_bb_cap_.coherent) {
            VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, pending_bb_cap_.mem, 0, VK_WHOLE_SIZE};
            vk_.inv_mem_ranges(dev_, 1, &mr);
        }
        size_t bytes = size_t(pending_bb_cap_.w) * pending_bb_cap_.h * 4;
        std::vector<uint8_t> px(pending_bb_cap_.map, pending_bb_cap_.map + bytes);
        bool swizzle_rb = (swap_fmt_ == VK_FORMAT_R8G8B8A8_UNORM || swap_fmt_ == VK_FORMAT_R8G8B8A8_SRGB);
        bool ok = WriteBmp32(pending_bb_cap_.path, pending_bb_cap_.w, pending_bb_cap_.h, px, swizzle_rb);
        LOGR("vulkan: backbuffer capture %s (%ux%u, %s)", pending_bb_cap_.path.string().c_str(), pending_bb_cap_.w,
             pending_bb_cap_.h, ok ? "ok" : "failed");
        vk_.destroy_buf(dev_, pending_bb_cap_.buf, nullptr);
        vk_.free_mem(dev_, pending_bb_cap_.mem, nullptr);
        pending_bb_cap_ = {};
    }

    // Vulkan FIFO always waits 1 vblank: ONLY enable VSync pacing when FIFO AND display Hz matches fps_cap!
    // Keeps exact 60 FPS on 90 Hz Steam Deck OLED / 120-240 Hz monitors via app::Pace().
    const app::Settings& cfg = app::Get();
    uint32_t hz = app::DisplayRefreshHz();
    uint32_t cap = cfg.fps_cap == app::kFpsCapRefresh ? hz : cfg.fps_cap;
    bool vsync_paces = (active_present_mode_ == VK_PRESENT_MODE_FIFO_KHR) && (pr == VK_SUCCESS || pr == VK_SUBOPTIMAL_KHR) &&
                       (cap == 0 || (hz > 0 && std::fabs(double(hz) - double(cap)) <= 1.5));
    app::SetVsyncPacingActive(vsync_paces);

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

void VulkanBackend::CountFps() {
    fps_n_++;
    auto now = PerfClock::now();
    double el = std::chrono::duration<double>(now - fps_t_).count();
    if (el >= 0.5) {
        fps_ = fps_n_ / el;
        fps_n_ = 0;
        fps_t_ = now;
    }
}

void VulkanBackend::ApplySettings() {
    if (g_cache_reset_requested.exchange(false, std::memory_order_acq_rel)) ResetCaches();
    if (texturedumper::Update()) ReleasePackTextures();
    uint32_t want_rw = 0, want_rh = 0, want_vpx = 0, want_vpy = 0, want_vpw = 0, want_vph = 0;
    ComputeRenderExtents(want_rw, want_rh, want_vpx, want_vpy, want_vpw, want_vph);
    const app::Settings& s = app::Get();
    bool size_changed = (want_rw != render_w_ || want_rh != render_h_ || want_vpw != vp_w_ || want_vph != vp_h_ ||
                         want_vpx != vp_x_ || want_vpy != vp_y_);
    bool mode_changed = (s.upscaler != last_upscaler_mode_ || s.upscale_quality != last_upscale_quality_ ||
                         s.aspect_correct_render != last_aspect_correct_);
    if (size_changed || mode_changed) {
        Flush();
        if (size_changed) {
            while (!targets_.empty()) ReleaseTarget(targets_.begin());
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
            u->Prewarm(reinterpret_cast<void*>(cmd_), render_w_, render_h_, vp_w_, vp_h_);
        }
        bound_rt_ = bound_ds_ = nullptr;
        LOGR("vulkan: resized render=%ux%u -> vp=%ux%u (bb=%ux%u, upscaler=%u, quality=%u)", render_w_, render_h_,
             vp_w_, vp_h_, bb_w_, bb_h_, uint32_t(s.upscaler), uint32_t(s.upscale_quality));
    }
}

}  // namespace

std::unique_ptr<Backend> CreateBackend() { return std::make_unique<VulkanBackend>(); }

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
