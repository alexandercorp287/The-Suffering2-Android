#include "gpu/texture.h"

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "core/log.h"
#include "kernel/kernel.h"

namespace gpu {

namespace {
std::atomic<int64_t> g_last_3d_draw_ns{0};
int64_t SteadyNowNs() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
}  // namespace

void Note3DDraw() { g_last_3d_draw_ns.store(SteadyNowNs(), std::memory_order_relaxed); }
bool Is3DGameplayActive() {
    int64_t last = g_last_3d_draw_ns.load(std::memory_order_relaxed);
    return last != 0 && SteadyNowNs() - last < 800000000ll;
}

namespace {

const FormatInfo kUnknown{"unknown", 32, false, false, false, Host::None};

struct Entry {
    uint32_t id;
    FormatInfo info;
};

// console texture formats (XDK D3DFORMAT values) and how they reach the host
Entry kFormats[] = {
    {0x00, {"L8", 8, true, false, false, Host::BGRA8}},
    {0x01, {"AL8", 8, true, false, false, Host::BGRA8}},
    {0x02, {"A1R5G5B5", 16, true, false, false, Host::BGRA8}},
    {0x03, {"X1R5G5B5", 16, true, false, false, Host::BGRA8}},
    {0x04, {"A4R4G4B4", 16, true, false, false, Host::BGRA8}},
    {0x05, {"R5G6B5", 16, true, false, false, Host::BGRA8}},
    {0x06, {"A8R8G8B8", 32, true, false, false, Host::BGRA8}},
    {0x07, {"X8R8G8B8", 32, true, false, false, Host::BGRA8}},
    {0x0B, {"P8", 8, true, false, false, Host::BGRA8}},
    {0x0C, {"DXT1", 8, false, true, false, Host::BC1}},
    {0x0E, {"DXT3", 16, false, true, false, Host::BC2}},
    {0x0F, {"DXT5", 16, false, true, false, Host::BC3}},
    {0x10, {"LIN_A1R5G5B5", 16, false, false, false, Host::BGRA8}},
    {0x11, {"LIN_R5G6B5", 16, false, false, false, Host::BGRA8}},
    {0x12, {"LIN_A8R8G8B8", 32, false, false, false, Host::BGRA8}},
    {0x13, {"LIN_L8", 8, false, false, false, Host::BGRA8}},
    {0x16, {"LIN_R8B8", 16, false, false, false, Host::BGRA8}},
    {0x17, {"LIN_G8B8", 16, false, false, false, Host::BGRA8}},
    {0x19, {"A8", 8, true, false, false, Host::BGRA8}},
    {0x1A, {"A8L8", 16, true, false, false, Host::BGRA8}},
    {0x1B, {"LIN_AL8", 8, false, false, false, Host::BGRA8}},
    {0x1C, {"LIN_X1R5G5B5", 16, false, false, false, Host::BGRA8}},
    {0x1D, {"LIN_A4R4G4B4", 16, false, false, false, Host::BGRA8}},
    {0x1E, {"LIN_X8R8G8B8", 32, false, false, false, Host::BGRA8}},
    {0x1F, {"LIN_A8", 8, false, false, false, Host::BGRA8}},
    {0x20, {"LIN_A8L8", 16, false, false, false, Host::BGRA8}},
    {0x24, {"YUY2", 16, false, false, false, Host::BGRA8}},
    {0x25, {"UYVY", 16, false, false, false, Host::BGRA8}},
    {0x27, {"L6V5U5", 16, true, false, false, Host::BGRA8}},
    {0x28, {"V8U8", 16, true, false, false, Host::BGRA8}},
    {0x29, {"R8B8", 16, true, false, false, Host::BGRA8}},
    {0x2A, {"D24S8", 32, true, false, true, Host::R32F}},
    {0x2B, {"F24S8", 32, true, false, true, Host::R32F}},
    {0x2C, {"D16", 16, true, false, true, Host::R32F}},
    {0x2D, {"F16", 16, true, false, true, Host::R32F}},
    {0x2E, {"LIN_D24S8", 32, false, false, true, Host::R32F}},
    {0x2F, {"LIN_F24S8", 32, false, false, true, Host::R32F}},
    {0x30, {"LIN_D16", 16, false, false, true, Host::R32F}},
    {0x31, {"LIN_F16", 16, false, false, true, Host::R32F}},
    {0x32, {"L16", 16, true, false, false, Host::BGRA8}},
    {0x33, {"V16U16", 32, true, false, false, Host::BGRA8}},
    {0x35, {"LIN_L16", 16, false, false, false, Host::BGRA8}},
    {0x36, {"LIN_V16U16", 32, false, false, false, Host::BGRA8}},
    {0x37, {"LIN_L6V5U5", 16, false, false, false, Host::BGRA8}},
    {0x38, {"R5G5B5A1", 16, true, false, false, Host::BGRA8}},
    {0x39, {"R4G4B4A4", 16, true, false, false, Host::BGRA8}},
    {0x3A, {"A8B8G8R8", 32, true, false, false, Host::BGRA8}},
    {0x3B, {"B8G8R8A8", 32, true, false, false, Host::BGRA8}},
    {0x3C, {"R8G8B8A8", 32, true, false, false, Host::BGRA8}},
    {0x3D, {"LIN_R5G5B5A1", 16, false, false, false, Host::BGRA8}},
    {0x3E, {"LIN_R4G4B4A4", 16, false, false, false, Host::BGRA8}},
    {0x3F, {"LIN_A8B8G8R8", 32, false, false, false, Host::BGRA8}},
    {0x40, {"LIN_B8G8R8A8", 32, false, false, false, Host::BGRA8}},
    {0x41, {"LIN_R8G8B8A8", 32, false, false, false, Host::BGRA8}},
};

uint32_t Log2(uint32_t v) {
    uint32_t n = 0;
    while ((1u << n) < v) n++;
    return n;
}

// Morton order: bits of x, y and z interleave from the lowest, an axis drops out once its size is used up
void SwizzleMasks(uint32_t w, uint32_t h, uint32_t d, uint32_t& mx, uint32_t& my, uint32_t& mz) {
    mx = my = mz = 0;
    uint32_t bit = 1, lx = Log2(w), ly = Log2(h), lz = Log2(d);
    for (uint32_t i = 0; bit && (i < lx || i < ly || i < lz); i++) {
        if (i < lx) {
            mx |= bit;
            bit <<= 1;
        }
        if (i < ly) {
            my |= bit;
            bit <<= 1;
        }
        if (i < lz) {
            mz |= bit;
            bit <<= 1;
        }
    }
}

uint32_t Deposit(uint32_t v, uint32_t mask) {
    uint32_t r = 0;
    for (uint32_t bit = 1; mask; bit <<= 1) {
        uint32_t low = mask & (~mask + 1);
        if (v & bit) r |= low;
        mask &= mask - 1;
    }
    return r;
}

// --- DXT1/DXT3/DXT5 (BC1/BC2/BC3) block decoding to B,G,R,A pixels, for hosts without BCn support ---
void BcColorPalette(uint16_t c0, uint16_t c1, bool four_color, uint8_t rgb[4][3], bool alpha[4]) {
    auto expand = [](uint16_t c, uint8_t* o) {
        uint32_t r = c >> 11, g = (c >> 5) & 63, b = c & 31;
        o[0] = uint8_t((r << 3) | (r >> 2));
        o[1] = uint8_t((g << 2) | (g >> 4));
        o[2] = uint8_t((b << 3) | (b >> 2));
    };
    expand(c0, rgb[0]);
    expand(c1, rgb[1]);
    alpha[0] = alpha[1] = true;
    alpha[2] = alpha[3] = true;
    if (four_color || c0 > c1) {
        for (int k = 0; k < 3; k++) {
            rgb[2][k] = uint8_t((2 * int(rgb[0][k]) + int(rgb[1][k]) + 1) / 3);
            rgb[3][k] = uint8_t((int(rgb[0][k]) + 2 * int(rgb[1][k]) + 1) / 3);
        }
    } else {
        for (int k = 0; k < 3; k++) rgb[2][k] = uint8_t((int(rgb[0][k]) + int(rgb[1][k]) + 1) / 2);
        rgb[3][0] = rgb[3][1] = rgb[3][2] = 0;
        alpha[3] = false;  // DXT1 1-bit cutout through index 3
    }
}

void DecodeBcBlock(uint32_t format, const uint8_t* block, uint8_t px[16][4]) {
    uint32_t c_off = 0;
    uint8_t alpha_bytes[16];
    for (int i = 0; i < 16; i++) alpha_bytes[i] = 255;
    if (format == 0x0E) {  // DXT3: 4-bit explicit alpha, then 4-colour block
        uint64_t bits = 0;
        for (int i = 0; i < 8; i++) bits |= uint64_t(block[i]) << (8 * i);
        for (int i = 0; i < 16; i++) alpha_bytes[i] = uint8_t(((bits >> (4 * i)) & 15) * 17);
        c_off = 8;
    } else if (format == 0x0F) {  // DXT5: interpolated alpha, then 4-colour block
        int a0 = block[0], a1 = block[1];
        int pal[8];
        pal[0] = a0;
        pal[1] = a1;
        if (a0 > a1) {
            for (int i = 1; i <= 6; i++) pal[1 + i] = ((7 - i) * a0 + i * a1 + 3) / 7;
        } else {
            for (int i = 1; i <= 4; i++) pal[1 + i] = ((5 - i) * a0 + i * a1 + 2) / 5;
            pal[6] = 0;
            pal[7] = 255;
        }
        uint64_t bits = 0;
        for (int i = 0; i < 6; i++) bits |= uint64_t(block[2 + i]) << (8 * i);
        for (int i = 0; i < 16; i++) alpha_bytes[i] = uint8_t(pal[(bits >> (3 * i)) & 7]);
        c_off = 8;
    }
    uint16_t c0 = uint16_t(block[c_off] | (block[c_off + 1] << 8));
    uint16_t c1 = uint16_t(block[c_off + 2] | (block[c_off + 3] << 8));
    uint8_t rgb[4][3];
    bool a_ok[4];
    BcColorPalette(c0, c1, format != 0x0C, rgb, a_ok);
    uint32_t idx_bits = uint32_t(block[c_off + 4]) | (uint32_t(block[c_off + 5]) << 8) |
                        (uint32_t(block[c_off + 6]) << 16) | (uint32_t(block[c_off + 7]) << 24);
    for (int i = 0; i < 16; i++) {
        uint32_t sel = (idx_bits >> (2 * i)) & 3;
        px[i][0] = rgb[sel][2];  // B
        px[i][1] = rgb[sel][1];  // G
        px[i][2] = rgb[sel][0];  // R
        px[i][3] = a_ok[sel] ? alpha_bytes[i] : 0;
    }
}

uint8_t Expand5(uint32_t v) { return uint8_t((v << 3) | (v >> 2)); }
uint8_t Expand6(uint32_t v) { return uint8_t((v << 2) | (v >> 4)); }
uint8_t Expand4(uint32_t v) { return uint8_t(v * 17); }
uint8_t Clamp255(int v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); }

// one texel to B, G, R, A
void Texel(uint32_t fmt, const uint8_t* p, uint8_t* o) {
    uint16_t s16;
    std::memcpy(&s16, p, 2);
    switch (fmt) {
        case 0x00: case 0x13:
            o[0] = o[1] = o[2] = p[0];
            o[3] = 255;
            break;
        case 0x01: case 0x1B:
            o[0] = o[1] = o[2] = o[3] = p[0];
            break;
        case 0x19: case 0x1F:
            o[0] = o[1] = o[2] = 255;
            o[3] = p[0];
            break;
        case 0x1A: case 0x20:
            o[0] = o[1] = o[2] = p[0];
            o[3] = p[1];
            break;
        case 0x02: case 0x10:
            o[0] = Expand5(s16 & 31);
            o[1] = Expand5((s16 >> 5) & 31);
            o[2] = Expand5((s16 >> 10) & 31);
            o[3] = (s16 & 0x8000) ? 255 : 0;
            break;
        case 0x03: case 0x1C:
            o[0] = Expand5(s16 & 31);
            o[1] = Expand5((s16 >> 5) & 31);
            o[2] = Expand5((s16 >> 10) & 31);
            o[3] = 255;
            break;
        case 0x04: case 0x1D:
            o[0] = Expand4(s16 & 15);
            o[1] = Expand4((s16 >> 4) & 15);
            o[2] = Expand4((s16 >> 8) & 15);
            o[3] = Expand4(s16 >> 12);
            break;
        case 0x05: case 0x11:
            o[0] = Expand5(s16 & 31);
            o[1] = Expand6((s16 >> 5) & 63);
            o[2] = Expand5(s16 >> 11);
            o[3] = 255;
            break;
        case 0x06: case 0x12:
            std::memcpy(o, p, 4);
            break;
        case 0x07: case 0x1E:
            std::memcpy(o, p, 3);
            o[3] = 255;
            break;
        case 0x3A: case 0x3F:  // memory R G B A
            o[0] = p[2];
            o[1] = p[1];
            o[2] = p[0];
            o[3] = p[3];
            break;
        case 0x3B: case 0x40:  // memory A R G B
            o[0] = p[3];
            o[1] = p[2];
            o[2] = p[1];
            o[3] = p[0];
            break;
        case 0x3C: case 0x41:  // memory A B G R
            o[0] = p[1];
            o[1] = p[2];
            o[2] = p[3];
            o[3] = p[0];
            break;
        case 0x38: case 0x3D:
            o[3] = (s16 & 1) ? 255 : 0;
            o[0] = Expand5((s16 >> 1) & 31);
            o[1] = Expand5((s16 >> 6) & 31);
            o[2] = Expand5(s16 >> 11);
            break;
        case 0x39: case 0x3E:
            o[3] = Expand4(s16 & 15);
            o[0] = Expand4((s16 >> 4) & 15);
            o[1] = Expand4((s16 >> 8) & 15);
            o[2] = Expand4(s16 >> 12);
            break;
        case 0x28: case 0x17:  // two channels, low byte then high byte
            o[2] = p[0];
            o[1] = p[1];
            o[0] = p[0];
            o[3] = p[1];
            break;
        case 0x29: case 0x16:
            o[2] = p[1];
            o[1] = p[0];
            o[0] = p[0];
            o[3] = p[1];
            break;
        case 0x27: case 0x37:
            o[2] = Expand5(s16 & 31);
            o[1] = Expand5((s16 >> 5) & 31);
            o[0] = Expand6(s16 >> 10);
            o[3] = 255;
            break;
        case 0x32: case 0x35:
            o[0] = o[1] = o[2] = p[1];
            o[3] = 255;
            break;
        case 0x33: case 0x36:
            o[2] = p[1];
            o[1] = p[3];
            o[0] = 0;
            o[3] = 255;
            break;
        default:
            o[0] = o[1] = o[2] = p[0];
            o[3] = 255;
            break;
    }
}

float DepthTexel(uint32_t fmt, const uint8_t* p) {
    uint32_t v;
    uint16_t s;
    std::memcpy(&v, p, 4);
    std::memcpy(&s, p, 2);
    switch (fmt) {
        case 0x2A: case 0x2E: return float(v >> 8) / 16777215.0f;
        case 0x2C: case 0x30: return float(s) / 65535.0f;
        case 0x2B: case 0x2F: {  // unsigned, 8 bit exponent, 16 bit mantissa: a float32 missing its low bits
            uint32_t exponent = v >> 24, mantissa = (v >> 8) & 0xFFFF;
            return std::bit_cast<float>(exponent << 23 | mantissa << 7);
        }
        default: {  // unsigned, 4 bit exponent biased 7, 12 bit mantissa, over its max 511.9375
            uint32_t exponent = (s >> 12) + 120u, mantissa = s & 0xFFFu;
            return std::bit_cast<float>(exponent << 23 | mantissa << 11) / 511.9375f;
        }
    }
}

alignas(64) std::array<std::atomic<uint64_t>, 65536> g_dirty_slots{};
std::atomic<uint64_t> g_epoch{1};

inline size_t DirtySlotIndex(uint32_t data) { return size_t(((data >> 6) ^ (data >> 18)) & 0xFFFFu); }

void DecodeYuv422Row(const uint8_t* src_row, uint8_t* dst_row, uint32_t w, bool yuy2) {
    uint32_t x = 0;
#if defined(__SSE2__)
    const __m128i kMaskLo16 = _mm_set1_epi16(0x00FF);
    const __m128i kMaskLo32 = _mm_set1_epi32(0x0000FFFF);
    const __m128i k16 = _mm_set1_epi16(16);
    const __m128i k128 = _mm_set1_epi16(128);
    const __m128i kRound = _mm_set1_epi16(4);
    const __m128i kCY = _mm_set1_epi16(298 * 32);
    const __m128i kRV = _mm_set1_epi16(409 * 32);
    const __m128i kGU = _mm_set1_epi16(-100 * 32);
    const __m128i kGV = _mm_set1_epi16(-208 * 32);
    const __m128i kBU = _mm_set1_epi16(516 * 32);
    const __m128i kAlpha = _mm_set1_epi8(static_cast<char>(0xFF));

    for (; x + 8 <= w; x += 8) {
        __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_row + x * 2));
        __m128i y16 = yuy2 ? _mm_and_si128(v, kMaskLo16) : _mm_srli_epi16(v, 8);
        __m128i uv16 = yuy2 ? _mm_srli_epi16(v, 8) : _mm_and_si128(v, kMaskLo16);
        __m128i u32 = _mm_and_si128(uv16, kMaskLo32);
        __m128i v32 = _mm_srli_epi32(uv16, 16);
        __m128i u16 = _mm_or_si128(u32, _mm_slli_epi32(u32, 16));
        __m128i v16 = _mm_or_si128(v32, _mm_slli_epi32(v32, 16));

        __m128i c6 = _mm_slli_epi16(_mm_sub_epi16(y16, k16), 6);
        __m128i d6 = _mm_slli_epi16(_mm_sub_epi16(u16, k128), 6);
        __m128i e6 = _mm_slli_epi16(_mm_sub_epi16(v16, k128), 6);

        __m128i yq3 = _mm_add_epi16(_mm_mulhi_epi16(c6, kCY), kRound);
        __m128i r16 = _mm_srai_epi16(_mm_add_epi16(yq3, _mm_mulhi_epi16(e6, kRV)), 3);
        __m128i g16 = _mm_srai_epi16(_mm_add_epi16(_mm_add_epi16(yq3, _mm_mulhi_epi16(d6, kGU)),
                                                   _mm_mulhi_epi16(e6, kGV)), 3);
        __m128i b16 = _mm_srai_epi16(_mm_add_epi16(yq3, _mm_mulhi_epi16(d6, kBU)), 3);

        __m128i r8 = _mm_packus_epi16(r16, r16);
        __m128i g8 = _mm_packus_epi16(g16, g16);
        __m128i b8 = _mm_packus_epi16(b16, b16);

        __m128i bg = _mm_unpacklo_epi8(b8, g8);
        __m128i ra = _mm_unpacklo_epi8(r8, kAlpha);
        __m128i px0 = _mm_unpacklo_epi16(bg, ra);
        __m128i px1 = _mm_unpackhi_epi16(bg, ra);

        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + x * 4), px0);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_row + x * 4 + 16), px1);
    }
#endif
    for (; x < w; x += 2) {
        const uint8_t* p = src_row + x * 2;
        int y0 = yuy2 ? p[0] : p[1], u = yuy2 ? p[1] : p[0], y1 = yuy2 ? p[2] : p[3], v = yuy2 ? p[3] : p[2];
        for (int k = 0; k < 2 && x + uint32_t(k) < w; k++) {
            int c = (k ? y1 : y0) - 16, dd = u - 128, e = v - 128;
            uint8_t* o = dst_row + (x + uint32_t(k)) * 4;
            o[2] = Clamp255((298 * c + 409 * e + 128) >> 8);
            o[1] = Clamp255((298 * c - 100 * dd - 208 * e + 128) >> 8);
            o[0] = Clamp255((298 * c + 516 * dd + 128) >> 8);
            o[3] = 255;
        }
    }
}

}  // namespace

// by format byte: asked many times a draw
const FormatInfo& Format(uint32_t f) {
    static const auto table = [] {
        std::array<const FormatInfo*, 256> t;
        t.fill(&kUnknown);
        for (auto& e : kFormats) t[e.id] = &e.info;
        return t;
    }();
    return f < table.size() ? *table[f] : kUnknown;
}

bool Describe(uint32_t header, TextureDesc& d) {
    using namespace kernel;
    if (!header) return false;
    uint32_t common = R32(header);
    uint32_t type = common & 0x70000;  // 0x40000 texture, 0x50000 surface
    if (type != 0x40000 && type != 0x50000) return false;
    // D3DPixelContainer: Common, Data, Lock, Format, Size
    uint32_t fmt = R32(header + 12), size = R32(header + 16);
    d.data = mem::VirtualFromPhysical(R32(header + 4));
    // Format: cube bit 2, dimensions bits 4 to 7, format 8 to 15, levels 16 to 19, log2 sizes from bit 20
    d.format = (fmt >> 8) & 0xFF;
    d.cube = fmt & 4;
    uint32_t dims = (fmt >> 4) & 0xF;
    d.levels = std::max<uint32_t>((fmt >> 16) & 0xF, 1);
    if (size) {
        d.width = (size & 0xFFF) + 1;
        d.height = ((size >> 12) & 0xFFF) + 1;
        d.pitch = ((size >> 24) + 1) * 64;
        d.depth = 1;
        d.levels = 1;
        d.linear = true;
    } else {
        d.width = 1u << ((fmt >> 20) & 0xF);
        d.height = 1u << ((fmt >> 24) & 0xF);
        d.depth = dims == 3 ? 1u << ((fmt >> 28) & 0xF) : 1;
        d.linear = !Format(d.format).swizzled && !Format(d.format).compressed;
        d.pitch = d.width * Format(d.format).bits / 8;
    }
    return true;
}

bool DescribeSurface(const Surface& s, TextureDesc& d) {
    if (!s.header) return false;
    return Describe(s.header, d);
}

uint32_t LevelSize(const TextureDesc& d, uint32_t level) {
    const FormatInfo& f = Format(d.format);
    if (d.linear) return d.pitch * d.height;
    uint32_t w = std::max(d.width >> level, 1u), h = std::max(d.height >> level, 1u), z = std::max(d.depth >> level, 1u);
    if (f.compressed) return std::max(1u, (w + 3) / 4) * std::max(1u, (h + 3) / 4) * f.bits * z;
    return w * h * z * f.bits / 8;
}

uint32_t LevelOffset(const TextureDesc& d, uint32_t level) {
    uint32_t off = 0;
    for (uint32_t l = 0; l < level; l++) off += LevelSize(d, l);
    return off;
}

uint32_t FaceSize(const TextureDesc& d) { return (LevelOffset(d, d.levels) + 127) & ~127u; }

uint32_t TotalSize(const TextureDesc& d) { return d.cube ? FaceSize(d) * 6 : LevelOffset(d, d.levels); }

void DecodeLevel(const TextureDesc& d, uint32_t level, uint32_t face, const uint8_t* guest, const uint32_t* palette,
                 std::vector<uint8_t>& out, uint32_t& row_pitch) {
    const FormatInfo& f = Format(d.format);
    uint32_t w = d.linear ? d.width : std::max(d.width >> level, 1u);
    uint32_t h = d.linear ? d.height : std::max(d.height >> level, 1u);
    uint32_t z = d.linear ? 1 : std::max(d.depth >> level, 1u);
    const uint8_t* src = guest + (d.cube ? face * FaceSize(d) : 0) + LevelOffset(d, level);
    if (f.compressed) {
        uint32_t bw = std::max(1u, (w + 3) / 4), bh = std::max(1u, (h + 3) / 4);
        if (f.host == Host::BGRA8) {
            // Host without BCn textures: decode the blocks to BGRA8 pixels.
            row_pitch = w * 4;
            out.assign(size_t(row_pitch) * h * z, 0);
            uint32_t bsize = f.bits;  // DXT1 8 bytes per block, DXT3/5 16
            for (uint32_t k = 0; k < z; k++) {
                for (uint32_t by = 0; by < bh; by++) {
                    for (uint32_t bx = 0; bx < bw; bx++) {
                        const uint8_t* blk = src + (size_t(k) * bh * bw + size_t(by) * bw + bx) * bsize;
                        uint8_t px[16][4];
                        DecodeBcBlock(d.format, blk, px);
                        for (uint32_t py = 0; py < 4; py++) {
                            uint32_t y = by * 4 + py;
                            if (y >= h) break;
                            for (uint32_t pxi = 0; pxi < 4; pxi++) {
                                uint32_t x = bx * 4 + pxi;
                                if (x >= w) break;
                                uint8_t* o = &out[((size_t(k) * h + y) * w + x) * 4];
                                std::memcpy(o, px[py * 4 + pxi], 4);
                            }
                        }
                    }
                }
            }
            return;
        }
        row_pitch = bw * f.bits;
        out.assign(src, src + size_t(row_pitch) * bh * z);
        return;
    }
    if (f.host == Host::R32F) {
        row_pitch = w * 4;
        out.resize(size_t(row_pitch) * h * z);
        float* o = reinterpret_cast<float*>(out.data());
        uint32_t bpp = f.bits / 8;
        uint32_t mx, my, mz;
        SwizzleMasks(w, h, z, mx, my, mz);
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                uint32_t off = d.linear ? y * d.pitch + x * bpp : (Deposit(x, mx) | Deposit(y, my)) * bpp;
                o[y * w + x] = DepthTexel(d.format, src + off);
            }
        return;
    }
    row_pitch = w * 4;
    out.resize(size_t(row_pitch) * h * z);
    uint32_t bpp = f.bits / 8;
    if (d.format == 0x24 || d.format == 0x25) {
        // packed 4:2:2, two pixels share chroma (SSE2 BT.601 studio range)
        bool yuy2 = d.format == 0x24;
        for (uint32_t y = 0; y < h; y++) {
            DecodeYuv422Row(src + size_t(y) * d.pitch, &out[size_t(y) * w * 4], w, yuy2);
        }
        return;
    }
    if (d.linear) {
        if (d.format == 0x12 && z == 1) {
            for (uint32_t y = 0; y < h; y++)
                std::memcpy(&out[size_t(y) * w * 4], src + size_t(y) * d.pitch, size_t(w) * 4);
            return;
        }
        if (d.format == 0x1E && z == 1) {
            for (uint32_t y = 0; y < h; y++) {
                const uint8_t* sp = src + size_t(y) * d.pitch;
                uint8_t* dp = &out[size_t(y) * w * 4];
                uint32_t x = 0;
#if defined(__SSE2__)
                const __m128i kAlpha = _mm_set1_epi32(static_cast<int>(0xFF000000u));
                for (; x + 4 <= w; x += 4) {
                    __m128i px = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sp + x * 4));
                    _mm_storeu_si128(reinterpret_cast<__m128i*>(dp + x * 4), _mm_or_si128(px, kAlpha));
                }
#endif
                for (; x < w; x++) {
                    std::memcpy(dp + x * 4, sp + x * 4, 3);
                    dp[x * 4 + 3] = 255;
                }
            }
            return;
        }
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) Texel(d.format, src + y * d.pitch + x * bpp, &out[(y * w + x) * 4]);
        return;
    }
    uint32_t mx, my, mz;
    SwizzleMasks(w, h, z, mx, my, mz);
    thread_local std::vector<uint32_t> xo, yo, zo;
    xo.resize(w);
    yo.resize(h);
    zo.resize(z);
    for (uint32_t x = 0; x < w; x++) xo[x] = Deposit(x, mx);
    for (uint32_t y = 0; y < h; y++) yo[y] = Deposit(y, my);
    for (uint32_t k = 0; k < z; k++) zo[k] = Deposit(k, mz);
    for (uint32_t k = 0; k < z; k++)
        for (uint32_t y = 0; y < h; y++)
            for (uint32_t x = 0; x < w; x++) {
                const uint8_t* p = src + size_t(xo[x] | yo[y] | zo[k]) * bpp;
                uint8_t* o = &out[((size_t(k) * h + y) * w + x) * 4];
                if (d.format == 0x0B && palette) {
                    uint32_t c = palette[p[0]];
                    std::memcpy(o, &c, 4);
                } else {
                    Texel(d.format, p, o);
                }
            }
}

void SetHostBcSupported(bool supported) {
    for (Entry& e : kFormats) {
        if (!e.info.compressed) continue;
        if (supported) {
            e.info.host = e.id == 0x0C ? Host::BC1 : (e.id == 0x0E ? Host::BC2 : Host::BC3);
        } else {
            e.info.host = Host::BGRA8;
        }
    }
}

uint32_t LinearColorFormat(uint32_t f) {
    switch (f) {
        case 0x06: return 0x12;
        case 0x07: return 0x1E;
        case 0x05: return 0x11;
        case 0x02: return 0x10;
        case 0x03: return 0x1C;
        default: return Format(f).swizzled ? 0x1E : (f ? f : 0x1E);
    }
}

uint32_t LinearDepthFormat(uint32_t f) {
    switch (f) {
        case 0x2A: return 0x2E;
        case 0x2B: return 0x2F;
        case 0x2C: return 0x30;
        case 0x2D: return 0x31;
        default: return Format(f).depth ? f : 0x2E;
    }
}

void SurfaceSize(const Surface& s, uint32_t& w, uint32_t& h) {
    TextureDesc d;
    if (Describe(s.header, d)) {
        w = d.width;
        h = d.height;
    } else {
        w = 640;
        h = 480;
    }
}

void MarkDirty(uint32_t res) {
    if (!res) return;
    uint32_t data = mem::VirtualFromPhysical(kernel::R32(res + 4));
    uint64_t e = g_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    g_dirty_slots[DirtySlotIndex(data)].store(e, std::memory_order_release);
    if ((kernel::R32(res) & 0x70000) == 0x50000) {
        if (uint32_t parent = kernel::R32(res + 0x14)) {
            uint32_t pdata = mem::VirtualFromPhysical(kernel::R32(parent + 4));
            g_dirty_slots[DirtySlotIndex(pdata)].store(e, std::memory_order_release);
        }
    }
}

void MarkDirtyRange(uint32_t data_va, uint32_t size) {
    if (!data_va || !size) return;
    uint32_t base = mem::VirtualFromPhysical(mem::PhysicalFromVirtual(data_va));
    uint64_t e = g_epoch.fetch_add(1, std::memory_order_relaxed) + 1;
    constexpr uint32_t kSlotStride = 64u;
    uint32_t span = std::min<uint32_t>(size, uint32_t(g_dirty_slots.size()) * kSlotStride);
    for (uint32_t off = 0; off < span; off += kSlotStride) {
        g_dirty_slots[DirtySlotIndex(base + off)].store(e, std::memory_order_release);
    }
}

uint64_t DirtyEpoch(uint32_t data) {
    return g_dirty_slots[DirtySlotIndex(data)].load(std::memory_order_acquire);
}

bool CopySurfaceMemory(const Surface& src, const Surface& dst, uint32_t count, uint32_t rects, uint32_t points) {
    TextureDesc a, b;
    if (!DescribeSurface(src, a) || !DescribeSurface(dst, b)) return false;
    const FormatInfo &fa = Format(a.format), &fb = Format(b.format);
    // DXT copies whole 4x4 blocks, rows of blocks in memory
    bool block = fa.compressed;
    if (block != fb.compressed || (block && a.format != b.format) || fa.bits != fb.bits || fa.bits < 8) return false;
    uint32_t bpp = block ? fa.bits : fa.bits / 8, u = block ? 4 : 1;
    uint32_t ax, ay, az, bx, by, bz;
    SwizzleMasks(a.width, a.height, 1, ax, ay, az);
    SwizzleMasks(b.width, b.height, 1, bx, by, bz);
    auto addr = [&](const TextureDesc& d, uint32_t mx, uint32_t my, uint32_t x, uint32_t y) {
        if (block) return d.data + (y * ((d.width + 3) / 4) + x) * bpp;
        return d.data + (d.linear ? y * d.pitch + x * bpp : (Deposit(x, mx) | Deposit(y, my)) * bpp);
    };
    int32_t aw = int32_t((a.width + u - 1) / u), ah = int32_t((a.height + u - 1) / u);
    int32_t bw = int32_t((b.width + u - 1) / u), bh = int32_t((b.height + u - 1) / u);
    uint32_t n = count && rects ? count : 1;
    for (uint32_t i = 0; i < n; i++) {
        int32_t x0 = 0, y0 = 0, x1 = int32_t(a.width), y1 = int32_t(a.height), dx = 0, dy = 0;
        if (count && rects) {
            uint32_t r = rects + i * 16;
            x0 = int32_t(kernel::R32(r));
            y0 = int32_t(kernel::R32(r + 4));
            x1 = int32_t(kernel::R32(r + 8));
            y1 = int32_t(kernel::R32(r + 12));
            dx = x0;
            dy = y0;
        }
        if (points) {
            dx = int32_t(kernel::R32(points + i * 8));
            dy = int32_t(kernel::R32(points + i * 8 + 4));
        }
        int32_t U = int32_t(u);
        x0 /= U, y0 /= U, dx /= U, dy /= U, x1 = (x1 + U - 1) / U, y1 = (y1 + U - 1) / U;
        for (int32_t y = std::max(y0, 0); y < std::min(y1, ah); y++)
            for (int32_t x = std::max(x0, 0); x < std::min(x1, aw); x++) {
                int32_t tx = dx + x - x0, ty = dy + y - y0;
                if (tx < 0 || ty < 0 || tx >= bw || ty >= bh) continue;
                std::memcpy(kernel::HostPtr(addr(b, bx, by, uint32_t(tx), uint32_t(ty))),
                            kernel::HostPtr(addr(a, ax, ay, uint32_t(x), uint32_t(y))), bpp);
            }
    }
    MarkDirty(dst.header);
    return true;
}

// declarations

static uint32_t TypeSize(uint32_t t) {
    uint32_t kind = t & 15, count = (t >> 4) & 15;
    switch (kind) {
        case 0: return 4;                // D3DCOLOR
        case 1: case 5: return 2 * count;  // shorts
        case 2: return 4 * count;        // floats
        case 4: return count;            // bytes
        case 6: return 4;                // packed 11:11:10
        default: return 4 * count;
    }
}

void ParseDeclaration(VertexShader& vs) {
    int stream = 0;
    uint32_t offset = 0;
    vs.stream_stride.fill(0);
    for (size_t i = 0; i < vs.decl.size(); i++) {
        uint32_t t = vs.decl[i];
        if (t == 0xFFFFFFFF) break;  // D3DVSD_END
        uint32_t kind = t >> 29;
        if (kind == 1) {  // STREAM
            if (t & (1u << 28)) continue;  // tessellator stream
            vs.stream_stride[size_t(stream)] = std::max(vs.stream_stride[size_t(stream)], offset);
            stream = int(t & 15);
            offset = vs.stream_stride[size_t(stream)];
        } else if (kind == 2) {  // STREAMDATA
            if (t & (1u << 28)) {
                // SKIP counts dwords, SKIPBYTES bytes
                uint32_t n = (t >> 16) & 0xFF;
                offset += (t & (1u << 27)) ? n : n * 4;
            } else {
                uint32_t reg = t & 15, type = (t >> 16) & 0xFF;
                if (type != 0x02) vs.inputs[reg] = {stream, offset, type};  // 0x02 D3DVSDT_NONE
                offset += type == 0x02 ? 0 : TypeSize(type);
            }
        } else if (kind == 4) {  // CONSTMEM
            uint32_t count = (t >> 25) & 15, reg = t & 0xFF;
            for (uint32_t c = 0; c < count && i + 4 < vs.decl.size(); c++) {
                std::array<float, 4> v;
                std::memcpy(v.data(), &vs.decl[i + 1], 16);
                vs.constants.push_back({reg + c, v});
                i += 4;
            }
        }
    }
    vs.stream_stride[size_t(stream)] = std::max(vs.stream_stride[size_t(stream)], offset);
}

// pixel shader constants

uint32_t PackColor(const std::array<float, 4>& c) {
    auto q = [](float v) { return uint32_t(std::clamp(v, 0.0f, 1.0f) * 255.0f + 0.5f); };
    return q(c[3]) << 24 | q(c[0]) << 16 | q(c[1]) << 8 | q(c[2]);
}

// PSC0Mapping and PSC1Mapping give each combiner stage the D3D constant its C0 and C1 read,
// PSFinalCombinerConstants does the same for the final combiner. 0xF leaves the literal in place.
void ApplyPixelConstants(State& s, uint32_t first, uint32_t count) {
    if (!s.ps) return;
    const uint32_t* d = s.ps->def;
    uint32_t c0map = d[57], c1map = d[58], fmap = d[59];
    auto mine = [&](uint32_t m) { return m >= first && m < first + count && m < 8; };
    for (uint32_t i = 0; i < 8; i++) {
        uint32_t m0 = (c0map >> (i * 4)) & 0xF, m1 = (c1map >> (i * 4)) & 0xF;
        if (mine(m0)) s.simple[(kMPsConstant0 >> 2) + i] = PackColor(s.psc[m0]);
        if (mine(m1)) s.simple[(kMPsConstant1 >> 2) + i] = PackColor(s.psc[m1]);
    }
    uint32_t f0 = fmap & 0xF, f1 = (fmap >> 4) & 0xF;
    if (mine(f0)) s.simple[kMPsFinalConstant0 >> 2] = PackColor(s.psc[f0]);
    if (mine(f1)) s.simple[kMPsFinalConstant1 >> 2] = PackColor(s.psc[f1]);
}

}  // namespace gpu
