// Warping and an H.264 (CAVLC, progressive, 4:2:0) encoder. Reconstruction must
// match a conforming decoder bit for bit, so everything after prediction is
// integer arithmetic.

struct Warp {
    float4 m; // a, b, tx, ty: centered output to centered source pixels
    uint2 size;
    uint stride;
};

struct Encode {
    float4 motion; // a, b, tx, ty: this output frame to the previous one
    uint2 size;    // in macroblocks
    uint stride;   // luma and interleaved chroma share it
    int qp;
    int chroma_qp;
    int lambda;    // cost of one motion vector bit, in 1/16 SAD
    uint intra;
};

struct Block {
    short2 mv;     // quarter pixels
    uchar cbp;     // luma in bits 0-3, chroma level in bits 4-5
    uchar luma_mode;
    uchar chroma_mode;
    uchar pad;
    uchar nnz[24]; // 16 luma in coding order, 4 U, 4 V
};

constant uint SKIPPED = 0xffffffff;
constant uint WORDS = 256; // bit buffer per macroblock

// ------------------------------------------------------------------ warp

constexpr sampler linear_edge(coord::pixel, address::clamp_to_edge, filter::linear);

// Source position of an output pixel, and the step to its right neighbor.
struct Walk {
    float2 at, step;
};

static Walk walk(constant Warp& p, float2 from, float2 center, float scale) {
    float2 d = from - center;
    return {float2(p.m.x * d.x - p.m.y * d.y, p.m.y * d.x + p.m.x * d.y) + p.m.zw * scale + center, p.m.xy};
}

static bool outside(float2 q, float2 size) {
    return any(q < -0.5) || any(q >= size - 0.5);
}

// Each thread writes four bytes. Pixels past the picture repeat its edge so
// that partially covered macroblocks stay cheap to encode.
kernel void warp_luma(texture2d<half> src [[texture(0)]],
                      device uchar4* dst [[buffer(1)]],
                      constant Warp& p [[buffer(0)]],
                      uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(p.size), center = (size - 1.0) / 2.0;
    float2 from = float2(at.x * 4, at.y), room = size - 1.0 - from;
    Walk w = walk(p, min(from, size - 1.0), center, 1.0);
    half4 v;
    if (!outside(w.at, size) && !outside(w.at + 3 * w.step, size) && all(room >= float2(3, 0))) {
        float2 q = w.at + 0.5;
        v = half4(src.sample(linear_edge, q).r, src.sample(linear_edge, q + w.step).r,
                  src.sample(linear_edge, q + 2 * w.step).r, src.sample(linear_edge, q + 3 * w.step).r);
    } else {
        for (uint i = 0; i < 4; i++) {
            float2 q = w.at + clamp(room.x, 0.0, float(i)) * w.step;
            v[i] = outside(q, size) ? 16.0h / 255.0h : src.sample(linear_edge, q + 0.5).r;
        }
    }
    dst[at.y * (p.stride / 4) + at.x] = uchar4(v * 255.0h + 0.5h);
}

kernel void warp_chroma(texture2d<half> src [[texture(0)]],
                        device uchar4* dst [[buffer(1)]],
                        constant Warp& p [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    float2 size = float2(p.size / 2), center = (size - 1.0) / 2.0;
    float2 from = float2(at.x * 2, at.y);
    Walk w = walk(p, min(from, size - 1.0), center, 0.5);
    float2 q = w.at + clamp(size.x - 1.0 - from.x, 0.0, 1.0) * w.step;
    half2 gray = 128.0h / 255.0h;
    half4 v = half4(outside(w.at, size) ? gray : src.sample(linear_edge, w.at + 0.5).rg,
                    outside(q, size) ? gray : src.sample(linear_edge, q + 0.5).rg);
    dst[at.y * (p.stride / 4) + at.x] = uchar4(v * 255.0h + 0.5h);
}

// ------------------------------------------------------------- transform

// Three classes of coefficient position (both even, both odd, mixed) for each
// value of qp % 6. Flat for the reason given in cavlc_tables.metal.
constant int QUANT[6 * 3] = {13107, 5243, 8066, 11916, 4660, 7490, 10082, 4194, 6554,
                             9362,  3647, 5825, 8192,  3355, 5243, 7282,  2893, 4559};
constant int SCALE[6 * 3] = {10, 16, 13, 11, 18, 14, 13, 20, 16,
                             14, 23, 18, 16, 25, 20, 18, 29, 23};

static void transpose(thread short4* r) {
    short4 a = r[0], b = r[1], c = r[2], d = r[3];
    r[0] = short4(a.x, b.x, c.x, d.x);
    r[1] = short4(a.y, b.y, c.y, d.y);
    r[2] = short4(a.z, b.z, c.z, d.z);
    r[3] = short4(a.w, b.w, c.w, d.w);
}

static void forward_pass(thread short4* r) {
    short4 s03 = r[0] + r[3], s12 = r[1] + r[2], d03 = r[0] - r[3], d12 = r[1] - r[2];
    r[0] = s03 + s12;
    r[1] = 2 * d03 + d12;
    r[2] = s03 - s12;
    r[3] = d03 - 2 * d12;
}

static void inverse_pass(thread short4* r) {
    short4 a = r[0] + r[2], b = r[0] - r[2], c = (r[1] >> 1) - r[3], d = r[1] + (r[3] >> 1);
    r[0] = a + d;
    r[1] = b + c;
    r[2] = b - c;
    r[3] = a - d;
}

static void forward_transform(thread short4* r) {
    forward_pass(r);
    transpose(r);
    forward_pass(r);
    transpose(r);
}

// The standard transforms rows first; the shifts make the order significant.
static void inverse_transform(thread short4* r) {
    transpose(r);
    inverse_pass(r);
    transpose(r);
    inverse_pass(r);
}

static void hadamard(thread int4* r) {
    for (int i = 0; i < 2; i++) {
        int4 a = r[0] + r[1], b = r[0] - r[1], c = r[2] + r[3], d = r[2] - r[3];
        r[0] = a + c;
        r[1] = a - c;
        r[2] = b - d;
        r[3] = b + d;
        int4 t[4] = {r[0], r[1], r[2], r[3]};
        for (int j = 0; j < 4; j++) r[j] = int4(t[0][j], t[1][j], t[2][j], t[3][j]);
    }
}

static short4 quantize(int4 v, int4 scale, int bias, int bits) {
    int4 level = min((int4(abs(v)) * scale + bias) >> bits, 2000);
    return short4(select(level, -level, v < 0));
}

static ushort dot4(bool4 on, ushort4 bit) {
    ushort4 v = select(ushort4(0), bit, on);
    return v.x | v.y | v.z | v.w;
}

// Sixteen levels in zigzag order.
struct Levels {
    short4 v[4];
};

static Levels zigzag(thread const short4* r) {
    return {{short4(r[0].x, r[0].y, r[1].x, r[2].x), short4(r[1].y, r[0].z, r[0].w, r[1].z),
             short4(r[2].y, r[3].x, r[3].y, r[2].z), short4(r[1].w, r[2].w, r[3].z, r[3].w)}};
}

// One bit per nonzero level, lowest frequency first.
static uint nonzero(Levels z) {
    constexpr ushort4 bit = ushort4(1, 2, 4, 8);
    ushort4 m = ushort4(dot4(z.v[0] != 0, bit), dot4(z.v[1] != 0, bit), dot4(z.v[2] != 0, bit), dot4(z.v[3] != 0, bit));
    return m.x | (uint(m.y) << 4) | (uint(m.z) << 8) | (uint(m.w) << 12);
}

// Quantizes in place.
static void quantize_block(thread short4* r, int qp, int bias) {
    constant int* q = QUANT + qp % 6 * 3;
    int bits = 15 + qp / 6;
    int4 even = int4(q[0], q[2], q[0], q[2]), odd = int4(q[2], q[1], q[2], q[1]);
    r[0] = quantize(int4(r[0]), even, bias, bits);
    r[1] = quantize(int4(r[1]), odd, bias, bits);
    r[2] = quantize(int4(r[2]), even, bias, bits);
    r[3] = quantize(int4(r[3]), odd, bias, bits);
}

static void dequantize_block(thread short4* r, int qp) {
    constant int* s = SCALE + qp % 6 * 3;
    int shift = qp / 6;
    short4 even = short4(s[0], s[2], s[0], s[2]), odd = short4(s[2], s[1], s[2], s[1]);
    r[0] = (r[0] * even) << shift;
    r[1] = (r[1] * odd) << shift;
    r[2] = (r[2] * even) << shift;
    r[3] = (r[3] * odd) << shift;
}

// ----------------------------------------------------------- macroblocks
//
// One 32-lane SIMD group codes each macroblock.
// For pixel work a lane covers half a row; for transforms it owns one block.
// Coefficient slots: 0 intra luma DC, 1-16 luma, 17-18 chroma DC, 19-26 chroma AC.

constant uint SLOTS = 27;
constant uint BATCH = 8; // macroblocks per threadgroup, one per SIMD group

static uint2 coding_order(uint i) {
    return uint2((i & 1) | ((i >> 1) & 2), ((i >> 1) & 1) | ((i >> 2) & 2));
}

static uint block_index(uint2 p) {
    return (p.x & 1) | ((p.y & 1) << 1) | ((p.x & 2) << 1) | ((p.y & 2) << 2);
}

static uchar4 load4(device const uchar* p) {
    return uchar4(*(device const packed_uchar4*)p);
}

static uint sad4(uchar4 a, uchar4 b) {
    ushort4 d = ushort4(absdiff(a, b));
    return d.x + d.y + d.z + d.w;
}

// Residual of the 4x4 block owned by a lane.
static void residual(thread short4* r, uint lane, uint2 mb, uint stride, device const uchar* luma,
                     device const uchar* chroma, threadgroup const uchar* pred) {
    if (lane < 16) {
        uint2 b = coding_order(lane) * 4;
        device const uchar* c = luma + (mb.y * 16 + b.y) * stride + mb.x * 16 + b.x;
        threadgroup const uchar* p = pred + b.y * 16 + b.x;
        for (uint y = 0; y < 4; y++, c += stride, p += 16)
            r[y] = short4(load4(c)) - short4(p[0], p[1], p[2], p[3]);
    } else {
        uint plane = (lane - 16) >> 2;
        uint2 b = uint2(lane & 1, (lane >> 1) & 1) * 4;
        device const uchar* c = chroma + (mb.y * 8 + b.y) * stride + (mb.x * 8 + b.x) * 2 + plane;
        threadgroup const uchar* p = pred + 256 + plane * 64 + b.y * 8 + b.x;
        for (uint y = 0; y < 4; y++, c += stride, p += 8)
            r[y] = short4(c[0], c[2], c[4], c[6]) - short4(p[0], p[1], p[2], p[3]);
    }
}

// Adds a dequantized residual to the prediction.
static void reconstruct(thread short4* r, bool coded, uint lane, uint2 mb, uint stride,
                        device uchar* luma, device uchar* chroma, threadgroup const uchar* pred) {
    if (coded) {
        inverse_transform(r);
        for (int y = 0; y < 4; y++) r[y] = (r[y] + 32) >> 6;
    }
    if (lane < 16) {
        uint2 b = coding_order(lane) * 4;
        device uchar* d = luma + (mb.y * 16 + b.y) * stride + mb.x * 16 + b.x;
        threadgroup const uchar* p = pred + b.y * 16 + b.x;
        for (uint y = 0; y < 4; y++, d += stride, p += 16) {
            short4 v = short4(p[0], p[1], p[2], p[3]);
            *(device uchar4*)d = uchar4(coded ? clamp(v + r[y], short4(0), short4(255)) : v);
        }
    } else {
        uint plane = (lane - 16) >> 2;
        uint2 b = uint2(lane & 1, (lane >> 1) & 1) * 4;
        device uchar* d = chroma + (mb.y * 8 + b.y) * stride + (mb.x * 8 + b.x) * 2 + plane;
        threadgroup const uchar* p = pred + 256 + plane * 64 + b.y * 8 + b.x;
        for (uint y = 0; y < 4; y++, d += stride, p += 8) {
            short4 v = short4(p[0], p[1], p[2], p[3]);
            uchar4 o = uchar4(coded ? clamp(v + r[y], short4(0), short4(255)) : v);
            d[0] = o.x; d[2] = o.y; d[4] = o.z; d[6] = o.w;
        }
    }
}

// Isolated ones at high frequencies cost more bits than they are worth.
static uint significance(Levels z, uint mask) {
    short4 top = max(max(abs(z.v[0]), abs(z.v[1])), max(abs(z.v[2]), abs(z.v[3])));
    if (any(top > 1)) return 9;
    constexpr uint weight = 0x111223; // 3, 2, 2, 1, 1, 1 for zero runs 0-5
    uint score = 0;
    while (mask) {
        uint run = ctz(mask);
        score += run < 6 ? (weight >> (4 * run)) & 15 : 0;
        mask >>= run + 1;
    }
    return score;
}

// Transforms, quantizes, and reconstructs a predicted macroblock.
static void code(uint lane, uint2 mb, constant Encode& p, device const uchar* luma,
                 device const uchar* chroma, device uchar* out_luma, device uchar* out_chroma,
                 device short* levels, device Block& block, threadgroup const uchar* pred,
                 threadgroup int* dc) {
    bool is_luma = lane < 16, active = lane < 24;
    int qp = is_luma ? p.qp : p.chroma_qp;
    int unit = 1 << (15 + qp / 6);
    int bias = p.intra ? unit / 3 : unit / 6;
    bool split = !is_luma || p.intra; // DC coefficients coded separately
    short4 r[4] = {short4(0), short4(0), short4(0), short4(0)};
    Levels z = {};
    if (active) {
        residual(r, lane, mb, p.stride, luma, chroma, pred);
        forward_transform(r);
        if (split) {
            uint2 b = coding_order(lane);
            dc[is_luma ? b.y * 4 + b.x : lane] = r[0].x;
            r[0].x = 0;
        }
        quantize_block(r, qp, bias);
        z = zigzag(r);
    }

    uint mask = active ? nonzero(z) : 0, nnz = popcount(mask);
    if (!p.intra) {
        uint score = mask ? significance(z, split ? mask >> 1 : mask) : 0;
        uint first = lane & ~3u;
        uint group = simd_shuffle(score, first) + simd_shuffle(score, first + 1) +
                     simd_shuffle(score, first + 2) + simd_shuffle(score, first + 3);
        uint kept = is_luma && group >= 4 ? score : 0;
        uint luma_score = simd_sum(kept);
        bool keep = is_luma ? group >= 4 && luma_score >= 6 : group >= 7;
        if (!keep) nnz = 0;
    }
    uint coded_luma = simd_or(is_luma && nnz ? 1u << (lane >> 2) : 0u);
    if (p.intra && coded_luma) coded_luma = 15;
    uint coded_ac = simd_or(!is_luma && nnz ? 1u : 0u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Chroma DC: lanes 16 and 20 each own a plane. Luma DC: lane 0.
    bool coded_dc = false;
    if (lane == 16 || lane == 20) {
        threadgroup int* d = dc + lane;
        int a = d[0] + d[1], b = d[0] - d[1], c = d[2] + d[3], e = d[2] - d[3];
        int4 v = int4(quantize(int4(a + c, b + e, a - c, b - e), int4(QUANT[qp % 6 * 3]), 2 * bias, 16 + qp / 6));
        coded_dc = any(v != 0);
        device short* slot = levels + (17 + ((lane - 16) >> 2)) * 16;
        for (int i = 0; i < 4; i++) slot[i] = v[i];
        a = v.x + v.y, b = v.x - v.y, c = v.z + v.w, e = v.z - v.w;
        v = ((int4(a + c, b + e, a - c, b - e) * SCALE[qp % 6 * 3]) << (qp / 6)) >> 1;
        for (int i = 0; i < 4; i++) d[i] = v[i];
    }
    if (p.intra && lane == 0) {
        int4 h[4];
        short dz[16];
        for (int i = 0; i < 4; i++) h[i] = int4(dc[i * 4], dc[i * 4 + 1], dc[i * 4 + 2], dc[i * 4 + 3]);
        hadamard(h);
        for (int i = 0; i < 4; i++)
            h[i] = int4(quantize((h[i] + 1) >> 1, int4(QUANT[qp % 6 * 3]), 2 * bias, 16 + qp / 6));
        dz[0] = h[0].x;  dz[1] = h[0].y;  dz[2] = h[1].x;  dz[3] = h[2].x;
        dz[4] = h[1].y;  dz[5] = h[0].z;  dz[6] = h[0].w;  dz[7] = h[1].z;
        dz[8] = h[2].y;  dz[9] = h[3].x;  dz[10] = h[3].y; dz[11] = h[2].z;
        dz[12] = h[1].w; dz[13] = h[2].w; dz[14] = h[3].z; dz[15] = h[3].w;
        for (int i = 0; i < 16; i++) levels[i] = dz[i];
        hadamard(h);
        int scale = 16 * SCALE[qp % 6 * 3], shift = qp / 6;
        for (int i = 0; i < 4; i++) {
            int4 v = shift >= 6 ? (h[i] * scale) << (shift - 6)
                                : (h[i] * scale + (1 << (5 - shift))) >> (6 - shift);
            for (int j = 0; j < 4; j++) dc[i * 4 + j] = v[j];
        }
    }
    uint coded_chroma = coded_ac ? 2 : uint(simd_or(uint(coded_dc)));
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (active) {
        if (nnz) {
            device short4* slot = (device short4*)(levels + (is_luma ? 1 + lane : 3 + lane) * 16);
            for (uint i = 0; i < 4; i++) slot[i] = z.v[i];
            dequantize_block(r, qp);
        } else {
            r[0] = r[1] = r[2] = r[3] = short4(0);
        }
        if (split) {
            uint2 b = coding_order(lane);
            r[0].x = dc[is_luma ? b.y * 4 + b.x : lane];
        }
        reconstruct(r, nnz || r[0].x, lane, mb, p.stride, out_luma, out_chroma, pred);
        block.nnz[lane] = nnz;
    }
    if (lane == 0) block.cbp = coded_luma | (coded_chroma << 4);
}

// ----------------------------------------------------------- inter frame

// Reference pictures carry three more planes with samples interpolated half a
// pixel right, down, and both. Filtering them once per frame makes every
// fractional position as cheap to test as a whole one.

template <typename T>
static T tap(T a, T b, T c, T d, T e, T f) {
    return a + f + 5 * (4 * (c + d) - (b + e));
}

// Each thread filters a tile four pixels wide and eight high.
kernel void interpolate(constant Encode& p [[buffer(0)]],
                        device uchar4* luma [[buffer(3)]],
                        uint2 at [[thread_position_in_grid]]) {
    int stride = p.stride / 4, height = p.size.y * 16, x = at.x, y = at.y * 8;
    short4 center[13], across[13];
    for (int i = 0; i < 13; i++) {
        device const uchar4* row = luma + clamp(y + i - 2, 0, height - 1) * stride;
        short4 v = short4(row[x]);
        short4 l = x > 0 ? short4(row[x - 1]) : v.xxxx;
        short4 r = x + 1 < stride ? short4(row[x + 1]) : v.wwww;
        center[i] = v;
        across[i] = tap<short4>(short4(l.zw, v.xy), short4(l.w, v.xyz), v, short4(v.yzw, r.x), short4(v.zw, r.xy), short4(v.w, r.xyz));
    }
    int area = stride * height;
    for (int i = 0; i < 8; i++) {
        device uchar4* out = luma + area + (y + i) * stride + x;
        short4 down = tap<short4>(center[i], center[i + 1], center[i + 2], center[i + 3], center[i + 4], center[i + 5]);
        int4 both = tap<int4>(int4(across[i]), int4(across[i + 1]), int4(across[i + 2]), int4(across[i + 3]),
                              int4(across[i + 4]), int4(across[i + 5]));
        out[0] = uchar4(clamp((across[i + 2] + 16) >> 5, short4(0), short4(255)));
        out[area] = uchar4(clamp((down + 16) >> 5, short4(0), short4(255)));
        out[2 * area] = uchar4(clamp((both + 512) >> 10, 0, 255));
    }
}

// The two samples averaged at each quarter-pixel position, as plane, x, y.
// Planes: 0 whole, 1 half right, 2 half down, 3 half both.
constant uchar4 QUARTER[16 * 2] = {
    uchar4(0, 0, 0, 0), uchar4(0, 0, 0, 0), uchar4(0, 0, 0, 0), uchar4(1, 0, 0, 0),
    uchar4(1, 0, 0, 0), uchar4(1, 0, 0, 0), uchar4(1, 0, 0, 0), uchar4(0, 1, 0, 0),
    uchar4(0, 0, 0, 0), uchar4(2, 0, 0, 0), uchar4(1, 0, 0, 0), uchar4(2, 0, 0, 0),
    uchar4(1, 0, 0, 0), uchar4(3, 0, 0, 0), uchar4(1, 0, 0, 0), uchar4(2, 1, 0, 0),
    uchar4(2, 0, 0, 0), uchar4(2, 0, 0, 0), uchar4(2, 0, 0, 0), uchar4(3, 0, 0, 0),
    uchar4(3, 0, 0, 0), uchar4(3, 0, 0, 0), uchar4(3, 0, 0, 0), uchar4(2, 1, 0, 0),
    uchar4(2, 0, 0, 0), uchar4(0, 0, 1, 0), uchar4(2, 0, 0, 0), uchar4(1, 0, 1, 0),
    uchar4(3, 0, 0, 0), uchar4(1, 0, 1, 0), uchar4(2, 1, 0, 0), uchar4(1, 0, 1, 0)};

static int vector_bits(int2 d) {
    uint2 v = 2 * uint2(abs(d)) + 1;
    uint2 log = 31 - clz(v);
    return 2 * (log.x + log.y) + 2;
}

struct Search {
    device const uchar* reference; // whole-pixel plane, then the half planes
    int stride;
    int area;
    int2 origin; // in quarter pixels, as are all vectors
    int2 limit;
    int2 predicted;
    int lambda;
    int lane;
    uchar4 a, b; // the lane's eight source pixels
    int2 best;
    int cost;

    void fetch(int2 v, thread uchar4& x, thread uchar4& y) {
        int2 at = origin + v, whole = at >> 2;
        int k = 2 * ((at.y & 3) * 4 + (at.x & 3));
        device const uchar* base =
            reference + (whole.y + (lane >> 1)) * stride + whole.x + (lane & 1) * 8;
        int4 q = int4(QUARTER[k]), r = int4(QUARTER[k + 1]);
        device const uchar* p = base + q.x * area + q.z * stride + q.y;
        device const uchar* s = base + r.x * area + r.z * stride + r.y;
        x = load4(p);
        y = load4(p + 4);
        if (k != 0) {
            x = rhadd(x, load4(s));
            y = rhadd(y, load4(s + 4));
        }
    }

    uint distance(int2 v) {
        uchar4 x, y;
        fetch(v, x, y);
        return sad4(a, x) + sad4(b, y);
    }

    // Four candidates at once, so that their memory accesses overlap.
    void test(int2 c0, int2 c1, int2 c2, int2 c3) {
        c0 = clamp(origin + c0, int2(0), limit) - origin;
        c1 = clamp(origin + c1, int2(0), limit) - origin;
        c2 = clamp(origin + c2, int2(0), limit) - origin;
        c3 = clamp(origin + c3, int2(0), limit) - origin;
        uint4 sums = simd_sum(uint4(distance(c0), distance(c1), distance(c2), distance(c3)));
        int4 costs = 16 * int4(sums) + lambda * int4(vector_bits(c0 - predicted), vector_bits(c1 - predicted),
                                                     vector_bits(c2 - predicted), vector_bits(c3 - predicted));
        if (costs.x < cost) { cost = costs.x; best = c0; }
        if (costs.y < cost) { cost = costs.y; best = c1; }
        if (costs.z < cost) { cost = costs.z; best = c2; }
        if (costs.w < cost) { cost = costs.w; best = c3; }
    }

    void around(int step) {
        int2 x = int2(step, 0), y = int2(0, step), middle = best;
        test(middle + x, middle - x, middle + y, middle - y);
    }
};

kernel void encode_inter(constant Encode& p [[buffer(0)]],
                         device const uchar* luma [[buffer(1)]],
                         device const uchar* chroma [[buffer(2)]],
                         device const uchar* ref_luma [[buffer(3)]],
                         device const uchar* ref_chroma [[buffer(4)]],
                         device uchar* out_luma [[buffer(5)]],
                         device uchar* out_chroma [[buffer(6)]],
                         device short* levels [[buffer(7)]],
                         device Block* blocks [[buffer(8)]],
                         device const Block* previous [[buffer(9)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint member [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar all_pred[BATCH * 384];
    threadgroup int all_dc[BATCH * 24];
    threadgroup uchar* pred = all_pred + member * 384;
    threadgroup int* dc = all_dc + member * 24;
    uint2 mb = uint2(group.x * BATCH + member, group.y);
    if (mb.x >= p.size.x) return;

    uint index = mb.y * p.size.x + mb.x;
    int2 picture = int2(p.size) * 16;
    int2 origin = int2(mb) * 16;

    // The stabilized camera path already tells where the background went.
    float2 center = float2(origin) + 7.5 - (float2(picture) - 1.0) / 2.0;
    float2 moved = float2(p.motion.x * center.x - p.motion.y * center.y,
                          p.motion.y * center.x + p.motion.x * center.y) + p.motion.zw;
    int2 predicted = int2(clamp(rint(4.0 * (moved - center)), -1900.0, 1900.0));

    device const uchar* row = luma + (origin.y + (lane >> 1)) * p.stride + origin.x + (lane & 1) * 8;
    Search s = {ref_luma, int(p.stride), int(p.stride) * picture.y, 4 * origin, 4 * (picture - 16),
                predicted, p.lambda, int(lane), load4(row), load4(row + 4), int2(0), INT_MAX};
    // Vectors of the previous frame track moving subjects.
    int2 grid = int2(p.size) - 1, left = max(int2(mb) - 1, 0), right = min(int2(mb) + 1, grid);
    s.test(predicted, int2(0), int2(previous[index].mv), int2(previous[mb.y * p.size.x + right.x].mv));
    if (s.cost > 16 * 256 * 5) {
        // Not background. Look for new motion on sparse rings, then descend.
        s.test(int2(previous[mb.y * p.size.x + left.x].mv), int2(previous[left.y * p.size.x + mb.x].mv),
               int2(previous[right.y * p.size.x + mb.x].mv), 4 * int2(rint(float2(predicted) / 4.0)));
        if (s.cost > 16 * 256 * 7) {
            int2 middle = s.best;
            for (int r = 16; r <= 64; r *= 2) {
                s.test(middle + int2(r, 0), middle - int2(r, 0), middle + int2(0, r), middle - int2(0, r));
                s.test(middle + int2(r, r), middle - int2(r, r), middle + int2(-r, r), middle + int2(r, -r));
            }
        }
        for (int i = 0; i < 12; i++) {
            int2 middle = s.best;
            s.around(4);
            if (all(s.best == middle)) break;
        }
        s.around(2);
    }
    s.around(1);

    int2 mv = s.best;
    {
        uchar4 x, y;
        s.fetch(mv, x, y);
        for (uint i = 0; i < 4; i++) {
            pred[lane * 8 + i] = x[i];
            pred[lane * 8 + 4 + i] = y[i];
        }
        int2 f = mv & 7, limit = picture / 2 - 1;
        for (uint i = lane; i < 64; i += 32) {
            int2 q = int2(mb) * 8 + int2(i & 7, i >> 3) + (mv >> 3);
            int2 a = clamp(q, int2(0), limit), b = clamp(q + 1, int2(0), limit);
            device const uchar* top = ref_chroma + a.y * int(p.stride);
            device const uchar* bottom = ref_chroma + b.y * int(p.stride);
            for (int c = 0; c < 2; c++) {
                int v = (8 - f.y) * ((8 - f.x) * top[a.x * 2 + c] + f.x * top[b.x * 2 + c]) +
                        f.y * ((8 - f.x) * bottom[a.x * 2 + c] + f.x * bottom[b.x * 2 + c]);
                pred[256 + c * 64 + i] = (v + 32) >> 6;
            }
        }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) blocks[index].mv = short2(mv);
    code(lane, mb, p, luma, chroma, out_luma, out_chroma, levels + index * SLOTS * 16, blocks[index], pred, dc);
}

// ----------------------------------------------------------- intra frame

// Macroblocks on one antidiagonal depend only on earlier ones.
kernel void encode_intra(constant Encode& p [[buffer(0)]],
                         device const uchar* luma [[buffer(1)]],
                         device const uchar* chroma [[buffer(2)]],
                         device uchar* out_luma [[buffer(5)]],
                         device uchar* out_chroma [[buffer(6)]],
                         device short* levels [[buffer(7)]],
                         device Block* blocks [[buffer(8)]],
                         constant uint2& first [[buffer(10)]],
                         uint group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup uchar pred[384];
    threadgroup int dc[24];
    uint2 mb = uint2(first.x + group, first.y - group);
    uint index = mb.y * p.size.x + mb.x;
    bool has_left = mb.x > 0, has_top = mb.y > 0;

    device const uchar* rec = out_luma + mb.y * 16 * p.stride + mb.x * 16;
    uint sum = 0;
    if (lane < 16) {
        if (has_top) sum += rec[int(lane) - int(p.stride)];
        if (has_left) sum += rec[int(lane * p.stride) - 1];
    }
    sum = simd_sum(sum);
    uint mean = has_left && has_top ? (sum + 16) >> 5 : (has_left || has_top ? (sum + 8) >> 4 : 128);

    uint y = lane >> 1, x = (lane & 1) * 8;
    device const uchar* row = luma + (mb.y * 16 + y) * p.stride + mb.x * 16 + x;
    uchar4 a = load4(row), b = load4(row + 4);
    uchar4 top_a = 0, top_b = 0;
    uchar left = 0;
    if (has_top) {
        top_a = load4(rec - p.stride + x);
        top_b = load4(rec - p.stride + x + 4);
    }
    if (has_left) left = rec[int(y * p.stride) - 1];
    uint costs[3] = {UINT_MAX, UINT_MAX, 0};
    if (has_top) costs[0] = simd_sum(sad4(a, top_a) + sad4(b, top_b));
    if (has_left) costs[1] = simd_sum(sad4(a, uchar4(left)) + sad4(b, uchar4(left)));
    costs[2] = simd_sum(sad4(a, uchar4(mean)) + sad4(b, uchar4(mean)));
    uint mode = costs[0] < costs[1] ? 0 : 1;
    if (costs[2] <= costs[mode]) mode = 2;
    for (uint i = 0; i < 8; i++) {
        uchar v = mode == 0 ? (i < 4 ? top_a[i] : top_b[i - 4]) : (mode == 1 ? left : uchar(mean));
        pred[lane * 8 + i] = v;
    }

    // Chroma: DC of each 4x4 block, horizontal, or vertical.
    device const uchar* crec = out_chroma + mb.y * 8 * p.stride + mb.x * 16;
    uint plane = lane & 1, quad = (lane >> 1) & 3, part = lane >> 3;
    uint2 q = uint2(quad & 1, quad >> 1);
    uint top_sum = 0, left_sum = 0;
    for (uint i = 0; i < 4; i++) {
        if (has_top) top_sum += crec[int((q.x * 4 + i) * 2 + plane) - int(p.stride)];
        if (has_left) left_sum += crec[int((q.y * 4 + i) * p.stride) - 2 + int(plane)];
    }
    uint level = 128;
    bool prefer_top = q.x == 1 && q.y == 0, prefer_left = q.x == 0 && q.y == 1;
    if (has_top && has_left && !prefer_top && !prefer_left) level = (top_sum + left_sum + 4) >> 3;
    else if (has_top && (prefer_top || !has_left)) level = (top_sum + 2) >> 2;
    else if (has_left) level = (left_sum + 2) >> 2;
    uint cy = q.y * 4 + part;
    device const uchar* c = chroma + (mb.y * 8 + cy) * p.stride + (mb.x * 8 + q.x * 4) * 2 + plane;
    uchar4 want = uchar4(c[0], c[2], c[4], c[6]), up = 0;
    uchar side = 0;
    if (has_top) {
        device const uchar* t = crec + (q.x * 8 + plane) - p.stride;
        up = uchar4(t[0], t[2], t[4], t[6]);
    }
    if (has_left) side = crec[int(cy * p.stride) - 2 + int(plane)];
    uint dc_cost = simd_sum(sad4(want, uchar4(level)));
    uint left_cost = has_left ? simd_sum(sad4(want, uchar4(side))) : UINT_MAX;
    uint top_cost = has_top ? simd_sum(sad4(want, up)) : UINT_MAX;
    uint chroma_mode = 0;
    if (left_cost < dc_cost && left_cost <= top_cost) chroma_mode = 1;
    else if (top_cost < dc_cost) chroma_mode = 2;
    uchar4 v = chroma_mode == 0 ? uchar4(level) : (chroma_mode == 1 ? uchar4(side) : up);
    for (uint i = 0; i < 4; i++) pred[256 + plane * 64 + cy * 8 + q.x * 4 + i] = v[i];

    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) {
        blocks[index].mv = short2(0);
        blocks[index].luma_mode = mode;
        blocks[index].chroma_mode = chroma_mode;
    }
    code(lane, mb, p, luma, chroma, out_luma, out_chroma, levels + index * SLOTS * 16, blocks[index], pred, dc);
}

// --------------------------------------------------------------- entropy

struct Bits {
    uint word[17];
    ulong pending; // the last `length % 32` bits, in the low end
    uint length;

    void put(uint value, uint n) { // at most 32 bits
        uint held = (length & 31) + n;
        pending = (pending << n) | value;
        if (held >= 32) word[length >> 5] = uint(pending >> (held - 32));
        length += n;
    }
    void unsigned_golomb(uint v) { put(v + 1, 2 * (31 - clz(v + 1)) + 1); }
    void signed_golomb(int v) { unsigned_golomb(v > 0 ? 2 * v - 1 : -2 * v); }
    void code(ushort entry) { put(entry & 255, entry >> 8); }
    void finish() {
        uint held = length & 31;
        if (held) word[length >> 5] = uint(pending << (32 - held));
    }
};

// Codes the levels from z[0] up to z[size - 1].
static void put_block(thread Bits& bits, device const short* z, uint size, uint context) {
    uint mask = 0;
    if (size == 4) {
        mask = dot4(*(device const short4*)z != 0, ushort4(1, 2, 4, 8));
    } else {
        for (uint i = 0; i < 4; i++)
            mask |= uint(dot4(*(device const packed_short4*)(z + 4 * i) != short4(0), ushort4(1, 2, 4, 8))) << (4 * i);
        mask &= (1u << size) - 1;
    }
    uint total = popcount(mask);
    if (total == 0) {
        bits.code(COEFF_TOKEN[context * 17 * 4]);
        return;
    }
    uint highest = 31 - clz(mask), zeros = highest + 1 - total;

    // Up to three trailing ones are part of the first code, then their signs.
    uint ones = 0, signs = 0, left = mask;
    while (left && ones < 3) {
        uint i = 31 - clz(left);
        short v = z[i];
        if (abs(v) != 1) break;
        signs = (signs << 1) | uint(v < 0);
        ones++;
        left ^= 1u << i;
    }
    ushort token = COEFF_TOKEN[(context * 17 + total) * 4 + ones];
    bits.put((uint(token & 255) << ones) | signs, (token >> 8) + ones);

    uint suffix = total > 10 && ones < 3 ? 1 : 0;
    bool first = ones < 3;
    while (left) {
        uint i = 31 - clz(left);
        left ^= 1u << i;
        int v = z[i];
        uint size_of = abs(v), n = 2 * size_of - (v > 0 ? 2 : 1);
        if (first) n -= 2;
        first = false;
        if (suffix == 0) {
            if (n < 14) bits.put(1, n + 1);
            else if (n < 30) bits.put(16 | (n - 14), 19);
            else bits.put(4096 | (n - 30), 28);
            suffix = 1;
        } else if (n < (15u << suffix)) {
            bits.put((1u << suffix) | (n & ((1u << suffix) - 1)), (n >> suffix) + 1 + suffix);
        } else {
            bits.put(4096 | (n - (15u << suffix)), 28);
        }
        if (size_of > (3u << (suffix - 1)) && suffix < 6) suffix++;
    }

    if (total < size) bits.code(context == 4 ? CHROMA_TOTAL_ZEROS[total * 4 + zeros] : TOTAL_ZEROS[total * 16 + zeros]);
    left = mask ^ (1u << highest);
    while (left && zeros) {
        uint i = 31 - clz(left), run = highest - i - 1;
        left ^= 1u << i;
        highest = i;
        bits.code(RUN_BEFORE[min(zeros, 7u) * 15 + run]);
        zeros -= run;
    }
}

static int2 median(int2 a, int2 b, int2 c) {
    return max(min(a, b), min(max(a, b), c));
}

constant uchar INTER_CBP[48] = {0,  2,  3,  7,  4,  8,  17, 13, 5,  18, 9,  14, 10, 15, 16, 11,
                                1,  32, 33, 36, 34, 37, 44, 40, 35, 45, 38, 41, 39, 42, 43, 19,
                                6,  24, 25, 20, 26, 21, 46, 28, 27, 47, 22, 29, 23, 30, 31, 12};

kernel void entropy(constant Encode& p [[buffer(0)]],
                    device const short* all_levels [[buffer(7)]],
                    device const Block* blocks [[buffer(8)]],
                    device uint* output [[buffer(11)]],
                    device uint* lengths [[buffer(12)]],
                    uint2 group [[threadgroup_position_in_grid]],
                    uint member [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup atomic_uint all_merged[BATCH * WORDS];
    threadgroup atomic_uint* merged = all_merged + member * WORDS;
    uint2 mb = uint2(group.x * BATCH + member, group.y);
    if (mb.x >= p.size.x) return;
    uint index = mb.y * p.size.x + mb.x;
    device const Block& block = blocks[index];
    device const Block* left = mb.x > 0 ? &blocks[index - 1] : nullptr;
    device const Block* top = mb.y > 0 ? &blocks[index - p.size.x] : nullptr;
    uint coded_luma = block.cbp & 15, coded_chroma = block.cbp >> 4;

    int2 mv = int2(block.mv), predicted = int2(0);
    if (!p.intra) {
        int2 a = left ? int2(left->mv) : int2(0), b = top ? int2(top->mv) : int2(0), c = int2(0);
        bool has_c = top && (mb.x + 1 < p.size.x || mb.x > 0);
        if (has_c) c = int2(blocks[index - p.size.x + (mb.x + 1 < p.size.x ? 1 : -1)].mv);
        uint available = uint(left != nullptr) + uint(top != nullptr) + uint(has_c);
        predicted = left && !top ? a : (available == 1 ? b : median(a, b, c));
        int2 skip = !left || !top || all(a == 0) || all(b == 0) ? int2(0) : predicted;
        if (block.cbp == 0 && all(mv == skip)) {
            if (lane == 0) lengths[index] = SKIPPED;
            return;
        }
    }

    Bits bits;
    bits.pending = 0;
    bits.length = 0;
    device const short* levels = all_levels + index * SLOTS * 16;
    if (lane == 0) {
        if (p.intra) {
            bits.unsigned_golomb(1 + block.luma_mode + 4 * coded_chroma + (coded_luma ? 12 : 0));
            bits.unsigned_golomb(block.chroma_mode);
            bits.put(1, 1);
        } else {
            bits.put(1, 1);
            bits.signed_golomb(mv.x - predicted.x);
            bits.signed_golomb(mv.y - predicted.y);
            bits.unsigned_golomb(INTER_CBP[block.cbp]);
            if (block.cbp) bits.put(1, 1);
        }
    } else if (lane <= SLOTS) {
        uint slot = lane - 1;
        if (slot == 17 || slot == 18) {
            if (coded_chroma) put_block(bits, levels + slot * 16, 4, 4);
        } else {
            bool is_luma = slot < 17, is_dc = slot == 0;
            uint i = is_dc ? 0 : (is_luma ? slot - 1 : slot - 3);
            bool on = is_dc ? p.intra : (is_luma ? (coded_luma >> (i >> 2)) & 1 : coded_chroma == 2);
            if (on) {
                uint2 at = is_luma ? coding_order(i) : uint2(i & 1, (i >> 1) & 1);
                uint width = is_luma ? 4 : 2, base = is_luma ? 0 : i & ~3u;
                int na = -1, nb = -1;
                if (at.x > 0) na = block.nnz[base + block_index(uint2(at.x - 1, at.y))];
                else if (left) na = left->nnz[base + block_index(uint2(width - 1, at.y))];
                if (at.y > 0) nb = block.nnz[base + block_index(uint2(at.x, at.y - 1))];
                else if (top) nb = top->nnz[base + block_index(uint2(at.x, width - 1))];
                int n = na >= 0 && nb >= 0 ? (na + nb + 1) >> 1 : max(max(na, nb), 0);
                uint context = n < 2 ? 0 : (n < 4 ? 1 : (n < 8 ? 2 : 3));
                bool ac = !is_dc && (p.intra || !is_luma);
                if (!is_dc && block.nnz[i] == 0) bits.code(COEFF_TOKEN[context * 17 * 4]);
                else put_block(bits, levels + slot * 16 + ac, 16 - ac, context);
            }
        }
    }

    bits.finish();
    uint start = simd_prefix_exclusive_sum(bits.length), total = simd_sum(bits.length);
    if (lane == 0) lengths[index] = total;
    if (total > WORDS * 32) return; // reported to the host by its length
    for (uint i = lane; i * 32 < total; i += 32) atomic_store_explicit(&merged[i], 0, memory_order_relaxed);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    uint shift = start & 31;
    for (uint i = 0; i * 32 < bits.length; i++) {
        uint at = (start >> 5) + i, w = bits.word[i];
        atomic_fetch_or_explicit(&merged[at], w >> shift, memory_order_relaxed);
        if (shift && (at + 1) * 32 < total) atomic_fetch_or_explicit(&merged[at + 1], w << (32 - shift), memory_order_relaxed);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i * 32 < total; i += 32)
        output[index * WORDS + i] = atomic_load_explicit(&merged[i], memory_order_relaxed);
}
