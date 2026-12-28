// Conversion of decoded frames to 8-bit textures in display orientation, and
// the small grayscale previews used for motion analysis.

struct Ingest {
    // Display to stored coordinates: stored = (m.xy·p, m.zw·p) + offset.
    int4 matrix;
    int2 offset;
    int2 chroma_offset;
    uint2 size;
    uint2 preview;
    float scale; // sample to 8-bit code value, divided by 255
};

static int2 stored(constant Ingest& p, int2 at) {
    return p.matrix.xz * at.x + p.matrix.yw * at.y;
}

kernel void ingest_luma(texture2d<float, access::read> src [[texture(0)]],
                        texture2d<float, access::write> dst [[texture(1)]],
                        constant Ingest& p [[buffer(0)]],
                        uint2 at [[thread_position_in_grid]]) {
    int2 q = stored(p, int2(at)) + p.offset;
    dst.write(float4(src.read(uint2(q)).r * p.scale), at);
}

kernel void ingest_chroma(texture2d<float, access::read> src [[texture(0)]],
                          texture2d<float, access::write> dst [[texture(1)]],
                          constant Ingest& p [[buffer(0)]],
                          uint2 at [[thread_position_in_grid]]) {
    int2 q = stored(p, int2(at)) + p.chroma_offset;
    dst.write(float4(src.read(uint2(q)).rg * p.scale, 0, 0), at);
}

// Exact box filter, expanded from video to full range.
kernel void preview(texture2d<float, access::read> src [[texture(0)]],
                    device uchar* dst [[buffer(1)]],
                    constant Ingest& p [[buffer(0)]],
                    uint2 at [[thread_position_in_grid]]) {
    float2 step = float2(p.size) / float2(p.preview);
    float2 lo = float2(at) * step;
    float2 hi = min(lo + step, float2(p.size));
    uint2 first = uint2(lo), last = min(uint2(ceil(hi)), p.size);
    float sum = 0, weight = 0;
    for (uint y = first.y; y < last.y; y++) {
        float wy = min(hi.y, float(y + 1)) - max(lo.y, float(y));
        for (uint x = first.x; x < last.x; x++) {
            float w = wy * (min(hi.x, float(x + 1)) - max(lo.x, float(x)));
            int2 q = stored(p, int2(x, y)) + p.offset;
            sum += w * src.read(uint2(q)).r;
            weight += w;
        }
    }
    float code = sum / weight * p.scale * 255.0;
    dst[at.y * p.preview.x + at.x] = uchar(clamp((code - 16.0) * (255.0 / 219.0) + 0.5, 0.0, 255.0));
}
