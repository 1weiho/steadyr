// Host half of the fast path. AVFoundation indexes the movie, VideoToolbox
// decodes groups of pictures in parallel, and Metal does all pixel work.
// Any failure is reported to the caller, which falls back to FFmpeg.

#import <AVFoundation/AVFoundation.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <VideoToolbox/VideoToolbox.h>
#include <fcntl.h>
#include <mach/mach.h>
#include <simd/simd.h>
#include <stdatomic.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

enum { SLOTS = 27, WORDS = 256, BATCH = 8, IN_FLIGHT = 4 };

// Mirrors FrameJob in metal/mod.rs.
typedef struct {
    int32_t source;
    int32_t intra;
    float warp[4];
    float motion[4];
} FrameJob;

// Mirrors Info in metal/mod.rs.
typedef struct {
    int32_t width, height;
    int32_t matrix[4]; // stored to display axes, row vectors as in CGAffineTransform
    int32_t count;     // displayed frames
    int32_t timescale;
    const int64_t *pts; // in display order, from the start of the movie
    int64_t end;
    uint64_t memory; // bytes to spend on decoded frames
} Info;

typedef void (*PreviewFn)(void *user, int32_t frame, const uint8_t *pixels);
// Waits for the next frame to encode in a stream. Returns a ticket that is
// passed on with the result, or a negative number at the end.
typedef int64_t (*NextFn)(void *user, int32_t stream, FrameJob *job);
typedef void (*PacketFn)(void *user, int64_t ticket, const uint32_t *lengths, const uint32_t *words);

// Shader parameter blocks; layouts match kernels.metal.
typedef struct {
    simd_int4 matrix;
    simd_int2 offset, chroma_offset;
    simd_uint2 size, preview;
    float scale;
} Ingest;
typedef struct {
    simd_float4 m;
    simd_uint2 size;
    uint32_t stride;
} Warp;
typedef struct {
    simd_float4 motion;
    simd_uint2 size;
    uint32_t stride;
    int32_t qp, chroma_qp, lambda;
    uint32_t intra;
} Encode;

typedef struct {
    int64_t offset, size;
    int64_t pts;
    int32_t display; // -1 when hidden by an edit list
    bool sync;
} Sample;

typedef void (^FrameHandler)(int32_t frame, CVPixelBufferRef image, dispatch_semaphore_t quota);

@interface StoredFrame : NSObject {
  @public
    id<MTLTexture> luma, chroma;
    dispatch_semaphore_t quota; // returned to the decoder after the last use
}
@end
@implementation StoredFrame
@end

@interface Engine : NSObject {
  @public
    int file;
    const uint8_t *bytes;
    size_t length;
    CMVideoFormatDescriptionRef format;
    Sample *samples;
    int32_t sample_count;
    int32_t *chunks; // sample index of every safe decoding start, then the count
    int32_t chunk_count;
    int64_t *pts;
    Info info;
    bool deep;

    id<MTLDevice> device;
    id<MTLCommandQueue> queue;
    CVMetalTextureCacheRef textures;
    id<MTLComputePipelineState> ingest_luma, ingest_chroma, preview, warp_luma, warp_chroma,
        interpolate, encode_inter, encode_intra, entropy;
    dispatch_group_t frame_kernels, encoder_kernels;
    atomic_int failures;

    uint32_t width, height; // display size
    int32_t cached;
    NSMutableArray *pictures; // one per displayed frame, NSNull when absent
    NSCondition *arrival;
    NSMutableArray<StoredFrame *> *pool; // for frames decoded a second time
    atomic_int *uses;                    // remaining, for frames outside the cache
}
@end

@implementation Engine
- (void)dealloc {
    if (frame_kernels) dispatch_group_wait(frame_kernels, DISPATCH_TIME_FOREVER);
    if (encoder_kernels) dispatch_group_wait(encoder_kernels, DISPATCH_TIME_FOREVER);
    if (textures) CFRelease(textures);
    if (format) CFRelease(format);
    if (bytes) munmap((void *)bytes, length);
    if (file >= 0) close(file);
    free(samples);
    free(chunks);
    free(pts);
    free(uses);
}
@end

static int by_pts(const void *a, const void *b) {
    int64_t x = (*(Sample *const *)a)->pts, y = (*(Sample *const *)b)->pts;
    return (x > y) - (x < y);
}

// At most a third of memory, and only what can be had without swapping.
static uint64_t cache_budget(void) {
    uint64_t limit = NSProcessInfo.processInfo.physicalMemory / 3;
    vm_statistics64_data_t vm;
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    mach_port_t host = mach_host_self();
    kern_return_t status = host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm, &count);
    mach_port_deallocate(mach_task_self(), host);
    if (status != KERN_SUCCESS) return limit / 4;
    uint64_t available = ((uint64_t)vm.free_count + vm.inactive_count + vm.purgeable_count) * vm_kernel_page_size;
    return MIN(limit, available / 4 * 3);
}

static bool index_movie(Engine *e, const char *path) {
    NSURL *url = [NSURL fileURLWithFileSystemRepresentation:path isDirectory:NO relativeToURL:nil];
    AVURLAsset *asset = [AVURLAsset URLAssetWithURL:url
                                            options:@{AVURLAssetPreferPreciseDurationAndTimingKey : @YES}];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    NSArray<AVAssetTrack *> *tracks = [asset tracksWithMediaType:AVMediaTypeVideo];
#pragma clang diagnostic pop
    // With several video tracks FFmpeg's stream order decides; do not guess.
    if (tracks.count != 1) return false;
    AVAssetTrack *track = tracks[0];
    if (track.formatDescriptions.count != 1 || !track.canProvideSampleCursors) return false;
    e->format = (CMVideoFormatDescriptionRef)CFRetain((__bridge CFTypeRef)track.formatDescriptions[0]);

    CMVideoDimensions size = CMVideoFormatDescriptionGetDimensions(e->format);
    CGRect clean = CMVideoFormatDescriptionGetCleanAperture(e->format, false);
    CGSize shape = CMVideoFormatDescriptionGetPresentationDimensions(e->format, true, false);
    if (clean.size.width != size.width || clean.size.height != size.height ||
        fabs(shape.width - size.width) > 0.01 || size.width % 2 || size.height % 2)
        return false;
    CGAffineTransform t = track.preferredTransform;
    double m[4] = {t.a, t.b, t.c, t.d};
    int nonzero = 0;
    for (int i = 0; i < 4; i++) {
        e->info.matrix[i] = (int)lround(m[i]);
        if (fabs(m[i] - e->info.matrix[i]) > 1e-3 || abs(e->info.matrix[i]) > 1) return false;
        nonzero += e->info.matrix[i] != 0;
    }
    if (nonzero != 2 || (t.a != 0) != (t.d != 0) || (t.a != 0) == (t.b != 0)) return false;

    // One edit is a trim or an initial delay. Anything else needs a real player.
    CMTimeRange media = kCMTimeRangeInvalid;
    CMTime start = kCMTimeZero;
    for (AVAssetTrackSegment *segment in track.segments) {
        if (segment.empty) continue;
        if (CMTIMERANGE_IS_VALID(media)) return false;
        media = segment.timeMapping.source;
        start = segment.timeMapping.target.start;
        if (CMTimeCompare(media.duration, segment.timeMapping.target.duration) != 0) return false;
    }
    if (!CMTIMERANGE_IS_VALID(media)) return false;

    e->file = open(path, O_RDONLY);
    struct stat st;
    if (e->file < 0 || fstat(e->file, &st) || st.st_size == 0) return false;
    e->length = (size_t)st.st_size;
    void *map = mmap(NULL, e->length, PROT_READ, MAP_PRIVATE, e->file, 0);
    if (map == MAP_FAILED) return false;
    e->bytes = map;

    AVSampleCursor *cursor = [track makeSampleCursorAtFirstSampleInDecodeOrder];
    if (!cursor) return false;
    int32_t scale = track.naturalTimeScale, capacity = 0;
    CMTime shift = CMTimeSubtract(start, media.start), finish = CMTimeRangeGetEnd(media);
    int64_t end = 0;
    do {
        if (e->sample_count == capacity) {
            capacity = capacity ? capacity * 2 : 4096;
            e->samples = realloc(e->samples, capacity * sizeof(Sample));
        }
        AVSampleCursorStorageRange range = cursor.currentSampleStorageRange;
        CMTime at = cursor.presentationTimeStamp;
        if (range.offset < 0 || range.length <= 0 || range.offset + range.length > st.st_size ||
            !CMTIME_IS_NUMERIC(at))
            return false;
        CMTime shown = CMTimeConvertScale(CMTimeAdd(at, shift), scale, kCMTimeRoundingMethod_RoundHalfAwayFromZero);
        bool visible = CMTimeCompare(at, media.start) >= 0 && CMTimeCompare(at, finish) < 0;
        e->samples[e->sample_count++] =
            (Sample){range.offset, range.length, shown.value, visible ? 0 : -1,
                     (bool)cursor.currentSampleSyncInfo.sampleIsFullSync};
        if (visible) {
            CMTime until = CMTimeConvertScale(CMTimeAdd(shown, cursor.currentSampleDuration), scale,
                                              kCMTimeRoundingMethod_RoundHalfAwayFromZero);
            if (until.value > end) end = until.value;
        }
    } while ([cursor stepInDecodeOrderByCount:1] == 1);

    int32_t n = e->sample_count, shown = 0;
    if (!e->samples[0].sync) return false;
    Sample **order = malloc(n * sizeof(Sample *));
    for (int32_t i = 0; i < n; i++)
        if (e->samples[i].display == 0) order[shown++] = &e->samples[i];
    qsort(order, shown, sizeof(Sample *), by_pts);
    e->pts = malloc((shown + 1) * sizeof(int64_t));
    for (int32_t i = 0; i < shown; i++) {
        order[i]->display = i;
        e->pts[i] = order[i]->pts;
    }
    free(order);
    if (shown == 0) return false;

    // A sync sample is a safe split only if nothing after it is shown before
    // it: open groups of pictures reference frames across the boundary.
    e->chunks = malloc((n + 1) * sizeof(int32_t));
    int64_t earliest = INT64_MAX;
    int32_t splits = 0;
    for (int32_t i = n - 1; i >= 0; i--) {
        if (e->samples[i].pts < earliest) earliest = e->samples[i].pts;
        if (i == 0 || (e->samples[i].sync && earliest == e->samples[i].pts)) e->chunks[splits++] = i;
    }
    for (int32_t i = 0; i < splits / 2; i++) {
        int32_t swap = e->chunks[i];
        e->chunks[i] = e->chunks[splits - 1 - i];
        e->chunks[splits - 1 - i] = swap;
    }
    e->chunks[splits] = n;
    e->chunk_count = splits;

    NSNumber *depth = (__bridge NSNumber *)CMFormatDescriptionGetExtension(
        e->format, kCMFormatDescriptionExtension_BitsPerComponent);
    FourCharCode codec = CMFormatDescriptionGetMediaSubType(e->format);
    e->deep = depth ? depth.intValue > 8 : codec == kCMVideoCodecType_HEVC;
    e->info.width = size.width;
    e->info.height = size.height;
    e->info.count = shown;
    e->info.timescale = scale;
    e->info.pts = e->pts;
    e->info.end = end;
    return true;
}

// Wakes everyone waiting for a frame so that they can notice.
static void fail(Engine *e) {
    atomic_fetch_add(&e->failures, 1);
    [e->arrival lock];
    [e->arrival broadcast];
    [e->arrival unlock];
}

typedef struct {
    const char *name;
    id<MTLComputePipelineState> __strong *slot;
    bool wide; // written for one 32-lane SIMD group
} Kernel;

static void compile(Engine *e, NSString *source, const Kernel *kernels, size_t count) {
    id<MTLLibrary> library = [e->device newLibraryWithSource:source options:nil error:nil];
    if (!library) {
        fail(e);
        return;
    }
    dispatch_apply(count, DISPATCH_APPLY_AUTO, ^(size_t i) {
        id<MTLFunction> function = [library newFunctionWithName:@(kernels[i].name)];
        id<MTLComputePipelineState> state =
            function ? [e->device newComputePipelineStateWithFunction:function error:nil] : nil;
        if (!state || (kernels[i].wide && state.threadExecutionWidth != 32)) fail(e);
        *kernels[i].slot = state;
    });
}

void *steadyr_open(const char *path, const char *frame_source, const char *encoder_source, Info *info) {
    @autoreleasepool {
        Engine *e = [Engine new];
        e->file = -1;
        e->device = MTLCreateSystemDefaultDevice();
        if (!e->device || ![e->device supportsFamily:MTLGPUFamilyApple7]) return NULL;
        // The small library is needed first; the encoder can finish compiling
        // while frames are being analyzed.
        e->frame_kernels = dispatch_group_create();
        e->encoder_kernels = dispatch_group_create();
        NSString *frames = @(frame_source), *encoder = @(encoder_source);
        __unsafe_unretained Engine *raw = e;
        dispatch_queue_t concurrent = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
        dispatch_group_async(e->frame_kernels, concurrent, ^{
            @autoreleasepool {
                Kernel kernels[] = {{"ingest_luma", &raw->ingest_luma, false},
                                    {"ingest_chroma", &raw->ingest_chroma, false},
                                    {"preview", &raw->preview, false}};
                compile(raw, frames, kernels, 3);
            }
        });
        dispatch_group_async(e->encoder_kernels, concurrent, ^{
            @autoreleasepool {
                Kernel kernels[] = {{"warp_luma", &raw->warp_luma, false},
                                    {"warp_chroma", &raw->warp_chroma, false},
                                    {"interpolate", &raw->interpolate, false},
                                    {"encode_inter", &raw->encode_inter, true},
                                    {"encode_intra", &raw->encode_intra, true},
                                    {"entropy", &raw->entropy, true}};
                compile(raw, encoder, kernels, 6);
            }
        });
        e->queue = [e->device newCommandQueueWithMaxCommandBufferCount:256];
        if (!index_movie(e, path)) return NULL;
        if (CVMetalTextureCacheCreate(NULL, NULL, e->device, NULL, &e->textures)) return NULL;
        e->info.memory = cache_budget();
        *info = e->info;
        return (void *)CFBridgingRetain(e);
    }
}

void steadyr_close(void *handle) {
    @autoreleasepool { CFBridgingRelease(handle); }
}

// ---------------------------------------------------------------- decoding

typedef struct {
    __unsafe_unretained Engine *engine;
    __unsafe_unretained FrameHandler handler;
    __unsafe_unretained dispatch_semaphore_t quota;
} Session;

static void decoded(void *context, void *frame, OSStatus status, VTDecodeInfoFlags flags,
                    CVImageBufferRef image, CMTime pts, CMTime duration) {
    Session *s = context;
    int32_t display = (int32_t)(intptr_t)frame;
    if (status || !image) {
        fail(s->engine);
    } else if (display >= 0) {
        s->handler(display, image, s->quota);
        return;
    }
    dispatch_semaphore_signal(s->quota);
}

static void decode_chunk(Engine *e, VTDecompressionSessionRef session, dispatch_semaphore_t quota, int32_t chunk,
                         const uint8_t *wanted) {
    for (int32_t i = e->chunks[chunk]; i < e->chunks[chunk + 1] && !atomic_load(&e->failures); i++) {
        Sample *s = &e->samples[i];
        CMBlockBufferRef block = NULL;
        CMSampleBufferRef sample = NULL;
        size_t size = (size_t)s->size;
        CMSampleTimingInfo timing = {kCMTimeInvalid, CMTimeMake(s->pts, e->info.timescale), kCMTimeInvalid};
        dispatch_semaphore_wait(quota, DISPATCH_TIME_FOREVER);
        OSStatus status = CMBlockBufferCreateWithMemoryBlock(NULL, (void *)(e->bytes + s->offset), size, kCFAllocatorNull,
                                                             NULL, 0, size, 0, &block);
        if (!status)
            status = CMSampleBufferCreateReady(NULL, block, e->format, 1, 1, &timing, 1, &size, &sample);
        int32_t display = s->display >= 0 && wanted[s->display] ? s->display : -1;
        if (!status) {
            // A failure here is also delivered to the callback, except when the
            // session rejects the frame outright.
            status = VTDecompressionSessionDecodeFrame(session, sample, kVTDecodeFrame_EnableAsynchronousDecompression,
                                                       (void *)(intptr_t)display, NULL);
        }
        if (status) {
            fail(e);
            dispatch_semaphore_signal(quota);
        }
        if (sample) CFRelease(sample);
        if (block) CFRelease(block);
    }
}

// Decodes every chunk containing a wanted frame, roughly in order. Each worker
// has its own quota, so the oldest chunk can always make progress. The media
// engine is the bottleneck of analysis, so helpers decode on the CPU as well.
static void decode(Engine *e, const uint8_t *wanted, int workers, int helpers, int quota_size, FrameHandler handler) {
    __block atomic_int next = 0;
    dispatch_apply(workers + helpers, DISPATCH_APPLY_AUTO, ^(size_t worker) {
        bool helper = worker >= (size_t)workers;
        dispatch_semaphore_t quota = dispatch_semaphore_create(0);
        for (int i = 0; i < quota_size; i++) dispatch_semaphore_signal(quota);
        VTDecompressionSessionRef session = NULL;
        Session context = {e, handler, quota};
        for (;;) {
            int32_t chunk = atomic_fetch_add(&next, 1);
            if (chunk >= e->chunk_count || atomic_load(&e->failures)) break;
            bool needed = false;
            for (int32_t i = e->chunks[chunk]; i < e->chunks[chunk + 1] && !needed; i++)
                needed = e->samples[i].display >= 0 && wanted[e->samples[i].display];
            if (!needed) continue;
            if (!session) {
                VTDecompressionOutputCallbackRecord callback = {decoded, &context};
                NSDictionary *pixels = @{
                    (id)kCVPixelBufferPixelFormatTypeKey :
                        @(e->deep ? kCVPixelFormatType_420YpCbCr10BiPlanarVideoRange
                                  : kCVPixelFormatType_420YpCbCr8BiPlanarVideoRange),
                    (id)kCVPixelBufferMetalCompatibilityKey : @YES,
                    (id)kCVPixelBufferIOSurfacePropertiesKey : @{}
                };
                NSDictionary *software = @{
                    (id)kVTVideoDecoderSpecification_EnableHardwareAcceleratedVideoDecoder : @NO
                };
                CFDictionaryRef decoder = helper ? (__bridge CFDictionaryRef)software : NULL;
                if (VTDecompressionSessionCreate(NULL, e->format, decoder, (__bridge CFDictionaryRef)pixels, &callback,
                                                 &session)) {
                    fail(e);
                    break;
                }
            }
            @autoreleasepool { decode_chunk(e, session, quota, chunk, wanted); }
        }
        if (session) {
            VTDecompressionSessionWaitForAsynchronousFrames(session);
            VTDecompressionSessionInvalidate(session);
            CFRelease(session);
        }
        // Frames may still be on the GPU; their completion handlers use the quota.
        for (int i = 0; i < quota_size; i++) dispatch_semaphore_wait(quota, DISPATCH_TIME_FOREVER);
        for (int i = 0; i < quota_size; i++) dispatch_semaphore_signal(quota);
    });
}

static id<MTLTexture> new_texture(Engine *e, MTLPixelFormat format, uint32_t width, uint32_t height) {
    MTLTextureDescriptor *d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                                                 width:width
                                                                                height:height
                                                                             mipmapped:NO];
    d.storageMode = MTLStorageModePrivate;
    d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    return [e->device newTextureWithDescriptor:d];
}

static StoredFrame *new_picture(Engine *e) {
    StoredFrame *p = [StoredFrame new];
    p->luma = new_texture(e, MTLPixelFormatR8Unorm, e->width, e->height);
    p->chroma = new_texture(e, MTLPixelFormatRG8Unorm, e->width / 2, e->height / 2);
    return p->luma && p->chroma ? p : nil;
}

static void dispatch(id<MTLComputeCommandEncoder> encoder, id<MTLComputePipelineState> state, NSUInteger width,
                     NSUInteger height) {
    [encoder setComputePipelineState:state];
    [encoder dispatchThreads:MTLSizeMake(width, height, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)];
}

// Copies a decoded frame into display orientation and optionally shrinks it.
static bool ingest(Engine *e, CVPixelBufferRef image, StoredFrame *into, id<MTLBuffer> preview, simd_uint2 size,
                   void (^done)(bool)) {
    if (CVPixelBufferGetWidth(image) != (size_t)e->info.width ||
        CVPixelBufferGetHeight(image) != (size_t)e->info.height) return false;
    CVMetalTextureRef planes[2] = {NULL, NULL};
    for (int i = 0; i < 2; i++) {
        MTLPixelFormat format = e->deep ? (i ? MTLPixelFormatRG16Unorm : MTLPixelFormatR16Unorm)
                                        : (i ? MTLPixelFormatRG8Unorm : MTLPixelFormatR8Unorm);
        if (CVMetalTextureCacheCreateTextureFromImage(NULL, e->textures, image, NULL, format,
                                                      CVPixelBufferGetWidthOfPlane(image, i),
                                                      CVPixelBufferGetHeightOfPlane(image, i), i, &planes[i])) {
            if (planes[0]) CFRelease(planes[0]);
            return false;
        }
    }
    const int32_t *m = e->info.matrix;
    int w = e->info.width, h = e->info.height;
    // Rows of the inverse of a signed permutation; negative axes start at the far edge.
    simd_int2 far = {m[0] + m[1] < 0, m[2] + m[3] < 0};
    Ingest p = {
        .matrix = {m[0], m[1], m[2], m[3]},
        .offset = {far.x * (w - 1), far.y * (h - 1)},
        .chroma_offset = {far.x * (w / 2 - 1), far.y * (h / 2 - 1)},
        .size = {e->width, e->height},
        .preview = size,
        // 10-bit samples sit in the high bits of 16.
        .scale = e->deep ? 65535.0f / 65280.0f : 1.0f,
    };
    id<MTLCommandBuffer> commands = [e->queue commandBuffer];
    id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
    [encoder setBytes:&p length:sizeof p atIndex:0];
    [encoder setTexture:CVMetalTextureGetTexture(planes[0]) atIndex:0];
    if (preview) {
        [encoder setBuffer:preview offset:0 atIndex:1];
        dispatch(encoder, e->preview, size.x, size.y);
    }
    if (into) {
        [encoder setTexture:into->luma atIndex:1];
        dispatch(encoder, e->ingest_luma, e->width, e->height);
        [encoder setTexture:CVMetalTextureGetTexture(planes[1]) atIndex:0];
        [encoder setTexture:into->chroma atIndex:1];
        dispatch(encoder, e->ingest_chroma, e->width / 2, e->height / 2);
    }
    [encoder endEncoding];
    CFTypeRef first = planes[0], second = planes[1];
    [commands addCompletedHandler:^(id<MTLCommandBuffer> finished) {
        CFRelease(first);
        CFRelease(second);
        done(finished.status == MTLCommandBufferStatusCompleted);
    }];
    [commands commit];
    return true;
}

static bool ready(Engine *e, dispatch_group_t kernels) {
    dispatch_group_wait(kernels, DISPATCH_TIME_FOREVER);
    return atomic_load(&e->failures) == 0;
}

// Sets the display size and the number of leading frames to keep decoded.
// Must come before analysis and rendering, which may then overlap.
void steadyr_prepare(void *handle, int32_t width, int32_t height, int32_t cached) {
    @autoreleasepool {
        Engine *e = (__bridge Engine *)handle;
        e->width = (uint32_t)width;
        e->height = (uint32_t)height;
        e->cached = cached;
        e->arrival = [NSCondition new];
        e->pool = [NSMutableArray new];
        e->uses = calloc(e->info.count, sizeof(atomic_int));
        e->pictures = [NSMutableArray new];
        for (int32_t i = 0; i < e->info.count; i++) [e->pictures addObject:NSNull.null];
    }
}

// Makes everything in progress stop as soon as possible and report failure.
void steadyr_cancel(void *handle) {
    @autoreleasepool { fail((__bridge Engine *)handle); }
}

int32_t steadyr_analyze(void *handle, int32_t preview_width, int32_t preview_height, const uint8_t *wanted,
                        PreviewFn deliver, void *user) {
    @autoreleasepool {
        Engine *e = (__bridge Engine *)handle;
        if (!ready(e, e->frame_kernels)) return 1;
        int32_t cached = e->cached;
        NSMutableArray<id<MTLBuffer>> *spare = [NSMutableArray new];
        simd_uint2 size = {(uint32_t)preview_width, (uint32_t)preview_height};
        decode(e, wanted, 4, 2, 6, ^(int32_t frame, CVPixelBufferRef image, dispatch_semaphore_t quota) {
            @autoreleasepool {
                id<MTLBuffer> buffer = nil;
                @synchronized(spare) {
                    buffer = spare.lastObject;
                    if (buffer) [spare removeLastObject];
                }
                if (!buffer)
                    buffer = [e->device newBufferWithLength:size.x * size.y options:MTLResourceStorageModeShared];
                StoredFrame *picture = frame < cached ? new_picture(e) : nil;
                bool started = buffer && (picture || frame >= cached) &&
                               ingest(e, image, picture, buffer, size, ^(bool ok) {
                                   if (ok) deliver(user, frame, buffer.contents);
                                   else fail(e);
                                   @synchronized(spare) { [spare addObject:buffer]; }
                                   if (picture) {
                                       [e->arrival lock];
                                       e->pictures[frame] = picture;
                                       [e->arrival broadcast];
                                       [e->arrival unlock];
                                   }
                                   dispatch_semaphore_signal(quota);
                               });
                if (!started) {
                    fail(e);
                    dispatch_semaphore_signal(quota);
                }
            }
        });
        CVMetalTextureCacheFlush(e->textures, 0);
        return atomic_load(&e->failures);
    }
}

// ---------------------------------------------------------------- encoding

// Blocks until a frame that did not fit in the cache has been decoded again.
static StoredFrame *take_picture(Engine *e, int32_t frame) {
    [e->arrival lock];
    id picture;
    while ((picture = e->pictures[frame]) == NSNull.null && !atomic_load(&e->failures)) [e->arrival wait];
    [e->arrival unlock];
    return picture == NSNull.null ? nil : picture;
}

typedef struct {
    int32_t qp, chroma_qp, lambda;
} Quality;

typedef struct {
    NextFn next;
    PacketFn deliver;
    void *user;
} Client;

// Encodes the frames of one stream in order, on a queue of its own.
static bool encode_stream(Engine *e, int32_t stream, Quality quality, Client client) {
    uint32_t across = (e->width + 15) / 16, down = (e->height + 15) / 16, blocks = across * down;
    uint32_t stride = across * 16;
    size_t size = (size_t)stride * down * 16;
    MTLResourceOptions private = MTLResourceStorageModePrivate;
    id<MTLCommandQueue> queue = [e->device newCommandQueue];
    id<MTLBuffer> source_luma = [e->device newBufferWithLength:size options:private];
    id<MTLBuffer> source_chroma = [e->device newBufferWithLength:size / 2 options:private];
    id<MTLBuffer> levels = [e->device newBufferWithLength:(size_t)blocks * SLOTS * 32 options:private];
    // The current and the previous frame; luma has its half-pixel planes attached.
    id<MTLBuffer> luma[2], chroma[2], info[2], words[IN_FLIGHT], lengths[IN_FLIGHT];
    dispatch_semaphore_t gates[IN_FLIGHT];
    bool allocated = queue && source_luma && source_chroma && levels;
    for (int i = 0; i < 2; i++) {
        luma[i] = [e->device newBufferWithLength:size * 4 options:private];
        chroma[i] = [e->device newBufferWithLength:size / 2 options:private];
        info[i] = [e->device newBufferWithLength:blocks * 32 options:private];
        allocated = allocated && luma[i] && chroma[i] && info[i];
    }
    for (int i = 0; i < IN_FLIGHT; i++) {
        words[i] = [e->device newBufferWithLength:(size_t)blocks * WORDS * 4 options:MTLResourceStorageModeShared];
        lengths[i] = [e->device newBufferWithLength:blocks * 4 options:MTLResourceStorageModeShared];
        gates[i] = dispatch_semaphore_create(1);
        allocated = allocated && words[i] && lengths[i];
    }
    if (!allocated) return false;

    dispatch_group_t deliveries = dispatch_group_create();
    dispatch_queue_t concurrent = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    for (int turn = 0; !atomic_load(&e->failures); turn++) {
        @autoreleasepool {
            FrameJob job;
            int64_t ticket = client.next(client.user, stream, &job);
            if (ticket < 0) break;
            StoredFrame *picture = take_picture(e, job.source);
            if (!picture) break;
            int slot = turn % IN_FLIGHT, now = turn & 1, before = !now;
            dispatch_semaphore_t gate = gates[slot];
            dispatch_semaphore_wait(gate, DISPATCH_TIME_FOREVER);

            Warp warp = {{job.warp[0], job.warp[1], job.warp[2], job.warp[3]}, {e->width, e->height}, stride};
            Encode encode = {{job.motion[0], job.motion[1], job.motion[2], job.motion[3]},
                             {across, down},
                             stride,
                             quality.qp,
                             quality.chroma_qp,
                             quality.lambda,
                             (uint32_t)job.intra};
            id<MTLCommandBuffer> commands = [queue commandBuffer];
            id<MTLComputeCommandEncoder> encoder = [commands computeCommandEncoder];
            [encoder setBytes:&warp length:sizeof warp atIndex:0];
            [encoder setTexture:picture->luma atIndex:0];
            [encoder setBuffer:source_luma offset:0 atIndex:1];
            dispatch(encoder, e->warp_luma, stride / 4, down * 16);
            [encoder setTexture:picture->chroma atIndex:0];
            [encoder setBuffer:source_chroma offset:0 atIndex:1];
            dispatch(encoder, e->warp_chroma, stride / 4, down * 8);

            [encoder setBytes:&encode length:sizeof encode atIndex:0];
            [encoder setBuffer:source_luma offset:0 atIndex:1];
            [encoder setBuffer:source_chroma offset:0 atIndex:2];
            [encoder setBuffer:luma[before] offset:0 atIndex:3];
            [encoder setBuffer:chroma[before] offset:0 atIndex:4];
            [encoder setBuffer:luma[now] offset:0 atIndex:5];
            [encoder setBuffer:chroma[now] offset:0 atIndex:6];
            [encoder setBuffer:levels offset:0 atIndex:7];
            [encoder setBuffer:info[now] offset:0 atIndex:8];
            [encoder setBuffer:info[before] offset:0 atIndex:9];
            MTLSize batches = MTLSizeMake((across + BATCH - 1) / BATCH, down, 1);
            MTLSize lanes = MTLSizeMake(32, 1, 1), wide = MTLSizeMake(32 * BATCH, 1, 1);
            if (job.intra) {
                [encoder setComputePipelineState:e->encode_intra];
                for (uint32_t d = 0; d < across + down - 1; d++) {
                    uint32_t y = d < down ? d : down - 1;
                    simd_uint2 first = {d - y, y};
                    uint32_t groups = MIN(y + 1, across - first.x);
                    [encoder setBytes:&first length:sizeof first atIndex:10];
                    [encoder dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:lanes];
                }
            } else {
                dispatch(encoder, e->interpolate, across * 4, down * 2);
                [encoder setComputePipelineState:e->encode_inter];
                [encoder dispatchThreadgroups:batches threadsPerThreadgroup:wide];
            }
            [encoder setComputePipelineState:e->entropy];
            [encoder setBuffer:words[slot] offset:0 atIndex:11];
            [encoder setBuffer:lengths[slot] offset:0 atIndex:12];
            [encoder dispatchThreadgroups:batches threadsPerThreadgroup:wide];
            [encoder endEncoding];

            // Cached frames stay: a change of zoom may ask for them again.
            bool release = job.source >= e->cached && atomic_fetch_sub(&e->uses[job.source], 1) == 1;
            if (release) {
                [e->arrival lock];
                e->pictures[job.source] = NSNull.null;
                [e->arrival unlock];
            }
            id<MTLBuffer> out_words = words[slot], out_lengths = lengths[slot];
            dispatch_group_enter(deliveries);
            [commands addCompletedHandler:^(id<MTLCommandBuffer> finished) {
                if (finished.status != MTLCommandBufferStatusCompleted) fail(e);
                if (release && picture->quota) {
                    dispatch_semaphore_t quota = picture->quota;
                    @synchronized(e->pool) { [e->pool addObject:picture]; }
                    dispatch_semaphore_signal(quota);
                }
                dispatch_async(concurrent, ^{
                    if (!atomic_load(&e->failures)) client.deliver(client.user, ticket, out_lengths.contents, out_words.contents);
                    dispatch_semaphore_signal(gate);
                    dispatch_group_leave(deliveries);
                });
            }];
            [commands commit];
        }
    }
    dispatch_group_wait(deliveries, DISPATCH_TIME_FOREVER);
    return true;
}

// Decodes frames that did not fit in the cache a second time, ahead of use.
static void decode_uncached(Engine *e, const uint8_t *wanted) {
    NSMutableArray<StoredFrame *> *pool = e->pool;
    int workers = (uint64_t)e->width * e->height > 16000000 ? 2 : 3;
    // Enough for the deepest frame reordering that H.264 and HEVC allow.
    decode(e, wanted, workers, 0, 20, ^(int32_t frame, CVPixelBufferRef image, dispatch_semaphore_t quota) {
        @autoreleasepool {
            StoredFrame *picture = nil;
            @synchronized(pool) {
                picture = pool.lastObject;
                if (picture) [pool removeLastObject];
            }
            if (!picture) picture = new_picture(e);
            bool started = picture && ingest(e, image, picture, nil, (simd_uint2){1, 1}, ^(bool ok) {
                if (!ok) fail(e);
                picture->quota = quota;
                [e->arrival lock];
                e->pictures[frame] = picture;
                [e->arrival broadcast];
                [e->arrival unlock];
            });
            if (!started) {
                fail(e);
                dispatch_semaphore_signal(quota);
            }
        }
    });
}

// Supplies `steadyr_render` with frames outside the cache. `uses` counts how
// often each displayed frame will be encoded. Returns when all are decoded.
void steadyr_decode_again(void *handle, const int32_t *uses) {
    @autoreleasepool {
        Engine *e = (__bridge Engine *)handle;
        uint8_t *wanted = calloc(e->info.count, 1);
        for (int32_t i = e->cached; i < e->info.count; i++) {
            wanted[i] = uses[i] > 0;
            atomic_store(&e->uses[i], uses[i]);
        }
        dispatch_group_t decoding = dispatch_group_create();
        dispatch_group_async(decoding, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
            decode_uncached(e, wanted);
        });
        while (dispatch_group_wait(decoding, dispatch_time(DISPATCH_TIME_NOW, 20 * NSEC_PER_MSEC))) {
            if (!atomic_load(&e->failures)) continue;
            // Nobody will consume these frames; return them so decoding can end.
            [e->arrival lock];
            for (int32_t i = e->cached; i < e->info.count; i++) {
                if (e->pictures[i] == NSNull.null) continue;
                StoredFrame *picture = e->pictures[i];
                e->pictures[i] = NSNull.null;
                if (picture->quota) dispatch_semaphore_signal(picture->quota);
            }
            [e->arrival unlock];
        }
        free(wanted);
    }
}

int32_t steadyr_render(void *handle, int32_t streams, int32_t qp, int32_t chroma_qp, int32_t lambda, NextFn next,
                       PacketFn deliver, void *user) {
    @autoreleasepool {
        Engine *e = (__bridge Engine *)handle;
        if (!ready(e, e->encoder_kernels)) return 1;
        // Threads rather than dispatch_apply: every stream must make progress.
        dispatch_group_t encoding = dispatch_group_create();
        for (int32_t i = 0; i < streams; i++) {
            dispatch_group_enter(encoding);
            [NSThread detachNewThreadWithBlock:^{
                NSThread.currentThread.qualityOfService = NSQualityOfServiceUserInitiated;
                @autoreleasepool {
                    if (!encode_stream(e, i, (Quality){qp, chroma_qp, lambda}, (Client){next, deliver, user})) fail(e);
                }
                dispatch_group_leave(encoding);
            }];
        }
        dispatch_group_wait(encoding, DISPATCH_TIME_FOREVER);
        return atomic_load(&e->failures);
    }
}
