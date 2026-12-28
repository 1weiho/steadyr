# Steadyr

Steadyr is a Rust command-line tool that stabilizes handheld video. By default, it smooths out shake, slight rotation, and small changes in scale while preserving intentional camera movement. All processing runs locally.

## Quick Start

You need a Rust toolchain with Cargo and support for the 2024 edition. Make sure `ffmpeg` and `ffprobe` are on your `PATH` and that FFmpeg includes the libx264 and AAC encoders. Steadyr does not require OpenCV or libvidstab.

On a Mac with Apple silicon and macOS 13 or later, Steadyr decodes, stabilizes, and encodes on the GPU and media engine. Building it there also requires the Xcode Command Line Tools. Other systems use FFmpeg and the CPU for everything.

From the project root, install Steadyr and stabilize a video:

```sh
cargo install --path . --locked
steadyr input.mp4
```

Steadyr writes `input.stabilized.mp4` next to the source video. It refuses to overwrite existing files. Progress goes to stderr. On success, stdout contains only the output path.

To run without installing:

```sh
cargo run --release --locked -- input.mp4 -o result.mp4
```

## Tuning Stabilization

Start with a 5–10 second clip that shows the camera starting, moving steadily, and stopping. Save each version under a different name so you can compare the results.

```sh
# Correct vertical bounce without introducing changes in scale.
steadyr input.mp4 --mode translation -o translation.mp4

# Smooth a walking shot while keeping some handheld movement.
steadyr input.mp4 --smooth 0.65 --strength 0.8 -o walk.mp4

# Keep a stationary subject framed like a tripod shot.
steadyr input.mp4 --camera-lock -o locked.mp4

# Limit the crop to keep the subject in frame.
steadyr input.mp4 --max-zoom 1.06 -o wide.mp4

# Inspect exposed edges without automatic zoom.
steadyr input.mp4 --no-zoom -o edges.mp4
```

| Option | Default | Effect |
| --- | --- | --- |
| `-m, --mode` | `similarity` | `similarity` corrects translation, rotation, and uniform scaling. `translation` corrects horizontal and vertical shifts only. |
| `--smooth` | `0.35` | From 0 to 1. Higher values smooth motion over a longer time window. Set to 0 to disable smoothing. |
| `--strength` | `1` | Fraction of the correction to apply, from 0 to 1. At 0, Steadyr still re-encodes the video without applying a geometric correction. |
| `--camera-lock` | Off | Hold each tracked segment still relative to its first frame. Automatic zoom may shift the crop once per segment to keep more frames locked. Cannot be combined with `--smooth`. |
| `--max-zoom` | `1.15` | Limit automatic zoom to a factor between 1 and 2. Steadyr reduces the correction if needed. A factor of 1.15 allows up to 15% magnification, not a 15% loss of image area. |
| `--no-zoom` | Off | Disable automatic zoom and the crop limit. Exposed edges appear black. Cannot be combined with `--max-zoom`. |
| `--encoder` | `auto` | `auto` uses the GPU when it can handle the input. `x264` always uses FFmpeg and libx264, which is much slower but produces smaller files. |
| `-o, --output` | Next to the input | Write to a new MP4 file in an existing directory. |

## How It Works

1. **Track motion.** Steadyr decodes the video and reduces each frame to grayscale with a maximum long edge of 640 pixels. It matches corner patches across multiple scales and falls back to a whole-frame shift when too few corners agree. It checks movement against a shared reference frame to reduce drift. If that reference no longer matches, Steadyr replaces it without interrupting the path. Losing frame-to-frame alignment starts a new segment.
2. **Smooth the camera path.** A short window filters fast shake. A longer window reduces slow sway while giving less weight to frames with very different framing. Both use local linear fits to preserve steady pans. Camera lock instead aims for a fixed view. If the crop limit prevents a full lock, Steadyr tries one fixed crop offset and keeps it only if more frames fit. Automatic zoom stays constant within each segment and is rounded up to a whole percent, within the limit.
3. **Render the video.** Steadyr maps output pixels back to the source frame and samples them with bilinear interpolation, then encodes the result. It moves the temporary file to the requested path only after encoding succeeds.

### GPU Path

On Apple silicon, the three steps overlap instead of running one after another:

- Several VideoToolbox sessions decode different parts of the file at once. Metal keeps the decoded frames in memory, so most videos are decoded only once. The cache uses up to a third of the installed memory, and less when memory is short. Frames that do not fit are decoded again.
- A frame is encoded as soon as later frames can no longer change its correction. If a later frame raises the zoom of the segment, Steadyr goes back and encodes the affected frames again.
- Steadyr encodes H.264 with its own Metal compute shaders, because the hardware encoder is slower than the rest of the pipeline. The camera path provides the initial motion estimate. FFmpeg encodes only the audio.

The GPU path reads MP4 and MOV files with square pixels, even dimensions, and a single video track. If it cannot read the input or fails partway, Steadyr processes the file with FFmpeg and libx264. That path decodes the video twice and never keeps the entire uncompressed video in memory.

### Performance

Processing time on an Apple M4 Pro with 24 GB of memory, compared with the original version that used only FFmpeg and the CPU:

| Input | Before | GPU path | Speedup | Peak memory |
| --- | --- | --- | --- | --- |
| 1080p30 H.264, 20 s | 4.7 s | 0.61 s | 7.6× | 2.4 GB |
| 1080p30 H.264, 60 s | 13.4 s | 1.27 s | 10.6× | 6.4 GB |
| 4K30 10-bit HEVC, 20 s | 19.3 s | 1.77 s | 10.9× | 8.2 GB |
| 4K30 10-bit HEVC, 60 s | 51.4 s | 4.99 s | 10.3× | 10.3 GB |

These are medians of three runs on synthetic footage, with a single run for the original version. Startup and decoding take up most of the time for short 1080p clips, so they gain less.

The GPU encoder uses a fixed quantizer and simpler compression than libx264, so files come out larger: about 1.4 times the size at 1080p and twice the size at 4K in these tests, at a similar measured quality. Use `--encoder x264` when size matters more than speed.

## Formats and Limitations

- **Streams:** Steadyr uses the first video stream other than cover art and the first audio stream, if present. It writes an MP4 with H.264 video (8-bit YUV 4:2:0) and AAC audio. It omits additional audio tracks, subtitles, chapters, and camera metadata.
- **Dimensions and frame rate:** Steadyr accounts for display rotation and pixel aspect ratio, then rounds the output dimensions to even numbers. For variable-rate footage, the [FFmpeg fps filter](https://ffmpeg.org/ffmpeg-filters.html#fps-1) may duplicate or drop frames to produce a constant frame rate. Steadyr uses the average input frame rate when available.
- **Color:** Use SDR footage for best results. Steadyr does not tone-map HDR video.
- **Stabilization:** Steadyr is an independent implementation. Its settings do not map directly to DaVinci Resolve. It does not support perspective correction, gyroscope data, manual tracking regions, or rolling shutter correction. Large moving foreground objects, strong parallax, and motion blur can affect results.

## Verification

```sh
cargo fmt --check
cargo clippy --locked --all-targets -- -D warnings
cargo test --release --locked -- --nocapture
```

The integration tests run the actual CLI, FFmpeg, and FFprobe, once with each encoder. They generate synthetic footage with known camera shake in a temporary directory and measure the root mean square displacement of two bright markers between consecutive frames. They also check audio, color, rotation, variable frame rates, exposed corners, and overwrite protection. You do not need to supply any footage.
