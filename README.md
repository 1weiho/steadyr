# Steadyr

Steadyr is a Rust command-line tool that stabilizes handheld video. By default, it smooths out shake, slight rotation, and small changes in scale while preserving intentional camera movement. All processing runs locally.

## Quick Start

You need a Rust toolchain with Cargo and support for the 2024 edition. Make sure `ffmpeg` and `ffprobe` are on your `PATH` and that FFmpeg includes the libx264 and AAC encoders. Steadyr does not require OpenCV or libvidstab.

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

# For a stationary shot, use the first frame of each tracked segment as the reference.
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
| `--camera-lock` | Off | Align each tracked segment to its first frame. Cannot be combined with `--smooth`. |
| `--max-zoom` | `1.15` | Limit automatic zoom to a factor between 1 and 2. Steadyr reduces the correction if needed. A factor of 1.15 allows up to 15% magnification, not a 15% loss of image area. |
| `--no-zoom` | Off | Disable automatic zoom and the crop limit. Exposed edges appear black. Cannot be combined with `--max-zoom`. |
| `-o, --output` | Next to the input | Write to a new MP4 file in an existing directory. |

## How It Works

1. **Track motion.** FFmpeg decodes grayscale frames with a maximum long edge of 640 pixels. Steadyr selects corners across a grid, matches patches at multiple scales, and estimates camera motion from features that move together. If too few corners agree, it tries a whole-frame translation. Unreliable alignment starts a new segment so smoothing does not carry across a cut.
2. **Smooth the camera path.** Steadyr fits a local line over time with Gaussian weights to preserve the speed of steady pans near the start and end of a shot. Each frame gets a correction `W = S × P⁻¹`, where `P` is the measured path and `S` is the target path. Automatic zoom stays constant within each segment to avoid visible changes in framing.
3. **Render the video.** FFmpeg decodes the video again at output resolution. Steadyr maps output pixels back to the source frame and samples them with bilinear interpolation. FFmpeg then encodes the result. Steadyr keeps only the path data and frames in use, never the entire uncompressed video. It moves the temporary file to the requested path only after encoding succeeds.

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

The integration tests run the actual CLI, FFmpeg, and FFprobe. They generate synthetic footage with known camera shake in a temporary directory and measure the root mean square displacement of two bright markers between consecutive frames. They also check audio, rotation, variable frame rates, exposed corners, and overwrite protection. You do not need to supply any footage.
