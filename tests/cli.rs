use std::fs;
use std::io::Write;
use std::path::Path;
use std::process::{Command, Stdio};

use serde_json::Value;

const CLI: &str = env!("CARGO_BIN_EXE_steadyr");
const WIDTH: usize = 320;
const HEIGHT: usize = 180;
const COUNT: usize = 36;
// `auto` takes the GPU path where there is one, and `x264` never does.
const ENCODERS: [&str; 2] = ["auto", "x264"];

fn checked(cmd: &mut Command) -> Vec<u8> {
    let result = cmd.output().unwrap();
    assert!(
        result.status.success(),
        "{cmd:?}: {}",
        String::from_utf8_lossy(&result.stderr)
    );
    result.stdout
}

fn probe(path: &Path) -> Value {
    let out = checked(
        Command::new("ffprobe")
            .args(["-v", "error", "-show_streams", "-of", "json"])
            .arg(path),
    );
    serde_json::from_slice(&out).unwrap()
}

// Two bright markers on a textured wall, shaken by translation, roll and scale.
fn fixture(path: &Path) {
    let mut child = Command::new("ffmpeg")
        .args([
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pixel_format",
            "gray",
            "-video_size",
            "320x180",
            "-framerate",
            "24",
            "-i",
            "pipe:0",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=1.5",
            "-c:a",
            "aac",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
        ])
        .arg(path)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    for n in 0..COUNT {
        let t = n as f64;
        let (dx, dy) = (4.0 * (1.7 * t).sin(), 3.0 * (2.5 * t).sin());
        let (sin, cos) = (0.018 * (1.3 * t).sin()).sin_cos();
        let scale = 1.0 + 0.01 * (2.1 * t).cos();
        let mut frame = Vec::with_capacity(WIDTH * HEIGHT);
        for row in 0..HEIGHT {
            for col in 0..WIDTH {
                let (x, y) = (col as f64 - 160.0 - dx, row as f64 - 90.0 - dy);
                let (u, v) = ((x * cos + y * sin) / scale, (y * cos - x * sin) / scale);
                let tile = ((u + 200.0) / 7.0) as u32 + 97 * ((v + 120.0) / 7.0) as u32;
                let shade = 45 + (tile.wrapping_mul(2_654_435_761) >> 25) as u8;
                let marker = (u.abs() - 95.0).hypot(v) < 8.0;
                frame.push(if marker { 255 } else { shade });
            }
        }
        input.write_all(&frame).unwrap();
    }
    drop(input);
    assert!(child.wait().unwrap().success());
}

// Independent of steadyr's tracker: measure inter-frame motion of the white
// centroids in decoded output, in pixels RMS, and check for exposed corners.
fn jitter(path: &Path) -> f64 {
    let bytes = checked(
        Command::new("ffmpeg")
            .args(["-v", "error", "-i"])
            .arg(path)
            .args(["-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]),
    );
    let (frames, remainder) = bytes.as_chunks::<{ WIDTH * HEIGHT }>();
    assert!(remainder.is_empty());
    assert_eq!(frames.len(), COUNT);
    let mut points = Vec::with_capacity(COUNT);
    for frame in frames {
        for i in [0, WIDTH - 1, frame.len() - WIDTH, frame.len() - 1] {
            assert!(frame[i] > 12, "black corner on frame {}", points.len());
        }
        let mut sums = [[0.0; 3]; 2];
        for (i, &pixel) in frame.iter().enumerate() {
            if pixel > 215 {
                let (x, y) = (i % WIDTH, i / WIDTH);
                let side = &mut sums[usize::from(x >= WIDTH / 2)];
                side[0] += x as f64;
                side[1] += y as f64;
                side[2] += 1.0;
            }
        }
        points.push(sums.map(|[x, y, count]| {
            assert!(count > 100.0);
            (x / count, y / count)
        }));
    }
    let sum: f64 = points
        .windows(2)
        .flat_map(|w| w[0].into_iter().zip(w[1]))
        .map(|((x, y), (u, v))| (u - x).powi(2) + (v - y).powi(2))
        .sum();
    (sum / (2 * (COUNT - 1)) as f64).sqrt()
}

#[test]
fn stabilizes_video_preserves_audio_and_refuses_overwrite() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("手持 clip.mp4");
    let output = dir.path().join("手持 clip.stabilized.mp4");
    fixture(&input);
    let original = fs::read(&input).unwrap();
    let before = jitter(&input);
    for encoder in ENCODERS {
        checked(Command::new(CLI).arg(&input).args(["--encoder", encoder]));

        let doc = probe(&output);
        let streams = &doc["streams"];
        assert_eq!(streams[0]["codec_name"], "h264");
        assert_eq!(streams[0]["width"], WIDTH);
        assert_eq!(streams[0]["height"], HEIGHT);
        assert_eq!(streams[0]["avg_frame_rate"], "24/1");
        assert_eq!(streams[1]["codec_name"], "aac");
        let audio_seconds: f64 = streams[1]["duration"].as_str().unwrap().parse().unwrap();
        assert!((audio_seconds - 1.5).abs() < 0.05);

        let after = jitter(&output);
        eprintln!("Marker motion RMS ({encoder}): {before:.3} → {after:.3} px/frame");
        assert!(before > 3.0 && after < 0.35 * before);

        let saved = fs::read(&output).unwrap();
        assert!(
            !Command::new(CLI)
                .arg(&input)
                .args(["--encoder", encoder])
                .output()
                .unwrap()
                .status
                .success()
        );
        assert_eq!(fs::read(&output).unwrap(), saved);
        assert_eq!(fs::read(&input).unwrap(), original);
        fs::remove_file(&output).unwrap();
    }
}

#[test]
fn keeps_picture_and_colors_when_nothing_is_corrected() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("tagged.mp4");
    checked(
        Command::new("ffmpeg")
            .args(["-v", "error", "-f", "lavfi", "-i"])
            .arg("testsrc2=size=320x180:rate=30:duration=1,setparams=colorspace=bt709")
            .args(["-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv420p"])
            .args(["-colorspace", "bt709"])
            .arg(&input),
    );
    let planes = |path: &Path| {
        checked(
            Command::new("ffmpeg")
                .args(["-v", "error", "-xerror", "-i"])
                .arg(path)
                .args(["-pix_fmt", "yuv420p", "-f", "rawvideo", "pipe:1"]),
        )
    };
    let source = planes(&input);
    for encoder in ENCODERS {
        let output = dir.path().join(format!("{encoder}.mp4"));
        checked(
            Command::new(CLI)
                .arg(&input)
                .args(["--strength", "0", "--encoder", encoder, "-o"])
                .arg(&output),
        );
        assert_eq!(probe(&output)["streams"][0]["color_space"], "bt709");
        let result = planes(&output);
        assert_eq!(result.len(), source.len());
        let sum: f64 = source
            .iter()
            .zip(&result)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum();
        let rms = (sum / source.len() as f64).sqrt();
        eprintln!("Coding error RMS ({encoder}): {rms:.3}");
        assert!(rms < 3.0);
    }
}

#[test]
fn handles_silent_rotated_video_and_fractional_frame_rate() {
    let dir = tempfile::tempdir().unwrap();
    let raw = dir.path().join("raw.mp4");
    let input = dir.path().join("portrait.mov");
    let output = dir.path().join("out.mp4");
    checked(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=160x96:rate=30000/1001",
                "-frames:v",
                "12",
                "-c:v",
                "libx264",
            ])
            .arg(&raw),
    );
    checked(
        Command::new("ffmpeg")
            .args(["-v", "error", "-display_rotation:v:0", "90", "-i"])
            .arg(&raw)
            .args(["-c", "copy"])
            .arg(&input),
    );
    for encoder in ENCODERS {
        checked(
            Command::new(CLI)
                .arg(&input)
                .args(["--mode", "translation", "--camera-lock"])
                .args(["--encoder", encoder, "-o"])
                .arg(&output),
        );
        let doc = probe(&output);
        let streams = doc["streams"].as_array().unwrap();
        assert_eq!(streams.len(), 1);
        assert_eq!(streams[0]["width"], 96);
        assert_eq!(streams[0]["height"], 160);
        assert_eq!(streams[0]["avg_frame_rate"], "30000/1001");
        assert_eq!(streams[0]["nb_frames"], "12");
        fs::remove_file(&output).unwrap();
    }
}

#[test]
fn normalizes_variable_frame_timing_without_truncating_audio() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("variable.mp4");
    let output = dir.path().join("variable.stabilized.mp4");
    checked(
        Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc2=size=320x180:rate=30:duration=1",
                "-f",
                "lavfi",
                "-i",
                "sine=duration=1",
                "-vf",
                "select='lt(n,27)*not(eq(mod(n,4),1))'",
                "-fps_mode",
                "vfr",
                "-c:v",
                "libx264",
                "-c:a",
                "aac",
            ])
            .arg(&input),
    );
    let before = probe(&input);
    let src = &before["streams"][0];
    assert_ne!(src["r_frame_rate"], src["avg_frame_rate"]);
    for encoder in ENCODERS {
        checked(Command::new(CLI).arg(&input).args(["--encoder", encoder]));
        let after = probe(&output);
        let video = &after["streams"][0];
        assert_eq!(video["avg_frame_rate"], src["avg_frame_rate"]);
        assert_eq!(video["r_frame_rate"], video["avg_frame_rate"]);
        let audio = &after["streams"][1];
        let seconds: f64 = audio["duration"].as_str().unwrap().parse().unwrap();
        assert!((seconds - 1.0).abs() < 0.04);
        fs::remove_file(&output).unwrap();
    }
}

#[test]
fn rejects_bad_controls_and_cleans_up_after_failed_probe() {
    let dir = tempfile::tempdir().unwrap();
    let input = dir.path().join("broken.mp4");
    fs::write(&input, b"not an mp4").unwrap();
    let run = |args: &[&str]| Command::new(CLI).arg(&input).args(args).output().unwrap();
    assert_eq!(run(&["--strength", "NaN"]).status.code(), Some(2));
    assert_eq!(
        run(&["--no-zoom", "--max-zoom", "1.2"]).status.code(),
        Some(2)
    );
    assert!(!run(&[]).status.success());
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 1);
}
