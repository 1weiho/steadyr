use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::Mode;
use crate::motion::Motion;
use crate::tracking::{Pyramid, Tracker};
use crate::warp;

pub struct Video<'a> {
    input: &'a Path,
    pub width: usize,
    pub height: usize,
    rate: String,
    fps: f64,
    color: Vec<(&'static str, String)>,
}

fn ratio(value: &Value, separator: char) -> Option<(u32, u32)> {
    let (a, b) = value.as_str()?.split_once(separator)?;
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);
    (a > 0 && b > 0).then_some((a, b))
}

impl<'a> Video<'a> {
    pub fn probe(input: &'a Path) -> Result<Self> {
        let output = Command::new("ffprobe")
            .args(["-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "V:0",
                "-show_entries", "stream=width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,color_space,color_transfer,color_primaries:stream_side_data=rotation",
                "-of", "json"])
            .arg(input)
            .output().context("cannot run ffprobe (is FFmpeg on PATH?)")?;
        ensure!(
            output.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let doc: Value = serde_json::from_slice(&output.stdout)?;
        let stream = &doc["streams"][0];
        ensure!(stream.is_object(), "no video stream found");

        let (num, den) = ["avg_frame_rate", "r_frame_rate"]
            .into_iter()
            .filter_map(|key| ratio(&stream[key], '/'))
            .find(|&(n, d)| (0.1..=240.0).contains(&(n as f64 / d as f64)))
            .context("unsupported or missing video frame rate (expected 0.1–240 fps)")?;
        let (sar_x, sar_y) = ratio(&stream["sample_aspect_ratio"], ':').unwrap_or((1, 1));
        let w =
            stream["width"].as_u64().context("missing width")? as f64 * sar_x as f64 / sar_y as f64;
        let h = stream["height"].as_u64().context("missing height")? as f64;
        ensure!(
            w.min(h) >= 32.0 && w.max(h) <= 8192.0 && w * h <= 36_000_000.0,
            "unsupported video dimensions: {w}×{h}"
        );
        let (mut width, mut height) = (w.round() as usize, h as usize);
        // FFmpeg applies display rotation before our scale filter.
        let rotation = stream["side_data_list"]
            .as_array()
            .and_then(|items| items.iter().find_map(|item| item["rotation"].as_i64()))
            .unwrap_or(0);
        if rotation.rem_euclid(180) == 90 {
            std::mem::swap(&mut width, &mut height);
        }
        let mut color = Vec::new();
        for (key, flag) in [
            ("color_space", "-colorspace"),
            ("color_transfer", "-color_trc"),
            ("color_primaries", "-color_primaries"),
        ] {
            if let Some(tag) = stream[key]
                .as_str()
                .filter(|v| !matches!(*v, "unknown" | "reserved"))
            {
                color.push((flag, tag.to_owned()));
            }
        }
        if matches!(
            stream["color_transfer"].as_str(),
            Some("smpte2084" | "arib-std-b67")
        ) {
            eprintln!("Warning: HDR input. Output is 8-bit without tone mapping.");
        }
        Ok(Self {
            input,
            width: width.next_multiple_of(2),
            height: height.next_multiple_of(2),
            rate: format!("{num}/{den}"),
            fps: num as f64 / den as f64,
            color,
        })
    }

    pub fn fps(&self) -> f64 {
        self.fps
    }

    pub fn analyze(&self, mode: Mode) -> Result<Vec<Option<Motion>>> {
        let scale = (640.0 / self.width.max(self.height) as f64).min(1.0);
        let width = ((self.width as f64 * scale).round() as usize).max(16);
        let height = ((self.height as f64 * scale).round() as usize).max(16);
        let mut tracker: Option<Tracker> = None;
        let mut steps = Vec::new();
        self.decode(width, height, true, |_, frame| {
            let current = Pyramid::new(frame.to_vec(), width, height);
            let step = match &mut tracker {
                Some(active) => active.advance(current, mode),
                None => {
                    tracker = Some(Tracker::new(current));
                    None
                }
            };
            steps.push(step.map(|m| Motion {
                tx: m.tx * self.width as f64 / width as f64,
                ty: m.ty * self.height as f64 / height as f64,
                ..m
            }));
            Ok(())
        })?;
        ensure!(!steps.is_empty(), "no video frames decoded");
        Ok(steps)
    }

    pub fn render(&self, samples: &[Motion], output: &Path) -> Result<()> {
        let mut cmd = ffmpeg();
        cmd.args([
            "-y",
            "-f",
            "rawvideo",
            "-pixel_format",
            "yuv420p",
            "-video_size",
            &format!("{}x{}", self.width, self.height),
            "-framerate",
            &self.rate,
            "-i",
            "pipe:0",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(self.input)
        .args([
            "-map",
            "0:v:0",
            "-map",
            "1:a:0?",
            "-map_metadata",
            "-1",
            "-map_chapters",
            "-1",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-color_range",
            "tv",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-movflags",
            "+faststart",
            "-f",
            "mp4",
        ]);
        for (flag, tag) in &self.color {
            cmd.arg(flag).arg(tag);
        }
        cmd.arg(output).stdin(Stdio::piped());
        run(&mut cmd, "encode", |encoder| {
            let sink = encoder.stdin.as_mut().unwrap();
            let mut out = vec![0; self.width * self.height * 3 / 2];
            let count = self.decode(self.width, self.height, false, |i, frame| {
                let sample = samples
                    .get(i)
                    .context("more frames than in analysis pass")?;
                warp::yuv420(frame, &mut out, self.width, self.height, *sample);
                sink.write_all(&out)
                    .context("failed to send frame to FFmpeg")?;
                Ok(())
            })?;
            ensure!(count == samples.len(), "fewer frames than in analysis pass");
            Ok(())
        })
    }

    fn decode(
        &self,
        width: usize,
        height: usize,
        preview: bool,
        mut consume: impl FnMut(usize, &[u8]) -> Result<()>,
    ) -> Result<usize> {
        // Both passes resample the same timeline, including variable-rate input.
        let (format, flags, size) = if preview {
            ("gray", "area", width * height)
        } else {
            ("yuv420p", "bicubic:out_range=tv", width * height * 3 / 2)
        };
        let filters = format!(
            "fps={}:start_time=0,scale={width}:{height}:flags={flags},setsar=1",
            self.rate
        );
        let mut cmd = ffmpeg();
        cmd.args(["-protocol_whitelist", "file,pipe", "-i"])
            .arg(self.input)
            .args([
                "-map",
                "0:V:0",
                "-vf",
                &filters,
                "-fps_mode",
                "passthrough",
                "-pix_fmt",
                format,
                "-f",
                "rawvideo",
                "pipe:1",
            ])
            .stdout(Stdio::piped());
        run(&mut cmd, "decode", |decoder| {
            let source = decoder.stdout.as_mut().unwrap();
            let mut bytes = vec![0; size];
            let mut n = 0;
            let mut last = Instant::now();
            while source.read(&mut bytes[..1])? != 0 {
                source
                    .read_exact(&mut bytes[1..])
                    .context("truncated raw video frame")?;
                consume(n, &bytes)?;
                n += 1;
                if last.elapsed().as_secs() >= 5 {
                    eprintln!("  {n} frames ({:.1}s of video)", n as f64 / self.fps);
                    last = Instant::now();
                }
            }
            Ok(n)
        })
    }
}

fn ffmpeg() -> Command {
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-nostdin", "-v", "error", "-xerror"]);
    cmd
}

fn run<T>(cmd: &mut Command, stage: &str, pump: impl FnOnce(&mut Child) -> Result<T>) -> Result<T> {
    let mut child = cmd
        .spawn()
        .context("cannot run ffmpeg (is FFmpeg on PATH?)")?;
    let result = pump(&mut child);
    if result.is_err() {
        let _ = child.kill();
    }
    // wait closes piped stdin, allowing the encoder to flush its last frames.
    let status = child.wait();
    let value = result?;
    ensure!(status?.success(), "FFmpeg {stage} failed");
    Ok(value)
}
