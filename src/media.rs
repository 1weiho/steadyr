use std::io::{Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use serde_json::Value;

use crate::Mode;
use crate::motion::Motion;
use crate::tracking::Analyzer;
use crate::warp;

pub struct Video<'a> {
    pub input: &'a Path,
    pub width: usize,
    pub height: usize,
    pub rate: (u32, u32),
    /// Earliest timestamp in the file, which FFmpeg treats as time zero.
    pub start: f64,
    /// Whether pixels are square and rotation is the only display transform.
    pub simple: bool,
    has_audio: bool,
    color: Vec<(&'static str, String)>,
}

/// An audio encode running in the background, if the input has audio.
#[cfg_attr(not(metal), allow(dead_code))]
pub struct Audio(Option<(Child, tempfile::NamedTempFile)>);

#[cfg_attr(not(metal), allow(dead_code))]
impl Audio {
    pub fn finish(mut self) -> Result<Option<tempfile::NamedTempFile>> {
        let Some((mut child, file)) = self.0.take() else {
            return Ok(None);
        };
        ensure!(child.wait()?.success(), "FFmpeg audio encode failed");
        Ok(Some(file))
    }
}

impl Drop for Audio {
    fn drop(&mut self) {
        if let Some((child, _)) = &mut self.0 {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn ratio(value: &Value, separator: char) -> Option<(u32, u32)> {
    let (a, b) = value.as_str()?.split_once(separator)?;
    let (a, b) = (a.parse().ok()?, b.parse().ok()?);
    (a > 0 && b > 0).then_some((a, b))
}

impl<'a> Video<'a> {
    pub fn probe(input: &'a Path) -> Result<Self> {
        let output = Command::new("ffprobe")
            .args(["-v", "error", "-protocol_whitelist", "file,pipe",
                "-show_entries", "format=start_time:stream=codec_type,width,height,sample_aspect_ratio,avg_frame_rate,r_frame_rate,color_space,color_transfer,color_primaries:stream_disposition=attached_pic:stream_side_data=rotation",
                "-of", "json"])
            .arg(input)
            .output().context("cannot run ffprobe (is FFmpeg on PATH?)")?;
        ensure!(
            output.status.success(),
            "ffprobe failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        );
        let doc: Value = serde_json::from_slice(&output.stdout)?;
        let streams = doc["streams"].as_array().context("no streams found")?;
        let stream = streams
            .iter()
            .find(|s| s["codec_type"] == "video" && s["disposition"]["attached_pic"] != 1)
            .context("no video stream found")?;
        let has_audio = streams.iter().any(|s| s["codec_type"] == "audio");
        let start = doc["format"]["start_time"]
            .as_str()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0);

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
            rate: (num, den),
            start,
            simple: sar_x == sar_y && rotation % 90 == 0,
            has_audio,
            color,
        })
    }

    pub fn fps(&self) -> f64 {
        f64::from(self.rate.0) / f64::from(self.rate.1)
    }

    fn rate_text(&self) -> String {
        format!("{}/{}", self.rate.0, self.rate.1)
    }

    /// Color tags as numbered in H.264, with 2 for anything unspecified.
    #[cfg_attr(not(metal), allow(dead_code))]
    pub fn color_codes(&self) -> [u8; 3] {
        let find = |flag: &str| self.color.iter().find(|c| c.0 == flag).map(|c| &*c.1);
        let primaries = match find("-color_primaries") {
            Some("bt709") => 1,
            Some("bt470m") => 4,
            Some("bt470bg") => 5,
            Some("smpte170m") => 6,
            Some("smpte240m") => 7,
            Some("bt2020") => 9,
            Some("smpte431") => 11,
            Some("smpte432") => 12,
            _ => 2,
        };
        let transfer = match find("-color_trc") {
            Some("bt709") => 1,
            Some("bt470m") => 4,
            Some("bt470bg") => 5,
            Some("smpte170m") => 6,
            Some("smpte240m") => 7,
            Some("linear") => 8,
            Some("iec61966-2-1") => 13,
            Some("bt2020-10") => 14,
            Some("bt2020-12") => 15,
            Some("smpte2084") => 16,
            Some("arib-std-b67") => 18,
            _ => 2,
        };
        let matrix = match find("-colorspace") {
            Some("bt709") => 1,
            Some("fcc") => 4,
            Some("bt470bg") => 5,
            Some("smpte170m") => 6,
            Some("smpte240m") => 7,
            Some("bt2020nc") => 9,
            Some("bt2020c") => 10,
            _ => 2,
        };
        [primaries, transfer, matrix]
    }

    /// Size of the grayscale frames used for motion analysis.
    pub fn preview_size(&self) -> (usize, usize) {
        let scale = (640.0 / self.width.max(self.height) as f64).min(1.0);
        let fit = |n: usize| ((n as f64 * scale).round() as usize).max(16);
        (fit(self.width), fit(self.height))
    }

    /// Converts motion between previews to output pixels.
    pub fn upscale(&self, m: Motion) -> Motion {
        let (width, height) = self.preview_size();
        Motion {
            tx: m.tx * self.width as f64 / width as f64,
            ty: m.ty * self.height as f64 / height as f64,
            ..m
        }
    }

    pub fn analyze(&self, mode: Mode) -> Result<Vec<Option<Motion>>> {
        let (width, height) = self.preview_size();
        let analyzer = Analyzer::new(width, height, mode);
        let count = self.decode(width, height, true, |i, frame| {
            analyzer.push(i, frame.to_vec());
            Ok(())
        })?;
        ensure!(count > 0, "no video frames decoded");
        let steps = analyzer.finish(count);
        Ok(steps
            .into_iter()
            .map(|s| s.map(|m| self.upscale(m)))
            .collect())
    }

    /// Starts encoding the first audio stream into a temporary file.
    #[cfg_attr(not(metal), allow(dead_code))]
    pub fn encode_audio(&self) -> Result<Audio> {
        if !self.has_audio {
            return Ok(Audio(None));
        }
        let file = tempfile::Builder::new()
            .prefix("steadyr-")
            .suffix(".m4a")
            .tempfile()
            .context("cannot create temporary audio file")?;
        let child = ffmpeg()
            .args(["-y", "-protocol_whitelist", "file,pipe", "-i"])
            .arg(self.input)
            .args([
                "-map",
                "0:a:0",
                "-map_metadata",
                "-1",
                "-map_chapters",
                "-1",
            ])
            .args(["-c:a", "aac", "-b:a", "192k"])
            .args(["-movie_timescale", "1000", "-f", "mp4"])
            .arg(file.path())
            .spawn()
            .context("cannot run ffmpeg (is FFmpeg on PATH?)")?;
        Ok(Audio(Some((child, file))))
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
            &self.rate_text(),
            "-color_range",
            "tv",
        ]);
        // Without tags on the raw input, FFmpeg would convert it to the output's.
        for (flag, tag) in &self.color {
            cmd.arg(flag).arg(tag);
        }
        cmd.args(["-i", "pipe:0", "-protocol_whitelist", "file,pipe", "-i"])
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
            self.rate_text()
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
                    eprintln!("  {n} frames ({:.1}s of video)", n as f64 / self.fps());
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
