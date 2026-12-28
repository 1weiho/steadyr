mod media;
#[cfg(metal)]
mod metal;
mod motion;
mod path;
mod timeline;
mod tracking;
mod warp;

use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use clap::{Parser, ValueEnum};

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Mode {
    /// Correct only horizontal and vertical displacement.
    Translation,
    /// Correct displacement, roll and uniform scale.
    Similarity,
}

#[derive(Clone, Copy, Debug, ValueEnum, PartialEq)]
enum Encoder {
    /// Use the GPU when this machine and input support it, otherwise x264.
    Auto,
    /// Always use FFmpeg and x264. Slower, with smaller files.
    X264,
}

#[derive(Parser, Debug)]
#[command(version, about)]
struct Args {
    /// Local video file.
    input: PathBuf,

    /// Output MP4 (default: <input-stem>.stabilized.mp4). Never overwrites.
    #[arg(short, long)]
    output: Option<PathBuf>,

    #[arg(short, long, value_enum, default_value_t = Mode::Similarity)]
    mode: Mode,

    /// Temporal smoothing from 0 (off) to 1 (strongest).
    #[arg(long, default_value_t = 0.35, value_parser = unit)]
    smooth: f64,

    /// Fraction of the correction to apply, from 0 to 1.
    #[arg(long, default_value_t = 1.0, value_parser = unit)]
    strength: f64,

    /// Keep each tracked shot fixed, shifting the crop if needed to hold more frames.
    #[arg(long, conflicts_with = "smooth")]
    camera_lock: bool,

    /// Limit automatic zoom (1 to 2). Reduce correction to stay within the limit.
    #[arg(long, default_value_t = 1.15, value_parser = zoom)]
    max_zoom: f64,

    /// Show uncovered edges in black instead of zooming or limiting correction.
    #[arg(long, conflicts_with = "max_zoom")]
    no_zoom: bool,

    #[arg(long, value_enum, default_value_t = Encoder::Auto)]
    encoder: Encoder,
}

fn unit(value: &str) -> Result<f64, String> {
    value
        .parse()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .ok_or_else(|| "expected a number from 0 to 1".into())
}

fn zoom(value: &str) -> Result<f64, String> {
    value
        .parse()
        .ok()
        .filter(|v| (1.0..=2.0).contains(v))
        .ok_or_else(|| "expected a number from 1 to 2".into())
}

fn default_output(input: &Path) -> PathBuf {
    let mut name = input.file_stem().unwrap_or_default().to_owned();
    name.push(".stabilized.mp4");
    input.with_file_name(name)
}

fn report(steps: &[Option<motion::Motion>], plan: &path::Plan) {
    let resets = steps.iter().skip(1).filter(|step| step.is_none()).count();
    if resets > 0 {
        eprintln!("Tracking reset at {resets} frame(s) due to cuts or unreliable motion.");
    }
    eprintln!(
        "[2/2] Rendering {} frames, peak zoom {:.3}×, correction limited on {} frame(s)",
        steps.len(),
        plan.peak_zoom,
        plan.limited
    );
}

/// Returns false if the FFmpeg path has to do the work instead.
#[cfg(metal)]
fn process_on_gpu(
    engine: Option<metal::Engine>,
    video: &media::Video,
    args: &Args,
    output: &Path,
) -> Result<bool> {
    let Some(engine) = engine else {
        return Ok(false);
    };
    let Some(frames) = engine.timeline(video) else {
        return Ok(false);
    };
    let audio = video.encode_audio()?;
    if let Err(error) = engine.process(video, args, &frames, audio, output, report) {
        eprintln!("{error:#}. Retrying with FFmpeg.");
        return Ok(false);
    }
    Ok(true)
}

fn main() -> Result<()> {
    let args = Args::parse();
    let input = args
        .input
        .canonicalize()
        .with_context(|| format!("cannot open {}", args.input.display()))?;
    ensure!(input.is_file(), "input must be a local video file");

    let output = args
        .output
        .clone()
        .unwrap_or_else(|| default_output(&args.input));
    ensure!(
        output
            .extension()
            .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4")),
        "output must have an .mp4 extension"
    );
    ensure!(
        !output.try_exists()?,
        "output already exists: {}",
        output.display()
    );
    let parent = output
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    let temp = tempfile::Builder::new()
        .prefix(".steadyr-")
        .suffix(".mp4")
        .tempfile_in(
            parent
                .canonicalize()
                .context("output directory not found")?,
        )
        .context("cannot create temporary output")?;

    // Opening the GPU engine takes about as long as running ffprobe.
    #[cfg(metal)]
    let (video, engine) = std::thread::scope(|scope| {
        let engine =
            (args.encoder == Encoder::Auto).then(|| scope.spawn(|| metal::Engine::open(&input)));
        let video = media::Video::probe(&input);
        (
            video,
            engine.and_then(|thread| thread.join().ok().flatten()),
        )
    });
    #[cfg(not(metal))]
    let video = media::Video::probe(&input);
    let video = video?;
    eprintln!(
        "[1/2] Analyzing {}×{} at {:.3} fps ({:?})",
        video.width,
        video.height,
        video.fps(),
        args.mode
    );
    #[cfg(metal)]
    let done = process_on_gpu(engine, &video, &args, temp.path())?;
    #[cfg(not(metal))]
    let done = false;
    if !done {
        let steps = video.analyze(args.mode)?;
        let plan = path::plan(&steps, true, video.width, video.height, video.fps(), &args);
        report(&steps, &plan);
        video.render(&plan.samples, temp.path())?;
    }
    temp.persist_noclobber(&output)
        .with_context(|| format!("cannot save {}", output.display()))?;
    println!("{}", output.display());
    Ok(())
}
