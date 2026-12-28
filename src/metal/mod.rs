//! The fast path for Apple silicon. Every frame is decoded once by the media
//! engine and stays on the GPU, which also warps and encodes it. The CPU
//! tracks motion and assembles the bitstream.
//!
//! Encoding overlaps analysis. A frame's correction settles once the smoothing
//! window has passed it, and only the constant zoom of its shot can still
//! change. Encoding starts with the zoom needed so far and goes back if later
//! frames need more, so the result is the same as if everything had been
//! analyzed first.

mod h264;
mod mp4;

use std::collections::BTreeMap;
use std::ffi::{CString, c_char, c_int, c_void};
use std::os::unix::ffi::OsStrExt;
use std::path::Path;
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Condvar, Mutex};
use std::time::Instant;

use anyhow::{Context, Result, bail, ensure};

use crate::media::{Audio, Video};
use crate::motion::Motion;
use crate::tracking::Analyzer;
use crate::{Args, path, timeline};

const PRELUDE: &str = "#include <metal_stdlib>\nusing namespace metal;\n";
const QP: i32 = 22;
/// Groups of pictures encoded at the same time. One alone leaves the GPU idle
/// between its dependent stages.
const STREAMS: usize = 2;

#[repr(C)]
struct Info {
    width: i32,
    height: i32,
    matrix: [i32; 4],
    count: i32,
    timescale: i32,
    pts: *const i64,
    end: i64,
    memory: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct FrameJob {
    source: i32,
    intra: i32,
    warp: [f32; 4],
    motion: [f32; 4],
}

type PreviewFn = extern "C" fn(*mut c_void, i32, *const u8);
type NextFn = extern "C" fn(*mut c_void, i32, *mut FrameJob) -> i64;
type PacketFn = extern "C" fn(*mut c_void, i64, *const u32, *const u32);

unsafe extern "C" {
    fn steadyr_open(
        path: *const c_char,
        frames: *const c_char,
        encoder: *const c_char,
        info: *mut Info,
    ) -> *mut c_void;
    fn steadyr_close(engine: *mut c_void);
    fn steadyr_prepare(engine: *mut c_void, width: i32, height: i32, cached: i32);
    fn steadyr_cancel(engine: *mut c_void);
    fn steadyr_analyze(
        engine: *mut c_void,
        preview_width: i32,
        preview_height: i32,
        wanted: *const u8,
        deliver: PreviewFn,
        user: *mut c_void,
    ) -> c_int;
    fn steadyr_decode_again(engine: *mut c_void, uses: *const i32);
    fn steadyr_render(
        engine: *mut c_void,
        streams: i32,
        qp: i32,
        chroma_qp: i32,
        lambda: i32,
        next: NextFn,
        deliver: PacketFn,
        user: *mut c_void,
    ) -> c_int;
}

/// An opened movie.
pub struct Engine {
    handle: *mut c_void,
    info: Info,
}

// The C side synchronizes analysis, rendering, and cancellation itself.
unsafe impl Sync for Engine {}
unsafe impl Send for Engine {}

impl Drop for Engine {
    fn drop(&mut self) {
        unsafe { steadyr_close(self.handle) };
    }
}

struct Previews<'a> {
    analyzer: &'a Analyzer,
    /// Position of each displayed frame among those in use.
    order: &'a [usize],
    size: usize,
}

extern "C" fn on_preview(user: *mut c_void, frame: i32, pixels: *const u8) {
    let p = unsafe { &*user.cast::<Previews>() };
    let pixels = unsafe { std::slice::from_raw_parts(pixels, p.size) };
    p.analyzer.push(p.order[frame as usize], pixels.to_vec());
}

/// Hands planned frames to the encoder and packets to the writer.
struct Schedule<'a> {
    stream: &'a h264::Stream,
    blocks: usize,
    /// Longest distance between key frames.
    longest: usize,
    state: Mutex<Progress>,
    changed: Condvar,
}

struct Progress {
    samples: Vec<Motion>,
    jobs: Vec<FrameJob>,
    /// Frames since the last key frame, and the key frame's number.
    layout: Vec<(usize, usize)>,
    /// The next frame each stream will look at.
    cursors: [usize; STREAMS],
    /// First frame encoded again, for every time that the zoom changed.
    rewinds: Vec<usize>,
    complete: bool,
    stopped: bool,
    writer: Sender<Event>,
}

enum Event {
    Packet(usize, bool, Vec<u8>),
    Rewind(usize),
    /// A macroblock did not fit its buffer.
    Overflow,
}

impl Schedule<'_> {
    /// Extends or replaces the plan. `steps` covers at least all `samples`.
    fn update(
        &self,
        steps: &[Option<Motion>],
        samples: &[Motion],
        sources: &[usize],
        complete: bool,
    ) {
        let floats = |m: Motion| [m.a, m.b, m.tx, m.ty].map(|v| v as f32);
        let mut guard = self.state.lock().unwrap();
        let state = &mut *guard;
        let same = state
            .samples
            .iter()
            .zip(samples)
            .take_while(|(a, b)| a == b)
            .count();
        if same < state.samples.len() {
            let start = same - state.layout[same].0;
            state.jobs.truncate(start);
            state.layout.truncate(start);
            state.rewinds.push(start);
            for cursor in &mut state.cursors {
                *cursor = start.min(*cursor);
            }
            let _ = state.writer.send(Event::Rewind(start));
        }
        for i in state.jobs.len()..samples.len() {
            let place = match (state.layout.last(), steps[i]) {
                (Some(&(position, group)), Some(_)) if position + 1 < self.longest => {
                    (position + 1, group)
                }
                (Some(&(_, group)), _) => (0, group + 1),
                (None, _) => (0, 0),
            };
            state.layout.push(place);
            // Where this output frame's background sits in the previous one.
            let motion = match steps[i] {
                Some(step) if i > 0 => samples[i - 1]
                    .inverse()
                    .compose(step.inverse())
                    .compose(samples[i]),
                _ => Motion::IDENTITY,
            };
            state.jobs.push(FrameJob {
                source: sources[i] as i32,
                intra: (place.0 == 0).into(),
                warp: floats(samples[i]),
                motion: floats(motion),
            });
        }
        state.samples = samples.to_vec();
        state.complete = complete;
        drop(guard);
        self.changed.notify_all();
    }

    fn stop(&self) {
        self.state.lock().unwrap().stopped = true;
        self.changed.notify_all();
    }
}

extern "C" fn on_next(user: *mut c_void, stream: i32, job: *mut FrameJob) -> i64 {
    let schedule = unsafe { &*user.cast::<Schedule>() };
    let stream = stream as usize;
    let mut state = schedule.state.lock().unwrap();
    loop {
        if state.stopped {
            return -1;
        }
        let from = state.cursors[stream];
        let found = state.layout[from..]
            .iter()
            .position(|place| place.1 % STREAMS == stream);
        if let Some(offset) = found {
            let frame = from + offset;
            state.cursors[stream] = frame + 1;
            unsafe { job.write(state.jobs[frame]) };
            return ((state.rewinds.len() as i64) << 32) | frame as i64;
        }
        if state.complete {
            return -1;
        }
        state = schedule.changed.wait(state).unwrap();
    }
}

extern "C" fn on_packet(user: *mut c_void, ticket: i64, lengths: *const u32, words: *const u32) {
    let schedule = unsafe { &*user.cast::<Schedule>() };
    let (epoch, frame) = ((ticket >> 32) as usize, (ticket & 0xffff_ffff) as usize);
    let stale = |state: &Progress| state.rewinds[epoch..].iter().any(|&start| start <= frame);
    let place = {
        let state = schedule.state.lock().unwrap();
        if stale(&state) {
            return;
        }
        state.layout[frame]
    };
    let lengths = unsafe { std::slice::from_raw_parts(lengths, schedule.blocks) };
    let words = unsafe { std::slice::from_raw_parts(words, schedule.blocks * h264::WORDS) };
    let event = match schedule.stream.frame(place.0, place.1, lengths, words) {
        Some(packet) => Event::Packet(frame, place.0 == 0, packet),
        None => Event::Overflow,
    };
    // Checking and sending under one lock keeps this ahead of any rewind.
    let state = schedule.state.lock().unwrap();
    if !stale(&state) {
        // A closed channel means that writing failed, which is reported there.
        let _ = state.writer.send(event);
    }
}

/// Writes packets in display order as they arrive from both streams.
fn write_packets(writer: &mut mp4::Writer, events: Receiver<Event>, fps: f64) -> Result<usize> {
    let mut waiting = BTreeMap::new();
    let mut next = 0;
    let mut last = Instant::now();
    for event in events {
        match event {
            Event::Packet(frame, key, packet) => {
                waiting.insert(frame, (key, packet));
            }
            Event::Rewind(start) => {
                waiting.split_off(&start);
                if start < next {
                    writer.rewind(start)?;
                    next = start;
                }
            }
            Event::Overflow => bail!("macroblock too large"),
        }
        while let Some((key, packet)) = waiting.remove(&next) {
            writer.frame(&packet, key)?;
            next += 1;
        }
        if last.elapsed().as_secs() >= 5 {
            eprintln!("  {next} frames ({:.1}s of video)", next as f64 / fps);
            last = Instant::now();
        }
    }
    Ok(next)
}

impl Engine {
    /// None if this movie or machine needs the FFmpeg path.
    pub fn open(input: &Path) -> Option<Self> {
        let input = CString::new(input.as_os_str().as_bytes()).ok()?;
        let frames = CString::new([PRELUDE, include_str!("frames.metal")].concat()).ok()?;
        let encoder = CString::new(
            [
                PRELUDE,
                include_str!("cavlc_tables.metal"),
                include_str!("encoder.metal"),
            ]
            .concat(),
        )
        .ok()?;
        let mut info = std::mem::MaybeUninit::<Info>::zeroed();
        let handle = unsafe {
            steadyr_open(
                input.as_ptr(),
                frames.as_ptr(),
                encoder.as_ptr(),
                info.as_mut_ptr(),
            )
        };
        if handle.is_null() {
            return None;
        }
        Some(Self {
            handle,
            info: unsafe { info.assume_init() },
        })
    }

    /// The source frame for each output frame, or None if FFmpeg reads this
    /// movie differently and has to process it.
    pub fn timeline(&self, video: &Video) -> Option<Vec<usize>> {
        let info = &self.info;
        let (w, h) = (info.width as usize, info.height as usize);
        let display = if info.matrix[0] == 0 { (h, w) } else { (w, h) };
        if !video.simple || display != (video.width, video.height) {
            return None;
        }
        let pts = unsafe { std::slice::from_raw_parts(info.pts, info.count as usize) };
        let scale = info.timescale as u32;
        let frames = timeline::resample(pts, info.end, scale, video.start, video.rate);
        (!frames.is_empty()).then_some(frames)
    }

    /// Analyzes and renders the whole movie. `report` receives the final plan.
    pub fn process(
        &self,
        video: &Video,
        args: &Args,
        frames: &[usize],
        audio: Audio,
        output: &Path,
        report: impl Fn(&[Option<Motion>], &path::Plan),
    ) -> Result<()> {
        let shown = self.info.count as usize;
        let mut wanted = vec![0; shown];
        let mut order = vec![usize::MAX; shown];
        let mut used = 0;
        for &frame in frames {
            if wanted[frame] == 0 {
                wanted[frame] = 1;
                order[frame] = used;
                used += 1;
            }
        }
        let cached = self.cached(video);
        unsafe {
            steadyr_prepare(
                self.handle,
                video.width as i32,
                video.height as i32,
                cached as i32,
            )
        };

        let color = video.color_codes();
        let color = h264::Color {
            primaries: color[0],
            transfer: color[1],
            matrix: color[2],
        };
        let stream = h264::Stream {
            width: video.width,
            height: video.height,
            rate: video.rate,
            color,
            qp: QP,
        };
        let count = frames.len();
        let (sender, events) = channel();
        let schedule = Schedule {
            stream: &stream,
            blocks: video.width.div_ceil(16) * video.height.div_ceil(16),
            // Up to four seconds, or half of a short clip so that both
            // streams have work.
            longest: ((video.fps() * 4.0).round() as usize)
                .min(count.div_ceil(STREAMS))
                .clamp(1, 250),
            state: Mutex::new(Progress {
                samples: Vec::new(),
                jobs: Vec::new(),
                layout: Vec::new(),
                cursors: [0; STREAMS],
                rewinds: Vec::new(),
                complete: false,
                stopped: false,
                writer: sender,
            }),
            changed: Condvar::new(),
        };
        let (width, height) = video.preview_size();
        let analyzer = Analyzer::new(width, height, args.mode);
        let stop = || {
            unsafe { steadyr_cancel(self.handle) };
            analyzer.abandon();
            schedule.stop();
        };

        let writer = std::thread::scope(|scope| {
            let analyzing = scope.spawn(|| {
                let previews = Previews {
                    analyzer: &analyzer,
                    order: &order,
                    size: width * height,
                };
                let status = unsafe {
                    steadyr_analyze(
                        self.handle,
                        width as i32,
                        height as i32,
                        wanted.as_ptr(),
                        on_preview,
                        (&raw const previews).cast_mut().cast(),
                    )
                };
                if status != 0 {
                    stop();
                }
                status
            });
            let writing = scope.spawn(|| {
                let write = || -> Result<(mp4::Writer, usize)> {
                    let audio = match audio.finish()? {
                        Some(file) => Some(
                            mp4::Audio::read(file.path()).context("cannot read encoded audio")?,
                        ),
                        None => None,
                    };
                    let track = mp4::Video {
                        width: video.width,
                        height: video.height,
                        rate: video.rate,
                        color,
                    };
                    let mut writer = mp4::Writer::create(output, track, audio, count)?;
                    let written = write_packets(&mut writer, events, video.fps())?;
                    Ok((writer, written))
                };
                let result = write();
                if result.is_err() {
                    stop();
                }
                result
            });
            let rendering = scope.spawn(|| {
                let lambda = (16.0 * 0.92 * f64::from(QP - 12).exp2().powf(1.0 / 6.0)) as i32;
                let status = unsafe {
                    steadyr_render(
                        self.handle,
                        STREAMS as i32,
                        QP,
                        QP, // chroma equals luma below 30
                        lambda,
                        on_next,
                        on_packet,
                        (&raw const schedule).cast_mut().cast(),
                    )
                };
                if status != 0 {
                    stop();
                }
                // Lets the writer finish.
                schedule.state.lock().unwrap().writer = channel().0;
                status
            });

            let mut known = 0;
            while known < used {
                let target = (known + known / 8 + 32).min(used);
                let Some(steps) = analyzer.wait_for(target) else {
                    break;
                };
                known = steps.len();
                let steps = expand(&steps, frames, &order, video);
                let complete = known == used;
                let mut plan = path::plan(
                    &steps,
                    complete,
                    video.width,
                    video.height,
                    video.fps(),
                    args,
                );
                if complete {
                    report(&steps, &plan);
                } else {
                    // Frames outside the cache are decoded again in one pass,
                    // which must not start before the plan is final.
                    let limit = frames.partition_point(|&frame| frame < cached);
                    plan.samples.truncate(limit);
                }
                schedule.update(&steps, &plan.samples, frames, complete);
            }
            let analyzed = analyzing.join().expect("analysis thread panicked");
            if cached < shown && analyzed == 0 {
                let mut uses = vec![0; shown];
                for &frame in frames {
                    uses[frame] += 1;
                }
                unsafe { steadyr_decode_again(self.handle, uses.as_ptr()) };
            }
            let rendered = rendering.join().expect("render thread panicked");
            let (writer, written) = writing.join().expect("writer thread panicked")?;
            ensure!(analyzed == 0 && rendered == 0, "GPU processing failed");
            ensure!(written == count, "missing encoded frames");
            anyhow::Ok(writer)
        })?;
        let (sequence, picture) = stream.parameter_sets(writer.bits_per_second());
        writer.finish(&sequence, &picture)
    }

    /// How many leading frames to keep decoded between the two stages.
    fn cached(&self, video: &Video) -> usize {
        let frame = (video.width * video.height * 3 / 2) as u64;
        ((self.info.memory / frame) as usize).min(self.info.count as usize)
    }
}

/// Spreads steps between distinct source frames over the output frames known
/// so far.
fn expand(
    steps: &[Option<Motion>],
    frames: &[usize],
    order: &[usize],
    video: &Video,
) -> Vec<Option<Motion>> {
    let mut out = Vec::with_capacity(frames.len());
    for (i, &frame) in frames.iter().enumerate() {
        out.push(if i > 0 && frames[i - 1] == frame {
            Some(Motion::IDENTITY)
        } else if let Some(step) = steps.get(order[frame]) {
            step.map(|m| video.upscale(m))
        } else {
            break;
        });
    }
    out
}
