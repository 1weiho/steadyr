use std::collections::HashMap;
use std::sync::{Arc, Condvar, Mutex};

use crate::Mode;
use crate::motion::{Motion, Track, estimate};

const R: i32 = 4;
const SIDE: usize = (2 * R + 1) as usize;

// Vertex of the parabola through three adjacent matching costs.
fn subpixel(left: f64, center: f64, right: f64) -> f64 {
    if center == 0.0 || left.min(right) <= center || !(left + right).is_finite() {
        return 0.0;
    }
    (left - right) / (2.0 * (left + right - 2.0 * center))
}

#[derive(Clone)]
struct Gray {
    pixels: Vec<u8>,
    width: usize,
    height: usize,
}

impl Gray {
    fn half(&self) -> Self {
        let (width, height) = (self.width / 2, self.height / 2);
        let mut pixels = Vec::with_capacity(width * height);
        for y in 0..height {
            for x in 0..width {
                let i = 2 * (y * self.width + x);
                let sum = u16::from(self.pixels[i])
                    + u16::from(self.pixels[i + 1])
                    + u16::from(self.pixels[i + self.width])
                    + u16::from(self.pixels[i + self.width + 1]);
                pixels.push(((sum + 2) / 4) as u8);
            }
        }
        Self {
            pixels,
            width,
            height,
        }
    }

    // det / trace of the local gradient tensor favors corners over single edges.
    fn corner(&self, x: usize, y: usize) -> f64 {
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for row in y - 1..=y + 1 {
            for col in x - 1..=x + 1 {
                let i = row * self.width + col;
                let dx = f64::from(self.pixels[i + 1]) - f64::from(self.pixels[i - 1]);
                let dy =
                    f64::from(self.pixels[i + self.width]) - f64::from(self.pixels[i - self.width]);
                xx += dx * dx;
                yy += dy * dy;
                xy += dx * dy;
            }
        }
        (xx * yy - xy * xy) / (xx + yy + 1.0)
    }

    fn features(&self) -> Vec<(i32, i32)> {
        let cell = (self.width.max(self.height) / 16).max(12);
        let mut points = Vec::new();
        let margin = R as usize + 2;
        for row in (margin..self.height - margin).step_by(cell) {
            for col in (margin..self.width - margin).step_by(cell) {
                let mut best = None;
                let mut score = 300.0;
                for y in (row..(row + cell).min(self.height - margin)).step_by(3) {
                    for x in (col..(col + cell).min(self.width - margin)).step_by(3) {
                        let value = self.corner(x, y);
                        if value > score {
                            score = value;
                            best = Some((x as i32, y as i32));
                        }
                    }
                }
                points.extend(best);
            }
        }
        points
    }

    fn contains(&self, x: i32, y: i32) -> bool {
        x >= R && y >= R && x + R < self.width as i32 && y + R < self.height as i32
    }

    fn difference(&self, next: &Self, dx: i32, dy: i32) -> f64 {
        let (w, h) = (self.width as i32, self.height as i32);
        if dx.abs() >= w / 3 || dy.abs() >= h / 3 {
            return f64::INFINITY;
        }
        let stride = (self.width.max(self.height) / 144).max(1);
        let mut sum = 0u32;
        let mut count = 0u32;
        for y in ((-dy).max(0)..h - dy.max(0)).step_by(stride) {
            for x in ((-dx).max(0)..w - dx.max(0)).step_by(stride) {
                let p = self.pixels[(y * w + x) as usize];
                let q = next.pixels[((y + dy) * w + x + dx) as usize];
                sum += u32::from(p.abs_diff(q).min(64));
                count += 1;
            }
        }
        f64::from(sum) / f64::from(count)
    }

    fn cost(&self, next: &Self, x: i32, y: i32, u: i32, v: i32) -> u32 {
        let mut total = 0;
        for row in -R..=R {
            let i = (y + row) as usize * self.width + (x - R) as usize;
            let j = (v + row) as usize * self.width + (u - R) as usize;
            for (&a, &b) in self.pixels[i..i + SIDE]
                .iter()
                .zip(&next.pixels[j..j + SIDE])
            {
                let diff = i32::from(a) - i32::from(b);
                total += (diff * diff) as u32;
            }
        }
        total
    }

    fn search(
        &self,
        next: &Self,
        point: (i32, i32),
        center: (i32, i32),
        radius: i32,
    ) -> Option<(i32, i32)> {
        let (x, y) = point;
        let (cx, cy) = center;
        let mut best = u32::MAX;
        let mut found = None;
        for v in cy - radius..=cy + radius {
            for u in cx - radius..=cx + radius {
                if next.contains(u, v) {
                    let cost = self.cost(next, x, y, u, v);
                    if cost < best || (cost == best && (u, v) == center) {
                        best = cost;
                        found = Some((u, v));
                    }
                }
            }
        }
        found
    }

    fn centered(&self, x: i32, y: i32) -> (f64, f64) {
        (
            x as f64 - (self.width - 1) as f64 / 2.0,
            y as f64 - (self.height - 1) as f64 / 2.0,
        )
    }

    fn refine(&self, next: &Self, x: i32, y: i32, u: i32, v: i32) -> Option<Track> {
        let center = self.cost(next, x, y, u, v) as f64;
        if center > (30 * 30 * SIDE * SIDE) as f64 {
            return None;
        }
        let offset = |sx: i32, sy: i32| {
            if center == 0.0 || !next.contains(u - sx, v - sy) || !next.contains(u + sx, v + sy) {
                return 0.0;
            }
            let l = self.cost(next, x, y, u - sx, v - sy) as f64;
            let r = self.cost(next, x, y, u + sx, v + sy) as f64;
            subpixel(l, center, r)
        };
        let (px, py) = self.centered(x, y);
        let (qx, qy) = self.centered(u, v);
        Some(Track {
            x: px,
            y: py,
            u: qx + offset(1, 0),
            v: qy + offset(0, 1),
        })
    }
}

struct Tracker {
    reference: Gray,
    points: Vec<(i32, i32)>,
    pose: Motion,
    misses: u8,
}

impl Tracker {
    fn new(first: &Pyramid) -> Self {
        let reference = first.0[0].clone();
        let points = reference.features();
        Self {
            reference,
            points,
            pose: Motion::IDENTITY,
            misses: 0,
        }
    }

    /// Takes the motion measured from the previous frame to `current`, or None
    /// at a cut, and returns it corrected for drift.
    fn advance(&mut self, current: &Pyramid, step: Option<Motion>, mode: Mode) -> Option<Motion> {
        let Some(step) = step else {
            *self = Self::new(current);
            return None;
        };
        // Pairwise motion predicts the search area. Measuring against a common
        // reference prevents small subpixel errors from accumulating over time.
        let predicted = step.compose(self.pose);
        let pose = match self.register(&current.0[0], predicted, mode) {
            Some(pose) => {
                self.misses = 0;
                pose
            }
            // A transient blur or half-pixel shift can spoil a match for one
            // frame. Keep predicting only while adjacent tracking is reliable.
            None if self.misses < 3 => {
                self.misses += 1;
                predicted
            }
            None => {
                *self = Self::new(current);
                return Some(step);
            }
        };
        let corrected = pose.compose(self.pose.inverse());
        self.pose = pose;
        Some(corrected)
    }

    fn register(&self, next: &Gray, predicted: Motion, mode: Mode) -> Option<Motion> {
        let a = &self.reference;
        let tracks: Vec<_> = self
            .points
            .iter()
            .filter_map(|&(x, y)| {
                let (px, py) = a.centered(x, y);
                let (qx, qy) = predicted.apply(px, py);
                let guess = (x + (qx - px).round() as i32, y + (qy - py).round() as i32);
                let (u, v) = a.search(next, (x, y), guess, 3)?;
                a.refine(next, x, y, u, v)
            })
            .collect();
        let pose = estimate(&tracks, self.points.len(), mode)?;
        let residual = pose.compose(predicted.inverse());
        let radius = (a.width as f64).hypot(a.height as f64) / 2.0;
        let error = residual.tx.hypot(residual.ty) + radius * (residual.a - 1.0).hypot(residual.b);
        (error <= 2.0).then_some(pose)
    }
}

struct Pyramid(Vec<Gray>);

impl Pyramid {
    fn new(pixels: Vec<u8>, width: usize, height: usize) -> Self {
        let mut levels = vec![Gray {
            pixels,
            width,
            height,
        }];
        while levels.len() < 4 {
            let last = levels.last().unwrap();
            if last.width.min(last.height) < 48 {
                break;
            }
            levels.push(last.half());
        }
        Self(levels)
    }

    fn motion(&self, next: &Self, mode: Mode) -> Option<Motion> {
        if self.0[0].pixels == next.0[0].pixels {
            return Some(Motion::IDENTITY);
        }
        let points = self.0[0].features();
        let tracks: Vec<_> = points
            .iter()
            .filter_map(|&(x, y)| self.track(next, x, y))
            .collect();
        estimate(&tracks, points.len(), mode).or_else(|| self.direct_translation(next))
    }

    // A scene can have strong edges but too few isolated corners. Fall back
    // to a global shift only if it substantially improves frame alignment.
    fn direct_translation(&self, next: &Self) -> Option<Motion> {
        let (mut dx, mut dy) = (0, 0);
        let mut radius = 6;
        for (a, b) in self.0.iter().zip(&next.0).rev() {
            let (cx, cy) = (dx * 2, dy * 2);
            (dx, dy) = (cx, cy);
            let mut best = a.difference(b, cx, cy);
            for y in cy - radius..=cy + radius {
                for x in cx - radius..=cx + radius {
                    let cost = a.difference(b, x, y);
                    if cost < best {
                        (dx, dy, best) = (x, y, cost);
                    }
                }
            }
            radius = 2;
        }
        let cost = |x, y| self.0[0].difference(&next.0[0], x, y);
        let base = cost(0, 0);
        let best = cost(dx, dy);
        if best > 14.0 || best >= base * 0.65 {
            return (base < 1.0).then_some(Motion::IDENTITY);
        }
        Some(Motion {
            tx: dx as f64 + subpixel(cost(dx - 1, dy), best, cost(dx + 1, dy)),
            ty: dy as f64 + subpixel(cost(dx, dy - 1), best, cost(dx, dy + 1)),
            ..Motion::IDENTITY
        })
    }

    fn track(&self, next: &Self, x: i32, y: i32) -> Option<Track> {
        let (mut dx, mut dy) = (0, 0);
        let mut radius = 6;
        for level in (0..self.0.len()).rev() {
            let (a, b) = (&self.0[level], &next.0[level]);
            let (px, py) = (x >> level, y >> level);
            if !a.contains(px, py) {
                continue;
            }
            let (cx, cy) = (px + 2 * dx, py + 2 * dy);
            let (u, v) = a.search(b, (px, py), (cx, cy), radius)?;
            (dx, dy) = (u - px, v - py);
            radius = 2;
        }

        self.0[0].refine(&next.0[0], x, y, x + dx, y + dy)
    }
}

/// Measures motion between consecutive frames, which may arrive in any order.
/// Pairs are independent and run in parallel; only the comparison with the
/// shared reference frame has to follow the order of the video.
pub struct Analyzer {
    shared: Arc<Shared>,
}

struct Shared {
    width: usize,
    height: usize,
    mode: Mode,
    state: Mutex<State>,
    changed: Condvar,
}

#[derive(Default)]
struct State {
    /// Frames still needed by a pair, with the number of such pairs.
    frames: HashMap<usize, (Arc<Pyramid>, u8)>,
    /// Pair measurements waiting for their turn.
    pairs: HashMap<usize, (Arc<Pyramid>, Option<Motion>)>,
    steps: Vec<Option<Motion>>,
    /// None while a worker is using it.
    tracker: Option<Option<Tracker>>,
    running: usize,
    panicked: bool,
    abandoned: bool,
}

/// Frames being processed at once, to bound memory if decoding is faster.
const BACKLOG: usize = 64;

impl Analyzer {
    pub fn new(width: usize, height: usize, mode: Mode) -> Self {
        Self {
            shared: Arc::new(Shared {
                width,
                height,
                mode,
                state: Mutex::new(State {
                    tracker: Some(None),
                    ..State::default()
                }),
                changed: Condvar::new(),
            }),
        }
    }

    /// Adds a frame. Blocks while too much earlier work is unfinished.
    pub fn push(&self, index: usize, pixels: Vec<u8>) {
        let mut state = self.shared.state.lock().unwrap();
        while state.running >= BACKLOG {
            state = self.shared.changed.wait(state).unwrap();
        }
        state.running += 1;
        drop(state);
        let shared = self.shared.clone();
        rayon::spawn(move || {
            let work = std::panic::AssertUnwindSafe(|| shared.process(index, pixels));
            let failed = std::panic::catch_unwind(work).is_err();
            let mut state = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            state.panicked |= failed;
            state.running -= 1;
            drop(state);
            shared.changed.notify_all();
        });
    }

    /// Waits until at least `count` leading steps are known, then returns all
    /// of them. None if the analysis was abandoned.
    #[cfg_attr(not(metal), allow(dead_code))]
    pub fn wait_for(&self, count: usize) -> Option<Vec<Option<Motion>>> {
        let mut state = self.shared.state.lock().unwrap();
        while state.steps.len() < count {
            if state.panicked || state.abandoned {
                return None;
            }
            state = self.shared.changed.wait(state).unwrap();
        }
        Some(state.steps.clone())
    }

    /// Releases anyone waiting for frames that will not come.
    #[cfg_attr(not(metal), allow(dead_code))]
    pub fn abandon(&self) {
        self.shared.state.lock().unwrap().abandoned = true;
        self.shared.changed.notify_all();
    }

    /// Waits for all `count` frames and returns the step into each of them.
    pub fn finish(self, count: usize) -> Vec<Option<Motion>> {
        let mut state = self.shared.state.lock().unwrap();
        while state.running > 0 {
            state = self.shared.changed.wait(state).unwrap();
        }
        assert!(!state.panicked, "motion analysis panicked");
        assert_eq!(state.steps.len(), count, "missing frames");
        std::mem::take(&mut state.steps)
    }
}

impl Shared {
    fn process(&self, index: usize, pixels: Vec<u8>) {
        let frame = Arc::new(Pyramid::new(pixels, self.width, self.height));
        let mut state = self.state.lock().unwrap();
        let mut ready = Vec::new();
        let mut uses = 2;
        if index == 0 {
            uses = 1;
            state.pairs.insert(0, (frame.clone(), None));
        }
        for (neighbor, first) in [(index.checked_sub(1), true), (Some(index + 1), false)] {
            let Some(at) = neighbor else { continue };
            let Some((other, left)) = state.frames.get_mut(&at) else {
                continue;
            };
            *left -= 1;
            uses -= 1;
            ready.push(if first {
                (index, other.clone(), frame.clone())
            } else {
                (at, frame.clone(), other.clone())
            });
            if *left == 0 {
                state.frames.remove(&at);
            }
        }
        if uses > 0 {
            state.frames.insert(index, (frame, uses));
        }
        drop(state);

        for (at, previous, current) in ready {
            let step = previous.motion(&current, self.mode);
            self.state.lock().unwrap().pairs.insert(at, (current, step));
        }
        self.register();
    }

    fn register(&self) {
        let mut state = self.state.lock().unwrap();
        // Another worker holding the tracker will also pick up this pair.
        let Some(mut tracker) = state.tracker.take() else {
            return;
        };
        loop {
            let next = state.steps.len();
            let Some((frame, step)) = state.pairs.remove(&next) else {
                state.tracker = Some(tracker);
                return;
            };
            drop(state);
            let step = match &mut tracker {
                Some(active) => active.advance(&frame, step, self.mode),
                None => {
                    tracker = Some(Tracker::new(&frame));
                    None
                }
            };
            state = self.state.lock().unwrap();
            state.steps.push(step);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn subpixel_steps_do_not_accumulate_drift_or_bridge_a_cut() {
        let (w, h) = (160, 96);
        let texture: Vec<_> = (0..w * h)
            .map(|i| {
                let mut n = (i as u32).wrapping_mul(2_654_435_761);
                n ^= n >> 13;
                (n.wrapping_mul(0x85eb_ca6b) >> 24) as u16
            })
            .collect();
        let frame = |quarter: usize| {
            let pixels = (0..w * h)
                .map(|i| {
                    let x = (i % w + w - quarter / 4) % w;
                    let row = (i / w) * w;
                    let weight = (quarter % 4) as u16;
                    ((texture[row + x] * (4 - weight) + texture[row + (x + w - 1) % w] * weight)
                        / 4) as u8
                })
                .collect();
            Pyramid::new(pixels, w, h)
        };
        let mut previous = frame(0);
        let mut tracker = Tracker::new(&previous);
        let mut advance = |tracker: &mut Tracker, next: Pyramid| {
            let step = previous.motion(&next, Mode::Translation);
            previous = next;
            tracker.advance(&previous, step, Mode::Translation)
        };
        let mut pose = Motion::IDENTITY;
        for quarter in 1..=40 {
            let step = advance(&mut tracker, frame(quarter)).unwrap();
            pose = step.compose(pose);
            assert!(
                (pose.tx - quarter as f64 / 4.0).hypot(pose.ty) < 0.35,
                "quarter={quarter} pose={pose:?} step={step:?} reference pose={:?}",
                tracker.pose
            );
        }
        let blank = Pyramid::new(vec![128; w * h], w, h);
        assert!(advance(&mut tracker, blank).is_none());
        assert!(advance(&mut tracker, frame(0)).is_none());
        let resumed = advance(&mut tracker, frame(4)).unwrap();
        assert!((resumed.tx - 1.0).abs() < 0.1);
    }

    #[test]
    fn sparse_edges_support_translation_but_not_a_cut() {
        let frame = |dx: usize, dy: usize| {
            let data = (0..200 * 120)
                .map(|i: usize| {
                    if (i % 200).abs_diff(88 + dx) < 12 || (i / 200).abs_diff(60 + dy) < 8 {
                        200
                    } else {
                        40
                    }
                })
                .collect();
            Pyramid::new(data, 200, 120)
        };
        let first = frame(0, 0);
        let next = frame(7, 3);
        let found = first.motion(&next, Mode::Similarity).unwrap();
        assert!((found.tx - 7.0).hypot(found.ty - 3.0) < 0.2);
        let cut = Pyramid::new(vec![230; 200 * 120], 200, 120);
        assert!(first.motion(&cut, Mode::Similarity).is_none());
    }

    #[test]
    fn detects_shift_and_rejects_loss_of_texture() {
        let (w, h) = (240, 144);
        let pixels: Vec<_> = (0..w * h)
            .map(|i| {
                let n = (i as u32).wrapping_mul(2_654_435_761);
                (n ^ (n >> 13) ^ (n >> 23)) as u8
            })
            .collect();
        let mut shifted = vec![0; w * h];
        for y in 4..h {
            shifted[(y - 4) * w + 8..(y - 3) * w].copy_from_slice(&pixels[y * w..(y + 1) * w - 8]);
        }
        let first = Pyramid::new(pixels, w, h);
        let second = Pyramid::new(shifted, w, h);
        let step = first.motion(&second, Mode::Translation).unwrap();
        assert!((step.tx - 8.0).hypot(step.ty + 4.0) < 0.1);
        let blank = Pyramid::new(vec![100; w * h], w, h);
        assert!(blank.motion(&first, Mode::Similarity).is_none());
    }
}
