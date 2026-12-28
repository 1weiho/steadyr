use rayon::prelude::*;

use crate::Args;
use crate::motion::Motion;

pub struct Plan {
    /// Inverse transforms from output pixel centers to the source frame.
    pub samples: Vec<Motion>,
    pub peak_zoom: f64,
    pub limited: usize,
}

/// How many later frames can still change the correction of a frame. None if
/// the whole shot can.
fn lookahead(sigma: f64, args: &Args) -> Option<usize> {
    if args.camera_lock {
        return args.no_zoom.then_some(0);
    }
    if sigma < MIN_SIGMA {
        return Some(0);
    }
    Some(radius(sigma) + radius(SWAY * sigma))
}

/// Plans the frames known so far. Unless `complete`, more steps will follow,
/// and the plan covers only frames whose path they cannot change. The zoom of
/// the last shot may still grow, which changes that shot's samples.
pub fn plan(
    steps: &[Option<Motion>],
    complete: bool,
    width: usize,
    height: usize,
    fps: f64,
    args: &Args,
) -> Plan {
    let mut result = Plan {
        samples: Vec::with_capacity(steps.len()),
        peak_zoom: 1.0,
        limited: 0,
    };
    let mut poses = Vec::new();
    let sigma = fps * args.smooth * 0.5;
    let half = (width as f64 / 2.0, height as f64 / 2.0);

    let mut finish_shot = |poses: &[Motion], open: bool| {
        if poses.is_empty() {
            return;
        }
        let start = result.samples.len();
        let mut zoom: f64 = 1.0;
        let mut warps = if args.camera_lock {
            poses.iter().map(|p| p.inverse()).collect::<Vec<_>>()
        } else {
            stabilize(poses, sigma, half)
        };
        if open {
            let unsettled = lookahead(sigma, args).unwrap_or(warps.len());
            warps.truncate(warps.len().saturating_sub(unsettled));
        }
        for warp in &mut warps {
            *warp = warp.fraction(args.strength);
        }
        if args.camera_lock && !args.no_zoom {
            reframe(&mut warps, half, args.max_zoom);
        }
        for mut warp in warps {
            if !args.no_zoom {
                if required_zoom(warp, half) > args.max_zoom {
                    warp = constrain(warp, half, args.max_zoom);
                    result.limited += 1;
                }
                zoom = zoom.max(required_zoom(warp, half));
            }
            result.samples.push(warp.inverse());
        }
        // One centered crop per shot avoids visible zoom pumping. Rounding it up
        // keeps a slightly larger peak later in the shot from changing it, which
        // would discard frames already encoded with the smaller value.
        // The tolerance, far below a pixel, absorbs numerical noise.
        let step = ((zoom - 1.0) / ZOOM_STEP - 1e-4).ceil().max(0.0);
        zoom = (1.0 + step * ZOOM_STEP).min(args.max_zoom);
        for sample in &mut result.samples[start..] {
            sample.a /= zoom;
            sample.b /= zoom;
        }
        result.peak_zoom = result.peak_zoom.max(zoom);
    };

    for &step in steps {
        let previous = poses.last().copied().unwrap_or(Motion::IDENTITY);
        let pose = step.map(|delta| delta.compose(previous));
        if let Some(p) = pose.filter(|p| (0.01..100.0).contains(&p.a.hypot(p.b))) {
            poses.push(p);
        } else {
            finish_shot(&poses, false);
            poses.clear();
            poses.push(Motion::IDENTITY);
        }
    }
    finish_shot(&poses, !complete);
    result
}

/// Zoom factors are multiples of this.
const ZOOM_STEP: f64 = 0.01;

/// Below this the filter would not reach the neighboring frames.
const MIN_SIGMA: f64 = 0.25;
/// Width of the slow filter relative to the fast one.
const SWAY: f64 = 6.0;

fn radius(sigma: f64) -> usize {
    (sigma * 3.0).ceil() as usize
}

fn stabilize(poses: &[Motion], sigma: f64, half: (f64, f64)) -> Vec<Motion> {
    if sigma < MIN_SIGMA || poses.len() < 2 {
        return vec![Motion::IDENTITY; poses.len()];
    }
    // First suppress fast shake. Use the resulting path, not noisy raw poses,
    // to decide which frames belong together when filtering slower sway.
    let guide: Vec<_> = poses
        .par_iter()
        .enumerate()
        .map(|(i, p)| smooth(poses, i, sigma, None).compose(*p))
        .collect();
    poses
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let target = smooth(&guide, i, SWAY * sigma, Some(half)).compose(guide[i]);
            target.compose(p.inverse())
        })
        .collect()
}

fn smooth(poses: &[Motion], i: usize, sigma: f64, half: Option<(f64, f64)>) -> Motion {
    let radius = radius(sigma);
    let start = i.saturating_sub(radius);
    let end = (i + radius + 1).min(poses.len());
    let inverse = poses[i].inverse();

    // Fit a local line rather than padding the ends with still frames. A pan
    // at constant speed then needs no correction, even near a cut.
    let mut moments = [0.0; 3];
    let mut sums = [[0.0; 2]; 4];
    for (j, &pose) in poses[start..end].iter().enumerate() {
        let t = (start + j) as f64 - i as f64;
        let m = pose.compose(inverse);
        let mut distance = (t / sigma).powi(2);
        if let Some((w, h)) = half {
            // A large reframe should not pull an otherwise still shot toward
            // it seconds in advance. One spatial sigma is 8% of a frame.
            distance += (m.tx / (0.16 * w)).powi(2)
                + (m.ty / (0.16 * h)).powi(2)
                + ((m.a - 1.0).powi(2) + m.b.powi(2)) / 0.08_f64.powi(2);
        }
        let weight = (-0.5 * distance).exp();
        moments[0] += weight;
        moments[1] += t * weight;
        moments[2] += t * t * weight;
        // S_t P_t^-1 in the current frame's coordinates, not the first frame's.
        let values = [m.tx, m.ty, m.b.atan2(m.a), m.a.hypot(m.b).ln()];
        for (sum, value) in sums.iter_mut().zip(values) {
            sum[0] += weight * value;
            sum[1] += weight * t * value;
        }
    }
    let [w, wt, wtt] = moments;
    let det = w * wtt - wt * wt;
    if det < 1e-10 {
        return Motion::IDENTITY;
    }
    let [tx, ty, angle, log_scale] = sums.map(|[v, vt]| (wtt * v - wt * vt) / det);
    let scale = log_scale.exp();
    Motion {
        a: scale * angle.cos(),
        b: scale * angle.sin(),
        tx,
        ty,
    }
}

// A fixed framing offset can keep more of a locked shot inside the crop
// budget. Ignore extreme positions such as the camera being lowered at the end.
fn reframe(warps: &mut [Motion], half: (f64, f64), limit: f64) {
    let coverage = |offset: Motion| {
        warps
            .iter()
            .filter(|&&w| required_zoom(offset.compose(w), half) <= limit)
            .count()
    };
    let original = coverage(Motion::IDENTITY);
    if original == warps.len() {
        return;
    }
    let center = |mut values: Vec<f64>| {
        values.sort_unstable_by(f64::total_cmp);
        let trim = values.len() / 10;
        (values[trim] + values[values.len() - 1 - trim]) / 2.0
    };
    let offset = Motion {
        tx: -center(warps.iter().map(|p| p.tx).collect()),
        ty: -center(warps.iter().map(|p| p.ty).collect()),
        ..Motion::IDENTITY
    };
    if required_zoom(offset, half) <= limit && coverage(offset) > original {
        for warp in warps {
            *warp = offset.compose(*warp);
        }
    }
}

fn required_zoom(warp: Motion, (x, y): (f64, f64)) -> f64 {
    // The input footprint is inverse(warp) applied to the output rectangle
    // after dividing its half-extents by zoom. Check all four corners at once.
    let m = warp.inverse();
    let (room_x, room_y) = (x - m.tx.abs(), y - m.ty.abs());
    if room_x <= 0.0 || room_y <= 0.0 {
        return f64::INFINITY;
    }
    let zx = (m.a.abs() * x + m.b.abs() * y) / room_x;
    let zy = (m.b.abs() * x + m.a.abs() * y) / room_y;
    zx.max(zy).max(1.0)
}

fn constrain(warp: Motion, half: (f64, f64), limit: f64) -> Motion {
    let (mut lo, mut hi) = (0.0, 1.0);
    for _ in 0..24 {
        let mid = (lo + hi) / 2.0;
        if required_zoom(warp.fraction(mid), half) <= limit {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    warp.fraction(lo)
}

#[cfg(test)]
mod tests {
    use clap::Parser;

    use super::*;

    fn shift(tx: f64) -> Motion {
        Motion {
            tx,
            ..Motion::IDENTITY
        }
    }

    #[test]
    fn smooths_a_spike_without_braking_a_pan() {
        let mut path: Vec<_> = (0..31).map(|i| shift(i as f64 * 4.0)).collect();
        for correction in stabilize(&path, 3.0, (160.0, 90.0)) {
            assert!(correction.tx.abs() < 1e-9);
        }
        path[15].tx += 8.0;
        let correction = stabilize(&path, 3.0, (160.0, 90.0))[15];
        assert!((-8.0..-6.0).contains(&correction.tx));
    }

    #[test]
    fn suppresses_slow_sway_without_anticipating_a_late_reframe() {
        let mut path: Vec<_> = (0..600)
            .map(|i| shift(12.0 * (std::f64::consts::TAU * i as f64 / 120.0).sin()))
            .collect();
        let half = (270.0, 480.0);
        let corrections = stabilize(&path, 10.5, half);
        let energy: f64 = (210..390)
            .map(|i| corrections[i].compose(path[i]).tx.powi(2))
            .sum();
        assert!((energy / 180.0).sqrt() < 3.0);
        path[..420].fill(shift(0.0));
        path[420..].fill(shift(200.0));
        let corrections = stabilize(&path, 10.5, half);
        assert!(corrections[300].tx.abs() < 1.5);
        assert!(corrections.iter().all(|m| m.tx.is_finite()));
        assert_eq!(
            stabilize(&path, 0.0, half),
            vec![Motion::IDENTITY; path.len()]
        );
    }

    #[test]
    fn lock_uses_one_crop_offset_and_ignores_a_late_outlier() {
        let args = Args::parse_from(["steadyr", "in.mp4", "--camera-lock"]);
        let mut steps = vec![Some(shift(0.0)); 21];
        steps[0] = None;
        steps[10] = Some(shift(18.0));
        steps[20] = Some(shift(100.0));
        let p = plan(&steps, true, 200, 300, 60.0, &args);
        assert_eq!(p.limited, 1);
        assert!(p.peak_zoom <= args.max_zoom);
        for (i, m) in p.samples[..20].iter().enumerate() {
            let raw = if i < 10 { 0.0 } else { 18.0 };
            assert!((m.inverse().apply(raw, 0.0).0 - 9.0 * p.peak_zoom).abs() < 1e-8);
        }
    }

    #[test]
    fn partial_plans_settle_on_the_complete_one() {
        let args = Args::parse_from(["steadyr", "in.mp4", "--no-zoom"]);
        let mut steps: Vec<_> = (0..400)
            .map(|i| Some(shift(5.0 * (i as f64 * 1.3).sin())))
            .collect();
        steps[0] = None;
        steps[60] = None;
        let full = plan(&steps, true, 640, 360, 30.0, &args).samples;
        assert_eq!(full.len(), 400);
        for known in [1, 59, 61, 200, 399] {
            let part = plan(&steps[..known], false, 640, 360, 30.0, &args).samples;
            assert!(known <= 60 || part.len() >= 60);
            assert!(known < 200 || part.len() > 60);
            assert_eq!(part, full[..part.len()]);
        }
        // With zoom, only the scale of the unfinished shot may still change.
        let args = Args::parse_from(["steadyr", "in.mp4"]);
        let full = plan(&steps, true, 640, 360, 30.0, &args).samples;
        let part = plan(&steps[..200], false, 640, 360, 30.0, &args).samples;
        assert_eq!(part[..60], full[..60]);
    }

    #[test]
    fn does_not_zoom_into_a_path_that_needs_no_correction() {
        let args = Args::parse_from(["steadyr", "in.mp4"]);
        let mut steps = vec![Some(shift(1.7)); 40];
        steps[0] = None;
        let p = plan(&steps, true, 640, 360, 30.0, &args);
        assert_eq!(p.peak_zoom, 1.0);
        steps[20] = Some(shift(6.0));
        let zoom = plan(&steps, true, 640, 360, 30.0, &args).peak_zoom;
        assert!(zoom > 1.0 && ((zoom / ZOOM_STEP).round() * ZOOM_STEP - zoom).abs() < 1e-9);
    }

    #[test]
    fn camera_lock_restarts_at_cuts_and_respects_strength() {
        let args = Args::parse_from([
            "steadyr",
            "in.mp4",
            "--camera-lock",
            "--strength",
            "0.75",
            "--no-zoom",
        ]);
        let steps = [None, Some(shift(8.0)), None, Some(shift(-4.0))];
        let p = plan(&steps, true, 400, 200, 30.0, &args);
        assert_eq!(p.samples, [shift(0.0), shift(6.0), shift(0.0), shift(-3.0)]);
        assert_eq!(p.peak_zoom, 1.0);
    }

    #[test]
    fn caps_zoom_without_exposing_corners() {
        let half = (1920.0, 1080.0);
        assert!((required_zoom(shift(192.0), half) - 1.0 / 0.9).abs() < 1e-9);
        let warp = Motion {
            a: 0.92,
            b: 0.12,
            tx: 500.0,
            ty: -300.0,
        };
        let bounded = constrain(warp, half, 1.15);
        let z = required_zoom(bounded, half);
        assert!((1.14999..=1.15).contains(&z));
        for x in [-half.0, half.0] {
            for y in [-half.1, half.1] {
                let (u, v) = bounded.inverse().apply(x / z, y / z);
                assert!(u.abs() <= half.0 + 1e-8 && v.abs() <= half.1 + 1e-8);
            }
        }
    }
}
