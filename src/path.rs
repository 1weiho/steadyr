use crate::Args;
use crate::motion::Motion;

pub struct Plan {
    /// Inverse transforms from output pixel centers to the source frame.
    pub samples: Vec<Motion>,
    pub peak_zoom: f64,
    pub limited: usize,
}

pub fn plan(steps: &[Option<Motion>], width: usize, height: usize, fps: f64, args: &Args) -> Plan {
    let mut result = Plan {
        samples: Vec::with_capacity(steps.len()),
        peak_zoom: 1.0,
        limited: 0,
    };
    let mut poses = Vec::new();
    let sigma = fps * args.smooth * 0.5;
    let half = (width as f64 / 2.0, height as f64 / 2.0);

    let mut finish_shot = |poses: &[Motion]| {
        let start = result.samples.len();
        let mut zoom: f64 = 1.0;
        for (i, pose) in poses.iter().enumerate() {
            let correction = if args.camera_lock {
                pose.inverse()
            } else {
                smooth(poses, i, sigma)
            };
            let mut warp = correction.fraction(args.strength);
            if !args.no_zoom {
                if required_zoom(warp, half) > args.max_zoom {
                    warp = constrain(warp, half, args.max_zoom);
                    result.limited += 1;
                }
                zoom = zoom.max(required_zoom(warp, half));
            }
            result.samples.push(warp.inverse());
        }
        // One centered crop per shot avoids visible zoom pumping.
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
            finish_shot(&poses);
            poses.clear();
            poses.push(Motion::IDENTITY);
        }
    }
    finish_shot(&poses);
    result
}

fn smooth(poses: &[Motion], i: usize, sigma: f64) -> Motion {
    if sigma < 0.25 || poses.len() < 2 {
        return Motion::IDENTITY;
    }
    let radius = (sigma * 3.0).ceil() as usize;
    let start = i.saturating_sub(radius);
    let end = (i + radius + 1).min(poses.len());
    let inverse = poses[i].inverse();

    // Fit a local line rather than padding the ends with still frames. A pan
    // at constant speed then needs no correction, even near a cut.
    let mut moments = [0.0; 3];
    let mut sums = [[0.0; 2]; 4];
    for (j, &pose) in poses[start..end].iter().enumerate() {
        let t = (start + j) as f64 - i as f64;
        let weight = (-0.5 * (t / sigma).powi(2)).exp();
        moments[0] += weight;
        moments[1] += t * weight;
        moments[2] += t * t * weight;
        // S_t P_t^-1 in the current frame's coordinates, not the first frame's.
        let m = pose.compose(inverse);
        let values = [m.tx, m.ty, m.b.atan2(m.a), m.a.hypot(m.b).ln()];
        for (sum, value) in sums.iter_mut().zip(values) {
            sum[0] += weight * value;
            sum[1] += weight * t * value;
        }
    }
    let [w, wt, wtt] = moments;
    let [tx, ty, angle, log_scale] = sums.map(|[v, vt]| (wtt * v - wt * vt) / (w * wtt - wt * wt));
    let scale = log_scale.exp();
    Motion {
        a: scale * angle.cos(),
        b: scale * angle.sin(),
        tx,
        ty,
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
        for i in 0..path.len() {
            assert!(smooth(&path, i, 3.0).tx.abs() < 1e-9);
        }
        path[15].tx += 8.0;
        let correction = smooth(&path, 15, 3.0);
        assert!((-8.0..-6.0).contains(&correction.tx));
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
        let p = plan(&steps, 400, 200, 30.0, &args);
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
