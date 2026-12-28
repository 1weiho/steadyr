//! Constant frame rate conversion with the rules of FFmpeg's `fps` filter, so
//! that both paths show the same source frame at every output frame.

/// For each output frame, the index of the source frame to show. `pts` is
/// sorted and `end` is when the last frame stops being shown; both are in
/// units of 1/`scale` seconds. `start` seconds is time zero of the output.
#[cfg_attr(not(metal), allow(dead_code))]
pub fn resample(pts: &[i64], end: i64, scale: u32, start: f64, rate: (u32, u32)) -> Vec<usize> {
    let origin = (start * f64::from(scale)).round() as i64;
    let slot = |t: i64| {
        let num = i128::from(t - origin) * i128::from(rate.0);
        let den = i128::from(scale) * i128::from(rate.1);
        // Nearest, with halves away from zero.
        let half = if num < 0 { -den } else { den };
        ((2 * num + half) / (2 * den)) as i64
    };
    let count = slot(end).max(0) as usize;
    let mut out = Vec::with_capacity(count);
    let mut frame = 0;
    for n in 0..count as i64 {
        while frame + 1 < pts.len() && slot(pts[frame + 1]) <= n {
            frame += 1;
        }
        out.push(frame);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_a_regular_timeline_unchanged() {
        let pts: Vec<_> = (0..90).map(|i| i * 1001).collect();
        let out = resample(&pts, 90 * 1001, 30_000, 0.0, (30_000, 1001));
        assert_eq!(out, (0..90).collect::<Vec<_>>());
    }

    #[test]
    fn fills_gaps_drops_extras_and_pads_a_late_start() {
        assert_eq!(
            resample(&[0, 10, 40], 50, 100, 0.0, (10, 1)),
            [0, 1, 1, 1, 2]
        );
        assert_eq!(resample(&[0, 3, 10], 20, 100, 0.0, (10, 1)), [1, 2]);
        assert_eq!(resample(&[20, 30], 40, 100, 0.0, (10, 1)), [0, 0, 0, 1]);
        assert_eq!(resample(&[20, 30], 40, 100, 0.2, (10, 1)), [0, 1]);
    }
}
