use crate::Mode;

/// A similarity transform in centered pixel coordinates:
/// (x', y') = (a*x - b*y + tx, b*x + a*y + ty).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Motion {
    pub a: f64,
    pub b: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Motion {
    pub const IDENTITY: Self = Self {
        a: 1.0,
        b: 0.0,
        tx: 0.0,
        ty: 0.0,
    };

    pub fn apply(self, x: f64, y: f64) -> (f64, f64) {
        (
            self.a * x - self.b * y + self.tx,
            self.b * x + self.a * y + self.ty,
        )
    }

    /// self after rhs, for column-vector composition.
    pub fn compose(self, rhs: Self) -> Self {
        let (tx, ty) = self.apply(rhs.tx, rhs.ty);
        Self {
            a: self.a * rhs.a - self.b * rhs.b,
            b: self.b * rhs.a + self.a * rhs.b,
            tx,
            ty,
        }
    }

    pub fn inverse(self) -> Self {
        let norm = self.a * self.a + self.b * self.b;
        let a = self.a / norm;
        let b = -self.b / norm;
        Self {
            a,
            b,
            tx: -a * self.tx + b * self.ty,
            ty: -b * self.tx - a * self.ty,
        }
    }

    pub fn fraction(self, amount: f64) -> Self {
        let angle = self.b.atan2(self.a) * amount;
        let scale = self.a.hypot(self.b).powf(amount);
        Self {
            a: scale * angle.cos(),
            b: scale * angle.sin(),
            tx: amount * self.tx,
            ty: amount * self.ty,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Track {
    pub x: f64,
    pub y: f64,
    pub u: f64,
    pub v: f64,
}

impl Track {
    fn error(self, model: Motion) -> f64 {
        let (u, v) = model.apply(self.x, self.y);
        (u - self.u).powi(2) + (v - self.v).powi(2)
    }
}

fn fit(tracks: &[Track], mode: Mode) -> Option<Motion> {
    let n = tracks.len() as f64;
    let (mut x, mut y, mut u, mut v) = (0.0, 0.0, 0.0, 0.0);
    for p in tracks {
        x += p.x;
        y += p.y;
        u += p.u;
        v += p.v;
    }
    let (x, y, u, v) = (x / n, y / n, u / n, v / n);
    let (a, b) = match mode {
        Mode::Translation => (1.0, 0.0),
        Mode::Similarity => {
            let (mut dot, mut cross, mut norm) = (0.0, 0.0, 0.0);
            for p in tracks {
                let (dx, dy) = (p.x - x, p.y - y);
                let (du, dv) = (p.u - u, p.v - v);
                dot += dx * du + dy * dv;
                cross += dx * dv - dy * du;
                norm += dx * dx + dy * dy;
            }
            if norm < 25.0 * n {
                return None;
            }
            (dot / norm, cross / norm)
        }
    };
    if !(0.90..=1.10).contains(&a.hypot(b)) || b.atan2(a).abs() > 0.18 {
        return None;
    }
    Some(Motion {
        a,
        b,
        tx: u - a * x + b * y,
        ty: v - b * x - a * y,
    })
}

/// Deterministic consensus sampling, then least-squares refitting on inliers.
/// A cut or weak agreement is a missing step, not a measured zero displacement.
pub fn estimate(tracks: &[Track], attempted: usize, mode: Mode) -> Option<Motion> {
    const LIMIT: f64 = 2.0 * 2.0;
    let min_support = 5
        .max(attempted.div_ceil(6))
        .max((tracks.len() * 2).div_ceil(5));
    if tracks.len() < min_support {
        return None;
    }

    let mut best = None;
    let mut best_cost = f64::INFINITY;
    let mut score = |model: Motion| {
        let cost: f64 = tracks.iter().map(|p| p.error(model).min(LIMIT)).sum();
        if cost < best_cost {
            best = Some(model);
            best_cost = cost;
        }
    };
    let stride = tracks.len().div_ceil(32);
    for (i, &p) in tracks.iter().enumerate().step_by(stride) {
        score(Motion {
            tx: p.u - p.x,
            ty: p.v - p.y,
            ..Motion::IDENTITY
        });
        if mode == Mode::Similarity {
            for &q in tracks.iter().skip(i + 1).step_by(stride) {
                if let Some(candidate) = fit(&[p, q], mode) {
                    score(candidate);
                }
            }
        }
    }

    let mut model = best?;
    for _ in 0..2 {
        let inliers: Vec<_> = tracks
            .iter()
            .copied()
            .filter(|p| p.error(model) <= LIMIT)
            .collect();
        if inliers.len() < min_support {
            return None;
        }
        model = fit(&inliers, mode)?;
    }
    Some(model)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotation_scale_and_translation_invert_together() {
        let m = Motion {
            a: 1.03,
            b: -0.07,
            tx: -24.0,
            ty: 6.7,
        };
        let p = m.inverse().compose(m).apply(140.0, -98.0);
        assert!((p.0 - 140.0).hypot(p.1 + 98.0) < 1e-9);
    }

    #[test]
    fn rejects_independently_moving_foreground() {
        let m = Motion {
            a: 0.99,
            b: 0.035,
            tx: 5.0,
            ty: -2.0,
        };
        let tracks: Vec<_> = (0..30)
            .map(|i| {
                let (x, y) = (40.0 * (i % 6) as f64, 40.0 * (i / 6) as f64);
                let (u, v) = if i % 3 == 0 {
                    (x - 12.0, y + 20.0)
                } else {
                    m.apply(x, y)
                };
                Track { x, y, u, v }
            })
            .collect();
        let found = estimate(&tracks, 30, Mode::Similarity).unwrap();
        assert!((found.tx - m.tx).hypot(found.ty - m.ty) < 1e-9);
        assert!((found.a - m.a).hypot(found.b - m.b) < 1e-9);
        assert!(estimate(&tracks, 300, Mode::Similarity).is_none());
    }
}
