use rayon::prelude::*;

use crate::motion::Motion;

pub fn yuv420(src: &[u8], dst: &mut [u8], width: usize, height: usize, sample: Motion) {
    if sample == Motion::IDENTITY {
        dst.copy_from_slice(src);
        return;
    }
    let area = width * height;
    plane(&src[..area], &mut dst[..area], width, height, sample, 16);
    let chroma = Motion {
        tx: sample.tx / 2.0,
        ty: sample.ty / 2.0,
        ..sample
    };
    for (input, output) in src[area..]
        .chunks_exact(area / 4)
        .zip(dst[area..].chunks_exact_mut(area / 4))
    {
        plane(input, output, width / 2, height / 2, chroma, 128);
    }
}

fn plane(src: &[u8], dst: &mut [u8], width: usize, height: usize, m: Motion, fill: u8) {
    let (cx, cy) = ((width - 1) as f64 / 2.0, (height - 1) as f64 / 2.0);
    dst.par_chunks_mut(width).enumerate().for_each(|(y, row)| {
        let (u, v) = m.apply(-cx, y as f64 - cy);
        let (mut u, mut v) = (u + cx, v + cy);
        for pixel in row {
            *pixel = if u < -0.5 || v < -0.5 || u >= width as f64 - 0.5 || v >= height as f64 - 0.5
            {
                fill
            } else {
                // Saturating casts extend the nearest sample to the half-pixel edge.
                let (fx, fy) = ((u * 256.0) as usize, (v * 256.0) as usize);
                let (x0, y0) = (fx >> 8, fy >> 8);
                let (x1, y1) = ((x0 + 1).min(width - 1), (y0 + 1).min(height - 1));
                let (wx, wy) = ((fx & 255) as u32, (fy & 255) as u32);
                let horizontal = |y: usize| {
                    u32::from(src[y * width + x0]) * (256 - wx)
                        + u32::from(src[y * width + x1]) * wx
                };
                ((horizontal(y0) * (256 - wy) + horizontal(y1) * wy + 32768) >> 16) as u8
            };
            u += m.a;
            v += m.b;
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inverse_samples_luma_and_subsampled_chroma_with_black_edges() {
        let src = [20, 40, 60, 80, 30, 50, 70, 90, 100, 110, 120, 130];
        let mut dst = [0; 12];
        yuv420(
            &src,
            &mut dst,
            4,
            2,
            Motion {
                tx: 2.0,
                ..Motion::IDENTITY
            },
        );
        assert_eq!(dst, [60, 80, 16, 16, 70, 90, 16, 16, 110, 128, 130, 128]);
        yuv420(
            &src,
            &mut dst,
            4,
            2,
            Motion {
                tx: 0.5,
                ..Motion::IDENTITY
            },
        );
        assert_eq!(dst[0], 30);
        assert_eq!(dst[8], 103);
    }
}
