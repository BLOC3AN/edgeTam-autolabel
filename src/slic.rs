use std::time::Instant;

use tracing::debug;

use crate::error::{EdgeTamError, Result};

/// Configuration for SLIC superpixel segmentation (5D LabXY k-means).
#[derive(Debug, Clone)]
pub struct SlicParams {
    pub num_superpixels: usize,
    pub compactness: f32,
    pub iterations: usize,
}

impl Default for SlicParams {
    fn default() -> Self {
        Self {
            num_superpixels: 800,
            compactness: 20.0,
            iterations: 10,
        }
    }
}

/// Output of SLIC superpixel segmentation.
#[derive(Debug, Clone)]
pub struct SlicResult {
    pub width: u32,
    pub height: u32,
    pub num_superpixels: usize,
    pub labels: Vec<i32>,
    pub boundary_mask: Vec<u8>, // 255 on superpixel boundaries, 0 elsewhere
}

#[derive(Debug, Clone, Copy)]
struct Center {
    l: f32,
    a: f32,
    b: f32,
    x: f32,
    y: f32,
}

/// Pure Rust SLIC superpixel segmenter ported from `examples/edgetam_label.cpp`.
pub struct SlicSegmenter;

impl SlicSegmenter {
    /// Convert sRGB `[0..255]` to CIE Lab.
    pub fn rgb_to_lab(r: u8, g: u8, b: u8) -> (f32, f32, f32) {
        let lin = |c: u8| -> f32 {
            let v = c as f32 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        };
        let rr = lin(r);
        let gg = lin(g);
        let bb = lin(b);

        let x = (rr * 0.4124 + gg * 0.3576 + bb * 0.1805) / 0.95047;
        let y = rr * 0.2126 + gg * 0.7152 + bb * 0.0722;
        let z = (rr * 0.0193 + gg * 0.1192 + bb * 0.9505) / 1.08883;

        let ff = |t: f32| -> f32 {
            if t > 0.008856 {
                t.cbrt()
            } else {
                7.787 * t + 16.0 / 116.0
            }
        };
        let fx = ff(x);
        let fy = ff(y);
        let fz = ff(z);

        (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
    }

    /// Segment an RGB8 buffer (`width * height * 3` bytes) into superpixels.
    pub fn segment_rgb(
        width: u32,
        height: u32,
        rgb: &[u8],
        params: &SlicParams,
    ) -> Result<SlicResult> {
        let w = width as usize;
        let h = height as usize;
        let n = w * h;
        if w == 0 || h == 0 || rgb.len() != n * 3 {
            return Err(EdgeTamError::InvalidState(format!(
                "invalid RGB buffer for {}x{}: len={}",
                w,
                h,
                rgb.len()
            )));
        }
        if params.num_superpixels == 0 {
            return Err(EdgeTamError::Config(
                "num_superpixels must be greater than 0".into(),
            ));
        }

        let t0 = Instant::now();
        let mut lab = vec![0.0f32; n * 3];
        for i in 0..n {
            let (l, a, b) = Self::rgb_to_lab(rgb[3 * i], rgb[3 * i + 1], rgb[3 * i + 2]);
            lab[3 * i] = l;
            lab[3 * i + 1] = a;
            lab[3 * i + 2] = b;
        }

        let s = (n as f32 / params.num_superpixels as f32).sqrt().max(1.0);
        let gx = ((w as f32 / s) as usize).max(1);
        let gy = ((h as f32 / s) as usize).max(1);

        let mut centers = Vec::with_capacity(gx * gy);
        for j in 0..gy {
            for i in 0..gx {
                let cx = (((i as f32 + 0.5) * w as f32 / gx as f32) as usize).min(w - 1);
                let cy = (((j as f32 + 0.5) * h as f32 / gy as f32) as usize).min(h - 1);
                let id = cy * w + cx;
                centers.push(Center {
                    l: lab[3 * id],
                    a: lab[3 * id + 1],
                    b: lab[3 * id + 2],
                    x: cx as f32,
                    y: cy as f32,
                });
            }
        }

        let k_count = centers.len();
        let mut labels = vec![-1i32; n];
        let mut dist = vec![f32::MAX; n];
        let mut sum = vec![0.0f32; 5 * k_count];
        let mut cnt = vec![0usize; k_count];

        let inv2s = 2.0 * s;
        let m2s2 = (params.compactness * params.compactness) / (s * s);

        for _ in 0..params.iterations {
            dist.fill(f32::MAX);
            for (k, c) in centers.iter().enumerate() {
                let x0 = ((c.x - inv2s).floor().max(0.0)) as usize;
                let x1 = ((c.x + inv2s).floor() as usize).min(w - 1);
                let y0 = ((c.y - inv2s).floor().max(0.0)) as usize;
                let y1 = ((c.y + inv2s).floor() as usize).min(h - 1);

                for y in y0..=y1 {
                    for x in x0..=x1 {
                        let id = y * w + x;
                        let dl = lab[3 * id] - c.l;
                        let da = lab[3 * id + 1] - c.a;
                        let db = lab[3 * id + 2] - c.b;
                        let dx = x as f32 - c.x;
                        let dy = y as f32 - c.y;
                        let dd = dl * dl + da * da + db * db + m2s2 * (dx * dx + dy * dy);
                        if dd < dist[id] {
                            dist[id] = dd;
                            labels[id] = k as i32;
                        }
                    }
                }
            }

            sum.fill(0.0);
            cnt.fill(0);
            for (id, &k) in labels.iter().enumerate() {
                if k < 0 {
                    continue;
                }
                let ku = k as usize;
                sum[5 * ku] += lab[3 * id];
                sum[5 * ku + 1] += lab[3 * id + 1];
                sum[5 * ku + 2] += lab[3 * id + 2];
                sum[5 * ku + 3] += (id % w) as f32;
                sum[5 * ku + 4] += (id / w) as f32;
                cnt[ku] += 1;
            }

            for (k, c) in centers.iter_mut().enumerate() {
                let c_n = cnt[k];
                if c_n == 0 {
                    continue;
                }
                let inv = 1.0 / c_n as f32;
                c.l = sum[5 * k] * inv;
                c.a = sum[5 * k + 1] * inv;
                c.b = sum[5 * k + 2] * inv;
                c.x = sum[5 * k + 3] * inv;
                c.y = sum[5 * k + 4] * inv;
            }
        }

        let mut boundary_mask = vec![0u8; n];
        for y in 0..h {
            for x in 0..w {
                let id = y * w + x;
                let edge = (x + 1 < w && labels[id] != labels[id + 1])
                    || (y + 1 < h && labels[id] != labels[id + w]);
                if edge {
                    boundary_mask[id] = 255;
                }
            }
        }

        let max_label = labels.iter().copied().max().unwrap_or(-1);
        let num_superpixels = if max_label >= 0 {
            (max_label + 1) as usize
        } else {
            0
        };

        debug!(
            width,
            height,
            num_superpixels,
            ms = t0.elapsed().as_secs_f64() * 1000.0,
            "SLIC segmentation finished"
        );

        Ok(SlicResult {
            width,
            height,
            num_superpixels,
            labels,
            boundary_mask,
        })
    }

    /// Decode image bytes (PNG/JPEG/etc.) and run SLIC superpixel segmentation.
    pub fn segment_image_bytes(bytes: &[u8], params: &SlicParams) -> Result<SlicResult> {
        let img = image::load_from_memory(bytes)?.to_rgb8();
        Self::segment_rgb(img.width(), img.height(), img.as_raw(), params)
    }
}
