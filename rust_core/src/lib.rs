//! obsidian_image_rs — High-performance 32-bit float Rayon-parallel Rust pixel engine
//! for ComfyUI-ObsidianImage.
//!
//! Accelerates:
//! 1. Strictly inward Euclidean distance-transform feather (zero outward bleed; mask==0 bit-exact)
//! 2. Outer-ring-only CIE-Lab color & luminance palette transfer (zero background color drift)
//! 3. Multi-band 32-bit float Burt-Adelson Laplacian pyramid seamless blend
//! 4. Outer-ring calibrated multi-channel sensor/film grain synthesis
//! 5. 32-bit float Frequency Separation (low-freq lighting vs high-freq pores/texture)
//! 6. 32-bit float VFX 3D/Look-Dev Cavity AO + Dual-Lobe Specular Curvature + SSS warmth

use numpy::{IntoPyArray, PyArray2, PyArray3, PyReadonlyArray2, PyReadonlyArray3, PyUntypedArrayMethods};
use pyo3::prelude::*;
use rayon::prelude::*;

#[inline]
fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

#[inline]
fn linear_to_srgb(c: f32) -> f32 {
    let x = c.max(0.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

#[inline]
fn lab_f(t: f32) -> f32 {
    if t > 0.008856452 {
        t.cbrt()
    } else {
        7.787037 * t + 16.0 / 116.0
    }
}

#[inline]
fn lab_f_inv(t: f32) -> f32 {
    let t3 = t * t * t;
    if t3 > 0.008856452 {
        t3
    } else {
        (t - 16.0 / 116.0) / 7.787037
    }
}

#[inline]
fn rgb_to_lab(r: f32, g: f32, b: f32) -> (f32, f32, f32) {
    let rl = srgb_to_linear(r.clamp(0.0, 1.0));
    let gl = srgb_to_linear(g.clamp(0.0, 1.0));
    let bl = srgb_to_linear(b.clamp(0.0, 1.0));
    // sRGB D65 -> XYZ
    let x = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    let y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    let z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
    let fx = lab_f(x);
    let fy = lab_f(y);
    let fz = lab_f(z);
    (116.0 * fy - 16.0, 500.0 * (fx - fy), 200.0 * (fy - fz))
}

#[inline]
fn lab_to_rgb(l: f32, a: f32, b: f32) -> (f32, f32, f32) {
    let fy = (l + 16.0) / 116.0;
    let fx = fy + a / 500.0;
    let fz = fy - b / 200.0;
    let x = 0.95047 * lab_f_inv(fx);
    let y = lab_f_inv(fy);
    let z = 1.08883 * lab_f_inv(fz);
    let rl = 3.2404542 * x - 1.5371385 * y - 0.4985314 * z;
    let gl = -0.9692660 * x + 1.8760108 * y + 0.0415560 * z;
    let bl = 0.0556434 * x - 0.2040259 * y + 1.0572252 * z;
    (
        linear_to_srgb(rl).clamp(0.0, 1.0),
        linear_to_srgb(gl).clamp(0.0, 1.0),
        linear_to_srgb(bl).clamp(0.0, 1.0),
    )
}

/// Fast separable 1D Gaussian blur for [H * W * C] f32 buffers (parallel across rows/cols).
fn gaussian_blur_hwc(src: &[f32], h: usize, w: usize, c: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.25 || h < 2 || w < 2 {
        return src.to_vec();
    }
    let radius = (sigma * 2.5).ceil() as usize;
    let ksize = 2 * radius + 1;
    let mut kernel = vec![0.0f32; ksize];
    let inv2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut ksum = 0.0f32;
    for i in 0..ksize {
        let d = (i as isize - radius as isize) as f32;
        let v = (-d * d * inv2s2).exp();
        kernel[i] = v;
        ksum += v;
    }
    for v in &mut kernel {
        *v /= ksum;
    }

    // Horizontal pass
    let mut tmp = vec![0.0f32; h * w * c];
    tmp.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        let row_off = y * w * c;
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (ki, &kv) in kernel.iter().enumerate() {
                let sx = (x as isize + ki as isize - radius as isize)
                    .clamp(0, (w - 1) as isize) as usize;
                let idx = row_off + sx * c;
                for ch in 0..c {
                    acc[ch] += src[idx + ch] * kv;
                }
            }
            let out_idx = x * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });

    // Vertical pass
    let mut out = vec![0.0f32; h * w * c];
    out.par_chunks_mut(w * c).enumerate().for_each(|(y, row)| {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for (ki, &kv) in kernel.iter().enumerate() {
                let sy = (y as isize + ki as isize - radius as isize)
                    .clamp(0, (h - 1) as isize) as usize;
                let idx = (sy * w + x) * c;
                for ch in 0..c {
                    acc[ch] += tmp[idx + ch] * kv;
                }
            }
            let out_idx = x * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });
    out
}

/// Exact 2D Euclidean Distance Transform (Felzenszwalb & Huttenlocher O(H*W)) for binary mask.
fn edt_2d(binary_inside: &[bool], h: usize, w: usize) -> Vec<f32> {
    let inf = 1e12f32;
    let mut d = vec![0.0f32; h * w];
    for i in 0..(h * w) {
        d[i] = if binary_inside[i] { inf } else { 0.0 };
    }

    // 1D squared EDT helper
    let edt_1d = |f: &[f32], out: &mut [f32]| {
        let n = f.len();
        let mut v = vec![0usize; n];
        let mut z = vec![0.0f32; n + 1];
        let mut k = 0usize;
        v[0] = 0;
        z[0] = -inf;
        z[1] = inf;
        for q in 1..n {
            let mut s;
            loop {
                let r = v[k];
                let num = (f[q] + (q * q) as f32) - (f[r] + (r * r) as f32);
                let den = (2 * (q as isize - r as isize)) as f32;
                s = num / den;
                if s <= z[k] {
                    if k == 0 {
                        break;
                    }
                    k -= 1;
                } else {
                    break;
                }
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = inf;
        }
        let mut k2 = 0usize;
        for q in 0..n {
            while z[k2 + 1] < q as f32 {
                k2 += 1;
            }
            let diff = q as f32 - v[k2] as f32;
            out[q] = diff * diff + f[v[k2]];
        }
    };

    // Vertical pass per column (parallel across columns via transpose or chunking)
    let mut col_out = vec![0.0f32; h * w];
    let cols: Vec<Vec<f32>> = (0..w)
        .into_par_iter()
        .map(|x| {
            let mut f = vec![0.0f32; h];
            let mut o = vec![0.0f32; h];
            for y in 0..h {
                f[y] = d[y * w + x];
            }
            edt_1d(&f, &mut o);
            o
        })
        .collect();
    for x in 0..w {
        for y in 0..h {
            col_out[y * w + x] = cols[x][y];
        }
    }

    // Horizontal pass per row (parallel across rows)
    let mut final_d = vec![0.0f32; h * w];
    final_d.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        let mut o = vec![0.0f32; w];
        edt_1d(&col_out[y * w..(y + 1) * w], &mut o);
        for x in 0..w {
            row[x] = o[x].max(0.0).sqrt();
        }
    });
    final_d
}

/// 5-tap Burt-Adelson binomial downsample [1, 4, 6, 4, 1] / 16.
fn pyr_down(src: &[f32], h: usize, w: usize, c: usize) -> (Vec<f32>, usize, usize) {
    let nh = (h + 1) / 2;
    let nw = (w + 1) / 2;
    let k = [0.0625f32, 0.25, 0.375, 0.25, 0.0625];

    let mut tmp = vec![0.0f32; h * nw * c];
    tmp.par_chunks_mut(nw * c).enumerate().for_each(|(y, row)| {
        let roff = y * w * c;
        for nx in 0..nw {
            let cx = (nx * 2) as isize;
            let mut acc = [0.0f32; 4];
            for (ki, &kv) in k.iter().enumerate() {
                let sx = (cx + ki as isize - 2).clamp(0, (w - 1) as isize) as usize;
                let idx = roff + sx * c;
                for ch in 0..c {
                    acc[ch] += src[idx + ch] * kv;
                }
            }
            let out_idx = nx * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });

    let mut out = vec![0.0f32; nh * nw * c];
    out.par_chunks_mut(nw * c).enumerate().for_each(|(ny, row)| {
        let cy = (ny * 2) as isize;
        for nx in 0..nw {
            let mut acc = [0.0f32; 4];
            for (ki, &kv) in k.iter().enumerate() {
                let sy = (cy + ki as isize - 2).clamp(0, (h - 1) as isize) as usize;
                let idx = (sy * nw + nx) * c;
                for ch in 0..c {
                    acc[ch] += tmp[idx + ch] * kv;
                }
            }
            let out_idx = nx * c;
            for ch in 0..c {
                row[out_idx + ch] = acc[ch];
            }
        }
    });
    (out, nh, nw)
}

/// Bilinear + smoothing upsample matching exact target (th, tw).
fn pyr_up(src: &[f32], sh: usize, sw: usize, th: usize, tw: usize, c: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; th * tw * c];
    let sy_scale = sh as f32 / th as f32;
    let sx_scale = sw as f32 / tw as f32;
    out.par_chunks_mut(tw * c).enumerate().for_each(|(y, row)| {
        let fy = (y as f32 + 0.5) * sy_scale - 0.5;
        let y0 = (fy.floor() as isize).clamp(0, (sh - 1) as isize) as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let wy = (fy - y0 as f32).clamp(0.0, 1.0);
        for x in 0..tw {
            let fx = (x as f32 + 0.5) * sx_scale - 0.5;
            let x0 = (fx.floor() as isize).clamp(0, (sw - 1) as isize) as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let wx = (fx - x0 as f32).clamp(0.0, 1.0);
            let i00 = (y0 * sw + x0) * c;
            let i01 = (y0 * sw + x1) * c;
            let i10 = (y1 * sw + x0) * c;
            let i11 = (y1 * sw + x1) * c;
            let oi = x * c;
            for ch in 0..c {
                let top = src[i00 + ch] * (1.0 - wx) + src[i01 + ch] * wx;
                let bot = src[i10 + ch] * (1.0 - wx) + src[i11 + ch] * wx;
                row[oi + ch] = top * (1.0 - wy) + bot * wy;
            }
        }
    });
    gaussian_blur_hwc(&out, th, tw, c, 0.75)
}

/// Deterministic fast hash-based normal noise (Box-Muller) for parallel cinema sensor grain.
#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_normal(seed: u64, idx: u64) -> f32 {
    let h1 = splitmix64(seed ^ idx.wrapping_mul(0x517cc1b727220a95));
    let h2 = splitmix64(h1);
    let u1 = (((h1 >> 11) as f64) * (1.0 / 9007199254740992.0)).clamp(1e-7, 1.0 - 1e-7);
    let u2 = ((h2 >> 11) as f64) * (1.0 / 9007199254740992.0);
    ((-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()) as f32
}

/// Zero-Border-Bleed Seamless Palette + Laplacian Pyramid + Auto-Ring Grain Blend (32-bit Float Rust).
///
/// Guarantees:
/// 1. Outer-ring-only CIE-Lab color & luminance palette transfer (never polluted by background).
/// 2. Strictly inward Euclidean distance-transform feather (zero outward bleed).
/// 3. Multi-band Laplacian pyramid blend (low-freq lighting from plate, high-freq detail from gen).
/// 4. Auto outer-ring calibrated cinema sensor grain injection.
/// 5. Hard-lock: every pixel where mask <= 0.5 stays 100% bit-identical to orig_img!
#[pyfunction]
#[pyo3(signature = (orig_img, gen_img, mask, ring_px=24, inward_feather_px=16, pyramid_levels=6, color_match_strength=0.85, grain_strength=0.85, seed=1009))]
fn seamless_palette_blend_rs<'py>(
    py: Python<'py>,
    orig_img: PyReadonlyArray3<'py, f32>,
    gen_img: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    ring_px: usize,
    inward_feather_px: usize,
    pyramid_levels: usize,
    color_match_strength: f32,
    grain_strength: f32,
    seed: u64,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let orig_shape = orig_img.shape();
    let h = orig_shape[0];
    let w = orig_shape[1];
    let orig_slice = orig_img.as_slice()?;
    let gen_slice = gen_img.as_slice()?;
    let mask_slice = mask.as_slice()?;

    let out_vec = py.allow_threads(|| {
        let n = h * w;
        let inner: Vec<bool> = mask_slice.iter().map(|&v| v > 0.5).collect();
        let outside: Vec<bool> = inner.iter().map(|&b| !b).collect();

        // 1. Exact Euclidean distances: inward (inside mask) and outward (for outer ring!)
        let dist_in = edt_2d(&inner, h, w);
        let dist_out = edt_2d(&outside, h, w);

        let r_f = (ring_px.max(2)) as f32;
        let outer_ring: Vec<bool> = (0..n)
            .map(|i| !inner[i] && dist_out[i] <= r_f && dist_out[i] >= 1.0)
            .collect();

        // Strictly inward soft mask (0 outside inner, ramps smoothly 0->1 inward over inward_feather_px)
        let feath = (inward_feather_px.max(1)) as f32;
        let soft_mask: Vec<f32> = (0..n)
            .map(|i| {
                if inner[i] {
                    let t = (dist_in[i] / feath).clamp(0.0, 1.0);
                    // Smooth Hermite S-curve for invisible lighting transition
                    t * t * (3.0 - 2.0 * t)
                } else {
                    0.0
                }
            })
            .collect();

        // 2. Outer-Ring-ONLY CIE-Lab Color & Luminance Transfer (32-bit float parallel)
        let mut gen_matched = gen_slice.to_vec();
        if color_match_strength > 1e-4 {
            let orig_lab: Vec<[f32; 3]> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (l, a, b) = rgb_to_lab(orig_slice[i * 3], orig_slice[i * 3 + 1], orig_slice[i * 3 + 2]);
                    [l, a, b]
                })
                .collect();
            let gen_lab: Vec<[f32; 3]> = (0..n)
                .into_par_iter()
                .map(|i| {
                    let (l, a, b) = rgb_to_lab(gen_slice[i * 3], gen_slice[i * 3 + 1], gen_slice[i * 3 + 2]);
                    [l, a, b]
                })
                .collect();

            let mut t_sum = [0.0f64; 3];
            let mut t_sq = [0.0f64; 3];
            let mut t_cnt = 0u64;
            let mut s_sum = [0.0f64; 3];
            let mut s_sq = [0.0f64; 3];
            let mut s_cnt = 0u64;

            for i in 0..n {
                if outer_ring[i] {
                    t_cnt += 1;
                    for c in 0..3 {
                        let v = orig_lab[i][c] as f64;
                        t_sum[c] += v;
                        t_sq[c] += v * v;
                    }
                } else if inner[i] {
                    s_cnt += 1;
                    for c in 0..3 {
                        let v = gen_lab[i][c] as f64;
                        s_sum[c] += v;
                        s_sq[c] += v * v;
                    }
                }
            }

            if t_cnt >= 32 && s_cnt >= 32 {
                let mut t_mean = [0.0f32; 3];
                let mut t_std = [1.0f32; 3];
                let mut s_mean = [0.0f32; 3];
                let mut s_std = [1.0f32; 3];
                for c in 0..3 {
                    let tm = t_sum[c] / t_cnt as f64;
                    let tv = (t_sq[c] / t_cnt as f64 - tm * tm).max(1e-6);
                    let sm = s_sum[c] / s_cnt as f64;
                    let sv = (s_sq[c] / s_cnt as f64 - sm * sm).max(1e-6);
                    t_mean[c] = tm as f32;
                    t_std[c] = tv.sqrt() as f32;
                    s_mean[c] = sm as f32;
                    s_std[c] = sv.sqrt() as f32;
                }

                let cstr = color_match_strength.clamp(0.0, 1.0);
                gen_matched.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                    let gl = gen_lab[i];
                    let mut ml = [0.0f32; 3];
                    for c in 0..3 {
                        let ratio = (t_std[c] / (s_std[c] + 1e-4)).clamp(0.65, 1.45);
                        let tr = (gl[c] - s_mean[c]) * ratio + t_mean[c];
                        ml[c] = gl[c] * (1.0 - cstr) + tr * cstr;
                    }
                    let (r, g, b) = lab_to_rgb(ml[0].clamp(0.0, 100.0), ml[1], ml[2]);
                    px[0] = r;
                    px[1] = g;
                    px[2] = b;
                });
            }
        }

        // 3. Auto outer-ring sensor grain extraction & synthesis inside edited area
        if grain_strength > 1e-4 {
            let orig_blur = gaussian_blur_hwc(orig_slice, h, w, 3, 1.3);
            let mut g_sq = [0.0f64; 3];
            let mut g_cnt = 0u64;
            for i in 0..n {
                if outer_ring[i] {
                    g_cnt += 1;
                    for c in 0..3 {
                        let d = (orig_slice[i * 3 + c] - orig_blur[i * 3 + c]) as f64;
                        g_sq[c] += d * d;
                    }
                }
            }
            if g_cnt >= 32 {
                let mut sig = [0.0f32; 3];
                for c in 0..3 {
                    sig[c] = ((g_sq[c] / g_cnt as f64).sqrt() as f32 * grain_strength).clamp(0.0, 0.08);
                }
                // Generate fine + slightly coarser correlated film grain (70% pixel + 30% blurred)
                let mut raw_noise = vec![0.0f32; n * 3];
                raw_noise.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                    let lum = 0.2126 * gen_matched[i * 3] + 0.7152 * gen_matched[i * 3 + 1] + 0.0722 * gen_matched[i * 3 + 2];
                    // Film/sensor grain peaks in midtones, softer in pure blacks/highlights
                    let tone_w = (1.0 - (2.0 * lum - 1.0).powi(2) * 0.45).clamp(0.35, 1.0);
                    let shared = hash_normal(seed, i as u64);
                    for c in 0..3 {
                        let ind = hash_normal(seed.wrapping_add((c as u64 + 1) * 9973), i as u64);
                        px[c] = (0.65 * shared + 0.35 * ind) * sig[c] * tone_w;
                    }
                });
                let soft_noise = gaussian_blur_hwc(&raw_noise, h, w, 3, 0.8);
                gen_matched.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
                    let sm = soft_mask[i];
                    if sm > 0.001 {
                        for c in 0..3 {
                            let gn = 0.65 * raw_noise[i * 3 + c] + 0.35 * soft_noise[i * 3 + c];
                            px[c] = (px[c] + gn * sm).clamp(0.0, 1.0);
                        }
                    }
                });
            }
        }

        // 4. Multi-Band Laplacian Pyramid Blend (32-bit float)
        let max_lv = ((h.min(w) as f32).log2().floor() as usize).saturating_sub(2).max(1);
        let levels = pyramid_levels.clamp(1, max_lv.min(8));

        let mut gp_o: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(levels + 1);
        let mut gp_g: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(levels + 1);
        let mut gp_m: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(levels + 1);

        gp_o.push((orig_slice.to_vec(), h, w));
        gp_g.push((gen_matched, h, w));
        gp_m.push((soft_mask, h, w));

        for _ in 0..levels {
            let (po, ph, pw) = gp_o.last().unwrap();
            gp_o.push(pyr_down(po, *ph, *pw, 3));
            let (pg, gh, gw) = gp_g.last().unwrap();
            gp_g.push(pyr_down(pg, *gh, *gw, 3));
            let (pm, mh, mw) = gp_m.last().unwrap();
            gp_m.push(pyr_down(pm, *mh, *mw, 1));
        }

        // Blend coarsest residual first
        let (co, ch, cw) = &gp_o[levels];
        let (cg, _, _) = &gp_g[levels];
        let (cm, _, _) = &gp_m[levels];
        let mut cur: Vec<f32> = (0..(ch * cw * 3))
            .into_par_iter()
            .map(|idx| {
                let m = cm[idx / 3];
                cg[idx] * m + co[idx] * (1.0 - m)
            })
            .collect();
        let mut cur_h = *ch;
        let mut cur_w = *cw;

        for lv in (0..levels).rev() {
            let (po, th, tw) = &gp_o[lv];
            let (pg, _, _) = &gp_g[lv];
            let (pm, _, _) = &gp_m[lv];
            let (po_dn, dh, dw) = &gp_o[lv + 1];
            let (pg_dn, _, _) = &gp_g[lv + 1];

            let up_o = pyr_up(po_dn, *dh, *dw, *th, *tw, 3);
            let up_g = pyr_up(pg_dn, *dh, *dw, *th, *tw, 3);
            let up_cur = pyr_up(&cur, cur_h, cur_w, *th, *tw, 3);

            cur = (0..(th * tw * 3))
                .into_par_iter()
                .map(|idx| {
                    let m = pm[idx / 3];
                    let lo = po[idx] - up_o[idx];
                    let lg = pg[idx] - up_g[idx];
                    up_cur[idx] + lg * m + lo * (1.0 - m)
                })
                .collect();
            cur_h = *th;
            cur_w = *tw;
        }

        // 5. Hard-lock every pixel outside inner mask to BIT-EXACT orig_img!
        cur.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            if !inner[i] {
                px[0] = orig_slice[i * 3];
                px[1] = orig_slice[i * 3 + 1];
                px[2] = orig_slice[i * 3 + 2];
            } else {
                px[0] = px[0].clamp(0.0, 1.0);
                px[1] = px[1].clamp(0.0, 1.0);
                px[2] = px[2].clamp(0.0, 1.0);
            }
        });
        cur
    });

    let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), out_vec)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// Strictly inward Euclidean distance-transform feather mask in parallel Rust.
#[pyfunction]
fn inward_feather_mask_rs<'py>(
    py: Python<'py>,
    mask: PyReadonlyArray2<'py, f32>,
    inward_feather_px: usize,
) -> PyResult<Bound<'py, PyArray2<f32>>> {
    let sh = mask.shape();
    let h = sh[0];
    let w = sh[1];
    let ms = mask.as_slice()?;
    let out = py.allow_threads(|| {
        let inner: Vec<bool> = ms.iter().map(|&v| v > 0.5).collect();
        let d = edt_2d(&inner, h, w);
        let f = (inward_feather_px.max(1)) as f32;
        d.into_par_iter()
            .zip(inner.into_par_iter())
            .map(|(dist, inside)| {
                if inside {
                    let t = (dist / f).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    0.0
                }
            })
            .collect::<Vec<f32>>()
    });
    let arr = numpy::ndarray::Array2::from_shape_vec((h, w), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

/// 32-bit float Frequency Separation in parallel Rust -> returns (low_freq, high_freq_centered_0.5).
#[pyfunction]
fn frequency_separation_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    sigma: f32,
) -> PyResult<(Bound<'py, PyArray3<f32>>, Bound<'py, PyArray3<f32>>)> {
    let sh = img.shape();
    let h = sh[0];
    let w = sh[1];
    let src = img.as_slice()?;
    let (low, high) = py.allow_threads(|| {
        let lo = gaussian_blur_hwc(src, h, w, 3, sigma);
        let hi: Vec<f32> = src
            .par_iter()
            .zip(lo.par_iter())
            .map(|(&s, &l)| (s - l + 0.5).clamp(0.0, 1.0))
            .collect();
        (lo, hi)
    });
    let a_lo = numpy::ndarray::Array3::from_shape_vec((h, w, 3), low)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    let a_hi = numpy::ndarray::Array3::from_shape_vec((h, w, 3), high)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok((a_lo.into_pyarray(py), a_hi.into_pyarray(py)))
}

/// 32-bit float VFX Look-Dev Cavity AO + Dual-Lobe Specular Curvature + SSS warmth (parallel Rust).
#[pyfunction]
#[pyo3(signature = (img, mask, cavity_ao=0.22, specular_breakup=0.14, sss_strength=0.15, sss_radius=12.0, sss_r=1.0, sss_g=0.34, sss_b=0.18))]
fn lookdev_surface_rs<'py>(
    py: Python<'py>,
    img: PyReadonlyArray3<'py, f32>,
    mask: PyReadonlyArray2<'py, f32>,
    cavity_ao: f32,
    specular_breakup: f32,
    sss_strength: f32,
    sss_radius: f32,
    sss_r: f32,
    sss_g: f32,
    sss_b: f32,
) -> PyResult<Bound<'py, PyArray3<f32>>> {
    let sh = img.shape();
    let h = sh[0];
    let w = sh[1];
    let src = img.as_slice()?;
    let ms = mask.as_slice()?;
    let out = py.allow_threads(|| {
        let fine = gaussian_blur_hwc(src, h, w, 3, 1.2);
        let mid = gaussian_blur_hwc(src, h, w, 3, 3.6);
        let n = h * w;
        let luma: Vec<f32> = (0..n)
            .into_par_iter()
            .map(|i| 0.2126 * src[i * 3] + 0.7152 * src[i * 3 + 1] + 0.0722 * src[i * 3 + 2])
            .collect();
        let luma_blur = if sss_strength > 1e-4 {
            gaussian_blur_hwc(&luma, h, w, 1, sss_radius.max(1.0))
        } else {
            luma.clone()
        };

        let mut res = src.to_vec();
        res.par_chunks_mut(3).enumerate().for_each(|(i, px)| {
            let m = ms[i].clamp(0.0, 1.0);
            if m < 1e-4 {
                return;
            }
            let dog_r = fine[i * 3] - mid[i * 3];
            let dog_g = fine[i * 3 + 1] - mid[i * 3 + 1];
            let dog_b = fine[i * 3 + 2] - mid[i * 3 + 2];
            let dog_l = 0.2126 * dog_r + 0.7152 * dog_g + 0.0722 * dog_b;
            let cav = (-dog_l * 4.0).clamp(0.0, 1.0);
            let ridge = (dog_l * 3.5).clamp(0.0, 1.0);
            let l = luma[i];
            let lit_gate = (l / 0.35).clamp(0.0, 1.0);
            let scatter = ((luma_blur[i] - l).clamp(0.0, 0.45)) * (l.clamp(0.02, 0.55) / 0.55);

            let sss_tint = [sss_r, sss_g, sss_b];
            for c in 0..3 {
                let mut v = px[c];
                v *= 1.0 - cavity_ao * 0.45 * cav;
                v += specular_breakup * 0.18 * ridge * lit_gate;
                v += scatter * sss_tint[c] * sss_strength * 0.65;
                v = v.clamp(0.0, 1.0);
                px[c] = px[c] * (1.0 - m) + v * m;
            }
        });
        res
    });
    let arr = numpy::ndarray::Array3::from_shape_vec((h, w, 3), out)
        .map_err(|e| pyo3::exceptions::PyValueError::new_err(e.to_string()))?;
    Ok(arr.into_pyarray(py))
}

#[pymodule]
fn obsidian_image_rs(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(seamless_palette_blend_rs, m)?)?;
    m.add_function(wrap_pyfunction!(inward_feather_mask_rs, m)?)?;
    m.add_function(wrap_pyfunction!(frequency_separation_rs, m)?)?;
    m.add_function(wrap_pyfunction!(lookdev_surface_rs, m)?)?;
    Ok(())
}
