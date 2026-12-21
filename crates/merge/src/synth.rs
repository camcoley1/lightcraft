//! Synthetic merge inputs from procedural scenes (tests, demos, UI checks — no media files):
//! exposure brackets as linear DNGs, overlapping panorama views as PNGs and focus stacks with their known truth.

use lightcraft_geom::Orientation;
use lightcraft_meta::Metadata;
use lightcraft_raster::Rgb32f;
use rayon::prelude::*;

use crate::frame::FrameColor;
use crate::linalg::{self, M3};
use crate::output::{DngSamples, write_linear_dng};
use crate::{MergeError, Result};

fn scene(kind: lightcraft_scenes::Kind) -> Result<lightcraft_scenes::Scene> {
    lightcraft_scenes::demo_library()
        .into_iter()
        .find(|s| s.kind == kind)
        .ok_or_else(|| MergeError::Mismatch(format!("no {kind:?} scene in the demo library")))
}

fn srgb_color() -> FrameColor {
    FrameColor::Linear { to_xyz_d50: lightcraft_color::bradford(lightcraft_color::D65, lightcraft_color::D50).mul(&lightcraft_color::SRGB.to_xyz()) }
}

/// Exposure brackets (`evs`, e.g. `[-2, 0, 2]`) of a sunset scene as 16-bit linear DNGs, each
/// shifted by a few pixels (handheld) with EXIF exposure times; `w × h` pixels.
pub fn bracket_dngs(w: usize, h: usize, evs: &[f64]) -> Result<Vec<Vec<u8>>> {
    let m = 12usize;
    let truth = scene(lightcraft_scenes::Kind::OceanSunset)?.render(w + 2 * m, h + 2 * m);
    let mut l: Vec<f32> = truth.data.iter().map(|p| p[1]).collect();
    l.sort_by(|a, b| a.total_cmp(b));
    let s = 0.18 / l.get(l.len() / 2).copied().unwrap_or(0.0).max(1e-6);
    let to_srgb = lightcraft_color::REC2020.to_space(&lightcraft_color::SRGB).to_f32();
    evs.iter()
        .enumerate()
        .map(|(i, ev)| {
            let k = 2f32.powf(*ev as f32) * s;
            let (dx, dy) = ((i as f32 * 2.3) % 5.0 - 2.0, (i as f32 * 1.7) % 4.0 - 1.5);
            let img = Rgb32f::from_fn(w, h, |x, y| {
                let p = truth.sample_bilinear(x as f32 + 0.5 + m as f32 - dx, y as f32 + 0.5 + m as f32 - dy);
                let q = [0, 1, 2].map(|r| to_srgb[r][0] * p[0] + to_srgb[r][1] * p[1] + to_srgb[r][2] * p[2]);
                q.map(|v| (v * k).clamp(0.0, 1.0))
            });
            let meta = Metadata {
                make: Some("LightCraft".into()),
                model: Some("Synthetic Bracket".into()),
                exposure_time: Some(2f64.powf(*ev) / 125.0),
                f_number: Some(8.0),
                iso: Some(100),
                ..Default::default()
            };
            write_linear_dng(&img, &srgb_color(), Orientation::Normal, &meta, 0.0, DngSamples::U16, &[])
        })
        .collect()
}

/// `yaws.len()` overlapping views (degrees of yaw, small pitch/roll wobble) of a canyon scene used
/// as a 200° × 70° spherical environment, `w × h` pixels with focal length `f`, as linear sRGB.
pub fn pano_views(w: usize, h: usize, f: f64, yaws: &[f64]) -> Result<Vec<Rgb32f>> {
    let env = scene(lightcraft_scenes::Kind::Canyon)?.render(2400, 840);
    let mut l: Vec<f32> = env.data.iter().map(|p| p[1]).collect();
    l.sort_by(|a, b| a.total_cmp(b));
    let s = 0.25 / l.get(l.len() / 2).copied().unwrap_or(0.0).max(1e-6);
    let (theta, phi) = (200.0f64, 70.0f64);
    Ok(yaws
        .iter()
        .enumerate()
        .map(|(i, yaw)| {
            let wob = (i as f64 * 1.3).sin();
            let ry = linalg::rodrigues([0.0, yaw.to_radians(), 0.0]);
            let rx = linalg::rodrigues([(wob * 1.5).to_radians(), 0.0, 0.0]);
            let rz = linalg::rodrigues([0.0, 0.0, (wob * 0.8).to_radians()]);
            let c2w: M3 = linalg::mul3(&linalg::mul3(&ry, &rx), &rz);
            Rgb32f::from_fn(w, h, |x, y| {
                let d = linalg::apply3(&c2w, [(x as f64 + 0.5 - w as f64 / 2.0) / f, (y as f64 + 0.5 - h as f64 / 2.0) / f, 1.0]);
                let t = d[0].atan2(d[2]).to_degrees();
                let p = (d[1] / linalg::norm(d)).asin().to_degrees();
                if t.abs() > theta / 2.0 || p.abs() > phi / 2.0 {
                    return [0.0; 3];
                }
                let px = (t / theta + 0.5) * env.width as f64;
                let py = (p / phi + 0.5) * env.height as f64;
                env.sample_bilinear(px as f32, py as f32).map(|v| (v * s).min(1.0))
            })
        })
        .collect())
}

/// How [`focus_stack`] makes a focus stack.
#[derive(Clone, Debug)]
pub struct FocusStackSpec {
    pub width: usize,
    pub height: usize,
    /// Frames, focused from near (frame 0) to far, evenly in dioptres.
    pub frames: usize,
    /// Magnification of the farthest-focused frame against the nearest (focus breathing), e.g. 0.97; the nearest
    /// frame is the most magnified and has the truth's geometry.
    pub breathing: f64,
    /// Largest handheld shift of a frame, pixels.
    pub shift: f64,
    /// Noise: σ² = `noise² · (v + 0.01)` of a linear value v (photon and read noise).
    pub noise: f32,
    /// Add small highlights far above the clip level (they clip in every frame).
    pub highlights: bool,
    /// Draw textures (false: every surface is a flat colour).
    pub textured: bool,
}

impl FocusStackSpec {
    pub fn new(width: usize, height: usize, frames: usize) -> FocusStackSpec {
        FocusStackSpec { width, height, frames, breathing: 0.97, shift: 3.0, noise: 0.01, highlights: true, textured: true }
    }
}

/// A generated focus stack with its known truth.
pub struct FocusStack {
    /// The inputs: blurred by depth, scaled and shifted, noisy, clipped at 1.0.
    pub frames: Vec<Rgb32f>,
    /// The same frames in the truth's geometry (no shift or breathing): the best any single frame can do.
    pub registered: Vec<Rgb32f>,
    /// The scene sharp everywhere, without noise or clipping, in the nearest frame's geometry.
    pub truth: Rgb32f,
    /// Per pixel: within `edge_band` pixels of a depth discontinuity (an object's outline).
    pub edge: Vec<bool>,
}

/// Half-width (pixels) of the band around depth edges in [`FocusStack::edge`].
pub const EDGE_BAND: usize = 8;

fn hash(seed: u64, x: i64, y: i64) -> f32 {
    let mut h = seed ^ (x as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ (y as u64).wrapping_mul(0xC2B2_AE3D_27D4_EB4F);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 29;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 32;
    (h >> 40) as f32 / (1u64 << 24) as f32
}

fn value_noise(seed: u64, x: f64, y: f64, period: f64) -> f32 {
    let (u, v) = (x / period, y / period);
    let (x0, y0) = (u.floor(), v.floor());
    let (tx, ty) = ((u - x0) as f32, (v - y0) as f32);
    let (sx, sy) = (tx * tx * (3.0 - 2.0 * tx), ty * ty * (3.0 - 2.0 * ty));
    let (x0, y0) = (x0 as i64, y0 as i64);
    let a = hash(seed, x0, y0) + (hash(seed, x0 + 1, y0) - hash(seed, x0, y0)) * sx;
    let b = hash(seed, x0, y0 + 1) + (hash(seed, x0 + 1, y0 + 1) - hash(seed, x0, y0 + 1)) * sx;
    a + (b - a) * sy
}

/// One surface of the focus scene: (alpha, colour) at scene point (x, y), and its distance.
struct Layer {
    depth: f64,
    seed: u64,
    base: [f32; 3],
    inside: Box<dyn Fn(f64, f64) -> bool + Sync>,
}

fn focus_layers(spec: &FocusStackSpec) -> Vec<Layer> {
    let (w, h) = (spec.width as f64, spec.height as f64);
    let hz = 0.45 * h;
    let mut layers = vec![Layer { depth: 10.0, seed: 11, base: [0.25, 0.32, 0.45], inside: Box::new(|_, _| true) }];
    // the ground: a plane from 10 m at the horizon to 2 m at the bottom, cut into slices of equal blur; each slice
    // also covers the nearer ground (drawn over by the nearer slices), so no slice edge lets the wall show through
    let bins = 12;
    for b in 0..bins {
        let (lo, hi) = (0.1 + 0.4 * b as f64 / bins as f64, 0.1 + 0.4 * (b + 1) as f64 / bins as f64);
        let inv = move |y: f64| 0.1 + 0.4 * ((y - hz) / (h - hz)).clamp(0.0, 1.0);
        layers.push(Layer {
            depth: 2.0 / (lo + hi),
            seed: 23,
            base: [0.35, 0.3, 0.18],
            inside: Box::new(move |_, y| y > hz && (b == 0 || inv(y) >= lo)),
        });
    }
    let (bx0, bx1, by0, by1) = (0.58 * w, 0.85 * w, 0.22 * h, 0.6 * h);
    layers.push(Layer { depth: 3.0, seed: 37, base: [0.5, 0.2, 0.15], inside: Box::new(move |x, y| x >= bx0 && x < bx1 && y >= by0 && y < by1) });
    let (cx, cy, r) = (0.3 * w, 0.6 * h, 0.2 * h);
    layers.push(Layer { depth: 1.2, seed: 41, base: [0.2, 0.45, 0.25], inside: Box::new(move |x, y| (x - cx).powi(2) + (y - cy).powi(2) < r * r) });
    layers.sort_by(|a, b| b.depth.total_cmp(&a.depth));
    layers
}

fn layer_colour(spec: &FocusStackSpec, l: &Layer, x: f64, y: f64) -> [f32; 3] {
    if !spec.textured {
        return l.base;
    }
    let mut t = 0f32;
    let mut amp = 0.5f32;
    for period in [2.5, 5.0, 10.0, 20.0, 40.0] {
        t += amp * (value_noise(l.seed.wrapping_add(period as u64), x, y, period) - 0.5);
        amp *= 0.8;
    }
    let c = value_noise(l.seed ^ 0x55, x, y, 30.0) - 0.5;
    let k = (1.0 + 1.6 * t).max(0.1);
    [l.base[0] * k * (1.0 + 0.4 * c), l.base[1] * k, l.base[2] * k * (1.0 - 0.4 * c)]
}

/// Highlights (far above the clip level) at a few scene points.
fn highlight(spec: &FocusStackSpec, x: f64, y: f64) -> Option<f32> {
    if !spec.highlights {
        return None;
    }
    let (w, h) = (spec.width as f64, spec.height as f64);
    let spots = [(0.3, 0.55, 1.2), (0.12, 0.2, 10.0), (0.7, 0.4, 3.0)];
    spots.iter().find(|(sx, sy, _)| (x - sx * w).powi(2) + (y - sy * h).powi(2) < 4.0).map(|_| 8.0)
}

/// Render the scene for a camera focused at `focus` (dioptres; `None`: sharp everywhere) through `map` (frame pixel
/// centre → scene point), magnification `mag`.
fn render_focus(spec: &FocusStackSpec, layers: &[Layer], focus: Option<f64>, mag: f64, map: &(dyn Fn(f64, f64) -> (f64, f64) + Sync)) -> Rgb32f {
    use lightcraft_raster::Plane;
    use lightcraft_raster::blur::gaussian;
    let (w, h) = (spec.width, spec.height);
    // blur σ (pixels) per dioptre of defocus
    let k = 0.012 * w as f64;
    let mut out = Rgb32f::new(w, h);
    for l in layers {
        let mut alpha = Plane::new(w, h);
        let mut col = Rgb32f::new(w, h);
        alpha.data.par_chunks_mut(w).zip(col.data.par_chunks_mut(w)).enumerate().for_each(|(y, (arow, crow))| {
            for x in 0..w {
                // 2 × 2 samples per pixel: a sensor integrates over its pixel's area
                let (mut a, mut c) = (0f32, [0f32; 3]);
                for (ox, oy) in [(0.25, 0.25), (0.75, 0.25), (0.25, 0.75), (0.75, 0.75)] {
                    let (sx, sy) = map(x as f64 + ox, y as f64 + oy);
                    if (l.inside)(sx, sy) {
                        a += 0.25;
                        let v = match highlight(spec, sx, sy) {
                            Some(v) if l.depth < 2.0 || l.depth > 9.0 || (3.0..3.5).contains(&l.depth) => [v; 3],
                            _ => layer_colour(spec, l, sx, sy),
                        };
                        for ch in 0..3 {
                            c[ch] += 0.25 * v[ch];
                        }
                    }
                }
                arow[x] = a;
                crow[x] = c;
            }
        });
        let sigma = focus.map_or(0.0, |f| k * mag * (1.0 / l.depth - f).abs()) as f32;
        let (a, c) = if sigma > 0.3 { (gaussian(&alpha, sigma), gaussian(&col, sigma)) } else { (alpha, col) };
        out.data.par_iter_mut().zip(a.data.par_iter()).zip(c.data.par_iter()).for_each(|((o, a), c)| {
            for ch in 0..3 {
                o[ch] = o[ch] * (1.0 - a) + c[ch];
            }
        });
    }
    out
}

fn add_noise(img: &mut Rgb32f, spec: &FocusStackSpec, seed: u64) {
    let w = img.width;
    let s = spec.noise;
    img.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, p) in row.iter_mut().enumerate() {
            for (c, v) in p.iter_mut().enumerate() {
                let u1 = hash(seed + c as u64, x as i64, y as i64).max(1e-7);
                let u2 = hash(seed + 7 + c as u64, x as i64, y as i64);
                let g = (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
                *v = (*v + s * (v.max(0.0) + 0.01).sqrt() * g).clamp(0.0, 1.0);
            }
        }
    });
}

/// A generated focus stack ([`focus_stack`]) written as 16-bit linear DNGs (linear Rec. 2020, the colour the merge
/// tests give the frames), one per frame, from one synthetic camera at one exposure, with the stack itself (its truth
/// and the frames in the truth's geometry) for comparisons. The frames are clipped at 1.0, as a sensor clips.
pub fn focus_stack_dngs(spec: &FocusStackSpec) -> Result<(Vec<Vec<u8>>, FocusStack)> {
    let stack = focus_stack(spec);
    let to_xyz_d50 = lightcraft_color::bradford(lightcraft_color::D65, lightcraft_color::D50).mul(&lightcraft_color::REC2020.to_xyz());
    let color = FrameColor::Linear { to_xyz_d50 };
    let meta = Metadata {
        make: Some("LightCraft".into()),
        model: Some("Synthetic Focus Stack".into()),
        exposure_time: Some(1.0 / 125.0),
        f_number: Some(5.6),
        iso: Some(100),
        ..Default::default()
    };
    let dngs =
        stack.frames.iter().map(|f| write_linear_dng(f, &color, Orientation::Normal, &meta, 0.0, DngSamples::U16, &[])).collect::<Result<_>>()?;
    Ok((dngs, stack))
}

/// A focus stack of a textured scene with known depth: a far wall, a ground plane, a box at 3 m and a disc at 1.2 m,
/// with small highlights. Frames are focused from 1.2 m to 10 m.
pub fn focus_stack(spec: &FocusStackSpec) -> FocusStack {
    let layers = focus_layers(spec);
    let (w, h) = (spec.width, spec.height);
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let n = spec.frames.max(1);
    let ident = |x: f64, y: f64| (x, y);
    let truth = {
        let mut t = render_focus(spec, &layers, None, 1.0, &ident);
        t.data.iter_mut().for_each(|p| *p = p.map(|v| v.min(1.0)));
        t
    };
    let made: Vec<(Rgb32f, Rgb32f)> = (0..n)
        .into_par_iter()
        .map(|k| {
            let t = if n > 1 { k as f64 / (n - 1) as f64 } else { 0.0 };
            let focus = 1.0 / 1.2 + (0.1 - 1.0 / 1.2) * t;
            let mag = 1.0 + (spec.breathing - 1.0) * t;
            let (dx, dy) = if k == 0 { (0.0, 0.0) } else { (spec.shift * ((k as f64) * 2.1).sin(), spec.shift * ((k as f64) * 1.3).cos()) };
            let map = move |x: f64, y: f64| (cx + (x - cx) / mag + dx, cy + (y - cy) / mag + dy);
            let mut f = render_focus(spec, &layers, Some(focus), mag, &map);
            add_noise(&mut f, spec, 1000 + 17 * k as u64);
            let mut r = render_focus(spec, &layers, Some(focus), 1.0, &ident);
            add_noise(&mut r, spec, 5000 + 17 * k as u64);
            (f, r)
        })
        .collect();
    let (frames, registered) = made.into_iter().unzip();
    // object outlines: where the surface id changes between the box, the disc and what is behind them
    let id = |x: f64, y: f64| {
        let mut top = 0;
        for (i, l) in layers.iter().enumerate() {
            if ((l.depth - 3.0).abs() < 1e-9 || (l.depth - 1.2).abs() < 1e-9) && (l.inside)(x, y) {
                top = i + 1;
            }
        }
        top
    };
    let ids: Vec<usize> = (0..w * h).map(|q| id((q % w) as f64 + 0.5, (q / w) as f64 + 0.5)).collect();
    let r = EDGE_BAND as isize;
    let edge: Vec<bool> = (0..w * h)
        .into_par_iter()
        .map(|q| {
            let (x, y) = ((q % w) as isize, (q / w) as isize);
            let me = ids[q];
            (-r..=r).step_by(2).any(|dy| {
                (-r..=r).step_by(2).any(|dx| {
                    let (xx, yy) = (x + dx, y + dy);
                    xx >= 0 && yy >= 0 && (xx as usize) < w && (yy as usize) < h && ids[yy as usize * w + xx as usize] != me
                })
            })
        })
        .collect();
    FocusStack { frames, registered, truth, edge }
}
