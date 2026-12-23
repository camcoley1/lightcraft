//! Focus stacking: photos of one scene focused at different distances → one photo sharp everywhere.
//!
//! Our own implementation from published methods:
//!
//! - **Alignment**, in three steps. (1) MOPS features (Brown, Szeliski & Winder, CVPR 2005) on the ≤ 1200 px work
//!   images and RANSAC (Fischler & Bolles 1981) fit a translation or a similarity from a provisional reference (the
//!   frame with the most features) to every frame ([`crate::align::align_pair_with`]); a frame too blurred to match
//!   it is chained through the aligned frame it matches best. Focusing changes the image scale ("focus breathing"),
//!   which the similarity absorbs; there is no perspective to fit, and a homography fitted to a blurred frame's few
//!   features can explain them wrongly. The frame showing the smallest part of the scene (the largest magnification)
//!   becomes the reference, so the others cover it and only handheld shifts leave empty borders. (2) At full size,
//!   patches of the reference are found in each frame by correlation ([`crate::refine::fit`]). (3) A final
//!   Gauss-Newton fit of the pixel differences refines the similarity to a fraction of a pixel (Lucas & Kanade 1981;
//!   Baker & Matthews 2004), see `photometric`. Frames are resampled with Lanczos-3, each sample held within its four
//!   source pixels so no ring forms next to a clipped highlight.
//! - **Sharpness** (focus measure): local energy of band-pass (difference-of-Gaussians) responses at three scales of
//!   the square-root encoded luminance, after the Laplacian focus operators of Nayar & Nakagawa ("Shape from
//!   Focus", IEEE PAMI 1994) and the multi-scale analysis in Pertuz, Puig & Garcia ("Analysis of focus measure
//!   operators for shape-from-focus", Pattern Recognition 2013). Each band's energy is divided by the energy the
//!   frames' noise alone gives it (noise estimated with Immerkær's operator, "Fast Noise Variance Estimation", CVIU
//!   1996, made robust with a median), so the measure is a signal-to-noise ratio and flat areas read as "no
//!   evidence" instead of as the noisiest frame. The square root is the variance-stabilising transform for photon
//!   noise (Anscombe 1948).
//! - **Depth map**: the energy is averaged over a window (focus-volume filtering, Pertuz et al.), and where a frame
//!   gives no evidence (near its clipped highlights, or near the border alignment left empty) its measure is filled
//!   from its surroundings by push-pull interpolation (Gortler, Grzeszczuk, Szeliski & Cohen, "The Lumigraph",
//!   SIGGRAPH 1996). The depth map is, per pixel, the frame with the highest filled measure; where no frame rises
//!   clearly above noise it is [`FLAT`].
//! - **Blend**: each frame's weight is `((S + k) / (S_max + k))^γ` of its measure `S` against the best frame's
//!   `S_max` (a soft maximum on the depth map, `k` about the measure's spread on pure noise: the sharpest frame
//!   dominates where there is texture, and flat noisy areas average all frames, which lowers their noise), times a
//!   feather inside the area the frame covers, times `exp(−(Δ / t)²)` of the difference `Δ` between the frame's low
//!   frequencies and the sharpest frame's there. Defocus keeps low frequencies, so a frame that differs there shows
//!   light that spread: a defocused highlight's disc, or a blurred foreground over the background, which would
//!   otherwise glow through its small weight. Frames are blended band by band through Laplacian pyramids with
//!   Gaussian pyramids of the weights (Burt & Adelson, "A Multiresolution Spline With Application to Image Mosaics",
//!   ACM ToG 1983; used for exposure fusion by Mertens, Kautz & Van Reeth, Pacific Graphics 2007), in square-root
//!   encoded values, so no band leaves a seam or a negative overshoot.
//!
//! **Accepted motion** (the range [`crate::align::plausible`] defines at `max_frac` = [`MAX_SHIFT`]): against the
//! reference, a frame's corners may move less than 12 % of the image diagonal, and the area it shows may change by a
//! factor in 0.8 to 1.25 (a linear magnification change of about ±11 %: focus breathing of common lenses over a
//! stack, plus a handheld shift). A frame outside that range, or one no model explains, makes the merge fail with
//! [`MergeError::NoOverlap`] naming the frame: it is never blended in and never dropped. A scene without texture
//! above its noise (or too few features in it) is not aligned at all ([`FocusResult::aligned`] is false): there is
//! nothing visible to misregister. A frame read again at another size than at first fails with [`MergeError::Mismatch`] naming it.
//!
//! **Order:** frames are put in an order of their content (a fingerprint of their work image) before anything else,
//! every step runs in that order and every sum is taken in a fixed order, so the result is the same, to the bit,
//! whatever order the frames come in.
//!
//! **Memory:** frames are read through [`FocusFrames`] one at a time, three times each (alignment, sharpness, blend;
//! the reference once more); nothing holds more than one input frame. The working set is [`working_bytes`]:
//! [`BYTES_PER_PIXEL`] per pixel plus [`BYTES_PER_FRAME`] per frame, measured with one malloc arena. For a stack of
//! 20 frames that is about 2.9 GB at 24 MP and 5.4 GB at 45 MP, on top of what the caller's [`FocusFrames`] keeps.
//! An allocator with per-thread pools (glibc's default) can add half as much again.

use std::borrow::Cow;

use lightcraft_geom::{Homography, Point};
use lightcraft_raster::blur::gaussian;
use lightcraft_raster::morph::max_filter;
use lightcraft_raster::{Plane, Rgb32f};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::align::{self, Alignment, luma};
use crate::features::{self, Features};
use crate::frame::{Frame, FrameColor, consensus_multipliers};
use crate::pano::blend::{Blender, Buf, push_pull};
use crate::ransac::Model;
use crate::{MergeError, Progress, Result, check, refine};

/// Most frames a focus stack may have.
pub const MAX_FRAMES: usize = 100;

/// Fewest frames a focus stack needs.
pub const MIN_FRAMES: usize = 2;

/// Largest corner movement against the reference, as a share of the image diagonal ([`crate::align::plausible`]).
pub const MAX_SHIFT: f64 = 0.12;

/// The depth map's value where no frame shows texture above its noise (all frames were averaged there).
pub const FLAT: u16 = u16::MAX;

/// Fewest features the reference work image needs before the stack is aligned at all.
const MIN_FEATURES: usize = 24;

/// Fewest matched features that may place a frame (translation or similarity).
const MIN_INLIERS: usize = 12;

/// Exponent of the soft maximum of the blend weights.
const GAMMA: f32 = 6.0;

/// Added to the measures before their ratio is taken: about the spread the measure has on pure noise, so frames
/// that differ only by noise get nearly equal weights (and average), while texture (measures in the tens to
/// thousands) still picks the sharpest frame.
const SOFT: f32 = 4.0;

/// Blur (σ, pixels) of the low frequencies the frames are compared by: defocus keeps them, so a frame whose
/// low frequencies differ from the sharpest frame's there shows light that spread (a defocused highlight, a blurred
/// foreground over the background) and loses its weight.
const LOW_SIGMA: f32 = 4.0;

/// Difference of those low frequencies (square-root encoded) at which a frame's weight falls to 1/e.
const LOW_TOLERANCE: f32 = 0.03;

/// Best measure below which a pixel counts as flat ([`FLAT`]): noise alone rarely gives this.
const FLAT_BELOW: f32 = 6.0;

/// Band-pass scales of the focus measure: (inner σ, outer σ, energy window σ), in pixels.
const BANDS: [(f32, f32, f32); 3] = [(0.0, 1.0, 2.0), (1.0, 2.0, 3.0), (2.0, 4.0, 5.0)];

/// Radius (pixels) around clipped pixels and uncovered borders in which a frame's measure is no evidence.
const NO_EVIDENCE_RADIUS: usize = 10;

/// Width (σ, pixels) of the feather at the edge of the area a frame covers.
const FEATHER: f32 = 3.0;

/// Smallest quantisation step assumed for the encoded values (a noise floor for noise-free inputs).
const QUANT: f32 = 1.0 / 2048.0;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, rename_all = "camelCase")]
pub struct FocusOptions {
    /// Align the frames (off: they are taken as already registered, e.g. from a tripod and a lens that does not
    /// breathe).
    pub align: bool,
}

impl Default for FocusOptions {
    fn default() -> Self {
        FocusOptions { align: true }
    }
}

/// The frames of a focus stack, read one at a time (twice each), so a caller can stream them from files instead of
/// holding them all.
pub trait FocusFrames: Sync {
    /// How many frames.
    fn count(&self) -> usize;
    /// The frame's name for messages (a file name).
    fn name(&self, index: usize) -> String;
    /// The frame. Every call must give the same pixels.
    fn frame(&self, index: usize) -> Result<Cow<'_, Frame>>;
}

impl FocusFrames for [(String, Frame)] {
    fn count(&self) -> usize {
        self.len()
    }
    fn name(&self, index: usize) -> String {
        self.get(index).map(|(n, _)| n.clone()).unwrap_or_default()
    }
    fn frame(&self, index: usize) -> Result<Cow<'_, Frame>> {
        self.get(index).map(|(_, f)| Cow::Borrowed(f)).ok_or_else(|| MergeError::Mismatch(format!("no frame {index}")))
    }
}

impl FocusFrames for Vec<(String, Frame)> {
    fn count(&self) -> usize {
        self.len()
    }
    fn name(&self, index: usize) -> String {
        self.as_slice().name(index)
    }
    fn frame(&self, index: usize) -> Result<Cow<'_, Frame>> {
        self.as_slice().frame(index)
    }
}

/// The merged result, in the reference frame's geometry and units: the same kind of output as an HDR merge, ready
/// for [`crate::write_linear_dng`].
#[derive(Clone, Debug)]
pub struct FocusResult {
    /// Scene-linear pixels; 1.0 = the reference frame's white level.
    pub image: Rgb32f,
    /// Per pixel (row-major, the image's size): the caller's index of the frame that is sharpest there, or [`FLAT`].
    pub depth: Vec<u16>,
    /// Index (into the inputs) of the reference frame.
    pub reference: usize,
    /// Per input (caller's order): maps reference pixel coordinates to that frame's.
    pub alignments: Vec<Alignment>,
    /// False when the frames were not aligned (alignment off, or a scene without texture to align by).
    pub aligned: bool,
    pub color: FrameColor,
    pub raw: bool,
    pub orientation: lightcraft_geom::Orientation,
    pub metadata: lightcraft_meta::Metadata,
    pub baseline_exposure: f64,
    /// The reference frame's lens corrections, for `image` ([`Frame::lens`]).
    pub lens: Vec<lightcraft_raw::Opcode>,
    /// The inputs' as-shot white-balance multipliers they agree on ([`consensus_multipliers`]), already in `color`.
    pub wb_multipliers: Option<[f32; 3]>,
}

/// Bytes the merge works in for a stack of `frames` frames of `w × h` pixels, measured (one malloc arena) and rounded
/// up: [`BYTES_PER_PIXEL`] per pixel (the blend pyramid, one frame's warped copy, encoded values, focus measure and
/// pyramid bands, the depth state and the result) and [`BYTES_PER_FRAME`] per frame (its features), whatever the
/// number of frames otherwise. Inputs the caller's [`FocusFrames`] keeps are not included; the one frame being read
/// is. See the module documentation for 24 and 45 MP.
pub fn working_bytes(w: usize, h: usize, frames: usize) -> u64 {
    w as u64 * h as u64 * BYTES_PER_PIXEL + frames as u64 * BYTES_PER_FRAME
}

/// See [`working_bytes`].
pub const BYTES_PER_PIXEL: u64 = 120;

/// See [`working_bytes`].
pub const BYTES_PER_FRAME: u64 = 1 << 20;

/// What the alignment pass learnt about one frame (no pixels).
struct Header {
    frame: Frame,
    features: Features,
    scale: f64,
    fingerprint: f64,
    noise: f32,
    textured: bool,
}

/// Merge a focus stack. Frames must share their pixel size (after orientation).
pub fn merge_focus(frames: &dyn FocusFrames, opts: &FocusOptions, progress: &Progress) -> Result<FocusResult> {
    let n = frames.count();
    if n < MIN_FRAMES {
        return Err(MergeError::TooFew(n, MIN_FRAMES));
    }
    if n > MAX_FRAMES {
        return Err(MergeError::TooMany(n, MAX_FRAMES));
    }
    check(progress, 0.0, "Reading photos")?;

    // 0. one pass over the frames: size, orientation, work image, features, noise
    let mut headers: Vec<Header> = Vec::with_capacity(n);
    let mut size: Option<(usize, usize)> = None;
    let mut first_orientation = None;
    for i in 0..n {
        check(progress, 0.25 * i as f32 / n as f32, "Aligning")?;
        let f = frames.frame(i)?;
        let o = *first_orientation.get_or_insert(f.orientation);
        let f = oriented(f, o);
        let (w, h) = (f.width(), f.height());
        if w.checked_mul(h) != Some(f.image.data.len()) || w == 0 || h == 0 {
            return Err(MergeError::Mismatch(format!("the pixels of {} do not match its size", frames.name(i))));
        }
        match size {
            None => size = Some((w, h)),
            Some(s) if s != (w, h) => {
                return Err(MergeError::Mismatch(format!(
                    "a focus stack needs photos of the same size: {} is {w} × {h}, {} is {} × {}",
                    frames.name(i),
                    frames.name(0),
                    s.0,
                    s.1
                )));
            }
            _ => {}
        }
        let med = align::median_luma(&f.image, f.clip);
        let (work, scale) = align::work_image(&f.image, 0.18 / med.max(1e-6), align::WORK_EDGE);
        let fingerprint = work.data.iter().enumerate().map(|(k, v)| *v as f64 * (1.0 + (k % 7) as f64)).sum();
        let feats = if opts.align { features::detect(&work, 1500) } else { Features::default() };
        let textured = opts.align && textured(&work);
        let noise = noise_sigma(&encode_luma(&f.image, f.clip, 1.0));
        let mut frame = f.into_owned();
        frame.image = Rgb32f::new(0, 0);
        headers.push(Header { frame, features: feats, scale, fingerprint, noise, textured });
    }
    let Some((w, h)) = size else { return Err(MergeError::TooFew(0, MIN_FRAMES)) };

    // canonical order by content, so nothing below depends on the caller's order
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| headers[a].fingerprint.total_cmp(&headers[b].fingerprint));

    // 1. alignment (homographies from the provisional reference to each frame)
    let (fits, aligned) = if opts.align { align_stack(frames, &headers, &order, w, h)? } else { (vec![Fit::default(); n], false) };
    let hom: Vec<Homography> = fits.iter().map(|f| f.h).collect();
    check(progress, 0.25, "Aligning")?;

    // the most magnified frame becomes the reference: the others cover it
    let area = |hm: &Homography| quad_area(hm, w as f64, h as f64) / (w as f64 * h as f64);
    let reference = order.iter().copied().fold(order[0], |best, i| if area(&hom[i]) > area(&hom[best]) * (1.0 + 1e-9) { i } else { best });
    let to_ref = hom[reference].inverse().ok_or_else(|| MergeError::NoOverlap(format!("{} could not be aligned", frames.name(reference))))?;
    let coarse: Vec<Homography> = hom.iter().map(|hm| normalise(&hm.mul(&to_ref))).collect();

    // exposure: EXIF differences are evened out (a focus stack is normally shot at one exposure)
    let exif: Option<Vec<f64>> = headers.iter().map(|hd| hd.frame.exposure).collect();
    let gain: Vec<f32> = match &exif {
        Some(e) => e.iter().map(|v| 2f64.powf(e[reference] - v) as f32).collect(),
        None => vec![1.0; n],
    };
    let clip_ref = headers[reference].frame.clip.max(1e-6);
    let mut sigmas: Vec<f32> = headers.iter().map(|hd| hd.noise).collect();
    sigmas.sort_by(f32::total_cmp);
    let noise = sigmas[n / 2];
    let floors = band_floors(noise);

    // 2. sharpness pass, the reference first: each frame's alignment is refined at full size against the reference
    // (patch correlation, [`crate::refine`]) and checked against the accepted range, then the frame is measured. Kept
    // per pixel: the best measure and which frame gave it.
    let ref_luma = if aligned {
        let f = load(frames, reference, first_orientation, (w, h))?;
        Some(refine::luma(&f.image, gain[reference], f.clip))
    } else {
        None
    };
    let px = w * h;
    let mut best = vec![0f32; px];
    let mut best_low = vec![0f32; px];
    let mut best_frame = vec![FLAT; px];
    let mut any = vec![false; px];
    let mut alignments = vec![Alignment::identity(); n];
    let models = [(Model::Translation, "translation", MIN_INLIERS), (Model::Similarity, "similarity", MIN_INLIERS)];
    for (k, &i) in order.iter().enumerate() {
        check(progress, 0.25 + 0.3 * k as f32 / n as f32, "Measuring sharpness")?;
        let f = load(frames, i, first_orientation, (w, h))?;
        let mut al = Alignment { h: coarse[i], model: if aligned { fits[i].model } else { "identity" }, inliers: fits[i].inliers, rms: fits[i].rms };
        if i == reference {
            al = Alignment::identity();
        } else if let Some(rl) = &ref_luma {
            let fl = refine::luma(&f.image, gain[i], f.clip);
            if let Some(r) = refine::fit(rl, &fl, &al.h, refine::radius_for(headers[i].scale), k as u64 + 1, &models) {
                al = r;
            }
            if let Some(hm) = photometric(rl, &fl, &al.h) {
                al.h = hm;
            }
        }
        al.h = normalise(&al.h);
        if !align::plausible(&al.h, w as f64, h as f64, MAX_SHIFT) {
            return Err(MergeError::NoOverlap(format!(
                "{} moves or changes scale more than a focus stack allows against {} (corners at most 12 % of the diagonal, area 0.8 to 1.25 ×)",
                frames.name(i),
                frames.name(reference)
            )));
        }
        let p = prepare(&f, &al, gain[i], clip_ref, &floors);
        drop(f);
        alignments[i] = al;
        best.par_iter_mut().zip(best_low.par_iter_mut()).zip(best_frame.par_iter_mut()).zip(any.par_iter_mut()).enumerate().for_each(
            |(q, (((b, bl), bf), a))| {
                if p.feather.data[q] > 0.0 {
                    let s = p.measure.data[q];
                    if !*a || s > *b {
                        *b = s;
                        *bl = p.low.data[q];
                        *bf = i as u16;
                    }
                    *a = true;
                }
            },
        );
    }
    drop(ref_luma);
    let depth: Vec<u16> = best.iter().zip(&best_frame).map(|(b, f)| if *b < FLAT_BELOW { FLAT } else { *f }).collect();
    drop(best_frame);
    drop(any);

    // 3. blend pass
    let levels = pyramid_levels(w, h);
    let unit = 1usize << levels;
    let (cw, ch) = (w.div_ceil(unit) * unit, h.div_ceil(unit) * unit);
    let mut blender = Blender::new(cw, ch, levels);
    let mut top = 0f32;
    for (k, &i) in order.iter().enumerate() {
        check(progress, 0.55 + 0.4 * k as f32 / n as f32, "Blending")?;
        let f = load(frames, i, first_orientation, (w, h))?;
        let p = prepare(&f, &alignments[i], gain[i], clip_ref, &floors);
        drop(f);
        top = top.max(p.top);
        // the canvas is padded to whole pyramid blocks by repeating the last row and column (padding with zeros
        // would darken the right and bottom edges through the coarse bands)
        let mut mask = Buf::new(cw, ch, 1);
        mask.data.par_chunks_mut(cw).enumerate().for_each(|(y, row)| {
            let y = y.min(h - 1);
            for (x, m) in row.iter_mut().enumerate() {
                let q = y * w + x.min(w - 1);
                let r = ((p.measure.data[q] + SOFT) / (best[q] + SOFT)).min(1.0);
                let d = (p.low.data[q] - best_low[q]) / LOW_TOLERANCE;
                let mut v = p.feather.data[q] * r.powf(GAMMA) * (-d * d).exp();
                if i == reference {
                    v += 1e-6;
                }
                *m = v;
            }
        });
        let Prepared { values, measure, feather, .. } = p;
        drop((measure, feather));
        blender.add(0, 0, pad(values, cw, ch), mask);
    }
    drop(best);
    drop(best_low);
    check(progress, 0.95, "Blending")?;
    let out = blender.finish();
    let mut image = Rgb32f::new(w, h);
    image.data.par_chunks_mut(w).enumerate().for_each(|(y, row)| {
        for (x, o) in row.iter_mut().enumerate() {
            let q = (y * cw + x) * 3;
            *o = [0, 1, 2].map(|c| {
                let e = out.data.get(q + c).copied().unwrap_or(0.0).max(0.0);
                (e * e * clip_ref).min(top)
            });
        }
    });
    check(progress, 1.0, "Blending")?;

    let wb_multipliers = consensus_multipliers(headers.iter().map(|hd| &hd.frame));
    let rf = &headers[reference].frame;
    let mut color = rf.color.clone();
    if let Some(m) = wb_multipliers {
        color.set_as_shot_multipliers(m);
    }
    Ok(FocusResult {
        image,
        depth,
        reference,
        alignments,
        aligned,
        color,
        raw: rf.raw,
        orientation: rf.orientation,
        metadata: rf.metadata.clone(),
        baseline_exposure: rf.baseline_exposure,
        lens: rf.lens.clone(),
        wb_multipliers,
    })
}

/// `f` turned upright when the stack's first frame had another orientation (as the HDR merge does).
fn oriented(f: Cow<'_, Frame>, first: lightcraft_geom::Orientation) -> Cow<'_, Frame> {
    if f.orientation == first {
        return f;
    }
    let mut f = f.into_owned();
    f.orient();
    Cow::Owned(f)
}

/// A frame's motion from the provisional reference, as [`align_stack`] found it.
#[derive(Clone, Debug)]
struct Fit {
    h: Homography,
    model: &'static str,
    inliers: usize,
    rms: f64,
}

impl Default for Fit {
    fn default() -> Self {
        Fit { h: Homography::IDENTITY, model: "identity", inliers: 0, rms: 0.0 }
    }
}

/// Align every frame to a provisional reference (the frame with the most features), falling back to frames already
/// aligned (chained through the one it matches best) for frames too blurred to match it. `Ok((fits, aligned))`.
fn align_stack(frames: &dyn FocusFrames, headers: &[Header], order: &[usize], w: usize, h: usize) -> Result<(Vec<Fit>, bool)> {
    let n = headers.len();
    let prov = order.iter().copied().fold(order[0], |b, i| if headers[i].features.len() > headers[b].features.len() { i } else { b });
    if headers[prov].features.len() < MIN_FEATURES || !headers.iter().any(|hd| hd.textured) {
        // no texture to align by: nothing visible can be misregistered either
        return Ok((vec![Fit::default(); n], false));
    }
    let seed = |i: usize| order.iter().position(|&o| o == i).unwrap_or(0) as u64 + 1;
    let models = [(Model::Translation, "translation", MIN_INLIERS), (Model::Similarity, "similarity", MIN_INLIERS)];
    let pair = |a: usize, b: usize| align::align_pair_with(&models, &headers[a].features, &headers[b].features, headers[b].scale, w, h, seed(b));
    let first: Vec<(usize, Alignment)> = order.par_iter().filter(|&&i| i != prov).map(|&i| (i, pair(prov, i))).collect();
    let mut fits: Vec<Option<Fit>> = vec![None; n];
    fits[prov] = Some(Fit::default());
    let mut pending = Vec::new();
    for (i, a) in first {
        if a.model == "identity" {
            pending.push(i);
        } else {
            fits[i] = Some(Fit { h: a.h, model: a.model, inliers: a.inliers, rms: a.rms });
        }
    }
    // chain the rest through the aligned frame they match best, until no more can be placed
    while !pending.is_empty() {
        let done: Vec<usize> = order.iter().copied().filter(|&i| fits[i].is_some()).collect();
        let tries: Vec<(usize, Option<Fit>)> = pending
            .par_iter()
            .map(|&i| {
                let mut found: Option<Fit> = None;
                for &j in &done {
                    let a = pair(j, i);
                    if a.model == "identity" || found.as_ref().is_some_and(|f| f.inliers >= a.inliers) {
                        continue;
                    }
                    if let Some(fj) = &fits[j] {
                        found = Some(Fit { h: a.h.mul(&fj.h), model: a.model, inliers: a.inliers, rms: a.rms });
                    }
                }
                (i, found)
            })
            .collect();
        let before = pending.len();
        pending.clear();
        for (i, f) in tries {
            match f {
                Some(v) => fits[i] = Some(v),
                None => pending.push(i),
            }
        }
        if pending.len() == before {
            let names: Vec<String> = order.iter().filter(|i| pending.contains(i)).map(|&i| frames.name(i)).collect();
            return Err(MergeError::NoOverlap(format!("could not align {} with the other photos of the focus stack", names.join(", "))));
        }
    }
    Ok((fits.into_iter().map(Option::unwrap_or_default).collect(), true))
}

/// Points per chunk of the photometric refinement's sums.
const LK_CHUNK: usize = 4096;

/// Most pixels the photometric refinement samples.
const LK_POINTS: usize = 250_000;

/// Final sub-pixel refinement of a translation or similarity `start` (reference → frame) by Gauss-Newton on the
/// pixel differences (Lucas & Kanade, "An Iterative Image Registration Technique", IJCAI 1981; the forward-additive
/// form of Baker & Matthews, "Lucas-Kanade 20 Years On", IJCV 2004): a similarity correction about the image centre
/// plus a gain and an offset, fitted on the reference's most textured pixels with Huber weights (a frame blurred
/// where the reference is sharp disagrees there, but symmetrically, so the minimum stays in place). Both planes come
/// from [`refine::luma`] (NaN where clipped). `None` when it does not converge to a small, better correction.
fn photometric(reference: &Plane, frame: &Plane, start: &Homography) -> Option<Homography> {
    let (w, h) = (reference.width, reference.height);
    if w < 16 || h < 16 {
        return None;
    }
    let (cx, cy) = (w as f64 / 2.0, h as f64 / 2.0);
    let r = 0.5 * ((w * w + h * h) as f64).sqrt();
    // candidate points: a 2-pixel grid, the most textured quarter (by the reference's gradient)
    let grad = |x: usize, y: usize| -> f32 {
        let g = |xx: usize, yy: usize| reference.data[yy * w + xx];
        let (gx, gy) = (g(x + 1, y) - g(x - 1, y), g(x, y + 1) - g(x, y - 1));
        let m = gx * gx + gy * gy;
        if m.is_finite() { m } else { 0.0 }
    };
    let mut pts: Vec<(f32, usize, usize)> = (2..h - 2)
        .into_par_iter()
        .step_by(2)
        .flat_map_iter(|y| (2..w - 2).step_by(2).map(move |x| (x, y)))
        .map(|(x, y)| (grad(x, y), x, y))
        .filter(|p| p.0 > 0.0)
        .collect();
    if pts.len() < 64 {
        return None;
    }
    let keep = (pts.len() / 4).clamp(64, LK_POINTS);
    if pts.len() > keep {
        pts.select_nth_unstable_by(keep, |a, b| b.0.total_cmp(&a.0));
        pts.truncate(keep);
    }
    pts.sort_by_key(|p| (p.2, p.1));
    // parameters: similarity correction (da, db, dx, dy; da, db per unit of `r`), gain, offset
    let mut p = [0f64; 6];
    p[4] = 1.0;
    let warp = |p: &[f64; 6], x: f64, y: f64| {
        let (u, v) = ((x - cx) / r, (y - cy) / r);
        let q = Point::new(x + r * (p[0] * u - p[1] * v) + p[2], y + r * (p[1] * u + p[0] * v) + p[3]);
        start.apply(q)
    };
    let sample = |q: Point| -> Option<f32> {
        if q.x < 1.0 || q.y < 1.0 || q.x > w as f64 - 2.0 || q.y > h as f64 - 2.0 {
            return None;
        }
        let v = features::bilinear(frame, q.x as f32, q.y as f32);
        v.is_finite().then_some(v)
    };
    // sums over fixed chunks added in order: the result does not depend on how threads split the work
    let cost = |p: &[f64; 6]| -> (f64, usize) {
        let parts: Vec<(f64, usize)> = pts
            .par_chunks(LK_CHUNK)
            .map(|c| {
                c.iter()
                    .filter_map(|&(_, x, y)| {
                        let rv = reference.data[y * w + x];
                        let f = sample(warp(p, x as f64 + 0.5, y as f64 + 0.5))?;
                        rv.is_finite().then_some((p[4] * f as f64 + p[5] - rv as f64).abs())
                    })
                    .fold((0.0, 0), |a, e| (a.0 + e, a.1 + 1))
            })
            .collect();
        parts.iter().fold((0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
    };
    let (c0, n0) = cost(&p);
    if n0 < 64 {
        return None;
    }
    let huber = {
        let mut e: Vec<f64> = pts
            .iter()
            .filter_map(|&(_, x, y)| {
                let f = sample(warp(&p, x as f64 + 0.5, y as f64 + 0.5))?;
                Some((f as f64 - reference.data[y * w + x] as f64).abs())
            })
            .filter(|v| v.is_finite())
            .collect();
        if e.is_empty() {
            return None;
        }
        let mid = e.len() / 2;
        e.select_nth_unstable_by(mid, f64::total_cmp);
        (1.5 * e[mid]).max(1e-4)
    };
    for _ in 0..8 {
        let parts: Vec<([f64; 36], [f64; 6])> = pts
            .par_chunks(LK_CHUNK)
            .map(|chunk| {
                let normal = |&(_, x, y): &(f32, usize, usize)| -> Option<([f64; 36], [f64; 6])> {
                    let rv = reference.data[y * w + x] as f64;
                    let (px, py) = (x as f64 + 0.5, y as f64 + 0.5);
                    let q = warp(&p, px, py);
                    let f = sample(q)? as f64;
                    // the frame's gradient in reference coordinates, by central differences through the warp
                    let gx = (sample(warp(&p, px + 0.5, py))? as f64 - sample(warp(&p, px - 0.5, py))? as f64) * p[4];
                    let gy = (sample(warp(&p, px, py + 0.5))? as f64 - sample(warp(&p, px, py - 0.5))? as f64) * p[4];
                    if !rv.is_finite() {
                        return None;
                    }
                    let (u, v) = ((px - cx) / r, (py - cy) / r);
                    let j = [r * (gx * u + gy * v), r * (-gx * v + gy * u), gx, gy, f, 1.0];
                    let e = p[4] * f + p[5] - rv;
                    let wgt = if e.abs() <= huber { 1.0 } else { huber / e.abs() };
                    let mut ata = [0f64; 36];
                    let mut atb = [0f64; 6];
                    for a in 0..6 {
                        atb[a] = -wgt * j[a] * e;
                        for b in 0..6 {
                            ata[a * 6 + b] = wgt * j[a] * j[b];
                        }
                    }
                    Some((ata, atb))
                };
                let mut acc = ([0f64; 36], [0f64; 6]);
                for (a, b) in chunk.iter().filter_map(normal) {
                    for k in 0..36 {
                        acc.0[k] += a[k];
                    }
                    for k in 0..6 {
                        acc.1[k] += b[k];
                    }
                }
                acc
            })
            .collect();
        let mut ata = [0f64; 36];
        let mut atb = [0f64; 6];
        for (a, b) in &parts {
            for k in 0..36 {
                ata[k] += a[k];
            }
            for k in 0..6 {
                atb[k] += b[k];
            }
        }
        let d = crate::linalg::solve(ata.to_vec(), atb.to_vec(), 6)?;
        if d.iter().any(|v| !v.is_finite()) {
            return None;
        }
        for k in 0..6 {
            p[k] += d[k];
        }
        if d[0].abs() * r + d[1].abs() * r + d[2].abs() + d[3].abs() < 1e-3 {
            break;
        }
    }
    // a small correction (corners move < 2 px) that lowers the differences
    let moved = [(0.0, 0.0), (w as f64, 0.0), (0.0, h as f64), (w as f64, h as f64)]
        .iter()
        .map(|&(x, y)| warp(&p, x, y).dist(start.apply(Point::new(x, y))))
        .fold(0.0, f64::max);
    let (c1, n1) = cost(&p);
    if moved.is_nan() || moved >= 2.0 || n1 * 10 < n0 * 9 || c1 / n1 as f64 >= c0 / n0 as f64 {
        return None;
    }
    // the correction as a homography: start ∘ similarity
    let s = Homography([1.0 + p[0], -p[1], p[2] - p[0] * cx + p[1] * cy, p[1], 1.0 + p[0], p[3] - p[1] * cx - p[0] * cy, 0.0, 0.0, 1.0]);
    Some(start.mul(&s))
}

/// Area of the quad `h` maps the `w × h` frame's corners to.
fn quad_area(hm: &Homography, w: f64, h: f64) -> f64 {
    let c = [Point::new(0.0, 0.0), Point::new(w, 0.0), Point::new(w, h), Point::new(0.0, h)].map(|p| hm.apply(p));
    let mut s = 0.0;
    for i in 0..4 {
        let (a, b) = (c[i], c[(i + 1) % 4]);
        s += a.x * b.y - b.x * a.y;
    }
    s.abs() / 2.0
}

/// `h` scaled so its last coefficient is 1 (an exact identity stays one).
fn normalise(h: &Homography) -> Homography {
    let m = h.0;
    if m[8].abs() < 1e-12 || !m[8].is_finite() {
        return *h;
    }
    let mut r = m.map(|v| v / m[8]);
    // round-off from composing a frame's homography with its own inverse
    let id = Homography::IDENTITY.0;
    if r.iter().zip(id).all(|(a, b)| (a - b).abs() < 1e-12) {
        r = id;
    }
    Homography(r)
}

/// Square-root encoded luminance, 0..1 of `clip` (after `gain`).
fn encode_luma(img: &Rgb32f, clip: f32, gain: f32) -> Plane {
    let inv = 1.0 / clip.max(1e-6);
    img.map(|c| (luma(c) * gain * inv).clamp(0.0, 1.0).sqrt())
}

/// Noise σ of an encoded plane (Immerkær's 3 × 3 operator, median of its absolute response over sampled pixels away
/// from black and clipped ones).
fn noise_sigma(e: &Plane) -> f32 {
    let (w, h) = (e.width, e.height);
    if w < 3 || h < 3 {
        return 0.0;
    }
    let step = ((w * h) / 400_000).max(1);
    let mut v: Vec<f32> = (0..(w - 2) * (h - 2))
        .into_par_iter()
        .step_by(step)
        .filter_map(|k| {
            let (x, y) = (k % (w - 2) + 1, k / (w - 2) + 1);
            let g = |dx: isize, dy: isize| e.data[(y as isize + dy) as usize * w + (x as isize + dx) as usize];
            let mut lo = f32::MAX;
            let mut hi = 0f32;
            for dy in -1..=1 {
                for dx in -1..=1 {
                    let s = g(dx, dy);
                    lo = lo.min(s);
                    hi = hi.max(s);
                }
            }
            if lo <= 0.0 || hi >= 0.999 {
                return None;
            }
            let r = g(-1, -1) + g(1, -1) + g(-1, 1) + g(1, 1) - 2.0 * (g(0, -1) + g(-1, 0) + g(1, 0) + g(0, 1)) + 4.0 * g(0, 0);
            Some(r.abs())
        })
        .collect();
    if v.is_empty() {
        return 0.0;
    }
    let mid = v.len() / 2;
    v.select_nth_unstable_by(mid, f32::total_cmp);
    // |r| of Gaussian noise has median 0.6745 σᵣ, and σᵣ = 6 σ for this operator
    v[mid] / 0.6745 / 6.0
}

/// The band-pass filters of [`BANDS`] on `e`: `(inner blur or e) − outer blur`.
fn bands(e: &Plane) -> [Plane; 3] {
    let g1 = gaussian(e, BANDS[0].1);
    let g2 = gaussian(e, BANDS[1].1);
    let g4 = gaussian(e, BANDS[2].1);
    [e.zip_map(&g1, |a, b| a - b), g1.zip_map(&g2, |a, b| a - b), g2.zip_map(&g4, |a, b| a - b)]
}

/// The squared norms of the band filters of [`bands`], measured on an impulse through the same filters: the energy
/// each band gives white noise of unit σ.
fn band_norms() -> [f32; 3] {
    let s = 49usize;
    let mut imp = Plane::new(s, s);
    imp.data[(s / 2) * s + s / 2] = 1.0;
    let b = bands(&imp);
    [0, 1, 2].map(|k| b[k].data.iter().map(|v| v * v).sum::<f32>())
}

/// The energy of each band for white noise of σ = `noise`, plus the quantisation floor.
fn band_floors(noise: f32) -> [f32; 3] {
    let var = noise * noise + QUANT * QUANT;
    band_norms().map(|n| n * var)
}

/// Whether a work image shows texture above its noise: in its middle band, the 99th percentile of the energy is
/// more than 25 times (5 σ) what its noise gives. Pure noise reaches about 6.6 times there; a few object outlines
/// covering 1 % of the picture are texture enough to align by.
fn textured(work: &Plane) -> bool {
    let b = gaussian(work, BANDS[1].0.max(0.5)).zip_map(&gaussian(work, BANDS[1].1), |a, b| a - b);
    let noise = noise_sigma(work);
    let floor = band_floors(noise)[1];
    let mut e: Vec<f32> = b.data.iter().map(|v| v * v).collect();
    if e.is_empty() {
        return false;
    }
    let k = e.len() * 99 / 100;
    e.select_nth_unstable_by(k, f32::total_cmp);
    e[k] > 25.0 * floor
}

/// One frame ready for both passes.
struct Prepared {
    /// Square-root encoded RGB (0..1 of the reference clip), filled outside the covered area.
    values: Buf,
    /// The focus measure (signal-to-noise energy above the noise's own, ≥ 0), filled where it is no evidence.
    measure: Plane,
    /// 0..1: inside the covered area, 0 outside it, feathered at its edge.
    feather: Plane,
    /// The encoded luminance blurred with [`LOW_SIGMA`]: what blur leaves of the frame.
    low: Plane,
    /// Brightest value (linear, reference units) the frame can hold.
    top: f32,
}

/// Frame `i`, turned like the stack's first frame, read again after the first pass: it must still have the size
/// `size` it had then (a file can change on disk between reads), or the merge fails naming it.
fn load<'a>(
    frames: &'a dyn FocusFrames,
    i: usize,
    orientation: Option<lightcraft_geom::Orientation>,
    size: (usize, usize),
) -> Result<Cow<'a, Frame>> {
    let f = frames.frame(i)?;
    let f = match orientation {
        Some(o) => oriented(f, o),
        None => f,
    };
    let (w, h) = (f.width(), f.height());
    if (w, h) != size || w.checked_mul(h) != Some(f.image.data.len()) {
        return Err(MergeError::Mismatch(format!(
            "{} changed while the focus stack was merged: it is {w} × {h} now, {} × {} when first read",
            frames.name(i),
            size.0,
            size.1
        )));
    }
    Ok(f)
}

fn prepare(f: &Frame, al: &Alignment, gain: f32, clip_ref: f32, floors: &[f32; 3]) -> Prepared {
    let (w, h) = (f.width(), f.height());
    let clip = f.clip;
    let top = f.image.data.par_iter().map(|c| c[0].max(c[1]).max(c[2])).reduce(|| 0.0, f32::max).max(clip);
    let (img, cover) = if al.h == Homography::IDENTITY {
        (Cow::Borrowed(&f.image), None)
    } else {
        let (img, v) = warp_clamped(&f.image, &al.h);
        (Cow::Owned(img), Some(v))
    };
    let covered = |q: usize| cover.as_ref().is_none_or(|v| v[q]);
    // clipped pixels of this frame (any channel near its clip), and the uncovered border
    let clip_t = 0.95 * clip;
    let bad = Plane::from_fn(w, h, |x, y| {
        let q = y * w + x;
        let c = img.data[q];
        if !covered(q) || c[0].max(c[1]).max(c[2]) >= clip_t { 1.0 } else { 0.0 }
    });
    let bad = if bad.data.iter().any(|v| *v > 0.0) { Some(max_filter(&bad, NO_EVIDENCE_RADIUS)) } else { None };

    // encoded values, filled outside the covered area
    let inv = gain / clip_ref;
    let mut values = Buf::new(w, h, 3);
    values.data.par_chunks_mut(3).zip(img.data.par_iter()).for_each(|(o, c)| {
        for k in 0..3 {
            o[k] = (c[k] * inv).max(0.0).sqrt();
        }
    });
    drop(img);
    let feather = match &cover {
        None => Plane::filled(w, h, 1.0),
        Some(v) => {
            let wgt: Vec<f32> = v.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect();
            push_pull(&mut values, &wgt);
            let m = Plane { width: w, height: h, data: wgt };
            let s = gaussian(&m, FEATHER);
            Plane {
                width: w,
                height: h,
                data: s.data.iter().zip(&m.data).map(|(b, m)| if *m > 0.0 { smoothstep(0.5, 0.95, *b) } else { 0.0 }).collect(),
            }
        }
    };
    // luminance for the measure, from the filled values
    let e = Plane {
        width: w,
        height: h,
        data: values.data.par_chunks(3).map(|c| luma([c[0] * c[0], c[1] * c[1], c[2] * c[2]]).max(0.0).sqrt().min(1.0)).collect(),
    };
    let low = gaussian(&e, LOW_SIGMA);
    let mut measure = focus_measure(&e, floors);
    if let Some(bad) = &bad {
        let wgt: Vec<f32> = bad.data.iter().map(|b| if *b > 0.0 { 0.0 } else { 1.0 }).collect();
        let mut lb = Buf { w, h, c: 1, data: measure.data.iter().map(|s| s.ln_1p()).collect() };
        push_pull(&mut lb, &wgt);
        measure.data = lb.data.iter().map(|v| v.exp_m1().max(0.0)).collect();
    }
    Prepared { values, measure, feather, low, top: top * gain }
}

/// The focus measure of an encoded luminance plane: Σ over bands of windowed energy / noise energy, minus what noise
/// alone gives (one per band), floored at 0.
fn focus_measure(e: &Plane, floors: &[f32; 3]) -> Plane {
    // one band at a time, so only two blurred copies are alive at once
    let mut sum = Plane::new(e.width, e.height);
    let mut add = |band: Plane, k: usize| {
        let energy = gaussian(&band.map(|v| v * v), BANDS[k].2);
        let inv = 1.0 / floors[k].max(1e-20);
        sum.data.par_iter_mut().zip(energy.data.par_iter()).for_each(|(s, v)| *s += v * inv);
    };
    let g1 = gaussian(e, BANDS[0].1);
    add(e.zip_map(&g1, |a, b| a - b), 0);
    let g2 = gaussian(e, BANDS[1].1);
    add(g1.zip_map(&g2, |a, b| a - b), 1);
    drop(g1);
    let g4 = gaussian(e, BANDS[2].1);
    add(g2.zip_map(&g4, |a, b| a - b), 2);
    drop((g2, g4));
    sum.map_in_place(|v| (v - BANDS.len() as f32).max(0.0));
    sum
}

/// [`align::warp`] (Lanczos-3, `out(p) = img(h(p))`, and where `h(p)` falls inside `img`) with each sample held
/// within the range of the four source pixels around it: Lanczos rings next to a clipped highlight, and a ring on
/// the frame that is sharpest there would stay in the result.
fn warp_clamped(img: &Rgb32f, hm: &Homography) -> (Rgb32f, Vec<bool>) {
    let (w, h) = (img.width, img.height);
    let mut out = Rgb32f::new(w, h);
    let mut valid = vec![false; w * h];
    if w == 0 || h == 0 {
        return (out, valid);
    }
    out.data.par_chunks_mut(w).zip(valid.par_chunks_mut(w)).enumerate().for_each(|(y, (row, vrow))| {
        for x in 0..w {
            let q = hm.apply(Point::new(x as f64 + 0.5, y as f64 + 0.5));
            let (sx, sy) = (q.x as f32, q.y as f32);
            if !(sx >= 0.0 && sy >= 0.0 && sx <= w as f32 && sy <= h as f32) {
                continue;
            }
            let v = img.sample_lanczos3(sx, sy);
            let (x0, y0) = ((sx - 0.5).floor() as isize, (sy - 0.5).floor() as isize);
            let mut lo = [f32::MAX; 3];
            let mut hi = [f32::MIN; 3];
            for (dx, dy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                let p = img.get_clamped(x0 + dx, y0 + dy);
                for c in 0..3 {
                    lo[c] = lo[c].min(p[c]);
                    hi[c] = hi[c].max(p[c]);
                }
            }
            row[x] = [0, 1, 2].map(|c| v[c].clamp(lo[c], hi[c]));
            vrow[x] = true;
        }
    });
    (out, valid)
}

/// `b` grown to `cw × ch` by repeating its last row and column.
fn pad(b: Buf, cw: usize, ch: usize) -> Buf {
    if b.w == cw && b.h == ch || b.w == 0 || b.h == 0 {
        return b;
    }
    let mut out = Buf::new(cw, ch, b.c);
    let c = b.c;
    out.data.par_chunks_mut(cw * c).enumerate().for_each(|(y, row)| {
        let src = &b.data[y.min(b.h - 1) * b.w * c..][..b.w * c];
        for x in 0..cw {
            let sx = x.min(b.w - 1);
            row[x * c..x * c + c].copy_from_slice(&src[sx * c..sx * c + c]);
        }
    });
    out
}

/// Pyramid levels for the blend: as many as keep the coarsest level at least 16 pixels, at most 8.
fn pyramid_levels(w: usize, h: usize) -> usize {
    let mut l = 0;
    while l < 8 && (w.min(h) >> (l + 1)) >= 16 {
        l += 1;
    }
    l
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn noise_estimate_finds_added_noise_on_a_smooth_ramp() {
        let mut s = 1u64;
        let mut rnd = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let sigma = 0.01;
        // uniform noise of width a has σ = a / √12
        let a = sigma * 12f32.sqrt();
        let p = Plane::from_fn(300, 200, |x, y| 0.3 + 0.001 * x as f32 + 0.0005 * y as f32);
        let mut q = p.clone();
        q.data.iter_mut().for_each(|v| *v += a * rnd());
        let est = noise_sigma(&q);
        assert!((est - sigma).abs() < 0.25 * sigma, "estimated {est}, added {sigma}");
        assert!(noise_sigma(&p) < 0.1 * sigma);
    }

    #[test]
    fn measure_prefers_the_sharper_copy_and_reads_flat_noise_as_no_evidence() {
        let tex = |x: usize, y: usize| 0.4 + 0.2 * ((x as f32 * 0.9).sin() * (y as f32 * 0.7).cos());
        let sharp = Plane::from_fn(128, 96, tex);
        let soft = gaussian(&sharp, 2.5);
        let floors = band_floors(0.005);
        let (ms, mb) = (focus_measure(&sharp, &floors), focus_measure(&soft, &floors));
        let c = 48 * 128 + 64;
        assert!(ms.data[c] > 10.0 * (mb.data[c] + 1.0), "{} vs {}", ms.data[c], mb.data[c]);
        let flat = focus_measure(&Plane::filled(64, 64, 0.5), &floors);
        assert!(flat.data.iter().all(|v| *v == 0.0));
    }
}
