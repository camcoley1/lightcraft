//! Focus stacking on generated stacks: a textured scene with known depth (a far wall, a ground plane, a box and a
//! disc) is "photographed" focused at several distances, blurred by depth, with focus breathing, handheld shifts,
//! noise and clipped highlights ([`lightcraft_merge::synth::focus_stack`]). The merge is compared with the known
//! sharp original, over the whole picture and in a band around the objects' outlines, against the best single
//! frame and against a plain average.

use std::borrow::Cow;
use std::sync::atomic::{AtomicUsize, Ordering};

use lightcraft_merge::focus::{FLAT, FocusFrames, FocusOptions, FocusResult, merge_focus, working_bytes};
use lightcraft_merge::frame::Frame;
use lightcraft_merge::synth::{FocusStack, FocusStackSpec, focus_stack};
use lightcraft_merge::{MergeError, Result, no_progress};
use lightcraft_raster::Rgb32f;

const W: usize = 480;
const H: usize = 360;
/// Border left out of the comparisons (shifts and breathing leave it to fewer frames).
const M: usize = 12;
/// The merge's error must be at most this share of the best single frame's, overall and at depth edges.
const QUALITY: f64 = 0.75;

fn named(frames: &[Rgb32f]) -> Vec<(String, Frame)> {
    frames.iter().enumerate().map(|(i, f)| (format!("focus-{i}.tif"), Frame::from_linear_rec2020(f.clone(), None))).collect()
}

/// Mean absolute error in square-root encoding (perceptual, and as even across tones as the noise) over the interior,
/// and over the interior's depth-edge band.
fn errors(img: &Rgb32f, s: &FocusStack) -> (f64, f64) {
    let (mut all, mut na, mut band, mut nb) = (0f64, 0usize, 0f64, 0usize);
    for y in M..H - M {
        for x in M..W - M {
            let (a, t) = (img.get(x, y), s.truth.get(x, y));
            let e: f64 = (0..3).map(|c| (a[c].clamp(0.0, 1.0).sqrt() - t[c].sqrt()).abs() as f64).sum::<f64>() / 3.0;
            all += e;
            na += 1;
            if s.edge[y * W + x] {
                band += e;
                nb += 1;
            }
        }
    }
    assert!(nb > 1000, "the edge band has {nb} pixels");
    (all / na as f64, band / nb as f64)
}

fn average(frames: &[Rgb32f]) -> Rgb32f {
    let n = frames.len() as f32;
    Rgb32f::from_fn(W, H, |x, y| {
        let mut s = [0f32; 3];
        for f in frames {
            let p = f.get(x, y);
            for c in 0..3 {
                s[c] += p[c] / n;
            }
        }
        s
    })
}

/// Lowest whole-picture and lowest band error of any single frame (each in the truth's geometry, so neither
/// alignment nor resampling counts against it).
fn best_single(s: &FocusStack) -> (f64, f64) {
    s.registered.iter().map(|f| errors(f, s)).fold((f64::MAX, f64::MAX), |a, b| (a.0.min(b.0), a.1.min(b.1)))
}

/// Whether `img` is clearly better than the best single frame, overall and around depth edges.
fn passes(img: &Rgb32f, s: &FocusStack) -> bool {
    let (all, band) = errors(img, s);
    let (b_all, b_band) = best_single(s);
    all < QUALITY * b_all && band < QUALITY * b_band
}

fn merge(frames: &[Rgb32f]) -> FocusResult {
    let r = merge_focus(&named(frames), &FocusOptions::default(), &no_progress);
    assert!(r.is_ok(), "{:?}", r.as_ref().err());
    r.unwrap_or_else(|_| unreachable!())
}

/// The nearest frame is the most magnified, so the merge keeps the truth's geometry and the errors compare.
fn check_quality(spec: &FocusStackSpec) {
    let s = focus_stack(spec);
    let r = merge(&s.frames);
    assert_eq!(r.reference, 0, "the most magnified frame is the reference");
    let (all, band) = errors(&r.image, &s);
    let (b_all, b_band) = best_single(&s);
    let (a_all, a_band) = errors(&average(&s.registered), &s);
    eprintln!("noise {}: merge {all:.4} / edges {band:.4}; best frame {b_all:.4} / {b_band:.4}; average {a_all:.4} / {a_band:.4}", spec.noise);
    assert!(passes(&r.image, &s), "merge {all:.4} / {band:.4} against the best frame's {b_all:.4} / {b_band:.4}");
    // the same check refuses a plain average of the (perfectly registered) frames
    assert!(!passes(&average(&s.registered), &s), "average {a_all:.4} / {a_band:.4}");
    // around the clipped highlights (sharp in one frame, discs of light in the others) the merge is about as good
    // as the input that shows them best, once resampled the way the merge resampled it: no glow from the discs
    for (hx, hy) in [(0.3, 0.55), (0.12, 0.2), (0.7, 0.4)] {
        let (cx, cy) = ((hx * W as f64) as usize, (hy * H as f64) as usize);
        let around = |img: &Rgb32f| {
            let mut e = 0f64;
            for y in cy - 10..cy + 10 {
                for x in cx - 10..cx + 10 {
                    let (a, t) = (img.get(x, y), s.truth.get(x, y));
                    e += (0..3).map(|c| (a[c].clamp(0.0, 1.0).sqrt() - t[c].sqrt()).abs() as f64).sum::<f64>();
                }
            }
            e / 1200.0
        };
        let best = s.frames.iter().zip(&r.alignments).map(|(f, a)| around(&lightcraft_merge::align::warp(f, &a.h).0)).fold(f64::MAX, f64::min);
        let merged = around(&r.image);
        eprintln!("highlight at ({hx}, {hy}): merge {merged:.4}, best resampled frame {best:.4}");
        assert!(merged < 1.15 * best, "highlight at ({hx}, {hy}): merge {merged:.4}, best resampled frame {best:.4}");
    }
    // the depth map finds the disc (focused in frame 0) and the far wall (frame 5)
    let at = |x: f64, y: f64| r.depth[(y * H as f64) as usize * W + (x * W as f64) as usize];
    assert_eq!(at(0.3, 0.6), 0);
    assert_eq!(at(0.15, 0.15), 5);
}

#[test]
fn focus_stack_beats_the_best_frame_overall_and_at_depth_edges() {
    check_quality(&FocusStackSpec::new(W, H, 6));
}

#[test]
fn a_noisy_focus_stack_still_beats_the_best_frame() {
    let mut spec = FocusStackSpec::new(W, H, 6);
    spec.noise = 0.03;
    spec.breathing = 0.95;
    spec.shift = 5.0;
    check_quality(&spec);
}

#[test]
fn the_result_does_not_depend_on_the_order_of_the_frames() {
    let s = focus_stack(&FocusStackSpec::new(W, H, 5));
    let a = merge(&s.frames);
    let perm = [3usize, 0, 4, 1, 2];
    let shuffled: Vec<Rgb32f> = perm.iter().map(|&i| s.frames[i].clone()).collect();
    let b = merge(&shuffled);
    assert_eq!(perm[b.reference], a.reference);
    assert!(a.image.data == b.image.data, "the pixels differ");
    let mapped: Vec<u16> = b.depth.iter().map(|&d| if d == FLAT { FLAT } else { perm[d as usize] as u16 }).collect();
    assert!(a.depth == mapped, "the depth maps differ");
    for (k, &i) in perm.iter().enumerate() {
        assert_eq!(a.alignments[i].h, b.alignments[k].h);
    }
}

#[test]
fn cancelling_stops_the_merge_at_every_stage() {
    let s = focus_stack(&FocusStackSpec::new(240, 180, 3));
    let frames = named(&s.frames);
    let calls = AtomicUsize::new(0);
    let fractions = std::sync::Mutex::new(Vec::new());
    let all = |f: f32, _: &str| {
        calls.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut v) = fractions.lock() {
            v.push(f);
        }
        true
    };
    assert!(merge_focus(&frames, &FocusOptions::default(), &all).is_ok());
    let total = calls.load(Ordering::Relaxed);
    let seen = fractions.lock().map(|v| v.clone()).unwrap_or_default();
    assert!(seen.windows(2).all(|p| p[1] >= p[0]) && seen.iter().all(|f| (0.0..=1.0).contains(f)), "{seen:?}");
    // a cancel at any call, from the first to the last, ends the merge as cancelled
    for stop in [0, total / 3, 2 * total / 3, total - 1] {
        let n = AtomicUsize::new(0);
        let p = |_: f32, _: &str| n.fetch_add(1, Ordering::Relaxed) < stop;
        assert_eq!(merge_focus(&frames, &FocusOptions::default(), &p).err(), Some(MergeError::Cancelled), "stop at call {stop}");
    }
}

fn err_text(r: Result<FocusResult>) -> (MergeError, String) {
    let e = r.err().unwrap_or(MergeError::Output("the merge succeeded".into()));
    let t = e.to_string();
    (e, t)
}

#[test]
fn a_frame_that_cannot_be_aligned_fails_the_merge_by_name() {
    let s = focus_stack(&FocusStackSpec::new(W, H, 4));
    // another scene
    let mut frames = named(&s.frames);
    let other = lightcraft_merge::synth::pano_views(W, H, 400.0, &[60.0]).unwrap_or_default();
    frames[2].1 = Frame::from_linear_rec2020(other[0].clone(), None);
    let (e, t) = err_text(merge_focus(&frames, &FocusOptions::default(), &no_progress));
    assert!(matches!(e, MergeError::NoOverlap(_)) && t.contains("focus-2.tif") && !t.contains("focus-1.tif"), "{t}");
    // the same scene at 1.4 × the scale: beyond the accepted breathing range
    let mut frames = named(&s.frames);
    let (cx, cy) = (W as f32 / 2.0, H as f32 / 2.0);
    let src = &s.frames[1];
    let zoomed = Rgb32f::from_fn(W, H, |x, y| src.sample_bilinear(cx + (x as f32 + 0.5 - cx) / 1.4, cy + (y as f32 + 0.5 - cy) / 1.4));
    frames[1].1 = Frame::from_linear_rec2020(zoomed, None);
    let (e, t) = err_text(merge_focus(&frames, &FocusOptions::default(), &no_progress));
    assert!(matches!(e, MergeError::NoOverlap(_)) && t.contains("focus-1.tif"), "{t}");
}

#[test]
fn breathing_inside_the_accepted_range_is_followed() {
    let mut spec = FocusStackSpec::new(W, H, 4);
    spec.breathing = 0.92;
    let s = focus_stack(&spec);
    let r = merge(&s.frames);
    // frame 3 shows 0.92 × the reference's scale
    let a = &r.alignments[3].h;
    let p = a.apply(lightcraft_geom::Point::new(W as f64, H as f64 / 2.0));
    let q = a.apply(lightcraft_geom::Point::new(0.0, H as f64 / 2.0));
    let scale = (p.x - q.x) / W as f64;
    assert!((scale - 0.92).abs() < 0.003, "scale {scale}");
}

#[test]
fn mismatched_sizes_one_frame_and_too_many_frames_are_refused() {
    let s = focus_stack(&FocusStackSpec::new(160, 120, 3));
    let mut frames = named(&s.frames);
    frames[1].1.image = frames[1].1.image.crop(0, 0, 150, 120);
    let (e, t) = err_text(merge_focus(&frames, &FocusOptions::default(), &no_progress));
    assert!(matches!(e, MergeError::Mismatch(_)) && t.contains("focus-1.tif"), "{t}");

    let one = named(&s.frames[..1]);
    assert_eq!(merge_focus(&one, &FocusOptions::default(), &no_progress).err(), Some(MergeError::TooFew(1, 2)));

    // refused before any frame is read
    struct Many(AtomicUsize);
    impl FocusFrames for Many {
        fn count(&self) -> usize {
            lightcraft_merge::focus::MAX_FRAMES + 1
        }
        fn name(&self, i: usize) -> String {
            format!("{i}")
        }
        fn frame(&self, _: usize) -> Result<Cow<'_, Frame>> {
            self.0.fetch_add(1, Ordering::Relaxed);
            Err(MergeError::Decode("not read".into()))
        }
    }
    let many = Many(AtomicUsize::new(0));
    let n = lightcraft_merge::focus::MAX_FRAMES;
    assert_eq!(merge_focus(&many, &FocusOptions::default(), &no_progress).err(), Some(MergeError::TooMany(n + 1, n)));
    assert_eq!(many.0.load(Ordering::Relaxed), 0);
}

/// A flat grey with noise, different in each frame.
fn flat_frame(seed: u64) -> Rgb32f {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut g = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let (a, b) = (((s >> 11) as f64 / (1u64 << 53) as f64).max(1e-12), ((s.rotate_left(17) >> 11) as f64 / (1u64 << 53) as f64));
        ((-2.0 * a.ln()).sqrt() * (std::f64::consts::TAU * b).cos()) as f32
    };
    let mut img = Rgb32f::new(200, 150);
    for p in img.data.iter_mut() {
        *p = [0.2 + 0.01 * g(), 0.25 + 0.01 * g(), 0.3 + 0.01 * g()];
    }
    img
}

fn std_dev(img: &Rgb32f, c: usize) -> f64 {
    let n = img.data.len() as f64;
    let m = img.data.iter().map(|p| p[c] as f64).sum::<f64>() / n;
    (img.data.iter().map(|p| (p[c] as f64 - m).powi(2)).sum::<f64>() / n).sqrt()
}

#[test]
fn a_flat_scene_without_texture_merges_by_averaging() {
    let frames: Vec<Rgb32f> = (0..4).map(flat_frame).collect();
    let r = merge_focus(&named(&frames), &FocusOptions::default(), &no_progress);
    let Ok(r) = r else { panic!("{:?}", r.err()) };
    assert!(!r.aligned, "nothing to align by");
    let sharp = r.depth.iter().filter(|&&d| d != FLAT).count();
    // noise alone may push a stray pixel over the flat threshold, never a region
    assert!(sharp * 1000 < r.depth.len(), "no frame is sharper than another: {sharp} pixels say one is");
    // the average of four frames has about half the noise of one
    let (one, merged) = (std_dev(&frames[0], 1), std_dev(&r.image, 1));
    assert!(merged < 0.7 * one, "noise {merged} against one frame's {one}");
    let mean = r.image.data.iter().map(|p| p[1] as f64).sum::<f64>() / r.image.data.len() as f64;
    assert!((mean - 0.25).abs() < 0.005, "mean {mean}");
}

#[test]
fn a_stack_of_identical_frames_gives_that_frame_back() {
    let s = focus_stack(&FocusStackSpec::new(W, H, 3));
    let frames = vec![s.registered[1].clone(); 4];
    let r = merge(&frames);
    let worst = r.image.data.iter().zip(&s.registered[1].data).flat_map(|(a, b)| (0..3).map(move |c| (a[c] - b[c]).abs())).fold(0.0, f32::max);
    assert!(worst < 1e-3, "differs by {worst}");
}

/// Frames made on demand (a shifted, slightly scaled texture), so the source holds none of them; counts the reads.
struct Streamed {
    n: usize,
    w: usize,
    h: usize,
    reads: Vec<AtomicUsize>,
}

impl Streamed {
    fn new(n: usize, w: usize, h: usize) -> Streamed {
        Streamed { n, w, h, reads: (0..n).map(|_| AtomicUsize::new(0)).collect() }
    }
}

impl FocusFrames for Streamed {
    fn count(&self) -> usize {
        self.n
    }
    fn name(&self, i: usize) -> String {
        format!("streamed-{i}")
    }
    fn frame(&self, i: usize) -> Result<Cow<'_, Frame>> {
        self.reads[i].fetch_add(1, Ordering::Relaxed);
        let (dx, dy, k) = (0.7 * i as f32, -0.4 * i as f32, 1.0 - 0.002 * i as f32);
        let (cx, cy) = (self.w as f32 / 2.0, self.h as f32 / 2.0);
        // the coarse pattern keeps its size on the ≤ 1200 px work image the features are found on
        let s = (self.w.max(self.h) as f32 / 1200.0).max(1.0);
        let img = Rgb32f::from_fn(self.w, self.h, |x, y| {
            let (u, v) = (cx + (x as f32 - cx) / k + dx, cy + (y as f32 - cy) / k + dy);
            let (a, b) = (u / s, v / s);
            let t = 0.3
                + 0.12 * (0.31 * a + 1.3 * (0.05 * b).sin()).sin() * (0.27 * b + 1.1 * (0.04 * a).sin()).cos()
                + 0.05 * (0.9 * u).sin() * (0.7 * v).cos();
            [t, 0.9 * t, 0.8 * t]
        });
        Ok(Cow::Owned(Frame::from_linear_rec2020(img, None)))
    }
}

/// The environment variable that turns [`streamed_frames_are_read_a_bounded_number_of_times`] into the memory probe
/// [`memory_does_not_grow_with_the_number_of_frames`] runs in a child process: `frames,width,height`.
const PROBE: &str = "LIGHTCRAFT_FOCUS_MEMORY_PROBE";

fn status_kb(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse().ok()
}

#[test]
fn streamed_frames_are_read_a_bounded_number_of_times() {
    let (n, w, h) = match std::env::var(PROBE).ok().map(|v| v.split(',').filter_map(|p| p.parse().ok()).collect::<Vec<usize>>()) {
        Some(v) if v.len() == 3 => (v[0], v[1], v[2]),
        _ => (4, 320, 240),
    };
    let src = Streamed::new(n, w, h);
    let before = status_kb("VmRSS:");
    let start = std::time::Instant::now();
    let r = merge_focus(&src, &FocusOptions::default(), &no_progress);
    let secs = start.elapsed().as_secs_f64();
    let Ok(r) = r else { panic!("{:?}", r.err()) };
    assert!(r.aligned);
    // each frame: once to align, once to measure, once to blend; the reference once more
    let reads: Vec<usize> = src.reads.iter().map(|a| a.load(Ordering::Relaxed)).collect();
    assert!(reads.iter().enumerate().all(|(i, &c)| c == 3 || (i == r.reference && c == 4)), "{reads:?}");
    if let (Some(b), Some(peak)) = (before, status_kb("VmHWM:")) {
        println!("FOCUS_PROBE peak_above_start_bytes={} seconds={secs:.2}", peak.saturating_sub(b) * 1024);
    }
}

#[test]
fn memory_does_not_grow_with_the_number_of_frames() {
    if status_kb("VmHWM:").is_none() {
        lightcraft_testkit::skip!(System, "peak memory is read from /proc/self/status, which only Linux has");
        return;
    }
    let (w, h) = (1200usize, 900usize);
    let peak = |n: usize| -> u64 {
        let exe = std::env::current_exe().unwrap_or_default();
        let out = std::process::Command::new(exe)
            .args(["focus::streamed_frames_are_read_a_bounded_number_of_times", "--exact", "--nocapture", "--test-threads=1"])
            .env(PROBE, format!("{n},{w},{h}"))
            // one malloc arena: glibc's per-thread arenas keep freed blocks of their own and would measure the
            // allocator's slack rather than the merge
            .env("MALLOC_ARENA_MAX", "1")
            .output();
        let Ok(out) = out else { panic!("could not run the probe") };
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "probe failed: {text}{}", String::from_utf8_lossy(&out.stderr));
        let line = text.lines().find_map(|l| l.split("peak_above_start_bytes=").nth(1)).unwrap_or_default();
        line.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX)
    };
    let frame = (w * h * 12) as u64;
    let (few, many) = (peak(3), peak(12));
    let documented = working_bytes(w, h, 12);
    eprintln!(
        "peak above start: 3 frames {} MB, 12 frames {} MB; one frame {} MB; documented {} MB",
        few >> 20,
        many >> 20,
        frame >> 20,
        documented >> 20
    );
    // nine more frames would add 9 × 13 MB if they were kept; what does grow is each frame's features
    assert!(many < few + frame, "12 frames peak {many}, 3 frames {few}");
    // the documented working set covers what was used, the frame being read included
    assert!(many < documented, "peak {many} against the documented {documented}");
}

/// A source whose frame 1 comes back at another size after its first read (a photo replaced on disk while the merge
/// reads it again).
struct Changing {
    frames: Vec<(String, Frame)>,
    reads: AtomicUsize,
}

impl FocusFrames for Changing {
    fn count(&self) -> usize {
        self.frames.len()
    }
    fn name(&self, i: usize) -> String {
        self.frames[i].0.clone()
    }
    fn frame(&self, i: usize) -> Result<Cow<'_, Frame>> {
        if i == 1 && self.reads.fetch_add(1, Ordering::Relaxed) > 0 {
            let small = Rgb32f::from_fn(W / 2, H / 2, |x, y| self.frames[1].1.image.get(x, y));
            return Ok(Cow::Owned(Frame::from_linear_rec2020(small, None)));
        }
        Ok(Cow::Borrowed(&self.frames[i].1))
    }
}

/// Each frame is read more than once; one that comes back at another size fails the merge naming it instead of
/// being blended at the wrong size (or crashing the merge).
#[test]
fn a_frame_that_changes_size_between_reads_fails_the_merge_by_name() {
    let s = focus_stack(&FocusStackSpec::new(W, H, 3));
    let src = Changing { frames: named(&s.frames), reads: AtomicUsize::new(0) };
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| merge_focus(&src, &FocusOptions::default(), &no_progress)));
    let Ok(r) = r else { panic!("the merge panicked") };
    let (e, t) = err_text(r);
    assert!(matches!(e, MergeError::Mismatch(_)) && t.contains("focus-1.tif"), "{t}");
}
