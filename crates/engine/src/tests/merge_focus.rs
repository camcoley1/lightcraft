//! Focus Stack (`merge.focus`) through the command layer: a generated focus stack on disk (a textured scene blurred by
//! depth, with its known sharp original, `lightcraft_merge::synth::focus_stack_dngs`) → a linear DNG next to the
//! first photo, imported and selected, sharper than every photo of the stack; the refusals before anything is read;
//! cancel at every stage; memory that does not grow with the number of photos.

use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use lightcraft_catalog::PhotoId;
use lightcraft_merge::synth::{FocusStack, FocusStackSpec, focus_stack_dngs};
use lightcraft_raster::Rgb32f;
use serde_json::json;

use crate::Session;

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("lc-focus-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Write `dngs` as `focus-<k>.dng` into `dir`, returning the paths.
fn write(dir: &std::path::Path, dngs: Vec<Vec<u8>>) -> Vec<String> {
    dngs.into_iter()
        .enumerate()
        .map(|(k, b)| {
            let p = dir.join(format!("focus-{k}.dng"));
            std::fs::write(&p, b).unwrap();
            p.to_string_lossy().to_string()
        })
        .collect()
}

fn import(s: &mut Session, paths: &[String]) -> Vec<u64> {
    let r = s.execute("library.import", &json!({"paths": paths})).unwrap();
    let ids: Vec<u64> = r["imported"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    // in the order of the paths
    let mut by_path: Vec<(usize, u64)> = ids
        .iter()
        .map(|id| {
            let p = s.catalog.photo(PhotoId(*id)).unwrap();
            let lightcraft_catalog::Source::File { path } = &p.source else { panic!("not a file") };
            (paths.iter().position(|q| q == path).unwrap(), *id)
        })
        .collect();
    by_path.sort();
    by_path.into_iter().map(|(_, id)| id).collect()
}

/// A small generated stack on disk, imported: (session, dir, ids, the stack with its truth).
fn stack(tag: &str, spec: &FocusStackSpec) -> (Session, std::path::PathBuf, Vec<u64>, FocusStack) {
    let dir = temp_dir(tag);
    let (dngs, s) = focus_stack_dngs(spec).unwrap();
    let paths = write(&dir, dngs);
    let mut session = Session::new().with_fs();
    let ids = import(&mut session, &paths);
    assert_eq!(ids.len(), spec.frames);
    (session, dir, ids, s)
}

/// Border left out of the comparison (shifts and breathing leave it to fewer frames), as in the merge's own tests.
const M: usize = 12;

/// B5a's measure: mean absolute error of square-root encoded RGB against the known sharp original, over the
/// picture less a border.
fn error(img: &Rgb32f, s: &FocusStack) -> f64 {
    let (w, h) = (s.truth.width, s.truth.height);
    assert_eq!((img.width, img.height), (w, h), "the merge keeps the stack's size");
    let (mut sum, mut n) = (0f64, 0usize);
    for y in M..h - M {
        for x in M..w - M {
            let (a, t) = (img.get(x, y), s.truth.get(x, y));
            sum += (0..3).map(|c| (a[c].clamp(0.0, 1.0).sqrt() - t[c].sqrt()).abs() as f64).sum::<f64>() / 3.0;
            n += 1;
        }
    }
    sum / n as f64
}

/// Files in `dir` other than the stack's own photos.
fn others(dir: &std::path::Path) -> Vec<String> {
    let mut v: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| !(n.starts_with("focus-") && n.ends_with(".dng") && !n.contains("Focus")))
        .collect();
    v.sort();
    v
}

fn ids_of(ids: &[u64]) -> Vec<PhotoId> {
    ids.iter().copied().map(PhotoId).collect()
}

#[test]
fn a_focus_stack_merges_into_a_dng_sharper_than_every_photo() {
    let spec = FocusStackSpec::new(480, 360, 5);
    let (mut s, dir, ids, truth) = stack("merge", &spec);
    // preview: rendered PNG, nothing added
    let png = dir.join("preview.png");
    let pv = s.execute("merge.focus", &json!({"ids": ids, "preview": true, "previewPath": png})).unwrap();
    assert!(png.exists() && pv["previewSize"][0].as_u64().unwrap() > 100, "{pv}");
    assert_eq!(s.catalog.photos().count(), ids.len());
    // the full-size merge
    let undo_before = s.undo.len();
    let r = s.execute("merge.focus", &json!({"ids": ids, "autoSettings": false})).unwrap();
    let path = r["path"].as_str().unwrap().to_string();
    assert!(path.ends_with("focus-0-Focus.dng"), "{path}");
    assert_eq!(r["reused"].as_bool(), Some(false));
    assert_eq!(r["aligned"].as_bool(), Some(true), "{r}");
    assert_eq!(r["alignment"].as_array().map(Vec::len), Some(ids.len()));
    // the nearest photo is the most magnified, so it is the reference (its geometry is the truth's)
    assert_eq!(r["reference"].as_u64(), Some(ids[0]), "{r}");
    let shares: f64 = r["sharpest"].as_array().unwrap().iter().map(|v| v["share"].as_f64().unwrap()).sum();
    assert!(shares > 0.5 && shares <= 1.0 + 1e-9, "most pixels have a sharpest photo: {r}");
    assert!(r["memory"]["needBytes"].as_u64().unwrap() < r["memory"]["budgetBytes"].as_u64().unwrap());
    let id = PhotoId(r["id"].as_u64().unwrap());
    let p = s.catalog.photo(id).unwrap().clone();
    assert_eq!((p.width, p.height), (480, 360));
    assert_eq!(p.kind, lightcraft_catalog::MediaKind::Raw);
    assert_eq!(s.selection.active, Some(id));
    // the DNG opens again, and is sharper than every photo of the stack (each in the truth's geometry, the best it
    // could be), by B5a's measure
    let bytes = std::fs::read(&path).unwrap();
    let back = lightcraft_merge::load_frame(&bytes, None, false).unwrap();
    let merged = error(&back.image, &truth);
    let photos: Vec<f64> = truth.registered.iter().map(|f| error(f, &truth)).collect();
    eprintln!("focus stack error: merged {merged:.4}, photos {photos:.4?}");
    assert!(photos.iter().all(|e| merged < *e), "merged {merged} against {photos:?}");
    assert!(s.render_now(id, 256, 256).is_ok(), "the library renders it");
    // undo takes the import back (the file stays, as for every merge), redo brings it back
    assert!(s.undo.len() > undo_before);
    s.execute("edit.undo", &json!({})).unwrap();
    assert!(s.catalog.photo(id).is_none_or(|p| p.deleted), "undo removes the merged photo from the library");
    assert_eq!(s.catalog.photos().filter(|p| !p.deleted).count(), ids.len());
    s.execute("edit.redo", &json!({})).unwrap();
    assert!(s.catalog.photo(id).is_some_and(|p| !p.deleted), "redo adds it again");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn a_focus_stack_is_refused_before_anything_is_read() {
    let spec = FocusStackSpec::new(160, 120, 3);
    let (mut s, dir, ids, _) = stack("refuse", &spec);
    let refused = |s: &mut Session, ids: &[u64]| s.execute("merge.focus", &json!({"ids": ids})).unwrap_err().to_string();
    // fewer than two photos
    let e = refused(&mut s, &ids[..1]);
    assert!(e.contains("at least 2"), "{e}");
    // a photo of another size
    let small = lightcraft_merge::synth::focus_stack_dngs(&FocusStackSpec::new(120, 90, 2)).unwrap().0;
    let other = dir.join("other-size.dng");
    std::fs::write(&other, &small[0]).unwrap();
    let other_id = import(&mut s, &[other.to_string_lossy().to_string()])[0];
    let e = refused(&mut s, &[ids[0], ids[1], other_id]);
    assert!(e.contains("same size") && e.contains("other-size.dng"), "{e}");
    // a photo from another camera (same size): blended pixel by pixel in one camera's colour, so refused
    let frame = lightcraft_merge::load_frame(&std::fs::read(dir.join("focus-2.dng")).unwrap(), None, false).unwrap();
    let mut meta = frame.metadata.clone();
    meta.model = Some("Another Camera".into());
    let dng = lightcraft_merge::write_linear_dng(&frame.image, &frame.color, frame.orientation, &meta, 0.0, lightcraft_merge::DngSamples::U16, &[])
        .unwrap();
    let camera = dir.join("other-camera.dng");
    std::fs::write(&camera, dng).unwrap();
    let camera_id = import(&mut s, &[camera.to_string_lossy().to_string()])[0];
    let e = refused(&mut s, &[ids[0], ids[1], camera_id]);
    assert!(e.contains("one camera") && e.contains("other-camera.dng") && e.contains("Another Camera"), "{e}");
    // a file that is gone
    let gone = dir.join("focus-1.dng");
    let away = dir.join("focus-1.away");
    std::fs::rename(&gone, &away).unwrap();
    let e = refused(&mut s, &ids);
    assert!(e.contains("could not read") && e.contains("focus-1.dng"), "{e}");
    std::fs::rename(&away, &gone).unwrap();
    // more photos than a focus stack takes: refused before any is read
    let (kind, finish) = crate::merge::parse("merge.focus", &json!({})).unwrap();
    let many: Vec<PhotoId> = (0..lightcraft_merge::focus::MAX_FRAMES + 1).map(|k| PhotoId(ids[k % ids.len()])).collect();
    let mut job = s.plan_merge(kind.clone(), finish.clone(), &ids_of(&ids), false).unwrap();
    job.sources = many.iter().map(|id| (*id, job.sources.iter().find(|(p, _)| p == id).unwrap().1.clone())).collect();
    let reads = Arc::new(AtomicUsize::new(0));
    let (inner, counter) = (job.read.clone(), reads.clone());
    job.read = Arc::new(move |path: &str| {
        counter.fetch_add(1, Ordering::Relaxed);
        inner(path)
    });
    let e = job.run(&|_, _| true).err().unwrap_or_default();
    assert!(e.contains("at most 100 photos"), "{e}");
    assert_eq!(reads.load(Ordering::Relaxed), 0, "nothing read");
    // a stack that would not fit in the merge's memory: refused, naming what it needs, before any photo is read;
    // without the library's size, at the first photo's real size, after that one photo only
    let mut job = s.plan_merge(kind, finish, &ids_of(&ids), false).unwrap();
    job.room = 1e6;
    let (inner, counter) = (job.read.clone(), reads.clone());
    job.read = Arc::new(move |path: &str| {
        counter.fetch_add(1, Ordering::Relaxed);
        inner(path)
    });
    let e = job.run(&|_, _| true).err().unwrap_or_default();
    assert!(e.contains("not enough memory for this focus stack") && e.contains("3 photos") && e.contains("MB"), "{e}");
    assert_eq!(reads.load(Ordering::Relaxed), 0, "refused with the library's size, nothing read");
    job.size = None;
    let e = job.run(&|_, _| true).err().unwrap_or_default();
    assert!(e.contains("not enough memory for this focus stack"), "{e}");
    assert_eq!(reads.load(Ordering::Relaxed), 1, "refused at the first photo's real size");
    // the command refuses a stack larger than this computer's merge memory before starting
    let need = crate::merge::focus_need(60_000, 40_000, 3) as f64;
    assert!(crate::merge::check_focus_memory(60_000, 40_000, 3, need - 1.0).is_err());
    assert!(crate::merge::check_focus_memory(60_000, 40_000, 3, need).is_ok());
    assert!(crate::merge::check_focus_memory(60_000, 40_000, 3, f64::NAN).is_err(), "an unknown budget holds nothing");
    assert_eq!(others(&dir), vec!["other-camera.dng".to_string(), "other-size.dng".to_string()], "no refusal wrote a file");
    assert_eq!(s.catalog.photos().filter(|p| p.file_name.contains("Focus")).count(), 0, "nor added a photo");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A photo that does not show the stack's scene can't be aligned: the merge fails, naming it, and adds nothing. A
/// file that opens but isn't a photo fails the merge naming it.
#[test]
fn a_photo_that_cannot_be_aligned_or_read_fails_the_merge_by_name() {
    let spec = FocusStackSpec::new(320, 240, 3);
    let (mut s, dir, ids, _) = stack("unaligned", &spec);
    let before = s.catalog.photos().count();
    // another scene, same camera and size
    let frame = lightcraft_merge::load_frame(&std::fs::read(dir.join("focus-1.dng")).unwrap(), None, false).unwrap();
    let other = lightcraft_merge::synth::pano_views(320, 240, 300.0, &[40.0]).unwrap().remove(0);
    let dng =
        lightcraft_merge::write_linear_dng(&other, &frame.color, frame.orientation, &frame.metadata, 0.0, lightcraft_merge::DngSamples::U16, &[])
            .unwrap();
    let stranger = dir.join("stranger.dng");
    std::fs::write(&stranger, dng).unwrap();
    let stranger_id = import(&mut s, &[stranger.to_string_lossy().to_string()])[0];
    let e = s.execute("merge.focus", &json!({"ids": [ids[0], ids[1], ids[2], stranger_id]})).unwrap_err().to_string();
    assert!(e.contains("stranger.dng"), "the photo is named: {e}");
    assert!(!e.contains("focus-0.dng") && !e.contains("focus-2.dng"), "only it: {e}");
    // a file that opens but does not decode
    std::fs::write(dir.join("focus-2.dng"), b"not a photo").unwrap();
    let e = s.execute("merge.focus", &json!({"ids": ids})).unwrap_err().to_string();
    assert!(e.contains("focus-2.dng"), "{e}");
    assert_eq!(s.catalog.photos().count(), before + 1, "nothing added");
    assert_eq!(others(&dir), vec!["stranger.dng".to_string()], "no DNG left behind");
    let _ = std::fs::remove_dir_all(&dir);
}

/// A cancel at any stage (reading, aligning, measuring, blending, writing) ends the merge with "cancelled", and
/// nothing is written or added.
#[test]
fn cancelling_a_focus_stack_at_every_stage_leaves_nothing_behind() {
    let spec = FocusStackSpec::new(240, 180, 3);
    let (s, dir, ids, _) = stack("cancel", &spec);
    let (kind, finish) = crate::merge::parse("merge.focus", &json!({})).unwrap();
    let job = s.plan_merge(kind, finish, &ids_of(&ids), false).unwrap();
    // the stages a whole run goes through, and the call at which each starts
    let calls = std::sync::Mutex::new(Vec::<String>::new());
    let out = job.run(&|_, stage| {
        calls.lock().unwrap().push(stage.to_string());
        true
    });
    assert!(out.is_ok(), "{:?}", out.err());
    let calls = calls.into_inner().unwrap();
    let mut firsts: Vec<(usize, String)> = Vec::new();
    for (k, stage) in calls.iter().enumerate() {
        if !firsts.iter().any(|(_, s)| s == stage) {
            firsts.push((k, stage.clone()));
        }
    }
    let names: Vec<&str> = firsts.iter().map(|(_, s)| s.as_str()).collect();
    for stage in ["Reading photos", "Aligning", "Measuring sharpness", "Blending", "Writing DNG"] {
        assert!(names.contains(&stage), "{stage} in {names:?}");
    }
    // at the first call of each stage, and in the middle of it
    let mut at: Vec<usize> = firsts.iter().map(|(k, _)| *k).collect();
    at.extend(firsts.windows(2).map(|w| (w[0].0 + w[1].0) / 2));
    for k in at.into_iter().filter(|k| calls.get(*k).is_some_and(|s| s != "Done")) {
        let n = AtomicUsize::new(0);
        let r = job.run(&|_, _| n.fetch_add(1, Ordering::Relaxed) < k);
        assert_eq!(r.err().as_deref(), Some("cancelled"), "cancelled at call {k} ({})", calls[k]);
    }
    assert_eq!(others(&dir), Vec::<String>::new(), "nothing written");
    assert!(s.catalog.photos().all(|p| !p.file_name.contains("Focus")), "nothing added");
    let _ = std::fs::remove_dir_all(&dir);
}

/// The environment variable that turns [`focus_merge_memory_probe`] into a measurement, run in a child process by
/// [`focus_memory_does_not_grow_with_the_number_of_photos`]: `dir,frames`.
const PROBE: &str = "LIGHTCRAFT_FOCUS_ENGINE_PROBE";

fn status_kb(key: &str) -> Option<u64> {
    let s = std::fs::read_to_string("/proc/self/status").ok()?;
    s.lines().find(|l| l.starts_with(key))?.split_whitespace().nth(1)?.parse().ok()
}

/// Run by [`focus_memory_does_not_grow_with_the_number_of_photos`] in a child process: import the first `frames`
/// photos of the stack in `dir`, reset the peak resident size, merge them with `merge.focus`, and print the peak
/// above the resident size before the merge. Without the variable it does nothing.
#[test]
fn focus_merge_memory_probe() {
    let Ok(v) = std::env::var(PROBE) else { return };
    let Some((dir, n)) = v.split_once(',') else { panic!("{PROBE}={v}") };
    let n: usize = n.parse().unwrap();
    let paths: Vec<String> = (0..n).map(|k| std::path::Path::new(dir).join(format!("focus-{k}.dng")).to_string_lossy().to_string()).collect();
    let mut s = Session::new().with_fs();
    let ids = import(&mut s, &paths);
    // the import's own previews are not the merge's: the peak is measured from here
    std::fs::write("/proc/self/clear_refs", "5").unwrap();
    let before = status_kb("VmRSS:").unwrap();
    let t0 = std::time::Instant::now();
    let r = s.execute("merge.focus", &json!({"ids": ids, "autoSettings": false})).unwrap();
    let secs = t0.elapsed().as_secs_f64();
    let peak = status_kb("VmHWM:").unwrap();
    let _ = std::fs::remove_file(r["path"].as_str().unwrap());
    println!("FOCUS_ENGINE_PROBE peak_above_start_bytes={} seconds={secs:.2}", peak.saturating_sub(before) * 1024);
}

/// The merge streams the photos from their files: twelve photos peak at less than one more photo's pixels than three
/// do, and below what the merge says it needs ([`crate::merge::focus_need`]), which the refusal is based on.
#[test]
fn focus_memory_does_not_grow_with_the_number_of_photos() {
    if status_kb("VmHWM:").is_none() || std::fs::metadata("/proc/self/clear_refs").is_err() {
        lightcraft_testkit::skip!(System, "peak memory is read from /proc/self/status and reset through /proc/self/clear_refs, which only Linux has");
        return;
    }
    let (w, h) = match std::env::var("LIGHTCRAFT_FOCUS_ENGINE_SIZE").ok().and_then(|v| v.split_once('x').map(|(a, b)| (a.parse(), b.parse()))) {
        Some((Ok(w), Ok(h))) => (w, h),
        _ => (1200usize, 900usize),
    };
    let dir = temp_dir(&format!("memory-{w}x{h}"));
    let mut spec = FocusStackSpec::new(w, h, 12);
    spec.highlights = false;
    write(&dir, focus_stack_dngs(&spec).unwrap().0);
    let peak = |n: usize| -> u64 {
        let exe = std::env::current_exe().unwrap_or_default();
        let out = std::process::Command::new(exe)
            .args(["tests::merge_focus::focus_merge_memory_probe", "--exact", "--nocapture", "--test-threads=1"])
            .env(PROBE, format!("{},{n}", dir.display()))
            // one malloc arena: glibc's per-thread arenas keep freed blocks of their own and would measure the
            // allocator's slack rather than the merge
            .env("MALLOC_ARENA_MAX", "1")
            .output()
            .unwrap_or_else(|e| panic!("could not run the probe: {e}"));
        let text = String::from_utf8_lossy(&out.stdout);
        assert!(out.status.success(), "probe failed: {text}{}", String::from_utf8_lossy(&out.stderr));
        let line = text.lines().find_map(|l| l.split("peak_above_start_bytes=").nth(1)).unwrap_or_default();
        eprintln!("{n} photos: {}", line.trim());
        line.split_whitespace().next().and_then(|v| v.parse().ok()).unwrap_or(u64::MAX)
    };
    let photo = (w * h * 12) as u64;
    let (few, many) = (peak(3), peak(12));
    let need = crate::merge::focus_need(w, h, 12);
    let px = (w * h) as f64;
    eprintln!(
        "peak above start: 3 photos {} MB ({:.0} B/px), 12 photos {} MB ({:.0} B/px); one photo {} MB; focus_need {} MB",
        few >> 20,
        few as f64 / px,
        many >> 20,
        many as f64 / px,
        photo >> 20,
        need >> 20
    );
    assert!(many < few + photo, "12 photos peak {many}, 3 photos {few}");
    assert!(many < need, "peak {many} against the stated need {need}");
    let _ = std::fs::remove_dir_all(&dir);
}
