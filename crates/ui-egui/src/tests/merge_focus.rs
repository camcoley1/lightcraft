//! The Focus Stack dialog (Photo > Photo Merge > Focus Stack…): it opens from the menu on the selected photos, lists
//! them, previews the merge, offers Auto Align from the keyboard, says why a stack is refused (to a screen reader
//! too), and the final merge runs in the activity stack, where a cancel leaves nothing behind.

use std::time::Duration;

use egui::accesskit::{Live, Role, Toggled};
use serde_json::{Value, json};

use crate::headless::Headless;
use crate::state::Dialog;
use crate::{LightcraftApp, Services};

// generous: merges run on worker threads that a busy machine (a full workspace test run) slows a lot
const T: Duration = Duration::from_secs(240);

/// A generated focus stack of `n` DNGs on disk, imported and selected, the window up with AccessKit on.
fn stack(tag: &str, n: usize) -> (Headless, std::path::PathBuf, Vec<u64>) {
    let dir = std::env::temp_dir().join(format!("lc-focus-ui-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let (dngs, _) = lightcraft_merge::synth::focus_stack_dngs(&lightcraft_merge::synth::FocusStackSpec::new(320, 240, n)).unwrap();
    let mut paths = Vec::new();
    for (k, b) in dngs.into_iter().enumerate() {
        let p = dir.join(format!("focus-{k}.dng"));
        std::fs::write(&p, b).unwrap();
        paths.push(p.to_string_lossy().to_string());
    }
    let mut session = lightcraft_engine::Session::new().with_fs();
    let r = session.execute("library.import", &json!({"paths": paths})).unwrap();
    let ids: Vec<u64> = r["imported"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap()).collect();
    session.execute("library.select", &json!({"ids": ids})).unwrap();
    let mut h = Headless::new(LightcraftApp::new(session, Services { png: None, ..Default::default() }), [1300.0, 900.0], 1.0);
    h.view.ctx.enable_accesskit();
    h.settle(T);
    (h, dir, ids)
}

fn tree(h: &Headless) -> Vec<egui::accesskit::Node> {
    h.view.accesskit.as_ref().expect("an accessibility tree").nodes.iter().map(|(_, n)| n.clone()).collect()
}

fn named(nodes: &[egui::accesskit::Node], role: Role, text: &str) -> Option<egui::accesskit::Node> {
    nodes.iter().find(|n| n.role() == role && n.label().or(n.value()).is_some_and(|l| l.contains(text))).cloned()
}

fn key(h: &mut Headless, params: Value) {
    let r = h.request("ui.key", params, T);
    assert_eq!(r["ok"], true, "{r}");
    h.step();
    h.step();
}

/// The registered widget that has the keyboard focus (as `tests::dialog_tab` reads it).
fn focused(h: &Headless) -> Option<String> {
    let id = h.view.ctx.memory(|memory| memory.focused())?;
    let response = h.view.ctx.read_response(id)?;
    if let Some(record) = craft::ui::runtime::focus::focused_rec(&h.view.ctx) {
        if record.stop.part.is_some() || id != record.stop.root || !response.enabled() || !response.has_focus() {
            return None;
        }
        return h.app.widget_hits.iter().find(|(_, hit)| hit.id == record.stop.id).map(|(name, _)| name.clone());
    }
    h.app.widgets.iter().find(|(_, rect)| *rect == response.rect).map(|(name, _)| name.clone())
}

fn dialog_opts(h: &Headless) -> crate::merge::MergeDialog {
    match &h.app.ui.dialog {
        Some(Dialog::Merge { opts }) => opts.clone(),
        other => panic!("no merge dialog: {other:?}"),
    }
}

#[test]
fn the_focus_stack_dialog_opens_from_the_photo_merge_menu_previews_and_works_by_keyboard() {
    let (mut h, dir, _) = stack("dialog", 3);
    let r = h.request("ui.menu.invoke", json!({"id": "dialog.mergeFocus"}), T);
    assert_eq!(r["ok"], true, "{r}");
    assert_eq!(dialog_opts(&h).command, "merge.focus");
    assert!(h.step_until(T, |h| h.app.merge.preview.is_some() && h.app.merge.preview_task.is_none()), "the preview rendered");
    h.settle(T);
    let painted = h.painted_text().join("\n");
    for text in ["Focus Stack Merge Preview", "Auto Align", "Auto Settings", "Create Stack", "3 photos", "focus-0.dng", "focus-2.dng"] {
        assert!(painted.contains(text), "{text} is shown:\n{painted}");
    }
    for text in ["Deghost", "Projection", "Boundary Warp"] {
        assert!(!painted.contains(text), "{text} is an HDR or panorama option:\n{painted}");
    }
    assert!(painted.contains("of memory"), "the memory the merge needs is stated:\n{painted}");
    // what a screen reader gets: the dialog named by its title, the option with its state, the photos by name
    let nodes = tree(&h);
    let title = nodes.iter().find(|n| n.role() == Role::Dialog).and_then(|n| n.label()).expect("a dialog node").to_string();
    assert!(painted.contains(&title), "the dialog is named by its visible title: {title}");
    let align = named(&nodes, Role::CheckBox, "Auto Align").expect("Auto Align is a check box");
    assert_eq!(align.toggled(), Some(Toggled::True));
    assert!(!align.is_disabled());
    assert!(named(&nodes, Role::Label, "focus-1.dng").is_some(), "the photos are listed by name");
    assert!(named(&nodes, Role::Button, "Merge").is_some() && named(&nodes, Role::Button, "Cancel").is_some());
    // by keyboard: Tab reaches Auto Align, Space turns it off, and the preview follows
    let mut reached = false;
    for _ in 0..12 {
        key(&mut h, json!({"key": "Tab"}));
        if focused(&h).as_deref() == Some("check:merge.align") {
            reached = true;
            break;
        }
    }
    assert!(reached, "Tab reaches Auto Align");
    key(&mut h, json!({"key": "Space"}));
    assert!(!dialog_opts(&h).align, "Space turns Auto Align off");
    assert!(h.step_until(T, |h| h.app.merge.preview.as_ref().is_some_and(|p| !p.2.align) && h.app.merge.preview_task.is_none()));
    h.settle(T);
    let nodes = tree(&h);
    assert_eq!(named(&nodes, Role::CheckBox, "Auto Align").and_then(|n| n.toggled()), Some(Toggled::False), "the tree has the new state");
    // Escape closes the dialog, starts nothing and saves nothing
    key(&mut h, json!({"key": "Escape"}));
    h.settle(T);
    assert!(h.app.ui.dialog.is_none());
    assert!(h.app.merge.final_task.is_none() && h.app.session.last_merge.is_empty());
    let _ = std::fs::remove_dir_all(dir);
}

/// The final merge runs in the activity stack and adds the DNG; a cancel there adds and leaves nothing.
#[test]
fn a_final_focus_stack_merges_in_the_background_and_a_cancel_leaves_nothing() {
    let (mut h, dir, ids) = stack("final", 3);
    let before = h.app.session.catalog.len();
    crate::merge::open(&mut h.app, "merge.focus").unwrap();
    let opts = dialog_opts(&h);
    h.app.ui.dialog = None;
    // cancelled from the activity stack
    crate::merge::start_final(&mut h.app, &opts).unwrap();
    h.step();
    let rows = h.app.session.activity.list();
    assert_eq!(rows.len(), 1);
    assert!(rows[0].cancellable);
    h.app.session.activity.cancel(rows[0].id).unwrap();
    assert!(h.step_until(T, |h| h.app.merge.final_task.is_none()));
    assert_eq!(h.app.session.catalog.len(), before, "no photo added");
    assert_eq!(h.app.ui.toast.as_ref().map(|t| t.0.clone()).unwrap_or_default(), "Focus stack merge cancelled");
    let leftover =
        |dir: &std::path::Path| std::fs::read_dir(dir).unwrap().filter_map(|e| e.ok()).any(|e| e.file_name().to_string_lossy().contains("Focus"));
    assert!(!leftover(&dir), "no DNG written");
    // a cancel that comes after the merge's last progress check: what it made is dropped, nothing is written
    crate::merge::start_final(&mut h.app, &opts).unwrap();
    let t = h.app.merge.final_task.as_ref().unwrap();
    let cancel = t.cancel.clone();
    // wait for the worker to finish without letting the UI collect it
    let start = std::time::Instant::now();
    while h.app.merge.final_task.as_ref().is_some_and(|t| t.progress.lock().map(|g| g.0 < 1.0).unwrap_or(true)) && start.elapsed() < T {
        std::thread::sleep(Duration::from_millis(20));
    }
    cancel.store(true, std::sync::atomic::Ordering::Relaxed);
    assert!(h.step_until(T, |h| h.app.merge.final_task.is_none()));
    assert_eq!(h.app.session.catalog.len(), before, "a late cancel adds nothing");
    assert!(!leftover(&dir), "nor writes a DNG");
    // merged
    crate::merge::start_final(&mut h.app, &opts).unwrap();
    assert!(h.step_until(T, |h| h.app.merge.final_task.is_none()));
    let result = h.app.merge.last_result.clone().expect("merged");
    assert_eq!(h.app.session.catalog.len(), before + 1);
    assert!(result["path"].as_str().unwrap().ends_with("focus-0-Focus.dng"), "{result}");
    assert_eq!(h.app.ui.toast.as_ref().map(|t| t.0.clone()).unwrap_or_default(), "Focus stack merge added");
    assert_eq!(h.app.session.last_merge.get("merge.focus").and_then(|v| v["command"].as_str()), Some("merge.focus"));
    assert!(ids.iter().all(|id| h.app.session.catalog.photo(lightcraft_catalog::PhotoId(*id)).is_some()));
    let _ = std::fs::remove_dir_all(dir);
}

/// A stack the merge refuses says why in the dialog as text a screen reader hears (a live region), and Merge keeps
/// the dialog open with the reason instead of closing it in silence.
#[test]
fn a_refused_focus_stack_says_why_in_the_dialog() {
    let (mut h, dir, _) = stack("refused", 2);
    std::fs::remove_file(dir.join("focus-1.dng")).unwrap();
    crate::merge::open(&mut h.app, "merge.focus").unwrap();
    assert!(h.step_until(T, |h| h.app.merge.error.is_some() && h.app.merge.preview_task.is_none()), "the preview is refused");
    h.settle(T);
    let error = h.app.merge.error.clone().unwrap();
    assert!(error.contains("focus-1.dng"), "{error}");
    let nodes = tree(&h);
    // (the photo list names focus-1.dng too: the reason is the label that says it can't be read)
    let said = named(&nodes, Role::Label, "could not read").expect("the reason is a label");
    assert!(said.label().or(said.value()).is_some_and(|l| l.contains("focus-1.dng")), "it names the photo");
    assert_eq!(said.live(), Some(Live::Polite), "and announced");
    assert!(h.painted_text().join("\n").contains("focus-1.dng"));
    // Merge: refused, the dialog stays with the reason
    let dialog = h.app.ui.dialog.clone().unwrap();
    assert!(crate::dialogs::confirm_dialog(&mut h.app, &dialog).is_err());
    let r = h.request("ui.dialog.confirm", json!({}), T);
    h.settle(T);
    assert!(matches!(h.app.ui.dialog, Some(Dialog::Merge { .. })), "still open: {r}");
    assert!(h.app.merge.error.as_deref().is_some_and(|e| e.contains("focus-1.dng")));
    assert!(h.app.merge.final_task.is_none());
    // the dialog's own Merge button: the same
    h.app.merge.error = None;
    let ok = h.app.widgets.iter().find(|(w, _)| w == "button:dialogOk").map(|(_, r)| r.center()).expect("a Merge button");
    h.app.synthetic.push(egui::Event::PointerMoved(ok));
    for pressed in [true, false] {
        h.app.synthetic.push(egui::Event::PointerButton { pos: ok, button: egui::PointerButton::Primary, pressed, modifiers: Default::default() });
    }
    h.settle(T);
    assert!(matches!(h.app.ui.dialog, Some(Dialog::Merge { .. })), "still open after Merge");
    assert!(h.app.merge.error.as_deref().is_some_and(|e| e.contains("focus-1.dng")), "with the reason");
    assert!(h.app.merge.final_task.is_none());
    let _ = std::fs::remove_dir_all(dir);
}
