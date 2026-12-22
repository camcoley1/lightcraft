//! Focus Stack from the command line and over MCP: `synth-merge focus` writes a generated focus stack (known sharp
//! original), `merge focus` merges it into a DNG next to the first photo that opens again and is sharper than every
//! photo of the stack, the refusals exit non-zero with the reason, and MCP's `command_run` does the same.

use std::io::{BufRead, BufReader, Write};
use std::process::{Command, Stdio};

use lightcraft_merge::synth::{FocusStack, FocusStackSpec, focus_stack_dngs};
use serde_json::{Value, json};

use super::binary;

fn dir(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("lightcraft-cli-focus-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn cli(args: &[&str]) -> (bool, String, String) {
    let o = Command::new(binary()).args(args).output().unwrap();
    (o.status.success(), String::from_utf8_lossy(&o.stdout).to_string(), String::from_utf8_lossy(&o.stderr).to_string())
}

/// `synth-merge focus -o DIR`: the stack's files, and the same stack made here (it is deterministic) for its truth.
fn synth(d: &std::path::Path) -> (Vec<String>, FocusStack) {
    let (ok, out, err) = cli(&["synth-merge", "focus", "-o", d.to_str().unwrap()]);
    assert!(ok, "{err}");
    let paths: Vec<String> = out.lines().map(str::to_string).collect();
    let (dngs, stack) = focus_stack_dngs(&FocusStackSpec::new(640, 480, 5)).unwrap();
    assert_eq!(paths.len(), dngs.len(), "{out}");
    for (p, b) in paths.iter().zip(&dngs) {
        assert!(std::fs::read(p).unwrap() == *b, "{p} is the generated stack");
    }
    (paths, stack)
}

/// B5a's measure: mean absolute error of square-root encoded RGB against the sharp original, less a 12 px border.
fn error(img: &lightcraft_raster::Rgb32f, s: &FocusStack) -> f64 {
    let (w, h, m) = (s.truth.width, s.truth.height, 12);
    assert_eq!((img.width, img.height), (w, h));
    let (mut sum, mut n) = (0f64, 0usize);
    for y in m..h - m {
        for x in m..w - m {
            let (a, t) = (img.get(x, y), s.truth.get(x, y));
            sum += (0..3).map(|c| (a[c].clamp(0.0, 1.0).sqrt() - t[c].sqrt()).abs() as f64).sum::<f64>() / 3.0;
            n += 1;
        }
    }
    sum / n as f64
}

/// The merged DNG at `path` opens again and is sharper than every photo of the stack.
fn sharper_than_every_photo(path: &str, stack: &FocusStack) {
    let back = lightcraft_merge::load_frame(&std::fs::read(path).unwrap(), None, false).unwrap();
    let merged = error(&back.image, stack);
    let photos: Vec<f64> = stack.registered.iter().map(|f| error(f, stack)).collect();
    eprintln!("{path}: merged {merged:.4}, photos {photos:.4?}");
    assert!(photos.iter().all(|e| merged < *e), "merged {merged} against {photos:?}");
}

#[test]
fn merge_focus_from_the_command_line_writes_a_sharper_dng_and_refuses_with_the_reason() {
    let d = dir("cli");
    let (paths, stack) = synth(&d);
    let mut args = vec!["merge", "focus", "--no-auto-settings"];
    args.extend(paths.iter().map(String::as_str));
    let (ok, out, err) = cli(&args);
    assert!(ok, "{err}");
    let r: Value = serde_json::from_str(&out).unwrap();
    let path = r["path"].as_str().unwrap();
    assert!(path.ends_with("focus-0-Focus.dng"), "{r}");
    assert_eq!(r["aligned"], true, "{r}");
    sharper_than_every_photo(path, &stack);
    // refusals: one photo; a photo of another size
    let (ok, _, err) = cli(&["merge", "focus", &paths[0]]);
    // (a library of one photo: the command itself is unavailable, and says why)
    assert!(!ok && (err.contains("at least 2") || err.contains("fewer than 2 photos")), "{err}");
    let small = d.join("small.dng");
    std::fs::write(&small, &focus_stack_dngs(&FocusStackSpec::new(160, 120, 2)).unwrap().0[0]).unwrap();
    let (ok, _, err) = cli(&["merge", "focus", &paths[0], &paths[1], small.to_str().unwrap()]);
    assert!(!ok && err.contains("same size") && err.contains("small.dng"), "{err}");
    let focus_files = std::fs::read_dir(&d).unwrap().filter_map(|e| e.ok()).filter(|e| e.file_name().to_string_lossy().contains("Focus")).count();
    assert_eq!(focus_files, 1, "a refusal writes nothing");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn merge_focus_over_mcp() {
    let d = dir("mcp");
    let (paths, stack) = synth(&d);
    let mut child =
        Command::new(binary()).arg("mcp").args(&paths).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null()).spawn().unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = BufReader::new(child.stdout.take().unwrap());
    let mut rpc = |id: u64, method: &str, params: Value| -> Value {
        writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params})).unwrap();
        stdin.flush().unwrap();
        let mut line = String::new();
        stdout.read_line(&mut line).unwrap();
        let v: Value = serde_json::from_str(&line).unwrap();
        assert_eq!(v["id"], id);
        v
    };
    rpc(1, "initialize", json!({"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "cli-test", "version": "0"}}));
    // the command is listed with its parameters
    let list = rpc(2, "tools/call", json!({"name": "command_list", "arguments": {}}));
    assert!(list.to_string().contains("merge.focus"), "{list}");
    let photos = rpc(3, "tools/call", json!({"name": "query_photos", "arguments": {"limit": 10}}));
    let ids: Vec<u64> = photos["result"]["structuredContent"]["photos"].as_array().unwrap().iter().filter_map(|p| p["id"].as_u64()).collect();
    assert_eq!(ids.len(), paths.len(), "{photos}");
    // one photo: refused, with the reason, as a tool error
    let r = rpc(4, "tools/call", json!({"name": "command_run", "arguments": {"id": "merge.focus", "params": {"ids": [ids[0]]}}}));
    assert_eq!(r["result"]["isError"], true, "{r}");
    assert!(r.to_string().contains("at least 2"), "{r}");
    let r = rpc(5, "tools/call", json!({"name": "command_run", "arguments": {"id": "merge.focus", "params": {"ids": ids, "autoSettings": false}}}));
    assert_eq!(r["result"]["isError"], false, "{r}");
    let path = r["result"]["structuredContent"]["path"].as_str().unwrap_or_else(|| panic!("{r}")).to_string();
    drop(stdin);
    assert!(child.wait().unwrap().success());
    assert!(path.ends_with("-Focus.dng"), "{path}");
    sharper_than_every_photo(&path, &stack);
    let _ = std::fs::remove_dir_all(&d);
}
