//! The `vistrum` command: exit codes, graceful stop and restart, the web
//! interface API, and the Model Context Protocol server.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const EXE: &str = env!("CARGO_BIN_EXE_vistrum");

fn workdir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("vistrum_cli_{}_{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// Elastic column under gravity with `cells` layers.
fn column(cells: usize, solve: &str) -> String {
    format!(
        r#"title = "column"
[mesh]
type = "box"
origin = [0.0, 0.0, 0.0]
size = [1.0, 1.0, 10.0]
cells = [1, 1, {cells}]
[settings]
gravity = [0.0, 0.0, -9.81]
[history]
interval = 50
points = [[0.0, 0.0, 10.0]]
[[material]]
name = "soil"
model = "elastic"
density = 2000.0
young = 1.0e8
poisson = 0.25
[[stage]]
name = "gravity"
assign = [{{ material = "soil" }}]
fix = [
  {{ region = {{ z = [0.0, 0.0] }}, dof = "xyz" }},
  {{ region = {{ x = [0.0, 0.0] }}, dof = "x" }},
  {{ region = {{ x = [1.0, 1.0] }}, dof = "x" }},
  {{ region = {{ y = [0.0, 0.0] }}, dof = "y" }},
  {{ region = {{ y = [1.0, 1.0] }}, dof = "y" }},
]
solve = {solve}
"#
    )
}

fn vistrum(dir: &Path, args: &[&str]) -> i32 {
    Command::new(EXE)
        .args(args)
        .current_dir(dir)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .unwrap()
        .code()
        .unwrap()
}

fn run_index(dir: &Path) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(dir.join("run.json")).unwrap()).unwrap()
}

#[test]
fn exit_codes_report_the_outcome() {
    let d = workdir("exit");
    std::fs::write(d.join("ok.toml"), column(20, "{ ratio = 1.0e-5 }")).unwrap();
    std::fs::write(d.join("short.toml"), column(20, "{ ratio = 1.0e-9, max_steps = 20 }")).unwrap();
    std::fs::write(d.join("bad.toml"), "[mesh]\ntype = \"sphere\"\n").unwrap();
    assert_eq!(vistrum(&d, &["check", "ok.toml"]), 0);
    assert_eq!(vistrum(&d, &["check", "bad.toml"]), 1);
    assert_eq!(vistrum(&d, &["run", "ok.toml", "--device", "cpu"]), 0);
    assert_eq!(vistrum(&d, &["run", "short.toml", "--device", "cpu"]), 3);
    assert_eq!(vistrum(&d, &["run", "bad.toml"]), 1);
    assert_eq!(vistrum(&d, &["run", "missing.toml"]), 1);
    let idx = run_index(&d.join("short_out"));
    assert_eq!(idx["stages"][0]["converged"], false);
    assert_eq!(idx["stages"][0]["steps"], 20);
}

#[test]
#[cfg(unix)] // SIGTERM is a POSIX signal
fn sigterm_stops_gracefully_and_the_run_resumes() {
    let d = workdir("stop");
    std::fs::write(d.join("long.toml"), column(80, "{ ratio = 1.0e-9 }")).unwrap();
    let mut child = Command::new(EXE)
        .args(["run", "long.toml", "--device", "cpu", "--progress-json"])
        .current_dir(&d)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    loop {
        let l = lines.next().expect("run ended before reporting progress").unwrap();
        if l.contains("\"event\":\"progress\"") {
            break;
        }
    }
    Command::new("kill")
        .args(["-TERM", &child.id().to_string()])
        .status()
        .unwrap();
    for _ in lines {}
    assert_eq!(child.wait().unwrap().code(), Some(4));
    let out = d.join("long_out");
    let idx = run_index(&out);
    assert_eq!(idx["stages"][0]["converged"], false);
    let stopped_at = idx["stages"][0]["steps"].as_u64().unwrap();
    let hist_rows = std::fs::read_to_string(out.join("history.csv")).unwrap().lines().count();
    // Continue the interrupted stage from its checkpoint.
    let ck = out.join("checkpoints").join("01_gravity");
    let code = vistrum(
        &d,
        &["run", "long.toml", "--device", "cpu", "--restart", ck.to_str().unwrap()],
    );
    assert_eq!(code, 0);
    let idx = run_index(&out);
    assert_eq!(idx["stages"][0]["converged"], true);
    assert!(idx["stages"][0]["steps"].as_u64().unwrap() > stopped_at);
    let rows = std::fs::read_to_string(out.join("history.csv")).unwrap();
    assert!(rows.lines().count() > hist_rows, "history continues");
    assert_eq!(rows.lines().filter(|l| l.starts_with("step")).count(), 1);
}

#[cfg(feature = "server")]
mod server {
    use super::*;
    use std::net::TcpStream;

    struct Server {
        child: std::process::Child,
        addr: String,
    }

    impl Drop for Server {
        fn drop(&mut self) {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }

    fn start(root: &Path) -> Server {
        start_with(root, &["--port", "0"])
    }

    fn start_with(root: &Path, args: &[&str]) -> Server {
        let mut child = Command::new(EXE)
            .args(["serve", "--root"])
            .arg(root)
            .args(args)
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap())
            .read_line(&mut line)
            .unwrap();
        let addr = line
            .split("http://")
            .nth(1)
            .and_then(|s| s.split('/').next())
            .expect("server address")
            .to_string();
        Server { child, addr }
    }

    /// Minimal HTTP/1.1 client: returns the status code and body.
    fn http(s: &Server, method: &str, path: &str, body: &str, host: Option<&str>) -> (u16, Vec<u8>) {
        request(s, method, path, body, &[("Host", host.unwrap_or(&s.addr))])
    }

    fn request(s: &Server, method: &str, path: &str, body: &str, headers: &[(&str, &str)]) -> (u16, Vec<u8>) {
        let mut c = TcpStream::connect(&s.addr).unwrap();
        let ctype = if body.starts_with('{') {
            "application/json"
        } else {
            "text/plain"
        };
        let mut head = String::new();
        if !headers.iter().any(|(k, _)| *k == "Host") {
            head.push_str(&format!("Host: {}\r\n", s.addr));
        }
        for (k, v) in headers {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
        write!(
            c,
            "{method} {path} HTTP/1.1\r\n{head}Connection: close\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        )
        .unwrap();
        let mut raw = Vec::new();
        c.read_to_end(&mut raw).unwrap();
        let split = raw.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        let head = String::from_utf8_lossy(&raw[..split]).to_string();
        let mut data = raw[split + 4..].to_vec();
        if head.to_ascii_lowercase().contains("transfer-encoding: chunked") {
            let mut out = Vec::new();
            let mut i = 0;
            loop {
                let e = i + data[i..].windows(2).position(|w| w == b"\r\n").unwrap();
                let n = usize::from_str_radix(std::str::from_utf8(&data[i..e]).unwrap().trim(), 16).unwrap();
                if n == 0 {
                    break;
                }
                out.extend_from_slice(&data[e + 2..e + 2 + n]);
                i = e + 2 + n + 2;
            }
            data = out;
        }
        let status = head.split_whitespace().nth(1).unwrap().parse().unwrap();
        (status, data)
    }

    fn json(s: &Server, method: &str, path: &str, body: &str) -> serde_json::Value {
        let (code, data) = http(s, method, path, body, None);
        assert!(code < 300, "{method} {path}: {code} {}", String::from_utf8_lossy(&data));
        serde_json::from_slice(&data).unwrap()
    }

    fn wait_job(s: &Server, id: u64) -> String {
        for _ in 0..600 {
            let jobs = json(s, "GET", "/api/jobs", "");
            let j = jobs.as_array().unwrap().iter().find(|j| j["id"] == id).unwrap().clone();
            if j["status"] != "running" {
                return j["status"].as_str().unwrap().to_string();
            }
            std::thread::sleep(std::time::Duration::from_millis(100));
        }
        panic!("job {id} did not finish");
    }

    #[test]
    fn api_edits_runs_and_serves_results() {
        let d = workdir("api");
        std::fs::write(d.join("model.toml"), column(20, "{ ratio = 1.0e-5 }")).unwrap();
        std::fs::write(d.join("long.toml"), column(400, "{ ratio = 1.0e-12 }")).unwrap();
        let s = start(&d);

        let tree = json(&s, "GET", "/api/tree", "");
        assert!(tree.as_array().unwrap().iter().any(|e| e["path"] == "model.toml" && e["kind"] == "model"));

        // Files: read, write, and no access outside the project.
        let (code, text) = http(&s, "GET", "/api/file?path=model.toml", "", None);
        assert_eq!(code, 200);
        assert!(String::from_utf8_lossy(&text).contains("[[stage]]"));
        assert_eq!(http(&s, "PUT", "/api/file?path=sub/new.toml", "x = 1", None).0, 204);
        assert_eq!(std::fs::read_to_string(d.join("sub/new.toml")).unwrap(), "x = 1");
        assert_eq!(http(&s, "GET", "/api/file?path=../model.toml", "", None).0, 400);
        assert_eq!(http(&s, "GET", "/api/file?path=/etc/hostname", "", None).0, 400);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", d.join("link")).unwrap();
            assert_eq!(http(&s, "GET", "/api/file?path=link/hostname", "", None).0, 400);
        }
        // Requests addressed to another host name are refused.
        assert_eq!(http(&s, "GET", "/api/tree", "", Some("attacker.example:80")).0, 403);
        assert_eq!(http(&s, "GET", "/api/tree", "", Some("localhost")).0, 200);

        let check = json(&s, "POST", "/api/check", r#"{"model":"model.toml"}"#);
        assert_eq!(check["ok"], true, "{check}");

        // A run to completion, then its results.
        let job = json(&s, "POST", "/api/jobs", r#"{"model":"model.toml","device":"cpu"}"#);
        assert_eq!(wait_job(&s, job["id"].as_u64().unwrap()), "finished");
        let run = json(&s, "GET", "/api/run?path=model_out", "");
        assert_eq!(run["stages"][0]["converged"], true);
        let file = run["stages"][0]["file"].as_str().unwrap().to_string();
        let hist = json(&s, "GET", "/api/history?path=model_out", "");
        assert_eq!(hist["columns"][0], "step");
        assert!(!hist["data"][0].as_array().unwrap().is_empty());

        let surface = |query: &str| {
            let (code, b) = http(&s, "GET", &format!("/api/surface?file=model_out/{file}{query}"), "", None);
            assert_eq!(code, 200);
            let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            serde_json::from_slice::<serde_json::Value>(b[4..4 + n].trim_ascii_end()).unwrap()
        };
        let all = surface("");
        // 20 layers of one cell: 4 sides each plus top and bottom.
        assert_eq!(all["faces"], 4 * 20 + 2);
        assert_eq!(all["total_cells"], 20);
        let cut = surface("&clip_axis=z&clip_value=5.0&clip_keep=below");
        assert_eq!(cut["cells"], 10);
        assert_eq!(cut["faces"], 4 * 10 + 2);
        let hidden = surface("&hide_groups=0");
        assert_eq!(hidden["faces"], 0);

        // A long run stopped from the interface.
        let job = json(&s, "POST", "/api/jobs", r#"{"model":"long.toml","device":"cpu"}"#);
        let id = job["id"].as_u64().unwrap();
        let conflict = http(&s, "POST", "/api/jobs", r#"{"model":"long.toml","device":"cpu"}"#, None).0;
        assert_eq!(conflict, 409, "second run into the same output");
        std::thread::sleep(std::time::Duration::from_millis(1500));
        assert_eq!(http(&s, "POST", &format!("/api/jobs/{id}/stop"), "", None).0, 204);
        assert_eq!(wait_job(&s, id), "stopped");
        let run = json(&s, "GET", "/api/run?path=long_out", "");
        assert_eq!(run["stages"][0]["converged"], false);
    }

    #[test]
    fn localhost_only_checks_the_host_on_any_address() {
        let d = workdir("localhost_only");
        let open = start_with(&d, &["--port", "0", "--host", "0.0.0.0"]);
        assert_eq!(http(&open, "GET", "/api/tree", "", Some("attacker.example:80")).0, 200);
        let s = start_with(&d, &["--port", "0", "--host", "0.0.0.0", "--localhost-only"]);
        // The printed address opens on this computer and passes the check.
        assert!(s.addr.starts_with("127.0.0.1:"), "{}", s.addr);
        assert_eq!(http(&s, "GET", "/api/tree", "", None).0, 200);
        assert_eq!(http(&s, "GET", "/api/tree", "", Some("attacker.example:80")).0, 403);
        assert_eq!(http(&s, "GET", "/api/tree", "", Some("localhost:8080")).0, 200);
    }

    #[test]
    fn a_busy_port_moves_to_the_next_free_one() {
        let d = workdir("busy_port");
        // A taken port with room above it.
        let (_taken, port) = loop {
            let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let p = l.local_addr().unwrap().port();
            if p < 65000 {
                break (l, p);
            }
        };
        let s = start_with(&d, &["--port", &port.to_string()]);
        let got: u16 = s.addr.rsplit(':').next().unwrap().parse().unwrap();
        assert!(got > port && got <= port + 100, "port {port} taken, got {got}");
        assert_eq!(http(&s, "GET", "/api/tree", "", None).0, 200);
    }

    #[test]
    fn api_builds_and_previews_models() {
        use serde_json::{Value, json};
        let d = workdir("build");
        let text = format!("# the column\n{}", column(20, "{ ratio = 1.0e-5 }"));
        std::fs::write(d.join("model.toml"), &text).unwrap();
        let s = start(&d);
        let post = |path: &str, body: &Value| -> (u16, Vec<u8>) { http(&s, "POST", path, &body.to_string(), None) };

        let parsed = json(&s, "POST", "/api/model/parse", &json!({ "text": text }).to_string());
        assert_eq!(parsed["model"]["mesh"]["cells"], json!([1, 1, 20]));
        assert_eq!(parsed["error"], Value::Null);
        let bad = json(&s, "POST", "/api/model/parse", &json!({ "text": "[mesh]\ntype = \"cube\"" }).to_string());
        assert!(bad["error"].as_str().unwrap().contains("cube"), "{bad}");

        // A group and a pressure, keeping the comment.
        let edits = json!({ "text": text, "edits": [
            { "op": "push", "path": ["group"], "value": "{ name = \"top\", region = { z = [5.0, 10.0] } }" },
            { "op": "push", "path": ["stage", 0, "pressure"], "value": "{ region = { z = [10.0, 10.0] }, value = 1.0e4 }" },
        ] });
        let edited = json(&s, "POST", "/api/model/edit", &edits.to_string());
        let new = edited["text"].as_str().unwrap();
        assert!(new.starts_with("# the column\n") && new.contains("[[group]]\nname = \"top\""), "{new}");
        assert_eq!(edited["model"]["group"][0]["name"], "top");
        assert_eq!(edited["error"], Value::Null);
        let (code, _) = post("/api/model/edit", &json!({ "text": text, "edits": [{ "op": "remove", "path": ["nothing"] }] }));
        assert_eq!(code, 400);

        // The unsaved model before and after its stage, with a region.
        let preview = |body: Value| -> Value {
            let (code, b) = post("/api/preview", &body);
            assert_eq!(code, 200, "{}", String::from_utf8_lossy(&b));
            let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            serde_json::from_slice(b[4..4 + n].trim_ascii_end()).unwrap()
        };
        let p = preview(json!({ "model": "model.toml", "text": new, "stage": 1, "region": { "z": [10.0, 10.0] } }));
        let meta = &p["meta"];
        assert_eq!(meta["groups"], json!(["default", "top"]));
        assert_eq!(meta["materials"], json!(["none", "soil"]));
        assert_eq!(meta["selected_points"], 4);
        assert_eq!(meta["selected_cells"], 0);
        assert_eq!(p["faces"], 4 * 20 + 2);
        let names: Vec<&str> = p["fields"].as_array().unwrap().iter().map(|f| f["name"].as_str().unwrap()).collect();
        for n in ["fixity", "pressure", "selected", "group", "material"] {
            assert!(names.contains(&n), "{n} in {names:?}");
        }
        // Before the stage all cells are null; hiding them leaves nothing.
        let empty = preview(json!({ "model": "model.toml", "text": new, "stage": 0, "hide_materials": "0" }));
        assert_eq!(empty["faces"], 0);
        assert_eq!(empty["meta"]["stage"], 0);
        // The saved file without the edits; errors come back as messages.
        let saved = preview(json!({ "model": "model.toml" }));
        assert_eq!(saved["meta"]["groups"], json!(["default"]));
        let (code, b) = post("/api/preview", &json!({ "model": "model.toml", "text": "[mesh]\ntype = \"cube\"" }));
        assert_eq!(code, 400);
        assert!(String::from_utf8_lossy(&b).contains("cube"));
        let (code, _) = post("/api/preview", &json!({ "model": "../model.toml" }));
        assert_eq!(code, 400);
    }

    #[test]
    fn api_serves_interfaces_and_structures() {
        use serde_json::Value;
        let d = workdir("elements");
        let model = column(20, "{ ratio = 1.0e-6 }")
            .replace(
                "[[material]]",
                "[[interface]]\nname = \"joint\"\nregion = { z = [5.0, 5.0] }\nnormal_stiffness = 1.0e10\nshear_stiffness = 1.0e10\nfriction = 30.0\n\
                 [[structure]]\nname = \"bolt\"\ntype = \"cable\"\nlines = [[[0.5, 0.5, 1.0], [0.5, 0.5, 9.0]]]\nsegments = 4\nyoung = 2.0e11\narea = 5.0e-6\n[[material]]",
            )
            .replace("name = \"gravity\"\n", "name = \"gravity\"\ninstall = [\"bolt\"]\n");
        std::fs::write(d.join("model.toml"), model).unwrap();
        let s = start(&d);
        let job = json(&s, "POST", "/api/jobs", r#"{"model":"model.toml","device":"cpu","ranks":2}"#);
        assert_eq!(wait_job(&s, job["id"].as_u64().unwrap()), "finished");
        let run = json(&s, "GET", "/api/run?path=model_out", "");
        let stage = &run["stages"][0];
        let (ifile, sfile) = (stage["interfaces_file"].as_str().unwrap(), stage["structures_file"].as_str().unwrap());
        assert!(ifile.ends_with("_interfaces.pvtu") && sfile.ends_with("_structures.vtu"), "{stage}");
        // The message's header and one of its arrays.
        let elements = |file: &str| -> (Value, Vec<u8>) {
            let (code, b) = http(&s, "GET", &format!("/api/elements?file=model_out/{file}"), "", None);
            assert_eq!(code, 200, "{}", String::from_utf8_lossy(&b));
            let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
            (serde_json::from_slice(b[4..4 + n].trim_ascii_end()).unwrap(), b[4 + n..].to_vec())
        };
        let array = |h: &Value, data: &[u8], name: &str| -> Vec<f32> {
            let blob = h["blobs"].as_array().unwrap().iter().find(|x| x["name"] == name).unwrap_or_else(|| panic!("{name} in {h}"));
            let (o, n) = (blob["offset"].as_u64().unwrap() as usize, blob["bytes"].as_u64().unwrap() as usize);
            data[o..o + n].chunks(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect()
        };
        // One face (from one of the two ranks) carrying the weight above it
        // (compression positive; the cable is too thin to carry much).
        let (h, data) = elements(ifile);
        assert_eq!(h["cells"], 1, "{h}");
        assert_eq!(h["vertices"], 4);
        let sn = array(&h, &data, "point:interface_normal_stress");
        let weight = 2000.0 * 9.81 * 5.0;
        assert!(sn.iter().all(|&v| (v as f64 / weight - 1.0).abs() < 0.02), "{sn:?}");
        assert_eq!(array(&h, &data, "cell:interface"), vec![0.0]);
        // The cable: four elements along z, shortened with the column.
        let (h, data) = elements(sfile);
        assert_eq!(h["cells"], 4, "{h}");
        let axial = array(&h, &data, "cell:axial_force");
        assert!(axial.iter().all(|&f| f < 0.0), "{axial:?}");
        assert_eq!(http(&s, "GET", "/api/elements?file=../model_out/x.vtu", "", None).0, 400);
    }

    /// POST one message to /mcp; returns the status and the JSON body.
    fn mcp_post(s: &Server, headers: &[(&str, &str)], body: &serde_json::Value) -> (u16, serde_json::Value) {
        let mut h = vec![("Accept", "application/json, text/event-stream")];
        h.extend_from_slice(headers);
        let (code, b) = request(s, "POST", "/mcp", &body.to_string(), &h);
        (code, serde_json::from_slice(&b).unwrap_or(serde_json::Value::Null))
    }

    /// A request of revision 2026-07-28.
    fn modern(method: &str, mut params: serde_json::Value) -> serde_json::Value {
        params["_meta"] = serde_json::json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
        });
        serde_json::json!({ "jsonrpc": "2.0", "id": 1, "method": method, "params": params })
    }

    #[test]
    fn mcp_over_http() {
        use serde_json::{Value, json};
        let d = workdir("mcp_http");
        std::fs::write(d.join("model.toml"), column(20, "{ ratio = 1.0e-5 }")).unwrap();
        let s = start(&d);
        let post = |headers: &[(&str, &str)], body: &Value| mcp_post(&s, headers, body);
        let v = ("MCP-Protocol-Version", "2026-07-28");

        let (code, r) = post(&[v, ("Mcp-Method", "tools/list")], &modern("tools/list", json!({})));
        assert_eq!(code, 200, "{r}");
        assert_eq!(r["result"]["resultType"], "complete");
        assert!(r["result"]["tools"].as_array().unwrap().iter().any(|t| t["name"] == "run_model"));

        // Request metadata headers must be present and match the body.
        let (code, r) = post(&[v, ("Mcp-Method", "tools/call")], &modern("tools/list", json!({})));
        assert_eq!((code, r["error"]["code"].clone()), (400, json!(-32020)));
        let call = modern("tools/call", json!({ "name": "list_jobs", "arguments": {} }));
        let (code, r) = post(&[v, ("Mcp-Method", "tools/call")], &call);
        assert_eq!((code, r["error"]["code"].clone()), (400, json!(-32020)), "missing Mcp-Name");
        let (code, r) = post(&[("Mcp-Method", "tools/call"), ("Mcp-Name", "list_jobs")], &call);
        assert_eq!((code, r["error"]["code"].clone()), (400, json!(-32020)), "missing version header");
        let (code, r) = post(&[v, ("Mcp-Method", "tools/call"), ("Mcp-Name", "=?base64?bGlzdF9qb2Jz?=")], &call);
        assert_eq!(code, 200, "Base64 name: {r}");
        assert_eq!(r["result"]["isError"], false);

        // Unknown methods and versions, other origins, other HTTP methods.
        let (code, r) = post(&[v, ("Mcp-Method", "no/such")], &modern("no/such", json!({})));
        assert_eq!((code, r["error"]["code"].clone()), (404, json!(-32601)));
        let mut old = modern("tools/list", json!({}));
        old["params"]["_meta"]["io.modelcontextprotocol/protocolVersion"] = json!("2099-01-01");
        let (code, r) = post(&[("MCP-Protocol-Version", "2099-01-01"), ("Mcp-Method", "tools/list")], &old);
        assert_eq!((code, r["error"]["code"].clone()), (400, json!(-32022)));
        assert_eq!(r["error"]["data"]["supported"], json!(["2026-07-28"]));
        let h = [v, ("Mcp-Method", "tools/list"), ("Origin", "https://attacker.example")];
        assert_eq!(post(&h, &modern("tools/list", json!({}))).0, 403);
        let h = [v, ("Mcp-Method", "tools/list"), ("Origin", "http://localhost:3000")];
        assert_eq!(post(&h, &modern("tools/list", json!({}))).0, 200);
        assert_eq!(request(&s, "GET", "/mcp", "", &[]).0, 405);
        assert_eq!(request(&s, "DELETE", "/mcp", "", &[]).0, 405);
        let note = json!({ "jsonrpc": "2.0", "method": "notifications/initialized" });
        assert_eq!(post(&[], &note).0, 202);

        // Earlier revisions: initialize, then plain requests.
        let init = json!({ "jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {
            "protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": { "name": "t", "version": "1" } } });
        let (code, r) = post(&[], &init);
        assert_eq!(code, 200);
        assert_eq!(r["result"]["protocolVersion"], "2025-03-26");
        let run = json!({ "jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {
            "name": "run_model", "arguments": { "model": "model.toml", "device": "cpu" } } });
        let (code, r) = post(&[("MCP-Protocol-Version", "2025-06-18")], &run);
        assert_eq!(code, 200, "{r}");
        let id = r["result"]["structuredContent"]["job"]["id"].as_u64().unwrap();
        // Runs started by a client are jobs of the web interface too.
        assert_eq!(wait_job(&s, id), "finished");
    }
}

#[cfg(feature = "server")]
mod mcp {
    use super::*;
    use serde_json::{Value, json};

    fn meta() -> Value {
        json!({
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientCapabilities": {},
            "io.modelcontextprotocol/clientInfo": { "name": "test", "version": "1" },
        })
    }

    fn with_meta(mut params: Value) -> Value {
        params["_meta"] = meta();
        params
    }

    /// An MCP client of `vistrum mcp` over standard input and output.
    struct Client {
        child: std::process::Child,
        input: Option<std::process::ChildStdin>,
        lines: std::io::Lines<BufReader<std::process::ChildStdout>>,
        /// Replies read while waiting for another one.
        seen: Vec<Value>,
    }

    impl Client {
        fn start(root: &Path) -> Client {
            let mut child = Command::new(EXE)
                .args(["mcp", "--root"])
                .arg(root)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap();
            let input = child.stdin.take();
            let lines = BufReader::new(child.stdout.take().unwrap()).lines();
            Client { child, input, lines, seen: Vec::new() }
        }

        fn send(&mut self, v: Value) {
            let input = self.input.as_mut().unwrap();
            writeln!(input, "{v}").unwrap();
            input.flush().unwrap();
        }

        fn recv(&mut self, id: i64) -> Value {
            if let Some(i) = self.seen.iter().position(|m| m["id"] == id) {
                return self.seen.remove(i);
            }
            loop {
                let line = self.lines.next().expect("server closed its output").unwrap();
                let m: Value = serde_json::from_str(&line).expect("one JSON message per line");
                if m["id"] == id {
                    return m;
                }
                self.seen.push(m);
            }
        }

        fn request(&mut self, id: i64, method: &str, params: Value) -> Value {
            self.send(json!({ "jsonrpc": "2.0", "id": id, "method": method, "params": params }));
            self.recv(id)
        }

        /// Call a tool; returns the tool result.
        fn tool(&mut self, id: i64, name: &str, args: Value) -> Value {
            let r = self.request(id, "tools/call", with_meta(json!({ "name": name, "arguments": args })));
            assert_eq!(r["result"]["resultType"], "complete", "{r}");
            r["result"].clone()
        }
    }

    fn text(r: &Value) -> &str {
        r["content"][0]["text"].as_str().unwrap()
    }

    fn range(s: &Value, list: &str, q: &str) -> Value {
        s[list]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["quantity"] == q)
            .unwrap_or_else(|| panic!("no {q} in {list}"))
            .clone()
    }

    #[test]
    fn mcp_over_stdio_runs_a_model_and_reads_results() {
        let d = workdir("mcp_stdio");
        std::fs::write(d.join("long.toml"), column(400, "{ ratio = 1.0e-12 }")).unwrap();
        let mut c = Client::start(&d);

        // Earlier revisions: initialize, then requests without metadata.
        let init = c.request(1, "initialize", json!({ "protocolVersion": "2025-06-18",
            "capabilities": {}, "clientInfo": { "name": "test", "version": "1" } }));
        assert_eq!(init["result"]["protocolVersion"], "2025-06-18");
        assert_eq!(init["result"]["serverInfo"]["name"], "vistrum");
        c.send(json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }));
        let list = c.request(2, "tools/list", json!({}));
        assert!(list["result"].get("resultType").is_none());
        let tools = list["result"]["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 13);
        assert!(tools.iter().all(|t| t["inputSchema"]["type"] == "object"));

        // Revision 2026-07-28: metadata in every request.
        let disc = c.request(3, "server/discover", with_meta(json!({})));
        assert_eq!(disc["result"]["supportedVersions"], json!(["2026-07-28"]));
        assert_eq!(disc["result"]["resultType"], "complete");
        assert_eq!(disc["result"]["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "vistrum");
        let mut future = with_meta(json!({}));
        future["_meta"]["io.modelcontextprotocol/protocolVersion"] = json!("2099-01-01");
        let r = c.request(4, "tools/list", future);
        assert_eq!(r["error"]["code"], -32022);
        assert_eq!(r["error"]["data"]["requested"], "2099-01-01");
        let r = c.request(5, "tools/list", json!({ "_meta": {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28" } }));
        assert_eq!(r["error"]["code"], -32602, "client capabilities are required");
        let r = c.request(6, "tools/call", with_meta(json!({ "name": "no_such_tool" })));
        assert_eq!(r["error"]["code"], -32602);
        let r = c.request(7, "server/discover", json!({}));
        assert_eq!(r["error"]["code"], -32602);

        // Write, check and run a model, then read its results.
        let model = column(20, "{ ratio = 1.0e-6 }");
        let r = c.tool(10, "write_file", json!({ "path": "column.toml", "content": model }));
        assert_eq!(r["isError"], false, "{r}");
        let r = c.tool(11, "check_model", json!({ "model": "column.toml" }));
        assert!(text(&r).contains("cells: 20,"), "{r}");
        let r = c.tool(111, "preview_model", json!({ "model": "column.toml", "region": { "z": [10.0, 10.0] } }));
        let p = &r["structuredContent"];
        assert!(p["cells"] == 20 && p["selected_points"] == 4 && p["selected_cells"] == 0, "{r}");
        assert_eq!(p["materials"], json!(["none", "soil"]));
        let r = c.tool(112, "preview_model", json!({ "model": "column.toml", "stage": 5 }));
        assert_eq!(r["isError"], true, "{r}");
        let r = c.tool(12, "read_file", json!({ "path": "missing.toml" }));
        assert_eq!(r["isError"], true, "a tool error the model can see");
        let r = c.tool(13, "read_file", json!({ "path": "../outside.toml" }));
        assert_eq!(r["isError"], true);
        let r = c.tool(14, "model_reference", json!({}));
        assert!(text(&r).starts_with("## Model files") && text(&r).contains("[[stage]]"));
        let r = c.tool(15, "run_model", json!({ "model": "column.toml", "device": "cpu" }));
        let id = r["structuredContent"]["job"]["id"].as_u64().unwrap();
        let r = c.tool(16, "job_status", json!({ "id": id, "wait_seconds": 60 }));
        let st = &r["structuredContent"];
        assert_eq!(st["job"]["status"], "finished", "{r}");
        assert_eq!(st["stages"][0]["converged"], true);
        let r = c.tool(17, "run_summary", json!({ "path": "column_out" }));
        let file = r["structuredContent"]["stages"][0]["file"].as_str().unwrap().to_string();
        let r = c.tool(18, "history", json!({ "path": "column_out", "max_rows": 3 }));
        let h = &r["structuredContent"];
        assert_eq!(h["columns"][0], "step");
        assert_eq!(h["rows"].as_array().unwrap().len(), 3);
        assert!(h["total_rows"].as_u64().unwrap() > 3);

        // Column of height H under gravity with no lateral strain: stress
        // -rho g depth, settlement rho g H^2 / (2 M), M = E (1 - nu) /
        // ((1 + nu) (1 - 2 nu)) = 1.2e8.
        let args = json!({ "file": format!("column_out/{file}"), "point": [0.5, 0.5, 10.0] });
        let r = c.tool(19, "result_statistics", args);
        let s = &r["structuredContent"];
        assert_eq!(s["cells"], 20);
        let dz = range(s, "node_ranges", "displacement.z");
        let settlement = 2000.0 * 9.81 * 100.0 / (2.0 * 1.2e8);
        let got = -dz["min"]["value"].as_f64().unwrap();
        assert!((got / settlement - 1.0).abs() < 0.01, "settlement {got}, exact {settlement}");
        assert_eq!(dz["min"]["at"][2], 10.0);
        let szz = range(s, "cell_ranges", "stress.zz");
        let bottom = -2000.0 * 9.81 * 9.75;
        let got = szz["min"]["value"].as_f64().unwrap();
        assert!((got / bottom - 1.0).abs() < 0.01, "bottom stress {got}, exact {bottom}");
        assert_eq!(szz["min"]["at"][2], 0.25);
        assert_eq!(s["cell_counts"]["material"]["1"], 20);
        assert_eq!(s["nearest_node"]["at"][2], 10.0);
        assert_eq!(s["nearest_cell"]["distance"], 0.25);
        assert!(s["nearest_cell"]["values"]["stress"].as_array().unwrap().len() == 6);

        // A cancelled request gets no reply; the server goes on.
        let r = c.tool(20, "run_model", json!({ "model": "long.toml", "device": "cpu" }));
        let long = r["structuredContent"]["job"]["id"].as_u64().unwrap();
        c.send(json!({ "jsonrpc": "2.0", "id": 21, "method": "tools/call", "params": with_meta(
            json!({ "name": "job_status", "arguments": { "id": long, "wait_seconds": 30 } })) }));
        c.send(json!({ "jsonrpc": "2.0", "method": "notifications/cancelled",
            "params": { "requestId": 21, "reason": "test" } }));
        let r = c.request(22, "ping", with_meta(json!({})));
        assert_eq!(r["result"]["resultType"], "complete");
        let r = c.tool(23, "stop_job", json!({ "id": long }));
        assert_eq!(r["isError"], false, "{r}");
        let r = c.tool(24, "job_status", json!({ "id": long, "wait_seconds": 60 }));
        assert_eq!(r["structuredContent"]["job"]["status"], "stopped");

        // Closing the input ends the server.
        drop(c.input.take());
        let rest: Vec<Value> = c.lines.by_ref().map(|l| serde_json::from_str(&l.unwrap()).unwrap()).collect();
        assert!(c.seen.iter().chain(&rest).all(|m| m["id"] != 21), "no reply to the cancelled request");
        assert_eq!(c.child.wait().unwrap().code(), Some(0));
    }
}

#[test]
fn a_stop_file_stops_the_run() {
    let d = workdir("stopfile");
    std::fs::write(d.join("long.toml"), column(400, "{ ratio = 1.0e-12 }")).unwrap();
    let mut child = Command::new(EXE)
        .args(["run", "long.toml", "--device", "cpu", "--progress-json"])
        .current_dir(&d)
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    loop {
        let l = lines.next().expect("run ended before reporting progress").unwrap();
        if l.contains("\"event\":\"progress\"") {
            break;
        }
    }
    std::fs::write(d.join("long_out/STOP"), "").unwrap();
    for _ in lines {}
    assert_eq!(child.wait().unwrap().code(), Some(4));
    assert!(!d.join("long_out/STOP").exists(), "the stop file is consumed");
    assert_eq!(run_index(&d.join("long_out"))["stages"][0]["converged"], false);
}
