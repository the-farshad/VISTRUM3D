//! `vistrum serve`: the web user interface and its API.
//!
//! The server works inside one root directory: it lists model files and
//! results, edits model files, starts runs (as `vistrum run` processes,
//! optionally through an MPI launcher), streams their progress over a
//! WebSocket, and converts result files to surfaces for the 3D view. It
//! also serves the Model Context Protocol at `/mcp` (see `mcp`).

use crate::vtu::{self, Filter, Surface};
use anyhow::{Context, Result};
use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Path as AxPath, Query, State};
use axum::http::{StatusCode, Uri, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::sync::broadcast;

#[derive(rust_embed::RustEmbed)]
#[folder = "ui/dist"]
#[allow_missing = true]
struct Assets;

#[derive(Clone, Debug)]
pub struct ServerConfig {
    pub root: PathBuf,
    pub addr: SocketAddr,
    /// Refuse requests not addressed to localhost or a loopback address,
    /// whatever the listening address (always so on a loopback address).
    pub localhost_only: bool,
    /// Command prefix for runs with several ranks (`{n}` is the rank
    /// count), such as an MPI launcher; empty: ranks run as threads.
    pub launcher: String,
    /// The `vistrum` executable used for runs and checks.
    pub solver: PathBuf,
}

#[derive(Serialize, Clone, Debug)]
pub(crate) struct Job {
    pub id: u64,
    pub model: String,
    pub output: String,
    pub command: Vec<String>,
    pub status: String,
    pub exit_code: Option<i32>,
}

/// What a run has reported so far.
#[derive(Serialize, Clone, Debug, Default)]
pub(crate) struct Monitor {
    /// The latest progress report.
    pub progress: Option<serde_json::Value>,
    /// One report per finished stage.
    pub stages: Vec<serde_json::Value>,
    /// The last lines of other output.
    pub log: std::collections::VecDeque<String>,
}

const LOG_LINES: usize = 40;

pub(crate) struct App {
    pub root: PathBuf,
    launcher: String,
    solver: PathBuf,
    jobs: Mutex<BTreeMap<u64, Job>>,
    monitors: Mutex<BTreeMap<u64, Monitor>>,
    events: broadcast::Sender<String>,
    cache: Mutex<Option<SurfaceKey>>,
}

pub(crate) type Shared = Arc<App>;

/// The last surface served: file, modification time, filter.
type SurfaceKey = (PathBuf, std::time::SystemTime, Filter, Arc<Surface>);

pub(crate) struct ApiError(pub StatusCode, pub String);

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        (self.0, Json(serde_json::json!({ "error": self.1 }))).into_response()
    }
}

impl From<anyhow::Error> for ApiError {
    fn from(e: anyhow::Error) -> Self {
        ApiError(StatusCode::BAD_REQUEST, format!("{e:#}"))
    }
}

pub(crate) type ApiResult<T> = std::result::Result<T, ApiError>;

impl App {
    pub fn new(root: &Path, launcher: String, solver: PathBuf) -> Result<Shared> {
        let root = root
            .canonicalize()
            .with_context(|| format!("project root {}", root.display()))?;
        let (tx, _) = broadcast::channel(4096);
        Ok(Arc::new(App {
            root,
            launcher,
            solver,
            jobs: Mutex::new(BTreeMap::new()),
            monitors: Mutex::new(BTreeMap::new()),
            events: tx,
            cache: Mutex::new(None),
        }))
    }

    /// Resolve a path relative to the root, refusing anything outside it.
    pub fn resolve(&self, rel: &str) -> Result<PathBuf> {
        let rel = Path::new(rel);
        anyhow::ensure!(
            !rel.is_absolute(),
            "paths must be relative to the project root"
        );
        anyhow::ensure!(
            !rel.components()
                .any(|c| matches!(c, std::path::Component::ParentDir)),
            "paths may not contain '..'"
        );
        // Symbolic links inside the root may not lead out of it.
        let path = self.root.join(rel);
        let mut probe = path.as_path();
        while !probe.exists() {
            probe = probe.parent().unwrap_or(&self.root);
        }
        let real = probe.canonicalize()?;
        anyhow::ensure!(
            real.starts_with(&self.root),
            "paths may not lead outside the project root"
        );
        Ok(path)
    }

    pub fn rel(&self, p: &Path) -> String {
        p.strip_prefix(&self.root)
            .unwrap_or(p)
            .to_string_lossy()
            .replace('\\', "/")
    }

    fn emit(&self, v: serde_json::Value) {
        let _ = self.events.send(v.to_string());
    }

    fn surface(&self, path: &Path, filter: &Filter) -> Result<Arc<Surface>> {
        let modified = std::fs::metadata(path)?.modified()?;
        let mut cache = self.cache.lock().unwrap();
        if let Some((p, t, f, r)) = cache.as_ref() {
            if p == path && *t == modified && f == filter {
                return Ok(r.clone());
            }
        }
        let r = Arc::new(vtu::surface(path, filter)?);
        *cache = Some((path.to_path_buf(), modified, filter.clone(), r.clone()));
        Ok(r)
    }
}

/// Further ports tried when the requested one is in use.
const PORT_TRIES: u16 = 100;

pub async fn serve(cfg: ServerConfig) -> Result<()> {
    let mut addr = cfg.addr;
    let listener = loop {
        match tokio::net::TcpListener::bind(addr).await {
            Ok(l) => break l,
            Err(e)
                if e.kind() == std::io::ErrorKind::AddrInUse
                    && addr.port() != 0
                    && addr.port() - cfg.addr.port() < PORT_TRIES
                    && addr.port() < u16::MAX =>
            {
                addr.set_port(addr.port() + 1)
            }
            Err(e) => return Err(e).with_context(|| format!("binding {addr}")),
        }
    };
    if addr.port() != cfg.addr.port() {
        eprintln!("note: port {} is in use; using {}", cfg.addr.port(), addr.port());
    }
    serve_on(listener, cfg).await
}

/// Serve on an already bound listener (for example port 0 chosen by the system).
pub async fn serve_on(listener: tokio::net::TcpListener, cfg: ServerConfig) -> Result<()> {
    let app = App::new(&cfg.root, cfg.launcher, cfg.solver)?;
    let router = Router::new()
        .route("/api/info", get(info))
        .route("/api/tree", get(tree))
        .route("/api/file", get(read_file).put(write_file))
        .route("/api/check", post(check))
        .route("/api/jobs", get(jobs).post(start_job))
        .route("/api/jobs/{id}/stop", post(stop_job))
        .route("/api/run", get(run_index))
        .route("/api/history", get(history))
        .route("/api/surface", get(surface))
        .route("/api/elements", get(elements))
        .route("/api/preview", post(preview))
        .route("/api/model/parse", post(model_parse))
        .route("/api/model/edit", post(model_edit))
        .route("/api/events", get(events))
        .route("/mcp", post(crate::mcp::http).get(crate::mcp::http_other).delete(crate::mcp::http_other))
        .fallback(static_file)
        .with_state(app.clone());
    let addr = listener.local_addr()?;
    let router = if addr.ip().is_loopback() || cfg.localhost_only {
        router.layer(axum::middleware::from_fn(local_host_only))
    } else {
        router
    };
    // On all addresses, show the loopback one: it opens on this computer
    // and passes the Host check.
    let mut url = addr;
    if addr.ip().is_unspecified() {
        url.set_ip(match addr.ip() {
            std::net::IpAddr::V4(_) => std::net::Ipv4Addr::LOCALHOST.into(),
            std::net::IpAddr::V6(_) => std::net::Ipv6Addr::LOCALHOST.into(),
        });
    }
    println!(
        "VISTRUM3D user interface: http://{url}/  (project root {})",
        app.root.display()
    );
    axum::serve(listener, router).await?;
    Ok(())
}

/// On a loopback address, requests must name this computer in their Host
/// header. This keeps out web pages that point their own domain name at
/// 127.0.0.1 (DNS rebinding) to reach the API.
async fn local_host_only(req: axum::extract::Request, next: axum::middleware::Next) -> Response {
    let host = req
        .headers()
        .get(header::HOST)
        .and_then(|h| h.to_str().ok())
        .unwrap_or("");
    if is_local_name(host) {
        next.run(req).await
    } else {
        (StatusCode::FORBIDDEN, "requests must be addressed to localhost").into_response()
    }
}

/// Whether a host name, with or without port, names this computer.
pub(crate) fn is_local_name(host: &str) -> bool {
    let name = if let Some(rest) = host.strip_prefix('[') {
        rest.split(']').next().unwrap_or("")
    } else {
        host.rsplit_once(':').map_or(host, |(n, _)| n)
    };
    name == "localhost"
        || name
            .parse::<std::net::IpAddr>()
            .is_ok_and(|ip| ip.is_loopback())
}

async fn static_file(uri: Uri) -> Response {
    let path = uri.path().trim_start_matches('/');
    let path = if path.is_empty() { "index.html" } else { path };
    match Assets::get(path).or_else(|| Assets::get("index.html")) {
        Some(f) => {
            let mime = mime_guess::from_path(if Assets::get(path).is_some() { path } else { "index.html" })
                .first_or_octet_stream();
            ([(header::CONTENT_TYPE, mime.as_ref().to_string())], f.data.into_owned()).into_response()
        }
        None => (
            StatusCode::NOT_FOUND,
            "The web interface was not built into this binary. Build it with `npm run build` in ui/ and rebuild vistrum.",
        )
            .into_response(),
    }
}

async fn info(State(app): State<Shared>) -> ApiResult<Json<serde_json::Value>> {
    let exe = app.solver.clone();
    let out = tokio::process::Command::new(exe)
        .arg("devices")
        .output()
        .await
        .map_err(anyhow::Error::from)?;
    let devices: Vec<String> = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter(|l| l.starts_with("  "))
        .map(|l| l.trim().to_string())
        .collect();
    Ok(Json(serde_json::json!({
        "version": env!("CARGO_PKG_VERSION"),
        "root": app.root.display().to_string(),
        "devices": devices,
        "launcher": app.launcher,
        "mpi": cfg!(feature = "mpi"),
    })))
}

#[derive(Serialize)]
pub(crate) struct Entry {
    path: String,
    kind: &'static str,
}

fn walk(app: &App, dir: &Path, depth: usize, out: &mut Vec<Entry>) {
    let Ok(rd) = std::fs::read_dir(dir) else {
        return;
    };
    let mut items: Vec<_> = rd.flatten().collect();
    items.sort_by_key(|e| e.file_name());
    for e in items {
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == "target" || name == "node_modules" {
            continue;
        }
        let p = e.path();
        if p.is_dir() {
            let kind = if p.join("run.json").exists() {
                "run"
            } else {
                "dir"
            };
            out.push(Entry {
                path: app.rel(&p),
                kind,
            });
            if depth > 0 && kind == "dir" {
                walk(app, &p, depth - 1, out);
            }
        } else {
            let kind = match p.extension().and_then(|x| x.to_str()) {
                Some("toml") => {
                    let text = std::fs::read_to_string(&p).unwrap_or_default();
                    if text.contains("[mesh]") && text.contains("[[stage]]") {
                        "model"
                    } else {
                        "file"
                    }
                }
                Some("msh") | Some("geo") => "mesh",
                _ => "file",
            };
            out.push(Entry {
                path: app.rel(&p),
                kind,
            });
        }
    }
}

#[derive(Deserialize)]
pub(crate) struct RunRequest {
    pub model: String,
    #[serde(default)]
    pub output: Option<String>,
    #[serde(default)]
    pub device: Option<String>,
    #[serde(default)]
    pub ranks: Option<usize>,
    #[serde(default)]
    pub restart: Option<String>,
}

impl App {
    /// Model files, meshes, run directories and other files in the project.
    pub fn tree(&self) -> Vec<Entry> {
        let mut out = Vec::new();
        walk(self, &self.root, 4, &mut out);
        out
    }

    /// A text file of at most `limit` bytes.
    pub fn read_text(&self, rel: &str, limit: u64) -> ApiResult<String> {
        let p = self.resolve(rel)?;
        let meta = std::fs::metadata(&p).map_err(|e| anyhow::anyhow!("{rel}: {e}"))?;
        if meta.len() > limit {
            return Err(ApiError(
                StatusCode::PAYLOAD_TOO_LARGE,
                format!("{rel} is larger than {} MB", limit >> 20),
            ));
        }
        Ok(std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("{rel}: {e}"))?)
    }

    pub fn write_text(&self, rel: &str, body: &str) -> Result<()> {
        let p = self.resolve(rel)?;
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        std::fs::write(&p, body).with_context(|| format!("writing {rel}"))?;
        Ok(())
    }

    /// `vistrum check` of a model: (success, standard output, error output).
    pub async fn check(&self, rel: &str) -> Result<(bool, String, String)> {
        let p = self.resolve(rel)?;
        let out = tokio::process::Command::new(&self.solver)
            .arg("check")
            .arg(&p)
            .output()
            .await?;
        Ok((
            out.status.success(),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    /// `vistrum preview` of a model as a surface message (see `preview`).
    pub async fn preview(&self, req: &PreviewRequest) -> Result<Vec<u8>> {
        let dir = private_dir()?;
        let out = dir.join("preview.vtu");
        let result = async {
            let meta = self.run_preview(req, &out).await?;
            let filter = req.view.filter();
            let path = out.clone();
            let s = tokio::task::spawn_blocking(move || vtu::surface(&path, &filter)).await??;
            Ok(encode_surface(&s, Some(meta)))
        }
        .await;
        let _ = std::fs::remove_dir_all(&dir);
        result
    }

    /// The summary of `vistrum preview` of a model (see `PreviewRequest`).
    pub async fn preview_summary(&self, req: &PreviewRequest) -> Result<serde_json::Value> {
        let dir = private_dir()?;
        let meta = self.run_preview(req, &dir.join("preview.vtu")).await;
        let _ = std::fs::remove_dir_all(&dir);
        meta
    }

    /// Run `vistrum preview` with its result file at `out`: its summary.
    async fn run_preview(&self, req: &PreviewRequest, out: &Path) -> Result<serde_json::Value> {
        use tokio::io::AsyncWriteExt;
        let model = self.resolve(&req.model)?;
        let mut cmd = tokio::process::Command::new(&self.solver);
        cmd.arg("preview").arg(&model).arg("--output").arg(out);
        if let Some(k) = req.stage {
            cmd.arg("--stage").arg(k.to_string());
        }
        if let Some(r) = &req.region {
            cmd.arg("--region").arg(r.to_string());
        }
        if req.text.is_some() {
            cmd.arg("--stdin");
        }
        cmd.stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = cmd.spawn()?;
        let mut stdin = child.stdin.take().context("standard input of the preview")?;
        if let Some(t) = &req.text {
            stdin.write_all(t.as_bytes()).await?;
        }
        drop(stdin);
        let done = child.wait_with_output().await?;
        anyhow::ensure!(done.status.success(), "{}", String::from_utf8_lossy(&done.stderr).trim_end().trim_start_matches("error: "));
        let stdout = String::from_utf8_lossy(&done.stdout);
        Ok(serde_json::from_str(stdout.lines().last().unwrap_or("null"))?)
    }

    pub fn job_list(&self) -> Vec<Job> {
        self.jobs.lock().unwrap().values().cloned().collect()
    }

    pub fn job(&self, id: u64) -> Option<(Job, Monitor)> {
        let job = self.jobs.lock().unwrap().get(&id).cloned()?;
        let monitor = self.monitors.lock().unwrap().get(&id).cloned().unwrap_or_default();
        Some((job, monitor))
    }

    fn record(&self, id: u64, f: impl FnOnce(&mut Monitor)) {
        f(self.monitors.lock().unwrap().entry(id).or_default());
    }

    /// Start a run as a `vistrum run` process.
    pub fn start(self: &Arc<Self>, req: RunRequest) -> ApiResult<Job> {
        let app = self;
        let model = app.resolve(&req.model)?;
        if !model.is_file() {
            return Err(ApiError(
                StatusCode::NOT_FOUND,
                format!("model file {} not found", req.model),
            ));
        }
        let output = match &req.output {
            Some(o) if !o.is_empty() => app.resolve(o)?,
            _ => {
                let stem = model
                    .file_stem()
                    .unwrap_or_default()
                    .to_string_lossy()
                    .into_owned();
                model.with_file_name(format!("{stem}_out"))
            }
        };
        {
            let jobs = app.jobs.lock().unwrap();
            let busy = jobs
                .values()
                .any(|j| j.status == "running" && j.output == app.rel(&output));
            if busy {
                return Err(ApiError(
                    StatusCode::CONFLICT,
                    format!("a run is already writing to {}", app.rel(&output)),
                ));
            }
        }
        let exe = app.solver.clone();
        let mut cmd: Vec<String> = Vec::new();
        let ranks = req.ranks.unwrap_or(1).max(1);
        let launcher = ranks > 1 && !app.launcher.trim().is_empty();
        if launcher {
            cmd.extend(
                app.launcher
                    .replace("{n}", &ranks.to_string())
                    .split_whitespace()
                    .map(String::from),
            );
        }
        cmd.push(exe.display().to_string());
        cmd.extend([
            "run".into(),
            model.display().to_string(),
            "-o".into(),
            output.display().to_string(),
        ]);
        cmd.push("--progress-json".into());
        if ranks > 1 && !launcher {
            cmd.extend(["--ranks".into(), ranks.to_string()]);
        }
        if let Some(d) = req.device.filter(|d| !d.is_empty()) {
            cmd.extend(["--device".into(), d]);
        }
        if let Some(r) = req.restart.filter(|r| !r.is_empty()) {
            cmd.extend(["--restart".into(), app.resolve(&r)?.display().to_string()]);
        }
        // A stop request left over from an earlier run is not for this one.
        let _ = std::fs::remove_file(output.join("STOP"));
        let mut child = tokio::process::Command::new(&cmd[0])
            .args(&cmd[1..])
            .current_dir(&app.root)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting {}", cmd[0]))?;
        let id = {
            let jobs = app.jobs.lock().unwrap();
            jobs.keys().next_back().map(|k| k + 1).unwrap_or(1)
        };
        let job = Job {
            id,
            model: app.rel(&model),
            output: app.rel(&output),
            command: cmd,
            status: "running".into(),
            exit_code: None,
        };
        app.jobs.lock().unwrap().insert(id, job.clone());
        app.emit(serde_json::json!({ "type": "job", "job": job }));

        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let a1 = app.clone();
        let out_done = tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                match serde_json::from_str::<serde_json::Value>(&line) {
                    Ok(v) if v.get("event").is_some() => {
                        a1.record(id, |m| {
                            if v["event"] == "stage" {
                                m.stages.push(v.clone());
                            } else {
                                m.progress = Some(v.clone());
                            }
                        });
                        a1.emit(serde_json::json!({ "type": "progress", "job": id, "data": v }))
                    }
                    _ => {
                        a1.record(id, |m| push_log(m, &line));
                        a1.emit(serde_json::json!({ "type": "log", "job": id, "line": line }))
                    }
                }
            }
        });
        let a2 = app.clone();
        let err_done = tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                a2.record(id, |m| push_log(m, &line));
                a2.emit(
                    serde_json::json!({ "type": "log", "job": id, "line": line, "stream": "stderr" }),
                );
            }
        });
        let a3 = app.clone();
        tokio::spawn(async move {
            let status = child.wait().await;
            // All output is recorded before the job is reported as ended.
            let _ = out_done.await;
            let _ = err_done.await;
            let code = status.as_ref().ok().and_then(|s| s.code());
            let mut jobs = a3.jobs.lock().unwrap();
            if let Some(j) = jobs.get_mut(&id) {
                j.exit_code = code;
                j.status = match code {
                    Some(0) => "finished",
                    Some(3) => "not converged",
                    Some(4) => "stopped",
                    _ => "failed",
                }
                .into();
                let snapshot = j.clone();
                drop(jobs);
                a3.emit(serde_json::json!({ "type": "job", "job": snapshot }));
            }
        });
        Ok(job)
    }

    /// Ask a running job to stop. Every rank finishes its current check,
    /// then writes results and a checkpoint. A stop file works through MPI
    /// launchers, which do not pass on the exit code of signaled runs.
    pub fn stop(&self, id: u64) -> ApiResult<()> {
        let output = self
            .jobs
            .lock()
            .unwrap()
            .get(&id)
            .filter(|j| j.status == "running")
            .map(|j| j.output.clone());
        let Some(output) = output else {
            return Err(ApiError(
                StatusCode::NOT_FOUND,
                format!("no running job {id}"),
            ));
        };
        let dir = self.resolve(&output)?;
        std::fs::create_dir_all(&dir).map_err(anyhow::Error::from)?;
        std::fs::write(dir.join("STOP"), b"").map_err(anyhow::Error::from)?;
        Ok(())
    }

    /// Stop all running jobs and wait up to `limit` for them to end.
    pub async fn stop_all(&self, limit: std::time::Duration) {
        let running: Vec<u64> = self
            .job_list()
            .iter()
            .filter(|j| j.status == "running")
            .map(|j| j.id)
            .collect();
        for &id in &running {
            let _ = self.stop(id);
        }
        let until = std::time::Instant::now() + limit;
        while std::time::Instant::now() < until
            && self.job_list().iter().any(|j| j.status == "running")
        {
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
        }
    }

    /// The `run.json` index of a run directory.
    pub fn run_index(&self, rel: &str) -> Result<Vec<u8>> {
        let p = self.resolve(rel)?.join("run.json");
        std::fs::read(&p).map_err(|e| anyhow::anyhow!("{}: {e}", self.rel(&p)))
    }

    /// The columns of `history.csv` in a run directory.
    pub fn history(&self, rel: &str) -> Result<(Vec<String>, Vec<Vec<f64>>)> {
        let p = self.resolve(rel)?.join("history.csv");
        let text =
            std::fs::read_to_string(&p).map_err(|e| anyhow::anyhow!("{}: {e}", self.rel(&p)))?;
        let mut lines = text.lines();
        let columns: Vec<String> = lines
            .next()
            .unwrap_or("")
            .split(',')
            .map(String::from)
            .collect();
        let mut data: Vec<Vec<f64>> = vec![Vec::new(); columns.len()];
        for l in lines {
            let vals: Vec<f64> = l
                .split(',')
                .map(|v| v.parse().unwrap_or(f64::NAN))
                .collect();
            if vals.len() == columns.len() {
                for (c, v) in vals.into_iter().enumerate() {
                    data[c].push(v);
                }
            }
        }
        Ok((columns, data))
    }
}

fn push_log(m: &mut Monitor, line: &str) {
    if m.log.len() == LOG_LINES {
        m.log.pop_front();
    }
    m.log.push_back(line.to_string());
}

async fn tree(State(app): State<Shared>) -> Json<Vec<Entry>> {
    Json(app.tree())
}

#[derive(Deserialize)]
struct PathQuery {
    path: String,
}

async fn read_file(State(app): State<Shared>, Query(q): Query<PathQuery>) -> ApiResult<String> {
    app.read_text(&q.path, 8 << 20)
}

async fn write_file(
    State(app): State<Shared>,
    Query(q): Query<PathQuery>,
    body: String,
) -> ApiResult<StatusCode> {
    app.write_text(&q.path, &body)?;
    Ok(StatusCode::NO_CONTENT)
}

#[derive(Deserialize)]
struct CheckRequest {
    model: String,
}

async fn check(
    State(app): State<Shared>,
    Json(req): Json<CheckRequest>,
) -> ApiResult<Json<serde_json::Value>> {
    let (ok, output, error) = app.check(&req.model).await?;
    Ok(Json(serde_json::json!({ "ok": ok, "output": output, "error": error })))
}

async fn jobs(State(app): State<Shared>) -> Json<Vec<Job>> {
    Json(app.job_list())
}

async fn start_job(State(app): State<Shared>, Json(req): Json<RunRequest>) -> ApiResult<Json<Job>> {
    Ok(Json(app.start(req)?))
}

async fn stop_job(State(app): State<Shared>, AxPath(id): AxPath<u64>) -> ApiResult<StatusCode> {
    app.stop(id)?;
    Ok(StatusCode::NO_CONTENT)
}

async fn run_index(State(app): State<Shared>, Query(q): Query<PathQuery>) -> ApiResult<Response> {
    let text = app.run_index(&q.path)?;
    Ok(([(header::CONTENT_TYPE, "application/json")], text).into_response())
}

async fn history(
    State(app): State<Shared>,
    Query(q): Query<PathQuery>,
) -> ApiResult<Json<serde_json::Value>> {
    let (columns, data) = app.history(&q.path)?;
    Ok(Json(
        serde_json::json!({ "columns": columns, "data": data }),
    ))
}

#[derive(Deserialize)]
struct SurfaceQuery {
    file: String,
    /// "x", "y" or "z": keep cells whose centroid is on one side of a plane.
    clip_axis: Option<String>,
    clip_value: Option<f64>,
    /// Keep cells "below" (default) or "above" the plane.
    clip_keep: Option<String>,
    /// Comma-separated cell group indices to hide.
    hide_groups: Option<String>,
    /// Comma-separated material indices (0 = none) whose cells to hide.
    hide_materials: Option<String>,
}

/// Which cells of a result file to show: clipping and hidden groups and
/// materials (as in `SurfaceQuery`).
#[derive(Deserialize, Default)]
pub(crate) struct View {
    clip_axis: Option<String>,
    clip_value: Option<f64>,
    clip_keep: Option<String>,
    hide_groups: Option<String>,
    hide_materials: Option<String>,
}

impl View {
    fn filter(&self) -> Filter {
        let list = |s: &Option<String>| -> Vec<i64> {
            s.as_deref().map_or(Vec::new(), |h| h.split(',').filter_map(|s| s.trim().parse().ok()).collect())
        };
        let mut filter = Filter {
            hide_groups: list(&self.hide_groups),
            hide_materials: list(&self.hide_materials),
            ..Default::default()
        };
        if let (Some(ax), Some(v)) = (self.clip_axis.as_deref(), self.clip_value) {
            let a = match ax {
                "x" => 0,
                "y" => 1,
                _ => 2,
            };
            filter.clip = Some((a, v, self.clip_keep.as_deref() == Some("above")));
        }
        filter
    }
}

/// Surface for the 3D view, as one binary message:
/// u32 header length, JSON header, then 4-byte aligned arrays.
async fn surface(State(app): State<Shared>, Query(q): Query<SurfaceQuery>) -> ApiResult<Response> {
    let path = app.resolve(&q.file)?;
    let app2 = app.clone();
    let view = View {
        clip_axis: q.clip_axis,
        clip_value: q.clip_value,
        clip_keep: q.clip_keep,
        hide_groups: q.hide_groups,
        hide_materials: q.hide_materials,
    };
    let body = tokio::task::spawn_blocking(move || -> Result<Vec<u8>> {
        let s = app2.surface(&path, &view.filter())?;
        Ok(encode_surface(&s, None))
    })
    .await
    .map_err(|e| anyhow::anyhow!("{e}"))??;
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response())
}

#[derive(Deserialize)]
struct ElementsQuery {
    file: String,
}

/// All lines or faces of a file of structures or interfaces, in the
/// message format of `surface`.
async fn elements(State(app): State<Shared>, Query(q): Query<ElementsQuery>) -> ApiResult<Response> {
    let path = app.resolve(&q.file)?;
    let body = tokio::task::spawn_blocking(move || vtu::elements(&path).map(|s| encode_surface(&s, None)))
        .await
        .map_err(|e| anyhow::anyhow!("{e}"))??;
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response())
}

/// A surface as one binary message (see `surface`), with optional
/// information about the model in the header (`meta`).
fn encode_surface(s: &Surface, meta: Option<serde_json::Value>) -> Vec<u8> {
    let mut blobs: Vec<(String, &'static str, Vec<u8>)> = Vec::new();
    let f32s = |v: &mut dyn Iterator<Item = f64>| -> Vec<u8> { v.flat_map(|x| (x as f32).to_le_bytes()).collect() };
    let u32s = |v: &[u32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    blobs.push((
        "positions".into(),
        "f32",
        f32s(&mut s.positions.iter().flatten().copied()),
    ));
    blobs.push(("face_nodes".into(), "u32", u32s(&s.face_nodes)));
    blobs.push(("face_offsets".into(), "u32", u32s(&s.face_offsets)));
    blobs.push(("face_cell".into(), "u32", u32s(&s.face_cell)));
    let mut fields = Vec::new();
    for a in &s.point_fields {
        blobs.push((format!("point:{}", a.name), "f32", f32s(&mut a.values.iter().copied())));
        fields.push(serde_json::json!({ "name": a.name, "location": "point", "comps": a.comps }));
    }
    for a in &s.cell_fields {
        blobs.push((format!("cell:{}", a.name), "f32", f32s(&mut a.values.iter().copied())));
        fields.push(serde_json::json!({ "name": a.name, "location": "cell", "comps": a.comps }));
    }
    let cells = s.face_cell.last().map_or(0, |&c| c as usize + 1);
    let (lo, hi) = s.bounds;
    let mut offset = 0usize;
    let mut index = Vec::new();
    for (name, ty, data) in &blobs {
        index.push(serde_json::json!({ "name": name, "type": ty, "offset": offset, "bytes": data.len() }));
        offset += data.len().div_ceil(4) * 4;
    }
    let header = serde_json::json!({
        "vertices": s.positions.len(),
        "faces": s.face_cell.len(),
        "cells": cells,
        "total_cells": s.total_cells,
        "bounds": [lo, hi],
        "fields": fields,
        "blobs": index,
        "meta": meta,
    })
    .to_string();
    let mut out = Vec::with_capacity(offset + header.len() + 8);
    let hlen = header.len().div_ceil(4) * 4;
    out.extend_from_slice(&(hlen as u32).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.resize(4 + hlen, b' ');
    for (_, _, data) in &blobs {
        out.extend_from_slice(data);
        out.resize(out.len().div_ceil(4) * 4, 0);
    }
    out
}

#[derive(Deserialize, Default)]
pub(crate) struct PreviewRequest {
    /// The model file (relative paths in the model start from its
    /// directory).
    pub model: String,
    /// The model's text, if not that of the file (unsaved changes).
    pub text: Option<String>,
    /// The stages whose changes are made (default: all).
    pub stage: Option<usize>,
    /// A region to show (as in the model file).
    pub region: Option<serde_json::Value>,
    #[serde(flatten)]
    pub view: View,
}

/// The model before solving (`vistrum preview`) as a surface, with the
/// summary of the preview as the header's `meta`.
async fn preview(State(app): State<Shared>, Json(req): Json<PreviewRequest>) -> ApiResult<Response> {
    let body = app.preview(&req).await?;
    Ok(([(header::CONTENT_TYPE, "application/octet-stream")], body).into_response())
}

/// A new directory in the temporary directory that only this user can use
/// (its name is not predictable, and it did not exist before).
fn private_dir() -> Result<PathBuf> {
    use std::hash::{BuildHasher, Hasher};
    for _ in 0..16 {
        let mut h = std::collections::hash_map::RandomState::new().build_hasher();
        h.write_u128(std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap_or_default().as_nanos());
        let dir = std::env::temp_dir().join(format!("vistrum-preview-{:016x}", h.finish()));
        let mut b = std::fs::DirBuilder::new();
        #[cfg(unix)]
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        match b.create(&dir) {
            Ok(()) => return Ok(dir),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(anyhow::Error::from(e).context("creating a temporary directory")),
        }
    }
    anyhow::bail!("no temporary directory could be created")
}

#[derive(Deserialize)]
struct ModelText {
    text: String,
}

/// A model's text as JSON (`model`, null if it is not TOML) and what is
/// wrong with it as a model (`error`, null if nothing).
fn model_json(text: &str) -> serde_json::Value {
    let (model, error) = match toml::from_str::<toml::Value>(text) {
        Ok(v) => (serde_json::to_value(v).ok(), crate::model::Model::parse(text).err().map(|e| format!("{e:#}"))),
        Err(e) => (None, Some(e.to_string())),
    };
    serde_json::json!({ "model": model, "error": error })
}

async fn model_parse(Json(req): Json<ModelText>) -> Json<serde_json::Value> {
    Json(model_json(&req.text))
}

#[derive(Deserialize)]
struct EditRequest {
    text: String,
    edits: Vec<crate::edit::Edit>,
}

/// Apply edits to a model's text: the new text, and the model as by
/// `model/parse`.
async fn model_edit(Json(req): Json<EditRequest>) -> ApiResult<Json<serde_json::Value>> {
    let text = crate::edit::apply(&req.text, &req.edits)?;
    let mut v = model_json(&text);
    v["text"] = serde_json::Value::String(text);
    Ok(Json(v))
}

async fn events(State(app): State<Shared>, ws: WebSocketUpgrade) -> Response {
    ws.on_upgrade(move |socket| forward(socket, app.events.subscribe()))
}

async fn forward(mut socket: WebSocket, mut rx: broadcast::Receiver<String>) {
    loop {
        match rx.recv().await {
            Ok(msg) => {
                if socket.send(Message::Text(msg.into())).await.is_err() {
                    break;
                }
            }
            Err(broadcast::error::RecvError::Lagged(_)) => continue,
            Err(_) => break,
        }
    }
}
