//! Model Context Protocol (MCP) server: AI assistants and other MCP clients
//! edit, check and run models and read their results through tools.
//!
//! Two transports share one implementation: standard input and output
//! (`vistrum mcp`) and Streamable HTTP at `/mcp` of `vistrum serve`, where
//! runs started by a client also appear in the web interface. Both protocol
//! eras are served: revision 2026-07-28, where every request carries its
//! protocol version and client capabilities in `params._meta` and nothing
//! is kept between requests, and the revisions 2024-11-05 to 2025-11-25,
//! which start with an `initialize` request.

use crate::server::{ApiError, App, RunRequest, Shared, is_local_name};
use anyhow::{Context, Result, bail};
use axum::extract::State;
use axum::http::{HeaderMap, StatusCode, header};
use axum::response::{IntoResponse, Response};
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Revisions with per-request metadata, newest first.
const MODERN: &[&str] = &["2026-07-28"];
/// Revisions that start with `initialize`, newest first.
const LEGACY: &[&str] = &["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"];

const VERSION_KEY: &str = "io.modelcontextprotocol/protocolVersion";
const CAPABILITIES_KEY: &str = "io.modelcontextprotocol/clientCapabilities";
const SERVER_INFO_KEY: &str = "io.modelcontextprotocol/serverInfo";

const PARSE_ERROR: i64 = -32700;
const INVALID_REQUEST: i64 = -32600;
const METHOD_NOT_FOUND: i64 = -32601;
const INVALID_PARAMS: i64 = -32602;
const HEADER_MISMATCH: i64 = -32020;
const UNSUPPORTED_VERSION: i64 = -32022;

/// Largest file `read_file` returns.
const READ_LIMIT: u64 = 1 << 20;
/// Longest wait of `job_status`.
const MAX_WAIT: f64 = 60.0;

const INSTRUCTIONS: &str = "VISTRUM3D is an explicit Lagrangian finite-volume solver for \
geomechanics: soil and rock under gravity, excavation and loading, in stages. Paths are \
relative to the project directory of this server. Typical use: list_files; model_reference \
for the model file format (TOML); read_file and write_file for model files; check_model and \
preview_model (which also counts what a range selects); \
run_model, which starts a background job; job_status with wait_seconds to follow it; then \
run_summary, history and result_statistics for the results. Units are any consistent set \
(the examples use m, kg, s, Pa). Tension is positive, so compressive stresses are negative.";

fn server_info() -> Value {
    json!({ "name": "vistrum", "title": "VISTRUM3D", "version": env!("CARGO_PKG_VERSION") })
}

fn capabilities() -> Value {
    json!({ "tools": { "listChanged": false } })
}

struct RpcError {
    code: i64,
    message: String,
    data: Option<Value>,
}

fn rpc_error(code: i64, message: impl Into<String>) -> RpcError {
    RpcError {
        code,
        message: message.into(),
        data: None,
    }
}

fn unsupported(requested: &str, supported: &[&str]) -> RpcError {
    RpcError {
        code: UNSUPPORTED_VERSION,
        message: format!("Unsupported protocol version {requested}"),
        data: Some(json!({ "supported": supported, "requested": requested })),
    }
}

fn error_response(id: Value, e: &RpcError) -> Value {
    let mut error = json!({ "code": e.code, "message": e.message });
    if let Some(d) = &e.data {
        error["data"] = d.clone();
    }
    json!({ "jsonrpc": "2.0", "id": id, "error": error })
}

#[derive(Clone, Copy, PartialEq)]
enum Era {
    Modern,
    Legacy,
}

/// The reply to one message: an HTTP status (used by Streamable HTTP) and a
/// JSON-RPC response, none for notifications.
pub(crate) struct Reply {
    status: StatusCode,
    body: Option<Value>,
}

/// The request metadata headers of Streamable HTTP.
#[derive(Default)]
pub(crate) struct Headers {
    version: Option<String>,
    method: Option<String>,
    name: Option<String>,
}

impl Headers {
    fn parse(h: &HeaderMap) -> std::result::Result<Headers, String> {
        let get = |name: &str| -> std::result::Result<Option<String>, String> {
            h.get(name)
                .map(|v| {
                    v.to_str()
                        .map(String::from)
                        .map_err(|_| format!("{name} header has invalid characters"))
                })
                .transpose()
        };
        let name = match get("mcp-name")? {
            Some(v) => Some(decode_sentinel(&v).ok_or("Mcp-Name header has invalid Base64")?),
            None => None,
        };
        Ok(Headers {
            version: get("mcp-protocol-version")?,
            method: get("mcp-method")?,
            name,
        })
    }
}

/// A header value, decoding the `=?base64?...?=` form.
fn decode_sentinel(v: &str) -> Option<String> {
    let Some(b64) = v.strip_prefix("=?base64?").and_then(|r| r.strip_suffix("?=")) else {
        return Some(v.to_string());
    };
    let mut bits = 0u32;
    let mut nbits = 0;
    let mut out = Vec::new();
    for c in b64.bytes().filter(|&c| c != b'=') {
        let d = match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        };
        bits = (bits << 6) | d as u32;
        nbits += 6;
        if nbits >= 8 {
            nbits -= 8;
            out.push((bits >> nbits) as u8);
        }
    }
    String::from_utf8(out).ok()
}

fn check_header(name: &str, got: Option<&str>, body: &str) -> std::result::Result<(), RpcError> {
    match got {
        None => Err(rpc_error(
            HEADER_MISMATCH,
            format!("Header mismatch: the {name} header is missing"),
        )),
        Some(g) if g != body => Err(rpc_error(
            HEADER_MISMATCH,
            format!("Header mismatch: {name} header value '{g}' does not match body value '{body}'"),
        )),
        Some(_) => Ok(()),
    }
}

fn status_for(era: Era, code: i64) -> StatusCode {
    match code {
        PARSE_ERROR | INVALID_REQUEST | HEADER_MISMATCH | UNSUPPORTED_VERSION => {
            StatusCode::BAD_REQUEST
        }
        // Clients of the earlier revisions expect JSON-RPC errors with 200.
        _ if era == Era::Legacy => StatusCode::OK,
        METHOD_NOT_FOUND => StatusCode::NOT_FOUND,
        INVALID_PARAMS => StatusCode::BAD_REQUEST,
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

/// Answer one JSON-RPC message. `headers` are given on Streamable HTTP.
pub(crate) async fn handle(app: &Shared, msg: Value, headers: Option<&Headers>) -> Reply {
    if msg.get("id").is_none() && msg.get("method").is_some_and(Value::is_string) {
        // Notifications (initialized, cancelled on HTTP) need no answer.
        return Reply {
            status: StatusCode::ACCEPTED,
            body: None,
        };
    }
    let id = msg.get("id").cloned().unwrap_or(Value::Null);
    let (era, result) = dispatch(app, &msg, headers).await;
    match result {
        Ok(mut r) => {
            if era == Era::Modern {
                r["resultType"] = json!("complete");
                let mut meta = Map::new();
                meta.insert(SERVER_INFO_KEY.into(), server_info());
                r["_meta"] = Value::Object(meta);
            }
            Reply {
                status: StatusCode::OK,
                body: Some(json!({ "jsonrpc": "2.0", "id": id, "result": r })),
            }
        }
        Err(e) => Reply {
            status: status_for(era, e.code),
            body: Some(error_response(id, &e)),
        },
    }
}

async fn dispatch(
    app: &Shared,
    msg: &Value,
    headers: Option<&Headers>,
) -> (Era, std::result::Result<Value, RpcError>) {
    let method = msg
        .get("method")
        .and_then(Value::as_str)
        .filter(|_| msg.get("jsonrpc") == Some(&json!("2.0")));
    let Some(method) = method else {
        return (
            Era::Legacy,
            Err(rpc_error(INVALID_REQUEST, "not a JSON-RPC 2.0 request")),
        );
    };
    let params = msg.get("params").cloned().unwrap_or_else(|| json!({}));
    if !params.is_object() {
        return (
            Era::Legacy,
            Err(rpc_error(INVALID_PARAMS, "params must be an object")),
        );
    }
    if let Some(v) = params.get("_meta").and_then(|m| m.get(VERSION_KEY)) {
        return (Era::Modern, modern(app, method, &params, v, headers).await);
    }
    let header_version = headers.and_then(|h| h.version.as_deref());
    if let Some(hv) = header_version {
        if MODERN.contains(&hv) {
            return (
                Era::Modern,
                Err(rpc_error(
                    INVALID_PARAMS,
                    format!("requests of protocol version {hv} carry {VERSION_KEY} in params._meta"),
                )),
            );
        }
        if !LEGACY.contains(&hv) {
            let all: Vec<&str> = MODERN.iter().chain(LEGACY).copied().collect();
            return (Era::Legacy, Err(unsupported(hv, &all)));
        }
    }
    if method == "server/discover" {
        return (
            Era::Modern,
            Err(rpc_error(
                INVALID_PARAMS,
                format!("server/discover needs params._meta with {VERSION_KEY} and {CAPABILITIES_KEY}"),
            )),
        );
    }
    (Era::Legacy, legacy(app, method, &params).await)
}

async fn modern(
    app: &Shared,
    method: &str,
    params: &Value,
    version: &Value,
    headers: Option<&Headers>,
) -> std::result::Result<Value, RpcError> {
    let v = version
        .as_str()
        .ok_or_else(|| rpc_error(INVALID_PARAMS, format!("{VERSION_KEY} must be a string")))?;
    if let Some(h) = headers {
        check_header("MCP-Protocol-Version", h.version.as_deref(), v)?;
        check_header("Mcp-Method", h.method.as_deref(), method)?;
        if matches!(method, "tools/call" | "resources/read" | "prompts/get") {
            let name = params
                .get("name")
                .or_else(|| params.get("uri"))
                .and_then(Value::as_str)
                .unwrap_or("");
            check_header("Mcp-Name", h.name.as_deref(), name)?;
        }
    }
    if !MODERN.contains(&v) {
        return Err(unsupported(v, MODERN));
    }
    if !params["_meta"].get(CAPABILITIES_KEY).is_some_and(Value::is_object) {
        return Err(rpc_error(
            INVALID_PARAMS,
            format!("params._meta needs {CAPABILITIES_KEY}"),
        ));
    }
    match method {
        "server/discover" => Ok(json!({
            "supportedVersions": MODERN,
            "capabilities": capabilities(),
            "instructions": INSTRUCTIONS,
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools() })),
        "tools/call" => call(app, params).await,
        _ => Err(rpc_error(METHOD_NOT_FOUND, format!("Method not found: {method}"))),
    }
}

async fn legacy(app: &Shared, method: &str, params: &Value) -> std::result::Result<Value, RpcError> {
    match method {
        "initialize" => {
            let asked = params
                .get("protocolVersion")
                .and_then(Value::as_str)
                .unwrap_or("");
            let version = if LEGACY.contains(&asked) {
                asked
            } else {
                LEGACY[0]
            };
            Ok(json!({
                "protocolVersion": version,
                "capabilities": capabilities(),
                "serverInfo": server_info(),
                "instructions": INSTRUCTIONS,
            }))
        }
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({ "tools": tools() })),
        "tools/call" => call(app, params).await,
        _ => Err(rpc_error(METHOD_NOT_FOUND, format!("Method not found: {method}"))),
    }
}

fn tool(name: &str, title: &str, description: &str, properties: Value, required: &[&str], read_only: bool) -> Value {
    json!({
        "name": name,
        "title": title,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": required,
            "additionalProperties": false,
        },
        "annotations": { "readOnlyHint": read_only, "openWorldHint": false },
    })
}

/// The tools, in a fixed order.
fn tools() -> Vec<Value> {
    let path = |what: &str| json!({ "type": "string", "description": what });
    let id = json!({ "type": "integer", "minimum": 1, "description": "Job id from run_model or list_jobs." });
    let mut write = tool(
        "write_file",
        "Write file",
        "Create or replace a text file (for example a model file) in the project. Folders are created as needed.",
        json!({ "path": path("File path relative to the project."), "content": path("The complete new content.") }),
        &["path", "content"],
        false,
    );
    write["annotations"]["destructiveHint"] = json!(true);
    write["annotations"]["idempotentHint"] = json!(true);
    vec![
        tool(
            "list_files",
            "List project files",
            "List the model files (kind \"model\"), meshes (\"mesh\"), run result folders (\"run\"), folders and other files of the project.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "model_reference",
            "Model file reference",
            "The format of model files: mesh, settings, zone groups, materials, histories and stages, with an example.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "read_file",
            "Read file",
            "Read a text file of the project (at most 1 MB), such as a model file.",
            json!({ "path": path("File path relative to the project.") }),
            &["path"],
            true,
        ),
        write,
        tool(
            "check_model",
            "Check model",
            "Read a model file and its mesh without solving, and report zones, grid points, bounds, groups, grid-point sets, materials and stages, or the error.",
            json!({ "model": path("Model file path relative to the project.") }),
            &["model"],
            true,
        ),
        tool(
            "preview_model",
            "Preview model",
            "Make the stage changes of a model without solving and report the zones and grid points, zone groups, materials, grid-point sets and stages; with a range (as in the model file, for example {\"z\": [0.0, 0.0]}), also how many zones (by centroid) and grid points it selects. Use it to check ranges before running.",
            json!({
                "model": path("Model file path relative to the project."),
                "stage": { "type": "integer", "minimum": 0, "description": "Make the changes of this many stages (0: none, only the mesh and its groups; default: all)." },
                "range": { "type": "object", "description": "A range to count (keys x, y, z, group, set, sphere, cylinder)." },
            }),
            &["model"],
            true,
        ),
        tool(
            "run_model",
            "Run model",
            "Start solving all stages of a model in the background and return the job. Follow it with job_status. A run writes results, history.csv and checkpoints to its output folder.",
            json!({
                "model": path("Model file path relative to the project."),
                "output": path("Output folder relative to the project (default: <model name>_out next to the model)."),
                "device": { "type": "string", "enum": ["auto", "cpu", "gpu"], "description": "Compute device (default auto: a GPU when available)." },
                "ranks": { "type": "integer", "minimum": 1, "description": "Number of ranks the model is split into (default 1)." },
                "restart": path("Continue from a checkpoint: its path relative to the project (the stem or one of its .chk files)."),
            }),
            &["model"],
            false,
        ),
        tool(
            "list_jobs",
            "List jobs",
            "List the runs started by this server, with their status: running, finished, not converged, stopped or failed.",
            json!({}),
            &[],
            true,
        ),
        tool(
            "job_status",
            "Job status",
            "Status of a run: latest progress (stage, step, unbalanced-force ratio, speed), finished stages and the last lines of output. With wait_seconds, first waits until the run ends or the time passes.",
            json!({
                "id": id,
                "wait_seconds": { "type": "number", "minimum": 0, "maximum": MAX_WAIT, "description": "Wait up to this long for the run to end (default 0)." },
            }),
            &["id"],
            true,
        ),
        tool(
            "stop_job",
            "Stop job",
            "Stop a running job gracefully: at its next convergence check it writes results and a checkpoint, so it can be continued with run_model and restart.",
            json!({ "id": id }),
            &["id"],
            false,
        ),
        tool(
            "run_summary",
            "Run summary",
            "The index of a run result folder (run.json): zones, grid points, groups, materials, and for each stage its steps, final ratio, convergence, result file (relative to the folder) and, for factor-of-safety stages, the factor of safety with every trial.",
            json!({ "path": path("Run result folder relative to the project.") }),
            &["path"],
            true,
        ),
        tool(
            "history",
            "Run history",
            "The recorded histories of a run (history.csv): step, unbalanced-force ratio, and the recorded displacements and forces, evenly thinned to at most max_rows rows (first and last rows kept).",
            json!({
                "path": path("Run result folder relative to the project."),
                "max_rows": { "type": "integer", "minimum": 2, "maximum": 10000, "description": "Most rows to return (default 200)." },
            }),
            &["path"],
            true,
        ),
        tool(
            "result_statistics",
            "Result statistics",
            "Summary of a stage result file: minimum and maximum of every displacement, velocity and stress component (and of vector magnitudes) with where they occur, zone counts per group, material and plastic state, and optionally the values at the grid point and zone nearest to a point.",
            json!({
                "file": path("Result file (.vtu or .pvtu) relative to the project: the run folder joined with a stage file from run_summary."),
                "point": { "type": "array", "items": { "type": "number" }, "minItems": 3, "maxItems": 3, "description": "Optional [x, y, z] to probe." },
            }),
            &["file"],
            true,
        ),
    ]
}

/// The "Model files" section of the README.
fn model_reference() -> &'static str {
    const README: &str = include_str!("../README.md");
    let start = README.find("## Model files").unwrap_or(0);
    let end = README[start..]
        .find("\n## ")
        .map_or(README.len(), |e| start + e);
    &README[start..end]
}

async fn call(app: &Shared, params: &Value) -> std::result::Result<Value, RpcError> {
    let name = params
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| rpc_error(INVALID_PARAMS, "tools/call needs a tool name"))?;
    if !tools().iter().any(|t| t["name"] == name) {
        return Err(rpc_error(INVALID_PARAMS, format!("Unknown tool: {name}")));
    }
    let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
    if !args.is_object() {
        return Err(rpc_error(INVALID_PARAMS, "arguments must be an object"));
    }
    // Problems with the arguments or the work are tool errors, which the
    // model sees and can correct.
    let (value, is_error) = match run_tool(app, name, &args).await {
        Ok(v) => (v, false),
        Err(e) => (json!(format!("{e:#}")), true),
    };
    let text = match &value {
        Value::String(s) => s.clone(),
        v => serde_json::to_string_pretty(v).unwrap_or_default(),
    };
    let mut r = json!({ "content": [{ "type": "text", "text": text }], "isError": is_error });
    if value.is_object() {
        r["structuredContent"] = value;
    }
    Ok(r)
}

fn api(e: ApiError) -> anyhow::Error {
    anyhow::anyhow!(e.1)
}

/// Rows 0..n thinned evenly to at most `max` rows, keeping the first and last.
fn thin(n: usize, max: usize) -> Vec<usize> {
    if n <= max {
        return (0..n).collect();
    }
    let mut rows: Vec<usize> = (0..max).map(|k| k * (n - 1) / (max - 1)).collect();
    rows.dedup();
    rows
}

async fn run_tool(app: &Shared, name: &str, args: &Value) -> Result<Value> {
    let string = |k: &str| -> Result<String> {
        args.get(k)
            .and_then(Value::as_str)
            .map(String::from)
            .with_context(|| format!("argument `{k}` (a string) is required"))
    };
    let optional = |k: &str| -> Result<Option<String>> {
        match args.get(k) {
            None | Some(Value::Null) => Ok(None),
            Some(Value::String(s)) => Ok(Some(s.clone())),
            Some(_) => bail!("argument `{k}` must be a string"),
        }
    };
    let job_id = || -> Result<u64> {
        args.get("id")
            .and_then(Value::as_u64)
            .context("argument `id` (a job id) is required")
    };
    match name {
        "list_files" => Ok(json!({ "entries": app.tree() })),
        "model_reference" => Ok(json!(model_reference())),
        "read_file" => Ok(json!(app.read_text(&string("path")?, READ_LIMIT).map_err(api)?)),
        "write_file" => {
            let (path, content) = (string("path")?, string("content")?);
            app.write_text(&path, &content)?;
            Ok(json!(format!("wrote {} bytes to {path}", content.len())))
        }
        "check_model" => {
            let (ok, output, error) = app.check(&string("model")?).await?;
            if !ok {
                bail!("{}", error.trim());
            }
            Ok(json!(output))
        }
        "preview_model" => {
            let stage = match args.get("stage") {
                None | Some(Value::Null) => None,
                Some(k) => Some(k.as_u64().context("stage must be a non-negative integer")? as usize),
            };
            let req = crate::server::PreviewRequest {
                model: string("model")?,
                stage,
                range: args.get("range").filter(|r| !r.is_null()).cloned(),
                ..Default::default()
            };
            app.preview_summary(&req).await
        }
        "run_model" => {
            let device = optional("device")?;
            if let Some(d) = &device {
                anyhow::ensure!(
                    ["auto", "cpu", "gpu"].contains(&d.as_str()),
                    "device must be auto, cpu or gpu"
                );
            }
            let ranks = match args.get("ranks") {
                None | Some(Value::Null) => None,
                Some(r) => Some(
                    r.as_u64()
                        .filter(|&r| r >= 1)
                        .context("ranks must be a positive integer")? as usize,
                ),
            };
            let req = RunRequest {
                model: string("model")?,
                output: optional("output")?,
                device,
                ranks,
                restart: optional("restart")?,
            };
            Ok(json!({ "job": app.start(req).map_err(api)? }))
        }
        "list_jobs" => Ok(json!({ "jobs": app.job_list() })),
        "job_status" => {
            let id = job_id()?;
            let wait = match args.get("wait_seconds") {
                None | Some(Value::Null) => 0.0,
                Some(w) => w.as_f64().context("wait_seconds must be a number")?,
            };
            let until = Instant::now() + Duration::from_secs_f64(wait.clamp(0.0, MAX_WAIT));
            loop {
                let (job, m) = app.job(id).with_context(|| format!("no job {id}"))?;
                if job.status != "running" || Instant::now() >= until {
                    return Ok(json!({
                        "job": job,
                        "progress": m.progress,
                        "stages": m.stages,
                        "log": m.log,
                    }));
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        }
        "stop_job" => {
            let id = job_id()?;
            app.stop(id).map_err(api)?;
            Ok(json!(format!(
                "job {id} is stopping: it writes results and a checkpoint at its next check"
            )))
        }
        "run_summary" => Ok(serde_json::from_slice(&app.run_index(&string("path")?)?)?),
        "history" => {
            let (columns, data) = app.history(&string("path")?)?;
            let max = match args.get("max_rows") {
                None | Some(Value::Null) => 200,
                Some(m) => m.as_u64().context("max_rows must be an integer")?.clamp(2, 10_000) as usize,
            };
            let n = data.first().map_or(0, Vec::len);
            let rows: Vec<Vec<f64>> = thin(n, max)
                .into_iter()
                .map(|r| data.iter().map(|c| c[r]).collect())
                .collect();
            Ok(json!({ "columns": columns, "total_rows": n, "rows": rows }))
        }
        "result_statistics" => {
            let file = app.resolve(&string("file")?)?;
            let point = match args.get("point") {
                None | Some(Value::Null) => None,
                Some(p) => {
                    let v: Vec<f64> = p
                        .as_array()
                        .map(|a| a.iter().filter_map(Value::as_f64).collect())
                        .unwrap_or_default();
                    anyhow::ensure!(v.len() == 3, "point must be [x, y, z]");
                    Some([v[0], v[1], v[2]])
                }
            };
            let st = tokio::task::spawn_blocking(move || crate::vtu::statistics(&file, point))
                .await??;
            Ok(serde_json::to_value(st)?)
        }
        _ => bail!("unknown tool {name}"),
    }
}

/// Serve MCP on standard input and output, one JSON-RPC message per line,
/// until the input ends or the process is asked to terminate. Running jobs
/// are then stopped gracefully (results and checkpoints are written).
pub(crate) async fn stdio(app: Shared) -> Result<()> {
    use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
    let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<String>();
    // One writer, so concurrent replies never interleave.
    tokio::spawn(async move {
        let mut out = tokio::io::stdout();
        while let Some(line) = rx.recv().await {
            let line = line + "\n";
            if out.write_all(line.as_bytes()).await.is_err() || out.flush().await.is_err() {
                break;
            }
        }
    });
    type Pending = Arc<Mutex<HashMap<String, tokio::task::AbortHandle>>>;
    let pending: Pending = Default::default();
    let read = async {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if line.trim().is_empty() {
                continue;
            }
            let msg: Value = match serde_json::from_str(&line) {
                Ok(v) => v,
                Err(e) => {
                    let e = rpc_error(PARSE_ERROR, format!("Parse error: {e}"));
                    let _ = tx.send(error_response(Value::Null, &e).to_string());
                    continue;
                }
            };
            if msg.get("method").and_then(Value::as_str) == Some("notifications/cancelled") {
                if let Some(rid) = msg.pointer("/params/requestId")
                    && let Some(h) = pending.lock().unwrap().remove(&rid.to_string())
                {
                    h.abort();
                }
                continue;
            }
            let key = msg.get("id").map(Value::to_string);
            let (app, tx, live) = (app.clone(), tx.clone(), pending.clone());
            let mut map = pending.lock().unwrap();
            let k = key.clone();
            let task = tokio::spawn(async move {
                let reply = handle(&app, msg, None).await;
                // A cancelled request gets no reply.
                let wanted = k.is_none_or(|k| live.lock().unwrap().remove(&k).is_some());
                if let (Some(body), true) = (reply.body, wanted) {
                    let _ = tx.send(body.to_string());
                }
            });
            if let Some(k) = key {
                map.insert(k, task.abort_handle());
            }
        }
    };
    tokio::select! {
        _ = read => {}
        _ = terminated() => {}
    }
    for (_, h) in pending.lock().unwrap().drain() {
        h.abort();
    }
    app.stop_all(Duration::from_secs(60)).await;
    Ok(())
}

async fn terminated() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        match signal(SignalKind::terminate()) {
            Ok(mut term) => {
                tokio::select! {
                    _ = term.recv() => {}
                    _ = tokio::signal::ctrl_c() => {}
                }
            }
            Err(_) => {
                let _ = tokio::signal::ctrl_c().await;
            }
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Origins allowed to use the HTTP endpoint: this computer, or the address
/// the request was sent to.
fn origin_allowed(origin: &str, host: &str) -> bool {
    let Some((_, rest)) = origin.split_once("://") else {
        return false;
    };
    let authority = rest.split('/').next().unwrap_or("");
    authority == host || is_local_name(authority)
}

/// `POST /mcp`: one JSON-RPC message per request (Streamable HTTP).
pub(crate) async fn http(State(app): State<Shared>, headers: HeaderMap, body: axum::body::Bytes) -> Response {
    let json_reply = |status: StatusCode, v: Value| (status, axum::Json(v)).into_response();
    if let Some(origin) = headers.get(header::ORIGIN) {
        let host = headers
            .get(header::HOST)
            .and_then(|h| h.to_str().ok())
            .unwrap_or("");
        if !origin_allowed(origin.to_str().unwrap_or(""), host) {
            let e = rpc_error(INVALID_REQUEST, "requests from this origin are not allowed");
            return json_reply(StatusCode::FORBIDDEN, error_response(Value::Null, &e));
        }
    }
    let msg: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(e) => {
            let e = rpc_error(PARSE_ERROR, format!("Parse error: {e}"));
            return json_reply(StatusCode::BAD_REQUEST, error_response(Value::Null, &e));
        }
    };
    let h = match Headers::parse(&headers) {
        Ok(h) => h,
        Err(m) => {
            let id = msg.get("id").cloned().unwrap_or(Value::Null);
            let e = rpc_error(HEADER_MISMATCH, format!("Header mismatch: {m}"));
            return json_reply(StatusCode::BAD_REQUEST, error_response(id, &e));
        }
    };
    let reply = handle(&app, msg, Some(&h)).await;
    match reply.body {
        None => StatusCode::ACCEPTED.into_response(),
        Some(b) => json_reply(reply.status, b),
    }
}

/// Other methods on `/mcp`: there are no sessions or server streams.
pub(crate) async fn http_other() -> Response {
    (StatusCode::METHOD_NOT_ALLOWED, [(header::ALLOW, "POST")]).into_response()
}

/// Run the stdio server for a project directory.
pub fn serve_stdio(root: &std::path::Path, launcher: String, solver: std::path::PathBuf) -> Result<()> {
    let app = App::new(root, launcher, solver)?;
    tokio::runtime::Runtime::new()?.block_on(stdio(app))
}
