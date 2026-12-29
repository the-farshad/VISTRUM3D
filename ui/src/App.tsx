import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, connectEvents, type Entry, type History, type Info, type Job, type PreviewMeta, type ProgressData, type RunIndex, type ServerEvent, type Surface } from "./api";
import { COLORMAPS, COUPLING_LABELS, INTERFACE_LABELS, INTERFACE_QUANTITIES, QUANTITIES, STATE_LABELS, STRUCTURE_QUANTITIES, YIELD_LABELS, categoryColor, colormap, formatValue, quantityValues, stateCategory, type Quantity } from "./fields";
import ModelView, { type Overlay, type Pick, type PlotSettings, type VectorInfo } from "./ModelView";
import Editor from "./Editor";
import Histories from "./Histories";
import Builder from "./Builder";
import { ColorBar, rgb } from "./Legend";

type Tab = "model" | "build" | "editor" | "histories";

/** The model file a new model starts from. */
const NEW_MODEL = `title = "New model"

[mesh]
type = "brick"
origin = [0.0, 0.0, 0.0]
size = [10.0, 10.0, 10.0]
zones = [10, 10, 10]

[settings]
gravity = [0.0, 0.0, -9.81]

[[material]]
name = "soil"
model = "elastic"
density = 2000.0
young = 1.0e8
poisson = 0.3

[[stage]]
name = "gravity"
assign = [{ material = "soil" }]
fix = [
  { range = { z = [0.0, 0.0] }, dof = "xyz" },
  { range = { x = [0.0, 0.0] }, dof = "x" },
  { range = { x = [10.0, 10.0] }, dof = "x" },
  { range = { y = [0.0, 0.0] }, dof = "y" },
  { range = { y = [10.0, 10.0] }, dof = "y" },
]
solve = { ratio = 1.0e-5 }
`;
interface LogLine {
  t: string;
  text: string;
  kind: "info" | "error" | "out";
}

const now = () => new Date().toLocaleTimeString();

export default function App() {
  const [info, setInfo] = useState<Info | null>(null);
  const [tree, setTree] = useState<Entry[]>([]);
  const [jobs, setJobs] = useState<Record<number, Job>>({});
  const [progress, setProgress] = useState<Record<number, ProgressData>>({});
  const [model, setModel] = useState<string | null>(null);
  // The file as saved, and its current text (of the editor or the builder,
  // which are not shown together).
  const [file, setFile] = useState<{ path: string; text: string } | null>(null);
  const [draft, setDraft] = useState("");
  const [buildMeta, setBuildMeta] = useState<PreviewMeta | null>(null);
  const dirty = !!file && draft !== file.text;
  const [runDir, setRunDir] = useState<string | null>(null);
  const [run, setRun] = useState<RunIndex | null>(null);
  const [stage, setStage] = useState(0);
  const [surface, setSurface] = useState<Surface | null>(null);
  const [loading, setLoading] = useState(false);
  const [history, setHistory] = useState<History | null>(null);
  const [tab, setTab] = useState<Tab>("model");
  const [log, setLog] = useState<LogLine[]>([]);
  const [device, setDevice] = useState("auto");
  const [ranks, setRanks] = useState(1);
  const [plot, setPlot] = useState<PlotSettings>({
    quantity: QUANTITIES.find((q) => q.key === "displacement.mag")!,
    colormap: "rainbow",
    bands: 12,
    range: null,
    deform: false,
    scale: 0,
    edges: true,
  });
  const [autoRange, setAutoRange] = useState<[number, number]>([0, 1]);
  const [autoScale, setAutoScale] = useState(1);
  const [vectorInfo, setVectorInfo] = useState<VectorInfo | null>(null);
  const [manualRange, setManualRange] = useState(false);
  const [clip, setClip] = useState({ on: false, axis: "y", value: 0, keep: "below" });
  // Structures and interfaces of the selected stage, and how they are shown.
  const [extras, setExtras] = useState<{ structures: Surface | null; interfaces: Surface | null }>({ structures: null, interfaces: null });
  const [ov, setOv] = useState({ structures: true, sq: "axial", front: true, interfaces: true, iq: "isn" });
  const [hidden, setHidden] = useState<number[]>([]);
  const [pick, setPick] = useState<Pick | null>(null);
  const [view, setView] = useState({ dir: "iso", seq: 0 });
  const [shot, setShot] = useState(0);
  const runDirRef = useRef(runDir);
  runDirRef.current = runDir;
  const jobsRef = useRef(jobs);
  jobsRef.current = jobs;

  const say = useCallback((text: string, kind: LogLine["kind"] = "info") => {
    setLog((l) => [...l.slice(-1500), { t: now(), text, kind }]);
  }, []);

  const refreshTree = useCallback(() => api.tree().then(setTree).catch((e) => say(String(e), "error")), [say]);

  const loadRun = useCallback(
    async (dir: string, keepStage = false) => {
      try {
        const r = await api.runIndex(dir);
        setRun(r);
        setStage((s) => (keepStage && s < r.stages.length ? s : Math.max(0, r.stages.length - 1)));
        api.history(dir).then(setHistory).catch(() => setHistory(null));
      } catch (e) {
        setRun(null);
        setSurface(null);
        say(String(e), "error");
      }
    },
    [say],
  );

  useEffect(() => {
    api.info().then(setInfo).catch((e) => say(`Cannot reach the server: ${e}`, "error"));
    refreshTree();
    api.jobs().then((js) => setJobs(Object.fromEntries(js.map((j) => [j.id, j]))));
    return connectEvents((e: ServerEvent) => {
      if (e.type === "log") say(`[run ${e.job}] ${e.line}`, e.stream === "stderr" ? "error" : "out");
      else if (e.type === "job") {
        setJobs((j) => ({ ...j, [e.job.id]: e.job }));
        if (e.job.status === "running") say(`Run ${e.job.id} started: ${e.job.model} -> ${e.job.output}`);
        else {
          say(`Run ${e.job.id} ${e.job.status} (exit code ${e.job.exit_code ?? "?"})`, e.job.status === "finished" ? "info" : "error");
          refreshTree();
          if (runDirRef.current === e.job.output) loadRun(e.job.output, true);
        }
      } else if (e.type === "progress") {
        // Stage summaries also arrive as plain log lines, so only the
        // results are refreshed here.
        if (e.data.event === "progress") setProgress((p) => ({ ...p, [e.job]: e.data }));
        else if (e.data.event === "stage") {
          const job = jobsRef.current[e.job];
          if (job && runDirRef.current === job.output) loadRun(job.output);
          refreshTree();
        }
      }
    });
  }, [say, refreshTree, loadRun]);

  // Live history updates while a run writes to the selected directory.
  const activeJob = useMemo(() => Object.values(jobs).find((j) => j.status === "running" && j.output === runDir), [jobs, runDir]);
  useEffect(() => {
    if (!activeJob || !runDir) return;
    const t = setInterval(() => api.history(runDir).then(setHistory).catch(() => {}), 2000);
    return () => clearInterval(t);
  }, [activeJob, runDir]);

  // Surface of the selected stage.
  const stageEntry = run?.stages[stage];
  useEffect(() => {
    if (!runDir || !stageEntry) {
      setSurface(null);
      return;
    }
    let cancel = false;
    setLoading(true);
    api
      .surface({
        file: `${runDir}/${stageEntry.file}`,
        clip_axis: clip.on ? clip.axis : undefined,
        clip_value: clip.on ? clip.value : undefined,
        clip_keep: clip.on ? clip.keep : undefined,
        hide_groups: hidden.join(","),
      })
      .then((s) => !cancel && setSurface(s))
      .catch((e) => say(String(e), "error"))
      .finally(() => !cancel && setLoading(false));
    setPick(null);
    return () => {
      cancel = true;
    };
  }, [runDir, stageEntry?.file, stageEntry?.total_steps, clip, hidden, say]);

  // Structures and interfaces of the selected stage.
  useEffect(() => {
    let cancel = false;
    const load = (file?: string) => (runDir && file ? api.elements(`${runDir}/${file}`).catch((e) => (say(String(e), "error"), null)) : Promise.resolve(null));
    Promise.all([load(stageEntry?.structures_file), load(stageEntry?.interfaces_file)]).then(([structures, interfaces]) => !cancel && setExtras({ structures, interfaces }));
    return () => {
      cancel = true;
    };
  }, [runDir, stageEntry?.structures_file, stageEntry?.interfaces_file, stageEntry?.total_steps, say]);
  const overlay = useCallback((surface: Surface, quantity: Quantity, front: boolean): Overlay => {
    const qv = quantityValues(surface, quantity);
    let lo = Infinity, hi = -Infinity;
    if (qv && !quantity.categorical) for (const v of qv.values) (lo = Math.min(lo, v)), (hi = Math.max(hi, v));
    return { surface, quantity, colormap: "rainbow", bands: 0, range: lo <= hi ? [lo, hi] : [0, 1], front };
  }, []);
  const overlays = useMemo(() => {
    const list: Overlay[] = [];
    if (extras.interfaces && ov.interfaces) list.push(overlay(extras.interfaces, INTERFACE_QUANTITIES.find((q) => q.key === ov.iq)!, false));
    if (extras.structures && ov.structures) list.push(overlay(extras.structures, STRUCTURE_QUANTITIES.find((q) => q.key === ov.sq)!, ov.front));
    return list;
  }, [extras, ov, overlay]);
  const clipPlane = useMemo(() => (clip.on ? { axis: { x: 0, y: 1, z: 2 }[clip.axis as "x" | "y" | "z"], value: clip.value, above: clip.keep === "above" } : null), [clip]);
  const overlayLabels = (q: Quantity): string[] =>
    q.key === "structure" ? ["", ...(run?.structures ?? [])] : q.key === "yield" ? YIELD_LABELS : q.key === "cstate" ? COUPLING_LABELS : q.key === "istate" ? INTERFACE_LABELS : q.key === "iface" ? stageEntry?.interfaces?.map((i) => i.name) ?? [] : [];

  const openModel = async (path: string) => {
    if (dirty && file && !confirm(`Discard unsaved changes to ${file.path}?`)) return;
    try {
      const text = await api.readFile(path);
      setModel(path);
      setFile({ path, text });
      setDraft(text);
      setTab("build");
      const out = path.replace(/\.toml$/, "_out");
      if (tree.some((e) => e.kind === "run" && e.path === out)) {
        setRunDir(out);
        loadRun(out);
      }
    } catch (e) {
      say(String(e), "error");
    }
  };

  const openRun = (dir: string) => {
    setRunDir(dir);
    loadRun(dir);
    setTab("model");
  };

  const save = async (text: string) => {
    if (!file) return;
    try {
      await api.writeFile(file.path, text);
      setFile({ path: file.path, text });
      setDraft(text);
      say(`Saved ${file.path}`);
    } catch (e) {
      say(String(e), "error");
    }
  };

  const newModel = async () => {
    const name = prompt("Name of the new model file (in the project directory):", "model.toml");
    if (!name) return;
    const path = name.endsWith(".toml") ? name : `${name}.toml`;
    if (tree.some((e) => e.path === path)) {
      say(`${path} exists already`, "error");
      return;
    }
    try {
      await api.writeFile(path, NEW_MODEL);
      await refreshTree();
      await openModel(path);
    } catch (e) {
      say(String(e), "error");
    }
  };

  const check = async () => {
    if (!model) return;
    const r = await api.checkModel(model).catch((e) => ({ ok: false, output: "", error: String(e) }));
    if (r.output) say(r.output.trimEnd(), "out");
    if (r.error) say(r.error.trimEnd(), "error");
    if (r.ok) say(`${model}: check passed`);
  };

  const start = async () => {
    if (!model) return;
    if (dirty) say("Note: the model has unsaved changes; the saved file is run.", "error");
    try {
      const job = await api.run({ model, device, ranks });
      setJobs((j) => ({ ...j, [job.id]: job }));
      setRunDir(job.output);
      setRun(null);
      setHistory(null);
    } catch (e) {
      say(String(e), "error");
    }
  };

  const running = Object.values(jobs).filter((j) => j.status === "running");
  const range = plot.range ?? autoRange;
  const q = plot.quantity;
  const categories =
    q.key === "group" ? run?.groups ?? [] : q.key === "material" ? run?.materials ?? [] : q.key === "state" ? STATE_LABELS : q.key === "istate" ? INTERFACE_LABELS : [];
  const presentCategories = useMemo(() => {
    if (!surface || !q.categorical) return [];
    const data = surface.data.get(q.field);
    if (!data) return [];
    const set = new Set<number>();
    const n = q.field.startsWith("point:") ? surface.vertices : surface.cells;
    for (let i = 0; i < n; i++) set.add(q.value(data, i));
    return [...set].sort((a, b) => a - b);
  }, [surface, q]);
  const b = surface?.bounds;
  const axisIndex = { x: 0, y: 1, z: 2 }[clip.axis as "x" | "y" | "z"];

  const tree2 = tree.filter((e) => e.kind === "model" || e.kind === "run" || e.kind === "mesh");

  return (
    <div className="app">
      <header>
        <div className="brand">VISTRUM³ᴰ</div>
        <div className="toolbar">
          <span className="muted">model</span>
          <span className="mono current">{model ?? "none selected"}</span>
          <button onClick={check} disabled={!model}>
            Check
          </button>
          <select value={device} onChange={(e) => setDevice(e.target.value)} title="Compute device">
            <option value="auto">auto</option>
            <option value="gpu">GPU</option>
            <option value="cpu">CPU</option>
          </select>
          <label
            title={
              info?.launcher
                ? `Ranks (parts of the model, one GPU each), started with: ${info.launcher}`
                : "Ranks (parts of the model, one GPU each), run in one process"
            }
          >
            ranks <input type="number" min={1} value={ranks} onChange={(e) => setRanks(Math.max(1, +e.target.value))} />
          </label>
          <button className="primary" onClick={start} disabled={!model}>
            ▶ Run
          </button>
          {running.map((j) => (
            <button key={j.id} className="danger" onClick={() => api.stop(j.id).catch((e) => say(String(e), "error"))}>
              ■ Stop run {j.id}
            </button>
          ))}
        </div>
        <div className="status">
          {running.map((j) => {
            const p = progress[j.id];
            return (
              <span key={j.id} className="pill running">
                run {j.id}
                {p && p.event === "progress"
                  ? ` · stage ${p.stage + 1} ${p.name}${p.factor ? ` · trial factor ${p.factor.toFixed(4)}` : ""}${p.flow ? " · flow" : ""} · step ${p.stage_step} · ratio ${p.ratio.toExponential(2)} · ${Math.round(p.steps_per_second ?? 0)} steps/s`
                  : " · starting"}
              </span>
            );
          })}
          {info && <span className="muted small">{info.devices.length ? info.devices.length + " GPU" + (info.devices.length > 1 ? "s" : "") : "CPU only"}</span>}
        </div>
      </header>

      <aside className="left">
        <div className="panel-title">
          Project
          <span>
            <button className="link" onClick={newModel}>
              new model
            </button>
            <button className="link" onClick={refreshTree}>
              refresh
            </button>
          </span>
        </div>
        <div className="small muted mono root">{info?.root}</div>
        <ul className="tree">
          {tree2.map((e) => (
            <li
              key={e.path}
              className={`${e.kind} ${e.path === model || e.path === runDir ? "selected" : ""}`}
              onClick={() => (e.kind === "model" ? openModel(e.path) : e.kind === "run" ? openRun(e.path) : null)}
              title={e.path}
            >
              <span className="icon">{e.kind === "model" ? "▤" : e.kind === "run" ? "◆" : "△"}</span>
              {e.path}
            </li>
          ))}
        </ul>
        {run && runDir && (
          <>
            <div className="panel-title">Run: {run.title || runDir}</div>
            <div className="small muted">
              {run.zones.toLocaleString()} zones · {run.gridpoints.toLocaleString()} grid points · {run.ranks} rank(s)
            </div>
            <ul className="stages">
              {run.stages.map((s, i) => (
                <li key={s.index} className={i === stage ? "selected" : ""} onClick={() => setStage(i)}>
                  <span className={`dot ${s.converged ? "ok" : "bad"}`} />
                  {s.index + 1}. {s.name}
                  <span className="muted small">
                    {" "}
                    {s.safety
                      ? s.safety.factor === null
                        ? `factor of safety below ${s.safety.trials.length ? Math.min(...s.safety.trials.map((t) => t.factor)) : "?"}`
                        : s.safety.unstable === null
                          ? `factor of safety above ${s.safety.factor}`
                          : `factor of safety ${s.safety.factor.toFixed(3)}`
                      : s.dynamic
                        ? `dynamic ${s.dynamic.time.toPrecision(4)} s · ${s.steps} steps of ${s.dynamic.time_step.toExponential(2)} s`
                        : s.creep
                        ? `creep ${s.creep.time.toPrecision(4)} s · ${s.steps} steps · ${s.ratio.toExponential(1)}`
                        : s.flow
                        ? `${s.flow.consolidation ? "consolidation" : s.flow.steady ? "steady flow" : "flow"}${s.flow.steady ? "" : ` ${s.flow.time.toPrecision(4)} s`} · outflow ${s.flow.outflow.toExponential(2)} m³/s · ${s.steps} steps`
                        : s.thermal
                        ? `${s.thermal.steady ? "steady heat" : `heat ${s.thermal.time.toPrecision(4)} s`} · ${s.thermal.steps} thermal steps · ${s.steps} steps`
                        : `${s.steps} steps · ${s.ratio.toExponential(1)}`}
                    {s.interfaces?.map((f) => ` · ${f.name}: ${f.slipping} of ${f.pairs} slipping, ${f.open} open`).join("")}
                    {s.structures?.map((t) => ` · ${t.name}: axial ${formatValue(t.axial_min)} to ${formatValue(t.axial_max)}${t.yielding ? `, ${t.yielding} yielding` : ""}${t.slipping ? `, ${t.slipping} slipping` : ""}`).join("")}
                  </span>
                </li>
              ))}
            </ul>
          </>
        )}
      </aside>

      <main>
        <nav className="tabs">
          {(["model", "build", "editor", "histories"] as Tab[]).map((t) => (
            <button key={t} className={tab === t ? "active" : ""} onClick={() => setTab(t)}>
              {t === "model" ? "Results" : t === "build" ? `Build${dirty ? " •" : ""}` : t === "editor" ? `Data file${dirty ? " •" : ""}` : "Histories"}
            </button>
          ))}
          {tab === "model" && (
            <div className="view-buttons">
              {["iso", "+x", "-x", "+y", "-y", "+z", "-z"].map((d) => (
                <button key={d} onClick={() => setView((v) => ({ dir: d, seq: v.seq + 1 }))}>
                  {d}
                </button>
              ))}
              <button onClick={() => setShot((s) => s + 1)} title="Save the view as a PNG image">
                PNG
              </button>
            </div>
          )}
        </nav>
        <div className="tab-body">
          <div className={`model-tab ${tab === "model" ? "" : "hidden"}`}>
            <ModelView
              surface={surface}
              moved={!!stageEntry?.large_strain}
              plot={plot}
              view={view}
              screenshot={shot}
              onRange={(r, s) => {
                if (!plot.range) setAutoRange(r);
                setAutoScale(s);
              }}
              onPick={setPick}
              overlays={overlays}
              clip={clipPlane}
              onVectors={setVectorInfo}
            />
            {!surface && <div className="overlay-msg">{loading ? "Loading…" : runDir ? "No results yet." : "Open a model or a run from the project list."}</div>}
            {surface && (
              <div className="legend">
                <div className="legend-title">
                  {q.label}
                  {q.unit ? ` (${q.unit})` : ""}
                </div>
                {q.categorical ? (
                  presentCategories.map((c) => (
                    <div key={c} className="cat">
                      <span className="swatch" style={{ background: rgb(categoryColor(c)) }} />
                      {categories[c] ?? `#${c}`}
                    </div>
                  ))
                ) : (
                  <ColorBar map={plot.colormap} bands={plot.bands} range={range} unit={q.unit} />
                )}
                <div className="legend-foot">
                  {stageEntry && `stage ${stageEntry.index + 1}: ${stageEntry.name} · step ${stageEntry.total_steps}`}
                  {plot.deform && ` · deformation ×${formatValue(plot.scale > 0 ? plot.scale : autoScale)}`}
                </div>
                {plot.vectors && vectorInfo && (
                  <div className="legend-foot">
                    {plot.vectors === "principal" ? (
                      <>
                        principal stresses: <span style={{ color: rgb([0.25, 0.45, 1.0]) }}>compression</span>,{" "}
                        <span style={{ color: rgb([1.0, 0.3, 0.25]) }}>tension</span>; largest {formatValue(vectorInfo.max)} Pa
                      </>
                    ) : (
                      `${plot.vectors} arrows: largest ${formatValue(vectorInfo.max)} ${plot.vectors === "velocity" ? (stageEntry?.dynamic ? "m/s" : "m/step") : "m"}`
                    )}
                    {` shown ${formatValue(vectorInfo.length)} long`}
                  </div>
                )}
                {overlays.map((o) => (
                  <div key={o.quantity.key} className="legend-overlay">
                    <div className="legend-title">
                      {o.surface === extras.structures ? "Structures" : "Interfaces"}: {o.quantity.label}
                      {o.quantity.unit ? ` (${o.quantity.unit})` : ""}
                    </div>
                    {o.quantity.categorical ? (
                      <OverlayCategories overlay={o} labels={overlayLabels(o.quantity)} />
                    ) : (
                      <div className="small mono">
                        <span className="minibar" style={{ background: `linear-gradient(to right, ${[0, 0.25, 0.5, 0.75, 1].map((t) => rgb(colormap(o.colormap, t))).join(",")})` }} />
                        {formatValue(o.range[0])} to {formatValue(o.range[1])}
                      </div>
                    )}
                  </div>
                ))}
              </div>
            )}
            {pick && surface && <PickInfo surface={surface} pick={pick} run={run} onClose={() => setPick(null)} />}
          </div>
          {file && (
            <div className={tab === "build" ? "" : "hidden"}>
              <Builder key={file.path} path={file.path} text={draft} dirty={dirty} active={tab === "build"} onText={setDraft} onSave={save} onMeta={setBuildMeta} say={say} />
            </div>
          )}
          {tab === "build" && !file && <div className="empty">Open a model file from the project list, or start a new model.</div>}
          {tab === "editor" &&
            (file ? (
              <Editor path={file.path} text={draft} onChange={setDraft} onSave={save} />
            ) : (
              <div className="empty">Open a model file from the project list.</div>
            ))}
          {tab === "histories" && <Histories history={history} />}
        </div>
      </main>

      <aside className="right">
        {tab === "build" ? (
          <ModelSummary meta={buildMeta} />
        ) : (
        <>
        <div className="panel-title">Plot</div>
        <label className="field">
          Contour of
          <select
            value={q.key}
            onChange={(e) => {
              setPlot({ ...plot, quantity: QUANTITIES.find((x) => x.key === e.target.value)!, range: null });
              setManualRange(false);
            }}
          >
            {QUANTITIES.map((x) => (
              <option key={x.key} value={x.key}>
                {x.label}
              </option>
            ))}
          </select>
        </label>
        {!q.categorical && (
          <>
            <label className="field">
              Color map
              <select value={plot.colormap} onChange={(e) => setPlot({ ...plot, colormap: e.target.value })}>
                {COLORMAPS.map((c) => (
                  <option key={c}>{c}</option>
                ))}
              </select>
            </label>
            <label className="field">
              Bands
              <select value={plot.bands} onChange={(e) => setPlot({ ...plot, bands: +e.target.value })}>
                <option value={0}>smooth</option>
                {[6, 8, 10, 12, 16, 20].map((n) => (
                  <option key={n} value={n}>
                    {n}
                  </option>
                ))}
              </select>
            </label>
            <label className="check">
              <input
                type="checkbox"
                checked={manualRange}
                onChange={(e) => {
                  setManualRange(e.target.checked);
                  setPlot({ ...plot, range: e.target.checked ? autoRange : null });
                }}
              />
              Fixed range
            </label>
            {manualRange && plot.range && (
              <div className="range">
                <input type="number" value={plot.range[0]} step="any" onChange={(e) => setPlot({ ...plot, range: [+e.target.value, plot.range![1]] })} />
                <input type="number" value={plot.range[1]} step="any" onChange={(e) => setPlot({ ...plot, range: [plot.range![0], +e.target.value] })} />
              </div>
            )}
          </>
        )}
        <label className="check">
          <input type="checkbox" checked={plot.edges} onChange={(e) => setPlot({ ...plot, edges: e.target.checked })} />
          Zone edges
        </label>
        <label className="field">
          Zone opacity
          <input type="range" min={0.05} max={1} step={0.05} value={plot.opacity ?? 1} onChange={(e) => setPlot({ ...plot, opacity: +e.target.value })} />
        </label>
        <label className="field">
          Vectors
          <select value={plot.vectors ?? ""} onChange={(e) => setPlot({ ...plot, vectors: e.target.value as PlotSettings["vectors"] })}>
            <option value="">none</option>
            <option value="displacement">displacement</option>
            <option value="velocity">velocity</option>
            <option value="principal">principal stresses</option>
          </select>
        </label>
        {plot.vectors && (
          <label className="field">
            Longest vector (model units, 0 = automatic)
            <input type="number" min={0} step="any" value={plot.vectorScale ?? 0} onChange={(e) => setPlot({ ...plot, vectorScale: Math.max(0, +e.target.value) })} />
          </label>
        )}
        <label className="check">
          <input type="checkbox" checked={plot.deform} onChange={(e) => setPlot({ ...plot, deform: e.target.checked })} />
          Deformed shape
        </label>
        {plot.deform && (
          <label className="field">
            Scale (0 = automatic)
            <input type="number" min={0} step="any" value={plot.scale} onChange={(e) => setPlot({ ...plot, scale: Math.max(0, +e.target.value) })} />
          </label>
        )}

        <div className="panel-title">Cut</div>
        <label className="check">
          <input type="checkbox" checked={clip.on} onChange={(e) => setClip({ ...clip, on: e.target.checked, value: clip.value || (b ? (b[0][axisIndex] + b[1][axisIndex]) / 2 : 0) })} />
          Cut the model at a plane
        </label>
        {clip.on && b && (
          <>
            <div className="row">
              {["x", "y", "z"].map((a) => (
                <button key={a} className={clip.axis === a ? "active" : ""} onClick={() => setClip({ ...clip, axis: a, value: (b[0][{ x: 0, y: 1, z: 2 }[a as "x"]] + b[1][{ x: 0, y: 1, z: 2 }[a as "x"]]) / 2 })}>
                  {a}
                </button>
              ))}
              <button onClick={() => setClip({ ...clip, keep: clip.keep === "below" ? "above" : "below" })}>keep {clip.keep}</button>
            </div>
            <input
              type="range"
              min={b[0][axisIndex]}
              max={b[1][axisIndex]}
              step={(b[1][axisIndex] - b[0][axisIndex]) / 200 || 1}
              value={clip.value}
              onChange={(e) => setClip({ ...clip, value: +e.target.value })}
            />
            <div className="small mono">
              {clip.axis} = {formatValue(clip.value)}
            </div>
          </>
        )}

        {extras.structures && (
          <>
            <div className="panel-title">Structures</div>
            <label className="check">
              <input type="checkbox" checked={ov.structures} onChange={(e) => setOv({ ...ov, structures: e.target.checked })} />
              Show the structures
            </label>
            {ov.structures && (
              <>
                <label className="field">
                  Color by
                  <select value={ov.sq} onChange={(e) => setOv({ ...ov, sq: e.target.value })}>
                    {STRUCTURE_QUANTITIES.filter((q) => extras.structures!.data.has(q.field)).map((q) => (
                      <option key={q.key} value={q.key}>
                        {q.label}
                      </option>
                    ))}
                  </select>
                </label>
                <label className="check">
                  <input type="checkbox" checked={ov.front} onChange={(e) => setOv({ ...ov, front: e.target.checked })} />
                  In front of the zones
                </label>
              </>
            )}
          </>
        )}
        {extras.interfaces && (
          <>
            <div className="panel-title">Interfaces</div>
            <label className="check">
              <input type="checkbox" checked={ov.interfaces} onChange={(e) => setOv({ ...ov, interfaces: e.target.checked })} />
              Show the interfaces
            </label>
            {ov.interfaces && (
              <label className="field">
                Color by
                <select value={ov.iq} onChange={(e) => setOv({ ...ov, iq: e.target.value })}>
                  {INTERFACE_QUANTITIES.map((q) => (
                    <option key={q.key} value={q.key}>
                      {q.label}
                    </option>
                  ))}
                </select>
              </label>
            )}
            <div className="small muted">Interfaces inside the model show through a cut or lower zone opacity.</div>
          </>
        )}

        {run && run.groups.length > 1 && (
          <>
            <div className="panel-title">Zone groups</div>
            {run.groups.map((g, i) => (
              <label key={g} className="check">
                <input type="checkbox" checked={!hidden.includes(i)} onChange={(e) => setHidden(e.target.checked ? hidden.filter((h) => h !== i) : [...hidden, i])} />
                <span className="swatch" style={{ background: rgb(categoryColor(i)) }} /> {g}
              </label>
            ))}
          </>
        )}
        {surface && (
          <div className="small muted stats">
            showing {surface.cells.toLocaleString()} of {surface.totalCells.toLocaleString()} zones on the surface, {surface.faces.toLocaleString()} faces
          </div>
        )}
        </>
        )}
      </aside>

      <footer>
        <div className="panel-title">
          Console <button className="link" onClick={() => setLog([])}>clear</button>
        </div>
        <Console lines={log} />
      </footer>
    </div>
  );
}

/** The categories of an overlay that occur in it. */
function OverlayCategories({ overlay, labels }: { overlay: Overlay; labels: string[] }) {
  const present = useMemo(() => {
    const qv = quantityValues(overlay.surface, overlay.quantity);
    return qv ? [...new Set(qv.values)].sort((a, b) => a - b) : [];
  }, [overlay]);
  return (
    <>
      {present.map((c) => (
        <div key={c} className="cat">
          <span className="swatch" style={{ background: rgb(categoryColor(c)) }} />
          {labels[c] ?? `#${c}`}
        </div>
      ))}
    </>
  );
}

/** The model being built: its size, groups, materials and stages. */
function ModelSummary({ meta }: { meta: PreviewMeta | null }) {
  if (!meta) return <div className="small muted pad">The summary appears with the preview.</div>;
  const list = (title: string, items: string[]) => (
    <>
      <div className="panel-title">{title}</div>
      <ul className="plain">
        {items.map((x, i) => (
          <li key={i}>
            <span className="swatch" style={{ background: rgb(categoryColor(i)) }} /> {x}
          </li>
        ))}
      </ul>
    </>
  );
  return (
    <>
      <div className="panel-title">Model</div>
      <div className="small">
        {meta.zones.toLocaleString()} zones · {meta.gridpoints.toLocaleString()} grid points
      </div>
      {list("Zone groups", meta.groups)}
      {list("Materials", meta.materials)}
      {meta.sets.length > 0 && list("Grid-point sets", meta.sets)}
      <div className="panel-title">Stages</div>
      <ol className="plain">
        {meta.stages.map((s, i) => (
          <li key={i} className={i < meta.stage ? "" : "muted"}>
            {s}
          </li>
        ))}
      </ol>
      <div className="small muted">The preview shows the model after {meta.stage === meta.stages.length ? "all stages" : meta.stage === 0 ? "no stage" : `stage ${meta.stage}`}, before solving.</div>
    </>
  );
}

function PickInfo({ surface, pick, run, onClose }: { surface: Surface; pick: Pick; run: RunIndex | null; onClose: () => void }) {
  const c = pick.cell;
  const get = (name: string, comps: number) => {
    const d = surface.data.get(`cell:${name}`);
    return d ? Array.from(d.slice(c * comps, (c + 1) * comps)) : null;
  };
  const id = get("zone_id", 1)?.[0];
  const group = get("group", 1)?.[0] ?? 0;
  const mat = get("material", 1)?.[0] ?? 0;
  const st = get("state", 1)?.[0] ?? 0;
  const s = get("stress", 6);
  const p = get("principal_stress", 3);
  return (
    <div className="pick">
      <div className="panel-title">
        Zone {id} <button className="link" onClick={onClose}>close</button>
      </div>
      <table>
        <tbody>
          <tr><td>group</td><td>{run?.groups[group] ?? group}</td></tr>
          <tr><td>material</td><td>{run?.materials[mat] ?? mat}</td></tr>
          <tr><td>state</td><td>{STATE_LABELS[stateCategory(st)]}</td></tr>
          <tr><td>picked at</td><td className="mono">{pick.point.map((v) => formatValue(v)).join(", ")}</td></tr>
          {s && ["xx", "yy", "zz", "xy", "yz", "zx"].map((k, i) => (
            <tr key={k}><td>stress {k}</td><td className="mono">{formatValue(s[i], "Pa")}</td></tr>
          ))}
          {p && ["minimum", "intermediate", "maximum"].map((k, i) => (
            <tr key={k}><td>{k} principal</td><td className="mono">{formatValue(p[i], "Pa")}</td></tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function Console({ lines }: { lines: LogLine[] }) {
  const end = useRef<HTMLDivElement>(null);
  useEffect(() => {
    end.current?.scrollIntoView({ block: "end" });
  }, [lines]);
  return (
    <div className="console mono">
      {lines.map((l, i) => (
        <div key={i} className={l.kind}>
          <span className="muted">{l.t}</span> {l.text}
        </div>
      ))}
      <div ref={end} />
    </div>
  );
}
