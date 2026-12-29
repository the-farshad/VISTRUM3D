import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, type Edit, type PreviewMeta, type Surface } from "./api";
import ModelView, { type Overlay, type Pick, type PlotSettings } from "./ModelView";
import { FIXITY_LABELS, PREVIEW_QUANTITIES, REGION_LABELS, STRUCTURE_QUANTITIES, categoryColor, formatValue } from "./fields";
import { ColorBar, rgb } from "./Legend";
import { REGION_FIELDS, SECTIONS, STAGE, label, tomlFloat, tomlText, tomlValue, type FieldSpec, type RefKind, type Section } from "./schema";
import Sketch from "./Sketch";

type Path = (string | number)[];
type Obj = Record<string, unknown>;

interface Ctx {
  edit: (edits: Edit[]) => void;
  names: Record<RefKind, string[]>;
  sets: string[];
  bounds: [number[], number[]] | null;
  /** Show a region in the preview (of nodes or of cells). */
  show: (region: unknown, points: boolean) => void;
}

interface Props {
  /** The model file (relative paths in it start from its directory). */
  path: string;
  /** The model's current text (possibly not saved). */
  text: string;
  dirty: boolean;
  /** Shown: the builder reads the model and updates the preview only then. */
  active: boolean;
  onText: (text: string) => void;
  onSave: (text: string) => void;
  onMeta: (meta: PreviewMeta | null) => void;
  say: (text: string, kind?: "info" | "error" | "out") => void;
}

/** Model builder: forms for the sections of the model file, edited in place
 * (comments and layout stay), and a preview of the model before solving. */
export default function Builder({ path, text, dirty, active, onText, onSave, onMeta, say }: Props) {
  const [model, setModel] = useState<Obj | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Set<string>>(() => new Set(["mesh", "stage"]));
  const textRef = useRef(text);
  textRef.current = text;
  const queue = useRef(Promise.resolve());

  // The model as JSON whenever the text changes (edits bring it along).
  const parsedFor = useRef<string | null>(null);
  useEffect(() => {
    if (!active || parsedFor.current === text) return;
    const t = setTimeout(() => {
      api
        .parseModel(text)
        .then((r) => {
          parsedFor.current = text;
          setModel(r.model);
          setError(r.error);
        })
        .catch((e) => say(String(e), "error"));
    }, 250);
    return () => clearTimeout(t);
  }, [text, active, say]);

  // Edits run one after another on the latest text.
  const edit = useCallback(
    (edits: Edit[]) => {
      queue.current = queue.current.then(async () => {
        try {
          const r = await api.editModel(textRef.current, edits);
          textRef.current = r.text;
          parsedFor.current = r.text;
          setModel(r.model);
          setError(r.error);
          onText(r.text);
        } catch (e) {
          say(String(e), "error");
        }
      });
    },
    [onText, say],
  );

  // Preview: the stages applied, a region shown, the plotted quantity.
  const [stage, setStage] = useState<number | null>(null);
  const [region, setRegion] = useState<{ region: unknown; points: boolean } | null>(null);
  const [showEmpty, setShowEmpty] = useState(false);
  const [surface, setSurface] = useState<Surface | null>(null);
  const [previewError, setPreviewError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [plot, setPlot] = useState<PlotSettings>({ quantity: PREVIEW_QUANTITIES[0], colormap: "rainbow", bands: 0, range: null, deform: false, scale: 0, edges: true });
  const [autoRange, setAutoRange] = useState<[number, number]>([0, 1]);
  const [view, setView] = useState({ dir: "iso", seq: 0 });
  const [pick, setPick] = useState<Pick | null>(null);
  const seq = useRef(0);
  const shown = useRef<string | null>(null);
  useEffect(() => {
    const key = JSON.stringify([path, text, stage, region, showEmpty]);
    if (!active || shown.current === key) return;
    const n = ++seq.current;
    const t = setTimeout(() => {
      setBusy(true);
      api
        .preview({ model: path, text, stage: stage ?? undefined, region: region?.region, hide_materials: showEmpty ? undefined : "0" })
        .then((s) => {
          if (n !== seq.current) return;
          shown.current = key;
          setSurface(s);
          setPreviewError(null);
          onMeta(s.meta ?? null);
        })
        .catch((e) => n === seq.current && setPreviewError(String(e instanceof Error ? e.message : e)))
        .finally(() => n === seq.current && setBusy(false));
    }, 400);
    return () => clearTimeout(t);
  }, [path, text, stage, region, showEmpty, active, onMeta]);
  useEffect(() => () => onMeta(null), [onMeta]);

  // Ctrl+S saves (after the edits under way, and that of the field being
  // typed in: leaving it commits it).
  const save = useRef(onSave);
  save.current = onSave;
  useEffect(() => {
    if (!active) return;
    const key = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "s") {
        e.preventDefault();
        (document.activeElement as HTMLElement | null)?.blur();
        setTimeout(() => queue.current.then(() => save.current(textRef.current)));
      }
    };
    window.addEventListener("keydown", key);
    return () => window.removeEventListener("keydown", key);
  }, [active]);

  const meta = surface?.meta;
  const names = useMemo(() => {
    const list = (k: string) => ((model?.[k] as Obj[] | undefined) ?? []).map((x) => String(x.name ?? ""));
    return {
      material: ["none", ...list("material")],
      group: meta?.groups ?? ["default", ...list("group")],
      motion: list("motion"),
      structure: list("structure"),
      interface: list("interface"),
    };
  }, [model, meta]);
  const ctx: Ctx = {
    edit,
    names,
    sets: meta?.sets ?? [],
    bounds: surface?.bounds ?? null,
    show: (r, points) => {
      setRegion({ region: r ?? {}, points });
      setPlot((p) => ({ ...p, quantity: PREVIEW_QUANTITIES.find((q) => q.key === (points ? "sel_points" : "sel_cells"))! }));
    },
  };
  const toggle = (key: string, on?: boolean) =>
    setOpen((s) => {
      const n = new Set(s);
      if (on ?? !n.has(key)) n.add(key);
      else n.delete(key);
      return n;
    });

  const q = plot.quantity;
  const categories = q.key === "group" ? meta?.groups ?? [] : q.key === "material" ? meta?.materials ?? [] : q.key === "fixity" ? FIXITY_LABELS : q.key.startsWith("sel_") ? REGION_LABELS : [];
  const present = useMemo(() => {
    if (!surface || !q.categorical) return [];
    const data = surface.data.get(q.field);
    if (!data) return [];
    const set = new Set<number>();
    const n = q.field.startsWith("point:") ? surface.vertices : surface.cells;
    for (let i = 0; i < n; i++) set.add(q.value(data, i));
    return [...set].sort((a, b) => a - b);
  }, [surface, q]);
  const stages = (model?.stage as Obj[] | undefined) ?? [];

  // The structures' lines, surfaces and cylinders as defined, colored by
  // structure.
  const [showLines, setShowLines] = useState(true);
  const structures = useMemo(() => (model?.structure as Obj[] | undefined) ?? [], [model]);
  const overlays = useMemo((): Overlay[] => {
    if (!showLines) return [];
    const pos: number[] = [], nodes: number[] = [], cell: number[] = [], offsets = [0];
    const points = (v: unknown) => (Array.isArray(v) ? v : []).filter((p): p is number[] => Array.isArray(p) && p.length === 3 && p.every((x) => typeof x === "number"));
    const add = (pts: number[][], si: number) => {
      for (const p of pts) {
        nodes.push(pos.length / 3);
        pos.push(...p);
      }
      offsets.push(nodes.length);
      cell.push(si);
    };
    structures.forEach((st, si) => {
      for (const line of Array.isArray(st.lines) ? (st.lines as unknown[]) : []) {
        const pts = points(line);
        for (let k = 1; k < pts.length; k++) add([pts[k - 1], pts[k]], si);
      }
      for (const poly of Array.isArray(st.surfaces) ? (st.surfaces as unknown[]) : []) {
        const pts = points(poly);
        if (pts.length === 3 || pts.length === 4) add(pts, si);
      }
      for (const c of Array.isArray(st.cylinders) ? (st.cylinders as Obj[]) : []) {
        const [a] = points([c.a]), [b] = points([c.b]);
        const r = typeof c.radius === "number" ? c.radius : 0;
        if (!a || !b || r <= 0) continue;
        const cross = (x: number[], y: number[]) => [x[1] * y[2] - x[2] * y[1], x[2] * y[0] - x[0] * y[2], x[0] * y[1] - x[1] * y[0]];
        const unit = (x: number[]) => x.map((c) => c / Math.hypot(...x));
        const d = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        if (Math.hypot(...d) === 0) continue;
        const e = unit(d);
        const u = unit(cross(e, Math.abs(e[0]) < 0.9 ? [1, 0, 0] : [0, 1, 0]));
        const v = cross(e, u);
        const n = 24;
        const at = (p: number[], k: number) => {
          const t = (2 * Math.PI * k) / n;
          return [0, 1, 2].map((i) => p[i] + r * (Math.cos(t) * u[i] + Math.sin(t) * v[i]));
        };
        for (let k = 0; k < n; k++) add([at(a, k), at(a, k + 1), at(b, k + 1), at(b, k)], si);
      }
    });
    if (!cell.length) return [];
    const surface: Surface = {
      vertices: pos.length / 3,
      faces: cell.length,
      cells: cell.length,
      totalCells: cell.length,
      bounds: [[0, 0, 0], [0, 0, 0]],
      fields: [{ name: "structure", location: "cell", comps: 1 }],
      positions: new Float32Array(pos),
      faceNodes: new Uint32Array(nodes),
      faceOffsets: new Uint32Array(offsets),
      faceCell: new Uint32Array(cell.map((_, i) => i)),
      data: new Map([["cell:structure", new Float32Array(cell)]]),
    };
    return [{ surface, quantity: STRUCTURE_QUANTITIES[0], colormap: "rainbow", bands: 0, range: [0, 1], front: true }];
  }, [structures, showLines]);

  return (
    <div className="builder">
      <div className="builder-forms">
        <div className="editor-bar">
          <span className="mono">{path}</span>
          <button onClick={() => queue.current.then(() => onSave(textRef.current))} disabled={!dirty}>
            Save (Ctrl+S)
          </button>
        </div>
        {error && <div className="build-error mono">{error}</div>}
        {!model && !error && <div className="muted small pad">Reading the model…</div>}
        {model &&
          SECTIONS.map((sec) => (
            <SectionView
              key={sec.key}
              sec={sec}
              value={model[sec.key]}
              ctx={ctx}
              open={open}
              toggle={toggle}
              onStage={(i) => setStage(i === null ? null : i + 1)}
            />
          ))}
        {model &&
          Object.keys(model)
            .filter((k) => k !== "title" && !SECTIONS.some((s) => s.key === k))
            .map((k) => (
              <div key={k} className="muted small pad">
                [{k}] is not part of the model format.
              </div>
            ))}
      </div>
      <div className="builder-preview">
        <div className="preview-bar">
          <label>
            after
            <select value={stage ?? ""} onChange={(e) => setStage(e.target.value === "" ? null : +e.target.value)}>
              <option value="">all stages</option>
              <option value={0}>no stage (mesh and groups)</option>
              {stages.map((s, i) => (
                <option key={i} value={i + 1}>
                  stage {i + 1}: {String(s.name ?? "")}
                </option>
              ))}
            </select>
          </label>
          <label>
            show
            <select value={q.key} onChange={(e) => setPlot({ ...plot, quantity: PREVIEW_QUANTITIES.find((x) => x.key === e.target.value)!, range: null })}>
              {PREVIEW_QUANTITIES.map((x) => (
                <option key={x.key} value={x.key}>
                  {x.label}
                </option>
              ))}
            </select>
          </label>
          <label className="check">
            <input type="checkbox" checked={showEmpty} onChange={(e) => setShowEmpty(e.target.checked)} /> empty cells
          </label>
          <label className="check">
            <input type="checkbox" checked={plot.edges} onChange={(e) => setPlot({ ...plot, edges: e.target.checked })} /> edges
          </label>
          {structures.length > 0 && (
            <label className="check">
              <input type="checkbox" checked={showLines} onChange={(e) => setShowLines(e.target.checked)} /> structures
            </label>
          )}
          <label className="check" title="opacity of the cells">
            opacity
            <input type="range" min={0.05} max={1} step={0.05} value={plot.opacity ?? 1} onChange={(e) => setPlot({ ...plot, opacity: +e.target.value })} style={{ width: 70 }} />
          </label>
          {region && (
            <span className="pill">
              region: {meta?.selected_cells ?? "?"} cells, {meta?.selected_points ?? "?"} nodes
              <button className="link" onClick={() => setRegion(null)}>
                clear
              </button>
            </span>
          )}
          <span className="view-buttons">
            {["iso", "+x", "-x", "+y", "-y", "+z", "-z"].map((d) => (
              <button key={d} onClick={() => setView((v) => ({ dir: d, seq: v.seq + 1 }))}>
                {d}
              </button>
            ))}
          </span>
        </div>
        <div className="preview-view">
          <ModelView surface={surface} moved={false} plot={plot} view={view} screenshot={0} onRange={(r) => setAutoRange(r)} onPick={setPick} overlays={overlays} />
          {(busy || previewError || !surface) && (
            <div className={`overlay-msg ${previewError ? "error-msg" : ""}`}>{previewError ? previewError : busy ? "Updating the preview…" : "No preview yet."}</div>
          )}
          {surface && !previewError && (
            <div className="legend">
              <div className="legend-title">
                {q.label}
                {q.unit ? ` (${q.unit})` : ""}
              </div>
              {q.categorical ? (
                present.map((c) => (
                  <div key={c} className="cat">
                    <span className="swatch" style={{ background: rgb(categoryColor(c)) }} />
                    {categories[c] ?? `#${c}`}
                  </div>
                ))
              ) : (
                <ColorBar map={plot.colormap} bands={plot.bands} range={autoRange} unit={q.unit} />
              )}
              <div className="legend-foot">
                {meta && (meta.stage === 0 ? "before the stages" : `after stage ${meta.stage}: ${meta.stages[meta.stage - 1]}`)}
                {busy && " · updating…"}
              </div>
              {overlays.length > 0 && (
                <div className="legend-overlay">
                  <div className="legend-title">Structures (as defined)</div>
                  {structures.map((st, i) => (
                    <div key={i} className="cat">
                      <span className="swatch" style={{ background: rgb(categoryColor(i + 1)) }} />
                      {String(st.name ?? `#${i + 1}`)} <span className="muted small">{String(st.type ?? "")}</span>
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
          {pick && surface && <PreviewPick surface={surface} pick={pick} meta={meta} onClose={() => setPick(null)} />}
        </div>
      </div>
    </div>
  );
}

function PreviewPick({ surface, pick, meta, onClose }: { surface: Surface; pick: Pick; meta?: PreviewMeta; onClose: () => void }) {
  const get = (name: string) => surface.data.get(`cell:${name}`)?.[pick.cell];
  const g = get("group") ?? 0;
  const m = get("material") ?? 0;
  return (
    <div className="pick">
      <div className="panel-title">
        Cell {get("cell_id")}{" "}
        <button className="link" onClick={onClose}>
          close
        </button>
      </div>
      <table>
        <tbody>
          <tr>
            <td>group</td>
            <td>{meta?.groups[g] ?? g}</td>
          </tr>
          <tr>
            <td>material</td>
            <td>{meta?.materials[m] ?? m}</td>
          </tr>
          <tr>
            <td>picked at</td>
            <td className="mono">{pick.point.map((v) => formatValue(v)).join(", ")}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

function SectionView({
  sec,
  value,
  ctx,
  open,
  toggle,
  onStage,
}: {
  sec: Section;
  value: unknown;
  ctx: Ctx;
  open: Set<string>;
  toggle: (k: string, on?: boolean) => void;
  onStage: (i: number | null) => void;
}) {
  const isOpen = open.has(sec.key);
  const items = sec.list ? ((value as Obj[] | undefined) ?? []) : [];
  const add = () => {
    ctx.edit([sec.list ? { op: "push", path: [sec.key], value: sec.init } : { op: "set", path: [sec.key], value: sec.init }]);
    toggle(sec.key, true);
    if (sec.list) toggle(`${sec.key}.${items.length}`, true);
  };
  return (
    <div className="section">
      <div className="section-head" onClick={() => toggle(sec.key)}>
        <span className="caret">{isOpen ? "▾" : "▸"}</span>
        {sec.label}
        {sec.list && <span className="muted small"> ({items.length})</span>}
        {!sec.list && value === undefined && <span className="muted small"> (none)</span>}
        <span className="grow" />
        {(sec.list || value === undefined) && (
          <button
            className="link"
            onClick={(e) => {
              e.stopPropagation();
              add();
            }}
          >
            ＋ add
          </button>
        )}
        {!sec.list && value !== undefined && sec.key !== "mesh" && (
          <button
            className="link"
            onClick={(e) => {
              e.stopPropagation();
              ctx.edit([{ op: "remove", path: [sec.key] }]);
            }}
          >
            remove
          </button>
        )}
      </div>
      {isOpen && !sec.list && value !== undefined && (
        <div className="section-body">
          {sec.key === "mesh" && (value as Obj).type === "extrusion" && <Sketch mesh={value as Obj} path={[sec.key]} edit={ctx.edit} />}
          <Fields fields={sec.fields} obj={value as Obj} path={[sec.key]} ctx={ctx} />
        </div>
      )}
      {isOpen &&
        sec.list &&
        items.map((it, i) => {
          const k = `${sec.key}.${i}`;
          const o = open.has(k);
          return (
            <div key={i} className="item">
              <div
                className="item-head"
                onClick={() => {
                  toggle(k);
                  if (sec.key === "stage") onStage(o ? null : i);
                }}
              >
                <span className="caret">{o ? "▾" : "▸"}</span>
                {sec.key === "stage" ? `${i + 1}. ` : ""}
                {String(it.name ?? `#${i + 1}`)}
                {sec.key === "material" && <span className="muted small"> {String(it.model ?? "")}</span>}
                {sec.key === "structure" && <span className="muted small"> {String(it.type ?? "")}</span>}
                <span className="grow" />
                <Mover path={[sec.key]} i={i} n={items.length} ctx={ctx} />
              </div>
              {o && (
                <div className="section-body">
                  {sec.key === "stage" ? <StageFields obj={it} path={[sec.key, i]} ctx={ctx} /> : <Fields fields={sec.fields} obj={it} path={[sec.key, i]} ctx={ctx} />}
                </div>
              )}
            </div>
          );
        })}
    </div>
  );
}

/** Move up, move down and remove buttons of an array element. */
function Mover({ path, i, n, ctx, removeAll }: { path: Path; i: number; n: number; ctx: Ctx; removeAll?: boolean }) {
  const stop = (f: () => void) => (e: React.MouseEvent) => {
    e.stopPropagation();
    f();
  };
  return (
    <span className="mover">
      <button className="link" disabled={i === 0} title="move up" onClick={stop(() => ctx.edit([{ op: "move", path, from: i, to: i - 1 }]))}>
        ↑
      </button>
      <button className="link" disabled={i === n - 1} title="move down" onClick={stop(() => ctx.edit([{ op: "move", path, from: i, to: i + 1 }]))}>
        ↓
      </button>
      <button className="link" title="remove" onClick={stop(() => ctx.edit([removeAll && n === 1 ? { op: "remove", path } : { op: "remove", path: [...path, i] }]))}>
        ✕
      </button>
    </span>
  );
}

/** The fields of a table: those of the schema that apply, then any others. */
function Fields({ fields, obj, path, ctx }: { fields: FieldSpec[]; obj: Obj; path: Path; ctx: Ctx }) {
  const shown = fields.filter((f) => !f.when || f.when(obj));
  const extra = Object.keys(obj).filter((k) => !fields.some((f) => f.key === k));
  return (
    <>
      {shown.map((f) => (
        <FieldRow key={f.key} spec={f} value={obj[f.key]} path={[...path, f.key]} ctx={ctx} />
      ))}
      {extra.map((k) => (
        <FieldRow key={k} spec={{ key: k, kind: "toml", help: "not used by this model" }} value={obj[k]} path={[...path, k]} ctx={ctx} />
      ))}
    </>
  );
}

/** A stage: its name, the entries it has, and a menu to add others. */
function StageFields({ obj, path, ctx }: { obj: Obj; path: Path; ctx: Ctx }) {
  const has = STAGE.filter((s) => s.key === "name" || obj[s.key] !== undefined);
  const absent = STAGE.filter((s) => s.key !== "name" && obj[s.key] === undefined);
  const extra = Object.keys(obj).filter((k) => !STAGE.some((s) => s.key === k));
  const add = (key: string) => {
    const s = STAGE.find((x) => x.key === key)!;
    const p = [...path, key];
    const first = (k: RefKind) => JSON.stringify(ctx.names[k][0] ?? "");
    const value =
      s.kind === "bool" || s.kind === "tribool" ? "true" : key === "water_table" ? "0.0" : key === "install" || key === "uninstall" ? `[${first("structure")}]` : (s.init ?? "{}");
    ctx.edit([s.kind === "list" ? { op: "push", path: p, value } : { op: "set", path: p, value }]);
  };
  return (
    <>
      {has.map((s) => (
        <div key={s.key} className="entry">
          {s.key !== "name" && (
            <button className="link entry-remove" title={`remove ${label(s)}`} onClick={() => ctx.edit([{ op: "remove", path: [...path, s.key] }])}>
              ✕
            </button>
          )}
          <FieldRow spec={s} value={obj[s.key]} path={[...path, s.key]} ctx={ctx} />
        </div>
      ))}
      {extra.map((k) => (
        <FieldRow key={k} spec={{ key: k, kind: "toml", help: "not a stage entry" }} value={obj[k]} path={[...path, k]} ctx={ctx} />
      ))}
      <select className="add-entry" value="" onChange={(e) => e.target.value && add(e.target.value)}>
        <option value="">＋ add an entry…</option>
        {absent.map((s) => (
          <option key={s.key} value={s.key}>
            {label(s)}
          </option>
        ))}
      </select>
    </>
  );
}

function FieldRow({ spec, value, path, ctx }: { spec: FieldSpec; value: unknown; path: Path; ctx: Ctx }) {
  const set = (v: string) => ctx.edit([{ op: "set", path, value: v }]);
  const remove = () => value !== undefined && ctx.edit([{ op: "remove", path }]);
  const title = (
    <span className="field-label" title={spec.help}>
      {label(spec)}
      {spec.unit && <span className="muted"> ({spec.unit})</span>}
      {spec.required && value === undefined && <span className="bad"> required</span>}
    </span>
  );
  const row = (input: React.ReactNode) => (
    <div className="frow">
      {title}
      <div className="finput">{input}</div>
      {spec.help && <div className="fhelp">{spec.help}</div>}
    </div>
  );
  switch (spec.kind) {
    case "float":
    case "int":
      return row(<NumInput value={value as number | undefined} int={spec.kind === "int"} onCommit={(x) => (x === null ? remove() : set(spec.kind === "int" ? String(Math.round(x)) : tomlFloat(x)))} />);
    case "string":
      return row(<TextInput value={(value as string | undefined) ?? ""} onCommit={(s) => (s === "" && !spec.required ? remove() : set(JSON.stringify(s)))} />);
    case "text":
      return row(<TextArea value={(value as string | undefined) ?? ""} onCommit={(s) => (s === "" ? remove() : set(tomlText(s)))} />);
    case "bool":
      return row(<input type="checkbox" checked={value === true} onChange={(e) => (e.target.checked ? set("true") : remove())} />);
    case "tribool":
      return row(
        <select value={value === undefined ? "" : String(value)} onChange={(e) => (e.target.value === "" ? remove() : set(e.target.value))}>
          <option value="">(unset)</option>
          <option value="true">true</option>
          <option value="false">false</option>
        </select>,
      );
    case "enum":
      return row(
        <select
          value={(value as string | undefined) ?? ""}
          onChange={(e) => {
            const t = spec.replace?.[e.target.value];
            if (t) ctx.edit([{ op: "set", path: path.slice(0, -1), value: t }]);
            else set(JSON.stringify(e.target.value));
          }}
        >
          {value === undefined && <option value="">(choose)</option>}
          {spec.options!.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>,
      );
    case "ref": {
      const opts = ctx.names[spec.ref!];
      const v = (value as string | undefined) ?? "";
      return row(
        <select value={v} onChange={(e) => (e.target.value === "" ? remove() : set(JSON.stringify(e.target.value)))}>
          {(!spec.required || v === "") && <option value="">{spec.required ? "(choose)" : "(none)"}</option>}
          {v !== "" && !opts.includes(v) && <option value={v}>{v} (not defined)</option>}
          {opts.map((o) => (
            <option key={o}>{o}</option>
          ))}
        </select>,
      );
    }
    case "vec2":
    case "vec3":
    case "ivec3": {
      const n = spec.kind === "vec2" ? 2 : 3;
      const int = spec.kind === "ivec3";
      return row(<VecInput n={n} int={int} value={value as number[] | undefined} onCommit={(a) => (a === null ? remove() : set(`[${a.map((x) => (int ? String(Math.round(x)) : tomlFloat(x))).join(", ")}]`))} />);
    }
    case "dof": {
      const s = (value as string | undefined) ?? "";
      return row(
        <span className="dof">
          {["x", "y", "z"].map((c) => (
            <label key={c}>
              <input
                type="checkbox"
                checked={s.toLowerCase().includes(c)}
                onChange={(e) => {
                  const next = ["x", "y", "z"].filter((d) => (d === c ? e.target.checked : s.toLowerCase().includes(d))).join("");
                  set(JSON.stringify(next));
                }}
              />
              {c}
            </label>
          ))}
        </span>,
      );
    }
    case "region":
      return <RegionEditor spec={spec} value={value as Obj | undefined} path={path} ctx={ctx} />;
    case "toml":
      return row(<TextInput mono value={value === undefined ? "" : tomlValue(value)} onCommit={(s) => (s.trim() === "" ? remove() : set(s))} />);
    case "object":
      if (value === undefined)
        return (
          <div className="frow">
            {title}
            <div className="finput">
              <button className="link" onClick={() => set(spec.init ?? "{}")}>
                ＋ add
              </button>
            </div>
            {spec.help && <div className="fhelp">{spec.help}</div>}
          </div>
        );
      return (
        <fieldset className="obj">
          <legend title={spec.help}>
            {label(spec)}
            <button className="link" title="remove" onClick={remove}>
              ✕
            </button>
          </legend>
          <Fields fields={spec.fields!} obj={value as Obj} path={path} ctx={ctx} />
        </fieldset>
      );
    case "list": {
      const items = (value as Obj[] | undefined) ?? [];
      return (
        <fieldset className="obj">
          <legend title={spec.help}>
            {label(spec)} <span className="muted small">({items.length})</span>
            <button className="link" onClick={() => ctx.edit([{ op: "push", path, value: spec.init ?? "{}" }])}>
              ＋ add
            </button>
          </legend>
          {items.map((it, i) => (
            <div key={i} className="list-item">
              <div className="list-head">
                <span className="mono small">{spec.title ? spec.title(it, i) : `#${i + 1}`}</span>
                <span className="grow" />
                <Mover path={path} i={i} n={items.length} ctx={ctx} removeAll />
              </div>
              <Fields fields={spec.fields!} obj={it} path={[...path, i]} ctx={ctx} />
            </div>
          ))}
        </fieldset>
      );
    }
  }
}

/** A region: intervals in x, y and z, a group, a set, a sphere or cylinder. */
function RegionEditor({ spec, value, path, ctx }: { spec: FieldSpec; value: Obj | undefined; path: Path; ctx: Ctx }) {
  const r = value ?? {};
  const b = ctx.bounds;
  const empty = Object.keys(r).length === 0;
  return (
    <div className="region-ed">
      <div className="region-head">
        <span className="field-label" title={spec.help}>
          region {empty && <span className="muted">(all)</span>}
        </span>
        <button className="link" title="show the region in the preview" onClick={() => ctx.show(r, !!spec.points)}>
          ◎ show
        </button>
      </div>
      {(["x", "y", "z"] as const).map((k, a) => (
        <div key={k} className="axis">
          <label>
            <input
              type="checkbox"
              checked={r[k] !== undefined}
              onChange={(e) =>
                e.target.checked
                  ? ctx.edit([{ op: "set", path: [...path, k], value: `[${tomlFloat(b ? b[0][a] : 0)}, ${tomlFloat(b ? b[1][a] : 0)}]` }])
                  : ctx.edit([{ op: "remove", path: [...path, k] }])
              }
            />
            {k}
          </label>
          {r[k] !== undefined && (
            <VecInput n={2} int={false} value={r[k] as number[]} onCommit={(v) => ctx.edit([v === null ? { op: "remove", path: [...path, k] } : { op: "set", path: [...path, k], value: `[${v.map(tomlFloat).join(", ")}]` }])} />
          )}
        </div>
      ))}
      <div className="axis">
        <span>group</span>
        <select
          value={(r.group as string | undefined) ?? ""}
          onChange={(e) => ctx.edit([e.target.value === "" ? { op: "remove", path: [...path, "group"] } : { op: "set", path: [...path, "group"], value: JSON.stringify(e.target.value) }])}
        >
          <option value="">(any)</option>
          {ctx.names.group.map((g) => (
            <option key={g}>{g}</option>
          ))}
        </select>
      </div>
      {(ctx.sets.length > 0 || r.set !== undefined) && (
        <div className="axis">
          <span>set</span>
          <select
            value={(r.set as string | undefined) ?? ""}
            onChange={(e) => ctx.edit([e.target.value === "" ? { op: "remove", path: [...path, "set"] } : { op: "set", path: [...path, "set"], value: JSON.stringify(e.target.value) }])}
          >
            <option value="">(any)</option>
            {ctx.sets.map((g) => (
              <option key={g}>{g}</option>
            ))}
          </select>
        </div>
      )}
      {REGION_FIELDS.filter((f) => f.kind === "toml").map((f) => (
        <div key={f.key} className="axis">
          <span title={f.help}>{f.key}</span>
          <TextInput mono placeholder={f.help} value={r[f.key] === undefined ? "" : tomlValue(r[f.key])} onCommit={(s) => ctx.edit([s.trim() === "" ? { op: "remove", path: [...path, f.key] } : { op: "set", path: [...path, f.key], value: s }])} />
        </div>
      ))}
    </div>
  );
}

/** A text input that commits on Enter or when it loses the focus. */
function TextInput({ value, onCommit, mono, placeholder }: { value: string; onCommit: (s: string) => void; mono?: boolean; placeholder?: string }) {
  const [s, setS] = useState(value);
  useEffect(() => setS(value), [value]);
  const commit = () => s !== value && onCommit(s);
  return (
    <input
      className={mono ? "mono" : ""}
      value={s}
      placeholder={placeholder}
      onChange={(e) => setS(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

function TextArea({ value, onCommit }: { value: string; onCommit: (s: string) => void }) {
  const [s, setS] = useState(value);
  useEffect(() => setS(value), [value]);
  return <textarea className="mono" rows={Math.min(20, Math.max(4, s.split("\n").length + 1))} value={s} onChange={(e) => setS(e.target.value)} onBlur={() => s !== value && onCommit(s)} />;
}

const show = (v: number | undefined, int: boolean) => (v === undefined ? "" : int ? String(v) : formatNumber(v));
const formatNumber = (v: number) => {
  const a = Math.abs(v);
  return a !== 0 && (a >= 1e5 || a < 1e-3) ? v.toExponential().replace("e+", "e") : String(v);
};
const parse = (s: string, int: boolean): number | null | undefined => {
  const t = s.trim();
  if (t === "") return null;
  const x = Number(t);
  if (!isFinite(x) || (int && !Number.isInteger(x))) return undefined;
  return x;
};

/** A number: empty for none; red while it is not a number. */
function NumInput({ value, int, onCommit }: { value: number | undefined; int: boolean; onCommit: (x: number | null) => void }) {
  const [s, setS] = useState(show(value, int));
  useEffect(() => setS(show(value, int)), [value, int]);
  const x = parse(s, int);
  const commit = () => {
    if (x === undefined || (x === null && value === undefined) || x === value) return;
    onCommit(x);
  };
  return (
    <input
      className={`num ${x === undefined ? "invalid" : ""}`}
      value={s}
      onChange={(e) => setS(e.target.value)}
      onBlur={commit}
      onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
    />
  );
}

/** n numbers; all empty for none. */
function VecInput({ n, int, value, onCommit }: { n: number; int: boolean; value: number[] | undefined; onCommit: (a: number[] | null) => void }) {
  const init = () => Array.from({ length: n }, (_, i) => show(value?.[i], int));
  const [s, setS] = useState(init);
  // eslint-disable-next-line react-hooks/exhaustive-deps
  useEffect(() => setS(init()), [JSON.stringify(value), n, int]);
  const xs = s.map((t) => parse(t, int));
  const commit = () => {
    if (xs.some((x) => x === undefined)) return;
    if (xs.every((x) => x === null)) {
      if (value !== undefined) onCommit(null);
      return;
    }
    if (xs.some((x) => x === null)) return;
    const a = xs as number[];
    if (value && a.length === value.length && a.every((x, i) => x === value[i])) return;
    onCommit(a);
  };
  return (
    <span className="vec">
      {s.map((t, i) => (
        <input
          key={i}
          className={`num ${xs[i] === undefined || (xs[i] === null && xs.some((x) => x !== null)) ? "invalid" : ""}`}
          value={t}
          onChange={(e) => setS(s.map((u, j) => (j === i ? e.target.value : u)))}
          onBlur={commit}
          onKeyDown={(e) => e.key === "Enter" && (e.target as HTMLInputElement).blur()}
        />
      ))}
    </span>
  );
}
