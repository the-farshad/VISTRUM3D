import { useEffect, useMemo, useRef, useState } from "react";
import type { Edit } from "./api";
import { categoryColor } from "./fields";
import { rgb } from "./Legend";
import { tomlFloat } from "./schema";

type Obj = Record<string, unknown>;
type P2 = [number, number];
type Mode = "move" | "point" | "block" | "arc" | "delete";
interface Box {
  x: number;
  z: number;
  w: number;
  h: number;
}

interface Block {
  corners: number[];
  zones: number[];
  ratio: number[];
  group: string;
}
interface Arc {
  points: number[];
  center: P2;
}

const nums = (v: unknown, n: number): number[] | null =>
  Array.isArray(v) && v.length === n && v.every((x) => typeof x === "number") ? (v as number[]) : null;

/** Parameters 0..1 of the points splitting a side into n zones growing by
 * `ratio` (as the solver splits them). */
function split(n: number, ratio: number): number[] {
  const sizes = Array.from({ length: n }, (_, i) => ratio ** i);
  const total = sizes.reduce((a, b) => a + b, 0);
  const t = [0];
  for (const s of sizes) t.push(t[t.length - 1] + s / total);
  t[n] = 1;
  return t;
}

/** A point of a side from a to b at parameter t: straight, or along the
 * shorter arc around a center. */
function along(a: P2, b: P2, c: P2 | undefined, t: number): P2 {
  if (!c) return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
  const [ra, rb] = [Math.hypot(a[0] - c[0], a[1] - c[1]), Math.hypot(b[0] - c[0], b[1] - c[1])];
  const ta = Math.atan2(a[1] - c[1], a[0] - c[0]);
  let d = Math.atan2(b[1] - c[1], b[0] - c[0]) - ta;
  if (d > Math.PI) d -= 2 * Math.PI;
  else if (d <= -Math.PI) d += 2 * Math.PI;
  const r = ra + t * (rb - ra);
  return [c[0] + r * Math.cos(ta + t * d), c[1] + r * Math.sin(ta + t * d)];
}

/** A step of 1, 2 or 5 times a power of ten near `x`. */
function nice(x: number): number {
  if (!(x > 0)) return 1;
  const p = 10 ** Math.floor(Math.log10(x));
  const m = x / p;
  return (m < 1.5 ? 1 : m < 3.5 ? 2 : m < 7.5 ? 5 : 10) * p;
}

const HELP: Record<Mode, string> = {
  move: "drag points to move them, or the drawing to pan it (the wheel zooms)",
  point: "click to add a point (snapped to the step)",
  block: "click four points in order around the new block",
  arc: "click the two points of a side, then near the arc's center",
  delete: "click a block, the middle of an arc, or a point that nothing uses",
};

/** A drawing of an extrusion's cross-section (the x-z plane, z up): points,
 * blocks with their zones, and circular sides. Edits go to the model text
 * at `path` (the mesh table). */
export default function Sketch({ mesh, path, edit }: { mesh: Obj; path: (string | number)[]; edit: (e: Edit[]) => void }) {
  const points = useMemo(() => ((mesh.points as unknown[] | undefined) ?? []).map((p) => (nums(p, 2) ?? [0, 0]) as P2), [mesh.points]);
  const blocks = useMemo(
    (): Block[] =>
      ((mesh.blocks as Obj[] | undefined) ?? []).map((b) => ({
        corners: nums(b.corners, 4) ?? [],
        zones: nums(b.zones, 2) ?? [1, 1],
        ratio: nums(b.ratio, 2) ?? [1, 1],
        group: typeof b.group === "string" ? b.group : "default",
      })),
    [mesh.blocks],
  );
  const arcs = useMemo(
    (): Arc[] => ((mesh.arcs as Obj[] | undefined) ?? []).map((a) => ({ points: nums(a.points, 2) ?? [], center: (nums(a.center, 2) ?? [0, 0]) as P2 })),
    [mesh.arcs],
  );
  const [mode, setMode] = useState<Mode>("move");
  const [picked, setPicked] = useState<number[]>([]);
  const [drag, setDrag] = useState<{ i: number; p: P2 } | null>(null);
  useEffect(() => setPicked([]), [mode]);

  // The view (z up): the points with a margin, or as zoomed (mouse wheel)
  // and panned (dragging empty space in move mode).
  const pts = drag ? points.map((p, i) => (i === drag.i ? drag.p : p)) : points;
  const fit = useMemo((): Box => {
    const xs = points.map((p) => p[0]), zs = points.map((p) => p[1]);
    const lo = [Math.min(0, ...xs), Math.min(0, ...zs)], hi = [Math.max(1, ...xs), Math.max(1, ...zs)];
    const m = 0.08 * Math.max(hi[0] - lo[0], hi[1] - lo[1]);
    return { x: lo[0] - m, z: lo[1] - m, w: hi[0] - lo[0] + 2 * m, h: hi[1] - lo[1] + 2 * m };
  }, [points]);
  const [zoom, setZoom] = useState<Box | null>(null);
  const box = zoom ?? fit;
  const boxRef = useRef(box);
  boxRef.current = box;
  const [pan, setPan] = useState<{ at: [number, number]; from: Box } | null>(null);
  const [snap, setSnap] = useState<number | null>(null);
  const step = snap ?? nice(Math.max(box.w, box.h) / 40);
  const svg = useRef<SVGSVGElement>(null);
  const [size, setSize] = useState<[number, number]>([1, 1]);
  useEffect(() => {
    const el = svg.current;
    if (!el) return;
    const ob = new ResizeObserver(() => setSize([el.clientWidth || 1, el.clientHeight || 1]));
    ob.observe(el);
    // The wheel zooms around the cursor (a listener that may prevent the
    // page from scrolling).
    const wheel = (e: WheelEvent) => {
      e.preventDefault();
      const b = boxRef.current;
      const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(el.getScreenCTM()!.inverse());
      const [mx, mz, f] = [q.x, -q.y, e.deltaY > 0 ? 1.25 : 0.8];
      setZoom({ x: mx - (mx - b.x) * f, z: mz - (mz - b.z) * f, w: b.w * f, h: b.h * f });
    };
    el.addEventListener("wheel", wheel, { passive: false });
    return () => {
      ob.disconnect();
      el.removeEventListener("wheel", wheel);
    };
  }, []);
  const px = Math.max(box.w / size[0], box.h / size[1]);

  const arcOf = (p: number, q: number) => arcs.find((a) => (a.points[0] === p && a.points[1] === q) || (a.points[0] === q && a.points[1] === p));
  const side = (p: number, q: number, n: number, ratio: number): P2[] => {
    const a = arcOf(p, q);
    return split(n, ratio).map((t) => along(pts[p], pts[q], a?.center, t));
  };
  // Zone lines of each block: its sides split into its zones and the
  // inside interpolated from them (as the solver makes them).
  const grids = useMemo(() => {
    return blocks.map((b) => {
      const c = b.corners;
      if (c.length !== 4 || c.some((k) => k < 0 || k >= pts.length)) return null;
      const [nu, nv] = b.zones.map((n) => Math.max(1, Math.min(200, Math.round(n))));
      const [ru, rv] = b.ratio;
      const bottom = side(c[0], c[1], nu, ru), top = side(c[3], c[2], nu, ru), left = side(c[0], c[3], nv, rv), right = side(c[1], c[2], nv, rv);
      const param = (s: P2[]) => {
        const l = [0];
        for (let k = 1; k < s.length; k++) l.push(l[k - 1] + Math.hypot(s[k][0] - s[k - 1][0], s[k][1] - s[k - 1][1]));
        return l.map((v) => v / (l[l.length - 1] || 1));
      };
      const [pb, pt, pl, pr] = [param(bottom), param(top), param(left), param(right)];
      const P = c.map((k) => pts[k]);
      const at = (i: number, j: number): P2 => {
        if (j === 0) return bottom[i];
        if (j === nv) return top[i];
        if (i === 0) return left[j];
        if (i === nu) return right[j];
        const u = 0.5 * (pb[i] + pt[i]), v = 0.5 * (pl[j] + pr[j]);
        return [0, 1].map(
          (a) =>
            (1 - v) * bottom[i][a] + v * top[i][a] + (1 - u) * left[j][a] + u * right[j][a] -
            ((1 - u) * (1 - v) * P[0][a] + u * (1 - v) * P[1][a] + u * v * P[2][a] + (1 - u) * v * P[3][a]),
        ) as P2;
      };
      const lines: P2[][] = [];
      for (let j = 0; j <= nv; j++) lines.push(Array.from({ length: nu + 1 }, (_, i) => at(i, j)));
      for (let i = 0; i <= nu; i++) lines.push(Array.from({ length: nv + 1 }, (_, j) => at(i, j)));
      // The outline, with circular sides drawn smoothly.
      const fine = (p: number, q: number) => side(p, q, 24, 1);
      const outline = [...fine(c[0], c[1]), ...fine(c[1], c[2]), ...fine(c[2], c[3]), ...fine(c[3], c[0])];
      return { lines, outline };
    });
  }, [blocks, arcs, pts]);
  const groups = useMemo(() => [...new Set(blocks.map((b) => b.group))], [blocks]);

  const toModel = (e: React.MouseEvent): P2 => {
    const el = svg.current!;
    const m = el.getScreenCTM()!.inverse();
    const q = new DOMPoint(e.clientX, e.clientY).matrixTransform(m);
    return [q.x, -q.y];
  };
  const snapped = (p: P2): P2 => (step > 0 ? [Math.round(p[0] / step) * step, Math.round(p[1] / step) * step] : p);
  const nearest = (p: P2, within: number) => {
    let best = -1, d = within;
    pts.forEach((q, i) => {
      const e = Math.hypot(q[0] - p[0], q[1] - p[1]);
      if (e < d) [best, d] = [i, e];
    });
    return best;
  };
  const vec = (p: P2) => `[${tomlFloat(+p[0].toPrecision(12))}, ${tomlFloat(+p[1].toPrecision(12))}]`;

  const click = (e: React.MouseEvent) => {
    const p = toModel(e);
    const hit = nearest(p, 8 * px);
    if (mode === "point") {
      if (hit < 0) edit([{ op: "push", path: [...path, "points"], value: vec(snapped(p)) }]);
    } else if (mode === "block") {
      if (hit < 0 || picked.includes(hit)) return;
      const next = [...picked, hit];
      if (next.length < 4) return setPicked(next);
      setPicked([]);
      const n = Math.max(1, Math.round(Math.hypot(pts[next[1]][0] - pts[next[0]][0], pts[next[1]][1] - pts[next[0]][1]) / step / 2));
      const m = Math.max(1, Math.round(Math.hypot(pts[next[2]][0] - pts[next[1]][0], pts[next[2]][1] - pts[next[1]][1]) / step / 2));
      edit([{ op: "push", path: [...path, "blocks"], value: `{ corners = [${next.join(", ")}], zones = [${n}, ${m}] }` }]);
    } else if (mode === "arc") {
      if (picked.length < 2) {
        if (hit >= 0 && !picked.includes(hit)) setPicked([...picked, hit]);
        return;
      }
      // The center on the perpendicular bisector of the side nearest to the
      // click (so that both points are as far from it).
      const [a, b] = [pts[picked[0]], pts[picked[1]]];
      const q = hit >= 0 ? pts[hit] : snapped(p);
      const mid: P2 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
      const d = Math.hypot(b[0] - a[0], b[1] - a[1]);
      const n: P2 = [-(b[1] - a[1]) / d, (b[0] - a[0]) / d];
      const s = (q[0] - mid[0]) * n[0] + (q[1] - mid[1]) * n[1];
      const c: P2 = [mid[0] + s * n[0], mid[1] + s * n[1]];
      setPicked([]);
      if (Math.abs(s) > 1e-9 * d) edit([{ op: "push", path: [...path, "arcs"], value: `{ points = [${picked.join(", ")}], center = ${vec(c)} }` }]);
    } else if (mode === "delete") {
      // An arc (near the middle of its side), a point, or a block.
      const ai = arcs.findIndex((a) => a.points.length === 2 && a.points.every((k) => k < pts.length) && (() => {
        const m = along(pts[a.points[0]], pts[a.points[1]], a.center, 0.5);
        return Math.hypot(m[0] - p[0], m[1] - p[1]) < 8 * px;
      })());
      if (ai >= 0) return edit([{ op: "remove", path: [...path, "arcs", ai] }]);
      if (hit >= 0) {
        if (blocks.some((b) => b.corners.includes(hit)) || arcs.some((a) => a.points.includes(hit))) return;
        const edits: Edit[] = [{ op: "remove", path: [...path, "points", hit] }];
        blocks.forEach((b, i) => b.corners.some((k) => k > hit) && edits.push({ op: "set", path: [...path, "blocks", i, "corners"], value: `[${b.corners.map((k) => (k > hit ? k - 1 : k)).join(", ")}]` }));
        arcs.forEach((a, i) => a.points.some((k) => k > hit) && edits.push({ op: "set", path: [...path, "arcs", i, "points"], value: `[${a.points.map((k) => (k > hit ? k - 1 : k)).join(", ")}]` }));
        return edit(edits);
      }
      const bi = blocks.findIndex((b) => {
        if (b.corners.length !== 4 || b.corners.some((k) => k >= pts.length)) return false;
        let inside = false;
        const c = b.corners.map((k) => pts[k]);
        for (let i = 0, j = 3; i < 4; j = i++) {
          if (c[i][1] > p[1] !== c[j][1] > p[1] && p[0] < ((c[j][0] - c[i][0]) * (p[1] - c[i][1])) / (c[j][1] - c[i][1]) + c[i][0]) inside = !inside;
        }
        return inside;
      });
      if (bi >= 0) edit([{ op: "remove", path: [...path, "blocks", bi] }]);
    }
  };
  const down = (e: React.MouseEvent) => {
    if (mode !== "move") return;
    const i = nearest(toModel(e), 8 * px);
    if (i >= 0) setDrag({ i, p: pts[i] });
    else setPan({ at: [e.clientX, e.clientY], from: box });
  };
  const moveTo = (e: React.MouseEvent) => {
    if (drag) setDrag({ i: drag.i, p: snapped(toModel(e)) });
    else if (pan) setZoom({ ...pan.from, x: pan.from.x - (e.clientX - pan.at[0]) * px, z: pan.from.z + (e.clientY - pan.at[1]) * px });
  };
  const up = () => {
    setPan(null);
    if (!drag) return;
    const [p, q] = [drag.p, points[drag.i]];
    setDrag(null);
    if (p[0] !== q[0] || p[1] !== q[1]) edit([{ op: "set", path: [...path, "points", drag.i], value: vec(p) }]);
  };

  const poly = (l: P2[]) => l.map((p) => `${p[0]},${-p[1]}`).join(" ");
  const r = 4 * px;
  return (
    <div className="sketch">
      <div className="sketch-bar">
        {(["move", "point", "block", "arc", "delete"] as Mode[]).map((m) => (
          <button key={m} className={mode === m ? "active" : ""} onClick={() => setMode(m)}>
            {m}
          </button>
        ))}
        <button onClick={() => setZoom(null)} title="show all points">
          fit
        </button>
        <label title="points snap to multiples of this step (0: no snapping)">
          step
          <input type="number" min={0} value={step} step="any" onChange={(e) => setSnap(e.target.value === "" ? null : Math.max(0, +e.target.value))} style={{ width: 70 }} />
        </label>
      </div>
      <div className="muted small">
        Cross-section in the x-z plane (z up), extruded along y. {HELP[mode]}
        {picked.length > 0 && ` · picked ${picked.join(", ")}`}
      </div>
      <svg
        ref={svg}
        className="sketch-view"
        viewBox={`${box.x} ${-(box.z + box.h)} ${box.w} ${box.h}`}
        onClick={click}
        onMouseDown={down}
        onMouseMove={moveTo}
        onMouseUp={up}
        onMouseLeave={up}
      >
        {grids.map((g, i) =>
          g ? (
            <g key={i}>
              <polygon points={poly(g.outline)} fill={rgb(categoryColor(groups.indexOf(blocks[i].group) + 1))} fillOpacity={0.35} stroke="none" />
              {g.lines.map((l, k) => (
                <polyline key={k} points={poly(l)} fill="none" stroke="currentColor" strokeOpacity={0.45} strokeWidth={px} />
              ))}
              <polygon points={poly(g.outline)} fill="none" stroke="currentColor" strokeWidth={1.5 * px} />
            </g>
          ) : null,
        )}
        {arcs.map((a, i) =>
          a.points.length === 2 && a.points.every((k) => k < pts.length) ? (
            <circle key={i} cx={a.center[0]} cy={-a.center[1]} r={r * 0.6} fill="none" stroke="currentColor" strokeOpacity={0.6} strokeWidth={px} />
          ) : null,
        )}
        {pts.map((p, i) => (
          <g key={i}>
            <circle cx={p[0]} cy={-p[1]} r={r} className={picked.includes(i) || drag?.i === i ? "sketch-point on" : "sketch-point"} strokeWidth={px} />
            <text x={p[0] + 1.5 * r} y={-p[1] - 1.5 * r} fontSize={11 * px}>
              {i}
            </text>
          </g>
        ))}
      </svg>
      <div className="sketch-legend small">
        {groups.map((g, i) => (
          <span key={g} className="cat">
            <span className="swatch" style={{ background: rgb(categoryColor(i + 1)) }} />
            {g}
          </span>
        ))}
        <span className="muted">
          {" "}
          {blocks.length} blocks, {blocks.reduce((s, b) => s + b.zones[0] * b.zones[1], 0)} zones per layer
        </span>
      </div>
    </div>
  );
}
