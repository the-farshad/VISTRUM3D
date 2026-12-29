import { useEffect, useRef } from "react";
import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { LineMaterial } from "three/examples/jsm/lines/LineMaterial.js";
import { LineSegments2 } from "three/examples/jsm/lines/LineSegments2.js";
import { LineSegmentsGeometry } from "three/examples/jsm/lines/LineSegmentsGeometry.js";
import { mergeGeometries } from "three/examples/jsm/utils/BufferGeometryUtils.js";
import type { Surface } from "./api";
import { categoryColor, colormap, quantityValues, type Quantity } from "./fields";

export interface PlotSettings {
  quantity: Quantity;
  colormap: string;
  bands: number; // 0 = smooth
  range: [number, number] | null; // null = automatic
  deform: boolean;
  scale: number; // deformation scale; 0 = automatic
  edges: boolean;
  /** Opacity of the zones (default 1), to see structures and interfaces inside. */
  opacity?: number;
  /** Vectors on the shown surface: "displacement" or "velocity" arrows at
   * the grid points, "principal" stresses at the zones, or none. */
  vectors?: "" | "displacement" | "velocity" | "principal";
  /** Length of the longest vector in model units (0 = automatic). */
  vectorScale?: number;
}

/** The largest vector drawn and its length on screen (model units). */
export interface VectorInfo {
  max: number;
  length: number;
}

/** Structures (lines) or interfaces (faces) drawn with the zones. */
export interface Overlay {
  surface: Surface;
  quantity: Quantity;
  colormap: string;
  bands: number;
  range: [number, number];
  /** Drawn in front of the zones. */
  front: boolean;
}

export interface Pick {
  cell: number; // index into the surface's cell fields
  point: [number, number, number];
}

interface Props {
  surface: Surface | null;
  /** The points are the moved grid (large strain), not the mesh. */
  moved: boolean;
  plot: PlotSettings;
  view: { dir: string; seq: number };
  screenshot: number;
  onRange: (r: [number, number], scale: number) => void;
  onPick: (p: Pick | null) => void;
  overlays?: Overlay[];
  /** The cut of the zones (axis 0, 1, 2; keep above or below), applied to the overlays. */
  clip?: { axis: number; value: number; above: boolean } | null;
  onVectors?: (v: VectorInfo | null) => void;
}

interface Scene {
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  model: THREE.Group;
  triad: { scene: THREE.Scene; camera: THREE.OrthographicCamera };
  render: () => void;
  triFace: Uint32Array;
  mesh: THREE.Mesh | null;
  bounds: THREE.Box3;
  /** Overlays, their line materials (sized to the view), and the factor
   * of the displacements added to the points. */
  extra: THREE.Group;
  lineMaterials: LineMaterial[];
  warp: number;
  /** Vector glyphs. */
  vectors: THREE.Group;
}

function label(text: string, color: string): THREE.Sprite {
  const c = document.createElement("canvas");
  c.width = c.height = 64;
  const g = c.getContext("2d")!;
  g.fillStyle = color;
  g.font = "bold 44px sans-serif";
  g.textAlign = "center";
  g.textBaseline = "middle";
  g.fillText(text, 32, 34);
  const s = new THREE.Sprite(new THREE.SpriteMaterial({ map: new THREE.CanvasTexture(c), depthTest: false }));
  s.scale.set(0.45, 0.45, 1);
  return s;
}

function makeTriad() {
  const scene = new THREE.Scene();
  const axes: [THREE.Vector3, string, string][] = [
    [new THREE.Vector3(1, 0, 0), "#e05050", "x"],
    [new THREE.Vector3(0, 1, 0), "#50c050", "y"],
    [new THREE.Vector3(0, 0, 1), "#5090f0", "z"],
  ];
  for (const [d, color, name] of axes) {
    scene.add(new THREE.ArrowHelper(d, new THREE.Vector3(), 1, color, 0.25, 0.12));
    const l = label(name, color);
    l.position.copy(d.clone().multiplyScalar(1.35));
    scene.add(l);
  }
  const camera = new THREE.OrthographicCamera(-1.7, 1.7, 1.7, -1.7, 0.1, 10);
  return { scene, camera };
}

export default function ModelView({ surface, moved, plot, view, screenshot, onRange, onPick, overlays, clip, onVectors }: Props) {
  const host = useRef<HTMLDivElement>(null);
  const sc = useRef<Scene | null>(null);

  // Scene, camera, controls and the render loop (render on demand).
  useEffect(() => {
    const el = host.current!;
    const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
    renderer.setPixelRatio(window.devicePixelRatio);
    renderer.setClearColor(0x1b222b);
    renderer.autoClear = false;
    renderer.localClippingEnabled = true;
    el.appendChild(renderer.domElement);
    const scene = new THREE.Scene();
    const camera = new THREE.PerspectiveCamera(35, 1, 0.01, 1e7);
    camera.up.set(0, 0, 1);
    scene.add(new THREE.AmbientLight(0xffffff, 0.55));
    const head = new THREE.DirectionalLight(0xffffff, 0.95);
    head.position.set(0.3, 0.4, 1);
    camera.add(head);
    scene.add(camera);
    const model = new THREE.Group();
    scene.add(model);
    const extra = new THREE.Group();
    scene.add(extra);
    const vectors = new THREE.Group();
    scene.add(vectors);
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = false;
    const triad = makeTriad();
    const s: Scene = {
      renderer,
      scene,
      camera,
      controls,
      model,
      triad,
      triFace: new Uint32Array(0),
      mesh: null,
      bounds: new THREE.Box3(new THREE.Vector3(-1, -1, -1), new THREE.Vector3(1, 1, 1)),
      extra,
      lineMaterials: [],
      warp: 0,
      vectors,
      render: () => {
        const w = el.clientWidth, h = el.clientHeight;
        renderer.setViewport(0, 0, w, h);
        renderer.setScissorTest(false);
        renderer.clear();
        renderer.render(scene, camera);
        // Axes triad in the lower-left corner, rotated with the view.
        const size = 90;
        renderer.setViewport(0, 0, size, size);
        renderer.setScissor(0, 0, size, size);
        renderer.setScissorTest(true);
        renderer.clearDepth();
        const dir = new THREE.Vector3().subVectors(camera.position, controls.target).normalize();
        triad.camera.position.copy(dir.multiplyScalar(4));
        triad.camera.up.copy(camera.up);
        triad.camera.lookAt(0, 0, 0);
        renderer.render(triad.scene, triad.camera);
        renderer.setScissorTest(false);
      },
    };
    sc.current = s;
    const resize = () => {
      const w = el.clientWidth, h = el.clientHeight;
      renderer.setSize(w, h);
      camera.aspect = w / Math.max(1, h);
      camera.updateProjectionMatrix();
      for (const m of s.lineMaterials) m.resolution.set(w, h);
      for (const c of s.vectors.children) if (c instanceof LineSegments2) c.material.resolution.set(w, h);
      s.render();
    };
    const ro = new ResizeObserver(resize);
    ro.observe(el);
    controls.addEventListener("change", s.render);

    // Click (without dragging) picks a zone.
    let down: [number, number] | null = null;
    const onDown = (e: PointerEvent) => (down = [e.clientX, e.clientY]);
    const onUp = (e: PointerEvent) => {
      if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4 || !s.mesh) return;
      const r = renderer.domElement.getBoundingClientRect();
      const ndc = new THREE.Vector2(((e.clientX - r.left) / r.width) * 2 - 1, -((e.clientY - r.top) / r.height) * 2 + 1);
      const ray = new THREE.Raycaster();
      ray.setFromCamera(ndc, camera);
      const hit = ray.intersectObject(s.mesh)[0];
      if (hit && hit.faceIndex !== undefined && hit.faceIndex !== null) {
        onPick({ cell: s.triFace[hit.faceIndex], point: [hit.point.x, hit.point.y, hit.point.z] });
      } else onPick(null);
    };
    renderer.domElement.addEventListener("pointerdown", onDown);
    renderer.domElement.addEventListener("pointerup", onUp);
    return () => {
      ro.disconnect();
      controls.dispose();
      renderer.dispose();
      el.removeChild(renderer.domElement);
      sc.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Geometry and colors.
  useEffect(() => {
    const s = sc.current;
    if (!s) return;
    for (const c of [...s.model.children]) {
      s.model.remove(c);
      const o = c as THREE.Mesh;
      o.geometry?.dispose();
      (o.material as THREE.Material)?.dispose();
    }
    s.mesh = null;
    if (!surface || surface.faces === 0) {
      s.render();
      return;
    }
    const q = plot.quantity;
    const qv = quantityValues(surface, q);
    let lo = Infinity, hi = -Infinity;
    if (qv && !q.categorical) {
      for (const v of qv.values) {
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
    }
    if (plot.range) [lo, hi] = plot.range;

    // Displacement scale: automatic = largest displacement shown as 5% of the
    // model size (in large strain at least the true shape).
    const disp = surface.data.get("point:displacement");
    const b = surface.bounds;
    const size = Math.hypot(b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]) || 1;
    let umax = 0;
    if (disp) for (let i = 0; i < surface.vertices; i++) umax = Math.max(umax, Math.hypot(disp[3 * i], disp[3 * i + 1], disp[3 * i + 2]));
    const autoScale = umax > 0 ? Math.max(moved ? 1 : 0, (0.05 * size) / umax) : 1;
    const scale = plot.deform && disp ? (plot.scale > 0 ? plot.scale : autoScale) : 0;
    onRange([lo, hi], autoScale);

    // The points of a moved grid are already deformed: exaggerate around them.
    const warp = scale && moved ? scale - 1 : scale;
    s.warp = warp;
    const P = surface.positions;
    const vx = (i: number, a: number) => P[3 * i + a] + (warp && disp ? warp * disp[3 * i + a] : 0);
    const color = (value: number): [number, number, number] =>
      q.categorical ? categoryColor(value) : colormap(plot.colormap, hi > lo ? (value - lo) / (hi - lo) : 0.5, plot.bands);

    let ntri = 0;
    for (let f = 0; f < surface.faces; f++) ntri += surface.faceOffsets[f + 1] - surface.faceOffsets[f] - 2;
    const pos = new Float32Array(9 * ntri);
    const col = new Float32Array(9 * ntri);
    const triFace = new Uint32Array(ntri);
    let t = 0;
    const edgeSet = new Set<string>();
    const edges: number[] = [];
    for (let f = 0; f < surface.faces; f++) {
      const a = surface.faceOffsets[f], e = surface.faceOffsets[f + 1];
      const cell = surface.faceCell[f];
      const cellColor = qv && qv.location === "cell" ? color(qv.values[cell]) : null;
      for (let k = a + 1; k + 1 < e; k++) {
        const tri = [surface.faceNodes[a], surface.faceNodes[k], surface.faceNodes[k + 1]];
        for (let j = 0; j < 3; j++) {
          const v = tri[j];
          for (let c = 0; c < 3; c++) pos[9 * t + 3 * j + c] = vx(v, c);
          const rgb = cellColor ?? (qv ? color(qv.values[v]) : [0.7, 0.7, 0.7]);
          col.set(rgb, 9 * t + 3 * j);
        }
        triFace[t++] = cell;
      }
      if (plot.edges) {
        for (let k = a; k < e; k++) {
          const p = surface.faceNodes[k], n = surface.faceNodes[k + 1 < e ? k + 1 : a];
          const key = p < n ? `${p},${n}` : `${n},${p}`;
          if (edgeSet.has(key)) continue;
          edgeSet.add(key);
          for (const v of [p, n]) edges.push(vx(v, 0), vx(v, 1), vx(v, 2));
        }
      }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute("position", new THREE.BufferAttribute(pos, 3));
    g.setAttribute("color", new THREE.BufferAttribute(col, 3));
    g.computeVertexNormals();
    const opacity = plot.opacity ?? 1;
    const mesh = new THREE.Mesh(
      g,
      new THREE.MeshLambertMaterial({
        vertexColors: true,
        side: THREE.DoubleSide,
        polygonOffset: true,
        polygonOffsetFactor: 1,
        polygonOffsetUnits: 1,
        transparent: opacity < 1,
        opacity,
        depthWrite: opacity >= 1,
      }),
    );
    s.model.add(mesh);
    s.mesh = mesh;
    s.triFace = triFace;
    if (edges.length) {
      const eg = new THREE.BufferGeometry();
      eg.setAttribute("position", new THREE.BufferAttribute(new Float32Array(edges), 3));
      s.model.add(new THREE.LineSegments(eg, new THREE.LineBasicMaterial({ color: 0x10151b, transparent: true, opacity: 0.55 * opacity, depthWrite: opacity >= 1 })));
    }
    const nb = new THREE.Box3(new THREE.Vector3(...b[0]), new THREE.Vector3(...b[1]));
    const first = s.bounds.min.x === -1 && s.bounds.max.x === 1;
    const changed = !nb.equals(s.bounds);
    s.bounds = nb;
    if (first || changed) setView(s, "iso");
    s.render();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [surface, plot, moved]);

  // Structures and interfaces, displaced like the zones and cut alike.
  useEffect(() => {
    const s = sc.current;
    if (!s) return;
    for (const c of [...s.extra.children]) {
      s.extra.remove(c);
      const o = c as THREE.Mesh;
      o.geometry?.dispose();
      (o.material as THREE.Material)?.dispose();
    }
    s.lineMaterials = [];
    const planes: THREE.Plane[] = [];
    if (clip) {
      const n = new THREE.Vector3();
      n.setComponent(clip.axis, clip.above ? 1 : -1);
      planes.push(new THREE.Plane(n, clip.above ? -clip.value : clip.value));
    }
    const el = host.current!;
    for (const ov of overlays ?? []) {
      const sf = ov.surface;
      if (!sf.faces) continue;
      const q = ov.quantity;
      const qv = quantityValues(sf, q);
      const [lo, hi] = ov.range;
      const color = (v: number): [number, number, number] => (q.categorical ? categoryColor(v) : colormap(ov.colormap, hi > lo ? (v - lo) / (hi - lo) : 0.5, ov.bands));
      const disp = sf.data.get("point:displacement");
      const P = sf.positions;
      const w = s.warp;
      const vx = (i: number, a: number) => P[3 * i + a] + (w && disp ? w * disp[3 * i + a] : 0);
      const at = (f: number, node: number): [number, number, number] => (qv ? color(qv.location === "cell" ? qv.values[sf.faceCell[f]] : qv.values[node]) : [0.9, 0.9, 0.9]);
      const seg: number[] = [], segCol: number[] = [], tri: number[] = [], triCol: number[] = [];
      for (let f = 0; f < sf.faces; f++) {
        const a = sf.faceOffsets[f], e = sf.faceOffsets[f + 1];
        const put = (pos: number[], col: number[], node: number) => {
          pos.push(vx(node, 0), vx(node, 1), vx(node, 2));
          col.push(...at(f, node));
        };
        if (e - a === 2) {
          put(seg, segCol, sf.faceNodes[a]);
          put(seg, segCol, sf.faceNodes[a + 1]);
        } else {
          for (let k = a + 1; k + 1 < e; k++) for (const node of [sf.faceNodes[a], sf.faceNodes[k], sf.faceNodes[k + 1]]) put(tri, triCol, node);
        }
      }
      if (seg.length) {
        const g = new LineSegmentsGeometry();
        g.setPositions(seg);
        g.setColors(segCol);
        const m = new LineMaterial({ vertexColors: true, linewidth: 4, depthTest: !ov.front, clippingPlanes: planes });
        m.resolution.set(el.clientWidth, el.clientHeight);
        const line = new LineSegments2(g, m);
        line.renderOrder = 2;
        s.extra.add(line);
        s.lineMaterials.push(m);
      }
      if (tri.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute("position", new THREE.BufferAttribute(new Float32Array(tri), 3));
        g.setAttribute("color", new THREE.BufferAttribute(new Float32Array(triCol), 3));
        g.computeVertexNormals();
        const m = new THREE.MeshLambertMaterial({ vertexColors: true, side: THREE.DoubleSide, clippingPlanes: planes, depthTest: !ov.front, polygonOffset: true, polygonOffsetFactor: -1, polygonOffsetUnits: -1 });
        const mesh = new THREE.Mesh(g, m);
        mesh.renderOrder = 1;
        s.extra.add(mesh);
      }
    }
    s.render();
  }, [overlays, clip, surface, plot, moved]);

  // Vectors on the surface, at the displaced points.
  useEffect(() => {
    const s = sc.current;
    if (!s) return;
    for (const c of [...s.vectors.children]) {
      s.vectors.remove(c);
      const o = c as THREE.Mesh;
      o.geometry?.dispose();
      (o.material as THREE.Material)?.dispose();
    }
    const kind = plot.vectors ?? "";
    const info = surface && kind ? drawVectors(s, surface, kind, plot.vectorScale ?? 0, host.current!) : null;
    onVectors?.(info);
    s.render();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [surface, plot, moved]);

  useEffect(() => {
    if (sc.current && view.seq > 0) setView(sc.current, view.dir);
  }, [view]);

  useEffect(() => {
    const s = sc.current;
    if (!s || screenshot === 0) return;
    s.render();
    const a = document.createElement("a");
    a.href = s.renderer.domElement.toDataURL("image/png");
    a.download = "vistrum-view.png";
    a.click();
  }, [screenshot]);

  return <div className="viewport" ref={host} />;
}

/** Glyphs across the largest extent of the model (one per bin of that size). */
const GLYPH_BINS = 28;

/** Typical spacing of the surface's grid points: the mean edge length of its faces. */
function spacing(sf: Surface): number {
  const P = sf.positions;
  let sum = 0, n = 0;
  for (let f = 0; f < sf.faces && n < 20000; f++) {
    const a = sf.faceOffsets[f], e = sf.faceOffsets[f + 1];
    for (let k = a; k < e; k++) {
      const p = sf.faceNodes[k], q = sf.faceNodes[k + 1 < e ? k + 1 : a];
      sum += Math.hypot(P[3 * p] - P[3 * q], P[3 * p + 1] - P[3 * q + 1], P[3 * p + 2] - P[3 * q + 2]);
      n++;
    }
  }
  return n ? sum / n : 1;
}

/** Eigenvalues (ascending) and unit eigenvectors of a symmetric tensor
 * [xx, yy, zz, xy, yz, zx] by cyclic Jacobi rotations. */
export function principal(t: ArrayLike<number>): { values: number[]; vectors: number[][] } {
  const m = [
    [t[0], t[3], t[5]],
    [t[3], t[1], t[4]],
    [t[5], t[4], t[2]],
  ];
  const v = [
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  for (let sweep = 0; sweep < 30; sweep++) {
    const off = m[0][1] ** 2 + m[0][2] ** 2 + m[1][2] ** 2;
    if (off <= 1e-24 * (m[0][0] ** 2 + m[1][1] ** 2 + m[2][2] ** 2) || off === 0) break;
    for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
      if (m[p][q] === 0) continue;
      const th = (m[q][q] - m[p][p]) / (2 * m[p][q]);
      const tt = (th >= 0 ? 1 : -1) / (Math.abs(th) + Math.sqrt(th * th + 1));
      const c = 1 / Math.sqrt(tt * tt + 1), sn = tt * c;
      for (let k = 0; k < 3; k++) {
        const a = m[k][p], b = m[k][q];
        m[k][p] = c * a - sn * b;
        m[k][q] = sn * a + c * b;
      }
      for (let k = 0; k < 3; k++) {
        const a = m[p][k], b = m[q][k];
        m[p][k] = c * a - sn * b;
        m[q][k] = sn * a + c * b;
      }
      for (let k = 0; k < 3; k++) {
        const a = v[k][p], b = v[k][q];
        v[k][p] = c * a - sn * b;
        v[k][q] = sn * a + c * b;
      }
    }
  }
  const order = [0, 1, 2].sort((a, b) => m[a][a] - m[b][b]);
  return { values: order.map((i) => m[i][i]), vectors: order.map((i) => [v[0][i], v[1][i], v[2][i]]) };
}

/** Arrows of a point vector field, or crosses of the principal stresses
 * (blue compression, red tension) at the zones of the surface: one per bin
 * of a grid over the model, lifted off the faces so that they show. */
function drawVectors(s: Scene, sf: Surface, kind: string, length: number, el: HTMLElement): VectorInfo | null {
  const disp = sf.data.get("point:displacement");
  const P = sf.positions;
  const w = s.warp;
  const vx = (i: number, a: number) => P[3 * i + a] + (w && disp ? w * disp[3 * i + a] : 0);
  const b = sf.bounds;
  const extent = Math.max(b[1][0] - b[0][0], b[1][1] - b[0][1], b[1][2] - b[0][2]) || 1;
  const bin = Math.max(spacing(sf), extent / GLYPH_BINS);
  // Outward normals of the faces (Newell), summed at their points.
  const vn = new Float32Array(3 * sf.vertices);
  const fn = new Float32Array(3 * sf.faces);
  for (let f = 0; f < sf.faces; f++) {
    const a = sf.faceOffsets[f], e = sf.faceOffsets[f + 1];
    let nx = 0, ny = 0, nz = 0;
    for (let k = a; k < e; k++) {
      const p = sf.faceNodes[k], q = sf.faceNodes[k + 1 < e ? k + 1 : a];
      nx += (vx(p, 1) - vx(q, 1)) * (vx(p, 2) + vx(q, 2));
      ny += (vx(p, 2) - vx(q, 2)) * (vx(p, 0) + vx(q, 0));
      nz += (vx(p, 0) - vx(q, 0)) * (vx(p, 1) + vx(q, 1));
    }
    const l = Math.hypot(nx, ny, nz) || 1;
    fn.set([nx / l, ny / l, nz / l], 3 * f);
    if (e - a > 2) for (let k = a; k < e; k++) for (let c = 0; c < 3; c++) vn[3 * sf.faceNodes[k] + c] += fn[3 * f + c];
  }
  const unit = (v: number[]) => {
    const l = Math.hypot(v[0], v[1], v[2]);
    return l > 0 ? [v[0] / l, v[1] / l, v[2] / l] : [0, 0, 0];
  };
  const binKey = (x: number, y: number, z: number) =>
    `${Math.floor((x - b[0][0]) / bin)},${Math.floor((y - b[0][1]) / bin)},${Math.floor((z - b[0][2]) / bin)}`;
  const len = length > 0 ? length : 0.9 * bin;
  if (kind === "principal") {
    const stress = sf.data.get("cell:stress");
    if (!stress) return null;
    // One cross per bin at the center of a shown face (the stress of its
    // zone), lifted along the face normal.
    const chosen = new Map<string, number>();
    const centerOf = (f: number) => {
      const a = sf.faceOffsets[f], e = sf.faceOffsets[f + 1];
      const c = [0, 0, 0];
      for (let k = a; k < e; k++) for (let d = 0; d < 3; d++) c[d] += vx(sf.faceNodes[k], d) / (e - a);
      return c;
    };
    for (let f = 0; f < sf.faces; f++) {
      if (sf.faceOffsets[f + 1] - sf.faceOffsets[f] < 3) continue;
      const c = centerOf(f);
      const key = binKey(c[0], c[1], c[2]);
      if (!chosen.has(key)) chosen.set(key, f);
    }
    let max = 0;
    const eig = new Map<number, { values: number[]; vectors: number[][] }>();
    for (const f of chosen.values()) {
      const c = sf.faceCell[f];
      if (!eig.has(c)) eig.set(c, principal(stress.subarray(6 * c, 6 * c + 6)));
      for (const x of eig.get(c)!.values) max = Math.max(max, Math.abs(x));
    }
    if (max === 0) return { max: 0, length: 0 };
    const pos: number[] = [], col: number[] = [];
    for (const f of chosen.values()) {
      const e = eig.get(sf.faceCell[f])!;
      const c = centerOf(f);
      const lift = 0.03 * bin;
      const o = [0, 1, 2].map((d) => c[d] + lift * fn[3 * f + d]);
      for (let k = 0; k < 3; k++) {
        const half = (0.5 * len * Math.abs(e.values[k])) / max;
        if (half <= 0) continue;
        const d = e.vectors[k];
        pos.push(o[0] - half * d[0], o[1] - half * d[1], o[2] - half * d[2], o[0] + half * d[0], o[1] + half * d[1], o[2] + half * d[2]);
        const rgb = e.values[k] < 0 ? [0.25, 0.45, 1.0] : [1.0, 0.3, 0.25];
        col.push(...rgb, ...rgb);
      }
    }
    const g = new LineSegmentsGeometry();
    g.setPositions(pos);
    g.setColors(col);
    const m = new LineMaterial({ vertexColors: true, linewidth: 2.5 });
    m.resolution.set(el.clientWidth, el.clientHeight);
    const line = new LineSegments2(g, m);
    line.renderOrder = 3;
    s.vectors.add(line);
    return { max, length: len };
  }
  const field = sf.data.get(`point:${kind}`);
  if (!field) return null;
  const chosen = new Map<string, number>();
  for (let i = 0; i < sf.vertices; i++) {
    const key = binKey(vx(i, 0), vx(i, 1), vx(i, 2));
    if (!chosen.has(key)) chosen.set(key, i);
  }
  let max = 0;
  for (const i of chosen.values()) max = Math.max(max, Math.hypot(field[3 * i], field[3 * i + 1], field[3 * i + 2]));
  if (max === 0) return { max: 0, length: 0 };
  // A unit arrow along +y from the origin (shaft and head), drawn with
  // the length of its vector and the thickness of the longest.
  const shaft = new THREE.CylinderGeometry(0.5, 0.5, 0.72, 8, 1, true).translate(0, 0.36, 0);
  const head = new THREE.ConeGeometry(1.4, 0.28, 12).translate(0, 0.86, 0);
  const arrow = mergeGeometries([shaft.toNonIndexed(), head.toNonIndexed()])!;
  shaft.dispose();
  head.dispose();
  const mesh = new THREE.InstancedMesh(arrow, new THREE.MeshLambertMaterial({ color: 0x15191f }), chosen.size);
  const up = new THREE.Vector3(0, 1, 0), dir = new THREE.Vector3(), q = new THREE.Quaternion();
  const mat = new THREE.Matrix4(), at = new THREE.Vector3(), sc = new THREE.Vector3();
  const thick = 0.12 * len;
  let k = 0;
  for (const i of chosen.values()) {
    const m = Math.hypot(field[3 * i], field[3 * i + 1], field[3 * i + 2]);
    if (m === 0) continue;
    dir.set(field[3 * i] / m, field[3 * i + 1] / m, field[3 * i + 2] / m);
    q.setFromUnitVectors(up, dir);
    const nrm = unit([vn[3 * i], vn[3 * i + 1], vn[3 * i + 2]]);
    const lift = 0.9 * thick;
    at.set(vx(i, 0) + lift * nrm[0], vx(i, 1) + lift * nrm[1], vx(i, 2) + lift * nrm[2]);
    sc.set(thick, (len * m) / max, thick);
    mat.compose(at, q, sc);
    mesh.setMatrixAt(k++, mat);
  }
  mesh.count = k;
  mesh.instanceMatrix.needsUpdate = true;
  mesh.renderOrder = 3;
  s.vectors.add(mesh);
  return { max, length: len };
}

function setView(s: Scene, dir: string) {
  const c = s.bounds.getCenter(new THREE.Vector3());
  const r = Math.max(1e-9, s.bounds.getSize(new THREE.Vector3()).length() / 2);
  const d = r / Math.sin(THREE.MathUtils.degToRad(s.camera.fov / 2)) * 1.05;
  const dirs: Record<string, [number, number, number]> = {
    iso: [1, -1.4, 0.9],
    "+x": [1, 0, 0],
    "-x": [-1, 0, 0],
    "+y": [0, 1, 0],
    "-y": [0, -1, 0],
    "+z": [0, 0.0001, 1],
    "-z": [0, 0.0001, -1],
  };
  const v = new THREE.Vector3(...(dirs[dir] ?? dirs.iso)).normalize();
  s.camera.position.copy(c.clone().add(v.multiplyScalar(d)));
  s.camera.near = d / 1000;
  s.camera.far = d * 100;
  s.camera.updateProjectionMatrix();
  s.controls.target.copy(c);
  s.controls.update();
  s.render();
}
