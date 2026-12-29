// Client for the `vistrum serve` API.

export interface Info {
  version: string;
  root: string;
  devices: string[];
  launcher: string;
  mpi: boolean;
}

export interface Entry {
  path: string;
  kind: "model" | "mesh" | "run" | "dir" | "file";
}

export interface Job {
  id: number;
  model: string;
  output: string;
  command: string[];
  status: string;
  exit_code: number | null;
}

export interface StageEntry {
  index: number;
  name: string;
  steps: number;
  total_steps: number;
  ratio: number;
  converged: boolean;
  seconds: number;
  file: string;
  pieces: string[];
  safety?: Safety;
  flow?: Flow;
  /** Heat conduction before the mechanical steps. */
  thermal?: { steady: boolean; steps: number; ratio: number; time: number; time_step: number; converged: boolean; stopped: boolean };
  dynamic?: { time: number; time_step: number; stable_time_step: number };
  /** Creep stages: the creep time and the last creep time step. */
  creep?: { time: number; time_step: number };
  /** Models with interfaces: active, slipping and open pairs of grid-point copies. */
  interfaces?: { name: string; pairs: number; slipping: number; open: number }[];
  /** The grid has moved in large strain: the result's points are its coordinates. */
  large_strain?: boolean;
  /** Installed structures: their state, and the file of their elements. */
  structures?: { name: string; elements: number; nodes: number; linked: number; axial_min: number; axial_max: number; moment_max: number; slipping: number; yielding: number }[];
  structures_file?: string;
  /** Models with interfaces: the file of their faces. */
  interfaces_file?: string;
}

/** Groundwater flow or consolidation of a stage. */
export interface Flow {
  steady: boolean;
  steps: number;
  ratio: number;
  time: number;
  time_step: number;
  converged: boolean;
  inflow: number;
  outflow: number;
  consolidation?: boolean;
  mechanical_steps?: number;
  stopped?: boolean;
}

/** Outcome of a factor-of-safety stage. */
export interface Safety {
  factor: number | null;
  unstable: number | null;
  response_steps: number;
  trials: { factor: number; equilibrium: boolean; steps: number; ratio: number }[];
}

export interface RunIndex {
  title: string;
  ranks: number;
  zones: number;
  gridpoints: number;
  groups: string[];
  materials: string[];
  /** Structure names by index. */
  structures?: string[];
  stages: StageEntry[];
}

export interface History {
  columns: string[];
  data: number[][];
}

export interface Field {
  name: string;
  location: "point" | "cell";
  comps: number;
}

export interface Surface {
  vertices: number;
  faces: number;
  cells: number;
  totalCells: number;
  bounds: [number[], number[]];
  fields: Field[];
  positions: Float32Array;
  faceNodes: Uint32Array;
  faceOffsets: Uint32Array;
  faceCell: Uint32Array;
  data: Map<string, Float32Array>;
  /** Previews: the summary of the model. */
  meta?: PreviewMeta;
}

/** Summary of a model preview (`vistrum preview`). */
export interface PreviewMeta {
  stages: string[];
  /** Stages whose changes are made. */
  stage: number;
  groups: string[];
  materials: string[];
  sets: string[];
  zones: number;
  gridpoints: number;
  selected_zones: number | null;
  selected_points: number | null;
}

/** An edit of a model file: path of keys and indices, value as TOML text. */
export interface Edit {
  op: "set" | "remove" | "push" | "move";
  path: (string | number)[];
  value?: string;
  from?: number;
  to?: number;
}

/** A model's text as JSON, and what is wrong with it (null: nothing). */
export interface ModelState {
  model: Record<string, unknown> | null;
  error: string | null;
}

async function check(r: Response): Promise<Response> {
  if (!r.ok) {
    let msg = `${r.status} ${r.statusText}`;
    try {
      const j = await r.json();
      if (j.error) msg = j.error;
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return r;
}

const q = (o: Record<string, string | number | undefined>) =>
  Object.entries(o)
    .filter(([, v]) => v !== undefined && v !== "")
    .map(([k, v]) => `${k}=${encodeURIComponent(String(v))}`)
    .join("&");

export const api = {
  info: async (): Promise<Info> => (await check(await fetch("/api/info"))).json(),
  tree: async (): Promise<Entry[]> => (await check(await fetch("/api/tree"))).json(),
  readFile: async (path: string): Promise<string> =>
    (await check(await fetch(`/api/file?${q({ path })}`))).text(),
  writeFile: async (path: string, text: string): Promise<void> => {
    await check(await fetch(`/api/file?${q({ path })}`, { method: "PUT", body: text }));
  },
  checkModel: async (model: string): Promise<{ ok: boolean; output: string; error: string }> =>
    (
      await check(
        await fetch("/api/check", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify({ model }),
        }),
      )
    ).json(),
  jobs: async (): Promise<Job[]> => (await check(await fetch("/api/jobs"))).json(),
  run: async (req: { model: string; device?: string; ranks?: number; output?: string; restart?: string }): Promise<Job> =>
    (
      await check(
        await fetch("/api/jobs", {
          method: "POST",
          headers: { "content-type": "application/json" },
          body: JSON.stringify(req),
        }),
      )
    ).json(),
  stop: async (id: number): Promise<void> => {
    await check(await fetch(`/api/jobs/${id}/stop`, { method: "POST" }));
  },
  runIndex: async (path: string): Promise<RunIndex> => (await check(await fetch(`/api/run?${q({ path })}`))).json(),
  history: async (path: string): Promise<History> => (await check(await fetch(`/api/history?${q({ path })}`))).json(),
  surface: async (opts: {
    file: string;
    clip_axis?: string;
    clip_value?: number;
    clip_keep?: string;
    hide_groups?: string;
  }): Promise<Surface> => {
    const buf = await (await check(await fetch(`/api/surface?${q(opts)}`))).arrayBuffer();
    return decodeSurface(buf);
  },
  /** All lines or faces of a file of structures or interfaces. */
  elements: async (file: string): Promise<Surface> => decodeSurface(await (await check(await fetch(`/api/elements?${q({ file })}`))).arrayBuffer()),
  parseModel: async (text: string): Promise<ModelState> => post("/api/model/parse", { text }),
  editModel: async (text: string, edits: Edit[]): Promise<ModelState & { text: string }> => post("/api/model/edit", { text, edits }),
  preview: async (req: {
    model: string;
    text?: string;
    stage?: number;
    range?: unknown;
    hide_materials?: string;
    hide_groups?: string;
    clip_axis?: string;
    clip_value?: number;
    clip_keep?: string;
  }): Promise<Surface> => {
    const r = await check(await fetch("/api/preview", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(req) }));
    return decodeSurface(await r.arrayBuffer());
  },
};

async function post<T>(url: string, body: unknown): Promise<T> {
  const r = await check(await fetch(url, { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(body) }));
  return r.json();
}

export function decodeSurface(buf: ArrayBuffer): Surface {
  const hlen = new DataView(buf).getUint32(0, true);
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, hlen)));
  const base = 4 + hlen;
  const blobs = new Map<string, Float32Array | Uint32Array>();
  for (const b of header.blobs) {
    const n = b.bytes / 4;
    const view = b.type === "f32" ? new Float32Array(buf, base + b.offset, n) : new Uint32Array(buf, base + b.offset, n);
    blobs.set(b.name, view);
  }
  const data = new Map<string, Float32Array>();
  for (const f of header.fields as Field[]) {
    data.set(`${f.location}:${f.name}`, blobs.get(`${f.location}:${f.name}`) as Float32Array);
  }
  return {
    vertices: header.vertices,
    faces: header.faces,
    cells: header.cells,
    totalCells: header.total_cells,
    bounds: header.bounds,
    fields: header.fields,
    positions: blobs.get("positions") as Float32Array,
    faceNodes: blobs.get("face_nodes") as Uint32Array,
    faceOffsets: blobs.get("face_offsets") as Uint32Array,
    faceCell: blobs.get("face_cell") as Uint32Array,
    data,
    meta: header.meta ?? undefined,
  };
}

export type ServerEvent =
  | { type: "log"; job: number; line: string; stream?: string }
  | { type: "progress"; job: number; data: ProgressData }
  | { type: "job"; job: Job };

export interface ProgressData {
  event: "progress" | "stage";
  stage: number;
  name: string;
  step?: number;
  stage_step?: number;
  steps?: number;
  ratio: number;
  steps_per_second?: number;
  factor?: number | null;
  flow?: boolean;
  converged?: boolean;
  stopped?: boolean;
  seconds?: number;
}

export function connectEvents(onEvent: (e: ServerEvent) => void): () => void {
  let ws: WebSocket | null = null;
  let closed = false;
  const open = () => {
    const proto = location.protocol === "https:" ? "wss" : "ws";
    ws = new WebSocket(`${proto}://${location.host}/api/events`);
    ws.onmessage = (m) => onEvent(JSON.parse(m.data));
    ws.onclose = () => {
      if (!closed) setTimeout(open, 2000);
    };
  };
  open();
  return () => {
    closed = true;
    ws?.close();
  };
}
