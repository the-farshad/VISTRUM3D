// Plot quantities derived from result fields, and color maps.

import type { Surface } from "./api";

export interface Quantity {
  key: string;
  label: string;
  field: string; // "point:displacement", "cell:stress", ...
  categorical?: boolean;
  unit?: string;
  value: (v: Float32Array, i: number) => number;
}

const vec = (name: string, unit: string, location: "point" | "cell"): Quantity[] => {
  const f = `${location}:${name}`;
  return [
    { key: `${name}.mag`, label: `${name} magnitude`, field: f, unit, value: (v, i) => Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]) },
    { key: `${name}.x`, label: `${name} x`, field: f, unit, value: (v, i) => v[3 * i] },
    { key: `${name}.y`, label: `${name} y`, field: f, unit, value: (v, i) => v[3 * i + 1] },
    { key: `${name}.z`, label: `${name} z`, field: f, unit, value: (v, i) => v[3 * i + 2] },
  ];
};

const S = "cell:stress";
const P = "cell:principal_stress";
const E = "cell:effective_stress";

export const QUANTITIES: Quantity[] = [
  { key: "group", label: "cell group", field: "cell:group", categorical: true, value: (v, i) => v[i] },
  { key: "material", label: "material", field: "cell:material", categorical: true, value: (v, i) => v[i] },
  { key: "state", label: "plastic state", field: "cell:state", categorical: true, value: (v, i) => stateCategory(v[i]) },
  ...vec("displacement", "m", "point"),
  ...vec("velocity", "m/step", "point"),
  { key: "sxx", label: "stress xx", field: S, unit: "Pa", value: (v, i) => v[6 * i] },
  { key: "syy", label: "stress yy", field: S, unit: "Pa", value: (v, i) => v[6 * i + 1] },
  { key: "szz", label: "stress zz", field: S, unit: "Pa", value: (v, i) => v[6 * i + 2] },
  { key: "sxy", label: "stress xy", field: S, unit: "Pa", value: (v, i) => v[6 * i + 3] },
  { key: "syz", label: "stress yz", field: S, unit: "Pa", value: (v, i) => v[6 * i + 4] },
  { key: "szx", label: "stress zx", field: S, unit: "Pa", value: (v, i) => v[6 * i + 5] },
  { key: "smean", label: "mean stress", field: S, unit: "Pa", value: (v, i) => (v[6 * i] + v[6 * i + 1] + v[6 * i + 2]) / 3 },
  {
    key: "svm",
    label: "von Mises stress",
    field: S,
    unit: "Pa",
    value: (v, i) => {
      const [a, b, c, d, e, f] = [v[6 * i], v[6 * i + 1], v[6 * i + 2], v[6 * i + 3], v[6 * i + 4], v[6 * i + 5]];
      return Math.sqrt(0.5 * ((a - b) ** 2 + (b - c) ** 2 + (c - a) ** 2) + 3 * (d * d + e * e + f * f));
    },
  },
  { key: "s1", label: "minimum principal stress", field: P, unit: "Pa", value: (v, i) => v[3 * i] },
  { key: "s2", label: "intermediate principal stress", field: P, unit: "Pa", value: (v, i) => v[3 * i + 1] },
  { key: "s3", label: "maximum principal stress", field: P, unit: "Pa", value: (v, i) => v[3 * i + 2] },
  { key: "pp", label: "pore pressure", field: "point:pore_pressure", unit: "Pa", value: (v, i) => v[i] },
  { key: "sat", label: "saturation", field: "point:saturation", value: (v, i) => v[i] },
  { key: "temp", label: "temperature", field: "point:temperature", value: (v, i) => v[i] },
  { key: "exx", label: "effective stress xx", field: E, unit: "Pa", value: (v, i) => v[6 * i] },
  { key: "eyy", label: "effective stress yy", field: E, unit: "Pa", value: (v, i) => v[6 * i + 1] },
  { key: "ezz", label: "effective stress zz", field: E, unit: "Pa", value: (v, i) => v[6 * i + 2] },
  { key: "emean", label: "effective mean stress", field: E, unit: "Pa", value: (v, i) => (v[6 * i] + v[6 * i + 1] + v[6 * i + 2]) / 3 },
  { key: "eps", label: "plastic shear strain", field: "cell:plastic_shear_strain", value: (v, i) => v[i] },
  { key: "ept", label: "plastic tensile strain", field: "cell:plastic_tensile_strain", value: (v, i) => v[i] },
  { key: "pc", label: "preconsolidation pressure", field: "cell:preconsolidation_pressure", unit: "Pa", value: (v, i) => v[i] },
  { key: "sv", label: "specific volume", field: "cell:specific_volume", value: (v, i) => v[i] },
  { key: "cap", label: "cap pressure", field: "cell:cap_pressure", unit: "Pa", value: (v, i) => v[i] },
  { key: "evp", label: "plastic volumetric strain", field: "cell:plastic_volumetric_strain", value: (v, i) => v[i] },
  { key: "evd", label: "cyclic compaction", field: "cell:cyclic_compaction", value: (v, i) => v[i] },
  { key: "isn", label: "interface normal stress", field: "point:interface_normal_stress", unit: "Pa", value: (v, i) => v[i] },
  { key: "iss", label: "interface shear stress", field: "point:interface_shear_stress", unit: "Pa", value: (v, i) => v[i] },
  { key: "islip", label: "interface slip", field: "point:interface_slip", unit: "m", value: (v, i) => v[i] },
  { key: "istate", label: "interface state", field: "point:interface_state", categorical: true, value: (v, i) => interfaceCategory(v[i]) },
];

/** Quantities of model previews (before solving). */
export const PREVIEW_QUANTITIES: Quantity[] = [
  QUANTITIES[0],
  QUANTITIES[1],
  { key: "fixity", label: "fixed components", field: "point:fixity", categorical: true, value: (v, i) => v[i] },
  { key: "pressure", label: "face pressure", field: "point:pressure", unit: "Pa", value: (v, i) => v[i] },
  { key: "sel_cells", label: "cells in the region", field: "cell:selected", categorical: true, value: (v, i) => v[i] },
  { key: "sel_points", label: "nodes in the region", field: "point:selected", categorical: true, value: (v, i) => v[i] },
  ...QUANTITIES.filter((q) => ["szz", "sxx", "syy", "pp", "temp"].includes(q.key)).map((q) => (q.key.startsWith("s") ? { ...q, label: `initial ${q.label}` } : q)),
];

/** The value of a two-component array with the larger magnitude (the two
 * ends of an element). */
const larger = (v: Float32Array, i: number) => (Math.abs(v[2 * i]) >= Math.abs(v[2 * i + 1]) ? v[2 * i] : v[2 * i + 1]);

/** Quantities of structural elements (lines and triangles). */
export const STRUCTURE_QUANTITIES: Quantity[] = [
  // From category 1: the first colors differ from the gray of the cells.
  { key: "structure", label: "structure", field: "cell:structure", categorical: true, value: (v, i) => v[i] + 1 },
  { key: "axial", label: "axial force", field: "cell:axial_force", unit: "N", value: (v, i) => v[i] },
  { key: "shear", label: "shear force", field: "cell:shear_force", unit: "N", value: (v, i) => Math.hypot(v[2 * i], v[2 * i + 1]) },
  { key: "my", label: "moment about y (larger end)", field: "cell:moment_y", unit: "N m", value: larger },
  { key: "mz", label: "moment about z (larger end)", field: "cell:moment_z", unit: "N m", value: larger },
  { key: "torsion", label: "torsion", field: "cell:torsion", unit: "N m", value: (v, i) => v[i] },
  { key: "yield", label: "yield state", field: "cell:yield_state", categorical: true, value: (v, i) => flagCategory(v[i]) },
  ...(["xx", "yy", "xy"] as const).flatMap((c, k) => [
    { key: `n${c}`, label: `membrane force ${c} (surface axes)`, field: "cell:membrane_force", unit: "N/m", value: (v: Float32Array, i: number) => v[3 * i + k] },
    { key: `m${c}`, label: `bending moment ${c} (surface axes)`, field: "cell:bending_moment", unit: "N m/m", value: (v: Float32Array, i: number) => v[3 * i + k] },
  ]),
  { key: "cshear", label: "coupling shear force (stress on surfaces)", field: "point:coupling_shear_force", unit: "N/m or Pa", value: (v, i) => v[i] },
  { key: "cnormal", label: "coupling normal force (stress on surfaces)", field: "point:coupling_normal_force", unit: "N/m or Pa", value: (v, i) => v[i] },
  { key: "cstate", label: "coupling state", field: "point:coupling_state", categorical: true, value: (v, i) => flagCategory(v[i]) },
  { key: "sdisp", label: "displacement magnitude", field: "point:displacement", unit: "m", value: (v, i) => Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]) },
];
export const YIELD_LABELS = ["elastic", "yielding now", "yielded in the past"];
export const COUPLING_LABELS = ["bonded", "slipping now", "slipped in the past"];

/** Bits 1 now, 2 in the past to a category. */
export function flagCategory(bits: number): number {
  return bits & 1 ? 1 : bits & 2 ? 2 : 0;
}

/** Quantities of interface faces. */
export const INTERFACE_QUANTITIES: Quantity[] = [
  { key: "isn", label: "normal stress (compression positive)", field: "point:interface_normal_stress", unit: "Pa", value: (v, i) => v[i] },
  { key: "iss", label: "shear stress", field: "point:interface_shear_stress", unit: "Pa", value: (v, i) => v[i] },
  { key: "islip", label: "slip", field: "point:interface_slip", unit: "m", value: (v, i) => v[i] },
  { key: "istate", label: "state", field: "point:interface_state", categorical: true, value: (v, i) => interfaceCategory(v[i]) },
  { key: "iface", label: "interface", field: "cell:interface", categorical: true, value: (v, i) => v[i] },
];

/** Fixity bits (1 x, 2 y, 4 z) by value. */
export const FIXITY_LABELS = ["free", "x", "y", "x y", "z", "x z", "y z", "x y z"];
export const REGION_LABELS = ["outside", "in the region"];

export const INTERFACE_LABELS = ["elastic", "slipping now", "open now", "slipped in the past", "opened in the past"];

/** Interface state bits (1 slipping now, 2 open now, 4 slipped in the past,
 * 8 opened in the past) to a category. */
export function interfaceCategory(bits: number): number {
  if (bits & 2) return 2;
  if (bits & 1) return 1;
  if (bits & 8) return 4;
  if (bits & 4) return 3;
  return 0;
}

export const STATE_LABELS = [
  "elastic",
  "shear now",
  "tension now",
  "shear past",
  "tension past",
  "shear + tension past",
  "joint slip now",
  "joint opening now",
  "joint failure past",
  "cap now",
  "cap past",
];

/** Plastic state bits (1 shear now, 2 tension now, 4 shear past, 8 tension
 * past; on the plane of the weak-plane model 16 slip now, 32 opening now,
 * 64 slip past, 128 opening past; on the cap of the mohr-coulomb-cap model 256
 * now, 512 past) to a category. */
export function stateCategory(bits: number): number {
  if (bits & 1) return 1;
  if (bits & 2) return 2;
  if (bits & 16) return 6;
  if (bits & 32) return 7;
  if (bits & 256) return 9;
  if ((bits & 4) && (bits & 8)) return 5;
  if (bits & 4) return 3;
  if (bits & 8) return 4;
  if (bits & 192) return 8;
  if (bits & 512) return 10;
  return 0;
}

export function quantityValues(s: Surface, q: Quantity): { values: Float32Array; location: "point" | "cell" } | null {
  const data = s.data.get(q.field);
  if (!data) return null;
  const location = q.field.startsWith("point:") ? "point" : "cell";
  const n = location === "point" ? s.vertices : s.cells;
  const values = new Float32Array(n);
  for (let i = 0; i < n; i++) values[i] = q.value(data, i);
  return { values, location };
}

type Stops = [number, [number, number, number]][];

const MAPS: Record<string, Stops> = {
  rainbow: [
    [0, [0.0, 0.0, 0.85]],
    [0.25, [0.0, 0.7, 1.0]],
    [0.5, [0.1, 0.85, 0.2]],
    [0.75, [1.0, 0.85, 0.0]],
    [1, [0.9, 0.05, 0.05]],
  ],
  viridis: [
    [0, [0.267, 0.005, 0.329]],
    [0.25, [0.229, 0.322, 0.546]],
    [0.5, [0.128, 0.567, 0.551]],
    [0.75, [0.369, 0.789, 0.383]],
    [1, [0.993, 0.906, 0.144]],
  ],
  "cool-warm": [
    [0, [0.23, 0.299, 0.754]],
    [0.5, [0.865, 0.865, 0.865]],
    [1, [0.706, 0.016, 0.15]],
  ],
};

export const COLORMAPS = Object.keys(MAPS);

export function colormap(name: string, t: number, bands = 0): [number, number, number] {
  const stops = MAPS[name] ?? MAPS.rainbow;
  let x = Math.min(1, Math.max(0, t));
  if (bands > 0) x = Math.min(bands - 1, Math.floor(x * bands)) / Math.max(1, bands - 1);
  for (let k = 1; k < stops.length; k++) {
    const [t1, c1] = stops[k];
    const [t0, c0] = stops[k - 1];
    if (x <= t1) {
      const u = (x - t0) / (t1 - t0 || 1);
      return [c0[0] + u * (c1[0] - c0[0]), c0[1] + u * (c1[1] - c0[1]), c0[2] + u * (c1[2] - c0[2])];
    }
  }
  return stops[stops.length - 1][1];
}

/** Distinct colors for categories (cell groups, materials, states). */
export const CATEGORY_COLORS: [number, number, number][] = [
  [0.75, 0.75, 0.72],
  [0.86, 0.33, 0.25],
  [0.25, 0.55, 0.85],
  [0.95, 0.7, 0.2],
  [0.45, 0.75, 0.35],
  [0.62, 0.42, 0.78],
  [0.2, 0.75, 0.75],
  [0.85, 0.45, 0.65],
  [0.55, 0.45, 0.3],
  [0.4, 0.4, 0.45],
];

export function categoryColor(i: number): [number, number, number] {
  return CATEGORY_COLORS[((i % CATEGORY_COLORS.length) + CATEGORY_COLORS.length) % CATEGORY_COLORS.length];
}

export function formatValue(v: number, unit?: string): string {
  if (!isFinite(v)) return "—";
  const a = Math.abs(v);
  const s = a !== 0 && (a < 1e-3 || a >= 1e5) ? v.toExponential(3) : v.toPrecision(4);
  return unit ? `${s} ${unit}` : s;
}
