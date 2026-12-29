// The keys of model files, for the model builder: their kinds, units and
// help, and the values new entries start with.

export type Kind =
  | "float"
  | "int"
  | "string"
  | "text" // multi-line string (script source)
  | "bool" // false = key removed
  | "tribool" // unset, true or false
  | "enum"
  | "ref" // a name defined in the model (material, group, ...)
  | "vec2"
  | "vec3"
  | "ivec3"
  | "dof" // components "x", "y", "z"
  | "range"
  | "toml" // any value, edited as TOML text
  | "object"
  | "list";

export type RefKind = "material" | "group" | "motion" | "structure" | "interface";

export interface FieldSpec {
  key: string;
  label?: string;
  kind: Kind;
  unit?: string;
  help?: string;
  required?: boolean;
  options?: string[];
  ref?: RefKind;
  fields?: FieldSpec[];
  /** TOML text of a new value (objects, lists: of a new element). */
  init?: string;
  /** Lists: the title of an element. */
  title?: (item: Record<string, unknown>, i: number) => string;
  /** Shown only for objects where this holds (material properties by model). */
  when?: (obj: Record<string, unknown>) => boolean;
  /** Ranges of grid points (or faces) rather than of zones. */
  points?: boolean;
  /** Enums: TOML of the whole table for each option (choosing one replaces
   * the table, as for the mesh's type). */
  replace?: Record<string, string>;
}

const f = (key: string, unit?: string, help?: string, extra: Partial<FieldSpec> = {}): FieldSpec => ({ key, kind: "float", unit, help, ...extra });
const range = (points: boolean, help?: string): FieldSpec => ({ key: "range", kind: "range", points, help: help ?? (points ? "grid points in the range (no range: all)" : "zones whose centroid is in the range (no range: all)") });
const named = (item: Record<string, unknown>, i: number) => String(item.name ?? `#${i + 1}`);
const describe = (item: Record<string, unknown>, i: number) => {
  const r = item.range as Record<string, unknown> | undefined;
  const parts = r ? Object.entries(r).map(([k, v]) => `${k} ${JSON.stringify(v)}`) : ["all"];
  const what = item.material ?? item.dof ?? item.value ?? item.structure ?? item.power ?? item.coefficient ?? item.rate ?? "";
  return `${i + 1}. ${what} · ${parts.join(", ")}`;
};

const MODELS = [
  "elastic",
  "mohr-coulomb",
  "strain-softening",
  "hoek-brown",
  "ubiquitous-joint",
  "cam-clay",
  "drucker-prager",
  "double-yield",
  "burgers",
  "burgers-mohr",
  "power",
  "power-mohr",
  "finn",
  "null",
];
const is = (...m: string[]) => (o: Record<string, unknown>) => m.includes(String(o.model));
const MC = ["mohr-coulomb", "strain-softening", "ubiquitous-joint", "double-yield", "burgers-mohr", "power-mohr", "finn"];
const mc = is(...MC, "drucker-prager");
const softening = is("strain-softening", "double-yield");
const notCam = (o: Record<string, unknown>) => o.model !== "cam-clay" && o.model !== "null";

export const RANGE_FIELDS: FieldSpec[] = [
  { key: "x", kind: "vec2", help: "[min, max]" },
  { key: "y", kind: "vec2", help: "[min, max]" },
  { key: "z", kind: "vec2", help: "[min, max]" },
  { key: "group", kind: "ref", ref: "group" },
  { key: "set", kind: "string", help: "grid-point set of the mesh file" },
  { key: "sphere", kind: "toml", help: "{ center = [x, y, z], radius = r }" },
  { key: "cylinder", kind: "toml", help: "{ a = [x, y, z], b = [x, y, z], radius = r }" },
];

const MESH_TEMPLATES: Record<string, string> = {
  brick: '{ type = "brick", origin = [0.0, 0.0, 0.0], size = [10.0, 10.0, 10.0], zones = [10, 10, 10] }',
  gmsh: '{ type = "gmsh", file = "mesh.msh" }',
  parts: '{ type = "parts", dir = "parts" }',
  extrusion:
    '{ type = "extrusion", points = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], blocks = [{ corners = [0, 1, 2, 3], zones = [10, 10] }], extrude = { y = [0.0, 1.0], zones = 1 } }',
};
const extrusion = (o: Record<string, unknown>) => o.type === "extrusion";

export const MESH: FieldSpec[] = [
  { key: "type", kind: "enum", options: ["brick", "gmsh", "parts", "extrusion"], required: true, replace: MESH_TEMPLATES },
  { key: "origin", kind: "vec3", unit: "m", when: (o) => o.type === "brick", required: true },
  { key: "size", kind: "vec3", unit: "m", when: (o) => o.type === "brick", required: true },
  { key: "zones", kind: "ivec3", help: "zones along x, y and z", when: (o) => o.type === "brick", required: true },
  { key: "file", kind: "string", help: "Gmsh mesh (.msh), relative to the model file", when: (o) => o.type === "gmsh", required: true },
  { key: "dir", kind: "string", help: "directory written by vistrum partition", when: (o) => o.type === "parts", required: true },
  { key: "points", kind: "toml", help: "[[x, z], ...]: points of the cross-section (drawn above)", when: extrusion, required: true },
  {
    key: "blocks",
    kind: "list",
    init: "{ corners = [0, 1, 2, 3], zones = [4, 4] }",
    when: extrusion,
    title: (b, i) => `${i + 1}. ${JSON.stringify(b.corners ?? [])}${typeof b.group === "string" ? ` · ${b.group}` : ""}`,
    fields: [
      { key: "corners", kind: "toml", help: "[a, b, c, d]: points in order around the block", required: true },
      { key: "zones", kind: "toml", help: "[n1, n2]: zones along sides a-b (and d-c) and b-c (and a-d)", required: true },
      { key: "ratio", kind: "vec2", help: "size ratio of consecutive zones along those sides (default [1, 1])" },
      { key: "group", kind: "string", help: "zone group of its zones (default \"default\")" },
    ],
  },
  {
    key: "arcs",
    kind: "list",
    init: "{ points = [0, 1], center = [0.0, 0.0] }",
    when: extrusion,
    title: (a, i) => `${i + 1}. ${JSON.stringify(a.points ?? [])}`,
    fields: [
      { key: "points", kind: "toml", help: "[a, b]: the side's two points", required: true },
      { key: "center", kind: "vec2", help: "[x, z]: center of the circle (the shorter arc)", required: true },
    ],
  },
  {
    key: "extrude",
    kind: "object",
    init: "{ y = [0.0, 1.0], zones = 1 }",
    when: extrusion,
    required: true,
    fields: [
      { key: "y", kind: "vec2", unit: "m", help: "[from, to]", required: true },
      { key: "zones", kind: "int", required: true },
      f("ratio", undefined, "size ratio of consecutive zones along y (default 1)"),
    ],
  },
];

export const SETTINGS: FieldSpec[] = [
  { key: "gravity", kind: "vec3", unit: "m/s²" },
  f("damping", undefined, "local damping coefficient (default 0.8)"),
  { key: "check_interval", kind: "int", help: "steps between convergence checks (default 50)" },
];

export const WATER: FieldSpec[] = [
  f("density", "kg/m³", "default 1000"),
  f("bulk", "Pa", "bulk modulus of the water, default 2e9"),
  f("expansion", "1/K", "volumetric thermal expansion of the water (heating raises the pore pressures in undrained stages), default 0"),
];

export const MATERIAL: FieldSpec[] = [
  { key: "name", kind: "string", required: true },
  { key: "model", kind: "enum", options: MODELS, required: true },
  f("density", "kg/m³", undefined, { when: (o) => o.model !== "null" }),
  f("young", "Pa", "give young and poisson, or bulk and shear", { when: notCam }),
  f("poisson", undefined, undefined, { when: (o) => o.model !== "null" }),
  f("bulk", "Pa", undefined, { when: notCam }),
  f("shear", "Pa", undefined, { when: notCam }),
  f("cohesion", "Pa", undefined, { when: mc }),
  f("friction", "°", undefined, { when: mc }),
  f("dilation", "°", undefined, { when: is(...MC, "hoek-brown", "drucker-prager") }),
  f("tension", "Pa", "capped at cohesion / tan(friction)", { when: mc }),
  { key: "fit", kind: "enum", options: ["compression", "extension", "plane-strain"], help: "Mohr-Coulomb condition the cone matches (default compression)", when: is("drucker-prager") },
  f("qphi", undefined, "instead of cohesion, friction and fit: yield √J₂ + qφ σ − kφ ≤ 0", { when: is("drucker-prager") }),
  f("kphi", "Pa", undefined, { when: is("drucker-prager") }),
  f("qpsi", undefined, "flow potential √J₂ + qψ σ (default 0)", { when: is("drucker-prager") }),
  { key: "cohesion_table", kind: "toml", help: "[[plastic shear strain, cohesion], ...]", when: softening },
  { key: "friction_table", kind: "toml", help: "[[plastic shear strain, degrees], ...]", when: softening },
  { key: "dilation_table", kind: "toml", help: "[[plastic shear strain, degrees], ...]", when: softening },
  { key: "tension_table", kind: "toml", help: "[[plastic tensile strain, tensile strength], ...]", when: softening },
  { key: "cap_table", kind: "toml", help: "[[plastic volumetric strain, cap pressure], ...]", when: is("double-yield"), required: true },
  f("kelvin_shear", "Pa", "shear modulus of the Kelvin body", { when: is("burgers", "burgers-mohr") }),
  f("kelvin_viscosity", "Pa s", "0: no Kelvin body", { when: is("burgers", "burgers-mohr") }),
  f("maxwell_viscosity", "Pa s", "0: no Maxwell dashpot", { when: is("burgers", "burgers-mohr") }),
  f("creep_constant", "1/(Pa^n s)", "uniaxial creep rate A qⁿ", { when: is("power", "power-mohr") }),
  f("creep_exponent", undefined, "n (at least 1)", { when: is("power", "power-mohr") }),
  f("c1", undefined, "Byrne's C1: compaction C1 γ exp(−C2 εvd / γ) per cycle of amplitude γ; or relative_density", { when: is("finn") }),
  f("c2", undefined, "Byrne's C2 (default 0.4 / C1)", { when: is("finn") }),
  f("relative_density", "%", "instead of c1: C1 = 7600 Dr^−2.5, C2 = 0.4 / C1", { when: is("finn") }),
  f("ucs", "Pa", "uniaxial compressive strength of the intact rock", { when: is("hoek-brown") }),
  f("mb", undefined, "give mb, s and a, or gsi and mi", { when: is("hoek-brown") }),
  f("s", undefined, undefined, { when: is("hoek-brown") }),
  f("a", undefined, undefined, { when: is("hoek-brown") }),
  f("gsi", undefined, "geological strength index", { when: is("hoek-brown") }),
  f("mi", undefined, undefined, { when: is("hoek-brown") }),
  f("disturbance", undefined, "disturbance factor D (default 0)", { when: is("hoek-brown") }),
  f("joint_dip", "°", undefined, { when: is("ubiquitous-joint") }),
  f("joint_dip_direction", "°", "clockwise from y seen from above", { when: is("ubiquitous-joint") }),
  f("joint_cohesion", "Pa", undefined, { when: is("ubiquitous-joint") }),
  f("joint_friction", "°", undefined, { when: is("ubiquitous-joint") }),
  f("joint_dilation", "°", undefined, { when: is("ubiquitous-joint") }),
  f("joint_tension", "Pa", undefined, { when: is("ubiquitous-joint") }),
  f("lambda", undefined, "slope of the normal consolidation line", { when: is("cam-clay") }),
  f("kappa", undefined, "slope of the swelling line", { when: is("cam-clay") }),
  f("critical_state_ratio", undefined, "M", { when: is("cam-clay") }),
  f("preconsolidation_pressure", "Pa", undefined, { when: is("cam-clay") }),
  f("reference_pressure", "Pa", "p₁", { when: is("cam-clay") }),
  f("reference_volume", undefined, "specific volume at p₁ on the normal consolidation line", { when: is("cam-clay") }),
  f("bulk_max", "Pa", "largest bulk modulus", { when: is("cam-clay") }),
  f("porosity", undefined, "models with pore water (default 0.5)", { when: (o) => o.model !== "null" }),
  f("hydraulic_conductivity", "m/s", "or mobility", { when: (o) => o.model !== "null" }),
  f("mobility", "m²/(Pa s)", undefined, { when: (o) => o.model !== "null" }),
  { key: "retention", kind: "toml", help: "{ alpha = 1.0e-4, n = 1.8, residual = 0.1 }: van Genuchten curve for unsaturated flow (alpha in 1/Pa)", when: (o) => o.model !== "null" },
  f("conductivity", "W/(m K)", "heat conduction", { when: (o) => o.model !== "null" }),
  f("specific_heat", "J/(kg K)", undefined, { when: (o) => o.model !== "null" }),
  f("expansion", "1/K", "linear thermal expansion", { when: (o) => o.model !== "null" }),
];

export const GROUP: FieldSpec[] = [{ key: "name", kind: "string", required: true }, range(false, "zones whose centroid is in the range; groups apply in order")];

export const INTERFACE: FieldSpec[] = [
  { key: "name", kind: "string", required: true },
  { key: "between", kind: "toml", help: '["group a", "group b"]: faces between zones of two groups' },
  { key: "range", kind: "range", points: true, help: "faces whose grid points are all in the range" },
  f("normal_stiffness", "Pa/m", undefined, { required: true }),
  f("shear_stiffness", "Pa/m", undefined, { required: true }),
  f("friction", "°"),
  f("cohesion", "Pa"),
  f("dilation", "°"),
  f("tension", "Pa"),
  { key: "sliding", kind: "enum", options: ["small", "large"], help: "large: contact that follows the sliding (needs between; also separate grids)" },
];

const surface = (o: Record<string, unknown>) => ["shell", "liner", "geogrid"].includes(String(o.type));
const bending = (o: Record<string, unknown>) => o.type === "beam" || o.type === "pile";
export const STRUCTURE: FieldSpec[] = [
  { key: "name", kind: "string", required: true },
  { key: "type", kind: "enum", options: ["cable", "beam", "pile", "shell", "liner", "geogrid"], required: true },
  { key: "lines", kind: "toml", help: "[[[x, y, z], [x, y, z], ...], ...]: polylines (cables, beams, piles)", when: (o) => !surface(o) },
  { key: "surfaces", kind: "toml", help: "[[[x, y, z], [x, y, z], [x, y, z]], ...]: triangles and quadrilaterals (3 or 4 corners)", when: surface },
  { key: "cylinders", kind: "toml", help: "[{ a = [x, y, z], b = [x, y, z], radius = r, around = 24 }, ...]: axis from a to b", when: surface },
  { key: "segments", kind: "int", help: "elements per segment, or per side of a surface (default 1)" },
  f("young", "Pa", undefined, { required: true }),
  f("area", "m²", "cross-section (cables, beams, piles)", { when: (o) => !surface(o) }),
  f("thickness", "m", undefined, { when: surface }),
  f("density", "kg/m³"),
  f("yield_tension", "N", undefined, { when: (o) => o.type === "cable" }),
  f("yield_compression", "N", undefined, { when: (o) => o.type === "cable" }),
  f("plastic_moment", "N·m", "largest bending moment at an element end (plastic hinge)", { when: bending }),
  f("poisson", undefined, "default 0.3", { when: (o) => o.type !== "cable" }),
  { key: "inertia", kind: "vec2", unit: "m⁴", help: "[Iy, Iz]", when: bending },
  f("polar", "m⁴", undefined, { when: bending }),
  { key: "orientation", kind: "vec3", help: "local y axis", when: bending },
  {
    key: "coupling",
    kind: "object",
    init: "{ shear_stiffness = 1.0e8 }",
    when: (o) => o.type !== "beam" && o.type !== "shell",
    fields: [
      f("shear_stiffness", "N/m/m", "per unit length, or per unit area on surfaces (Pa/m)", { required: true }),
      f("shear_cohesion", "N/m", "per unit length, or Pa on surfaces"),
      f("shear_friction", "°"),
      f("normal_stiffness", "N/m/m", "piles and liners"),
      f("normal_cohesion", "N/m", "piles; tensile strength of liners (Pa)"),
      f("normal_friction", "°", "piles"),
      f("perimeter", "m", "cables and piles"),
    ],
  },
];

export const MOTION: FieldSpec[] = [
  { key: "name", kind: "string", required: true },
  { key: "points", kind: "toml", help: "[[time, value], ...]" },
  { key: "sine", kind: "object", init: "{ frequency = 1.0, cycles = 1.0 }", fields: [f("frequency", "Hz", undefined, { required: true }), f("cycles", undefined, undefined, { required: true })] },
];

export const HISTORY: FieldSpec[] = [
  { key: "interval", kind: "int", help: "steps between records" },
  { key: "points", kind: "toml", help: "[[x, y, z], ...]: displacement of the nearest grid points" },
  { key: "forces", kind: "list", init: '{ name = "base", range = { z = [0.0, 0.0] } }', title: named, fields: [{ key: "name", kind: "string", required: true }, range(true)] },
  { key: "structure_points", kind: "toml", help: "[[x, y, z], ...]: displacement of the nearest structure nodes" },
];

export const SCRIPT: FieldSpec[] = [
  { key: "file", kind: "string", help: "Rhai script file, relative to the model file (or a source)" },
  { key: "source", kind: "text" },
  { key: "history", kind: "toml", help: '["name", ...]: functions recorded as history columns' },
];

const linear = (key: string, unit?: string) => ({ key, kind: "toml" as Kind, unit, help: "value, or [value, gradient] in z from elevation" });
const solver = (time: boolean): FieldSpec[] => [
  ...(time ? [f("time", "s", "transient for this time; none: steady state")] : []),
  f("ratio", undefined, "convergence ratio"),
  { key: "max_steps", kind: "int" },
];

/** Stage entries, in the order the stage editor offers them. */
export const STAGE: FieldSpec[] = [
  { key: "name", kind: "string", required: true },
  { key: "assign", kind: "list", init: '{ material = "null" }', title: describe, fields: [{ key: "material", kind: "ref", ref: "material", required: true }, range(false)] },
  { key: "fix", kind: "list", init: '{ dof = "xyz" }', title: describe, fields: [range(true), { key: "dof", kind: "dof", required: true }, { key: "velocity", kind: "vec3", unit: "m/step", help: "prescribed velocity (per second in dynamic stages)" }, { key: "motion", kind: "ref", ref: "motion" }] },
  { key: "free", kind: "list", init: '{ dof = "xyz" }', title: describe, fields: [range(true), { key: "dof", kind: "dof", required: true }] },
  { key: "pressure", kind: "list", init: "{ value = 1.0e5 }", title: describe, fields: [range(true, "boundary faces whose grid points are all in the range"), { ...linear("value", "Pa"), required: true }, f("elevation", "m"), { key: "motion", kind: "ref", ref: "motion" }] },
  { key: "reset_displacement", kind: "bool", help: "set displacements to zero before solving" },
  { key: "solve", kind: "object", init: "{ ratio = 1.0e-5 }", help: "default: ratio 1e-5", fields: [f("ratio", undefined, "target unbalanced-force ratio"), { key: "max_steps", kind: "int" }, { key: "steps", kind: "int", help: "exactly this many steps instead" }] },
  { key: "initial_stress", kind: "list", init: "{ zz = [0.0, 2.0e4], k0 = 0.5 }", title: describe, fields: [range(false), f("elevation", "m"), linear("xx", "Pa"), linear("yy", "Pa"), linear("zz", "Pa"), linear("xy", "Pa"), linear("yz", "Pa"), linear("zx", "Pa"), f("k0", undefined, "xx and yy as k0 times zz")] },
  { key: "factor_of_safety", kind: "object", init: "{}", help: "instead of solve: strength reduction", fields: [f("ratio"), f("tolerance"), { key: "response_steps", kind: "int" }, { key: "materials", kind: "toml", help: '["name", ...]' }, { key: "interfaces", kind: "toml", help: '["name", ...]' }] },
  { key: "water_table", kind: "toml", unit: "m", help: "elevation, or [[x, z], ...] along x" },
  { key: "pore_pressure", kind: "list", init: "{ value = 0.0, fix = true }", title: describe, fields: [range(true), f("elevation", "m"), { ...linear("value", "Pa"), required: true }, { key: "fix", kind: "tribool" }] },
  { key: "seepage", kind: "list", init: "{}", title: describe, fields: [range(true)] },
  { key: "well", kind: "list", init: "{ rate = 0.001 }", title: describe, fields: [range(true), f("rate", "m³/s", "in total, shared by the grid points; negative pumps", { required: true })] },
  { key: "recharge", kind: "list", init: "{ value = 1.0e-8 }", title: describe, fields: [range(true, "boundary faces whose grid points are all in the range"), f("value", "m/s", "water per unit area and time", { required: true })] },
  { key: "flow", kind: "object", init: "{ ratio = 1.0e-6 }", help: "groundwater flow before solve", fields: solver(true) },
  { key: "consolidation", kind: "object", init: "{ time = 1.0e5 }", fields: [f("time", "s", undefined, { required: true }), f("ratio"), { key: "max_steps", kind: "int" }] },
  { key: "undrained", kind: "bool" },
  {
    key: "dynamic",
    kind: "object",
    init: "{ time = 1.0 }",
    help: "instead of solve",
    fields: [
      f("time", "s", undefined, { required: true }),
      { key: "rayleigh", kind: "object", init: "{ fraction = 0.05, frequency = 1.0 }", fields: [f("fraction", undefined, undefined, { required: true }), f("frequency", "Hz", undefined, { required: true })] },
      f("local_damping"),
      f("time_step", "s"),
    ],
  },
  {
    key: "creep",
    kind: "object",
    init: "{ time = 1.0e6, time_step = 10.0 }",
    help: "instead of solve: creep time, advanced by the creep time step every step",
    fields: [
      f("time", "s", undefined, { required: true }),
      f("time_step", "s", "first and smallest creep time step", { required: true }),
      f("max_time_step", "s", "the step adapts to the ratio up to this"),
      f("ratio", undefined, "the step halves above this ratio, grows below a tenth of it (default 1e-3)"),
    ],
  },
  { key: "quiet", kind: "list", init: "{}", title: describe, fields: [range(true), { key: "velocity", kind: "vec3", unit: "m/s" }, { key: "motion", kind: "ref", ref: "motion" }, { key: "dof", kind: "dof", help: "components the boundary frees and absorbs (default xyz); the others keep their fixities" }] },
  { key: "free_field", kind: "list", init: "{}", title: describe, fields: [range(true), { key: "dof", kind: "dof", help: "components the free field frees and drives (default xyz); the others keep their fixities" }] },
  { key: "interface", kind: "list", init: '{ name = "" }', title: named, fields: [{ key: "name", kind: "ref", ref: "interface", required: true }, f("normal_stiffness", "Pa/m"), f("shear_stiffness", "Pa/m"), f("friction", "°"), f("cohesion", "Pa"), f("dilation", "°"), f("tension", "Pa")] },
  { key: "install", kind: "toml", help: '["structure", ...]' },
  { key: "uninstall", kind: "toml", help: '["structure", ...]' },
  { key: "structure_fix", kind: "list", init: '{ structure = "", dof = "xyz" }', title: describe, fields: [{ key: "structure", kind: "ref", ref: "structure", required: true }, range(true, "structure nodes in the range"), { key: "dof", kind: "dof" }, { key: "rotation", kind: "dof" }, { key: "velocity", kind: "vec3", unit: "m/step" }] },
  { key: "structure_load", kind: "list", init: '{ structure = "" }', title: describe, fields: [{ key: "structure", kind: "ref", ref: "structure", required: true }, range(true, "structure nodes in the range"), { key: "force", kind: "vec3", unit: "N" }, { key: "moment", kind: "vec3", unit: "N m" }] },
  { key: "large_strain", kind: "tribool", help: "from this stage on (unset: as the stage before)" },
  { key: "temperature", kind: "list", init: "{ value = 20.0 }", title: describe, fields: [range(true), f("elevation", "m"), { ...linear("value", "°"), required: true }, { key: "fix", kind: "tribool" }] },
  { key: "heat_flux", kind: "list", init: "{ value = 100.0 }", title: describe, fields: [range(true, "boundary faces whose grid points are all in the range"), f("value", "W/m²", undefined, { required: true })] },
  { key: "convection", kind: "list", init: "{ coefficient = 10.0, temperature = 20.0 }", title: describe, fields: [range(true, "boundary faces whose grid points are all in the range"), f("coefficient", "W/(m² K)", undefined, { required: true }), f("temperature", "°", "ambient", { required: true })] },
  { key: "heat_source", kind: "list", init: "{ power = 1000.0 }", title: describe, fields: [range(false), f("power", "W/m³", undefined, { required: true })] },
  { key: "thermal", kind: "object", init: "{ ratio = 1.0e-6 }", help: "heat conduction before solve", fields: solver(true) },
];

/** Sections of the model file: arrays of tables are lists. */
export interface Section {
  key: string;
  label: string;
  list: boolean;
  fields: FieldSpec[];
  /** TOML text of a new section or element. */
  init: string;
}

export const SECTIONS: Section[] = [
  { key: "mesh", label: "Mesh", list: false, fields: MESH, init: '{ type = "brick", origin = [0.0, 0.0, 0.0], size = [10.0, 10.0, 10.0], zones = [10, 10, 10] }' },
  { key: "settings", label: "Settings", list: false, fields: SETTINGS, init: "{ gravity = [0.0, 0.0, -9.81] }" },
  { key: "water", label: "Pore water", list: false, fields: WATER, init: "{ density = 1000.0 }" },
  { key: "group", label: "Zone groups", list: true, fields: GROUP, init: '{ name = "group", range = {} }' },
  { key: "material", label: "Materials", list: true, fields: MATERIAL, init: '{ name = "material", model = "elastic", density = 2000.0, young = 1.0e8, poisson = 0.3 }' },
  { key: "interface", label: "Interfaces", list: true, fields: INTERFACE, init: '{ name = "interface", normal_stiffness = 1.0e9, shear_stiffness = 1.0e9, friction = 30.0 }' },
  { key: "structure", label: "Structures", list: true, fields: STRUCTURE, init: '{ name = "bolt", type = "cable", lines = [[[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]]], young = 2.0e11, area = 5.0e-4 }' },
  { key: "motion", label: "Motions", list: true, fields: MOTION, init: '{ name = "motion", sine = { frequency = 1.0, cycles = 1.0 } }' },
  { key: "history", label: "History", list: false, fields: HISTORY, init: "{ interval = 100 }" },
  { key: "script", label: "Script", list: false, fields: SCRIPT, init: "{ source = '''\nfn on_check() {\n}\n''' }" },
  { key: "stage", label: "Stages", list: true, fields: STAGE, init: '{ name = "stage" }' },
];

/** TOML text of a float (always with a fraction or an exponent). */
export function tomlFloat(x: number): string {
  if (!isFinite(x)) return Number.isNaN(x) ? "nan" : x > 0 ? "inf" : "-inf";
  const a = Math.abs(x);
  let s = a !== 0 && (a >= 1e5 || a < 1e-3) ? x.toExponential() : String(x);
  if (s.includes("e")) {
    let [m, e] = s.split("e");
    if (!m.includes(".")) m += ".0";
    s = `${m}e${e.replace("+", "")}`;
  } else if (!s.includes(".")) s += ".0";
  return s;
}

/** TOML text of a value read from the model (numbers that are whole are
 * written as integers, others as floats). */
export function tomlValue(v: unknown): string {
  if (typeof v === "string") return JSON.stringify(v);
  if (typeof v === "number") return Number.isInteger(v) ? String(v) : tomlFloat(v);
  if (typeof v === "boolean") return String(v);
  if (Array.isArray(v)) return `[${v.map(tomlValue).join(", ")}]`;
  if (v && typeof v === "object") {
    const e = Object.entries(v);
    return e.length ? `{ ${e.map(([k, x]) => `${/^[A-Za-z0-9_-]+$/.test(k) ? k : JSON.stringify(k)} = ${tomlValue(x)}`).join(", ")} }` : "{}";
  }
  return '""';
}

/** TOML text of a string: a literal multi-line string where possible. */
export function tomlText(s: string): string {
  return s.includes("'''") || !s.includes("\n") ? JSON.stringify(s) : `'''\n${s.endsWith("\n") ? s : s + "\n"}'''`;
}

export const label = (s: FieldSpec | Section) => ("label" in s && s.label) || s.key.replace(/_/g, " ");
