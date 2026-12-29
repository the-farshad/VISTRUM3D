//! Model input file (TOML): mesh, materials, groups, histories and stages.

use crate::mesh::Mesh;
use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Model {
    #[serde(default)]
    pub title: String,
    pub mesh: MeshSpec,
    #[serde(default)]
    pub settings: Settings,
    #[serde(default)]
    pub material: Vec<MaterialSpec>,
    #[serde(default)]
    pub group: Vec<GroupSpec>,
    /// Interfaces: contact surfaces along faces of the mesh.
    #[serde(default)]
    pub interface: Vec<InterfaceSpec>,
    /// Structural elements: cables, beams and piles.
    #[serde(default)]
    pub structure: Vec<StructureSpec>,
    #[serde(default)]
    pub history: Option<HistorySpec>,
    /// Pore water.
    #[serde(default)]
    pub water: Option<WaterSpec>,
    /// Time functions for dynamic loads.
    #[serde(default)]
    pub motion: Vec<MotionSpec>,
    /// A script (Rhai) the solver calls during the run.
    #[serde(default)]
    pub script: Option<ScriptSpec>,
    pub stage: Vec<StageSpec>,
    /// Directory of the model file; relative paths are resolved against it.
    #[serde(skip)]
    pub base_dir: PathBuf,
}

/// A Rhai script: a file (relative to the model file) or its source, and
/// the names of script functions (without parameters) whose values the
/// history records.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ScriptSpec {
    pub file: Option<PathBuf>,
    pub source: Option<String>,
    #[serde(default)]
    pub history: Vec<String>,
}

impl ScriptSpec {
    /// The script's source text.
    pub fn text(&self, base_dir: &Path) -> Result<String> {
        match (&self.file, &self.source) {
            (Some(f), None) => {
                let path = base_dir.join(f);
                std::fs::read_to_string(&path).with_context(|| format!("reading script {}", path.display()))
            }
            (None, Some(s)) => Ok(s.clone()),
            _ => bail!("[script] needs a file or a source (one of them)"),
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
#[serde(tag = "type", rename_all = "kebab-case", deny_unknown_fields)]
pub enum MeshSpec {
    /// Box of hexahedral zones.
    Brick {
        origin: [f64; 3],
        size: [f64; 3],
        zones: [usize; 3],
    },
    /// Gmsh ASCII mesh file (MSH 2.2 or 4.1).
    Gmsh { file: PathBuf },
    /// A mesh split beforehand with `vistrum partition` (one file per rank).
    Parts { dir: PathBuf },
    /// A cross-section in the x-z plane of quadrilateral blocks of zones
    /// between `points` ([x, z]), with the sides in `arcs` circular,
    /// extruded along y.
    Extrusion {
        points: Vec<[f64; 2]>,
        blocks: Vec<SketchBlock>,
        #[serde(default)]
        arcs: Vec<SketchArc>,
        extrude: Extrude,
    },
}

/// A block of an extrusion: its four corners (indices of points, in order
/// around it), the zones along its first side (corners 0 to 1, and 3 to 2)
/// and second side (1 to 2, and 0 to 3), the size ratio of consecutive
/// zones along them (default 1), and the zone group of its zones.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct SketchBlock {
    pub corners: [usize; 4],
    pub zones: [usize; 2],
    #[serde(default = "default_ratio2")]
    pub ratio: [f64; 2],
    pub group: Option<String>,
}

fn default_ratio2() -> [f64; 2] {
    [1.0, 1.0]
}

/// A circular side of an extrusion's blocks: between two points, around a
/// center ([x, z]; the shorter arc).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct SketchArc {
    pub points: [usize; 2],
    pub center: [f64; 2],
}

/// The extrusion along y: from y[0] to y[1] in `zones`, whose sizes grow by
/// `ratio` (default 1).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Extrude {
    pub y: [f64; 2],
    pub zones: usize,
    #[serde(default = "default_ratio")]
    pub ratio: f64,
}

fn default_ratio() -> f64 {
    1.0
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    pub gravity: [f64; 3],
    /// Local damping coefficient.
    #[serde(default = "default_damping")]
    pub damping: f64,
    /// Steps between convergence checks.
    #[serde(default = "default_check")]
    pub check_interval: usize,
}

/// A time function (dimensionless) that scales a dynamic load: points
/// [time, value] (linear between them, 0 outside), or a sine of unit
/// amplitude for a number of cycles.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct MotionSpec {
    pub name: String,
    #[serde(default)]
    pub points: Vec<[f64; 2]>,
    pub sine: Option<Sine>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Sine {
    pub frequency: f64,
    pub cycles: f64,
}

impl MotionSpec {
    pub fn at(&self, t: f64) -> f64 {
        if let Some(s) = &self.sine {
            let d = s.cycles / s.frequency;
            return if (0.0..=d).contains(&t) {
                (2.0 * std::f64::consts::PI * s.frequency * t).sin()
            } else {
                0.0
            };
        }
        let p = &self.points;
        let i = p.partition_point(|q| q[0] <= t);
        if i == 0 || i == p.len() {
            // Outside the points (or exactly at the last one).
            return if i == p.len() && p.last().is_some_and(|q| q[0] == t) { p[i - 1][1] } else { 0.0 };
        }
        let (a, b) = (p[i - 1], p[i]);
        a[1] + (b[1] - a[1]) * (t - a[0]) / (b[0] - a[0])
    }
}

/// Pore water properties.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct WaterSpec {
    #[serde(default = "default_water_density")]
    pub density: f64,
    /// Bulk modulus of the water (storage in transient flow).
    #[serde(default = "default_water_bulk")]
    pub bulk: f64,
    /// Volumetric thermal expansion coefficient of the water (1/K): heat
    /// conduction in undrained stages raises the pore pressures (thermal
    /// pressurization).
    #[serde(default)]
    pub expansion: f64,
}

impl Default for WaterSpec {
    fn default() -> Self {
        WaterSpec {
            density: default_water_density(),
            bulk: default_water_bulk(),
            expansion: 0.0,
        }
    }
}

fn default_water_density() -> f64 {
    1000.0
}
fn default_water_bulk() -> f64 {
    2.0e9
}

fn default_damping() -> f64 {
    0.8
}
fn default_check() -> usize {
    50
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            gravity: [0.0; 3],
            damping: default_damping(),
            check_interval: default_check(),
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct MaterialSpec {
    pub name: String,
    /// "elastic", "mohr-coulomb", "strain-softening", "hoek-brown",
    /// "ubiquitous-joint", "cam-clay", "drucker-prager", "double-yield",
    /// "burgers", "burgers-mohr", "power", "power-mohr", "finn" or "null".
    pub model: String,
    #[serde(default)]
    pub density: f64,
    pub young: Option<f64>,
    pub poisson: Option<f64>,
    pub bulk: Option<f64>,
    pub shear: Option<f64>,
    #[serde(default)]
    pub cohesion: f64,
    /// Friction angle in degrees.
    #[serde(default)]
    pub friction: f64,
    /// Dilation angle in degrees.
    #[serde(default)]
    pub dilation: f64,
    #[serde(default)]
    pub tension: f64,
    /// Strain softening (or hardening): cohesion against plastic shear
    /// strain, as points [strain, value], linear between them and constant
    /// beyond. Without a table the constant value holds.
    #[serde(default)]
    pub cohesion_table: Vec<[f64; 2]>,
    /// Friction angle (degrees) against plastic shear strain.
    #[serde(default)]
    pub friction_table: Vec<[f64; 2]>,
    /// Dilation angle (degrees) against plastic shear strain.
    #[serde(default)]
    pub dilation_table: Vec<[f64; 2]>,
    /// Tensile strength against plastic tensile strain.
    #[serde(default)]
    pub tension_table: Vec<[f64; 2]>,
    /// Hoek-Brown: uniaxial compressive strength of the intact rock.
    pub ucs: Option<f64>,
    /// Hoek-Brown constants mb, s and a, or instead gsi, mi and disturbance.
    pub mb: Option<f64>,
    pub s: Option<f64>,
    pub a: Option<f64>,
    /// Geological strength index.
    pub gsi: Option<f64>,
    /// Intact rock constant.
    pub mi: Option<f64>,
    /// Disturbance factor D (default 0).
    #[serde(default)]
    pub disturbance: f64,
    /// Ubiquitous joints: dip of the weak plane and its dip direction
    /// (degrees, clockwise from the y axis seen from above).
    pub joint_dip: Option<f64>,
    pub joint_dip_direction: Option<f64>,
    /// Strength of the weak plane (angles in degrees).
    #[serde(default)]
    pub joint_cohesion: f64,
    #[serde(default)]
    pub joint_friction: f64,
    #[serde(default)]
    pub joint_dilation: f64,
    #[serde(default)]
    pub joint_tension: f64,
    /// Modified Cam-clay: slopes of the normal consolidation and swelling
    /// lines in v - ln p.
    pub lambda: Option<f64>,
    pub kappa: Option<f64>,
    /// Slope M of the critical state line in p - q.
    pub critical_state_ratio: Option<f64>,
    /// Initial preconsolidation pressure (raised to the yield surface
    /// through the initial stress when that lies outside).
    pub preconsolidation_pressure: Option<f64>,
    /// Pressure p1 at which the normal consolidation line has specific
    /// volume reference_volume.
    pub reference_pressure: Option<f64>,
    pub reference_volume: Option<f64>,
    /// Largest bulk modulus (the elastic bulk modulus v p / kappa is capped
    /// there; it also sets the time step).
    pub bulk_max: Option<f64>,
    /// Drucker-Prager: shear yield tau + qphi sigma - kphi <= 0 (tau =
    /// sqrt(J2), sigma the mean stress, tension positive) and flow potential
    /// tau + qpsi sigma; give qphi, kphi (and qpsi, default 0), or instead
    /// cohesion, friction and dilation with `fit` choosing which
    /// Mohr-Coulomb condition the cone matches: "compression" (default,
    /// triaxial compression), "extension" (triaxial extension) or
    /// "plane-strain".
    pub qphi: Option<f64>,
    pub kphi: Option<f64>,
    pub qpsi: Option<f64>,
    pub fit: Option<String>,
    /// Double yield: cap pressure (mean pressure, compression positive)
    /// against plastic volumetric strain (compaction positive), as points
    /// [strain, pressure] like the strain-softening tables.
    #[serde(default)]
    pub cap_table: Vec<[f64; 2]>,
    /// Burgers creep: shear modulus and viscosity (Pa s) of the Kelvin body,
    /// and viscosity of the Maxwell body (whose spring is the shear
    /// modulus); a viscosity of 0 leaves that dashpot out.
    pub kelvin_shear: Option<f64>,
    #[serde(default)]
    pub kelvin_viscosity: f64,
    #[serde(default)]
    pub maxwell_viscosity: f64,
    /// Power-law creep: uniaxial creep strain rate A q^n (1/s, q the von
    /// Mises stress in Pa).
    pub creep_constant: Option<f64>,
    pub creep_exponent: Option<f64>,
    /// Finn: Byrne's (1991) constants of compaction under cyclic shear, C1
    /// g exp(-C2 evd / g) per cycle of shear strain amplitude g at
    /// accumulated compaction evd; give c1 (and c2, default 0.4 / c1), or
    /// instead the relative density (percent) for C1 = 7600 Dr^-2.5.
    pub c1: Option<f64>,
    pub c2: Option<f64>,
    pub relative_density: Option<f64>,
    /// Porosity (models with pore water; default 0.5): the weight of a zone
    /// is that of `density` plus porosity x saturation x water density.
    pub porosity: Option<f64>,
    /// Hydraulic conductivity (m/s), or instead the mobility coefficient k
    /// (m^2/(Pa s), hydraulic conductivity / (water density x gravity)) for
    /// the Darcy flux -k (grad p - water density x gravity).
    pub hydraulic_conductivity: Option<f64>,
    pub mobility: Option<f64>,
    /// Unsaturated flow: van Genuchten water retention curve; without it
    /// an unsaturated grid point has zero pore pressure.
    pub retention: Option<Retention>,
    /// Heat conduction: thermal conductivity (W/(m K)) and specific heat
    /// (J/(kg K)), and the linear thermal expansion coefficient (1/K) that
    /// strains the zones as their temperature changes.
    #[serde(default)]
    pub conductivity: f64,
    #[serde(default)]
    pub specific_heat: f64,
    #[serde(default)]
    pub expansion: f64,
}

/// van Genuchten water retention curve: effective saturation Se = (1 +
/// (alpha psi)^n)^-(1 - 1/n) at suction psi (the negative pore pressure),
/// saturation residual + (1 - residual) Se; relative permeability of
/// Mualem, sqrt(Se) (1 - (1 - Se^(1/m))^m)^2 with m = 1 - 1/n.
#[derive(Deserialize, Debug, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Retention {
    /// 1 / Pa (alpha per meter of head divided by water density x gravity).
    pub alpha: f64,
    pub n: f64,
    #[serde(default)]
    pub residual: f64,
}

/// Selection of zones or grid points. All given conditions must hold.
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Range {
    pub x: Option<[f64; 2]>,
    pub y: Option<[f64; 2]>,
    pub z: Option<[f64; 2]>,
    /// Zone group (for grid points: points of zones in the group).
    pub group: Option<String>,
    /// Named grid-point set from the mesh file (grid points and faces only).
    pub set: Option<String>,
    pub cylinder: Option<Cylinder>,
    pub sphere: Option<Sphere>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Cylinder {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub radius: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Sphere {
    pub center: [f64; 3],
    pub radius: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct GroupSpec {
    pub name: String,
    #[serde(default)]
    pub range: Range,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct HistorySpec {
    /// Steps between records.
    #[serde(default = "default_check")]
    pub interval: usize,
    /// Grid points (nearest to each location) whose displacement is recorded.
    #[serde(default)]
    pub points: Vec<[f64; 3]>,
    /// Grid-point sets whose total force is recorded (the force the material
    /// exerts on them; equal and opposite to the load applied through them).
    #[serde(default)]
    pub forces: Vec<ForceHistory>,
    /// Structure nodes (nearest to each location) whose displacement is
    /// recorded.
    #[serde(default)]
    pub structure_points: Vec<[f64; 3]>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ForceHistory {
    pub name: String,
    #[serde(default)]
    pub range: Range,
}

#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct StageSpec {
    pub name: String,
    #[serde(default)]
    pub assign: Vec<Assign>,
    #[serde(default)]
    pub fix: Vec<Fix>,
    #[serde(default)]
    pub free: Vec<Free>,
    #[serde(default)]
    pub pressure: Vec<Pressure>,
    #[serde(default)]
    pub reset_displacement: bool,
    /// Zone stresses set directly (in order), for example in-situ stresses.
    #[serde(default)]
    pub initial_stress: Vec<InitialStress>,
    #[serde(default)]
    pub solve: Solve,
    /// Instead of `solve`: find the factor of safety by strength reduction.
    #[serde(default)]
    pub factor_of_safety: Option<SafetySpec>,
    /// Hydrostatic pore pressures below a water table, which sets the pore
    /// pressure and saturation of every grid point.
    #[serde(default)]
    pub water_table: Option<WaterTable>,
    /// Pore pressures of grid points set directly (in order, after
    /// `water_table`); the grid points become saturated.
    #[serde(default)]
    pub pore_pressure: Vec<PorePressure>,
    /// Seepage faces: grid points where water can leave but the pore
    /// pressure cannot rise above 0.
    #[serde(default)]
    pub seepage: Vec<Seepage>,
    /// Wells: water injected (positive) or pumped (negative) at the grid
    /// points in the range, in total `rate` (volume per unit time) shared
    /// equally among them (it stays until changed; 0 removes it).
    #[serde(default)]
    pub well: Vec<Well>,
    /// Recharge: water entering through boundary faces whose grid points
    /// are all in the range, `value` per unit area and time (it stays until
    /// changed; 0 removes it).
    #[serde(default)]
    pub recharge: Vec<Recharge>,
    /// Fluid flow before `solve` (steady state, or for a time).
    #[serde(default)]
    pub flow: Option<FlowSpec>,
    /// Consolidation before `solve`: flow and deformation coupled, for a time.
    #[serde(default)]
    pub consolidation: Option<ConsolidationSpec>,
    /// `solve` without drainage: the pore pressures follow the volume
    /// change of the skeleton.
    #[serde(default)]
    pub undrained: bool,
    /// Dynamic analysis for a time, instead of `solve`.
    #[serde(default)]
    pub dynamic: Option<DynamicSpec>,
    /// Creep for a time, instead of `solve`.
    #[serde(default)]
    pub creep: Option<CreepSpec>,
    /// Quiet (viscous) boundaries: absorbing dashpots on boundary faces
    /// whose grid points are all in the range, optionally with an input
    /// velocity applied through them as a stress.
    #[serde(default)]
    pub quiet: Vec<Quiet>,
    /// Free-field boundaries: the sides (boundary faces whose grid points
    /// are all in a range) follow a one-dimensional free-field column
    /// through dashpots, in dynamic stages.
    #[serde(default)]
    pub free_field: Vec<FreeField>,
    /// New properties of interfaces (those not given keep their values).
    #[serde(default)]
    pub interface: Vec<InterfaceChange>,
    /// Structures installed and removed at the start of the stage.
    #[serde(default)]
    pub install: Vec<String>,
    #[serde(default)]
    pub uninstall: Vec<String>,
    /// Fixities and loads of structure nodes (they stay until changed).
    #[serde(default)]
    pub structure_fix: Vec<StructureFix>,
    #[serde(default)]
    pub structure_load: Vec<StructureLoad>,
    /// Large strain from this stage on (true) or small strain again
    /// (false); unset keeps the mode of the stage before (small strain at
    /// first). In large strain the grid's coordinates follow its
    /// displacements and the stresses turn with the zones.
    #[serde(default)]
    pub large_strain: Option<bool>,
    /// Grid-point temperatures set directly (in order); the zones take them
    /// without thermal strain.
    #[serde(default)]
    pub temperature: Vec<Temperature>,
    /// Heat flux into the material through boundary faces whose grid points
    /// are all in the range (it stays until changed; 0 removes it).
    #[serde(default)]
    pub heat_flux: Vec<HeatFlux>,
    /// Convection through boundary faces: flux h (T_ambient - T) (it stays
    /// until changed; coefficient 0 removes it).
    #[serde(default)]
    pub convection: Vec<Convection>,
    /// Heat sources in zones: power per unit volume (it stays until
    /// changed).
    #[serde(default)]
    pub heat_source: Vec<HeatSource>,
    /// Heat conduction before `solve` (steady state, or for a time).
    #[serde(default)]
    pub thermal: Option<ThermalSpec>,
}

/// Temperatures of grid points in a range.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Temperature {
    #[serde(default)]
    pub range: Range,
    /// Elevation (z) at which the given value holds.
    #[serde(default)]
    pub elevation: f64,
    pub value: Linear,
    /// Fix the temperature at this value (true) or release it (false); by
    /// default the condition stays.
    pub fix: Option<bool>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct HeatFlux {
    #[serde(default)]
    pub range: Range,
    /// Power per unit area (W/m2), positive into the material.
    pub value: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Convection {
    #[serde(default)]
    pub range: Range,
    /// Heat transfer coefficient (W/(m2 K)).
    pub coefficient: f64,
    /// Ambient temperature.
    pub temperature: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Well {
    #[serde(default)]
    pub range: Range,
    pub rate: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Recharge {
    #[serde(default)]
    pub range: Range,
    pub value: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct HeatSource {
    #[serde(default)]
    pub range: Range,
    /// Power per unit volume (W/m3).
    pub power: f64,
}

/// Heat conduction at fixed stresses: to a steady state (no `time`), or
/// transient for `time` seconds.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ThermalSpec {
    pub time: Option<f64>,
    /// Steady state when the heat ratio (net over gross heat flow at the
    /// grid points) falls to this value.
    #[serde(default = "default_flow_ratio")]
    pub ratio: f64,
    /// Step limit for the steady state.
    #[serde(default = "default_flow_steps")]
    pub max_steps: usize,
}

/// Fix translations and rotations of the nodes of a structure in a range
/// (by position). A fixed translation no longer follows the zone the node
/// lies in.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct StructureFix {
    pub structure: String,
    #[serde(default)]
    pub range: Range,
    /// Translations ("x", "yz", ...) and rotations (about "x", ...) to fix;
    /// "" releases them.
    #[serde(default)]
    pub dof: String,
    #[serde(default)]
    pub rotation: String,
    /// Prescribed velocity of the fixed translations (default zero).
    #[serde(default)]
    pub velocity: [f64; 3],
}

/// Force and moment on each node of a structure in a range (replacing
/// those given before).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct StructureLoad {
    pub structure: String,
    #[serde(default)]
    pub range: Range,
    #[serde(default)]
    pub force: [f64; 3],
    #[serde(default)]
    pub moment: [f64; 3],
}

/// Structural elements along polylines, linked to the zones they lie in:
/// cables (bars with a grout annulus: rock bolts, anchors), beams (bending
/// members: struts, frames) or piles (beams coupled to the ground by shear
/// and normal springs).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct StructureSpec {
    pub name: String,
    /// "cable", "beam" or "pile" (along lines), or "shell", "liner" or
    /// "geogrid" (on surfaces).
    #[serde(rename = "type")]
    pub kind: String,
    /// Polylines of points [x, y, z]; each segment between consecutive
    /// points has `segments` elements. Polylines of one structure share
    /// coincident nodes.
    #[serde(default)]
    pub lines: Vec<Vec<[f64; 3]>>,
    /// Surfaces: triangles and quadrilaterals (corner points, each side
    /// split into `segments`), and cylinders. Surfaces of one structure share
    /// coincident nodes.
    #[serde(default)]
    pub surfaces: Vec<Vec<[f64; 3]>>,
    #[serde(default)]
    pub cylinders: Vec<SurfaceCylinder>,
    #[serde(default = "default_segments")]
    pub segments: usize,
    /// Young's modulus and cross-section area (lines), thickness
    /// (surfaces).
    pub young: f64,
    #[serde(default)]
    pub area: f64,
    pub thickness: Option<f64>,
    /// Density (for dynamic analysis).
    #[serde(default)]
    pub density: f64,
    /// Cables: axial yield forces in tension and compression (default
    /// none).
    pub yield_tension: Option<f64>,
    pub yield_compression: Option<f64>,
    /// Beams, piles and surfaces: Poisson's ratio; beams and piles: second
    /// moments of area about the local y and z axes, and polar moment of
    /// area.
    #[serde(default = "default_structure_poisson")]
    pub poisson: f64,
    pub inertia: Option<[f64; 2]>,
    pub polar: Option<f64>,
    /// Beams and piles: direction of the local y axis (made normal to each
    /// element; default: global z, or global x for vertical elements).
    pub orientation: Option<[f64; 3]>,
    /// Beams and piles: plastic moment, the largest bending moment at an
    /// element end (default none: elastic).
    pub plastic_moment: Option<f64>,
    /// Cables, piles, liners and geogrids: springs to the zones (default:
    /// rigid links).
    pub coupling: Option<Coupling>,
}

/// A cylinder of structure surface: its axis from `a` to `b`, its radius,
/// `around` elements around it and `segments` (of the structure) along it.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct SurfaceCylinder {
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub radius: f64,
    #[serde(default = "default_around")]
    pub around: usize,
}

fn default_around() -> usize {
    24
}

fn default_segments() -> usize {
    1
}
fn default_structure_poisson() -> f64 {
    0.3
}

/// Springs between a cable or pile and the zones around it, per unit
/// length: along the axis (the grout of a cable, the shaft friction of a
/// pile) and, for piles, normal to it. Their strength is the cohesion plus
/// the effective confining stress times tan(friction) times the perimeter.
/// On liners and geogrids the springs act per unit area: in the plane
/// (shear) and, for liners, along the normal (with `normal_cohesion` its
/// tensile strength).
#[derive(Deserialize, Debug, Clone, Default)]
#[serde(deny_unknown_fields)]
pub struct Coupling {
    /// Force per unit length per unit relative displacement (N/m/m).
    pub shear_stiffness: f64,
    /// Force per unit length (default: no limit).
    pub shear_cohesion: Option<f64>,
    /// Degrees.
    #[serde(default)]
    pub shear_friction: f64,
    /// Piles: normal springs (default: rigid normal to the axis).
    pub normal_stiffness: Option<f64>,
    pub normal_cohesion: Option<f64>,
    #[serde(default)]
    pub normal_friction: f64,
    #[serde(default)]
    pub perimeter: f64,
}

impl StructureSpec {
    /// A structure on surfaces (shell, liner, geogrid).
    pub fn on_surfaces(&self) -> bool {
        matches!(self.kind.as_str(), "shell" | "liner" | "geogrid")
    }

    fn check(&self) -> Result<()> {
        ensure!(
            matches!(self.kind.as_str(), "cable" | "beam" | "pile" | "shell" | "liner" | "geogrid"),
            "type must be \"cable\", \"beam\", \"pile\", \"shell\", \"liner\" or \"geogrid\""
        );
        if self.on_surfaces() {
            return self.check_surfaces();
        }
        ensure!(
            self.surfaces.is_empty() && self.cylinders.is_empty() && self.thickness.is_none(),
            "cables, beams and piles lie along lines (surfaces, cylinders and thickness are for shells, liners and geogrids)"
        );
        ensure!(
            !self.lines.is_empty() && self.lines.iter().all(|l| l.len() >= 2),
            "lines need at least two points each"
        );
        ensure!(self.segments > 0, "segments must be positive");
        for l in &self.lines {
            for w in l.windows(2) {
                let d: f64 = (0..3).map(|a| (w[1][a] - w[0][a]).powi(2)).sum::<f64>().sqrt();
                ensure!(d > 0.0, "lines must not repeat a point");
            }
        }
        ensure!(self.young > 0.0 && self.area > 0.0, "young and area must be positive");
        ensure!(self.density >= 0.0, "density must not be negative");
        ensure!(
            self.yield_tension.is_none_or(|y| y >= 0.0) && self.yield_compression.is_none_or(|y| y >= 0.0),
            "yield forces must not be negative"
        );
        let bending = self.kind != "cable";
        ensure!(
            !bending || (self.inertia.is_some_and(|i| i[0] > 0.0 && i[1] > 0.0) && self.polar.is_some_and(|j| j > 0.0)),
            "beams and piles need positive inertia = [Iy, Iz] and polar"
        );
        ensure!(
            bending || (self.inertia.is_none() && self.polar.is_none() && self.orientation.is_none()),
            "cables carry axial force only (no inertia, polar or orientation)"
        );
        ensure!(
            !bending || (self.yield_tension.is_none() && self.yield_compression.is_none()),
            "yield forces are for cables"
        );
        ensure!(
            self.plastic_moment.is_none_or(|m| bending && m > 0.0),
            "plastic_moment is for beams and piles, and must be positive"
        );
        ensure!(self.poisson > -1.0 && self.poisson < 0.5, "poisson must be in (-1, 0.5)");
        if let Some(c) = &self.coupling {
            ensure!(self.kind != "beam", "beams are linked rigidly (coupling is for cables and piles)");
            ensure!(
                self.kind == "pile" || (c.normal_stiffness.is_none() && c.normal_cohesion.is_none()),
                "cables have springs along the axis only"
            );
            ensure!(
                c.shear_stiffness > 0.0 && c.normal_stiffness.is_none_or(|k| k > 0.0),
                "coupling stiffnesses must be positive"
            );
            ensure!(
                c.shear_cohesion.is_none_or(|v| v >= 0.0)
                    && c.normal_cohesion.is_none_or(|v| v >= 0.0)
                    && c.perimeter >= 0.0
                    && (0.0..90.0).contains(&c.shear_friction)
                    && (0.0..90.0).contains(&c.normal_friction),
                "coupling cohesion and perimeter must not be negative, friction in [0, 90) degrees"
            );
        }
        Ok(())
    }

    fn check_surfaces(&self) -> Result<()> {
        ensure!(
            self.lines.is_empty()
                && self.area == 0.0
                && self.inertia.is_none()
                && self.polar.is_none()
                && self.orientation.is_none()
                && self.yield_tension.is_none()
                && self.yield_compression.is_none()
                && self.plastic_moment.is_none(),
            "shells, liners and geogrids lie on surfaces (no lines, area, inertia, polar, orientation, yield forces or plastic_moment)"
        );
        ensure!(
            !self.surfaces.is_empty() || !self.cylinders.is_empty(),
            "shells, liners and geogrids need surfaces or cylinders"
        );
        ensure!(self.segments > 0, "segments must be positive");
        for p in &self.surfaces {
            ensure!(p.len() == 3 || p.len() == 4, "surfaces are triangles or quadrilaterals (3 or 4 points)");
            let d = |a: usize, b: usize| [0, 1, 2].map(|k| p[b][k] - p[a][k]);
            let (u, v) = (d(0, 2), if p.len() == 4 { d(1, 3) } else { d(0, 1) });
            let n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]];
            ensure!(n.iter().any(|&x| x != 0.0), "surfaces must not be degenerate");
        }
        for c in &self.cylinders {
            ensure!(
                c.radius > 0.0 && c.around >= 3 && (0..3).any(|k| c.b[k] != c.a[k]),
                "cylinders need a positive radius, an axis and at least 3 elements around"
            );
        }
        ensure!(
            self.young > 0.0 && self.thickness.is_some_and(|t| t > 0.0),
            "young and thickness must be positive"
        );
        ensure!(self.density >= 0.0, "density must not be negative");
        ensure!(self.poisson > -1.0 && self.poisson < 0.5, "poisson must be in (-1, 0.5)");
        if let Some(c) = &self.coupling {
            ensure!(self.kind != "shell", "shells are linked rigidly (coupling is for liners and geogrids)");
            ensure!(
                self.kind == "liner" || (c.normal_stiffness.is_none() && c.normal_cohesion.is_none()),
                "geogrids have springs in their plane only"
            );
            ensure!(
                c.perimeter == 0.0 && c.normal_friction == 0.0,
                "springs on surfaces act per unit area (no perimeter or normal_friction)"
            );
            ensure!(
                c.shear_stiffness > 0.0 && c.normal_stiffness.is_none_or(|k| k > 0.0),
                "coupling stiffnesses must be positive"
            );
            ensure!(
                c.shear_cohesion.is_none_or(|v| v >= 0.0)
                    && c.normal_cohesion.is_none_or(|v| v >= 0.0)
                    && (0.0..90.0).contains(&c.shear_friction),
                "coupling cohesion must not be negative, friction in [0, 90) degrees"
            );
        }
        Ok(())
    }
}

/// An interface: a contact surface along interior faces of the mesh. Its
/// grid points are separated into one copy per side, and each pair of
/// copies is joined by normal and shear springs with Coulomb slip and a
/// tensile strength (stresses per unit area of the interface).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct InterfaceSpec {
    pub name: String,
    /// Faces between zones of these two groups.
    pub between: Option<[String; 2]>,
    /// Faces whose grid points all lie in this range (by position; with
    /// `between`, faces that meet both).
    pub range: Option<Range>,
    /// Stiffnesses: stress per unit relative displacement (Pa/m).
    pub normal_stiffness: f64,
    pub shear_stiffness: f64,
    /// Friction and dilation angles in degrees, cohesion and tensile
    /// strength in Pa.
    #[serde(default)]
    pub friction: f64,
    #[serde(default)]
    pub cohesion: f64,
    #[serde(default)]
    pub dilation: f64,
    #[serde(default)]
    pub tension: f64,
    /// "small" (default): springs join fixed pairs of grid-point copies.
    /// "large": contact that follows the sliding: the grid points of the
    /// first group's faces meet the faces of the second group wherever the
    /// sides have moved (needs `between`).
    #[serde(default = "default_sliding")]
    pub sliding: String,
}

fn default_sliding() -> String {
    "small".to_string()
}

/// New properties of an interface from a stage on.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct InterfaceChange {
    pub name: String,
    pub normal_stiffness: Option<f64>,
    pub shear_stiffness: Option<f64>,
    pub friction: Option<f64>,
    pub cohesion: Option<f64>,
    pub dilation: Option<f64>,
    pub tension: Option<f64>,
}

impl InterfaceSpec {
    /// Kernel properties: normal and shear stiffness, tangent of the
    /// friction angle, cohesion, tangent of the dilation angle, tensile
    /// strength.
    pub fn properties(&self) -> [f64; 6] {
        [
            self.normal_stiffness,
            self.shear_stiffness,
            self.friction.to_radians().tan(),
            self.cohesion,
            self.dilation.to_radians().tan(),
            self.tension,
        ]
    }

    fn check(&self) -> Result<()> {
        ensure!(
            self.normal_stiffness > 0.0 && self.shear_stiffness > 0.0,
            "normal_stiffness and shear_stiffness must be positive"
        );
        ensure!(
            (0.0..90.0).contains(&self.friction) && (0.0..90.0).contains(&self.dilation),
            "friction and dilation must be in [0, 90) degrees"
        );
        ensure!(
            self.cohesion >= 0.0 && self.tension >= 0.0,
            "cohesion and tension must not be negative"
        );
        ensure!(
            matches!(self.sliding.as_str(), "small" | "large"),
            "sliding must be \"small\" or \"large\""
        );
        ensure!(
            !self.large() || self.between.as_ref().is_some_and(|[a, b]| a != b),
            "large sliding needs `between` two different groups (the grid points of the first group's faces meet the faces of the second)"
        );
        Ok(())
    }

    /// Contact that follows large sliding.
    pub fn large(&self) -> bool {
        self.sliding == "large"
    }
}

impl InterfaceChange {
    /// `spec` with these changes.
    pub fn apply(&self, spec: &InterfaceSpec) -> InterfaceSpec {
        InterfaceSpec {
            normal_stiffness: self.normal_stiffness.unwrap_or(spec.normal_stiffness),
            shear_stiffness: self.shear_stiffness.unwrap_or(spec.shear_stiffness),
            friction: self.friction.unwrap_or(spec.friction),
            cohesion: self.cohesion.unwrap_or(spec.cohesion),
            dilation: self.dilation.unwrap_or(spec.dilation),
            tension: self.tension.unwrap_or(spec.tension),
            ..spec.clone()
        }
    }
}

/// Dynamic analysis: real masses and time, for `time` seconds.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct DynamicSpec {
    pub time: f64,
    /// Rayleigh damping: this critical damping fraction at `frequency` (Hz)
    /// and above and below it about as much over a factor of three.
    pub rayleigh: Option<Rayleigh>,
    /// Local damping coefficient instead (default none).
    #[serde(default)]
    pub local_damping: f64,
    /// Time step (default: 0.9 times the largest stable one).
    pub time_step: Option<f64>,
}

/// Creep for `time` seconds: every mechanical step advances the creep
/// time by the creep time step (the creep models respond elastically in
/// other stages). With `max_time_step`, the step grows by 10 % per check
/// interval while the ratio stays below `ratio` / 10, up to
/// `max_time_step`, and halves while the ratio exceeds `ratio`, down to
/// `time_step`.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct CreepSpec {
    pub time: f64,
    pub time_step: f64,
    pub max_time_step: Option<f64>,
    #[serde(default = "default_creep_ratio")]
    pub ratio: f64,
}

fn default_creep_ratio() -> f64 {
    1e-3
}

#[derive(Deserialize, Debug, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Rayleigh {
    pub fraction: f64,
    pub frequency: f64,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Quiet {
    #[serde(default)]
    pub range: Range,
    /// Input velocity (scaled by `motion`), applied as twice the boundary's
    /// impedance times it.
    pub velocity: Option<[f64; 3]>,
    pub motion: Option<String>,
    /// Components the boundary frees and absorbs (default "xyz"); its grid
    /// points keep their fixities of the others.
    #[serde(default = "default_quiet_dof")]
    pub dof: String,
}

fn default_quiet_dof() -> String {
    "xyz".into()
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct FreeField {
    #[serde(default)]
    pub range: Range,
    /// Components the free field frees and drives (default "xyz"); its grid
    /// points keep their fixities of the others.
    #[serde(default = "default_quiet_dof")]
    pub dof: String,
}

/// Consolidation for `time` seconds: steps of fluid flow, each followed by
/// undrained mechanical steps until the ratio falls to `ratio` (at most
/// `max_steps` per flow step).
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct ConsolidationSpec {
    pub time: f64,
    #[serde(default = "default_consolidation_ratio")]
    pub ratio: f64,
    #[serde(default = "default_consolidation_steps")]
    pub max_steps: usize,
}

fn default_consolidation_ratio() -> f64 {
    1e-4
}
fn default_consolidation_steps() -> usize {
    10_000
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Seepage {
    #[serde(default)]
    pub range: Range,
}

/// Fluid flow at fixed effective stresses: to a steady state (no `time`),
/// or transient for `time` seconds.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct FlowSpec {
    pub time: Option<f64>,
    /// Steady state when the flow ratio (net over gross inflow at the grid
    /// points) falls to this value.
    #[serde(default = "default_flow_ratio")]
    pub ratio: f64,
    /// Step limit for the steady state.
    #[serde(default = "default_flow_steps")]
    pub max_steps: usize,
}

fn default_flow_ratio() -> f64 {
    1e-6
}
fn default_flow_steps() -> usize {
    1_000_000
}

/// Elevation of a horizontal water table, or points [x, z] of a water
/// table varying along x (linear between them, constant beyond).
#[derive(Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum WaterTable {
    Elevation(f64),
    Profile(Vec<[f64; 2]>),
}

impl WaterTable {
    pub fn elevation(&self, x: f64) -> f64 {
        match self {
            WaterTable::Elevation(z) => *z,
            WaterTable::Profile(p) => {
                let i = p.partition_point(|q| q[0] <= x);
                if i == 0 {
                    p[0][1]
                } else if i == p.len() {
                    p[i - 1][1]
                } else {
                    let (a, b) = (p[i - 1], p[i]);
                    a[1] + (b[1] - a[1]) * (x - a[0]) / (b[0] - a[0])
                }
            }
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct PorePressure {
    #[serde(default)]
    pub range: Range,
    /// Elevation (z) at which the given value holds.
    #[serde(default)]
    pub elevation: f64,
    pub value: Linear,
    /// Fix the pore pressure at this value (true) or release it (false); by
    /// default the condition stays.
    pub fix: Option<bool>,
}

/// Factor of safety by strength reduction. Trials divide the cohesion, the
/// tangent of the friction angle and the tensile strength of Mohr-Coulomb
/// materials by a factor F (the dilation angle is limited to the reduced
/// friction angle), each from the state at the start of the stage, until the
/// largest F at which the model still reaches equilibrium is bracketed.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct SafetySpec {
    /// A trial is in equilibrium when the ratio falls to this value.
    #[serde(default = "default_safety_ratio")]
    pub ratio: f64,
    /// Bracketing ends when (unstable F - stable F) / stable F is at most this.
    #[serde(default = "default_safety_tolerance")]
    pub tolerance: f64,
    /// Steps of one block of a trial (default: the steps an elastic solution
    /// of the model needs from zero stress).
    pub response_steps: Option<usize>,
    /// Materials whose strength is reduced (default: all Mohr-Coulomb ones).
    #[serde(default)]
    pub materials: Vec<String>,
    /// Interfaces whose strength is reduced too (default: all; [] for none).
    pub interfaces: Option<Vec<String>>,
}

fn default_safety_ratio() -> f64 {
    1e-5
}
fn default_safety_tolerance() -> f64 {
    0.005
}

/// Stresses of the (non-null) zones in a range, linear in elevation, at the
/// zone centroids. Components not given keep their values.
#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct InitialStress {
    #[serde(default)]
    pub range: Range,
    /// Elevation (z) at which the given values hold.
    #[serde(default)]
    pub elevation: f64,
    pub xx: Option<Linear>,
    pub yy: Option<Linear>,
    pub zz: Option<Linear>,
    pub xy: Option<Linear>,
    pub yz: Option<Linear>,
    pub zx: Option<Linear>,
    /// xx and yy (where not given) as this ratio times zz.
    pub k0: Option<f64>,
}

/// A value, or `[value, gradient]`: value + gradient * (z - elevation).
#[derive(Deserialize, Debug, Clone, Copy)]
#[serde(untagged)]
pub enum Linear {
    Constant(f64),
    Gradient([f64; 2]),
}

impl Linear {
    pub fn at(self, dz: f64) -> f64 {
        match self {
            Linear::Constant(v) => v,
            Linear::Gradient([v, g]) => v + g * dz,
        }
    }
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Assign {
    pub material: String,
    #[serde(default)]
    pub range: Range,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Fix {
    #[serde(default)]
    pub range: Range,
    /// Components to fix, any of "x", "y", "z" (for example "xyz").
    pub dof: String,
    /// Prescribed velocity of the fixed components (default zero).
    #[serde(default)]
    pub velocity: [f64; 3],
    /// Time function scaling the velocity (dynamic stages).
    pub motion: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Free {
    #[serde(default)]
    pub range: Range,
    pub dof: String,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Pressure {
    /// Boundary faces whose grid points are all in the range.
    #[serde(default)]
    pub range: Range,
    /// Normal pressure, positive pushing into the material, at the face
    /// centroid (a value, or [value, gradient] in z from `elevation`).
    pub value: Linear,
    #[serde(default)]
    pub elevation: f64,
    /// Time function scaling the pressure (dynamic stages).
    pub motion: Option<String>,
}

#[derive(Deserialize, Debug, Clone)]
#[serde(deny_unknown_fields)]
pub struct Solve {
    /// Target average unbalanced-force ratio.
    pub ratio: Option<f64>,
    /// Step limit when solving to a ratio.
    pub max_steps: Option<usize>,
    /// Run exactly this many steps (for example for velocity-controlled loading).
    pub steps: Option<usize>,
}

impl Default for Solve {
    fn default() -> Self {
        Solve {
            ratio: Some(1e-5),
            max_steps: None,
            steps: None,
        }
    }
}

pub fn dof_mask(dof: &str) -> Result<i32> {
    let mut m = 0;
    for c in dof.chars() {
        m |= match c {
            'x' | 'X' => 1,
            'y' | 'Y' => 2,
            'z' | 'Z' => 4,
            ' ' | ',' => 0,
            _ => bail!("unknown component '{c}' in dof \"{dof}\" (use x, y, z)"),
        };
    }
    ensure!(m != 0, "dof \"{dof}\" selects no component");
    Ok(m)
}

impl Model {
    pub fn load(path: &Path) -> Result<Model> {
        let text =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let mut m = Model::parse(&text).with_context(|| format!("in {}", path.display()))?;
        m.base_dir = path.parent().map(Path::to_path_buf).unwrap_or_default();
        Ok(m)
    }

    pub fn parse(text: &str) -> Result<Model> {
        let m: Model = toml::from_str(text)?;
        m.check()?;
        Ok(m)
    }

    fn check(&self) -> Result<()> {
        ensure!(!self.stage.is_empty(), "the model has no [[stage]]");
        if let Some(sc) = &self.script {
            ensure!(sc.file.is_some() != sc.source.is_some(), "[script] needs a file or a source (one of them)");
            ensure!(
                sc.history.is_empty() || self.history.is_some(),
                "[script] history needs a [history] section (its interval)"
            );
        }
        ensure!(
            self.settings.check_interval > 0,
            "settings.check_interval must be positive"
        );
        ensure!(
            (0.0..1.0).contains(&self.settings.damping),
            "settings.damping must be in [0, 1)"
        );
        for (i, m) in self.material.iter().enumerate() {
            ensure!(m.name != "null", "material name \"null\" is reserved");
            ensure!(
                !self.material[..i].iter().any(|o| o.name == m.name),
                "material \"{}\" is defined twice",
                m.name
            );
            m.elastic_moduli()
                .with_context(|| format!("material \"{}\"", m.name))?;
            if m.model == "hoek-brown" {
                m.hoek_brown()
                    .with_context(|| format!("material \"{}\"", m.name))?;
            }
            if m.model == "ubiquitous-joint" {
                ensure!(
                    m.joint_dip.is_some_and(|d| (0.0..=90.0).contains(&d)) && m.joint_dip_direction.is_some(),
                    "material \"{}\": ubiquitous-joint needs joint_dip (0 to 90 degrees) and joint_dip_direction",
                    m.name
                );
                ensure!(
                    (0.0..90.0).contains(&m.joint_friction) && (0.0..90.0).contains(&m.joint_dilation),
                    "material \"{}\": joint_friction and joint_dilation must be in [0, 90) degrees",
                    m.name
                );
            }
            ensure!(
                m.porosity.is_none_or(|n| n > 0.0 && n < 1.0),
                "material \"{}\": porosity must be in (0, 1)",
                m.name
            );
            ensure!(
                !(m.mobility.is_some() && m.hydraulic_conductivity.is_some()),
                "material \"{}\": give hydraulic_conductivity or mobility, not both",
                m.name
            );
            ensure!(
                m.mobility.or(m.hydraulic_conductivity).is_none_or(|k| k >= 0.0),
                "material \"{}\": hydraulic_conductivity and mobility must not be negative",
                m.name
            );
            ensure!(
                m.hydraulic_conductivity.is_none() || self.settings.gravity.iter().any(|&g| g != 0.0),
                "material \"{}\": hydraulic_conductivity needs gravity (or give mobility)",
                m.name
            );
            ensure!(
                m.retention.is_none_or(|r| r.alpha > 0.0 && r.n > 1.0 && (0.0..1.0).contains(&r.residual)),
                "material \"{}\": retention needs alpha > 0, n > 1 and residual in [0, 1)",
                m.name
            );
            ensure!(
                m.conductivity >= 0.0 && m.specific_heat >= 0.0,
                "material \"{}\": conductivity and specific_heat must not be negative",
                m.name
            );
            let tables = m.tables();
            for (name, t) in tables.iter().chain(&[("cap_table", &m.cap_table)]) {
                ensure!(
                    t.is_empty()
                        || if *name == "cap_table" {
                            m.model == "double-yield"
                        } else {
                            ["strain-softening", "double-yield"].contains(&m.model.as_str())
                        },
                    "material \"{}\": {name} does not belong to model \"{}\"",
                    m.name,
                    m.model
                );
                ensure!(
                    t.iter().all(|p| p[0] >= 0.0 && p.iter().all(|v| v.is_finite()))
                        && t.windows(2).all(|w| w[1][0] >= w[0][0]),
                    "material \"{}\": {name} needs finite points with strains from 0 upward",
                    m.name
                );
            }
            let dp = m.model == "drucker-prager";
            ensure!(
                dp || (m.qphi.is_none() && m.kphi.is_none() && m.qpsi.is_none() && m.fit.is_none()),
                "material \"{}\": qphi, kphi, qpsi and fit belong to model \"drucker-prager\"",
                m.name
            );
            if dp {
                m.drucker_prager().with_context(|| format!("material \"{}\"", m.name))?;
                ensure!(m.tension >= 0.0, "material \"{}\": tension must not be negative", m.name);
            }
            let creep = ["burgers", "burgers-mohr", "power", "power-mohr"].contains(&m.model.as_str());
            ensure!(
                creep
                    || (m.kelvin_shear.is_none()
                        && m.kelvin_viscosity == 0.0
                        && m.maxwell_viscosity == 0.0
                        && m.creep_constant.is_none()
                        && m.creep_exponent.is_none()),
                "material \"{}\": creep properties belong to the burgers and power models",
                m.name
            );
            if creep {
                m.creep().with_context(|| format!("material \"{}\"", m.name))?;
            }
            ensure!(
                m.model != "double-yield" || !m.cap_table.is_empty(),
                "material \"{}\": double-yield needs cap_table",
                m.name
            );
            if m.model == "finn" {
                m.finn().with_context(|| format!("material \"{}\"", m.name))?;
            } else {
                ensure!(
                    m.c1.is_none() && m.c2.is_none() && m.relative_density.is_none(),
                    "material \"{}\": c1, c2 and relative_density belong to model \"finn\"",
                    m.name
                );
            }
        }
        for (i, f) in self.interface.iter().enumerate() {
            ensure!(
                !f.name.is_empty() && !self.interface[..i].iter().any(|o| o.name == f.name),
                "interface \"{}\": interfaces need different, non-empty names",
                f.name
            );
            ensure!(
                f.between.is_some() || f.range.is_some(),
                "interface \"{}\": give between (two zone groups) or a range of faces",
                f.name
            );
            ensure!(
                f.between.as_ref().is_none_or(|b| b[0] != b[1]),
                "interface \"{}\": between needs two different zone groups",
                f.name
            );
            ensure!(
                f.range.as_ref().is_none_or(|r| r.group.is_none() && r.set.is_none()),
                "interface \"{}\": the range selects faces by position (use between for zone groups)",
                f.name
            );
            f.check().with_context(|| format!("interface \"{}\"", f.name))?;
        }
        for (i, f) in self.structure.iter().enumerate() {
            ensure!(
                !f.name.is_empty() && !self.structure[..i].iter().any(|o| o.name == f.name),
                "structure \"{}\": structures need different, non-empty names",
                f.name
            );
            f.check().with_context(|| format!("structure \"{}\"", f.name))?;
        }
        for (i, m) in self.motion.iter().enumerate() {
            ensure!(
                !self.motion[..i].iter().any(|o| o.name == m.name),
                "motion \"{}\" is defined twice",
                m.name
            );
            ensure!(
                (m.sine.is_some() == m.points.is_empty())
                    && m.sine.as_ref().is_none_or(|s| s.frequency > 0.0 && s.cycles > 0.0)
                    && m.points.windows(2).all(|w| w[1][0] > w[0][0]),
                "motion \"{}\": give points [time, value] with increasing times, or sine = {{ frequency, cycles }}",
                m.name
            );
        }
        let mut large = false;
        for s in &self.stage {
            large = s.large_strain.unwrap_or(large);
            ensure!(
                !(large && s.factor_of_safety.is_some()),
                "stage \"{}\": the factor of safety needs small strain (set large_strain = false)",
                s.name
            );
            for a in &s.assign {
                ensure!(
                    a.material == "null" || self.material.iter().any(|m| m.name == a.material),
                    "stage \"{}\": unknown material \"{}\"",
                    s.name,
                    a.material
                );
            }
            for f in &s.fix {
                dof_mask(&f.dof)?;
            }
            for f in &s.free {
                dof_mask(&f.dof)?;
            }
            for q in &s.quiet {
                dof_mask(&q.dof)?;
            }
            for f in &s.free_field {
                dof_mask(&f.dof)?;
            }
            for f in &s.structure_fix {
                for d in [&f.dof, &f.rotation] {
                    if !d.is_empty() {
                        dof_mask(d)?;
                    }
                }
            }
            let named = s.structure_fix.iter().map(|f| (&f.structure, &f.range)).chain(s.structure_load.iter().map(|f| (&f.structure, &f.range)));
            for (name, r) in named {
                ensure!(
                    self.structure.iter().any(|f| &f.name == name),
                    "stage \"{}\": unknown structure \"{name}\"",
                    s.name
                );
                ensure!(
                    r.group.is_none() && r.set.is_none(),
                    "stage \"{}\": structure node ranges select by position (no group or set)",
                    s.name
                );
            }
            for name in s.install.iter().chain(&s.uninstall) {
                ensure!(
                    self.structure.iter().any(|f| &f.name == name),
                    "stage \"{}\": unknown structure \"{name}\"",
                    s.name
                );
            }
            for c in &s.interface {
                let f = self.interface.iter().find(|f| f.name == c.name).with_context(|| {
                    format!("stage \"{}\": unknown interface \"{}\"", s.name, c.name)
                })?;
                c.apply(f)
                    .check()
                    .with_context(|| format!("stage \"{}\": interface \"{}\"", s.name, c.name))?;
            }
            let sv = &s.solve;
            ensure!(
                sv.steps.is_some() || sv.ratio.is_some(),
                "stage \"{}\": solve needs ratio or steps",
                s.name
            );
            for st in &s.initial_stress {
                let given = [st.xx, st.yy, st.zz, st.xy, st.yz, st.zx];
                ensure!(
                    given.iter().any(Option::is_some),
                    "stage \"{}\": an initial_stress entry gives no stress component",
                    s.name
                );
                ensure!(
                    st.k0.is_none() || st.zz.is_some(),
                    "stage \"{}\": initial_stress k0 needs zz",
                    s.name
                );
                ensure!(
                    st.range.set.is_none(),
                    "stage \"{}\": initial_stress ranges select zones (use group, not set)",
                    s.name
                );
            }
            if let Some(WaterTable::Profile(p)) = &s.water_table {
                ensure!(
                    !p.is_empty() && p.windows(2).all(|w| w[1][0] > w[0][0]),
                    "stage \"{}\": a water_table profile needs points [x, z] with increasing x",
                    s.name
                );
            }
            if s.water_table.is_some() {
                ensure!(
                    self.settings.gravity[2] < 0.0,
                    "stage \"{}\": water_table needs gravity in -z",
                    s.name
                );
            }
            let motions = s
                .fix
                .iter()
                .map(|f| &f.motion)
                .chain(s.quiet.iter().map(|q| &q.motion))
                .chain(s.pressure.iter().map(|p| &p.motion));
            for m in motions.flatten() {
                ensure!(
                    self.motion_index(m).is_some(),
                    "stage \"{}\": unknown motion \"{m}\"",
                    s.name
                );
            }
            if let Some(t) = &s.thermal {
                ensure!(
                    t.time.is_none_or(|t| t > 0.0) && t.ratio > 0.0 && t.max_steps > 0,
                    "stage \"{}\": thermal needs a positive time (or ratio and max_steps)",
                    s.name
                );
                ensure!(
                    s.flow.is_none() && s.consolidation.is_none() && s.dynamic.is_none() && s.factor_of_safety.is_none(),
                    "stage \"{}\": give thermal and flow, consolidation, dynamic or factor_of_safety in different stages",
                    s.name
                );
                ensure!(
                    self.material.iter().any(|m| m.conductivity > 0.0 && (t.time.is_none() || m.specific_heat * m.density > 0.0)),
                    "stage \"{}\": thermal needs a material with conductivity (and, for a time, specific_heat and density)",
                    s.name
                );
            }
            for c in &s.convection {
                ensure!(c.coefficient >= 0.0, "stage \"{}\": convection coefficients must not be negative", s.name);
            }
            if let Some(d) = &s.dynamic {
                ensure!(
                    d.time > 0.0 && d.time_step.is_none_or(|t| t > 0.0),
                    "stage \"{}\": dynamic needs a positive time (and time_step)",
                    s.name
                );
                ensure!(
                    d.rayleigh.is_none_or(|r| r.fraction > 0.0 && r.fraction < 1.0 && r.frequency > 0.0),
                    "stage \"{}\": rayleigh needs a fraction in (0, 1) and a positive frequency",
                    s.name
                );
                ensure!(
                    (0.0..1.0).contains(&d.local_damping),
                    "stage \"{}\": local_damping must be in [0, 1)",
                    s.name
                );
                ensure!(
                    s.factor_of_safety.is_none() && s.flow.is_none() && s.consolidation.is_none(),
                    "stage \"{}\": give dynamic and factor_of_safety, flow or consolidation in different stages",
                    s.name
                );
                ensure!(
                    self.material.iter().all(|m| m.model == "null" || m.density > 0.0),
                    "stage \"{}\": dynamic analysis needs a density for every material",
                    s.name
                );
                ensure!(
                    self.structure.iter().all(|f| f.density > 0.0),
                    "stage \"{}\": dynamic analysis needs a density for every structure",
                    s.name
                );
            }
            ensure!(
                s.free_field.is_empty() || s.dynamic.is_some(),
                "stage \"{}\": free_field needs a dynamic stage",
                s.name
            );
            if let Some(c) = &s.creep {
                ensure!(
                    c.time > 0.0 && c.time_step > 0.0 && c.ratio > 0.0 && c.max_time_step.is_none_or(|m| m >= c.time_step),
                    "stage \"{}\": creep needs a positive time, time_step and ratio (and max_time_step at least time_step)",
                    s.name
                );
                ensure!(
                    s.dynamic.is_none() && s.factor_of_safety.is_none() && s.consolidation.is_none() && !s.undrained,
                    "stage \"{}\": give creep and dynamic, factor_of_safety, consolidation or undrained in different stages",
                    s.name
                );
                ensure!(
                    self.material.iter().any(|m| m.model.starts_with("burgers") || m.model.starts_with("power")),
                    "stage \"{}\": creep needs a burgers or power material",
                    s.name
                );
            }
            if let Some(c) = &s.consolidation {
                ensure!(
                    c.time > 0.0 && c.ratio > 0.0 && c.max_steps > 0,
                    "stage \"{}\": consolidation needs a positive time, ratio and max_steps",
                    s.name
                );
                ensure!(
                    s.flow.is_none() && s.factor_of_safety.is_none(),
                    "stage \"{}\": give consolidation, flow and factor_of_safety in different stages",
                    s.name
                );
                ensure!(
                    self.material.iter().any(|m| self.mobility(m) > 0.0),
                    "stage \"{}\": consolidation needs a material with hydraulic_conductivity or mobility",
                    s.name
                );
            }
            ensure!(
                !(s.undrained && s.factor_of_safety.is_some()),
                "stage \"{}\": the factor of safety is for drained conditions (no undrained)",
                s.name
            );
            if let Some(f) = &s.flow {
                ensure!(
                    f.time.is_none_or(|t| t > 0.0) && f.ratio > 0.0,
                    "stage \"{}\": flow needs a positive time or ratio",
                    s.name
                );
                ensure!(
                    s.factor_of_safety.is_none(),
                    "stage \"{}\": give flow and factor_of_safety in different stages",
                    s.name
                );
                ensure!(
                    self.material.iter().any(|m| self.mobility(m) > 0.0),
                    "stage \"{}\": flow needs a material with hydraulic_conductivity or mobility",
                    s.name
                );
            }
            if let Some(f) = &s.factor_of_safety {
                ensure!(
                    f.ratio > 0.0,
                    "stage \"{}\": factor_of_safety.ratio must be positive",
                    s.name
                );
                ensure!(
                    f.tolerance > 0.0 && f.tolerance < 1.0,
                    "stage \"{}\": factor_of_safety.tolerance must be in (0, 1)",
                    s.name
                );
                for name in f.interfaces.iter().flatten() {
                    ensure!(
                        self.interface.iter().any(|i| &i.name == name),
                        "stage \"{}\": factor_of_safety.interfaces: unknown interface \"{name}\"",
                        s.name
                    );
                }
                for name in &f.materials {
                    ensure!(
                        self.material.iter().any(|m| &m.name == name && m.model == "mohr-coulomb"),
                        "stage \"{}\": factor_of_safety.materials: \"{name}\" is not a Mohr-Coulomb material",
                        s.name
                    );
                }
                ensure!(
                    self.material.iter().any(|m| m.model == "mohr-coulomb"),
                    "stage \"{}\": the factor of safety needs a Mohr-Coulomb material",
                    s.name
                );
            }
        }
        Ok(())
    }

    /// True when the model has pore water (a [water] table, or stages that
    /// set pore pressures).
    pub fn has_water(&self) -> bool {
        self.water.is_some()
            || self.stage.iter().any(|s| {
                s.water_table.is_some()
                    || !s.pore_pressure.is_empty()
                    || !s.seepage.is_empty()
                    || s.flow.is_some()
                    || s.consolidation.is_some()
                    || s.undrained
                    || !s.well.is_empty()
                    || !s.recharge.is_empty()
            })
    }

    /// True when the model conducts heat or has thermal expansion, or its
    /// stages set temperatures or heat.
    pub fn has_thermal(&self) -> bool {
        self.material.iter().any(|m| m.conductivity > 0.0 || m.expansion != 0.0)
            || self.stage.iter().any(|s| {
                s.thermal.is_some()
                    || !s.temperature.is_empty()
                    || !s.heat_flux.is_empty()
                    || !s.convection.is_empty()
                    || !s.heat_source.is_empty()
            })
    }

    pub fn has_creep(&self) -> bool {
        self.stage.iter().any(|s| s.creep.is_some())
    }

    pub fn has_dynamic(&self) -> bool {
        self.stage.iter().any(|s| s.dynamic.is_some())
    }

    /// Index of a named motion.
    pub fn motion_index(&self, name: &str) -> Option<usize> {
        self.motion.iter().position(|m| m.name == name)
    }

    pub fn water_density(&self) -> f64 {
        self.water.as_ref().map_or(default_water_density(), |w| w.density)
    }

    pub fn water_bulk(&self) -> f64 {
        self.water.as_ref().map_or(default_water_bulk(), |w| w.bulk)
    }

    /// Mobility coefficient of a material (0: impermeable).
    pub fn mobility(&self, m: &MaterialSpec) -> f64 {
        match (m.mobility, m.hydraulic_conductivity) {
            (Some(k), _) => k,
            (None, Some(c)) => {
                let g = self.settings.gravity.iter().map(|g| g * g).sum::<f64>().sqrt();
                c / (self.water_density() * g)
            }
            _ => 0.0,
        }
    }

    /// Check the mesh specification (without generating or reading it).
    pub fn check_mesh_spec(&self) -> Result<()> {
        if let MeshSpec::Brick { size, zones, .. } = &self.mesh {
            ensure!(zones.iter().all(|&n| n > 0), "brick zones must be positive");
            ensure!(size.iter().all(|&s| s > 0.0), "brick size must be positive");
        }
        Ok(())
    }
}

/// The constitutive models (besides "null").
pub const MODELS: [&str; 13] = [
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
];

impl MaterialSpec {
    /// Models whose strength is Mohr-Coulomb (with cohesion, friction,
    /// dilation and tension).
    pub fn has_mohr_coulomb(&self) -> bool {
        ["mohr-coulomb", "strain-softening", "double-yield", "burgers-mohr", "power-mohr", "finn"]
            .contains(&self.model.as_str())
    }

    /// Finn constants C1 and C2.
    pub fn finn(&self) -> Result<[f64; 2]> {
        let c1 = match (self.c1, self.relative_density) {
            (Some(c1), None) => c1,
            (None, Some(dr)) => {
                ensure!(dr > 0.0 && dr <= 100.0, "relative_density must be in (0, 100] percent");
                ensure!(self.c2.is_none(), "finn takes c2 with c1, not with relative_density");
                7600.0 * dr.powf(-2.5)
            }
            _ => bail!("finn needs c1 or relative_density"),
        };
        let c2 = self.c2.unwrap_or(0.4 / c1);
        ensure!(c1 > 0.0 && c2 > 0.0, "finn needs c1 > 0 and c2 > 0");
        Ok([c1, c2])
    }

    /// Drucker-Prager constants qphi, kphi and qpsi.
    pub fn drucker_prager(&self) -> Result<[f64; 3]> {
        if let Some(qphi) = self.qphi {
            let kphi = self.kphi.context("drucker-prager needs kphi with qphi")?;
            let qpsi = self.qpsi.unwrap_or(0.0);
            ensure!(
                self.fit.is_none() && self.cohesion == 0.0 && self.friction == 0.0 && self.dilation == 0.0,
                "drucker-prager takes qphi, kphi and qpsi, or cohesion, friction, dilation and fit, not both"
            );
            ensure!(
                qphi >= 0.0 && kphi >= 0.0 && (0.0..=qphi).contains(&qpsi),
                "drucker-prager needs qphi >= 0, kphi >= 0 and 0 <= qpsi <= qphi"
            );
            return Ok([qphi, kphi, qpsi]);
        }
        ensure!(
            self.kphi.is_none() && self.qpsi.is_none(),
            "drucker-prager needs qphi with kphi and qpsi"
        );
        let (phi, psi, c) = (self.friction.to_radians(), self.dilation.to_radians(), self.cohesion);
        ensure!(
            self.dilation >= 0.0 && self.dilation <= self.friction && c >= 0.0,
            "dilation must be between 0 and the friction angle, and cohesion not negative"
        );
        let r3 = 3f64.sqrt();
        Ok(match self.fit.as_deref().unwrap_or("compression") {
            "compression" => [
                6.0 * phi.sin() / (r3 * (3.0 - phi.sin())),
                6.0 * c * phi.cos() / (r3 * (3.0 - phi.sin())),
                6.0 * psi.sin() / (r3 * (3.0 - psi.sin())),
            ],
            "extension" => [
                6.0 * phi.sin() / (r3 * (3.0 + phi.sin())),
                6.0 * c * phi.cos() / (r3 * (3.0 + phi.sin())),
                6.0 * psi.sin() / (r3 * (3.0 + psi.sin())),
            ],
            "plane-strain" => {
                let d = |a: f64| (9.0 + 12.0 * a.tan() * a.tan()).sqrt();
                [3.0 * phi.tan() / d(phi), 3.0 * c / d(phi), 3.0 * psi.tan() / d(psi)]
            }
            f => bail!("unknown fit \"{f}\" (use compression, extension or plane-strain)"),
        })
    }

    /// Creep constants: Burgers (Kelvin shear modulus, Kelvin viscosity,
    /// Maxwell viscosity) or power law (A, n, unused).
    pub fn creep(&self) -> Result<[f64; 3]> {
        if self.model.starts_with("burgers") {
            ensure!(
                self.creep_constant.is_none() && self.creep_exponent.is_none(),
                "burgers takes kelvin_shear, kelvin_viscosity and maxwell_viscosity"
            );
            let gk = self.kelvin_shear.unwrap_or(0.0);
            ensure!(
                gk >= 0.0 && self.kelvin_viscosity >= 0.0 && self.maxwell_viscosity >= 0.0,
                "kelvin_shear, kelvin_viscosity and maxwell_viscosity must not be negative"
            );
            ensure!(
                gk == 0.0 || self.kelvin_viscosity > 0.0,
                "kelvin_shear needs kelvin_viscosity > 0"
            );
            ensure!(
                self.kelvin_viscosity > 0.0 || self.maxwell_viscosity > 0.0,
                "burgers needs kelvin_viscosity or maxwell_viscosity"
            );
            return Ok([gk, self.kelvin_viscosity, self.maxwell_viscosity]);
        }
        ensure!(
            self.kelvin_shear.is_none() && self.kelvin_viscosity == 0.0 && self.maxwell_viscosity == 0.0,
            "power takes creep_constant and creep_exponent"
        );
        let a = self.creep_constant.context("power needs creep_constant")?;
        let n = self.creep_exponent.context("power needs creep_exponent")?;
        ensure!(a >= 0.0 && n >= 1.0, "power needs creep_constant >= 0 and creep_exponent >= 1");
        Ok([a, n, 0.0])
    }

    /// Hoek-Brown constants: uniaxial strength, mb, s, a (from gsi, mi and
    /// disturbance after Hoek, Carranza-Torres and Corkum, 2002).
    pub fn hoek_brown(&self) -> Result<[f64; 4]> {
        let ucs = self.ucs.filter(|&u| u > 0.0).context("hoek-brown needs ucs > 0")?;
        let (mb, s, a) = match (self.mb, self.s, self.a, self.gsi, self.mi) {
            (Some(mb), Some(s), Some(a), None, None) => (mb, s, a),
            (None, None, None, Some(gsi), Some(mi)) => {
                let d = self.disturbance;
                ensure!((0.0..=100.0).contains(&gsi), "gsi must be in [0, 100]");
                ensure!((0.0..=1.0).contains(&d), "disturbance must be in [0, 1]");
                (
                    mi * ((gsi - 100.0) / (28.0 - 14.0 * d)).exp(),
                    ((gsi - 100.0) / (9.0 - 3.0 * d)).exp(),
                    0.5 + ((-gsi / 15.0).exp() - (-20.0f64 / 3.0).exp()) / 6.0,
                )
            }
            _ => bail!("hoek-brown needs either mb, s and a, or gsi and mi (and disturbance)"),
        };
        ensure!(
            mb > 0.0 && s > 0.0 && s <= 1.0 && a > 0.0 && a < 1.0,
            "hoek-brown needs mb > 0, 0 < s <= 1 and 0 < a < 1"
        );
        Ok([ucs, mb, s, a])
    }

    /// Modified Cam-clay constants: lambda, kappa, M, initial
    /// preconsolidation pressure, reference pressure, reference specific
    /// volume, largest bulk modulus and Poisson's ratio.
    pub fn cam_clay(&self) -> Result<[f64; 8]> {
        let need = |v: Option<f64>, name: &str| {
            v.with_context(|| format!("cam-clay needs {name}"))
        };
        ensure!(
            self.young.is_none() && self.bulk.is_none() && self.shear.is_none(),
            "cam-clay takes bulk_max and poisson instead of young, bulk or shear"
        );
        let c = [
            need(self.lambda, "lambda")?,
            need(self.kappa, "kappa")?,
            need(self.critical_state_ratio, "critical_state_ratio")?,
            need(self.preconsolidation_pressure, "preconsolidation_pressure")?,
            need(self.reference_pressure, "reference_pressure")?,
            need(self.reference_volume, "reference_volume")?,
            need(self.bulk_max, "bulk_max")?,
            need(self.poisson, "poisson")?,
        ];
        ensure!(
            c[1] > 0.0 && c[0] > c[1],
            "cam-clay needs 0 < kappa < lambda"
        );
        ensure!(
            c[2] > 0.0 && c[3] > 0.0 && c[4] > 0.0 && c[6] > 0.0,
            "critical_state_ratio, preconsolidation_pressure, reference_pressure and bulk_max must be positive"
        );
        ensure!(c[5] > 1.0, "reference_volume (a specific volume) must exceed 1");
        ensure!(c[7] > -1.0 && c[7] < 0.5, "poisson must be in (-1, 0.5)");
        Ok(c)
    }

    /// The strain-softening tables by key name.
    pub fn tables(&self) -> [(&'static str, &Vec<[f64; 2]>); 4] {
        [
            ("cohesion_table", &self.cohesion_table),
            ("friction_table", &self.friction_table),
            ("dilation_table", &self.dilation_table),
            ("tension_table", &self.tension_table),
        ]
    }

    /// Bulk and shear modulus.
    pub fn elastic_moduli(&self) -> Result<(f64, f64)> {
        if self.model == "null" {
            return Ok((0.0, 0.0));
        }
        ensure!(
            MODELS.contains(&self.model.as_str()),
            "unknown model \"{}\" (use {} or null)",
            self.model,
            MODELS.join(", ")
        );
        if self.model == "cam-clay" {
            let [_, _, _, _, _, _, k, nu] = self.cam_clay()?;
            ensure!(self.density >= 0.0, "density must not be negative");
            return Ok((k, 1.5 * k * (1.0 - 2.0 * nu) / (1.0 + nu)));
        }
        let (k, g) = match (self.bulk, self.shear, self.young, self.poisson) {
            (Some(k), Some(g), None, None) => (k, g),
            (None, None, Some(e), Some(nu)) => {
                ensure!(nu > -1.0 && nu < 0.5, "poisson must be in (-1, 0.5)");
                (e / (3.0 * (1.0 - 2.0 * nu)), e / (2.0 * (1.0 + nu)))
            }
            _ => bail!("give either young and poisson, or bulk and shear"),
        };
        ensure!(k > 0.0 && g > 0.0, "moduli must be positive");
        ensure!(self.density >= 0.0, "density must not be negative");
        if self.has_mohr_coulomb() || (self.model == "drucker-prager" && self.qphi.is_none()) {
            ensure!(
                (0.0..90.0).contains(&self.friction),
                "friction must be in [0, 90) degrees"
            );
            ensure!(
                self.dilation >= 0.0 && self.dilation <= self.friction,
                "dilation must be between 0 and the friction angle"
            );
            ensure!(
                self.cohesion >= 0.0 && self.tension >= 0.0,
                "cohesion and tension must not be negative"
            );
        }
        Ok((k, g))
    }
}

/// Evaluates ranges against a mesh.
pub struct Selector {
    tol: f64,
}

impl Selector {
    pub fn new(mesh: &Mesh) -> Selector {
        Selector::from_bounds(mesh.bounds())
    }

    /// Selector for a model with this bounding box (the tolerance of range
    /// limits is 1e-6 of its diagonal).
    pub fn from_bounds((lo, hi): ([f64; 3], [f64; 3])) -> Selector {
        let d =
            ((hi[0] - lo[0]).powi(2) + (hi[1] - lo[1]).powi(2) + (hi[2] - lo[2]).powi(2)).sqrt();
        Selector {
            tol: 1e-6 * d.max(1e-12),
        }
    }

    /// The geometric conditions of a range at a point.
    pub fn geometric(&self, r: &Range, p: [f64; 3]) -> bool {
        let inside = |iv: &Option<[f64; 2]>, v: f64| match iv {
            Some([a, b]) => v >= a.min(*b) - self.tol && v <= a.max(*b) + self.tol,
            None => true,
        };
        if !(inside(&r.x, p[0]) && inside(&r.y, p[1]) && inside(&r.z, p[2])) {
            return false;
        }
        if let Some(c) = &r.cylinder {
            let ab = [c.b[0] - c.a[0], c.b[1] - c.a[1], c.b[2] - c.a[2]];
            let ap = [p[0] - c.a[0], p[1] - c.a[1], p[2] - c.a[2]];
            let l2 = ab[0] * ab[0] + ab[1] * ab[1] + ab[2] * ab[2];
            let t = (ap[0] * ab[0] + ap[1] * ab[1] + ap[2] * ab[2]) / l2;
            if t < -self.tol || t > 1.0 + self.tol {
                return false;
            }
            let d2 = (0..3).map(|k| (ap[k] - t * ab[k]).powi(2)).sum::<f64>();
            if d2.sqrt() > c.radius + self.tol {
                return false;
            }
        }
        if let Some(s) = &r.sphere {
            let d2 = (0..3).map(|k| (p[k] - s.center[k]).powi(2)).sum::<f64>();
            if d2.sqrt() > s.radius + self.tol {
                return false;
            }
        }
        true
    }

    fn group_id(mesh: &Mesh, name: &str) -> Result<u32> {
        mesh.group_names
            .iter()
            .position(|g| g == name)
            .map(|i| i as u32)
            .with_context(|| {
                format!(
                    "unknown zone group \"{name}\" (groups: {})",
                    mesh.group_names.join(", ")
                )
            })
    }

    pub fn zone(&self, mesh: &Mesh, r: &Range, z: usize) -> Result<bool> {
        ensure!(
            r.set.is_none(),
            "zone ranges cannot use \"set\" (use \"group\")"
        );
        if let Some(g) = &r.group {
            if mesh.zone_group[z] != Self::group_id(mesh, g)? {
                return Ok(false);
            }
        }
        Ok(self.geometric(r, mesh.centroid(z)))
    }

    /// Grid-point mask for a range.
    pub fn nodes(&self, mesh: &Mesh, r: &Range) -> Result<Vec<bool>> {
        let mut mask: Vec<bool> = mesh.nodes.iter().map(|&p| self.geometric(r, p)).collect();
        if let Some(s) = &r.set {
            let set = mesh.node_sets.get(s).with_context(|| {
                let names: Vec<&str> = mesh.node_sets.keys().map(String::as_str).collect();
                format!(
                    "unknown grid-point set \"{s}\" (sets: {})",
                    names.join(", ")
                )
            })?;
            let mut inset = vec![false; mesh.nodes.len()];
            for &n in set {
                inset[n as usize] = true;
            }
            for (m, i) in mask.iter_mut().zip(inset) {
                *m &= i;
            }
        }
        if let Some(g) = &r.group {
            let gi = Self::group_id(mesh, g)?;
            let mut ing = vec![false; mesh.nodes.len()];
            for z in 0..mesh.zone_count() {
                if mesh.zone_group[z] == gi {
                    for &n in mesh.zone_node_slice(z) {
                        ing[n as usize] = true;
                    }
                }
            }
            for (m, i) in mask.iter_mut().zip(ing) {
                *m &= i;
            }
        }
        Ok(mask)
    }
}
