<p align="center"><img src="logo.svg" alt="VISTRUM3D logo" width="480"></p>

# VISTRUM³ᴰ

VISTRUM³ᴰ (command `vistrum`) is a three-dimensional solver for geomechanics:
soil and rock under gravity, excavation and loading. It uses the explicit
Lagrangian finite-volume method with mixed discretization, runs on NVIDIA
GPUs and on CPUs, and scales over several GPUs and compute nodes with MPI.
A web interface (in the browser or as a desktop app) edits models, starts
and monitors runs, and shows results in 3D. AI assistants and other clients
of the Model Context Protocol (MCP) can do the same through tools.

## What it does

- **Cells:** hexahedra, tetrahedra, wedges and pyramids. Each hexahedron is
  computed as two overlays of five tetrahedra with volumetric-strain
  averaging, so plastic incompressible flow does not lock.
- **Constitutive models:** linear elastic; Mohr-Coulomb with tension cutoff
  and non-associated flow (dilation angle); strain softening or hardening
  (Mohr-Coulomb with cohesion, friction, dilation and tensile strength
  following tables of plastic strain); generalized Hoek-Brown (from mb, s
  and a, or from GSI, mi and the disturbance factor); weak plane
  (Mohr-Coulomb rock with a plane of weakness of given orientation and
  strength); modified Cam-clay (soft clays: pressure-dependent elasticity,
  elliptical yield surface, hardening with plastic compaction);
  Drucker-Prager; Mohr-Coulomb cap (strain-softening Mohr-Coulomb with a
  volumetric cap that hardens with plastic compaction); creep (Burgers and
  power law, each optionally with Mohr-Coulomb yield) over a creep time;
  Byrne (Mohr-Coulomb sand that compacts under cyclic shear by Byrne's 1991
  formula, so that pore pressures build up in undrained dynamic analyses:
  liquefaction); and `none` (excavated cells).
- **Loads and boundary conditions:** gravity, fixed or prescribed-velocity
  nodes, normal pressure on boundary faces.
- **Staged construction:** each stage can assign materials (including
  excavation with `none`), add or release fixities, apply pressure, reset
  displacements, and solve to equilibrium or for a number of steps.
- **Initial stresses** set directly (in-situ stresses varying with depth,
  horizontal stresses from K0), without solving.
- **Pore water:** pore pressures below a water table or set directly,
  effective stresses for all constitutive models, saturated weight, and
  water loads on faces; steady and transient groundwater flow with
  phreatic surfaces and seepage faces, wells and recharge, and unsaturated
  flow with suction (van Genuchten retention, Bishop effective stress);
  undrained loading and coupled consolidation.
- **Dynamic analysis:** real masses and time, Rayleigh or local damping,
  absorbing boundaries with wave input, free-field sides, velocities
  and pressures that follow time functions, and undrained pore pressures
  that follow the motion.
- **Interfaces:** contact surfaces along faces of the mesh (between cell
  groups or on planes), with normal and shear stiffness, Coulomb slip with
  cohesion and dilation, tensile strength, separation and reclosure, and
  effective normal stress with pore water; with large sliding, contact
  that follows the sides over any distance, also between separate grids.
- **Structural elements:** cables (rock bolts and anchors with a grout
  annulus, axial yield), beams (struts and frames with bending) and piles
  (beams coupled to the ground by shear and normal springs), with plastic
  hinges in bending; shells (thin plates and shells with membrane and
  bending action), liners (shells on normal and shear springs with tensile
  and frictional strength) and geogrids (membranes on frictional shear
  springs) on polygons and cylinders; linked to the cells they lie in,
  installed and removed by stage, with fixities and loads on their nodes.
- **Heat:** transient and steady heat conduction with fixed temperatures,
  heat fluxes, convection and heat sources; thermal expansion strains the
  cells as their temperature changes (thermal stresses).
- **Large strain:** the grid's coordinates follow its displacements and the
  stresses turn with the cells (Jaumann rate), with pressures that follow
  the faces; structures and interfaces move with the grid.
- **Factor of safety** by strength reduction, with the failure mechanism.
- **Scripts** (Rhai) that the solver calls at the start of each stage and
  at each convergence check: they query displacements, velocities,
  temperatures, pore pressures, forces and stresses, change fixities,
  velocities and pressures (servo control), end a solve, and add their own
  history columns.
- **Static solution:** mass-scaled explicit time stepping with local damping,
  solved until the average unbalanced-force ratio reaches a target. Masses
are scaled from the stiffness of each cell and the damping, so even very
flat or long cells stay stable.
- **Meshes:** built-in box generator; cross-sections of quadrilateral
  blocks with straight or circular sides and graded cells, drawn in the
  interface and extruded; or Gmsh meshes (MSH 2.2 and 4.1 ASCII). Gmsh
  physical volumes become cell groups; physical surfaces, curves and
  points become node sets for boundary conditions.
- **Model size:** no fixed limit on cells or nodes (64-bit
  numbering). Each rank holds only its own part of the mesh, so models grow
  with the number of ranks; memory is about 1 KB per cell on a GPU and
  2 KB per cell on a CPU.
- **Output:** VTK XML files (`.vtu`, `.pvtu` for parallel runs) readable by
  ParaView, with displacements, velocities, stresses, principal stresses,
  plastic state and accumulated plastic shear and tensile strain; a
  `run.json` index, history files (`history.csv`) and checkpoints for
  restarting.

## Building

Requirements: Rust (stable), a C++ compiler, and Node.js for the web
interface. CUDA is loaded at run time, so the solver builds without it; GPU
runs need the NVIDIA driver and the NVRTC library (part of the CUDA toolkit).

```sh
(cd ui && npm install && npm run build)   # web interface, embedded in the binary
cargo build --release                     # target/release/vistrum
cargo test --release                      # verification tests (GPU tests skip without a GPU)
```

Cargo features:

| feature  | default | purpose |
|----------|---------|---------|
| `cuda`   | yes     | GPU solver (CUDA through NVRTC, loaded at run time) |
| `server` | yes     | web interface and API (`vistrum serve`) |
| `mpi`    | no      | multi-node runs; needs an MPI installation and libclang |

MPI build, for example with an OpenMPI installation on `PATH`:

```sh
cargo build --release --features mpi
```

If the MPI bindings cannot find C headers such as `stddef.h`, point the
binding generator at a compiler include directory and at libclang:

```sh
export LIBCLANG_PATH=/usr/lib/llvm-<version>/lib
export BINDGEN_EXTRA_CLANG_ARGS="-I/usr/lib/gcc/x86_64-linux-gnu/<version>/include"
```

### Prebuilt programs

The [releases](https://github.com/the-farshad/VISTRUM3D/releases) have the
program for Linux (x86-64), macOS (Apple silicon) and Windows (x86-64),
with the web interface built in and the examples. Unpack it and run
`vistrum` from a terminal. macOS refuses downloaded programs that are not
signed; allow it once with:

```sh
xattr -d com.apple.quarantine vistrum
```

### macOS

Macs have no NVIDIA GPU, so runs use the CPU (all its cores). To build:

```sh
xcode-select --install                                           # C++ compiler
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh   # Rust
brew install node                                                # Node.js, or from nodejs.org
git clone https://github.com/the-farshad/VISTRUM3D.git && cd VISTRUM3D
(cd ui && npm ci && npm run build)
cargo build --release
target/release/vistrum serve --root examples   # then open the address it prints
```

### Docker

The image holds the program with the web interface and NVRTC, and serves
the interface for the directory mounted at `/work`. `docker-serve.sh`
(macOS and Linux) starts it for a folder on the first free port from 8080
and passes further options to `docker run`:

```sh
docker build -t vistrum .
./docker-serve.sh examples      # then open the address it prints
```

By hand, for example on Windows (if port 8080 is in use, change the first
8080 and open that port rather than the printed one):

```sh
docker run --rm --init -p 127.0.0.1:8080:8080 -v "$PWD/examples:/work" vistrum
```

- **GPUs:** on Linux with the NVIDIA Container Toolkit, add `--gpus all`
  (or `--gpus device=1` for one GPU), for example
  `./docker-serve.sh examples --gpus all`; the NVIDIA driver must be version
  575 or newer (CUDA 12.9). Without a GPU, runs use the CPU.
- **Stopping:** with `--init`, Ctrl+C and `docker stop` end the container at
  once; without it the program is the container's first process, which
  ignores Ctrl+C.
- **Docker Desktop (macOS, Windows):** containers run in a virtual machine,
  on the CPU only, with the cores and memory set in Docker Desktop.
- **File owner:** on Linux, add `--user "$(id -u):$(id -g)"` so the results
  belong to you rather than to root.
- **Other commands:** `docker run --rm --init -v "$PWD:/work" vistrum run
  model.toml --device cpu`, or for MCP clients
  `docker run -i --rm --init -v "$PWD:/work" vistrum mcp --root /work`.

## Running

```sh
vistrum check examples/tunnel.toml        # read the model and mesh, print a summary
vistrum preview examples/tunnel.toml --stage 1 --region '{"z": [0.0, 0.0]}' -o preview.vtu
                                          # the model after stage 1, without solving
vistrum run examples/tunnel.toml          # results in ./tunnel_out
vistrum run model.toml --device cpu       # force the CPU (default: GPU if available)
vistrum devices                           # list GPUs
```

Exit codes: `0` all stages converged, `3` a stage reached its step limit
without converging, `4` the run was stopped (SIGINT/SIGTERM), `1` error.

`vistrum preview` makes the changes of the first `--stage` stages (0: none,
only the mesh and its groups; default: all) without solving and writes a
`.vtu` file of all cells, empty ones included: cell groups, materials (0 =
none) and initial stresses of the cells; fixed components (bits 1 x, 2 y,
4 z), face pressures and, if the model has them, pore pressures and
temperatures at the nodes; and with `--region` the cells (by centroid)
and nodes it selects (`selected`). It prints a JSON summary with the
counts.

### Parallel and cluster runs

The mesh is split into parts, one per rank, each on its own GPU (the GPU is
chosen from the rank's position on its computer). Ranks are either threads
of one process (`--ranks`, no MPI needed) or MPI processes:

```sh
vistrum run model.toml --ranks 4 -o results             # 4 GPUs of one computer
mpirun -np 16 vistrum run model.toml -o results         # MPI build, any number of nodes
```

Results do not depend on the number of ranks: every node adds the
forces of its cells in the order of the global cell number, also across
ranks, so 1, 4 or 1000 ranks give the same results bit for bit (only the
printed convergence ratio can differ in its last digits).

Box meshes are generated directly in parts, so no rank ever holds the
whole model. A Gmsh mesh is read by every rank; for meshes too large for
that, split it once into one file per rank and use the parts in the model:

```sh
vistrum partition big.msh --ranks 64 -o big_parts
```

```toml
[mesh]
type = "parts"
dir = "big_parts"
```

`examples/slurm.sh` is a Slurm job for two nodes with four GPUs each. On
SIGTERM (Ctrl-C, `scancel`, or Slurm's `--signal` before a time limit), or
when a file named `STOP` appears in the output directory
(`touch results/STOP`), the run stops at its next convergence check and
still writes results and a checkpoint. Checkpoints are written after every stage and, with
`--checkpoint-every N`, every N steps:

```sh
vistrum run model.toml -o results --restart results/checkpoints/01_initial
```

A restart needs the same model file and the same number of ranks.

GPU results differ from CPU results in the last digits because the GPU fuses
multiply-add operations. `--exact` turns that off; the GPU then reproduces
the CPU results bit for bit, at some cost in speed.

`vistrum check model.toml` reads a model and prints its size without
building the whole mesh (a box model of any size is checked in a moment).

## User interface

```sh
vistrum serve --root path/to/project      # then open http://127.0.0.1:8080/
```

The server uses port 8080, or the next free port when that one is in use
(up to 100 further), and prints the address to open.

The interface lists the model files and runs in the project directory and
provides:

- **Build:** forms for every section of the model file (mesh, settings,
  pore water, cell groups, materials with the properties of their model,
  interfaces, structures, motions, histories, the script, and stages with
  any of their entries), with a preview of the model before solving next
  to them: cell groups, materials, fixed components, face pressures,
  initial stresses, pore pressures or temperatures after any stage, the
  structures' lines and the interfaces (their faces separate the cells),
  and the cells or nodes a region selects ("show" next to each region). The
  forms change the model file in place, so its comments and layout stay;
  "new model" in the project list starts one from a template. A summary of
  the model (cells, groups, materials, stages) is on the right. Meshes of
  type `extrusion` are drawn in a sketch of their cross-section: add,
  drag and delete points, draw blocks by clicking their corners and
  circular sides by their points and center, with snapping to a step,
  zoom and pan, and the blocks' cells shown as they will be made.
- **Results:** structures drawn as lines (in front of the cells or among
  them) colored by structure, axial or shear force, moments, torsion, yield
  state or coupling forces, and interfaces as faces colored by normal or
  shear stress, slip or state; a cell opacity to see them inside the model.
  Cells colored by group, material, plastic state,
  displacement, velocity, stress components, mean or von Mises stress,
  principal stresses, or plastic shear or tensile strain; contour bands or smooth colors; cell edges;
  vectors on the shown faces (displacement or velocity arrows, or crosses
  of the principal stresses along their directions, blue in compression
  and red in tension), at most about 28 across the model, with an automatic
  or given length;
  deformed shape with automatic or given scale (in large strain the grid is
  shown as it moved, and the scale exaggerates around it); cutting the model at an x,
  y or z plane; hiding cell groups; standard views; picking a cell to see
  its values; PNG export.
- **Data file:** editor for the model file with syntax highlighting, save
  (Ctrl+S) and check. It and the builder share the unsaved text.
- **Histories:** plots of the unbalanced-force ratio, recorded
  displacements and forces, against steps or any other recorded quantity.
- **Runs:** start runs on the GPU or CPU, with several ranks (as threads,
  or through an MPI launcher given with `--launcher "mpirun -np {n}"`),
  follow progress live, and stop them.

The 3D view reads result files one part at a time and keeps only the outer
surface, so it opens results of tens of millions of cells (20 million cells
in about 8 seconds).

On a cluster, start `vistrum serve` on the cluster and open it through an
SSH tunnel to the port it prints; it only accepts local connections by
default:

```sh
ssh -L 8080:127.0.0.1:8080 user@cluster   # then open http://127.0.0.1:8080/
```

On a loopback address the server also refuses requests addressed to other
host names, so that web pages cannot reach it by pointing their own domain
name at this computer. `--host 0.0.0.0` accepts connections from other
computers by any name; with `--localhost-only` the server listens on any
address but keeps refusing such requests. The Docker image uses it,
because a container must listen on all its addresses for its published
port.

### Desktop app

- **Installed web app:** in Chrome or Edge, open the interface and choose
  "Install" in the address bar; it then runs in its own window.
- **Native app (`desktop/`):** a Tauri window that starts the interface
  server on a local port. It runs models with the `vistrum` executable next
  to it or on `PATH`, in the project folder given as its argument (default
  `~/VISTRUM`). Build with `cargo build --release` in `desktop/` after
  `npm run build` in `ui/`. Linux needs WebKitGTK 4.1, libsoup 3 and GTK 3
  development packages; Windows and macOS use their built-in web views.
  The identifier in `desktop/tauri.conf.json` is a placeholder to change
  before distributing the app. The desktop app has so far been built on
  Linux only.

## AI assistants (MCP)

VISTRUM³ᴰ is a Model Context Protocol server, so AI assistants and other MCP
clients can write and check models, run them, follow and stop runs, and
read results. Two ways to connect:

- **Standard input and output:** the client starts `vistrum mcp`. For
  clients configured with JSON:

  ```json
  { "mcpServers": { "vistrum": { "command": "vistrum", "args": ["mcp", "--root", "/path/to/project"] } } }
  ```

  Clients configured with a command line run the same command:
  `vistrum mcp --root /path/to/project`.
  When the client disconnects, runs it started are stopped gracefully
  (results and checkpoints are written).
- **HTTP:** while `vistrum serve` runs, its MCP endpoint is `/mcp` at the
  address it prints, such as `http://127.0.0.1:8080/mcp`. Runs started by a client then also appear in
  the web interface, and keep running when the client disconnects. On a
  cluster, reach it through the same SSH tunnel as the interface.

Tools:

| tool | does |
|------|------|
| `list_files` | model files, meshes, run result folders and other files of the project |
| `model_reference` | the model file format (the "Model files" section below) |
| `read_file`, `write_file` | read (up to 1 MB) or write text files such as models |
| `check_model` | read a model and its mesh and summarize it, or report the error |
| `preview_model` | make the changes of a model's stages without solving: cells, groups, materials, sets and stages, and how many cells and nodes a region selects |
| `run_model` | start a run in the background (device, ranks, output folder, restart) |
| `list_jobs`, `job_status`, `stop_job` | follow runs (progress, finished stages, last output lines; optionally wait up to 60 s for the end) and stop them gracefully |
| `run_summary`, `history` | the `run.json` index and the histories (thinned to a given number of rows) |
| `result_statistics` | minimum and maximum of every result component with its location, cell counts per group, material and plastic state, and the values nearest to a point |

Paths are relative to the project directory; nothing outside it can be read
or written. Both protocol generations are supported: revision 2026-07-28
(stateless, with the protocol version and client capabilities in every
request) and revisions 2024-11-05 to 2025-11-25 (with an `initialize`
handshake). Web pages can use the HTTP endpoint only when they come from this
computer or from the server's own address (`Origin` check).

## Model files

Model files are TOML. Units are not fixed; use any consistent set (the
examples use SI: m, kg, s, Pa). Tension is positive.

```toml
title = "Tunnel excavation"

[mesh]
type = "box"                       # or: type = "gmsh", file = "slope.msh"; or "extrusion" (below)
origin = [0.0, 0.0, 0.0]
size = [40.0, 0.5, 40.0]
cells = [80, 1, 80]

[settings]
gravity = [0.0, 0.0, -9.81]
damping = 0.8                        # local damping coefficient (default 0.8)
check_interval = 50                  # steps between convergence checks

[[group]]                            # cell groups by region (applied in order)
name = "tunnel"
region = { cylinder = { a = [20.0, -1.0, 20.0], b = [20.0, 1.5, 20.0], radius = 3.0 } }

[[material]]
name = "rock"
model = "mohr-coulomb"               # or "elastic", "strain-softening", "hoek-brown", "weak-plane", "cam-clay",
                                     # "drucker-prager", "mohr-coulomb-cap", "burgers", "burgers-mohr", "power", "power-mohr",
                                     # "byrne", "none"
density = 2500.0
young = 2.0e9                        # or bulk = ..., shear = ...
poisson = 0.3
cohesion = 1.5e5
friction = 30.0                      # degrees
dilation = 0.0                       # degrees
tension = 5.0e4                      # capped at cohesion / tan(friction)

[[interface]]                        # contact surface along faces, see below
name = "fault"
region = { x = [20.0, 20.0], z = [0.0, 15.0] }
normal_stiffness = 1.0e10            # Pa/m
shear_stiffness = 1.0e10
friction = 25.0                      # degrees

[history]
interval = 200                       # steps between records
points = [[20.0, 0.0, 23.0]]         # displacement of the nearest nodes
forces = [{ name = "base", region = { z = [0.0, 0.0] } }]  # total force on nodes
structure_points = [[20.0, 0.0, 26.0]]  # displacement of the nearest structure nodes

[[stage]]
name = "initial"
assign = [{ material = "rock" }]     # no region: all cells
fix = [
  { region = { z = [0.0, 0.0] }, dof = "xyz" },
  { region = { x = [0.0, 0.0] }, dof = "x" },
]
solve = { ratio = 1.0e-5 }           # default; max_steps defaults to 200000

[[stage]]
name = "excavate"
assign = [{ material = "none", region = { group = "tunnel" } }]
reset_displacement = true
solve = { ratio = 1.0e-5, max_steps = 60000 }
```

Stage entries:

| key | meaning |
|-----|---------|
| `assign` | `{ material, region }`: assign a material (or `"none"`) to cells |
| `fix` | `{ region, dof, velocity }`: fix components (`"x"`, `"yz"`, ...); optional prescribed velocity `[vx, vy, vz]` per step |
| `free` | `{ region, dof }`: release fixed components |
| `pressure` | `{ region, value, elevation }`: normal pressure on boundary faces whose nodes are all in the region (positive pushes into the material); `value` may be `[value, gradient]` in z from `elevation`, at the face centroid, for water loads |
| `reset_displacement` | set displacements to zero before solving |
| `initial_stress` | list of `{ region, elevation, xx, yy, zz, xy, yz, zx, k0 }`: set cell stresses directly, see below |
| `water_table` | elevation of a horizontal water table, or points `[[x, z], ...]` of one varying along x: hydrostatic pore pressures below it, see below |
| `pore_pressure` | list of `{ region, elevation, value, fix }`: set node pore pressures directly (`value` or `[value, gradient]` in z); `fix = true` holds them during flow, `false` releases them |
| `seepage` | list of `{ region }`: seepage faces, where water can leave but the pore pressure cannot rise above 0 |
| `well` | list of `{ region, rate }`: water injected (or pumped, negative) at the nodes in the region, `rate` in total (m³/s), see below |
| `recharge` | list of `{ region, value }`: water entering through boundary faces whose nodes are all in the region (m/s), see below |
| `flow` | `{ ratio, max_steps }` for steady groundwater flow before `solve`, or `{ time }` for transient flow over that many seconds, see below |
| `undrained` | `true`: `solve` (or `dynamic`) without drainage, the pore pressures following the volume change of the skeleton |
| `consolidation` | `{ time, ratio, max_steps }`: flow and deformation coupled for that many seconds before `solve`, see below |
| `dynamic` | `{ time, rayleigh, local_damping, time_step }`: dynamic analysis for that many seconds instead of `solve`, see below |
| `creep` | `{ time, time_step, max_time_step, ratio }`: creep for that many seconds instead of `solve`, see below |
| `absorbing` | list of `{ region, velocity, motion, dof }`: absorbing boundaries during a dynamic stage, optionally with an input wave |
| `free_field` | list of `{ region, dof }`: free-field sides during a dynamic stage, see below |
| `interface` | list of `{ name, normal_stiffness, shear_stiffness, friction, cohesion, dilation, tension }`: new properties of interfaces from this stage on (those not given keep their values) |
| `install`, `uninstall` | names of structures to install or remove at the start of the stage |
| `structure_fix` | list of `{ structure, region, dof, rotation, velocity }`: fix translations (`dof`) and rotations (`rotation`, about `"x"`, ...) of structure nodes in the region, optionally with a prescribed velocity; `""` releases them |
| `structure_load` | list of `{ structure, region, force, moment }`: force and moment on each structure node in the region (replacing earlier ones) |
| `large_strain` | `true`: large strain from this stage on, `false`: small strain again (default: as the stage before; small strain at first), see below |
| `temperature` | list of `{ region, elevation, value, fix }`: set node temperatures (`value` or `[value, gradient]` in z); `fix = true` holds them during heat conduction, `false` releases them |
| `heat_flux` | list of `{ region, value }`: heat flux into the material (W/m²) through boundary faces whose nodes are all in the region; 0 removes it |
| `convection` | list of `{ region, coefficient, temperature }`: convection through boundary faces, flux h (T_ambient − T); coefficient 0 removes it |
| `heat_source` | list of `{ region, power }`: heat source in cells (W/m³) |
| `thermal` | `{ ratio, max_steps }` for steady heat conduction before `solve`, or `{ time }` for transient conduction over that many seconds, see below |
| `solve` | `{ ratio, max_steps }` to solve to equilibrium, or `{ steps }` for a fixed number of steps |
| `factor_of_safety` | instead of `solve`: the factor of safety by strength reduction, see below |

Assignments and boundary conditions carry over to later stages.

### Drawn meshes

A mesh of type `extrusion` is a cross-section in the x-z plane (z up)
extruded along y, as for tunnels, slopes and other models of constant
section. The cross-section is made of quadrilateral blocks between
`points` ([x, z]); each block has four `corners` (point indices, in order
around it), `cells` along its first side (corners 0 to 1, and 3 to 2) and
its second side (1 to 2, and 0 to 3), an optional size `ratio` of
consecutive cells along them (cells grow by the ratio from corner 0), and
the cell `group` of its cells. Sides listed in `arcs` are circular (the
shorter arc around `center`, as far from both points). Blocks meet at
whole sides and share their nodes there, so a shared side must be
split alike by both blocks (the same cells, and the ratio in the same
direction); the inside of each block follows its four sides. `extrude`
gives the extent along y, its cells and their ratio. The model builder
draws and edits these meshes (see the interface above).

```toml
[mesh]                               # a quarter of a ring, radii 1 and 10, 1 m thick
type = "extrusion"
points = [[1.0, 0.0], [10.0, 0.0], [0.0, 10.0], [0.0, 1.0]]
blocks = [{ corners = [0, 1, 2, 3], cells = [20, 16], ratio = [1.15, 1.0], group = "rock" }]
arcs = [{ points = [1, 2], center = [0.0, 0.0] }, { points = [0, 3], center = [0.0, 0.0] }]
extrude = { y = [0.0, 1.0], cells = 1 }
```

### Strain softening

A `strain-softening` material is Mohr-Coulomb with properties that follow
tables of the cell's accumulated plastic strain: points `[strain, value]`,
linear in between and constant beyond the last point. Cohesion, friction
and dilation (degrees) follow the plastic shear strain, the tensile strength
the plastic tensile strain; a property without a table keeps its constant
value.

```toml
[[material]]
name = "rock"
model = "strain-softening"
density = 2500.0
young = 2.0e9
poisson = 0.3
friction = 35.0
tension = 1.0e5
cohesion_table = [[0.0, 2.0e5], [0.01, 5.0e4]]   # softening to a residual cohesion
dilation_table = [[0.0, 10.0], [0.01, 0.0]]
tension_table = [[0.0, 1.0e5], [0.001, 0.0]]
```

The plastic shear strain increment of a cell is √(½ Σ (Δεᵢᵖ − Δεₘᵖ)²) over
the principal plastic strain increments (Δεₘᵖ their mean), the plastic
tensile strain increment is the plastic strain across the tension cutoff;
both are averaged over the cell and written to the result files
(`plastic_shear_strain`, `plastic_tensile_strain`, also for Mohr-Coulomb
cells). A cell that gets a different material starts again from zero.

### Hoek-Brown

A `hoek-brown` material yields at σ₁ = σ₃ + σci (mb σ₃/σci + s)ᵃ
(principal stresses, compression positive), with `ucs` = σci the uniaxial
compressive strength of the intact rock. Give `mb`, `s` and `a`, or `gsi`,
`mi` and `disturbance` (D, default 0) for the constants of Hoek, Carranza-Torres
and Corkum (2002). The tensile strength is s σci / mb (lower if `tension`
is given and smaller); plastic flow uses the constant `dilation` angle.

```toml
[[material]]
name = "rock mass"
model = "hoek-brown"
density = 2600.0
young = 5.0e9
poisson = 0.25
ucs = 5.0e7
gsi = 55.0
mi = 12.0
disturbance = 0.0
dilation = 5.0
```

### Weak plane

A `weak-plane` material is Mohr-Coulomb rock (`cohesion`, `friction`,
`dilation`, `tension`) with a weak plane in every cell, such as bedding or
foliation. The plane is given by `joint_dip` (0 to 90°) and
`joint_dip_direction` (degrees clockwise from the y axis seen from above, so
90 dips toward +x), with its strength `joint_cohesion`, `joint_friction`,
`joint_dilation` (degrees) and `joint_tension` (capped at cohesion / tan
friction). Each step corrects the rock first, then slip and opening on the
plane. Cells slipping or opening on the plane have their own plastic
states in the result files.

```toml
[[material]]
name = "shale"
model = "weak-plane"
density = 2400.0
young = 1.0e9
poisson = 0.25
cohesion = 1.0e6
friction = 35.0
tension = 1.0e5
joint_dip = 30.0
joint_dip_direction = 120.0
joint_cohesion = 5.0e4
joint_friction = 20.0
```

### Modified Cam-clay

A `cam-clay` material is a soft clay whose state is its mean pressure p
(compression positive), von Mises stress q, preconsolidation pressure pc
and specific volume v. Its bulk modulus is v p / κ, capped at `bulk_max`
(which also sets the time step), and its shear modulus follows from
`poisson`. It yields at q² + M² p (p − pc) = 0 with associated flow, and pc
grows with plastic compaction εᵥᵖ as dpc / pc = v dεᵥᵖ / (λ − κ). Give
`lambda` (λ) and `kappa` (κ), the slopes of the normal consolidation and
swelling lines in v against ln p, `critical_state_ratio` (M), the specific
volume `reference_volume` on the normal consolidation line at
`reference_pressure` (p₁), and `preconsolidation_pressure`.

Each cell sets pc and v from its stresses the first time it is computed:
pc is `preconsolidation_pressure`, or larger if the stresses lie outside
that yield surface, and v is that of the swelling line through pc and p.
The clay has no strength without confinement, so give the cells their
stresses with `initial_stress` in the stage that assigns the material.
Results include `preconsolidation_pressure` and `specific_volume`.

```toml
[[material]]
name = "clay"
model = "cam-clay"
density = 1800.0
lambda = 0.2
kappa = 0.05
critical_state_ratio = 1.2
preconsolidation_pressure = 1.5e5    # overconsolidation ratio 1.5 at p = 100 kPa
reference_pressure = 1.0e3
reference_volume = 2.5
bulk_max = 1.0e8
poisson = 0.3
```

### Drucker-Prager

A `drucker-prager` material yields in shear at √J₂ + qφ σ − kφ = 0 (σ the
mean stress, tension positive, J₂ the second invariant of the stress
deviator) with flow potential √J₂ + qψ σ, and in tension at σ = `tension`
(at most kφ / qφ, the cone's apex). Give `qphi`, `kphi` and `qpsi`
(default 0), or `cohesion`, `friction` and `dilation` with `fit` choosing
the Mohr-Coulomb condition that the cone matches: `"compression"` (the
default; the outer cone, equal to Mohr-Coulomb in triaxial compression),
`"extension"` (the inner cone, equal in triaxial extension) or
`"plane-strain"` (equal at failure in plane strain with associated flow).

```toml
[[material]]
name = "fill"
model = "drucker-prager"
density = 1900.0
young = 5.0e7
poisson = 0.3
cohesion = 1.0e4
friction = 30.0
fit = "plane-strain"
```

### Mohr-Coulomb cap

A `mohr-coulomb-cap` material is a strain-softening Mohr-Coulomb material (the
same keys and tables) with a volumetric cap: its mean pressure p
(compression positive) stays at most the cap pressure, which follows
`cap_table`, points `[plastic volumetric strain, cap pressure]` (compaction
positive, linear in between and constant beyond the last point). Pressure
beyond the cap compacts the material plastically (associated flow at the
cap: volume only) and the cap hardens along the table. Results include
`cap_pressure` and `plastic_volumetric_strain`, and the cell state shows
yield on the cap.

```toml
[[material]]
name = "backfill"
model = "mohr-coulomb-cap"
density = 1800.0
young = 1.0e8
poisson = 0.25
cohesion = 5.0e3
friction = 32.0
cap_table = [[0.0, 2.0e5], [0.05, 1.0e6], [0.1, 4.0e6]]
```

### Byrne (liquefaction)

A `byrne` material is Mohr-Coulomb (the same keys) whose volume compacts
under cyclic shear, after Byrne (1991): a cycle of shear strain amplitude
γ compacts it by Δεvd = C1 γ exp(−C2 εvd / γ), with εvd the compaction so
far. Give `c1` (and `c2`, default 0.4 / C1), or instead `relative_density`
(percent) for Byrne's C1 = 7600 Dr^−2.5. Cycles count in dynamic stages
only (the steps of a static solution are no loading history); in other
stages the material is Mohr-Coulomb.

Each cell follows the change e of its deviatoric strain since the last
reversal through the distance r = √(2 e : e) (in simple shear, the change
of the engineering shear strain). A reversal is r coming back by more
than 1% of its largest value r_max; that half cycle had the amplitude g =
r_max / 2 and compacts the cell by ½ C1 g exp(−C2 εvd / g), half the
compaction of a cycle, and the next half cycle starts at the turning
point. The compaction strains the cell as a cooling would: held at
constant volume, its mean effective stress falls by K Δεvd; undrained
(`undrained = true`), the pore water resists the volume change and the
pore pressure rises instead, by (Kw / n) K Δεvd / (M + Kw / n) under a
constant vertical stress (M the constrained modulus). Results include
`cyclic_compaction` (εvd).

```toml
[[material]]
name = "loose_sand"
model = "byrne"
density = 1900.0
young = 5.0e7
poisson = 0.3
friction = 33.0
porosity = 0.4
relative_density = 40.0
```

### Creep

Creep models deform with time: in a stage with `creep = { time, time_step }`
every mechanical step advances the time by the creep time step, for `time`
seconds instead of `solve`; in other stages they respond elastically (with
their instantaneous stiffness). With `max_time_step`, the creep time step
adapts: it grows by 10 % per check interval while the ratio stays below
`ratio` / 10 (`ratio` default 1e-3), up to `max_time_step`, and halves while
the ratio exceeds `ratio`, down to `time_step`. The volumetric response is
elastic (bulk modulus from `young` and `poisson`, or `bulk`).

- `burgers`: a Kelvin body (`kelvin_shear` G_K, `kelvin_viscosity` η_K) and a
  Maxwell body (the shear modulus G_M and `maxwell_viscosity` η_M) in series
  in shear; a viscosity of 0 leaves that dashpot out. Under a constant
  uniaxial stress σ the axial strain is σ/E + σ t / (3 η_M) + σ (1 −
  e^(−G_K t / η_K)) / (3 G_K).
- `power`: deviatoric creep strain rate 3/2 A q^(n−1) s (s the stress
  deviator, q the von Mises stress), so a uniaxial stress σ creeps at A σⁿ;
  `creep_constant` A, `creep_exponent` n (at least 1).
- `burgers-mohr`, `power-mohr`: the same with Mohr-Coulomb yield
  (`cohesion`, `friction`, `dilation`, `tension`) after each creep step.

The creep time step must stay small compared with the material's
relaxation times (η_M / G_M, η_K / G_K, and for the power law
1 / (3 G A qⁿ⁻¹)) and slow enough for the mechanical steps to keep the
model near equilibrium; the ratio shows how close it stays. Histories get a
`time` column.

```toml
[[material]]
name = "salt"
model = "power"
density = 2200.0
young = 2.5e10
poisson = 0.25
creep_constant = 1.0e-36             # 1/(Pa^n s)
creep_exponent = 4.0

[[stage]]
name = "creep"
creep = { time = 3.15e7, time_step = 100.0, max_time_step = 1.0e4 }
```

### Initial stresses

`initial_stress` sets the stresses of the cells in a region (cells with a
material, by centroid) without solving, for example in-situ stresses.
Each component is a value, or `[value, gradient]` for value + gradient ×
(z − `elevation`); `k0` gives `xx` and `yy`, where not given, as k0 × `zz`.
Components an entry does not give keep their values, and entries apply in
order, so layered ground is one entry per layer:

```toml
initial_stress = [
  # 5 m of soil (unit weight 17.66 kN/m3) on rock (21.58 kN/m3), surface at z = 30
  { region = { z = [25.0, 30.0] }, elevation = 30.0, zz = [0.0, 17658.0], k0 = 0.5 },
  { region = { z = [0.0, 25.0] }, elevation = 25.0, zz = [-88290.0, 21582.0], k0 = 0.8 },
]
```

Stresses that balance gravity and the boundary conditions leave the model
in equilibrium; a following `solve` confirms it in a few steps.

### Pore water

Pore pressures (compression positive) belong to the nodes; a cell's
pore pressure is the mean of its nodes' values. Cells carry
effective stresses: every constitutive model works with the effective
stress σ′ = σ + p, and the cell forces come from the total stress σ. The
result files hold the total `stress` and `principal_stress`, and for models
with pore water also `effective_stress`, `pore_pressure` and `saturation`.

`water_table` sets the pore pressure of every node to ρw g × depth
below the table (0 above it) and the saturation to 1 below and 0 above;
`pore_pressure` entries then set values in regions (those nodes
become saturated). A cell weighs `density` (the dry density) plus
`porosity` (default 0.5) × saturation × ρw, with ρw from

```toml
[water]
density = 1000.0                     # default
```

Initial stresses are total stresses, and with pore pressures `k0` relates
the effective stresses (σ′xx = σ′yy = k0 σ′zz). Water standing above the
ground or against a face is a `pressure` with a gradient, for example a
reservoir 10 m deep against the face x = 0:

```toml
pressure = [{ region = { x = [0.0, 0.0] }, value = [98100.0, -9810.0], elevation = 0.0 }]
```

Without `flow`, pore pressures stay as set.

### Groundwater flow

A stage with `flow` first lets the water flow through the cells at fixed
effective stresses, then solves the mechanics with the pore pressures and
saturation it leaves (`solve = { steps = 0 }` for flow only). The Darcy
flux is −k kᵣ (∇p − ρw g), with `hydraulic_conductivity` K (m/s, so k = K /
(ρw g)) or `mobility` k (m²/(Pa s)) per material; materials without either
are impermeable. Where the pore pressure would fall below 0 the pores drain
instead (saturation below 1, relative permeability kᵣ = s² (3 − 2s),
weighted upstream), which forms the phreatic surface of unconfined flow.

- `flow = { ratio = 1.0e-6 }` (the default ratio) solves for the steady
  state: the flow ratio, the net inflow over the gross inflow at the
  nodes plus the flow the water's weight drives through them at full
  permeability, must fall to `ratio` (within `max_steps`, default
  1 000 000).
- `flow = { time = 3600.0 }` follows the transient flow for that many
  seconds, with the storage of the pores from the water's bulk modulus
  (`[water] bulk`, default 2.0e9 Pa) on a rigid skeleton.

Nodes with `pore_pressure ... fix = true` keep their pore pressure
and supply or take any water; `seepage` nodes let water leave where
it reaches them saturated (the downstream face of a dam above the
tailwater). Each flow reports the steps, the ratio, and the water entering
and leaving at those nodes (m³/s), on the console and in `run.json`.

Wells and recharge supply or take water (they stay until a later stage
changes them; 0 removes them): `well = [{ region, rate }]` injects `rate`
(m³/s; negative pumps) shared equally among the nodes in the region,
for example the nodes along a well screen; `recharge = [{ region,
value }]` lets `value` (m/s, volume per unit area and time) enter through
the boundary faces whose nodes are all in the region, for example
rainfall infiltrating the ground surface.

```toml
well = [{ region = { cylinder = { a = [0.0, 0.0, -20.0], b = [0.0, 0.0, -10.0], radius = 0.1 } }, rate = -0.002 }]
recharge = [{ region = { z = [0.0, 0.0] }, value = 1.0e-8 }]
```

#### Unsaturated flow

A material with a `retention` curve holds water above the water table by
suction: its unsaturated nodes have negative pore pressures, and
their saturation follows the van Genuchten curve S = Sᵣ + (1 − Sᵣ) Sₑ with
Sₑ = (1 + (α ψ)ⁿ)^−(1 − 1/n) at suction ψ (the negative pore pressure; α in
1/Pa, the value per meter of head divided by ρw g). The relative
permeability is Mualem's, kᵣ = √Sₑ (1 − (1 − Sₑ^(1/m))^m)² with m = 1 − 1/n.
A node between materials takes the curve of the first of them (in the
order of the model file). Suction acts on the skeleton times the
saturation (Bishop's effective stress with χ = S), and the water adds its
weight in proportion to the saturation. `water_table` sets the hydrostatic
suction above the table on nodes with a curve, and `pore_pressure`
with a negative value sets the saturation of the curve.

Transient flow keeps the water balance of each node (the water per
unit pore volume, S (1 + p / Kw), changes by the inflow, solved for p), at
the time step of saturated pores; the curve stops at the effective
saturation where its storage falls below half that of saturated pores,
which bounds the suction. Steady flow moves each node's pressure by
its net inflow over its conductance with the relative permeability.

```toml
[[material]]
name = "silt"
model = "mohr-coulomb"
density = 1600.0
young = 5.0e7
poisson = 0.3
cohesion = 5.0e3
friction = 28.0
porosity = 0.4
hydraulic_conductivity = 1.0e-6
retention = { alpha = 1.0e-4, n = 1.8, residual = 0.1 }   # alpha 0.98 per m of head
```

```toml
# Seepage through a dam: reservoir 8 m deep at x = 0, tailwater 2 m at x = 10
water_table = 8.0
pore_pressure = [
  { region = { x = [0.0, 0.0], z = [0.0, 8.0] }, value = [78480.0, -9810.0], fix = true },
  { region = { x = [10.0, 10.0], z = [0.0, 2.0] }, value = [19620.0, -9810.0], fix = true },
]
seepage = [{ region = { x = [10.0, 10.0], z = [2.0, 10.0] } }]
flow = {}
solve = { steps = 0 }
```

### Undrained loading and consolidation

With `undrained = true` a stage's `solve` lets no water move: the water
expelled by the skeleton's volume change raises the pore pressures by its
volume over the storage of the pores (pore volume / bulk modulus of the
water), so the cells respond with the undrained bulk modulus K + Kw / n (in
saturated pores: set them with `water_table` or `pore_pressure`; in
unsaturated pores the saturation changes instead).
`consolidation = { time = ... }` couples flow and deformation over that
time: steps of transient flow, each followed by undrained mechanical steps
until the ratio falls to `ratio` (default 1e-4, at most `max_steps`,
default 10 000, per flow step). A typical sequence loads a saturated
layer undrained, then lets it consolidate:

```toml
[[stage]]
name = "load"
pressure = [{ region = { z = [10.0, 10.0] }, value = 1.0e5 }]
undrained = true

[[stage]]
name = "consolidate"
consolidation = { time = 86400.0 }
solve = { steps = 0 }
```

The flow step is limited by the storage of the water alone, so stiff water
makes consolidation slow: the steps grow with the water's bulk modulus. A
bulk modulus lowered to about 10 to 20 times the constrained modulus of the
soil (`[water] bulk`) keeps the pore pressure response nearly undrained
(Skempton's B above 0.9) at a fraction of the steps. Histories of models
with pore water also record the pore pressure at the history points and
the time.

### Dynamic analysis

A stage with `dynamic = { time = ... }` follows the motion in real time
instead of solving to equilibrium: node masses from the densities
(with the pore water's weight, as for gravity), and a time step of 0.9
times the largest stable one (or `time_step`, which must not exceed it).
Velocities start from rest (after a static stage; one dynamic stage after
another continues its motion, and a static stage after a dynamic one
starts at rest again); the stresses and loads of the stages before carry
over, and pore pressures stay as they are unless the stage is
undrained. Every material needs a `density`.

- Damping: `rayleigh = { fraction = 0.05, frequency = 2.5 }` gives that
  critical damping fraction at that frequency (Hz) from mass- and
  stiffness-proportional damping; the stiffness part lowers the stable time
  step. `local_damping` (default 0) applies local damping instead.
- Absorbing boundaries (`absorbing`): dashpots of normal and shear impedance
  ρ Cp and ρ Cs on the boundary faces in the region absorb waves. Their
  nodes are free during the stage and hold the reactions they had, so a
  model in equilibrium stays at rest. An input `velocity` (scaled by a
  `motion`) enters through them as the stress 2 ρ C × velocity: the
  incoming wave of a base that also lets waves out. `dof` (default
  `"xyz"`) limits the components the boundary frees and absorbs; its
  nodes keep their fixities of the others, as the rollers of a column's
  base under a vertical wave (`dof = "z"`). Where faces of different
  directions meet (edges and corners), each face adds its own dashpots.
- Free field (`free_field`): the sides in the regions behave as if the
  ground went on beyond them. A one-dimensional free-field column of the
  same layers is stepped along with the grid (on every rank alike), and the
  sides' nodes receive its stresses on their faces and dashpots on
  their velocity relative to it, so waves leaving the model pass out while
  the column's own motion reaches the sides undisturbed. The column's
  levels are the elevations of the sides' nodes (merged where they
  lie closer than the time step allows), each of its cells takes the
  elastic properties and density of the side cell nearest its middle (with
  the water's stiffness when undrained), and its base follows the model's
  base (the same absorbing input or prescribed velocity). The column is linear
  elastic with the stage's damping and starts at rest: it carries the
  changes of the stage, while the sides' nodes hold the reactions
  they had, as on absorbing boundaries. Nodes at the column's base keep
  the base's condition; `dof` (default `"xyz"`) limits the components the
  free field frees and drives, as for absorbing boundaries. It suits sides of
  horizontal layers under vertically traveling waves.
- Pore water: with `undrained = true` the pore pressures follow the
  volume change of every step, as in undrained loading (see above), so
  compression waves travel at the undrained speed
  √((K + 4G/3 + Kw / n) / ρ) and raise the pore pressures. The time step
  accounts for the stiffness of the water, and absorbing boundaries take the
  undrained impedance at saturated nodes. Water takes no tension
  without a retention curve: where a wave lowers the pore pressure below
  zero the pores desaturate instead (start from a positive pore pressure
  where that matters). A lower `[water] bulk` gives larger time steps.
- Time functions: `[[motion]]` tables scale prescribed velocities (`fix`
  with `motion`), absorbing-boundary inputs and pressures (`pressure` with
  `motion`; such pressures act in dynamic stages only, as do prescribed
  velocities with a motion). Their time counts from the start of the
  stage.

```toml
[[motion]]
name = "pulse"
points = [[0.0, 0.0], [0.025, 1.0], [0.05, 0.0]]   # [time, value], 0 outside
# or: sine = { frequency = 2.0, cycles = 3.0 }

[[stage]]
name = "earthquake"
absorbing = [{ region = { z = [0.0, 0.0] }, velocity = [0.1, 0.0, 0.0], motion = "pulse" }]
dynamic = { time = 5.0, rayleigh = { fraction = 0.05, frequency = 2.0 } }
```

Histories of models with dynamic stages also record the velocities of the
history points and the time.

### Interfaces

An `[[interface]]` is a contact surface along interior faces of the mesh:
the faces between cells of two groups (`between = ["a", "b"]`), the faces
whose nodes all lie in a `region` (by position: `x`, `y`, `z`,
`cylinder`, `sphere`), or the faces that meet both. The nodes on
these faces are separated into one copy per side, so the sides can slide
and open, and each pair of copies is joined by springs:

- normal stress kn × closure (compression positive) and shear stress
  ks × shear displacement, counted from when the interface becomes active
  (it starts without stress, so stresses set with `initial_stress` reach
  it only once the model is solved);
- Coulomb slip at |τ| = c + tan φ (σn − u), with u the pore pressure of
  the copies when the model has pore water; slip opens a dilating
  interface by tan ψ × the slip, which raises the normal stress where the
  sides are confined;
- tension up to the tensile strength; beyond it the interface opens,
  carries nothing and loses its tensile strength, and it carries
  compression again once it closes.

```toml
[[interface]]
name = "base"
between = ["footing", "soil"]   # and/or region = { z = [0.0, 0.0] }
normal_stiffness = 1.0e9        # stress per unit relative displacement (Pa/m)
shear_stiffness = 1.0e9
friction = 25.0                 # degrees (default 0)
cohesion = 0.0                  # Pa (default 0)
dilation = 0.0                  # degrees (default 0)
tension = 0.0                   # Pa (default 0)
```

Where an interface ends inside the mesh, or meets another interface, the
nodes are separated only between cells that the interfaces part.
The stiffnesses should be high enough that the interface adds little
deformation, but each order of magnitude above the cells' stiffness slows
convergence; ten times the largest (K + 4G/3) / Δz of the cells next to
the interface (Δz: their smallest width normal to it) is a common choice.
An interface carries no load while the cells on either side are empty, and
the faces of a side whose other side is empty are boundary faces (pressure
acts on them). Fixities and other node regions select the copies of
both sides by position; select one side by its cell group (`region = {
group = "footing" }`). Pore water does not flow across an interface.

Results add the point arrays `interface_normal_stress`,
`interface_shear_stress`, `interface_slip` and `interface_state` (1
slipping now, 2 open now, 4 slipped and 8 opened in the past) at the
copies, and `run.json` the number of active, slipping and open pairs of
each interface after every stage. Each stage also writes the interface
faces with these values and the displacements (`NN_stage_interfaces.vtu`,
or `.pvtu` with one piece per rank; `interfaces_file` in `run.json`), for
viewing the interfaces inside the model.

#### Large sliding and separate grids

With `sliding = "large"` (default `"small"`: the fixed pairs above) an
interface is a contact that follows the sliding: the nodes of the
first group's faces (contact points) meet the faces of the second group
(targets) wherever the sides have moved, so a side can slide past many
cells, off the end of the other (its contact points are then free) and
onto other faces. Every step each contact point finds the nearest target
face that faces it (within half the width of a target face). Its normal
stress is kn times the penetration (the gap along the target's normal,
opening positive), and its shear stress follows the sliding increments as
above, with the same Coulomb slip, dilation and tensile strength. The
contact point takes the force (the stresses times its share of the area of
its faces) and the corners of the target face the opposite, by their
weights at the nearest point, so the sides need not match.

The contact surfaces are the faces of the two groups' non-empty cells on
the boundary of the grid, or of their side of the interface, whose
nodes all lie in the `region`; without a `region`, the faces between the
groups. So one interface handles the sides of a mesh that it separates and
grids that share no nodes (a Gmsh mesh of separate volumes, where the
`region` gives the faces that may touch). Only surfaces in contact when the
interface becomes active have a tensile strength (`tension`); surfaces
apart then carry compression only.

```toml
[[interface]]
name = "fault"
between = ["hanging", "foot"]   # contact points on the first group's faces
region = { z = [-1.0, 1.0] }     # faces that may touch (default: those between the groups)
sliding = "large"
normal_stiffness = 1.0e10
shear_stiffness = 1.0e10
friction = 30.0
```

Make the two groups part the grid along the whole surface where the sides
may slide (put the empty cells beside a sliding block into its group): where
cells of other groups join the sides around the end of the faces between
the groups, the nodes there stay joined, as for small sliding, and
pin the sides together. Every rank holds the contact nodes of the
whole model and computes the contacts alike from their velocities,
gathered every step (as for the structures), so results do not depend on
the number of ranks; the work grows with the number of contact
nodes, so keep the `region` close to the surfaces that may touch. The
contact points carry the interface arrays of the results, `run.json`
counts them instead of pairs, and the interface faces file holds the
contact faces of both sides (cell array `side`: 1 first group, 2 second; 0
with small sliding).

### Structural elements

A `[[structure]]` is a set of elements along polylines (each segment
between consecutive points split into `segments` elements) or on surfaces
(see below); the lines or surfaces of one structure share coincident
nodes. Its nodes have three translations and three rotations (geogrids:
translations only). Each node is linked to the non-empty cell it lies in
(the one with the lowest index on shared faces) and moves with the point
of that cell as follows:

| type | element | link to the cell |
|------|---------|------------------|
| `cable` | bar: axial force only, elastic up to `yield_tension` and `yield_compression` | rigid normal to the cable; along it the grout springs of `coupling` (rigid without) |
| `beam` | three-dimensional Euler-Bernoulli beam: axial force, shear forces, bending moments, torsion; elastic up to `plastic_moment` in bending | rigid translations, free rotations |
| `pile` | beam | springs along the axis and normal to it from `coupling` (rigid where none) |
| `shell` | flat triangles: membrane (constant strain) and thin-plate bending (discrete Kirchhoff triangle) | rigid translations, free rotations |
| `liner` | shell | springs along the normal and in the plane from `coupling` (rigid where none) |
| `geogrid` | membrane only (no bending) | rigid along the normal; in the plane the shear springs of `coupling` (rigid without) |

```toml
[[structure]]
name = "bolts"
type = "cable"
lines = [[[20.0, 0.25, 23.0], [20.0, 0.25, 27.0]], [[17.0, 0.25, 20.0], [13.0, 0.25, 20.0]]]
segments = 8
young = 2.0e11                  # Pa
area = 4.9e-4                   # m2
yield_tension = 2.0e5           # N (default: no yield)
coupling = { shear_stiffness = 1.0e8, shear_cohesion = 2.0e5, shear_friction = 30.0, perimeter = 0.08 }

[[structure]]
name = "strut"
type = "beam"                   # or "pile" (with coupling, normal_* for the springs normal to it)
lines = [[[0.0, 0.0, 9.0], [12.0, 0.0, 9.0]]]
segments = 12
young = 2.0e11
area = 1.0e-2
inertia = [2.0e-5, 2.0e-5]      # second moments of area about the local y and z axes (m4)
polar = 4.0e-5                  # polar moment of area (m4)
orientation = [0.0, 0.0, 1.0]   # local y axis (default: global z, or x for vertical elements)
density = 7850.0                # kg/m3 (weight under gravity; masses in dynamic stages)
plastic_moment = 1.2e5          # N m (default: elastic)

[[stage]]
name = "support"
install = ["bolts", "strut"]
solve = { ratio = 1.0e-5 }
```

The coupling springs act per unit length of the structure: stiffness
(force per unit length per unit relative displacement), and strength
`cohesion` + σ′ tan(`friction`) × `perimeter`, where σ′ is the effective
confining stress of the cell normal to the element. Element forces and
springs are incremental: a structure installed in a deformed model starts
without load. Nodes outside the non-empty cells (in an excavation, or above
the ground) are free; `structure_fix` and `structure_load` give them (and
others) supports and loads. A fixed translation no longer follows the cell.

With `plastic_moment` Mp, beams and piles are elastic-perfectly plastic in
bending: the bending moment at each element end (the magnitude of its
components about the local y and z axes) stays within Mp, and the
element's shear forces balance its end moments. Where the moment reaches
Mp the element turns freely at that end, a plastic hinge at the node;
enough hinges make a mechanism, and the solve does not converge. Elements
at their plastic moment count as yielding in `yield_state` and `run.json`.

Shells, liners and geogrids lie on `surfaces`, triangles and
quadrilaterals given by their corners (each side split into `segments`: a
quadrilateral into `segments` × `segments` cells of two triangles, a
triangle into `segments`² triangles), and on `cylinders` (axis from `a` to
`b`, `segments` elements along it and `around` around it, default 24).
With `young`, `poisson` and `thickness` t the membrane stiffness is
E t / (1 − ν²) and the bending stiffness E t³ / (12 (1 − ν²)) (thin
shells: no transverse shear deformation), and `density` gives the mass
ρ t per unit area. The normal of a surface follows the order of its
corners (counterclockwise seen from the side it points to) and points
outward on cylinders; a small stiffness ties each node's rotation about
the normal to the in-plane rotation of its triangles. Loads from
`structure_load` are forces per node: a pressure p on a surface is p
times each node's share of the area (a third of each of its triangles).

```toml
[[structure]]
name = "lining"
type = "liner"                  # or "shell" (without coupling), "geogrid" (shear springs only)
cylinders = [{ a = [0.0, 0.0, 0.0], b = [0.0, 10.0, 0.0], radius = 3.0, around = 32 }]
surfaces = []                   # [[[x, y, z], [x, y, z], [x, y, z], [x, y, z]], ...]
segments = 10                   # elements along the axis, or per side of a polygon
young = 3.0e10                  # Pa
poisson = 0.2
thickness = 0.3                 # m
density = 2500.0                # kg/m3
coupling = { normal_stiffness = 1.0e9, normal_cohesion = 1.0e5, shear_stiffness = 1.0e9, shear_cohesion = 5.0e4, shear_friction = 30.0 }
```

On surfaces the coupling springs act per unit area: stiffness in Pa/m
(stress per unit relative displacement) and strengths in Pa, for both
faces of the sheet together (no `perimeter`). A liner's normal springs
carry compression without limit and tension up to `normal_cohesion` (the
liner separating from the cell it is linked to); its shear springs carry
`shear_cohesion` + the normal springs' compression × tan(`shear_friction`).
A geogrid's shear springs carry `shear_cohesion` + σ′n tan(`shear_friction`),
where σ′n is the effective stress of its cell normal to the geogrid
(compression positive).

Every rank holds all structures and computes them alike, so results do
not depend on the number of ranks; the cells' motion at the links is
gathered from the ranks that hold them every step. Results of each stage
add a file `NN_stage_structures.vtu` (lines and triangles, for ParaView)
with the `axial_force` (tension positive), `shear_force` (local y and z),
`torsion`, `moment_y` and `moment_z` (at the two ends of each element)
and `yield_state` of the line elements; the `membrane_force` (N/m,
tension positive) and `bending_moment` (N m/m, the integral of σ ζ
through the thickness with ζ along the normal: positive moments stretch
the side the normal points to) of the triangles, as `xx`, `yy` and `xy`
in the surface axes (z the normal, x along the first side of the polygon,
from its first corner to its second, or along the cylinder's axis); and
the `displacement`, `rotation`, `coupling_shear_force`,
`coupling_normal_force` (per unit length; on surfaces the magnitude of the
shear stress and the normal stress, compression positive) and
`coupling_state` (1 slipping now, 2 slipped in the past) of the nodes.
`run.json` adds the range of axial forces (principal membrane forces on
surfaces), the largest moment and the slipping nodes and yielding
elements of each structure.

### Heat

Materials conduct heat with `conductivity` (W/(m K)) and store it with
`specific_heat` (J/(kg K)) times `density`; `expansion` is the linear
thermal expansion coefficient (1/K). A stage with `thermal` conducts heat
before its `solve`: for `time` seconds at the largest stable time step
(transient), or without `time` until the heat ratio (net over gross heat
flow at the nodes) falls to `ratio` (steady state). The `solve` then
brings the mechanics to equilibrium with the new temperatures: each cell
strains by `expansion` times the change of its temperature (the mean of its
nodes) since its stresses last saw it, so a held cell carries
−3 K α ΔT.

```toml
[[material]]
name = "granite"
model = "mohr-coulomb"
density = 2650.0
young = 5.0e10
poisson = 0.25
cohesion = 2.0e7
friction = 45.0
conductivity = 3.0                   # W/(m K)
specific_heat = 850.0                # J/(kg K)
expansion = 8.0e-6                   # 1/K

[[stage]]
name = "initial"
assign = [{ material = "granite" }]
temperature = [{ value = [15.0, -0.03] }, { region = { z = [-500.0, -500.0] }, value = 30.0, fix = true }]
solve = { ratio = 1.0e-5 }

[[stage]]
name = "heating"
heat_source = [{ region = { group = "canister" }, power = 500.0 }]   # W/m3
convection = [{ region = { z = [0.0, 0.0] }, coefficient = 10.0, temperature = 12.0 }]
thermal = { time = 3.15e7 }          # one year
solve = { ratio = 1.0e-5 }
```

Temperatures set with `temperature` strain nothing: the cells take them as
their own. Heat fluxes, convection and sources stay until changed. Results
add the `temperature` of the nodes, histories `pN_temperature`, and
`run.json` the steps, time and time step of the conduction. A long heating
can be split over several stages, each bringing the mechanics to
equilibrium. Heat does not act on interfaces or structural elements.

In a stage with `undrained = true`, heating also pressurizes the pore
water (thermal pressurization). Per kelvin, the water in the pores expands
by n βw and the grains by (1 − n) 3α per unit volume, with βw the
volumetric expansion coefficient of the water and α the material's
`expansion`:

```toml
[water]
expansion = 2.0e-4                   # 1/K, volumetric (default 0)
```

The conduction raises the pore pressures of saturated nodes by Kw / n
times that volume, Kw (βw + 3α (1 − n) / n) ΔT, as if the skeleton were
held (unsaturated nodes change their saturation instead, and held
pore pressures stay). The `solve` then lets the skeleton expand by α ΔT,
which relieves the pressure undrained: a sample free to expand under a
constant total stress keeps Kw (βw − 3α) ΔT / (1 + Kw / (n K)). In a
drained stage the pore pressures stay as set.

### Large strain

`large_strain = true` in a stage turns large strain on from that stage
until a later stage sets it to `false`. The nodes then carry their
coordinates along (x += v Δt at every step), the cells' strain increments
and forces come from the moving grid, and the stress of each tetrahedron
turns with its spin before the constitutive update (Jaumann rate). Every
50 steps the solver also updates the node masses (from the stiffness
of the deformed cells and of their stresses), the pressures on faces (they
follow the faces as they turn and stretch), the normals and areas of the
interfaces, and the flow data of undrained and consolidation steps. The
weights keep the cell volumes of the mesh: mass is conserved. Results show
the moved grid: the points of the `.vtu` files are its coordinates, and the
deformed shape in the user interface exaggerates the displacements around
them.

Stage changes (regions, and the elevations of water tables, pressures and
initial stresses) refer to the mesh's coordinates, those of the model
file. A region therefore keeps selecting the same cells, nodes and
faces however the grid moves, and a restart repeats the changes exactly.
Structures are defined at mesh coordinates too and linked to the points of
the cells there; a structure installed after the grid has moved starts
where those points are now. Structure nodes carry their coordinates along
and the element axes turn with them (the end forces, kept in the element
axes, turn too); element lengths and stiffnesses stay those of the mesh.

```toml
[[stage]]
name = "excavate"
large_strain = true
assign = [{ material = "none", region = { group = "tunnel" } }]
solve = { ratio = 1.0e-5 }
```

The stress rate is hypoelastic: an elastic bar stretched in large strain
carries E ln(L/L₀) (logarithmic strain), and an elastic material loses
stability at stresses near twice its shear modulus, far above those of
ground. Interface springs join the same pairs of node copies
throughout, so sliding along an interface should stay small next to the
cells. In dynamic stages the time step and the absorbing boundaries and
pressures that follow a motion keep the geometry of the stage start (give a
smaller `time_step` when cells will be compressed strongly). Weak planes of
weak-plane materials keep their orientation. The factor of safety
needs small strain.

### Factor of safety

A stage with `factor_of_safety = {}` finds the factor of safety by strength
reduction. Each trial divides the cohesion, the tangent of the friction
angle and the tensile strength of the Mohr-Coulomb materials and of the
interfaces by a factor F (the dilation angle is limited to the reduced
friction angle) and solves
from the state at the start of the stage, with displacements set to zero.
F starts at 1 and is doubled or halved until one trial reaches equilibrium
and one does not; the interval is then halved until it is small enough.

```toml
[[stage]]
name = "safety"
factor_of_safety = { tolerance = 0.005 }   # all keys optional
```

| key | meaning |
|-----|---------|
| `ratio` | a trial is in equilibrium when the ratio falls to this value (default 1e-5) |
| `tolerance` | stop when (F without equilibrium − F with equilibrium) / F with equilibrium is at most this (default 0.005) |
| `response_steps` | steps per block of a trial; default: the steps an elastic solution of the model needs from zero stress |
| `materials` | the materials whose strength is reduced (default: all Mohr-Coulomb materials) |
| `interfaces` | the interfaces whose strength is reduced (default: all; `[]` for none) |

A trial also ends without equilibrium when the mean logarithm of the ratio
over a block of response steps is not below that of the block before, or
after 10 blocks. The factor of safety is the largest F tried that reached
equilibrium; `run.json` lists it with every trial. The stage's result file
shows the failure: the state of the smallest F without equilibrium, with
the displacements and plastic cells of the failure mechanism. Later stages
continue from the state before the strength reduction. Prescribed
velocities are not allowed in the model (it could not reach equilibrium).

Regions select cells (by centroid) or nodes; all given conditions must
hold: `x`, `y`, `z` intervals `[min, max]`; `group` (cell group);
`set` (node set from the mesh file); `cylinder = { a, b, radius }`;
`sphere = { center, radius }`.

The convergence measure is the average unbalanced-force ratio: the sum of
unbalanced-force magnitudes over all nodes divided by the sum of the
magnitudes of all forces acting on them. Velocity-loaded models run for a
fixed number of steps; the velocity is small enough for a quasi-static
response when halving it no longer changes the recorded force history.

### Scripts

A `[script]` section gives a script in [Rhai](https://rhai.rs), a small
scripting language with a syntax close to Rust and JavaScript, as a file
(relative to the model file) or as its source:

```toml
[history]
interval = 50

[script]
history = ["top_stress"]             # functions recorded as history columns
source = '''
let gain = 0.5;
let checks = 0;

fn top_stress() { stress(#{ z: [3.0, 4.0] })[2] }

fn on_stage(name) {
  if name == "servo" { checks = 0; }
}

// Move the top at a velocity that brings the stress of the top cells to
// 100 kPa (constrained modulus 1.2e8 Pa, height 4 m, 50 steps per check).
fn on_check() {
  if stage() != "servo" { return; }
  checks += 1;
  let e = -1.0e5 - top_stress();
  if abs(e) < 1.0 { stop(); return; }
  fix(#{ z: [4.0, 4.0] }, "z", [0.0, 0.0, gain * e * 4.0 / (50.0 * 1.2e8)]);
}
'''
# or: file = "servo.rhai"
```

The top level of the script runs once, when the run starts, and sets its
variables; the functions can read and change them. The solver calls
`on_stage(name)` before the mechanical steps of each stage (after its
stage entries, flow and heat conduction) and `on_check()` after each
convergence check of `solve` and of dynamic stages (every
`check_interval` steps, or every history interval when that is shorter),
if the script defines them. Each function in `history`
(without parameters) gives a history column of that name; the history
records before the `on_check` of the same step.

| function | result |
|----------|--------|
| `step()`, `stage()`, `time()`, `ratio()` | step number, name of the running stage, time (of transient flow, consolidation, dynamic stages and transient heat conduction), and the unbalanced-force ratio of the last check |
| `displacement(x, y, z)`, `velocity(x, y, z)`, `position(x, y, z)` | `[x, y, z]` of the node nearest to the point, in the mesh's coordinates |
| `temperature(x, y, z)`, `pore_pressure(x, y, z)` | the value there |
| `force(region)` | `[fx, fy, fz]`: sum of the forces on the nodes in the region (at fixed nodes, the reactions) |
| `stress(region)` | `[xx, yy, zz, xy, yz, zx]`: mean stress of the non-empty cells in the region |
| `fix(region, dof)`, `fix(region, dof, [vx, vy, vz])` | fix components (prescribed velocity per step, or per second in dynamic stages; it replaces a motion there) |
| `free(region, dof)` | release components |
| `pressure(region, value)` | normal pressure on the boundary faces whose nodes are all in the region |
| `stop()` | end the running solve: the stage counts as solved (the run reports it as ended by the script) |
| `print(text)` | write a line to the output of the run |

Regions are maps with the keys of the model file's regions, such as
`#{ z: [0.0, 0.0] }` or `#{ group: "tunnel" }`, and refer to the mesh's
coordinates. Changes by the script last like those of stage entries. A
script's changes in the `on_stage` of a factor-of-safety stage apply to all
its trials, and `on_check` is not called during the trials. Every rank runs
the script alike, so queries return values of the whole model and results
do not depend on the number of ranks. Checkpoints keep the script's
changes and its variables (numbers, strings, booleans, and arrays and maps
of them; others restart with the values the top level gives them), so a
restart continues as the run would have. Scripts cannot read or write
files or start programs. `vistrum check` compiles the script and lists the
functions the solver will call.

## Examples

| file | content |
|------|---------|
| `examples/column.toml` | elastic column under gravity (exact solution in the file) |
| `examples/footing.toml` | strip footing on undrained clay, load-settlement curve |
| `examples/tunnel.toml` | staged tunnel excavation in Mohr-Coulomb rock |
| `examples/slope/` | slope on a Gmsh mesh (`slope.geo` and generated `slope.msh`) and its factor of safety |
| `examples/slurm.sh` | cluster job with one rank per GPU |

## Verification

`cargo test --release` checks:

- **Elastic column under gravity:** cell stresses and top settlement against
  the exact solution, on CPU and GPU (within 0.1%; the CLI run gives 8.1752 mm
  against 8.175 mm exact).
- **Mohr-Coulomb compression:** unconfined and confined samples level off
  at the exact strength −(Nφ·p + 2c√Nφ), within 1%.
- **Return mapping:** stresses land on the yield surface.
- **Strip footing:** under uniform pressure, the model reaches equilibrium
  at 90% of the Prandtl load (2 + π)c and keeps settling at 115%.
- **CPU and GPU:** with `--exact`, identical results bit for bit through
  elastic loading, yield and plastic flow.
- **Restart:** a run continued from a checkpoint matches an uninterrupted
  run bit for bit.
- **Every cell shape:** hexahedra, tetrahedra, wedges and pyramids match
  the elastic column; irregular (distorted) cells of every shape carry a
  uniform stress exactly (patch test).
- **Pressure** on surfaces, **histories** (settlement, base reaction equal
  to the weight), **free** and **reset_displacement**, regions (sphere,
  cylinder, sets, groups), tension cutoff and the dilation angle of the
  plastic flow.
- **Factor of safety:** a sample under fixed confining and axial pressure
  fails at the factor where the reduced Mohr-Coulomb strength equals the
  load; strength reduction brackets it within 0.5%, searching up (F > 1)
  and down (F < 1).
- **Strain softening:** the triaxial sample with cohesion softening from
  100 to 20 kPa over 0.2% plastic shear strain peaks at 644.9 kPa (exact
  646.4) and levels off at 369.5 kPa (exact 369.3); on the GPU with
  `--exact` the run equals the CPU bit for bit (the kernels compute sines
  with a series of correctly rounded operations).
- **Hoek-Brown:** the triaxial sample reaches the envelope in every cell,
  unconfined and confined (−616.3 to −615.7 kPa against −615.7 kPa exact
  at 100 kPa confinement); constants from GSI; CPU and GPU bit for bit.
- **Weak plane:** the triaxial sample with a weak plane whose normal
  is 60° from the axis slips at the strength of a single plane of weakness
  (σ₁ − σ₃ = (cⱼ + σ₃ tan φⱼ) / (cos θ (sin θ − tan φⱼ cos θ))), unconfined and
  confined (cell stresses −353.9 to −349.1 kPa against −352.6 kPa exact),
  sliding in the dip direction; CPU and GPU bit for bit.
- **Modified Cam-clay:** isotropic compression of a normally consolidated
  cube from 100 to 367 kPa follows the normal consolidation line (v within
  2·10⁻⁶ of vλ − λ ln(p / p₁), pc = p), and unloading follows the swelling
  line through pc (within 7·10⁻⁶). In a drained triaxial test at 100 kPa
  cell pressure, q at 40% axial strain is 185 475.6 Pa against 185 475.2 Pa
  from an independent integration of the model along the stress path
  (critical state at 200 kPa is approached asymptotically), with the state
  on the yield surface and the swelling line; CPU and GPU bit for bit.
- **Drucker-Prager:** the triaxial sample at 100 kPa confinement reaches the
  strength of each cone, (a − p)/√3 − qφ (a + 2p)/3 = kφ, within 10⁻⁸: the
  compression cone at −646.410 kPa, Mohr-Coulomb's Nφ p + 2c √Nφ, the
  extension cone at −427.846 kPa, and a cone given by qφ and kφ.
- **Mohr-Coulomb cap:** slow isotropic compression to 0.75% volumetric strain
  ends on the hardened cap (cell pressures within 0.03% of the cap pressure
  1 MPa + 2·10⁸ Pa × εᵥᵖ, elastic plus plastic volumetric strain within
  2·10⁻⁵ of the imposed one, no shear yield); in shear it is Mohr-Coulomb.
- **Byrne:** cyclic simple shear of a column of three cells at 100 kPa (21
  reversals at a shear strain amplitude of 10⁻⁴, in dynamic stages): held at
  constant volume, the compaction is that of Byrne's formula half cycle by
  half cycle within 10⁻⁹ (εvd = 4.153·10⁻⁴ for C1 = 1) and the mean
  effective stress falls by K εvd (27.7 kPa); undrained under a constant
  vertical stress (C1 from Dr = 35%), the compaction is within 0.1% of the
  formula and the pore pressure within 10⁻⁵ of (Kw / n) K εvd / (M + Kw /
  n), 28.4 kPa; the same on 3 ranks and on the GPU (`--exact`), bit for bit.
- **Creep:** a cube under constant uniaxial stress follows the exact Burgers
  curve σ/E + σt/(3η_M) + σ(1 − e^(−G_K t/η_K))/(3G_K) within 0.03% from a
  tenth of the Kelvin retardation time to three of them, and the power law
  σ/E + A σⁿ t within 0.05% (fixed creep time step) and 0.005% (adapting
  step, 3909 steps instead of 10 000); with Mohr-Coulomb yield both reach
  the triaxial strength. A model of layers of these four models with
  gravity and a load, solved and then creeping with an adapting step, gives
  identical results on 1 and 3 ranks, after a restart during the creep stage
  and on the GPU (`--exact`).
- **Pore water:** a 10 m column with a water table at mid-cell carries the
  dry weight above and the saturated weight below (total vertical stresses
  within 0.3 Pa of the exact values, hydrostatic pore pressures, and
  effective horizontal stresses ν/(1 − ν) of the vertical); a triaxial
  sample with pore pressure fails at σ₁ = Nφ (σ₃ − u) + 2c √Nφ + u (within
  0.03%); a hydrostatic face pressure has the resultant ρw g H²/2; CPU and
  GPU bit for bit on a slope with a sloping water table.
- **Groundwater flow:** steady upward flow through two layers (hydraulic
  conductivities 1·10⁻⁶ and 4·10⁻⁶ m/s) loses head in proportion to their
  resistance (pore pressures within 5·10⁻⁹ of the base pressure of the
  exact values, discharge 8.0000002·10⁻⁷ against 8·10⁻⁷ m³/s); transient pressure diffusion in a
  column drained at the top matches the series solution within 0.01% of
  the applied pressure; unconfined flow through a rectangular dam with a
  seepage face conserves the water and has 0.59% less than the exact
  discharge K (h₁² − h₂²) / (2L) with 0.25 m cells (1.2% with 0.5 m cells);
  results equal on 1 and 3 ranks and on CPU and GPU, bit for bit.
- **Wells and recharge:** water injected at the base of a column drained at
  the top, and recharge onto the top of a column drained at the base, give
  the linear Darcy pore pressures within 10⁻⁶ and leave the column at the
  rate they enter (within 10⁻⁶); equal on 1 and 3 ranks and on the GPU.
- **Unsaturated flow:** a silt column (van Genuchten α = 10⁻⁴ /Pa, n = 1.8,
  Sᵣ = 0.1) draining from a water table at its top to one held 4 m above
  its base reaches the hydrostatic suction profile (pore pressures within
  0.004 Pa, saturations within 6·10⁻⁸ of the curve's), and its total
  vertical stresses carry the weight of the soil and its water within
  0.04%. Steady infiltration of 2·10⁻⁷ m/s onto a column with the water table at
  its base follows the steady Richards equation, integrated independently,
  with the error of upstream weighting halving with the cell size (5.6% and
  2.9% of the far pressure at 0.25 and 0.125 m cells). Transient drainage
  with partial recharge is equal on 1 and 3 ranks and on the GPU.
- **Undrained loading and consolidation:** isotropic undrained loading
  raises the pore pressure by Skempton's B = M / (K + M) (83 333.333 Pa
  against 83 333.333 Pa exact); a 10 m column loaded undrained and then
  consolidating matches Terzaghi's solution at a time factor of 0.2 (pore
  pressures within 0.13% of the initial excess pore pressure, settlement
  within 0.06%); results equal on 1 and 3 ranks and on CPU and GPU, bit
  for bit.
- **Dynamic analysis:** a shear pulse entering a 10 m column through a
  absorbing base doubles at the free surface (0.019859 against 0.02 m/s, at
  H / Cs plus half the pulse) and leaves through the base (afterwards below
  0.4% of the peak); free vibration after a base pulse has the column's
  period 4H / Cs (0.4005 s) and, with 5% Rayleigh damping, the logarithmic
  decrement 2πξ / √(1 − ξ²) within 1%; a column in equilibrium under
  gravity stays at rest on an absorbing base, and a pressure pulse sends a
  compression wave of particle velocity p / (ρ Cp) (within 0.33%); CPU and
  GPU, and 1 and 3 ranks, bit for bit. Undrained, a pressure pulse in a
  saturated column travels at the undrained speed (arrival within one
  time step) with particle velocity p / (ρ Cp) (within 3 × 10⁻⁴) and pore
  pressure p (Kw / n) / (K + 4G/3 + Kw / n) (within 5 × 10⁻⁴), and leaves
  through an absorbing base with rollers (afterwards below 6 × 10⁻⁴ of the
  peak); CPU and GPU, and 1 and 3 ranks, bit for bit. A layered site under
  gravity (a 10 m wide plane-strain slice) with free-field sides, shaken
  through an absorbing base by a shear and compression pulse, moves as the
  one-dimensional columns of the same layers at the middle and at the
  sides (within 1.4 × 10⁻⁶ of the peaks), where rollers instead hold the
  sides still; CPU and GPU, and 1 and 3 ranks, bit for bit.
- **Interfaces:** two blocks under a normal pressure of 100 kPa close the
  interface by σ / kn (settlement exact within 10⁻⁸); a sideways motion of
  the top block gives the shear force ks × displacement and then slides at
  c + σ tan φ (within 10⁻⁹); a dilating interface lifts the block by tan ψ ×
  slip (within 10⁻⁶); a bonded interface holds tension up to its tensile
  strength, breaks, carries compression again after closing and no
  tension after reopening; the sliding strength follows the effective
  normal stress with pore pressure; removing one side makes the faces of
  the other a free surface that takes pressure; the same results on
  hexahedra, tetrahedra, wedges and pyramids; a block on a plane inclined
  by 20° with φ = 30° has a factor of safety bracketed by 1.5859 and
  1.5879 (exact tan φ / tan β = 1.5863); a model with two crossing
  interfaces gives the same results on 1, 2, 3 and 5 ranks, and the
  two-block model the same on CPU and GPU and after a restart, bit for
  bit. With large sliding, a block pressed by 100 kPa onto a base carries
  the pressure (within 10⁻⁶) and, pushed by 2.5 m (beyond its own length
  of 2 m), slides with every contact point at σn tan φ (within 10⁻⁹); a
  block of a separate grid (a Gmsh mesh without shared nodes, half a
  cell along) falls onto the base and rests on it with its weight (within
  10⁻⁶) and gaps of −σn / kn; both give the same results on 1 and 3 ranks
  and on CPU and GPU, and the sliding block after a restart, bit for bit.
- **Structural elements:** a cantilever beam under a tip load deflects by
  P L³ / (3 E I) (within 10⁻⁸) with the moment P (L − x); a fully grouted
  cable in rock stretched by 10⁻⁵ carries the axial forces of the exact
  solution of the discrete bar with springs (within 10⁻⁵ of EA ε) and of the
  continuous shear-lag solution EA ε (1 − cosh λs / cosh λL/2) in the
  middle (within 10⁻⁴); a cable pulled out of rock holds the grout
  cohesion times the bonded length (within 10⁻⁶) or its yield force; a
  strut between two walls closing by δ carries EA δ / L; a laterally
  loaded long pile on normal springs converges to Hetényi's beam on an
  elastic foundation (head deflection 0.73% and 0.18% below 2 H β / k
  with 80 and 160 elements); a suddenly loaded cantilever swings to twice
  its static deflection at its first-mode period (within 1.5%); a propped
  cantilever with a load at its middle forms a plastic hinge at the clamp
  (moment Mp within 10⁻⁴), carries P L / 4 − Mp / 2 at the load (within
  10⁻⁶) and collapses above 6 Mp / L; the grouted cable gives the same
  results on 1 and 3 ranks and on CPU and GPU, and the strut after a
  restart, bit for bit. A shell triangle moves rigidly without forces and
  takes constant strains and curvatures exactly; a cylinder pulled along
  its axis carries the force over its circumference along the axis and
  stretches by N L / (E t) (within 10⁻⁶); a simply supported square
  plate under a uniform load deflects by the Navier series (within 0.24%
  with 16 × 16 cells) with its moment (within 0.21% at the centroid next to
  the center); a liner pressed onto rock settles by p / kn and dragged
  shifts by τ / ks (within 10⁻⁶), slides above cohesion + p tan φ and comes
  off above its tensile strength; a geogrid pulled out of confined soil
  slides with every spring at cohesion + σ′n tan φ (within 10⁻⁹, with the
  stress in its plane three times σ′n) and holds the force its springs
  carry (within 10⁻⁵); the liner gives the same results on 1 and 3 ranks,
  and the geogrid on 1 and 3 ranks and on CPU and GPU, bit for bit.
- **Large strain:** an elastic layer sheared to γ = 1 has the stresses of the
  Jaumann rate, sxy = G sin γ and sxx = −syy = G (1 − cos γ) (within
  10⁻³ G), and a cable at 45° in it the force EA (λ − 1) of its stretched
  material line (λ = 1.581; within 2 × 10⁻³); a bar stretched to 1.25 times
  its length carries E ln 1.25 (within 1.2 × 10⁻⁵) and narrows to
  1.25^−ν (within 10⁻⁶); a footing on clay with an interface and a bolt,
  loaded in large strain after a small-strain gravity stage, gives the same
  results on 1, 2 and 3 ranks, on CPU and GPU, and after a restart, bit for
  bit.
- **Heat:** a 10 m bar whose end is held at 100° follows 100 erfc(x / 2√(κt))
  (largest error 0.014° with 0.1 m cells); steady conduction through two
  layers to a convective face, and from an applied heat flux, has the exact
  piecewise linear temperatures (within 10⁻⁶); a uniform heat source warms
  an insulated block by q t / (ρ c), which then carries −3 K α ΔT when held
  and expands by α ΔT without stress when free (within 10⁻⁹); heated rock
  under gravity with convection gives the same results on 1, 2 and 3 ranks,
  on CPU and GPU, and after a restart, bit for bit. Heated undrained by
  10 K, a saturated cube has the pore pressure Kw (βw + 3α (1 − n) / n) ΔT
  when held (exact) and Kw (βw − 3α) ΔT / (1 + Kw / (n K)) when free to
  expand under a constant confining pressure (within 1.1 × 10⁻⁸), and
  keeps its pore pressures when drained; a column heated in its lower part
  gives the same temperatures, pore pressures and displacements on 1 and 3
  ranks and on CPU and GPU, bit for bit.
- **Scripts:** history columns from script queries give the base reaction,
  settlement and stress of the elastic column (within 10⁻³); pressures and
  fixities set by a script give the same results as the stage entries, bit
  for bit, also in the trials of a factor of safety (within 1% of the exact
  value); a servo brings a confined column to 100 kPa and ends the solve
  (stress within 1 Pa, settlement within 10⁻⁴ of σ H / M); a script fix
  replaces a base motion in a dynamic stage; the servo gives the same
  results on 1 and 3 ranks, on CPU and GPU, and after restarts between and
  within stages, bit for bit.
- **Initial stresses:** a two-layer column under gravity, initialized from
  the weight of the ground above with K0, is in equilibrium at the first
  check (displacements below 1 nm) with unchanged stresses.
- **Stability** of very flat cells (aspect ratio 40).
- **Ranks:** results on 2, 3, 5 and 8 ranks (and from partition files)
  equal one rank bit for bit, with excavation, pressure and plasticity.
- **Command line and interface:** exit codes, stopping by signal and by
  stop file and resuming, and the web API (files, checks, runs, results,
  surfaces, stopping, refusal of paths outside the project and of requests
  addressed to other host names, also on all addresses with
  `--localhost-only`; the next free port when the port is in use); edits of model files that keep their
  comments and layout (values, new sections and stages, arrays growing to
  one element per line, removal and reordering, refusal of bad edits), and
  previews of unsaved models with regions (counts of selected cells and
  nodes, hidden empty cells, errors as messages). The builder was also
  checked in a headless browser (Chromium): editing a material and a stage,
  showing regions and fixities, starting a new model, saving and running it,
  and showing structures and interfaces with their results. Interface and
  structure files of a two-rank run carry the column's weight across the
  interface (within 2%) and compression in a cable.
- **MCP server:** over standard input and output and over HTTP, both
  protocol generations, request metadata headers and their validation,
  refused origins, cancellation, every tool on a run of the elastic column
  (settlement and base stress within 1% of the exact solution), and
  graceful shutdown. It was also checked with the official MCP TypeScript
  SDK client (1.32.3) on both transports.
- **Drawn meshes:** a quarter of a thick-walled cylinder (radii 1 and 10)
  drawn as blocks with circular sides and graded cells, under external
  pressure in plane strain, closes its bore by the Lamé solution within
  3.3% with 8 × 8 cells per block and 0.48% with 16 × 16; blocks share the
  nodes of common sides, sides split differently are refused,
  unused points are left out, blocks drawn either way round give cells of
  positive volume, and circular sides put their nodes on the circle
  with cells growing by the ratio. The sketch was checked in a headless
  browser (Chromium): adding, dragging and deleting points, zooming,
  drawing a block, fixing its cells after the reported mismatch of a
  shared side, the 3D preview of the new mesh, and switching the mesh type.
- **Cell decompositions** and **mesh partitioning** (balance, shared node
  lists, box parts equal to the split mesh).

MPI runs with 3, 4 and 8 ranks, on CPUs and GPUs (`--exact`), equal one
rank bit for bit.

The slope of `examples/slope/` (10 m high at 45°, c = 10 kPa, φ = 30°) has
a factor of safety of 1.222 by Bishop's simplified method (circular slip
surfaces). Strength reduction gives 1.281 with the example's 1 m cells and
1.227 with 0.5 m cells.

## Design

```
kernels/physics.h   cell and node physics, shared by CPU and GPU
kernels/gpu.cu      GPU entry points (compiled at run time with NVRTC)
kernels/cpu.cpp     CPU entry points (compiled with the crate)
src/solver.rs       stages, step loop, convergence, histories, checkpoints
src/script.rs       model scripts (Rhai)
src/partition.rs    mesh parts, ghost cells, and the assembly at shared nodes
src/sketch.rs       meshes drawn as a cross-section of blocks and extruded
src/contact.rs      contacts of interfaces with large sliding
src/structure.rs    structural elements (lines and surfaces)
src/comm.rs         serial and MPI communication
src/server.rs       web interface API
src/edit.rs         edits of model files that keep their layout (model builder)
src/mcp.rs          Model Context Protocol server (standard input and output, HTTP)
src/vtu.rs          result file reader: surfaces for the 3D view, statistics
ui/                 web interface (React, three.js, CodeMirror, uPlot)
desktop/            native desktop window (Tauri)
```

Every step, one GPU thread per cell computes strain increments, stresses and
corner forces; a second kernel adds the corner forces at each node in a
fixed order (no atomic operations, so results do not change between runs);
a third updates velocities and displacements. Arithmetic is in double
precision.

Double-precision speed differs strongly between GPUs: data-center GPUs are
much faster at it than workstation and consumer GPUs.

## Not yet included

Drawn meshes are extrusions of a cross-section; other three-dimensional
geometry comes from the box generator or from Gmsh.
