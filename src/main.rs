use anyhow::Result;
use clap::{Parser, Subcommand};
use std::path::PathBuf;
use std::process::ExitCode;
use vistrum::comm::Comm;
use vistrum::model::{MeshSpec, Model};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use vistrum::solver::{DeviceChoice, Options, Simulation, StageResult};

/// VISTRUM3D: explicit Lagrangian geomechanics solver for GPUs and HPC clusters.
#[derive(Parser)]
#[command(name = "vistrum", version)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Run all stages of a model file.
    Run {
        model: PathBuf,
        /// Compute device.
        #[arg(long, value_enum, default_value = "auto")]
        device: DeviceChoice,
        /// GPU index (default: rank on the node modulo the GPU count).
        #[arg(long)]
        gpu: Option<usize>,
        /// Output directory (default: <model name>_out in the current directory).
        #[arg(long, short)]
        output: Option<PathBuf>,
        /// Also write a checkpoint every N steps.
        #[arg(long)]
        checkpoint_every: Option<usize>,
        /// Continue from a checkpoint (its stem or one of its .chk files).
        #[arg(long)]
        restart: Option<PathBuf>,
        /// GPU arithmetic without fused multiply-add, so results match the
        /// CPU bit for bit (slower).
        #[arg(long)]
        exact: bool,
        /// Print only the final summary.
        #[arg(long, short)]
        quiet: bool,
        /// Print progress as JSON lines (for the user interface and scripts).
        #[arg(long)]
        progress_json: bool,
        /// Ranks started as threads of this process (several GPUs of one
        /// computer without MPI). Under an MPI launcher, leave at 1.
        #[arg(long, default_value_t = 1)]
        ranks: usize,
    },
    /// Read a model and its mesh and print a summary, without solving.
    Check { model: PathBuf },
    /// Write the model as it is after the changes of its stages, without
    /// solving: cell groups, materials, initial stresses, fixities and
    /// pressures, and the cells and nodes of a region. Prints a JSON
    /// summary.
    Preview {
        model: PathBuf,
        /// The stages whose changes are made (0: none, only the mesh and
        /// its groups; default: all).
        #[arg(long)]
        stage: Option<usize>,
        /// A region to show, as JSON (for example '{"z": [0.0, 0.0]}').
        #[arg(long)]
        region: Option<String>,
        /// Read the model from standard input (MODEL is still the file
        /// relative paths start from).
        #[arg(long)]
        stdin: bool,
        /// Result file (.vtu).
        #[arg(long, short)]
        output: PathBuf,
    },
    /// Split a Gmsh mesh into one file per rank, for meshes too large to
    /// read in every rank. Use the result with `[mesh] type = "parts"`.
    Partition {
        /// Gmsh mesh file.
        mesh: PathBuf,
        /// Number of ranks of the runs that will use it.
        #[arg(long)]
        ranks: usize,
        /// Output directory.
        #[arg(long, short)]
        output: PathBuf,
    },
    /// List the GPUs this build can use.
    Devices,
    /// Start the web user interface for the models and results in a directory.
    #[cfg(feature = "server")]
    Serve {
        /// Project directory with model files and results.
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Address to listen on. The default accepts connections from this
        /// computer only; reach a remote server through an SSH tunnel.
        #[arg(long, default_value = "127.0.0.1")]
        host: std::net::IpAddr,
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Accept only requests addressed to localhost or a loopback address,
        /// as on a loopback address, also when listening on another one (in
        /// a container whose port is published on the host's loopback address).
        #[arg(long)]
        localhost_only: bool,
        /// Command prefix for runs with more than one rank, {n} = ranks
        /// (for example "mpirun -np {n}" with an MPI build). Default: ranks
        /// run as threads of one process.
        #[arg(long, default_value = "")]
        launcher: String,
    },
    /// Serve the Model Context Protocol on standard input and output, so AI
    /// assistants and other MCP clients can edit, run and inspect the
    /// models in a directory. (`serve` also offers it over HTTP at /mcp.)
    #[cfg(feature = "server")]
    Mcp {
        /// Project directory with model files and results.
        #[arg(long, default_value = ".")]
        root: PathBuf,
        /// Command prefix for runs with more than one rank, as for `serve`.
        #[arg(long, default_value = "")]
        launcher: String,
    },
}

fn make_comm() -> Box<dyn Comm> {
    #[cfg(feature = "mpi")]
    if let Some(m) = vistrum::comm::Mpi::init() {
        return Box::new(m);
    }
    Box::new(vistrum::comm::Serial)
}

fn run() -> Result<ExitCode> {
    let cli = Cli::parse();
    match cli.cmd {
        Cmd::Run {
            model,
            device,
            gpu,
            output,
            checkpoint_every,
            restart,
            exact,
            quiet,
            progress_json,
            ranks,
        } => {
            let m = Model::load(&model)?;
            let stem = model
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or("model".into());
            let output = output.unwrap_or_else(|| PathBuf::from(format!("{stem}_out")));
            let opts = Options {
                device,
                gpu,
                output: output.clone(),
                checkpoint_every,
                restart,
                exact,
                quiet,
            };
            // SIGINT/SIGTERM (Ctrl-C, scheduler time limits) stop the run at
            // the next check; results and a checkpoint are still written.
            let stop = Arc::new(AtomicBool::new(false));
            let flag = stop.clone();
            ctrlc::set_handler(move || flag.store(true, Ordering::Relaxed))?;
            let run_rank = |comm: &dyn Comm| -> Result<Vec<StageResult>> {
                let mut sim = Simulation::new(m.clone(), comm, opts.clone())?;
                sim.stop = stop.clone();
                if progress_json && comm.rank() == 0 {
                    let mut last = std::time::Instant::now() - std::time::Duration::from_secs(1);
                    sim.on_progress = Some(Box::new(move |p| {
                        if last.elapsed().as_millis() >= 250 {
                            last = std::time::Instant::now();
                            println!(
                                "{}",
                                serde_json::json!({"event": "progress", "stage": p.stage, "name": p.stage_name,
                                    "step": p.step, "stage_step": p.stage_step, "ratio": p.ratio,
                                    "steps_per_second": p.steps_per_second, "factor": p.factor, "flow": p.flow})
                            );
                        }
                    }));
                    sim.on_stage = Some(Box::new(|k, r| {
                        println!(
                            "{}",
                            serde_json::json!({"event": "stage", "stage": k, "name": r.name, "steps": r.steps,
                                "ratio": r.ratio, "converged": r.converged, "stopped": r.stopped, "seconds": r.seconds,
                                "safety": r.safety, "flow": r.flow, "dynamic": r.dynamic,
                                "interfaces": r.interfaces, "structures": r.structures})
                        );
                    }));
                }
                if comm.rank() == 0 && !quiet {
                    println!(
                        "VISTRUM3D {}: {} cells, {} nodes, {} rank(s); rank 0 on {}",
                        env!("CARGO_PKG_VERSION"),
                        sim.part.global_cells,
                        sim.part.global_nodes,
                        comm.size(),
                        sim.device_name()
                    );
                }
                sim.run()
            };
            let comm = make_comm();
            let (rank, results) = if ranks > 1 {
                anyhow::ensure!(
                    comm.size() == 1,
                    "--ranks starts ranks as threads; do not combine it with an MPI launcher"
                );
                let mut all = vistrum::comm::with_threads(ranks, run_rank)?;
                (0, all.swap_remove(0))
            } else {
                (comm.rank(), run_rank(comm.as_ref())?)
            };
            let comm_rank = rank;
            let ok = results.iter().all(|r| r.converged);
            let stopped = results.iter().any(|r| r.stopped);
            if comm_rank == 0 {
                println!("results: {}", output.display());
            }
            Ok(if stopped {
                ExitCode::from(4)
            } else if ok {
                ExitCode::SUCCESS
            } else {
                ExitCode::from(3)
            })
        }
        Cmd::Check { model } => {
            let m = Model::load(&model)?;
            m.check_mesh_spec()?;
            // Rank 0 of a split into parts of about a million cells, so the
            // check needs little memory for any box size.
            let ranks = match &m.mesh {
                MeshSpec::Box { cells, .. } => {
                    (cells.iter().product::<usize>()).div_ceil(1_000_000).max(1)
                }
                MeshSpec::Gmsh { .. } | MeshSpec::Extrusion { .. } => 1,
                MeshSpec::Parts { dir } => {
                    let info: vistrum::partition::PartsInfo = serde_json::from_slice(
                        &std::fs::read(m.base_dir.join(dir).join("parts.json"))?,
                    )?;
                    info.ranks
                }
            };
            let part = vistrum::partition::build(&m, 0, ranks)?;
            let (lo, hi) = part.bounds;
            println!(
                "model: {}",
                if m.title.is_empty() {
                    "(untitled)"
                } else {
                    &m.title
                }
            );
            println!(
                "cells: {}, nodes: {}",
                part.global_cells, part.global_nodes
            );
            println!("bounds: {lo:?} to {hi:?}");
            println!("cell groups: {}", part.group_names.join(", "));
            if !part.node_sets.is_empty() {
                let names: Vec<&str> = part.node_sets.keys().map(String::as_str).collect();
                println!("node sets: {}", names.join(", "));
            }
            println!(
                "materials: {}",
                m.material
                    .iter()
                    .map(|x| x.name.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            );
            if !m.interface.is_empty() {
                let names: Vec<&str> = m.interface.iter().map(|f| f.name.as_str()).collect();
                println!("interfaces: {}", names.join(", "));
            }
            if !m.structure.is_empty() {
                let names: Vec<String> = m.structure.iter().map(|f| format!("{} ({})", f.name, f.kind)).collect();
                println!("structures: {}", names.join(", "));
            }
            if let Some(sc) = &m.script {
                let script = vistrum::script::Script::new(sc, &m.base_dir, false)?;
                let mut hooks: Vec<&str> = Vec::new();
                if script.has_on_stage() {
                    hooks.push("on_stage");
                }
                if script.has_on_check() {
                    hooks.push("on_check");
                }
                let list = |l: &[&str]| if l.is_empty() { "none".to_string() } else { l.join(", ") };
                let history: Vec<&str> = script.history.iter().map(String::as_str).collect();
                println!("script: hooks {}; history {}", list(&hooks), list(&history));
            }
            for (i, s) in m.stage.iter().enumerate() {
                let kind = match (&s.factor_of_safety, &s.flow) {
                    (Some(_), _) => " (factor of safety)",
                    _ if s.dynamic.is_some() => " (dynamic)",
                    _ if s.consolidation.is_some() => " (consolidation)",
                    _ if s.thermal.is_some() => " (heat conduction)",
                    (_, Some(f)) if f.time.is_some() => " (transient flow)",
                    (_, Some(_)) => " (steady flow)",
                    _ => "",
                };
                println!("stage {}: {}{kind}", i + 1, s.name);
            }
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Preview {
            model,
            stage,
            region,
            stdin,
            output,
        } => {
            let m = if stdin {
                let mut text = String::new();
                std::io::Read::read_to_string(&mut std::io::stdin(), &mut text)?;
                let mut m = Model::parse(&text)?;
                m.base_dir = model.parent().map(PathBuf::from).unwrap_or_default();
                m
            } else {
                Model::load(&model)?
            };
            m.check_mesh_spec()?;
            let stages = stage.unwrap_or(m.stage.len());
            anyhow::ensure!(stages <= m.stage.len(), "--stage must be 0 to {}", m.stage.len());
            let names: Vec<String> = m.stage.iter().map(|s| s.name.clone()).collect();
            let materials: Vec<String> =
                std::iter::once("none".to_string()).chain(m.material.iter().map(|x| x.name.clone())).collect();
            let opts = Options {
                device: DeviceChoice::Cpu,
                quiet: true,
                ..Default::default()
            };
            let mut sim = Simulation::new(m, &vistrum::comm::Serial, opts)?;
            let state = sim.preview(stages)?;
            let selected = match region {
                Some(r) => {
                    let r: vistrum::model::Region =
                        serde_json::from_str(&r).map_err(|e| anyhow::anyhow!("--region: {e}"))?;
                    Some(sim.region_masks(&r)?)
                }
                None => None,
            };
            vistrum::output::write_preview(&sim, &state, selected.as_ref(), &output)?;
            let count = |m: &[bool]| m.iter().filter(|&&b| b).count();
            let sets: Vec<&String> = sim.part.node_sets.keys().collect();
            println!(
                "{}",
                serde_json::json!({
                    "stages": names,
                    "stage": stages,
                    "groups": sim.part.group_names,
                    "materials": materials,
                    "sets": sets,
                    "cells": sim.part.cell_count(),
                    "nodes": sim.part.node_count(),
                    "selected_cells": selected.as_ref().map(|s| count(&s.0)),
                    "selected_points": selected.as_ref().map(|s| count(&s.1)),
                })
            );
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Partition {
            mesh,
            ranks,
            output,
        } => {
            anyhow::ensure!(ranks > 0, "--ranks must be positive");
            let m = vistrum::gmsh::read(&mesh)?;
            let sp = vistrum::partition::Splitter::new(&m, ranks);
            std::fs::create_dir_all(&output)?;
            use rayon::prelude::*;
            (0..ranks).into_par_iter().try_for_each(|r| {
                sp.part(r)
                    .save(&output.join(format!("part_{r:05}.bin")))
            })?;
            std::fs::write(
                output.join("parts.json"),
                serde_json::to_vec_pretty(&sp.info())?,
            )?;
            println!(
                "{} cells, {} nodes in {ranks} parts: {}",
                m.cell_count(),
                m.nodes.len(),
                output.display()
            );
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "server")]
        Cmd::Serve {
            root,
            host,
            port,
            localhost_only,
            launcher,
        } => {
            let solver = std::env::current_exe()?;
            let cfg = vistrum::server::ServerConfig {
                root,
                addr: (host, port).into(),
                localhost_only,
                launcher,
                solver,
            };
            tokio::runtime::Runtime::new()?.block_on(vistrum::server::serve(cfg))?;
            Ok(ExitCode::SUCCESS)
        }
        #[cfg(feature = "server")]
        Cmd::Mcp { root, launcher } => {
            vistrum::mcp::serve_stdio(&root, launcher, std::env::current_exe()?)?;
            Ok(ExitCode::SUCCESS)
        }
        Cmd::Devices => {
            #[cfg(feature = "cuda")]
            {
                match vistrum::cuda::device_count() {
                    Ok(n) => {
                        println!("{n} CUDA device(s)");
                        for i in 0..n {
                            match cudarc::driver::CudaContext::new(i) {
                                Ok(c) => println!("  {i}: {}", c.name().unwrap_or_default()),
                                Err(e) => println!("  {i}: unavailable ({e})"),
                            }
                        }
                    }
                    Err(e) => println!("no CUDA: {e:#}"),
                }
            }
            #[cfg(not(feature = "cuda"))]
            println!("this build has no GPU support");
            Ok(ExitCode::SUCCESS)
        }
    }
}

fn main() -> ExitCode {
    match run() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::from(1)
        }
    }
}
