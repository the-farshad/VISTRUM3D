//! Model scripts in Rhai: functions the solver calls during a run, with
//! queries of the model's state and actions on its loads and boundary
//! conditions.
//!
//! The solver calls `on_stage(name)` before the mechanical steps of each
//! stage and `on_check()` after each convergence check of static and
//! dynamic solves, when the script defines them, and the script's history
//! functions (without parameters) at each history record. Every rank runs
//! the script alike: queries return values of the whole model, and actions
//! act on all ranks. Scripts cannot read or write files or start programs.
//! Checkpoints keep the script's variables (numbers, strings, booleans and
//! arrays and maps of them) and its changes, so a restart continues alike.

use crate::model::{Region, ScriptSpec};
use crate::solver::{ScriptAction, Simulation};
use anyhow::{Context, Result};
use rhai::{Array, Dynamic, Engine, EvalAltResult, Map, Scope, AST};
use std::cell::Cell;
use std::path::Path;

pub struct Script {
    engine: Engine,
    ast: AST,
    scope: Scope<'static>,
    pub history: Vec<String>,
    on_stage: bool,
    on_check: bool,
}

thread_local! {
    /// The simulation whose script runs on this thread (during a call only).
    static HOST: Cell<*mut ()> = const { Cell::new(std::ptr::null_mut()) };
}

type Res<T> = std::result::Result<T, Box<EvalAltResult>>;

/// Run `f` on the simulation of the running script.
fn with_sim<T>(f: impl FnOnce(&mut Simulation<'static>) -> Result<T>) -> Res<T> {
    let p = HOST.with(|h| h.get());
    if p.is_null() {
        return Err("the model can only be used while the solver runs the script".into());
    }
    // Safety: `Script::call` sets the pointer to the simulation that calls
    // the script, which does not use itself until the call returns; the
    // lifetime is that of the call.
    let sim = unsafe { &mut *(p as *mut Simulation<'static>) };
    f(sim).map_err(|e| format!("{e:#}").into())
}

/// A region given to a script function, as JSON (checked).
fn region_json(m: Map) -> Res<serde_json::Value> {
    let v = serde_json::to_value(Dynamic::from_map(m)).map_err(|e| format!("region: {e}"))?;
    serde_json::from_value::<Region>(v.clone()).map_err(|e| format!("region: {e}"))?;
    Ok(v)
}

fn region(m: Map) -> Res<Region> {
    serde_json::from_value(region_json(m)?).map_err(|e| format!("region: {e}").into())
}

fn floats(v: &[f64]) -> Array {
    v.iter().map(|&x| Dynamic::from_float(x)).collect()
}

/// A number (floating point or integer).
fn number(x: &Dynamic) -> Res<f64> {
    x.as_float().or_else(|_| x.as_int().map(|i| i as f64)).map_err(|t| format!("expected a number, not {t}").into())
}

fn vector(a: Array) -> Res<[f64; 3]> {
    let v: Vec<f64> = a.iter().map(number).collect::<Res<_>>()?;
    v.try_into().map_err(|_| "expected three numbers".into())
}

impl Script {
    /// Compile the script of a model (`print` goes to standard output when
    /// `echo`).
    pub fn new(spec: &ScriptSpec, base_dir: &Path, echo: bool) -> Result<Script> {
        let text = spec.text(base_dir)?;
        let mut engine = Engine::new();
        engine.set_module_resolver(rhai::module_resolvers::DummyModuleResolver::new());
        engine.set_max_operations(1_000_000_000);
        engine.on_print(move |s| {
            if echo {
                println!("script: {s}");
            }
        });
        engine.on_debug(move |s, _, pos| {
            if echo {
                println!("script ({pos}): {s}");
            }
        });
        register(&mut engine);
        let ast = engine.compile(&text).map_err(|e| anyhow::anyhow!("script: {e}"))?;
        let has = |name: &str, params: usize| ast.iter_functions().any(|f| f.name == name && f.params.len() == params);
        for h in &spec.history {
            anyhow::ensure!(has(h, 0), "script: no history function {h}() (without parameters)");
        }
        let (on_stage, on_check) = (has("on_stage", 1), has("on_check", 0));
        let mut s = Script {
            engine,
            ast,
            scope: Scope::new(),
            history: spec.history.clone(),
            on_stage,
            on_check,
        };
        // The script's top level: its global variables.
        s.engine.run_ast_with_scope(&mut s.scope, &s.ast).map_err(|e| anyhow::anyhow!("script: {e}"))?;
        Ok(s)
    }

    /// The variables of the script's top level that can be stored.
    pub fn variables(&self) -> serde_json::Map<String, serde_json::Value> {
        let mut out = serde_json::Map::new();
        for (name, constant, v) in self.scope.iter_raw() {
            if constant {
                continue;
            }
            // Only values that come back as they are (not functions or
            // values of the solver).
            if let Ok(j) = serde_json::to_value(v)
                && rhai::serde::to_dynamic(&j).is_ok_and(|d| d.type_name() == v.type_name())
            {
                out.insert(name.to_string(), j);
            }
        }
        out
    }

    /// Set the script's variables to stored values.
    pub fn set_variables(&mut self, vars: &serde_json::Map<String, serde_json::Value>) {
        for (name, j) in vars {
            if self.scope.is_constant(name) == Some(false)
                && let Ok(d) = rhai::serde::to_dynamic(j)
            {
                self.scope.set_value(name.as_str(), d);
            }
        }
    }

    pub fn has_on_stage(&self) -> bool {
        self.on_stage
    }

    pub fn has_on_check(&self) -> bool {
        self.on_check
    }

    /// Call function `name` of the script for simulation `sim` (which must
    /// not hold the script during the call).
    pub fn call(&mut self, sim: &mut Simulation, name: &str, args: impl rhai::FuncArgs) -> Result<Dynamic> {
        HOST.with(|h| h.set(sim as *mut Simulation as *mut ()));
        let r = self.engine.call_fn::<Dynamic>(&mut self.scope, &self.ast, name, args);
        HOST.with(|h| h.set(std::ptr::null_mut()));
        r.map_err(|e| anyhow::anyhow!("{e}")).with_context(|| format!("script function {name}"))
    }
}

/// The functions scripts can call.
fn register(engine: &mut Engine) {
    engine.register_fn("step", || with_sim(|s| Ok(s.step as i64)));
    engine.register_fn("stage", || with_sim(|s| Ok(s.script_stage())));
    engine.register_fn("time", || with_sim(|s| Ok(s.time)));
    engine.register_fn("ratio", || with_sim(|s| Ok(s.script_ratio())));
    for (name, what) in [
        ("displacement", "displacement"),
        ("velocity", "velocity"),
        ("position", "position"),
    ] {
        engine.register_fn(name, move |x: Dynamic, y: Dynamic, z: Dynamic| {
            let p = [number(&x)?, number(&y)?, number(&z)?];
            with_sim(|s| s.script_point(what, p).map(|v| floats(&v)))
        });
    }
    for (name, what) in [("temperature", "temperature"), ("pore_pressure", "pore_pressure")] {
        engine.register_fn(name, move |x: Dynamic, y: Dynamic, z: Dynamic| {
            let p = [number(&x)?, number(&y)?, number(&z)?];
            with_sim(|s| s.script_point(what, p).map(|v| v[0]))
        });
    }
    engine.register_fn("force", |r: Map| {
        let r = region(r)?;
        with_sim(|s| s.script_force(&r).map(|v| floats(&v)))
    });
    engine.register_fn("stress", |r: Map| {
        let r = region(r)?;
        with_sim(|s| s.script_stress(&r).map(|v| floats(&v)))
    });
    engine.register_fn("fix", |r: Map, dof: &str| {
        let region = region_json(r)?;
        let a = ScriptAction::Fix { region, dof: dof.to_string(), velocity: [0.0; 3] };
        with_sim(|s| s.script_action(a))
    });
    engine.register_fn("fix", |r: Map, dof: &str, v: Array| {
        let (region, velocity) = (region_json(r)?, vector(v)?);
        let a = ScriptAction::Fix { region, dof: dof.to_string(), velocity };
        with_sim(|s| s.script_action(a))
    });
    engine.register_fn("free", |r: Map, dof: &str| {
        let region = region_json(r)?;
        let a = ScriptAction::Free { region, dof: dof.to_string() };
        with_sim(|s| s.script_action(a))
    });
    engine.register_fn("pressure", |r: Map, value: Dynamic| {
        let (region, value) = (region_json(r)?, number(&value)?);
        let a = ScriptAction::Pressure { region, value };
        with_sim(|s| s.script_action(a))
    });
    engine.register_fn("stop", || with_sim(|s| {
        s.script_halt();
        Ok(())
    }));
}
