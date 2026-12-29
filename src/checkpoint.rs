//! Checkpoint files: the mechanical state of each rank, so a run can be
//! continued after a stage or after an interrupted job.
//!
//! A checkpoint is a set of files `<stem>.r<rank>.chk`, one per rank.
//! Stage assignments and boundary conditions are not stored; they are
//! rebuilt from the model file on restart (and the script's changes from
//! its record).

use crate::device::{State, ZV_STRIDE};
use crate::partition::Part;
use anyhow::{Context, Result, ensure};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

/// Format 2 adds the zone history variables to format 1, format 3 the pore
/// pressure and saturation of the grid points, the flow time, and whether
/// the stage stopped in its fluid flow, format 4 the interface state,
/// format 5 the state of the structural elements, format 6 the grid-point
/// coordinates (they move in large strain), format 7 the temperatures of
/// the grid points and zones, format 8 the record of the model's script
/// (JSON: its changes and variables), format 9 the time at the start of the
/// stage and the creep time step, with 10 zone history variables instead of
/// 4, format 10 the state of the large-sliding contacts.
const MAGIC: &[u8; 8] = b"VSTRCH10";
const MAGIC_9: &[u8; 8] = b"VSTRCHK9";
const MAGIC_8: &[u8; 8] = b"VSTRCHK8";
const MAGIC_7: &[u8; 8] = b"VSTRCHK7";
const MAGIC_6: &[u8; 8] = b"VSTRCHK6";
const MAGIC_5: &[u8; 8] = b"VSTRCHK5";
const MAGIC_4: &[u8; 8] = b"VSTRCHK4";
const MAGIC_3: &[u8; 8] = b"VSTRCHK3";
const MAGIC_2: &[u8; 8] = b"VSTRCHK2";
const MAGIC_1: &[u8; 8] = b"VSTRCHK1";

pub struct Checkpoint {
    pub stage: usize,
    pub stage_steps: usize,
    pub complete: bool,
    pub step: usize,
    pub state: State,
    /// Time so far (transient flow, consolidation, dynamics, creep), the
    /// time at the start of the stage and the creep time step.
    pub time: f64,
    pub stage_time: f64,
    pub creep_step: f64,
    /// The stage stopped during its fluid flow (`stage_steps` counts flow
    /// steps).
    pub in_flow: bool,
    /// The script's record (empty: none).
    pub script: String,
}

pub fn rank_file(stem: &Path, rank: usize) -> PathBuf {
    let s = stem.to_string_lossy();
    let base = match s.rfind(".r") {
        Some(i) if s.ends_with(".chk") => s[..i].to_string(),
        _ => s.to_string(),
    };
    PathBuf::from(format!("{base}.r{rank:04}.chk"))
}

fn put(w: &mut impl Write, v: u64) -> std::io::Result<()> {
    w.write_all(&v.to_le_bytes())
}

#[allow(clippy::too_many_arguments)]
pub fn save(
    stem: &Path,
    sub: &Part,
    ranks: usize,
    stage: usize,
    stage_steps: usize,
    complete: bool,
    step: usize,
    clock: [f64; 3],
    in_flow: bool,
    st: &State,
    script: &str,
) -> Result<()> {
    let [time, stage_time, creep_step] = clock;
    let path = rank_file(stem, sub.rank);
    let tmp = path.with_extension("chk.tmp");
    {
        let mut w = std::io::BufWriter::new(
            std::fs::File::create(&tmp).with_context(|| format!("creating {}", tmp.display()))?,
        );
        w.write_all(MAGIC)?;
        for v in [
            ranks as u64,
            sub.rank as u64,
            sub.node_count() as u64,
            sub.zone_count() as u64,
            stage as u64,
            stage_steps as u64,
            complete as u64,
            step as u64,
            time.to_bits(),
            in_flow as u64,
            stage_time.to_bits(),
            creep_step.to_bits(),
        ] {
            put(&mut w, v)?;
        }
        for arr in [&st.vel, &st.disp, &st.zsig] {
            for x in arr.iter() {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        for x in &st.zstate {
            w.write_all(&x.to_le_bytes())?;
        }
        for arr in [&st.zvar, &st.pp, &st.sat, &st.ivar] {
            for x in arr.iter() {
                w.write_all(&x.to_le_bytes())?;
            }
        }
        put(&mut w, st.sel.len() as u64)?;
        for x in st.sel.iter().chain(&st.pos).chain(&st.temp).chain(&st.ztemp) {
            w.write_all(&x.to_le_bytes())?;
        }
        put(&mut w, script.len() as u64)?;
        w.write_all(script.as_bytes())?;
        put(&mut w, st.cvar.len() as u64)?;
        for x in &st.cvar {
            w.write_all(&x.to_le_bytes())?;
        }
        w.flush()?;
    }
    // Rename so an interrupted write never replaces a good checkpoint.
    std::fs::rename(&tmp, &path)?;
    Ok(())
}

pub fn load(stem: &Path, sub: &Part, ranks: usize) -> Result<Checkpoint> {
    let path = rank_file(stem, sub.rank);
    let mut r = std::io::BufReader::new(
        std::fs::File::open(&path)
            .with_context(|| format!("opening checkpoint {}", path.display()))?,
    );
    let mut magic = [0u8; 8];
    r.read_exact(&mut magic)?;
    ensure!(
        [MAGIC, MAGIC_9, MAGIC_8, MAGIC_7, MAGIC_6, MAGIC_5, MAGIC_4, MAGIC_3, MAGIC_2, MAGIC_1].contains(&&magic),
        "{} is not a VISTRUM checkpoint",
        path.display()
    );
    let mut get = || -> Result<u64> {
        let mut b = [0u8; 8];
        r.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    };
    // Format 10 is format 9 with the contacts' state at the end.
    let v9 = [MAGIC, MAGIC_9].contains(&&magic);
    let fields = if v9 {
        12
    } else if [MAGIC_8, MAGIC_7, MAGIC_6, MAGIC_5, MAGIC_4, MAGIC_3].contains(&&magic) {
        10
    } else {
        8
    };
    let h: Vec<u64> = (0..fields).map(|_| get()).collect::<Result<_>>()?;
    ensure!(
        h[0] as usize == ranks,
        "checkpoint was written by {} ranks; this run has {ranks}",
        h[0]
    );
    ensure!(
        h[2] as usize == sub.node_count() && h[3] as usize == sub.zone_count(),
        "checkpoint does not match this mesh"
    );
    let mut st = State::zeros(sub);
    let mut buf = [0u8; 8];
    for arr in [&mut st.vel, &mut st.disp, &mut st.zsig] {
        for x in arr.iter_mut() {
            r.read_exact(&mut buf)?;
            *x = f64::from_le_bytes(buf);
        }
    }
    let mut b4 = [0u8; 4];
    for x in st.zstate.iter_mut() {
        r.read_exact(&mut b4)?;
        *x = i32::from_le_bytes(b4);
    }
    // Older formats lack the later arrays: they start at zero (and the
    // coordinates at those of the mesh).
    // Formats before 9 hold 4 zone history variables per zone.
    if !v9 && &magic != MAGIC_1 {
        for z in 0..sub.zone_count() {
            for x in &mut st.zvar[z * ZV_STRIDE..z * ZV_STRIDE + 4] {
                r.read_exact(&mut buf)?;
                *x = f64::from_le_bytes(buf);
            }
        }
    }
    let arrays = if v9 {
        vec![&mut st.zvar, &mut st.pp, &mut st.sat, &mut st.ivar]
    } else if [MAGIC_8, MAGIC_7, MAGIC_6, MAGIC_5, MAGIC_4].contains(&&magic) {
        vec![&mut st.pp, &mut st.sat, &mut st.ivar]
    } else if &magic == MAGIC_3 {
        vec![&mut st.pp, &mut st.sat]
    } else {
        vec![]
    };
    for arr in arrays {
        for x in arr.iter_mut() {
            r.read_exact(&mut buf)?;
            *x = f64::from_le_bytes(buf);
        }
    }
    if v9 || [MAGIC_8, MAGIC_7, MAGIC_6, MAGIC_5].contains(&&magic) {
        r.read_exact(&mut buf)?;
        let n = u64::from_le_bytes(buf) as usize;
        st.sel = (0..n)
            .map(|_| {
                r.read_exact(&mut buf)?;
                Ok(f64::from_le_bytes(buf))
            })
            .collect::<Result<_>>()?;
    }
    let later: Vec<&mut Vec<f64>> = if v9 || [MAGIC_8, MAGIC_7].contains(&&magic) {
        vec![&mut st.pos, &mut st.temp, &mut st.ztemp]
    } else if &magic == MAGIC_6 {
        vec![&mut st.pos]
    } else {
        vec![]
    };
    for arr in later {
        for x in arr.iter_mut() {
            r.read_exact(&mut buf)?;
            *x = f64::from_le_bytes(buf);
        }
    }
    let mut script = String::new();
    if v9 || &magic == MAGIC_8 {
        r.read_exact(&mut buf)?;
        let mut b = vec![0u8; u64::from_le_bytes(buf) as usize];
        r.read_exact(&mut b)?;
        script = String::from_utf8(b).context("the script's record")?;
    }
    if &magic == MAGIC {
        r.read_exact(&mut buf)?;
        let n = u64::from_le_bytes(buf) as usize;
        st.cvar = (0..n)
            .map(|_| {
                r.read_exact(&mut buf)?;
                Ok(f64::from_le_bytes(buf))
            })
            .collect::<Result<_>>()?;
    }
    Ok(Checkpoint {
        stage: h[4] as usize,
        stage_steps: h[5] as usize,
        complete: h[6] != 0,
        step: h[7] as usize,
        state: st,
        time: h.get(8).map_or(0.0, |&b| f64::from_bits(b)),
        in_flow: h.get(9).is_some_and(|&v| v != 0),
        stage_time: h.get(10).map_or(0.0, |&b| f64::from_bits(b)),
        creep_step: h.get(11).map_or(0.0, |&b| f64::from_bits(b)),
        script,
    })
}
