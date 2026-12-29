//! GPU device: the physics of `kernels/physics.h`, compiled at run time with
//! NVRTC for the GPU in use, with all solver arrays resident on the GPU.

use crate::device::{
    Device, DynamicData, FlowData, IV_STRIDE, MAX_TETS, StageData, State, ThermalData, ZF_STRIDE,
    ZV_STRIDE,
};
use crate::partition::Part;
use anyhow::{Context, Result};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaSlice, CudaStream, DeviceRepr, LaunchConfig, PushKernelArg,
    ValidAsZeroBits,
};
use cudarc::nvrtc::{CompileOptions, compile_ptx_with_opts};
use std::sync::Arc;

const SOURCE: &str = concat!(
    include_str!("../kernels/physics.h"),
    "\n",
    include_str!("../kernels/gpu.cu")
);
const BLOCK: u32 = 256;

pub fn device_count() -> Result<usize> {
    // cudarc panics on first use when it cannot load the driver library.
    anyhow::ensure!(
        unsafe { cudarc::driver::sys::is_culib_present() },
        "CUDA driver not found"
    );
    Ok(CudaContext::device_count().context("CUDA driver not available")? as usize)
}

struct Kernels {
    cell_update: CudaFunction,
    node_gather: CudaFunction,
    node_update: CudaFunction,
    pack: CudaFunction,
    combine: CudaFunction,
    reduce_ratio: CudaFunction,
    cell_flow: CudaFunction,
    node_flow: CudaFunction,
    cell_volume: CudaFunction,
    node_dynamic: CudaFunction,
    interface_pair: CudaFunction,
    interface_node: CudaFunction,
    link_gather: CudaFunction,
    link_node: CudaFunction,
    node_pick: CudaFunction,
    cell_stress_norm: CudaFunction,
    cell_heat: CudaFunction,
    node_heat: CudaFunction,
}

/// Structural links on the GPU (see `device::LinkData`).
struct Links {
    nl: i32,
    count: i32,
    lcell: CudaSlice<i32>,
    lw: CudaSlice<f64>,
    lt: CudaSlice<f64>,
    nodes: CudaSlice<i32>,
    off: CudaSlice<i32>,
    ent: CudaSlice<i32>,
    ew: CudaSlice<f64>,
    force: CudaSlice<f64>,
    out: CudaSlice<f64>,
}

/// Contact nodes on the GPU (see `device::ContactData`).
struct Contacts {
    count: i32,
    nodes: CudaSlice<i32>,
    off: CudaSlice<i32>,
    ent: CudaSlice<i32>,
    ew: CudaSlice<f64>,
    force: CudaSlice<f64>,
    out: CudaSlice<f64>,
}

/// Interface springs on the GPU (see `device::InterfaceData`).
struct Interfaces {
    np: i32,
    count: i32,
    pairs: CudaSlice<i32>,
    geom: CudaSlice<f64>,
    prop: CudaSlice<f64>,
    nodes: CudaSlice<i32>,
    off: CudaSlice<i32>,
    ent: CudaSlice<i32>,
    force: CudaSlice<f64>,
}

/// Dynamic stage data on the GPU.
struct Dynamic {
    ra: f64,
    beta: f64,
    qd: CudaSlice<f64>,
    qin: CudaSlice<f64>,
    qmot: CudaSlice<i32>,
    fdyn: CudaSlice<f64>,
    fmot: CudaSlice<i32>,
    vmot: CudaSlice<i32>,
    ffl: CudaSlice<i32>,
    ffw: CudaSlice<f64>,
    ffa: CudaSlice<f64>,
    ffd: CudaSlice<f64>,
    ffo: i32,
}

pub struct CudaDevice {
    name: String,
    stream: Arc<CudaStream>,
    k: Kernels,
    nz: i32,
    nn: i32,
    /// Number of sent cell corners.
    nx: i32,
    /// Assembly at shared nodes (see `partition::Assembly`).
    xcount: i32,
    xu: CudaSlice<i32>,
    xoff: CudaSlice<i32>,
    xsrc: CudaSlice<i64>,
    /// Sent corners and the receive buffer.
    xsend: CudaSlice<i64>,
    xrecv: CudaSlice<f64>,
    ztype: CudaSlice<i32>,
    znodes: CudaSlice<i32>,
    pos: CudaSlice<f64>,
    off: CudaSlice<i64>,
    adj: CudaSlice<i64>,
    owned: CudaSlice<i32>,
    xbuf: CudaSlice<f64>,
    zmat: CudaSlice<i32>,
    mat: CudaSlice<f64>,
    tab: CudaSlice<f64>,
    mass: CudaSlice<f64>,
    fext: CudaSlice<f64>,
    fix: CudaSlice<i32>,
    vfix: CudaSlice<f64>,
    vel: CudaSlice<f64>,
    disp: CudaSlice<f64>,
    zsig: CudaSlice<f64>,
    zstate: CudaSlice<i32>,
    zvar: CudaSlice<f64>,
    pp: CudaSlice<f64>,
    sat: CudaSlice<f64>,
    water: bool,
    /// Large strain and thermal strain (see `StageData`).
    large: bool,
    thermal_strain: bool,
    creep_dt: f64,
    qsrc: Option<CudaSlice<f64>>,
    ret: Option<CudaSlice<f64>>,
    steady_flow: bool,
    tw: Option<CudaSlice<f64>>,
    temp: CudaSlice<f64>,
    ztemp: CudaSlice<f64>,
    /// Heat conduction (see `ThermalData`).
    ta: CudaSlice<f64>,
    qext: CudaSlice<f64>,
    hconv: CudaSlice<f64>,
    tinf: CudaSlice<f64>,
    tfix: CudaSlice<i32>,
    pfix: CudaSlice<i32>,
    fa: CudaSlice<f64>,
    fb: CudaSlice<f64>,
    ua: CudaSlice<f64>,
    ub: CudaSlice<f64>,
    w: [f64; 3],
    /// The corner and node sums hold inflows, not forces.
    fluid: bool,
    dynamic: Option<Dynamic>,
    mval: CudaSlice<f64>,
    iface: Option<Interfaces>,
    links: Option<Links>,
    contacts: Option<Contacts>,
    ivar: CudaSlice<f64>,
    npairs: usize,
    zf: CudaSlice<f64>,
    fsum: CudaSlice<f64>,
    unb: CudaSlice<f64>,
    partial: CudaSlice<f64>,
    dt: f64,
    damping: f64,
}

/// Copy to a new device buffer (at least one element, so empty arrays work).
fn upload<T: DeviceRepr + ValidAsZeroBits + Copy + Default>(
    s: &Arc<CudaStream>,
    v: &[T],
) -> Result<CudaSlice<T>> {
    if v.is_empty() {
        return Ok(s.clone_htod(&[T::default()])?);
    }
    Ok(s.clone_htod(v)?)
}

fn zeros<T: DeviceRepr + ValidAsZeroBits>(s: &Arc<CudaStream>, n: usize) -> Result<CudaSlice<T>> {
    Ok(s.alloc_zeros::<T>(n.max(1))?)
}

fn grid(n: i32) -> LaunchConfig {
    LaunchConfig {
        grid_dim: ((n.max(1) as u32).div_ceil(BLOCK), 1, 1),
        block_dim: (BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

impl CudaDevice {
    /// `exact`: compile without fused multiply-add so every operation rounds
    /// like the CPU build and results match it bit for bit.
    pub fn new(sub: &Part, ordinal: usize, exact: bool) -> Result<CudaDevice> {
        let ctx = CudaContext::new(ordinal).with_context(|| format!("opening GPU {ordinal}"))?;
        let (maj, min) = ctx.compute_capability()?;
        let name = format!("GPU {ordinal}: {} (compute {maj}.{min})", ctx.name()?);
        anyhow::ensure!(
            unsafe { cudarc::nvrtc::sys::is_culib_present() },
            "NVRTC library not found (part of the CUDA toolkit)"
        );
        let opts = CompileOptions {
            options: vec![format!("--gpu-architecture=compute_{maj}{min}")],
            fmad: Some(!exact),
            ..Default::default()
        };
        let ptx = compile_ptx_with_opts(SOURCE, opts)
            .map_err(|e| anyhow::anyhow!("compiling GPU kernels: {e:?}"))?;
        let module = ctx.load_module(ptx)?;
        let k = Kernels {
            cell_update: module.load_function("k_cell_update")?,
            node_gather: module.load_function("k_node_gather")?,
            node_update: module.load_function("k_node_update")?,
            pack: module.load_function("k_pack")?,
            combine: module.load_function("k_combine")?,
            reduce_ratio: module.load_function("k_reduce_ratio")?,
            cell_flow: module.load_function("k_cell_flow")?,
            node_flow: module.load_function("k_node_flow")?,
            cell_volume: module.load_function("k_cell_volume")?,
            node_dynamic: module.load_function("k_node_dynamic")?,
            interface_pair: module.load_function("k_interface_pair")?,
            interface_node: module.load_function("k_interface_node")?,
            link_gather: module.load_function("k_link_gather")?,
            link_node: module.load_function("k_link_node")?,
            node_pick: module.load_function("k_node_pick")?,
            cell_stress_norm: module.load_function("k_cell_stress_norm")?,
            cell_heat: module.load_function("k_cell_heat")?,
            node_heat: module.load_function("k_node_heat")?,
        };
        let s = ctx.default_stream();
        let (nz, nn) = (sub.cell_count(), sub.node_count());
        let plan = sub.assembly();
        let nrecv = *plan.recv_off.last().unwrap();
        let blocks = nn.div_ceil(BLOCK as usize).max(1);
        Ok(CudaDevice {
            name,
            k,
            nz: nz as i32,
            nn: nn as i32,
            nx: plan.send.len() as i32,
            xcount: plan.nodes.len() as i32,
            xu: upload(&s, &plan.nodes)?,
            xoff: upload(&s, &plan.off)?,
            xsrc: upload(&s, &plan.src)?,
            xsend: upload(&s, &plan.send)?,
            xrecv: zeros(&s, 4 * nrecv)?,
            ztype: upload(&s, &sub.ztype)?,
            znodes: upload(&s, &sub.znodes)?,
            pos: upload(&s, &sub.pos)?,
            off: upload(&s, &sub.off)?,
            adj: upload(&s, &sub.adj)?,
            owned: upload(&s, &sub.owned)?,
            xbuf: zeros(&s, 4 * plan.send.len())?,
            zmat: zeros(&s, nz)?,
            mat: zeros(&s, 8)?,
            tab: zeros(&s, 1)?,
            mass: zeros(&s, 3 * nn)?,
            fext: zeros(&s, 3 * nn)?,
            fix: zeros(&s, nn)?,
            vfix: zeros(&s, 3 * nn)?,
            vel: zeros(&s, 3 * nn)?,
            disp: zeros(&s, 3 * nn)?,
            zsig: zeros(&s, MAX_TETS * 6 * nz)?,
            zstate: zeros(&s, nz)?,
            zvar: zeros(&s, ZV_STRIDE * nz)?,
            pp: zeros(&s, nn)?,
            sat: zeros(&s, nn)?,
            water: false,
            large: false,
            thermal_strain: false,
            creep_dt: 0.0,
            qsrc: None,
            ret: None,
            steady_flow: false,
            tw: None,
            temp: zeros(&s, nn)?,
            ztemp: zeros(&s, nz)?,
            ta: zeros(&s, nn)?,
            qext: zeros(&s, nn)?,
            hconv: zeros(&s, nn)?,
            tinf: zeros(&s, nn)?,
            tfix: zeros(&s, nn)?,
            pfix: zeros(&s, nn)?,
            fa: zeros(&s, nn)?,
            fb: zeros(&s, nn)?,
            ua: zeros(&s, nn)?,
            ub: zeros(&s, nn)?,
            w: [0.0; 3],
            fluid: false,
            dynamic: None,
            mval: zeros(&s, 1)?,
            iface: None,
            links: None,
            contacts: None,
            ivar: zeros(&s, IV_STRIDE * sub.ipairs.len())?,
            npairs: sub.ipairs.len(),
            zf: zeros(&s, ZF_STRIDE * nz)?,
            fsum: zeros(&s, 4 * nn)?,
            unb: zeros(&s, nn)?,
            partial: zeros(&s, 2 * blocks)?,
            dt: 1.0,
            damping: 0.8,
            stream: s,
        })
    }

    fn download<T: DeviceRepr + Default + Clone>(
        &self,
        d: &CudaSlice<T>,
        n: usize,
    ) -> Result<Vec<T>> {
        let mut v = self.stream.clone_dtoh(d)?;
        self.stream.synchronize()?;
        v.truncate(n);
        Ok(v)
    }
}

impl Device for CudaDevice {
    fn describe(&self) -> String {
        self.name.clone()
    }

    fn set_stage(&mut self, s: &StageData) -> Result<()> {
        let st = &self.stream;
        self.zmat = upload(st, &s.zmat)?;
        self.mat = upload(st, &s.mat)?;
        self.tab = upload(st, &s.tab)?;
        self.mass = upload(st, &s.mass)?;
        self.fext = upload(st, &s.fext)?;
        self.fix = upload(st, &s.fix)?;
        self.vfix = upload(st, &s.vfix)?;
        self.dt = s.dt;
        self.damping = s.damping;
        self.water = s.water;
        self.large = s.large_strain;
        self.thermal_strain = s.thermal_strain;
        let f = &s.iface;
        self.iface = if f.pair_count() == 0 {
            None
        } else {
            Some(Interfaces {
                np: f.pair_count() as i32,
                count: f.nodes.len() as i32,
                pairs: upload(st, &f.pairs)?,
                geom: upload(st, &f.geom)?,
                prop: upload(st, &f.prop)?,
                nodes: upload(st, &f.nodes)?,
                off: upload(st, &f.off)?,
                ent: upload(st, &f.ent)?,
                force: zeros(st, 3 * f.pair_count())?,
            })
        };
        let l = &s.links;
        self.links = if l.link_count() == 0 {
            None
        } else {
            Some(Links {
                nl: l.link_count() as i32,
                count: l.nodes.len() as i32,
                lcell: upload(st, &l.lcell)?,
                lw: upload(st, &l.lw)?,
                lt: upload(st, &l.lt)?,
                nodes: upload(st, &l.nodes)?,
                off: upload(st, &l.off)?,
                ent: upload(st, &l.ent)?,
                ew: upload(st, &l.ew)?,
                force: zeros(st, 3 * l.link_count())?,
                out: zeros(st, 4 * l.link_count())?,
            })
        };
        let c = &s.contact;
        self.contacts = if c.nodes.is_empty() {
            None
        } else {
            Some(Contacts {
                count: c.nodes.len() as i32,
                nodes: upload(st, &c.nodes)?,
                off: upload(st, &c.off)?,
                ent: upload(st, &c.ent)?,
                ew: upload(st, &c.ew)?,
                force: zeros(st, 3 * c.nodes.len())?,
                out: zeros(st, 4 * c.nodes.len())?,
            })
        };
        Ok(())
    }

    fn set_state(&mut self, s: State) -> Result<()> {
        let st = &self.stream;
        self.pos = upload(st, &s.pos)?;
        self.vel = upload(st, &s.vel)?;
        self.disp = upload(st, &s.disp)?;
        self.zsig = upload(st, &s.zsig)?;
        self.zstate = upload(st, &s.zstate)?;
        self.zvar = upload(st, &s.zvar)?;
        self.pp = upload(st, &s.pp)?;
        self.sat = upload(st, &s.sat)?;
        self.ivar = upload(st, &s.ivar)?;
        self.temp = upload(st, &s.temp)?;
        self.ztemp = upload(st, &s.ztemp)?;
        Ok(())
    }

    fn get_state(&mut self) -> Result<State> {
        let (nn, nz) = (self.nn as usize, self.nz as usize);
        Ok(State {
            vel: self.download(&self.vel, 3 * nn)?,
            disp: self.download(&self.disp, 3 * nn)?,
            zsig: self.download(&self.zsig, MAX_TETS * 6 * nz)?,
            zstate: self.download(&self.zstate, nz)?,
            zvar: self.download(&self.zvar, ZV_STRIDE * nz)?,
            pp: self.download(&self.pp, nn)?,
            sat: self.download(&self.sat, nn)?,
            ivar: self.download(&self.ivar, IV_STRIDE * self.npairs)?,
            sel: Vec::new(),
            cvar: Vec::new(),
            pos: self.download(&self.pos, 3 * nn)?,
            temp: self.download(&self.temp, nn)?,
            ztemp: self.download(&self.ztemp, nz)?,
        })
    }

    fn get_displacement(&mut self) -> Result<Vec<f64>> {
        self.download(&self.disp, 3 * self.nn as usize)
    }

    fn get_velocity(&mut self) -> Result<Vec<f64>> {
        self.download(&self.vel, 3 * self.nn as usize)
    }

    fn get_positions(&mut self) -> Result<Vec<f64>> {
        self.download(&self.pos, 3 * self.nn as usize)
    }

    fn stress_norms(&mut self) -> Result<Vec<f64>> {
        let nz = self.nz as usize;
        if nz == 0 {
            return Ok(Vec::new());
        }
        let s = self.stream.clone();
        let mut out = zeros(&s, nz)?;
        let null = 0u64;
        let mut b = s.launch_builder(&self.k.cell_stress_norm);
        b.arg(&self.nz).arg(&self.ztype).arg(&self.znodes).arg(&self.zsig);
        if self.water {
            b.arg(&self.pp);
        } else {
            b.arg(&null);
        }
        b.arg(&mut out);
        unsafe { b.launch(grid(self.nz)) }?;
        self.download(&out, nz)
    }

    fn get_forces(&mut self) -> Result<Vec<f64>> {
        self.download(&self.fsum, 4 * self.nn as usize)
    }

    fn compute_forces(&mut self) -> Result<()> {
        self.fluid = false;
        let s = self.stream.clone();
        if self.nz > 0 {
            let null = 0u64;
            let mut b = s.launch_builder(&self.k.cell_update);
            b.arg(&self.nz)
                .arg(&self.ztype)
                .arg(&self.znodes)
                .arg(&self.zmat)
                .arg(&self.mat)
                .arg(&self.tab)
                .arg(&self.pos)
                .arg(&self.vel);
            if self.water {
                b.arg(&self.pp);
            } else {
                b.arg(&null);
            }
            let beta = self.dynamic.as_ref().map_or(0.0, |d| d.beta);
            b.arg(&beta);
            b.arg(&mut self.zsig)
                .arg(&mut self.zstate)
                .arg(&mut self.zvar)
                .arg(&mut self.zf)
                .arg(&self.dt);
            let large = self.large as i32;
            let dynamic = self.dynamic.is_some() as i32;
            b.arg(&large).arg(&dynamic);
            if self.thermal_strain {
                b.arg(&self.temp).arg(&mut self.ztemp);
            } else {
                b.arg(&null).arg(&null);
            }
            b.arg(&self.creep_dt);
            if self.water {
                b.arg(&self.sat);
            } else {
                b.arg(&null);
            }
            unsafe { b.launch(grid(self.nz)) }?;
        }
        if self.nn > 0 {
            let mut b = s.launch_builder(&self.k.node_gather);
            b.arg(&self.nn)
                .arg(&self.off)
                .arg(&self.adj)
                .arg(&self.zf)
                .arg(&self.fext)
                .arg(&mut self.fsum);
            unsafe { b.launch(grid(self.nn)) }?;
        }
        Ok(())
    }

    fn pack(&mut self, buf: &mut [f64]) -> Result<()> {
        if self.nx == 0 {
            return Ok(());
        }
        let s = self.stream.clone();
        let mut b = s.launch_builder(&self.k.pack);
        b.arg(&self.nx)
            .arg(&self.xsend)
            .arg(&self.zf)
            .arg(&mut self.xbuf);
        unsafe { b.launch(grid(self.nx)) }?;
        let v = self.download(&self.xbuf, 4 * self.nx as usize)?;
        buf.copy_from_slice(&v);
        Ok(())
    }

    fn combine(&mut self, buf: &[f64]) -> Result<()> {
        if self.xcount == 0 {
            return Ok(());
        }
        let s = self.stream.clone();
        s.memcpy_htod(buf, &mut self.xrecv)?;
        let null = 0u64;
        let mut b = s.launch_builder(&self.k.combine);
        b.arg(&self.xcount).arg(&self.xu).arg(&self.xoff).arg(&self.xsrc);
        if self.fluid {
            b.arg(&null);
        } else {
            b.arg(&self.fext);
        }
        b.arg(&self.zf)
            .arg(&self.xrecv)
            .arg(&mut self.fsum);
        unsafe { b.launch(grid(self.xcount)) }?;
        Ok(())
    }

    fn interface_forces(&mut self) -> Result<()> {
        let Some(f) = self.iface.as_mut() else {
            return Ok(());
        };
        let s = self.stream.clone();
        let null = 0u64;
        let mut b = s.launch_builder(&self.k.interface_pair);
        b.arg(&f.np).arg(&f.pairs).arg(&f.geom).arg(&f.prop).arg(&self.vel);
        if self.water {
            b.arg(&self.pp);
        } else {
            b.arg(&null);
        }
        b.arg(&self.dt).arg(&mut self.ivar).arg(&mut f.force);
        unsafe { b.launch(grid(f.np)) }?;
        let mut b = s.launch_builder(&self.k.interface_node);
        b.arg(&f.count)
            .arg(&f.nodes)
            .arg(&f.off)
            .arg(&f.ent)
            .arg(&f.force)
            .arg(&mut self.fsum);
        unsafe { b.launch(grid(f.count)) }?;
        Ok(())
    }

    fn link_forces(&mut self, f: &[f64]) -> Result<()> {
        let Some(l) = self.links.as_mut() else {
            return Ok(());
        };
        let s = self.stream.clone();
        s.memcpy_htod(f, &mut l.force)?;
        if l.count > 0 {
            let mut b = s.launch_builder(&self.k.link_node);
            b.arg(&l.count)
                .arg(&l.nodes)
                .arg(&l.off)
                .arg(&l.ent)
                .arg(&l.ew)
                .arg(&l.force)
                .arg(&mut self.fsum);
            unsafe { b.launch(grid(l.count)) }?;
        }
        Ok(())
    }

    fn contact_gather(&mut self) -> Result<Vec<f64>> {
        let Some(c) = self.contacts.as_mut() else {
            return Ok(Vec::new());
        };
        let s = self.stream.clone();
        let null = 0u64;
        let mut b = s.launch_builder(&self.k.node_pick);
        b.arg(&c.count).arg(&c.nodes).arg(&self.vel);
        if self.water {
            b.arg(&self.pp);
        } else {
            b.arg(&null);
        }
        b.arg(&mut c.out);
        unsafe { b.launch(grid(c.count)) }?;
        let mut v = s.clone_dtoh(&c.out)?;
        s.synchronize()?;
        v.truncate(4 * c.count as usize);
        Ok(v)
    }

    fn contact_forces(&mut self, f: &[f64]) -> Result<()> {
        let Some(c) = self.contacts.as_mut() else {
            return Ok(());
        };
        let s = self.stream.clone();
        s.memcpy_htod(f, &mut c.force)?;
        let mut b = s.launch_builder(&self.k.link_node);
        b.arg(&c.count).arg(&c.nodes).arg(&c.off).arg(&c.ent).arg(&c.ew).arg(&c.force).arg(&mut self.fsum);
        unsafe { b.launch(grid(c.count)) }?;
        Ok(())
    }

    fn link_gather(&mut self) -> Result<Vec<f64>> {
        let Some(l) = self.links.as_mut() else {
            return Ok(Vec::new());
        };
        let s = self.stream.clone();
        let mut b = s.launch_builder(&self.k.link_gather);
        b.arg(&l.nl)
            .arg(&l.lcell)
            .arg(&l.lw)
            .arg(&l.lt)
            .arg(&self.ztype)
            .arg(&self.znodes)
            .arg(&self.vel)
            .arg(&self.zsig)
            .arg(&mut l.out);
        unsafe { b.launch(grid(l.nl)) }?;
        let n = 4 * l.nl as usize;
        let mut v = s.clone_dtoh(&l.out)?;
        s.synchronize()?;
        v.truncate(n);
        Ok(v)
    }

    fn update_nodes(&mut self) -> Result<()> {
        if self.nn == 0 {
            return Ok(());
        }
        let s = self.stream.clone();
        if let Some(d) = &self.dynamic {
            let mut b = s.launch_builder(&self.k.node_dynamic);
            b.arg(&self.nn)
                .arg(&mut self.fsum)
                .arg(&self.vel)
                .arg(&self.mass)
                .arg(&d.ra)
                .arg(&d.qin)
                .arg(&d.qmot)
                .arg(&d.fdyn)
                .arg(&d.fmot)
                .arg(&self.mval)
                .arg(&d.ffl)
                .arg(&d.ffw)
                .arg(&d.ffa)
                .arg(&d.ffd)
                .arg(&d.ffo);
            unsafe { b.launch(grid(self.nn)) }?;
        }
        let null = 0u64;
        let mut b = s.launch_builder(&self.k.node_update);
        b.arg(&self.nn)
            .arg(&mut self.vel)
            .arg(&mut self.disp)
            .arg(&self.fsum)
            .arg(&self.mass)
            .arg(&self.fix)
            .arg(&self.vfix);
        match &self.dynamic {
            Some(d) => b.arg(&d.vmot).arg(&self.mval).arg(&d.qd),
            None => b.arg(&null).arg(&self.mval).arg(&null),
        };
        b.arg(&self.dt)
            .arg(&self.damping)
            .arg(&mut self.unb);
        if self.large {
            b.arg(&mut self.pos);
        } else {
            b.arg(&null);
        }
        unsafe { b.launch(grid(self.nn)) }?;
        Ok(())
    }

    fn ratio_sums(&mut self) -> Result<(f64, f64)> {
        if self.nn == 0 {
            return Ok((0.0, 0.0));
        }
        let s = self.stream.clone();
        let mut b = s.launch_builder(&self.k.reduce_ratio);
        b.arg(&self.nn)
            .arg(&self.unb)
            .arg(&self.fsum)
            .arg(&self.owned)
            .arg(&mut self.partial);
        unsafe { b.launch(grid(self.nn)) }?;
        let blocks = (self.nn as usize).div_ceil(BLOCK as usize);
        let p = self.download(&self.partial, 2 * blocks)?;
        let (mut u, mut a) = (0.0, 0.0);
        for i in 0..blocks {
            u += p[2 * i];
            a += p[2 * i + 1];
        }
        Ok((u, a))
    }

    fn set_flow(&mut self, f: &FlowData) -> Result<()> {
        let st = &self.stream;
        self.pfix = upload(st, &f.pfix)?;
        self.fa = upload(st, &f.fa)?;
        self.fb = upload(st, &f.fb)?;
        self.ua = upload(st, &f.ua)?;
        self.ub = upload(st, &f.ub)?;
        self.qsrc = if f.qsrc.is_empty() { None } else { Some(upload(st, &f.qsrc)?) };
        self.ret = if f.ret.is_empty() { None } else { Some(upload(st, &f.ret)?) };
        self.steady_flow = f.steady;
        self.w = f.w;
        Ok(())
    }

    fn compute_flow(&mut self) -> Result<()> {
        self.fluid = true;
        let s = self.stream.clone();
        if self.nz > 0 {
            let mut b = s.launch_builder(&self.k.cell_flow);
            b.arg(&self.nz)
                .arg(&self.ztype)
                .arg(&self.znodes)
                .arg(&self.zmat)
                .arg(&self.mat)
                .arg(&self.pos)
                .arg(&self.pp)
                .arg(&self.sat)
                .arg(&self.w[0])
                .arg(&self.w[1])
                .arg(&self.w[2])
                .arg(&mut self.zf);
            unsafe { b.launch(grid(self.nz)) }?;
        }
        if self.nn > 0 {
            let null = 0u64;
            let mut b = s.launch_builder(&self.k.node_gather);
            b.arg(&self.nn)
                .arg(&self.off)
                .arg(&self.adj)
                .arg(&self.zf)
                .arg(&null)
                .arg(&mut self.fsum);
            unsafe { b.launch(grid(self.nn)) }?;
        }
        Ok(())
    }

    fn compute_volume_change(&mut self) -> Result<()> {
        self.fluid = true;
        let s = self.stream.clone();
        if self.nz > 0 {
            let mut b = s.launch_builder(&self.k.cell_volume);
            b.arg(&self.nz)
                .arg(&self.ztype)
                .arg(&self.znodes)
                .arg(&self.zmat)
                .arg(&self.mat)
                .arg(&self.pos)
                .arg(&self.vel)
                .arg(&self.dt)
                .arg(&mut self.zf);
            unsafe { b.launch(grid(self.nz)) }?;
        }
        if self.nn > 0 {
            let null = 0u64;
            let mut b = s.launch_builder(&self.k.node_gather);
            b.arg(&self.nn)
                .arg(&self.off)
                .arg(&self.adj)
                .arg(&self.zf)
                .arg(&null)
                .arg(&mut self.fsum);
            unsafe { b.launch(grid(self.nn)) }?;
        }
        Ok(())
    }

    fn get_pore_pressure(&mut self) -> Result<Vec<f64>> {
        self.download(&self.pp, self.nn as usize)
    }

    fn set_dynamic(&mut self, d: Option<&DynamicData>) -> Result<()> {
        let st = &self.stream;
        self.dynamic = match d {
            None => None,
            Some(d) => Some(Dynamic {
                ra: d.ra,
                beta: d.beta,
                qd: upload(st, &d.qd)?,
                qin: upload(st, &d.qin)?,
                qmot: upload(st, &d.qmot)?,
                fdyn: upload(st, &d.fdyn)?,
                fmot: upload(st, &d.fmot)?,
                vmot: upload(st, &d.vmot)?,
                ffl: upload(st, &d.ffl)?,
                ffw: upload(st, &d.ffw)?,
                ffa: upload(st, &d.ffa)?,
                ffd: upload(st, &d.ffd)?,
                ffo: d.ffo,
            }),
        };
        Ok(())
    }

    fn set_motion(&mut self, values: &[f64]) -> Result<()> {
        if values.is_empty() {
            return Ok(());
        }
        if self.mval.len() < values.len() {
            self.mval = upload(&self.stream, values)?;
        } else {
            let mut v = values.to_vec();
            v.resize(self.mval.len(), 0.0);
            self.stream.memcpy_htod(&v, &mut self.mval)?;
        }
        Ok(())
    }

    fn set_thermal(&mut self, t: &ThermalData) -> Result<()> {
        let st = &self.stream;
        self.ta = upload(st, &t.ta)?;
        self.qext = upload(st, &t.qext)?;
        self.hconv = upload(st, &t.hconv)?;
        self.tinf = upload(st, &t.tinf)?;
        self.tfix = upload(st, &t.tfix)?;
        self.tw = if t.tw.is_empty() { None } else { Some(upload(st, &t.tw)?) };
        Ok(())
    }

    fn compute_heat(&mut self) -> Result<()> {
        self.fluid = true;
        let s = self.stream.clone();
        if self.nz > 0 {
            let mut b = s.launch_builder(&self.k.cell_heat);
            b.arg(&self.nz)
                .arg(&self.ztype)
                .arg(&self.znodes)
                .arg(&self.zmat)
                .arg(&self.mat)
                .arg(&self.pos)
                .arg(&self.temp)
                .arg(&mut self.zf);
            unsafe { b.launch(grid(self.nz)) }?;
        }
        if self.nn > 0 {
            let null = 0u64;
            let mut b = s.launch_builder(&self.k.node_gather);
            b.arg(&self.nn)
                .arg(&self.off)
                .arg(&self.adj)
                .arg(&self.zf)
                .arg(&null)
                .arg(&mut self.fsum);
            unsafe { b.launch(grid(self.nn)) }?;
        }
        Ok(())
    }

    fn update_temperatures(&mut self) -> Result<()> {
        if self.nn == 0 {
            return Ok(());
        }
        let s = self.stream.clone();
        let mut b = s.launch_builder(&self.k.node_heat);
        b.arg(&self.nn)
            .arg(&mut self.temp)
            .arg(&mut self.fsum)
            .arg(&self.ta)
            .arg(&self.qext)
            .arg(&self.hconv)
            .arg(&self.tinf)
            .arg(&self.tfix)
            .arg(&mut self.unb);
        let null = 0u64;
        match &self.tw {
            Some(tw) => {
                b.arg(tw).arg(&mut self.pp).arg(&mut self.sat).arg(&self.ua).arg(&self.ub).arg(&self.pfix);
                match &self.ret {
                    Some(r) => b.arg(r),
                    None => b.arg(&null),
                };
            }
            None => {
                for _ in 0..7 {
                    b.arg(&null);
                }
            }
        }
        unsafe { b.launch(grid(self.nn)) }?;
        Ok(())
    }

    fn get_temperature(&mut self) -> Result<Vec<f64>> {
        self.download(&self.temp, self.nn as usize)
    }
    fn set_creep_step(&mut self, dt: f64) -> Result<()> {
        self.creep_dt = dt;
        Ok(())
    }

    fn update_pressures(&mut self, undrained: bool) -> Result<()> {
        if self.nn == 0 {
            return Ok(());
        }
        let s = self.stream.clone();
        let (fa, fb) = if undrained { (&self.ua, &self.ub) } else { (&self.fa, &self.fb) };
        let mut b = s.launch_builder(&self.k.node_flow);
        b.arg(&self.nn)
            .arg(&mut self.pp)
            .arg(&mut self.sat)
            .arg(&self.fsum)
            .arg(fa)
            .arg(fb)
            .arg(&self.pfix)
            .arg(&mut self.unb);
        let null = 0u64;
        match (&self.qsrc, undrained) {
            (Some(q), false) => b.arg(q),
            _ => b.arg(&null),
        };
        match &self.ret {
            Some(r) => b.arg(r),
            None => b.arg(&null),
        };
        let steady = (self.steady_flow && !undrained) as i32;
        b.arg(&steady);
        unsafe { b.launch(grid(self.nn)) }?;
        Ok(())
    }
}
