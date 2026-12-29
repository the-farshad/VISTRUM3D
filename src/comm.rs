//! Communication between ranks. `Serial` is a single process; the MPI
//! implementation is enabled with the `mpi` feature.

pub trait Comm {
    fn rank(&self) -> usize;
    fn size(&self) -> usize;
    /// For each neighbor i, send `send[send_off[i]..send_off[i+1]]` to
    /// `ranks[i]` and receive its values into `recv[recv_off[i]..recv_off[i+1]]`.
    fn exchange(
        &self,
        ranks: &[usize],
        send_off: &[usize],
        send: &[f64],
        recv_off: &[usize],
        recv: &mut [f64],
    );
    /// Element-wise sum over all ranks, result on every rank.
    fn sum(&self, v: &mut [f64]);
    /// Element-wise minimum over all ranks, result on every rank.
    fn min(&self, v: &mut [f64]);
    fn barrier(&self);
    /// Rank among the processes on this compute node, used to pick a GPU.
    fn local_rank(&self) -> usize {
        self.rank()
    }
}

pub struct Serial;

impl Comm for Serial {
    fn rank(&self) -> usize {
        0
    }
    fn size(&self) -> usize {
        1
    }
    fn exchange(&self, ranks: &[usize], _: &[usize], _: &[f64], _: &[usize], _: &mut [f64]) {
        assert!(ranks.is_empty(), "serial run has no neighbors");
    }
    fn sum(&self, _v: &mut [f64]) {}
    fn min(&self, _v: &mut [f64]) {}
    fn barrier(&self) {}
}

/// Ranks as threads of one process, for several GPUs of one computer
/// without MPI (and for tests). Reductions add in rank order.
pub struct Threads {
    rank: usize,
    hub: std::sync::Arc<Hub>,
}

struct Hub {
    size: usize,
    state: std::sync::Mutex<HubState>,
    cv: std::sync::Condvar,
}

#[derive(Default)]
struct HubState {
    mail: std::collections::HashMap<(usize, usize), std::collections::VecDeque<Vec<f64>>>,
    slots: Vec<Vec<f64>>,
    arrived: usize,
    generation: u64,
    failed: bool,
}

impl Threads {
    /// One communicator per rank of a group of `size` ranks.
    pub fn group(size: usize) -> Vec<Threads> {
        let hub = std::sync::Arc::new(Hub {
            size,
            state: std::sync::Mutex::new(HubState {
                slots: vec![Vec::new(); size],
                ..Default::default()
            }),
            cv: std::sync::Condvar::new(),
        });
        (0..size)
            .map(|rank| Threads {
                rank,
                hub: hub.clone(),
            })
            .collect()
    }

    /// Release the other ranks of the group when this one fails (they then
    /// stop with a panic at their next communication).
    pub fn fail(&self) {
        self.hub.state.lock().unwrap().failed = true;
        self.hub.cv.notify_all();
    }

    fn wait<'a>(
        &self,
        mut st: std::sync::MutexGuard<'a, HubState>,
        mut done: impl FnMut(&mut HubState) -> bool,
    ) -> std::sync::MutexGuard<'a, HubState> {
        loop {
            assert!(!st.failed, "another rank failed");
            if done(&mut st) {
                return st;
            }
            st = self.hub.cv.wait(st).unwrap();
        }
    }

    fn reduce(&self, v: &mut [f64], op: fn(f64, f64) -> f64) {
        self.hub.state.lock().unwrap().slots[self.rank] = v.to_vec();
        self.barrier();
        {
            let st = self.hub.state.lock().unwrap();
            for (i, x) in v.iter_mut().enumerate() {
                *x = (1..self.hub.size).fold(st.slots[0][i], |acc, r| op(acc, st.slots[r][i]));
            }
        }
        self.barrier();
    }
}

impl Comm for Threads {
    fn rank(&self) -> usize {
        self.rank
    }
    fn size(&self) -> usize {
        self.hub.size
    }
    fn exchange(
        &self,
        ranks: &[usize],
        send_off: &[usize],
        send: &[f64],
        recv_off: &[usize],
        recv: &mut [f64],
    ) {
        {
            let mut st = self.hub.state.lock().unwrap();
            for (i, &r) in ranks.iter().enumerate() {
                st.mail
                    .entry((self.rank, r))
                    .or_default()
                    .push_back(send[send_off[i]..send_off[i + 1]].to_vec());
            }
        }
        self.hub.cv.notify_all();
        for (i, &r) in ranks.iter().enumerate() {
            let st = self.hub.state.lock().unwrap();
            let mut st = self.wait(st, |st| {
                st.mail.get(&(r, self.rank)).is_some_and(|q| !q.is_empty())
            });
            let msg = st.mail.get_mut(&(r, self.rank)).unwrap().pop_front().unwrap();
            recv[recv_off[i]..recv_off[i + 1]].copy_from_slice(&msg);
        }
    }
    fn sum(&self, v: &mut [f64]) {
        self.reduce(v, |a, b| a + b);
    }
    fn min(&self, v: &mut [f64]) {
        self.reduce(v, f64::min);
    }
    fn barrier(&self) {
        let mut st = self.hub.state.lock().unwrap();
        let generation = st.generation;
        st.arrived += 1;
        if st.arrived == self.hub.size {
            st.arrived = 0;
            st.generation += 1;
            self.hub.cv.notify_all();
        } else {
            drop(self.wait(st, |st| st.generation != generation));
        }
    }
}

/// Run `f` on `ranks` thread ranks and return each rank's result. If a
/// rank fails, the others are released and the first failure is returned.
pub fn with_threads<T: Send>(
    ranks: usize,
    f: impl Fn(&dyn Comm) -> anyhow::Result<T> + Sync,
) -> anyhow::Result<Vec<T>> {
    let comms = Threads::group(ranks);
    let results: Vec<std::thread::Result<anyhow::Result<T>>> = std::thread::scope(|s| {
        let handles: Vec<_> = comms
            .iter()
            .map(|c| {
                let f = &f;
                s.spawn(move || {
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| f(c)));
                    if !matches!(r, Ok(Ok(_))) {
                        c.fail();
                    }
                    r
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut out = Vec::with_capacity(ranks);
    let mut panic_msg = None;
    for (rank, r) in results.into_iter().enumerate() {
        match r {
            Ok(Ok(v)) => out.push(v),
            Ok(Err(e)) => return Err(e.context(format!("rank {rank}"))),
            Err(p) => {
                let msg = p
                    .downcast_ref::<&str>()
                    .map(|s| s.to_string())
                    .or_else(|| p.downcast_ref::<String>().cloned())
                    .unwrap_or_default();
                if msg != "another rank failed" && panic_msg.is_none() {
                    panic_msg = Some(format!("rank {rank} panicked: {msg}"));
                }
            }
        }
    }
    match panic_msg {
        Some(m) => anyhow::bail!(m),
        None if out.len() == ranks => Ok(out),
        None => anyhow::bail!("a rank failed"),
    }
}

#[cfg(feature = "mpi")]
pub use self::mpi_comm::Mpi;

#[cfg(feature = "mpi")]
mod mpi_comm {
    use super::Comm;
    use mpi::collective::SystemOperation;
    use mpi::point_to_point::{Destination, Source};
    use mpi::topology::{Communicator, SimpleCommunicator};
    use mpi::traits::*;

    pub struct Mpi {
        _universe: mpi::environment::Universe,
        world: SimpleCommunicator,
        local_rank: usize,
    }

    impl Mpi {
        /// Initialize MPI (a program started without a launcher runs as a
        /// single rank). Returns None if MPI was already initialized.
        pub fn init() -> Option<Mpi> {
            let universe = mpi::initialize()?;
            let world = universe.world();
            let local = world.split_shared(world.rank());
            let local_rank = local.rank() as usize;
            Some(Mpi {
                _universe: universe,
                world,
                local_rank,
            })
        }
    }

    impl Comm for Mpi {
        fn rank(&self) -> usize {
            self.world.rank() as usize
        }
        fn size(&self) -> usize {
            self.world.size() as usize
        }
        fn local_rank(&self) -> usize {
            self.local_rank
        }
        fn exchange(
            &self,
            ranks: &[usize],
            send_off: &[usize],
            send: &[f64],
            recv_off: &[usize],
            recv: &mut [f64],
        ) {
            mpi::request::multiple_scope(2 * ranks.len(), |scope, coll| {
                let mut rest = &mut recv[recv_off[0]..];
                for (i, &r) in ranks.iter().enumerate() {
                    let len = recv_off[i + 1] - recv_off[i];
                    let (head, tail) = rest.split_at_mut(len);
                    rest = tail;
                    let p = self.world.process_at_rank(r as i32);
                    coll.add(p.immediate_receive_into_with_tag(scope, head, 7));
                }
                for (i, &r) in ranks.iter().enumerate() {
                    let p = self.world.process_at_rank(r as i32);
                    coll.add(p.immediate_send_with_tag(
                        scope,
                        &send[send_off[i]..send_off[i + 1]],
                        7,
                    ));
                }
                let mut done = Vec::new();
                coll.wait_all(&mut done);
            });
        }
        fn sum(&self, v: &mut [f64]) {
            let send = v.to_vec();
            self.world
                .all_reduce_into(&send[..], v, SystemOperation::sum());
        }
        fn min(&self, v: &mut [f64]) {
            let send = v.to_vec();
            self.world
                .all_reduce_into(&send[..], v, SystemOperation::min());
        }
        fn barrier(&self) {
            self.world.barrier();
        }
    }
}
