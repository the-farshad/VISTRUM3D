// GPU entry points. At run time this file is appended to physics.h and
// compiled with NVRTC, so it has no #include of its own.

extern "C" __global__ void k_zone_update(int nz, const int *ztype, const int *znodes,
                                         const int *zmat, const real *mat, const real *tab,
                                         const real *pos, const real *vel, const real *pp,
                                         real beta, real *zsig, int *zstate, real *zvar,
                                         real *zf, real dt, int large, int dynamic,
                                         const real *temp, real *ztemp, real cdt,
                                         const real *sat) {
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nz)
        zone_update(z, ztype, znodes, zmat, mat, tab, pos, vel, pp, beta, zsig, zstate, zvar, zf,
                    dt, large, dynamic, temp, ztemp, cdt, sat);
}

extern "C" __global__ void k_zone_heat(int nz, const int *ztype, const int *znodes,
                                       const int *zmat, const real *mat, const real *pos,
                                       const real *temp, real *zf) {
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nz) zone_heat(z, ztype, znodes, zmat, mat, pos, temp, zf);
}

extern "C" __global__ void k_node_heat(int nn, real *temp, real *fsum, const real *ta,
                                       const real *qext, const real *hconv, const real *tinf,
                                       const int *tfix, real *unb, const real *tw, real *pp,
                                       real *sat, const real *ua, const real *ub,
                                       const int *pfix, const real *ret) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < nn) node_heat(n, temp, fsum, ta, qext, hconv, tinf, tfix, unb, tw, pp, sat, ua, ub, pfix, ret);
}

extern "C" __global__ void k_node_gather(int nn, const long long *off, const long long *adj,
                                         const real *zf, const real *fext, real *fsum) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < nn) node_gather(n, off, adj, zf, fext, fsum);
}

extern "C" __global__ void k_node_update(int nn, real *vel, real *disp, const real *fsum,
                                         const real *mass, const int *fix, const real *vfix,
                                         const int *vmot, const real *mval, const real *qd,
                                         real dt, real alpha, real *unb, real *pos) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < nn)
        node_update(n, vel, disp, fsum, mass, fix, vfix, vmot, mval, qd, dt, alpha, unb, pos);
}

extern "C" __global__ void k_node_dynamic(int nn, real *fsum, const real *vel,
                                          const real *mass, real ra, const real *qin,
                                          const int *qmot, const real *fdyn, const int *fmot,
                                          const real *mval, const int *ffl,
                                          const real *ffw, const real *ffa, const real *ffd,
                                          int ffo) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < nn)
        node_dynamic(n, fsum, vel, mass, ra, qin, qmot, fdyn, fmot, mval, ffl, ffw, ffa, ffd,
                     ffo);
}

extern "C" __global__ void k_zone_flow(int nz, const int *ztype, const int *znodes,
                                       const int *zmat, const real *mat, const real *pos,
                                       const real *pp, const real *sat, real wx, real wy,
                                       real wz, real *zf) {
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nz) zone_flow(z, ztype, znodes, zmat, mat, pos, pp, sat, wx, wy, wz, zf);
}

extern "C" __global__ void k_zone_volume(int nz, const int *ztype, const int *znodes,
                                         const int *zmat, const real *mat, const real *pos,
                                         const real *vel, real dt, real *zf) {
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nz) zone_volume(z, ztype, znodes, zmat, mat, pos, vel, dt, zf);
}

extern "C" __global__ void k_node_flow(int nn, real *pp, real *sat, const real *fsum,
                                       const real *fa, const real *fb, const int *pfix,
                                       real *unb, const real *qsrc, const real *ret,
                                       int steady) {
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n < nn) node_flow(n, pp, sat, fsum, fa, fb, pfix, unb, qsrc, ret, steady);
}

extern "C" __global__ void k_interface_pair(int np, const int *pairs, const real *geom,
                                            const real *prop, const real *vel, const real *pp,
                                            real dt, real *ivar, real *iforce) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < np) interface_pair(k, pairs, geom, prop, vel, pp, dt, ivar, iforce);
}

extern "C" __global__ void k_interface_node(int count, const int *nodes, const int *off,
                                            const int *ent, const real *iforce, real *fsum) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < count) interface_node(m, nodes, off, ent, iforce, fsum);
}

extern "C" __global__ void k_link_gather(int nl, const int *lzone, const real *lw,
                                         const real *lt, const int *ztype, const int *znodes,
                                         const real *vel, const real *zsig, real *out) {
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < nl) link_gather(k, lzone, lw, lt, ztype, znodes, vel, zsig, out);
}

extern "C" __global__ void k_link_node(int count, const int *nodes, const int *off,
                                       const int *ent, const real *ew, const real *lforce,
                                       real *fsum) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < count) link_node(m, nodes, off, ent, ew, lforce, fsum);
}

extern "C" __global__ void k_node_pick(int count, const int *nodes, const real *vel,
                                       const real *pp, real *out) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m < count) node_pick(m, nodes, vel, pp, out);
}

extern "C" __global__ void k_zone_stress_norm(int nz, const int *ztype, const int *znodes,
                                              const real *zsig, const real *pp, real *out) {
    int z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z < nz) out[z] = zone_stress_norm(z, ztype, znodes, zsig, pp);
}

// Copy the forces of the listed zone corners (zone * 8 + corner) into a
// buffer, 4 values each.
extern "C" __global__ void k_pack(int count, const long long *corners, const real *zf,
                                  real *buf) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        for (int k = 0; k < 4; k++) buf[4 * (long)i + k] = zf[4 * corners[i] + k];
}

// Totals at shared grid points (see node_combine), one thread per point.
extern "C" __global__ void k_combine(int count, const int *nodes, const int *off,
                                     const long long *src, const real *fext, const real *zf,
                                     const real *buf, real *fsum) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) node_combine(i, nodes, off, src, fext, zf, buf, fsum);
}

// Per-block partial sums of the unbalanced and applied force magnitudes over
// owned grid points: out[2*block] = sum unb, out[2*block+1] = sum applied.
// Launch with 256 threads per block.
extern "C" __global__ void k_reduce_ratio(int nn, const real *unb, const real *fsum,
                                          const int *owned, real *out) {
    __shared__ real su[256];
    __shared__ real sa[256];
    int n = blockIdx.x * blockDim.x + threadIdx.x;
    real u = 0.0, a = 0.0;
    if (n < nn && owned[n]) {
        u = unb[n];
        a = fsum[4 * (long)n + 3];
    }
    su[threadIdx.x] = u;
    sa[threadIdx.x] = a;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            su[threadIdx.x] += su[threadIdx.x + s];
            sa[threadIdx.x] += sa[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[2 * blockIdx.x] = su[0];
        out[2 * blockIdx.x + 1] = sa[0];
    }
}
