// CPU entry points: each function processes a contiguous index range so the
// Rust side can split the work across threads.

#include "physics.h"

extern "C" {

void vt_cell_update(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                    const real *mat, const real *tab, const real *pos, const real *vel,
                    const real *pp, real beta, real *zsig, int *zstate, real *zvar, real *zf,
                    real dt, int large, int dynamic, const real *temp, real *ztemp, real cdt,
                    const real *sat) {
    for (int z = z0; z < z1; z++)
        cell_update(z, ztype, znodes, zmat, mat, tab, pos, vel, pp, beta, zsig, zstate, zvar, zf,
                    dt, large, dynamic, temp, ztemp, cdt, sat);
}

void vt_cell_heat(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                  const real *mat, const real *pos, const real *temp, real *zf) {
    for (int z = z0; z < z1; z++) cell_heat(z, ztype, znodes, zmat, mat, pos, temp, zf);
}

void vt_cell_heat_capacity(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                           const real *mat, const real *pos, real *out) {
    for (int z = z0; z < z1; z++) cell_heat_capacity(z, ztype, znodes, zmat, mat, pos, out);
}

void vt_node_heat(int n0, int n1, real *temp, real *fsum, const real *ta, const real *qext,
                  const real *hconv, const real *tinf, const int *tfix, real *unb, const real *tw,
                  real *pp, real *sat, const real *ua, const real *ub, const int *pfix,
                  const real *ret) {
    for (int n = n0; n < n1; n++)
        node_heat(n, temp, fsum, ta, qext, hconv, tinf, tfix, unb, tw, pp, sat, ua, ub, pfix, ret);
}

void vt_cell_mass(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                  const real *mat, const real *pos, real mass_factor, real kw, const real *zs,
                  real *out) {
    for (int z = z0; z < z1; z++)
        cell_mass(z, ztype, znodes, zmat, mat, pos, mass_factor, kw, zs, out);
}

void vt_cell_stress_norm(int z0, int z1, const int *ztype, const int *znodes, const real *zsig,
                         const real *pp, real *out) {
    for (int z = z0; z < z1; z++) out[z] = cell_stress_norm(z, ztype, znodes, zsig, pp);
}

void vt_cell_volume(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                    const real *mat, const real *pos, const real *vel, real dt, real *zf) {
    for (int z = z0; z < z1; z++) cell_volume(z, ztype, znodes, zmat, mat, pos, vel, dt, zf);
}

void vt_cell_flow(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                  const real *mat, const real *pos, const real *pp, const real *sat, real wx,
                  real wy, real wz, real *zf) {
    for (int z = z0; z < z1; z++)
        cell_flow(z, ztype, znodes, zmat, mat, pos, pp, sat, wx, wy, wz, zf);
}

void vt_cell_fluid(int z0, int z1, const int *ztype, const int *znodes, const int *zmat,
                   const real *mat, const real *pos, real wx, real wy, real wz, real *out) {
    for (int z = z0; z < z1; z++) cell_fluid(z, ztype, znodes, zmat, mat, pos, wx, wy, wz, out);
}

void vt_node_flow(int n0, int n1, real *pp, real *sat, const real *fsum, const real *fa,
                  const real *fb, const int *pfix, real *unb, const real *qsrc, const real *ret,
                  int steady) {
    for (int n = n0; n < n1; n++) node_flow(n, pp, sat, fsum, fa, fb, pfix, unb, qsrc, ret, steady);
}

void vt_node_gather(int n0, int n1, const long long *off, const long long *adj,
                    const real *zf, const real *fext, real *fsum) {
    for (int n = n0; n < n1; n++) node_gather(n, off, adj, zf, fext, fsum);
}

void vt_node_update(int n0, int n1, real *vel, real *disp, const real *fsum, const real *mass,
                    const int *fix, const real *vfix, const int *vmot, const real *mval,
                    const real *qd, real dt, real alpha, real *unb, real *pos) {
    for (int n = n0; n < n1; n++)
        node_update(n, vel, disp, fsum, mass, fix, vfix, vmot, mval, qd, dt, alpha, unb, pos);
}

void vt_node_dynamic(int n0, int n1, real *fsum, const real *vel, const real *mass, real ra,
                     const real *qin, const int *qmot, const real *fdyn, const int *fmot,
                     const real *mval, const int *ffl, const real *ffw, const real *ffa,
                     const real *ffd, int ffo) {
    for (int n = n0; n < n1; n++)
        node_dynamic(n, fsum, vel, mass, ra, qin, qmot, fdyn, fmot, mval, ffl, ffw, ffa, ffd,
                     ffo);
}

void vt_node_combine(int i0, int i1, const int *nodes, const int *off, const long long *src,
                     const real *fext, const real *zf, const real *buf, real *fsum) {
    for (int i = i0; i < i1; i++) node_combine(i, nodes, off, src, fext, zf, buf, fsum);
}

void vt_interface_pair(int k0, int k1, const int *pairs, const real *geom, const real *prop,
                       const real *vel, const real *pp, real dt, real *ivar, real *iforce) {
    for (int k = k0; k < k1; k++) interface_pair(k, pairs, geom, prop, vel, pp, dt, ivar, iforce);
}

void vt_interface_node(int m0, int m1, const int *nodes, const int *off, const int *ent,
                       const real *iforce, real *fsum) {
    for (int m = m0; m < m1; m++) interface_node(m, nodes, off, ent, iforce, fsum);
}

void vt_link_gather(int k0, int k1, const int *lcell, const real *lw, const real *lt,
                    const int *ztype, const int *znodes, const real *vel, const real *zsig,
                    real *out) {
    for (int k = k0; k < k1; k++) link_gather(k, lcell, lw, lt, ztype, znodes, vel, zsig, out);
}

void vt_link_node(int m0, int m1, const int *nodes, const int *off, const int *ent,
                  const real *ew, const real *lforce, real *fsum) {
    for (int m = m0; m < m1; m++) link_node(m, nodes, off, ent, ew, lforce, fsum);
}

void vt_eig3(const real *s, real *d, real *v) {
    real vv[3][3];
    eig3(s, d, vv);
    for (int k = 0; k < 3; k++)
        for (int a = 0; a < 3; a++) v[3 * k + a] = vv[k][a];
}

int vt_mohr_coulomb(real *s, const real *de, const real *m) {
    real dks, dkt;
    return mohr_coulomb(s, de, m, &dks, &dkt);
}

real vt_sin(real x) { return sin_q(x); }
real vt_log(real x) { return log_q(x); }
real vt_exp(real x) { return exp_q(x); }

real vt_tet_gradients(const real *p, real *g) {
    real pp[4][3], gg[4][3];
    for (int k = 0; k < 4; k++)
        for (int a = 0; a < 3; a++) pp[k][a] = p[3 * k + a];
    real v = tet_gradients(pp, gg);
    for (int k = 0; k < 4; k++)
        for (int a = 0; a < 3; a++) g[3 * k + a] = gg[k][a];
    return v;
}

int vt_tet_node(int type, int ov, int t, int k) { return tet_node(type, ov, t, k); }
int vt_overlays(int type) { return zt_overlays(type); }
int vt_tets_per_overlay(int type) { return zt_tets(type); }

} // extern "C"
