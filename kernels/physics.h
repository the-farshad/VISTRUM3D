// Zone and grid-point physics shared by the CPU and GPU solvers.
//
// The same source is compiled as CUDA (through NVRTC) for the GPU and as
// C++ for the CPU, so both paths run identical arithmetic.
//
// Sign convention: tension positive. Principal stresses are sorted so that
// s1 <= s2 <= s3 (s1 is the most compressive).
//
// Symmetric tensors are stored as [xx, yy, zz, xy, yz, zx].

#pragma once

// NOINLINE: functions compiled once rather than into every unrolled
// tetrahedron of every zone shape (on the GPU this keeps the kernel small
// enough to compile quickly).
#ifdef __CUDACC__
#define HD __device__ static inline
#define NOINLINE __device__ __noinline__ static
#define UNROLL _Pragma("unroll")
#else
#include <math.h>
#define HD static inline
#define NOINLINE static inline
#if defined(__clang__)
#define UNROLL _Pragma("clang loop unroll(full)")
#elif defined(__GNUC__)
#define UNROLL _Pragma("GCC unroll 16")
#else
#define UNROLL
#endif
#endif

typedef double real;

// Zone types (node ordering follows VTK and Gmsh).
#define ZT_HEX 0
#define ZT_TET 1
#define ZT_WEDGE 2
#define ZT_PYRAMID 3

// Constitutive models.
#define M_NULL 0
#define M_ELASTIC 1
#define M_MOHR 2
#define M_SOFTENING 3 // Mohr-Coulomb with properties from tables of plastic strain
#define M_HOEK 4      // generalized Hoek-Brown
#define M_UBIQUITOUS 5 // Mohr-Coulomb with a weak plane
#define M_CAMCLAY 6    // modified Cam-clay
#define M_DRUCKER 7    // Drucker-Prager
#define M_BURGERS 8    // Burgers creep (optionally with Mohr-Coulomb yield)
#define M_POWER 9      // power-law creep (optionally with Mohr-Coulomb yield)
#define M_DOUBLE 10    // double yield: strain-softening Mohr-Coulomb and a volumetric cap
#define M_FINN 11      // Finn: Mohr-Coulomb that compacts under cyclic shear (Byrne)

// Material table layout: one row of MAT_STRIDE values per material.
#define MAT_MODEL 0
#define MAT_BULK 1
#define MAT_SHEAR 2
#define MAT_COHESION 3
#define MAT_FRICTION 4 // radians
#define MAT_DILATION 5 // radians
#define MAT_TENSION 6
#define MAT_DENSITY 7
// Derived Mohr-Coulomb constants, filled by the host.
#define MAT_NPHI 8   // (1 + sin phi) / (1 - sin phi)
#define MAT_RNPHI 9  // sqrt(NPHI)
#define MAT_NPSI 10  // (1 + sin psi) / (1 - sin psi)
#define MAT_TMAX 11  // tensile strength, capped at c / tan(phi)
#define MAT_ALPHAP 12 // sqrt(1 + NPHI^2) + NPHI
#define MAT_SIGP 13  // TMAX * NPHI - 2 c sqrt(NPHI)
#define MAT_POROSITY 14
#define MAT_MOBILITY 15 // k: Darcy flux = -k (grad p - rho_w g)
// Strain softening: offsets of the property tables in the table buffer
// (negative: no table, the row's value holds).
#define MAT_TAB_COHESION 16 // cohesion vs plastic shear strain
#define MAT_TAB_FRICTION 17 // friction angle (radians) vs plastic shear strain
#define MAT_TAB_DILATION 18 // dilation angle (radians) vs plastic shear strain
#define MAT_TAB_TENSION 19  // tensile strength vs plastic tensile strain
// Hoek-Brown: sigma1 = sigma3 + UCS (MB sigma3 / UCS + S)^A, compression
// positive; TMAX is the tensile strength, NPSI the dilation.
#define MAT_HB_UCS 20
#define MAT_HB_MB 21
#define MAT_HB_S 22
#define MAT_HB_A 23
// Ubiquitous joints: unit normal of the plane, its cohesion, tan friction,
// tan dilation and tensile strength (capped at cohesion / tan friction).
#define MAT_UJ_NX 24
#define MAT_UJ_NY 25
#define MAT_UJ_NZ 26
#define MAT_UJ_COHESION 27
#define MAT_UJ_TANPHI 28
#define MAT_UJ_TANPSI 29
#define MAT_UJ_TENSION 30
// Modified Cam-clay: compression and swelling indices, critical state
// slope M, initial preconsolidation pressure, reference pressure p1,
// specific volume on the normal consolidation line at p1, Poisson's ratio.
// MAT_BULK holds the largest bulk modulus.
#define MAT_CC_LAMBDA 20
#define MAT_CC_KAPPA 21
#define MAT_CC_M 22
#define MAT_CC_PC0 23
#define MAT_CC_P1 24
#define MAT_CC_VL 25
#define MAT_CC_NU 26
// Heat: thermal conductivity, heat capacity per unit volume (density times
// specific heat), linear thermal expansion coefficient.
// Drucker-Prager: shear yield tau + qphi sigma - kphi <= 0 (tau = sqrt(J2),
// sigma the mean stress, tension positive), flow potential tau + qpsi sigma;
// the tension cutoff is MAT_TMAX.
#define MAT_DP_QPHI 20
#define MAT_DP_KPHI 21
#define MAT_DP_QPSI 22

// Creep: Burgers (Kelvin shear modulus and viscosity, Maxwell viscosity; a
// viscosity of 0 leaves that dashpot out), power law (strain rate A q^n),
// and whether Mohr-Coulomb yield follows (1) or not (0).
#define MAT_BU_KSHEAR 20
#define MAT_BU_KVISC 21
#define MAT_BU_MVISC 22
#define MAT_PW_A 20
#define MAT_PW_N 21
#define MAT_CR_PLASTIC 23

// Double yield: offset of the table of cap pressure against plastic
// volumetric strain (compaction positive).
#define MAT_DY_CAP 20

// Finn: Byrne's constants C1 and C2 (compaction per cycle of shear strain
// amplitude g, C1 g exp(-C2 evd / g), at accumulated compaction evd).
#define MAT_FN_C1 20
#define MAT_FN_C2 21

#define MAT_CONDUCTIVITY 32
#define MAT_HEAT_CAPACITY 33
#define MAT_EXPANSION 34
// Unsaturated flow: van Genuchten water retention curve, effective
// saturation Se = (1 + (alpha psi)^n)^-(1 - 1/n) at suction psi, saturation
// S = Sr + (1 - Sr) Se (alpha 0: no suction).
#define MAT_RET_ALPHA 36
#define MAT_RET_N 37
#define MAT_RET_SR 38
#define MAT_STRIDE 40

// Zone history variables, ZV_STRIDE per zone.
#define ZV_SHEAR 0   // accumulated plastic shear strain
#define ZV_TENSION 1 // accumulated plastic tensile strain
#define ZV_PC 2      // Cam-clay: preconsolidation pressure
#define ZV_VOLUME 3  // Cam-clay: specific volume (0: not yet set); double yield: plastic volumetric strain
#define ZV_KELVIN 4  // Burgers: strain of the Kelvin body (xx, yy, zz, xy, yz, zx)
#define ZV_FN_VOLUME 2  // Finn: accumulated compaction (volumetric strain)
#define ZV_FN_PEAK 3    // Finn: largest distance of the strain from the last reversal
#define ZV_FN_STRAIN 4  // Finn: deviatoric strain since the last reversal (xx, yy, zz, xy, yz, zx)
#define ZV_STRIDE 10

// Zone state bits.
#define ST_SHEAR_NOW 1
#define ST_TENSION_NOW 2
#define ST_SHEAR_PAST 4
#define ST_TENSION_PAST 8
#define ST_JSHEAR_NOW 16 // slip on the weak plane of ubiquitous joints
#define ST_JTENSION_NOW 32
#define ST_JSHEAR_PAST 64
#define ST_JTENSION_PAST 128
#define ST_CAP_NOW 256 // compaction on the volumetric cap of the double-yield model
#define ST_CAP_PAST 512
#define ST_PAST (ST_SHEAR_PAST | ST_TENSION_PAST | ST_JSHEAR_PAST | ST_JTENSION_PAST | ST_CAP_PAST)

#define MAX_TETS 10  // tetrahedra per zone, summed over overlays
#define ZF_STRIDE 32 // per zone: 8 corners x (fx, fy, fz, |f|)

// Zone shape traits: node count, overlays, tetrahedra per overlay.
template <int TYPE> struct Shape;
template <> struct Shape<ZT_HEX> { enum { NN = 8, NOV = 2, NT = 5 }; };
template <> struct Shape<ZT_TET> { enum { NN = 4, NOV = 1, NT = 1 }; };
template <> struct Shape<ZT_WEDGE> { enum { NN = 6, NOV = 2, NT = 3 }; };
template <> struct Shape<ZT_PYRAMID> { enum { NN = 5, NOV = 2, NT = 2 }; };

HD int zt_overlays(int type) { return type == ZT_TET ? 1 : 2; }
HD int zt_tets(int type) { return type == ZT_HEX ? 5 : type == ZT_WEDGE ? 3 : type == ZT_PYRAMID ? 2 : 1; }
HD int zt_nodes(int type) { return type == ZT_HEX ? 8 : type == ZT_WEDGE ? 6 : type == ZT_PYRAMID ? 5 : 4; }

// Local zone node of corner k of tetrahedron t in overlay ov. Called with
// compile-time arguments in the zone kernel, so the table folds away and the
// zone arrays stay in registers.
HD constexpr int tet_node(int type, int ov, int t, int k) {
    constexpr int T[4][2][5][4] = {
        // Hexahedron: two overlays of five tetrahedra.
        {{{0, 1, 3, 4}, {2, 1, 3, 6}, {5, 1, 4, 6}, {7, 3, 4, 6}, {1, 3, 4, 6}},
         {{1, 0, 2, 5}, {3, 0, 2, 7}, {4, 0, 5, 7}, {6, 2, 5, 7}, {0, 2, 5, 7}}},
        // Tetrahedron: one overlay.
        {{{0, 1, 2, 3}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
         {{0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}},
        // Wedge: two overlays of three tetrahedra. The overlays split each
        // quadrilateral face along opposite diagonals (like the hexahedron
        // and pyramid overlays), so neighboring zones load shared faces alike.
        {{{0, 1, 2, 3}, {1, 2, 3, 4}, {2, 3, 4, 5}, {0, 0, 0, 0}, {0, 0, 0, 0}},
         {{0, 1, 2, 5}, {0, 1, 5, 4}, {0, 3, 4, 5}, {0, 0, 0, 0}, {0, 0, 0, 0}}},
        // Pyramid: two overlays of two tetrahedra.
        {{{0, 1, 2, 4}, {0, 2, 3, 4}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}},
         {{0, 1, 3, 4}, {1, 2, 3, 4}, {0, 0, 0, 0}, {0, 0, 0, 0}, {0, 0, 0, 0}}},
    };
    return T[type][ov][t][k];
}

// Shape-function gradients g[4][3] and volume of a tetrahedron.
// Returns the (positive) volume.
HD real tet_gradients(const real p[4][3], real g[4][3]) {
    real e1[3], e2[3], e3[3];
    for (int a = 0; a < 3; a++) {
        e1[a] = p[1][a] - p[0][a];
        e2[a] = p[2][a] - p[0][a];
        e3[a] = p[3][a] - p[0][a];
    }
    real c23[3] = {e2[1] * e3[2] - e2[2] * e3[1], e2[2] * e3[0] - e2[0] * e3[2],
                   e2[0] * e3[1] - e2[1] * e3[0]};
    real c31[3] = {e3[1] * e1[2] - e3[2] * e1[1], e3[2] * e1[0] - e3[0] * e1[2],
                   e3[0] * e1[1] - e3[1] * e1[0]};
    real c12[3] = {e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2],
                   e1[0] * e2[1] - e1[1] * e2[0]};
    real det = e1[0] * c23[0] + e1[1] * c23[1] + e1[2] * c23[2];
    real inv = 1.0 / det;
    for (int a = 0; a < 3; a++) {
        g[1][a] = c23[a] * inv;
        g[2][a] = c31[a] * inv;
        g[3][a] = c12[a] * inv;
        g[0][a] = -(g[1][a] + g[2][a] + g[3][a]);
    }
    return fabs(det) / 6.0;
}

// Load the corner coordinates of tetrahedron t of overlay ov in zone z.
HD void load_tet(const real *zp, int type, int ov, int t, real p[4][3]) {
    for (int k = 0; k < 4; k++) {
        int c = tet_node(type, ov, t, k);
        for (int a = 0; a < 3; a++) p[k][a] = zp[3 * c + a];
    }
}

// Eigen-decomposition of a symmetric 3x3 tensor (cyclic Jacobi).
// d: eigenvalues sorted ascending; v[k][a]: component a of eigenvector k.
HD void eig3(const real s[6], real d[3], real v[3][3]) {
    real m[3][3] = {{s[0], s[3], s[5]}, {s[3], s[1], s[4]}, {s[5], s[4], s[2]}};
    real r[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}}; // columns are eigenvectors
    for (int sweep = 0; sweep < 32; sweep++) {
        real off = m[0][1] * m[0][1] + m[0][2] * m[0][2] + m[1][2] * m[1][2];
        real diag = m[0][0] * m[0][0] + m[1][1] * m[1][1] + m[2][2] * m[2][2];
        if (off <= 1e-30 * diag || off == 0.0) break;
        UNROLL for (int pq = 0; pq < 3; pq++) {
            int p = pq == 2 ? 1 : 0;
            int q = pq == 0 ? 1 : 2;
            real apq = m[p][q];
            if (apq == 0.0) continue;
            real theta = (m[q][q] - m[p][p]) / (2.0 * apq);
            real t = (theta >= 0 ? 1.0 : -1.0) / (fabs(theta) + sqrt(theta * theta + 1.0));
            real c = 1.0 / sqrt(t * t + 1.0);
            real sn = t * c;
            UNROLL for (int k = 0; k < 3; k++) { // m <- m * J
                real mkp = m[k][p], mkq = m[k][q];
                m[k][p] = c * mkp - sn * mkq;
                m[k][q] = sn * mkp + c * mkq;
            }
            UNROLL for (int k = 0; k < 3; k++) { // m <- J^T * m
                real mpk = m[p][k], mqk = m[q][k];
                m[p][k] = c * mpk - sn * mqk;
                m[q][k] = sn * mpk + c * mqk;
            }
            UNROLL for (int k = 0; k < 3; k++) { // r <- r * J
                real rkp = r[k][p], rkq = r[k][q];
                r[k][p] = c * rkp - sn * rkq;
                r[k][q] = sn * rkp + c * rkq;
            }
        }
    }
    // Sort ascending with a fixed compare-and-swap sequence.
    real e[3] = {m[0][0], m[1][1], m[2][2]};
    real w[3][3] = {{r[0][0], r[1][0], r[2][0]}, {r[0][1], r[1][1], r[2][1]}, {r[0][2], r[1][2], r[2][2]}};
    const int sa[3] = {0, 1, 0}, sb[3] = {1, 2, 1};
    UNROLL for (int i = 0; i < 3; i++) {
        int a = sa[i], b = sb[i];
        if (e[a] > e[b]) {
            real te = e[a];
            e[a] = e[b];
            e[b] = te;
            UNROLL for (int k = 0; k < 3; k++) {
                real tw = w[a][k];
                w[a][k] = w[b][k];
                w[b][k] = tw;
            }
        }
    }
    UNROLL for (int k = 0; k < 3; k++) {
        d[k] = e[k];
        UNROLL for (int a = 0; a < 3; a++) v[k][a] = w[k][a];
    }
}

HD void elastic_increment(real s[6], const real de[6], real K, real G) {
    real lam = K - 2.0 * G / 3.0;
    real tr = de[0] + de[1] + de[2];
    for (int a = 0; a < 3; a++) s[a] += lam * tr + 2.0 * G * de[a];
    for (int a = 3; a < 6; a++) s[a] += 2.0 * G * de[a];
}

// Turn the stress s (xx, yy, zz, xy, yz, zx) by the spin increment w =
// (W01, W12, W20) dt: s += W s - s W = A + A^T with A = W s.
HD void rotate_stress(real s[6], const real w[3]) {
    const real W[3][3] = {{0.0, w[0], -w[2]}, {-w[0], 0.0, w[1]}, {w[2], -w[1], 0.0}};
    const real S[3][3] = {{s[0], s[3], s[5]}, {s[3], s[1], s[4]}, {s[5], s[4], s[2]}};
    real A[3][3];
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) A[i][j] = W[i][0] * S[0][j] + W[i][1] * S[1][j] + W[i][2] * S[2][j];
    s[0] += 2.0 * A[0][0];
    s[1] += 2.0 * A[1][1];
    s[2] += 2.0 * A[2][2];
    s[3] += A[0][1] + A[1][0];
    s[4] += A[1][2] + A[2][1];
    s[5] += A[2][0] + A[0][2];
}

// Piecewise-linear table at tab + off: n, then n points (x, y) with x
// ascending; constant beyond the ends. Negative offset: no table, dflt.
HD real table(const real *tab, real off, real x, real dflt) {
    if (off < 0.0) return dflt;
    const real *t = tab + (long)off;
    int n = (int)t[0];
    if (x <= t[1]) return t[2];
    for (int i = 1; i < n; i++) {
        real x1 = t[1 + 2 * i];
        if (x <= x1) {
            real x0 = t[2 * i - 1], y0 = t[2 * i], y1 = t[2 + 2 * i];
            return y0 + (y1 - y0) * (x - x0) / (x1 - x0);
        }
    }
    return t[2 * n];
}

// Slope of the table (see table) at x: that of the segment beyond x, 0
// outside the points or without a table.
HD real table_slope(const real *tab, real off, real x) {
    if (off < 0.0) return 0.0;
    const real *t = tab + (long)off;
    int n = (int)t[0];
    if (x < t[1]) return 0.0;
    for (int i = 1; i < n; i++) {
        real x0 = t[2 * i - 1], x1 = t[1 + 2 * i];
        if (x < x1) return (t[2 + 2 * i] - t[2 * i]) / (x1 - x0);
    }
    return 0.0;
}

// sin(x) for 0 <= x <= pi/2 by its Taylor series to the x^21 term (error
// below 2e-18), with only correctly rounded operations, so CPU and GPU agree
// bit for bit.
HD real sin_q(real x) {
    real x2 = x * x, p = 1.0;
    for (int k = 10; k >= 1; k--) p = 1.0 - x2 / (real)((2 * k) * (2 * k + 1)) * p;
    return x * p;
}

// The derived Mohr-Coulomb constants of a material row from its cohesion,
// friction, dilation and tension (as material_row on the host).
HD void mohr_constants(real *m) {
    real sf = sin_q(m[MAT_FRICTION]), sd = sin_q(m[MAT_DILATION]);
    real nphi = (1.0 + sf) / (1.0 - sf);
    real tmax = m[MAT_TENSION];
    if (m[MAT_FRICTION] > 0.0) tmax = fmin(tmax, m[MAT_COHESION] * sqrt(1.0 - sf * sf) / sf);
    m[MAT_NPHI] = nphi;
    m[MAT_RNPHI] = sqrt(nphi);
    m[MAT_NPSI] = (1.0 + sd) / (1.0 - sd);
    m[MAT_TMAX] = tmax;
    m[MAT_ALPHAP] = sqrt(1.0 + nphi * nphi) + nphi;
    m[MAT_SIGP] = tmax * nphi - 2.0 * m[MAT_COHESION] * sqrt(nphi);
}

// Return of principal stresses d (ascending, tension positive) to a
// Mohr-Coulomb line d0 - nphi d2 + sigc >= 0 (sigc = 2 c sqrt(nphi)) with
// tension cutoff ten - d2 >= 0 and shear flow npsi; a1 = K + 4G/3,
// a2 = K - 2G/3, alphap and sigp as MAT_ALPHAP and MAT_SIGP. Returns the
// state bits (0: elastic, d unchanged) and sets the increments of plastic
// shear strain (dks) and plastic tensile strain (dkt) when it yields.
HD int mc_return(real d[3], real a1, real a2, real nphi, real npsi, real sigc, real ten,
                 real alphap, real sigp, real *dks, real *dkt) {
    real fs = d[0] - d[2] * nphi + sigc;
    real ft = ten - d[2];
    if (fs >= 0.0 && ft >= 0.0) return 0;
    real h = d[2] - ten + alphap * (d[0] - sigp);
    if (fs < 0.0 && (h <= 0.0 || ft >= 0.0)) {
        real ls = fs / ((a1 - a2 * npsi) - (a2 - a1 * npsi) * nphi);
        d[0] -= ls * (a1 - a2 * npsi);
        d[1] -= ls * a2 * (1.0 - npsi);
        d[2] -= ls * (a2 - a1 * npsi);
        // Plastic strain ls (1, 0, -npsi) in the principal directions; the
        // shear hardening increment is sqrt(1/2 sum (e_i - e_mean)^2).
        real e1 = ls, e3 = -ls * npsi, em = (e1 + e3) / 3.0;
        *dks = sqrt(0.5 * ((e1 - em) * (e1 - em) + em * em + (e3 - em) * (e3 - em)));
        return ST_SHEAR_NOW;
    }
    real lt = ft / a1;
    d[0] += lt * a2;
    d[1] += lt * a2;
    d[2] += lt * a1;
    *dkt = -lt;
    return ST_TENSION_NOW;
}

// Stress from principal values d and principal directions v (rows).
HD void from_principal(real s[6], const real d[3], const real v[3][3]) {
    const int ia[6] = {0, 1, 2, 0, 1, 2};
    const int ib[6] = {0, 1, 2, 1, 2, 0};
    UNROLL for (int c = 0; c < 6; c++) {
        real acc = 0.0;
        UNROLL for (int k = 0; k < 3; k++) acc += d[k] * v[k][ia[c]] * v[k][ib[c]];
        s[c] = acc;
    }
}

// Mohr-Coulomb shear yield with tension cutoff, non-associated shear flow.
// Returns state bits for this increment, and the increments of plastic shear
// strain (dks) and plastic tensile strain (dkt).
HD int mc_correct(real s[6], const real *m, real *dks, real *dkt);

HD int mohr_coulomb(real s[6], const real de[6], const real *m, real *dks, real *dkt) {
    elastic_increment(s, de, m[MAT_BULK], m[MAT_SHEAR]);
    return mc_correct(s, m, dks, dkt);
}

// The Mohr-Coulomb correction of the trial stress s (see mohr_coulomb).
HD int mc_correct(real s[6], const real *m, real *dks, real *dkt) {
    *dks = 0.0;
    *dkt = 0.0;
    real K = m[MAT_BULK], G = m[MAT_SHEAR], coh = m[MAT_COHESION];
    real nphi = m[MAT_NPHI], rnphi = m[MAT_RNPHI], npsi = m[MAT_NPSI], ten = m[MAT_TMAX];

    // Gershgorin bounds on the principal stresses: if the yield functions
    // are positive even at the bounds, the increment is elastic.
    real r0 = fabs(s[3]) + fabs(s[5]), r1 = fabs(s[3]) + fabs(s[4]), r2 = fabs(s[4]) + fabs(s[5]);
    real lo = fmin(s[0] - r0, fmin(s[1] - r1, s[2] - r2));
    real hi = fmax(s[0] + r0, fmax(s[1] + r1, s[2] + r2));
    if (lo - hi * nphi + 2.0 * coh * rnphi >= 0.0 && ten - hi >= 0.0) return 0;

    real d[3], v[3][3];
    eig3(s, d, v);
    real a1 = K + 4.0 * G / 3.0, a2 = K - 2.0 * G / 3.0;
    int state = mc_return(d, a1, a2, nphi, npsi, 2.0 * coh * rnphi, ten, m[MAT_ALPHAP],
                          m[MAT_SIGP], dks, dkt);
    if (state) from_principal(s, d, v);
    return state;
}

// Natural logarithm of x > 0, and exp, with correctly rounded operations
// only (series after exact scaling by powers of 2), so CPU and GPU agree bit
// for bit; relative error a few units in the last place.
HD real log_q(real x) {
    int e;
    real m = frexp(x, &e); // x = m 2^e, 0.5 <= m < 1
    if (m < 0.70710678118654752440) {
        m *= 2.0;
        e -= 1;
    }
    real t = (m - 1.0) / (m + 1.0), t2 = t * t, p = 1.0 / 23.0;
    for (int k = 21; k >= 1; k -= 2) p = 1.0 / k + t2 * p; // atanh series
    return 2.0 * t * p + e * 0.69314718055994530942;
}

HD real exp_q(real y) {
    real k = rint(y * 1.44269504088896340736);
    real r = (y - k * 6.93147180369123816490e-01) - k * 1.90821492927058770002e-10;
    real p = 1.0;
    for (int n = 17; n >= 1; n--) p = 1.0 + r / n * p;
    return ldexp(p, (int)k);
}

HD real pow_q(real x, real a) { return exp_q(a * log_q(x)); }

// Generalized Hoek-Brown yield with tension cutoff and constant dilation.
// The envelope is replaced by its tangent Mohr-Coulomb line at the current
// minor principal stress; the tangent is refined at the returned stress, so
// the stress lands on the curved envelope.
HD int hoek_brown(real s[6], const real de[6], const real *m, real *dks, real *dkt) {
    *dks = 0.0;
    *dkt = 0.0;
    real K = m[MAT_BULK], G = m[MAT_SHEAR];
    elastic_increment(s, de, K, G);
    real ucs = m[MAT_HB_UCS], mb = m[MAT_HB_MB], hs = m[MAT_HB_S], ha = m[MAT_HB_A];
    real ten = m[MAT_TMAX], npsi = m[MAT_NPSI];
    real d[3], v[3][3];
    eig3(s, d, v);
    // Compression positive: sigma1 = -d0, sigma3 = -d2.
    real b = mb * (-d[2]) / ucs + hs;
    real fs = d[0] - d[2] + (b > 0.0 ? ucs * pow_q(b, ha) : 0.0);
    if (fs >= 0.0 && ten - d[2] >= 0.0) return 0;
    real a1 = K + 4.0 * G / 3.0, a2 = K - 2.0 * G / 3.0;
    real s3 = -d[2], out[3] = {d[0], d[1], d[2]};
    int state = 0;
    for (int it = 0; it < 4; it++) {
        // Tangent sigma1 = nphi sigma3 + sigc of the envelope at s3.
        real bb = fmax(mb * s3 / ucs + hs, 1e-9);
        real bp = pow_q(bb, ha - 1.0);
        real nphi = 1.0 + ha * mb * bp;
        real sigc = s3 + ucs * bb * bp - nphi * s3;
        real dd[3] = {d[0], d[1], d[2]}, eks = 0.0, ekt = 0.0;
        int st = mc_return(dd, a1, a2, nphi, npsi, sigc, ten, sqrt(1.0 + nphi * nphi) + nphi,
                           ten * nphi - sigc, &eks, &ekt);
        if (!st) break; // inside a later tangent: keep the earlier return
        state = st;
        out[0] = dd[0];
        out[1] = dd[1];
        out[2] = dd[2];
        *dks = eks;
        *dkt = ekt;
        if (st != ST_SHEAR_NOW) break;
        s3 = -dd[2];
    }
    if (state) from_principal(s, out, v);
    return state;
}

// Ubiquitous joints: a Mohr-Coulomb matrix with one weak plane (normal
// MAT_UJ_N*) of cohesion, friction, dilation and tensile strength MAT_UJ_*.
// The matrix is corrected first, then slip and opening on the plane, in a
// frame with the plane normal as third axis.
HD int ubiquitous_joint(real s[6], const real de[6], const real *m, real *dks, real *dkt) {
    int state = mohr_coulomb(s, de, m, dks, dkt);
    real K = m[MAT_BULK], G = m[MAT_SHEAR];
    real n[3] = {m[MAT_UJ_NX], m[MAT_UJ_NY], m[MAT_UJ_NZ]};
    real a[3] = {0.0, 0.0, 0.0};
    a[fabs(n[0]) < 0.9 ? 0 : 1] = 1.0;
    real an = a[0] * n[0] + a[1] * n[1] + a[2] * n[2];
    real e1[3] = {a[0] - an * n[0], a[1] - an * n[1], a[2] - an * n[2]};
    real l1 = sqrt(e1[0] * e1[0] + e1[1] * e1[1] + e1[2] * e1[2]);
    e1[0] /= l1;
    e1[1] /= l1;
    e1[2] /= l1;
    real R[3][3] = {{e1[0], e1[1], e1[2]},
                    {n[1] * e1[2] - n[2] * e1[1], n[2] * e1[0] - n[0] * e1[2], n[0] * e1[1] - n[1] * e1[0]},
                    {n[0], n[1], n[2]}};
    real S[3][3] = {{s[0], s[3], s[5]}, {s[3], s[1], s[4]}, {s[5], s[4], s[2]}};
    real L[3][3];
    UNROLL for (int i = 0; i < 3; i++)
        UNROLL for (int j = 0; j < 3; j++) {
            real acc = 0.0;
            UNROLL for (int k = 0; k < 3; k++)
                UNROLL for (int l = 0; l < 3; l++) acc += R[i][k] * S[k][l] * R[j][l];
            L[i][j] = acc;
        }
    real tau = sqrt(L[0][2] * L[0][2] + L[1][2] * L[1][2]);
    real cj = m[MAT_UJ_COHESION], tf = m[MAT_UJ_TANPHI], tp = m[MAT_UJ_TANPSI], tj = m[MAT_UJ_TENSION];
    real fs = tau + L[2][2] * tf - cj; // > 0: slip
    real ft = L[2][2] - tj;            // > 0: opening
    if (fs <= 0.0 && ft <= 0.0) return state;
    real a1 = K + 4.0 * G / 3.0, a2 = K - 2.0 * G / 3.0;
    // Between the slip and opening regions: the line through the corner of
    // the two yield lines, bisecting their normals.
    real h = tau - (cj - tj * tf) - (sqrt(1.0 + tf * tf) - tf) * (L[2][2] - tj);
    if (fs > 0.0 && (h > 0.0 || ft <= 0.0)) {
        real lam = fs / (G + a1 * tf * tp);
        real scale = tau > 0.0 ? (tau - G * lam) / tau : 0.0;
        L[0][2] *= scale;
        L[2][0] = L[0][2];
        L[1][2] *= scale;
        L[2][1] = L[1][2];
        L[2][2] -= a1 * lam * tp;
        L[0][0] -= a2 * lam * tp;
        L[1][1] -= a2 * lam * tp;
        state |= ST_JSHEAR_NOW;
    } else {
        real lt = ft / a1;
        L[2][2] -= a1 * lt;
        L[0][0] -= a2 * lt;
        L[1][1] -= a2 * lt;
        state |= ST_JTENSION_NOW;
    }
    UNROLL for (int i = 0; i < 3; i++)
        UNROLL for (int j = 0; j < 3; j++) {
            real acc = 0.0;
            UNROLL for (int k = 0; k < 3; k++)
                UNROLL for (int l = 0; l < 3; l++) acc += R[k][i] * L[k][l] * R[l][j];
            S[i][j] = acc;
        }
    s[0] = S[0][0];
    s[1] = S[1][1];
    s[2] = S[2][2];
    s[3] = S[0][1];
    s[4] = S[1][2];
    s[5] = S[2][0];
    return state;
}

// Drucker-Prager shear yield tau + qphi sigma - kphi <= 0 (tau = sqrt(J2),
// sigma the mean stress, tension positive) with flow potential tau + qpsi
// sigma and tension cutoff sigma <= MAT_TMAX. Between the two, the line
// through their corner bisecting their normals decides which applies.
// Returns the state bits, the increment of plastic shear strain (dks, the
// same measure as for Mohr-Coulomb: half the plastic multiplier) and of
// plastic volumetric tensile strain (dkt).
HD int drucker_prager(real s[6], const real de[6], const real *m, real *dks, real *dkt) {
    *dks = 0.0;
    *dkt = 0.0;
    real K = m[MAT_BULK], G = m[MAT_SHEAR];
    elastic_increment(s, de, K, G);
    real qphi = m[MAT_DP_QPHI], kphi = m[MAT_DP_KPHI], qpsi = m[MAT_DP_QPSI], ten = m[MAT_TMAX];
    real sm = (s[0] + s[1] + s[2]) / 3.0;
    real d[6] = {s[0] - sm, s[1] - sm, s[2] - sm, s[3], s[4], s[5]};
    real tau = sqrt(0.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2]) + d[3] * d[3] + d[4] * d[4] + d[5] * d[5]);
    real fs = tau + qphi * sm - kphi, ft = sm - ten;
    if (fs <= 0.0 && ft <= 0.0) return 0;
    real h = tau - (kphi - qphi * ten) - (sqrt(1.0 + qphi * qphi) - qphi) * (sm - ten);
    real r = 1.0;
    int state;
    if (fs > 0.0 && (h > 0.0 || ft <= 0.0)) {
        real l = fs / (G + K * qphi * qpsi);
        sm -= K * qpsi * l;
        real tn = fmax(kphi - qphi * sm, 0.0);
        r = tau > 0.0 ? tn / tau : 0.0;
        *dks = 0.5 * l;
        state = ST_SHEAR_NOW;
    } else {
        *dkt = ft / K;
        sm = ten;
        state = ST_TENSION_NOW;
    }
    UNROLL for (int c = 0; c < 6; c++) s[c] = (c < 3 ? sm : 0.0) + r * d[c];
    return state;
}

// Burgers creep: Kelvin (shear modulus MAT_BU_KSHEAR, viscosity
// MAT_BU_KVISC) and Maxwell (MAT_SHEAR, MAT_BU_MVISC) bodies in series in
// shear, elastic in volume (MAT_BULK), over the creep time step cdt by the
// trapezoidal rule; a viscosity of 0 leaves that dashpot out. ek0 is the
// strain of the Kelvin body at the start of the step. With MAT_CR_PLASTIC,
// Mohr-Coulomb yield corrects the stress (state bits and plastic strains as
// mohr_coulomb). The new Kelvin strain, from the final stress, goes to ek1.
HD int burgers(real s[6], const real de[6], const real *m, const real ek0[6], real cdt,
               real ek1[6], real *dks, real *dkt) {
    *dks = 0.0;
    *dkt = 0.0;
    real K = m[MAT_BULK], GM = m[MAT_SHEAR], GK = m[MAT_BU_KSHEAR];
    real hk = m[MAT_BU_KVISC], hm = m[MAT_BU_MVISC];
    real A = 1.0, B = 1.0, xk = 0.0, xm = 0.0;
    if (hk > 0.0) {
        real r = GK * cdt / (2.0 * hk);
        A = 1.0 + r;
        B = 1.0 - r;
        xk = cdt / (4.0 * hk * A);
    }
    if (hm > 0.0) xm = cdt / (4.0 * hm);
    real X = xk + xm, c0 = 0.5 / GM;
    real tr = de[0] + de[1] + de[2];
    real sm = (s[0] + s[1] + s[2]) / 3.0, smn = sm + K * tr;
    real so[6];
    UNROLL for (int c = 0; c < 6; c++) {
        so[c] = c < 3 ? s[c] - sm : s[c];
        real e = c < 3 ? de[c] - tr / 3.0 : de[c];
        real sn = (e - (B - A) / A * ek0[c] + so[c] * (c0 - X)) / (c0 + X);
        s[c] = (c < 3 ? smn : 0.0) + sn;
    }
    int state = m[MAT_CR_PLASTIC] > 0.0 ? mc_correct(s, m, dks, dkt) : 0;
    real sf = (s[0] + s[1] + s[2]) / 3.0;
    UNROLL for (int c = 0; c < 6; c++) {
        real sn = c < 3 ? s[c] - sf : s[c];
        ek1[c] = hk > 0.0 ? (B * ek0[c] + cdt / (4.0 * hk) * (sn + so[c])) / A : 0.0;
    }
    return state;
}

// Power-law creep: deviatoric creep strain rate 3/2 A q^(n-1) S (q the von
// Mises stress, S the stress deviator; uniaxial rate A q^n) over the creep
// time step cdt, backward in S with q^(n-1) from the start of the step;
// elastic in volume. With MAT_CR_PLASTIC, Mohr-Coulomb yield follows.
HD int power_creep(real s[6], const real de[6], const real *m, real cdt, real *dks, real *dkt) {
    *dks = 0.0;
    *dkt = 0.0;
    real K = m[MAT_BULK], G = m[MAT_SHEAR], A = m[MAT_PW_A], n = m[MAT_PW_N];
    real tr = de[0] + de[1] + de[2];
    real sm = (s[0] + s[1] + s[2]) / 3.0;
    real d[6] = {s[0] - sm, s[1] - sm, s[2] - sm, s[3], s[4], s[5]};
    real q = sqrt(1.5 * (d[0] * d[0] + d[1] * d[1] + d[2] * d[2] + 2.0 * (d[3] * d[3] + d[4] * d[4] + d[5] * d[5])));
    real f = 0.0;
    if (cdt > 0.0 && A > 0.0 && q > 0.0) f = 3.0 * G * A * cdt * (n == 1.0 ? 1.0 : pow_q(q, n - 1.0));
    UNROLL for (int c = 0; c < 6; c++) {
        real e = c < 3 ? de[c] - tr / 3.0 : de[c];
        s[c] = (c < 3 ? sm + K * tr : 0.0) + (d[c] + 2.0 * G * e) / (1.0 + f);
    }
    return m[MAT_CR_PLASTIC] > 0.0 ? mc_correct(s, m, dks, dkt) : 0;
}

// Volumetric cap of the double-yield model: the mean pressure p
// (compression positive) stays at most the cap pressure, which hardens with
// the plastic volumetric strain (the table at tab + MAT_DY_CAP, from the
// zone's strain ev at the start of the step). Associated (volumetric) flow;
// returns ST_CAP_NOW when the cap yields and its plastic volumetric strain
// increment in dkv.
HD int cap_return(real s[6], const real *m, const real *tab, real ev, real *dkv) {
    real K = m[MAT_BULK], off = m[MAT_DY_CAP];
    real p = -(s[0] + s[1] + s[2]) / 3.0;
    if (p <= table(tab, off, ev, 0.0)) return 0;
    real d = 0.0;
    for (int it = 0; it < 4; it++) {
        real x = ev + d;
        d += (p - K * d - table(tab, off, x, 0.0)) / (K + fmax(table_slope(tab, off, x), 0.0));
    }
    d = fmax(d, 0.0);
    s[0] += K * d;
    s[1] += K * d;
    s[2] += K * d;
    *dkv += d;
    return ST_CAP_NOW;
}

// Modified Cam-clay for one tetrahedron: bulk modulus v p / kappa (between
// MAT_BULK * 1e-6 and MAT_BULK), shear modulus from Poisson's ratio, yield
// q^2 + M^2 p (p - pc) <= 0 (p mean pressure, compression positive; q von
// Mises stress) with associated flow and hardening dpc / pc = v dev_p /
// (lambda - kappa). v and pc are the zone's specific volume and
// preconsolidation pressure at the start of the step. Returns the state
// bits and the increments of plastic deviatoric strain (dkq) and plastic
// volumetric strain (dkv, compaction positive).
HD int cam_clay(real s[6], const real de[6], const real *m, real v, real pc, real *dkq,
                real *dkv) {
    *dkq = 0.0;
    *dkv = 0.0;
    real lam = m[MAT_CC_LAMBDA], kap = m[MAT_CC_KAPPA], M2 = m[MAT_CC_M] * m[MAT_CC_M];
    real nu = m[MAT_CC_NU], kmax = m[MAT_BULK];
    real p = -(s[0] + s[1] + s[2]) / 3.0;
    real K = fmin(fmax(v * p / kap, kmax * 1e-6), kmax);
    real G = 1.5 * K * (1.0 - 2.0 * nu) / (1.0 + nu);
    elastic_increment(s, de, K, G);
    p = -(s[0] + s[1] + s[2]) / 3.0;
    real dev[6] = {s[0] + p, s[1] + p, s[2] + p, s[3], s[4], s[5]};
    real q = sqrt(1.5 * (dev[0] * dev[0] + dev[1] * dev[1] + dev[2] * dev[2] +
                         2.0 * (dev[3] * dev[3] + dev[4] * dev[4] + dev[5] * dev[5])));
    real f = q * q + M2 * p * (p - pc);
    if (f <= 0.0) return 0;
    real q0 = q, ev = 0.0, eq = 0.0, hc = v / (lam - kap);
    for (int it = 0; it < 3; it++) {
        // Linearized consistency at the current stress and hardened pc.
        real pcc = pc * (1.0 + hc * ev);
        real fp = M2 * (2.0 * p - pcc), fq = 2.0 * q;
        real H = K * fp * fp + 3.0 * G * fq * fq;
        real Hh = H + M2 * p * pcc * hc * fp;
        real l = f / (Hh > 1e-3 * H ? Hh : H);
        ev += l * fp;
        eq += l * fq;
        p -= K * l * fp;
        q = fmax(q - 3.0 * G * l * fq, 0.0);
        f = q * q + M2 * p * (p - pc * (1.0 + hc * ev));
    }
    real r = q0 > 0.0 ? q / q0 : 0.0;
    UNROLL for (int c = 0; c < 6; c++) s[c] = (c < 3 ? -p : 0.0) + r * dev[c];
    *dkq = eq;
    *dkv = ev;
    return ST_SHEAR_NOW;
}

// Cam-clay state of a zone that has none yet: preconsolidation pressure at
// least that of the yield surface through the zone's mean stress, and the
// specific volume of the swelling line through it from the normal
// consolidation line.
HD void cam_clay_start(int z, int type, const real *m, const real *zsig, real *zv) {
    int nt = zt_overlays(type) * zt_tets(type);
    real sm[6] = {0, 0, 0, 0, 0, 0};
    for (int t = 0; t < nt; t++)
        for (int c = 0; c < 6; c++) sm[c] += zsig[((long)z * MAX_TETS + t) * 6 + c] / nt;
    real p = -(sm[0] + sm[1] + sm[2]) / 3.0;
    real d0 = sm[0] + p, d1 = sm[1] + p, d2 = sm[2] + p;
    real q2 = 1.5 * (d0 * d0 + d1 * d1 + d2 * d2 + 2.0 * (sm[3] * sm[3] + sm[4] * sm[4] + sm[5] * sm[5]));
    real M2 = m[MAT_CC_M] * m[MAT_CC_M];
    real pc = m[MAT_CC_PC0];
    if (p > 0.0) pc = fmax(pc, p + q2 / (M2 * p));
    real v = m[MAT_CC_VL] - m[MAT_CC_LAMBDA] * log_q(pc / m[MAT_CC_P1]);
    if (p > 0.0) v += m[MAT_CC_KAPPA] * log_q(pc / p);
    zv[ZV_PC] = pc;
    zv[ZV_VOLUME] = v;
}

// Stress update of one tetrahedron for the models other than elastic:
// returns the state bits; inc receives the increments of plastic shear,
// tensile and volumetric strain and (Burgers) the new Kelvin strain (6).
NOINLINE int plastic_update(int model, real s[6], const real de[6], const real *m,
                            const real *tab, const real *hist, real cdt, real inc[9]) {
    real eks = 0.0, ekt = 0.0, ekv = 0.0;
    int state;
    if (model == M_HOEK)
        state = hoek_brown(s, de, m, &eks, &ekt);
    else if (model == M_UBIQUITOUS)
        state = ubiquitous_joint(s, de, m, &eks, &ekt);
    else if (model == M_CAMCLAY)
        state = cam_clay(s, de, m, hist[ZV_VOLUME], hist[ZV_PC], &eks, &ekv);
    else if (model == M_DRUCKER)
        state = drucker_prager(s, de, m, &eks, &ekt);
    else if (model == M_BURGERS)
        state = burgers(s, de, m, hist + ZV_KELVIN, cdt, inc + 3, &eks, &ekt);
    else if (model == M_POWER)
        state = power_creep(s, de, m, cdt, &eks, &ekt);
    else {
        state = mohr_coulomb(s, de, m, &eks, &ekt);
        if (model == M_DOUBLE) state |= cap_return(s, m, tab, hist[ZV_VOLUME], &ekv);
    }
    inc[0] = eks;
    inc[1] = ekt;
    inc[2] = ekv;
    return state;
}

// Pore pressure of a zone: the mean of its grid points' values.
HD real zone_pore_pressure(int z, int type, const int *znodes, const real *pp) {
    int nn = zt_nodes(type);
    real p = 0.0;
    for (int c = 0; c < nn; c++) p += pp[znodes[8 * (long)z + c]];
    return p / nn;
}

// Pore pressure acting on the skeleton of a zone (Bishop, with the
// saturation as effective stress parameter): the mean over its grid points
// of p, or S p where p is a suction (negative).
HD real zone_water_pressure(int z, int type, const int *znodes, const real *pp, const real *sat) {
    int nn = zt_nodes(type);
    real p = 0.0;
    for (int c = 0; c < nn; c++) {
        long n = znodes[8 * (long)z + c];
        p += pp[n] < 0.0 ? sat[n] * pp[n] : pp[n];
    }
    return p / nn;
}

// One mechanical step for a zone of shape TYPE: strain increments from
// grid-point velocities, mixed discretization, constitutive update, and
// corner forces (written to out). Stresses in zsig are effective stresses;
// the forces come from the total stress, with pore pressure pz (compression
// positive), plus the viscous stress beta D (strain rate) of
// stiffness-proportional damping (beta 0: none). hist is the zone's history
// variables;
// acc receives the zone averages of the plastic shear, tensile and
// volumetric strain increments, of the volumetric strain increment, and
// (Burgers creep) of the new strain of the Kelvin body (6) or (Finn) of the
// strain increment (6). cdt is the creep
// time step (0: no creep). With large (large strain) the stress of each
// tetrahedron first turns with its spin W = (L - L^T) / 2 over the step
// (Jaumann rate): s += (W s - s W) dt.
template <int TYPE>
HD int zone_step(int z, const int *znodes, const real *m, int model, const real *tab,
                 const real *pos, const real *vel, real pz, real beta, real *zsig, real *out,
                 real dt, const real *hist, real acc[10], int large, real eth, real cdt) {
    const int NN = Shape<TYPE>::NN, NOV = Shape<TYPE>::NOV, NT = Shape<TYPE>::NT;
    real zp[NN][3], zv[NN][3], f[NN][3];
    UNROLL for (int c = 0; c < NN; c++) {
        long n = znodes[8 * (long)z + c];
        UNROLL for (int a = 0; a < 3; a++) {
            zp[c][a] = pos[3 * n + a];
            zv[c][a] = vel[3 * n + a];
            f[c][a] = 0.0;
        }
    }
    int state = 0;
    const real wov = 1.0 / NOV;
    real ks = 0.0, kt = 0.0, kv = 0.0, ev = 0.0, vz = 0.0;
    real kel[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    UNROLL for (int ov = 0; ov < NOV; ov++) {
        real de[NT][6], vol[NT], gr[NT][4][3], spin[NT][3];
        real vsum = 0.0, evsum = 0.0;
        UNROLL for (int t = 0; t < NT; t++) {
            real p[4][3];
            UNROLL for (int k = 0; k < 4; k++)
                UNROLL for (int a = 0; a < 3; a++) p[k][a] = zp[tet_node(TYPE, ov, t, k)][a];
            vol[t] = tet_gradients(p, gr[t]);
            real L[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
            UNROLL for (int k = 0; k < 4; k++) {
                const int c = tet_node(TYPE, ov, t, k);
                UNROLL for (int a = 0; a < 3; a++)
                    UNROLL for (int b = 0; b < 3; b++) L[a][b] += zv[c][a] * gr[t][k][b];
            }
            de[t][0] = L[0][0] * dt;
            de[t][1] = L[1][1] * dt;
            de[t][2] = L[2][2] * dt;
            de[t][3] = 0.5 * (L[0][1] + L[1][0]) * dt;
            de[t][4] = 0.5 * (L[1][2] + L[2][1]) * dt;
            de[t][5] = 0.5 * (L[2][0] + L[0][2]) * dt;
            spin[t][0] = 0.5 * (L[0][1] - L[1][0]) * dt;
            spin[t][1] = 0.5 * (L[1][2] - L[2][1]) * dt;
            spin[t][2] = 0.5 * (L[2][0] - L[0][2]) * dt;
            vsum += vol[t];
            evsum += vol[t] * (de[t][0] + de[t][1] + de[t][2]);
        }
        real evavg = evsum / vsum;
        UNROLL for (int t = 0; t < NT; t++) {
            // (Less the thermal strain eth of each direction.)
            real corr = (evavg - (de[t][0] + de[t][1] + de[t][2])) / 3.0 - eth;
            de[t][0] += corr;
            de[t][1] += corr;
            de[t][2] += corr;
            real *gs = zsig + ((long)z * MAX_TETS + ov * NT + t) * 6;
            real s[6];
            UNROLL for (int c = 0; c < 6; c++) s[c] = gs[c];
            if (large) rotate_stress(s, spin[t]);
            real V = vol[t] * wov;
            if (model == M_ELASTIC) {
                elastic_increment(s, de[t], m[MAT_BULK], m[MAT_SHEAR]);
            } else {
                real inc[9];
                state |= plastic_update(model, s, de[t], m, tab, hist, cdt, inc);
                ks += V * inc[0];
                kt += V * inc[1];
                kv += V * inc[2];
                if (model == M_BURGERS)
                    UNROLL for (int c = 0; c < 6; c++) kel[c] += V * inc[3 + c];
                if (model == M_FINN)
                    UNROLL for (int c = 0; c < 6; c++) kel[c] += V * de[t][c];
            }
            ev += V * (de[t][0] + de[t][1] + de[t][2]);
            vz += V;
            UNROLL for (int c = 0; c < 6; c++) gs[c] = s[c];
            s[0] -= pz;
            s[1] -= pz;
            s[2] -= pz;
            if (beta > 0.0) {
                real b = beta / dt, G = m[MAT_SHEAR];
                real lv = (m[MAT_BULK] - 2.0 * G / 3.0) * (de[t][0] + de[t][1] + de[t][2]);
                UNROLL for (int c = 0; c < 6; c++) s[c] += b * ((c < 3 ? lv : 0.0) + 2.0 * G * de[t][c]);
            }
            UNROLL for (int k = 0; k < 4; k++) {
                const int c = tet_node(TYPE, ov, t, k);
                const real *g = gr[t][k];
                f[c][0] -= V * (s[0] * g[0] + s[3] * g[1] + s[5] * g[2]);
                f[c][1] -= V * (s[3] * g[0] + s[1] * g[1] + s[4] * g[2]);
                f[c][2] -= V * (s[5] * g[0] + s[4] * g[1] + s[2] * g[2]);
            }
        }
    }
    UNROLL for (int c = 0; c < NN; c++) {
        out[4 * c + 0] = f[c][0];
        out[4 * c + 1] = f[c][1];
        out[4 * c + 2] = f[c][2];
        out[4 * c + 3] = sqrt(f[c][0] * f[c][0] + f[c][1] * f[c][1] + f[c][2] * f[c][2]);
    }
    real w = vz > 0.0 ? 1.0 / vz : 0.0;
    acc[0] = ks * w;
    acc[1] = kt * w;
    acc[2] = kv * w;
    acc[3] = ev * w;
    UNROLL for (int c = 0; c < 6; c++) acc[4 + c] = kel[c] * w;
    return state;
}

// Finn: the deviatoric part of the zone's strain increment de adds to the
// deviatoric strain e since the last reversal, at the distance r = sqrt(2
// e : e) from it (simple shear gamma_xy: r = gamma). A reversal: r comes
// back below its largest value, r_max, by more than FINN_BACK of it (so
// that rounding errors cannot reverse a strain that stays). The half cycle
// had the amplitude g = r_max / 2 and compacts the zone by half of Byrne's
// increment per cycle, C1 g exp(-C2 evd / g) (returned; 0 without a
// reversal); the next half cycle starts at the turning point on the line
// back from e.
#define FINN_BACK 0.01
HD real finn_cycle(const real *m, real *zv, const real de[6]) {
    real mean = (de[0] + de[1] + de[2]) / 3.0;
    real *e = zv + ZV_FN_STRAIN;
    real ee = 0.0;
    for (int c = 0; c < 6; c++) {
        e[c] += c < 3 ? de[c] - mean : de[c];
        ee += (c < 3 ? 1.0 : 2.0) * e[c] * e[c];
    }
    real r = sqrt(2.0 * ee), top = zv[ZV_FN_PEAK];
    if (r >= (1.0 - FINN_BACK) * top) {
        zv[ZV_FN_PEAK] = fmax(r, top);
        return 0.0;
    }
    real g = 0.5 * top, evd = zv[ZV_FN_VOLUME];
    real inc = 0.5 * m[MAT_FN_C1] * g * exp_q(-m[MAT_FN_C2] * evd / g);
    zv[ZV_FN_VOLUME] = evd + inc;
    real back = r > 0.0 ? 1.0 - top / r : 0.0;
    for (int c = 0; c < 6; c++) e[c] *= back;
    zv[ZV_FN_PEAK] = top - r;
    return inc;
}

// pp: grid-point pore pressures, or null for a model without pore water;
// beta: stiffness-proportional damping (0: none); large: large strain (see
// zone_step); temp: grid-point temperatures, or null for a model without
// thermal expansion, and ztemp the zone temperatures the stresses last saw
// (the change strains the zone by the expansion coefficient times it); cdt:
// the creep time step (0: creep models respond elastically); dynamic: a
// dynamic stage, whose steps are real time (only there do Finn materials
// count cycles of shear strain: the steps of a static solution are no
// loading history).
HD void zone_update(int z, const int *ztype, const int *znodes, const int *zmat,
                    const real *mat, const real *tab, const real *pos, const real *vel,
                    const real *pp, real beta, real *zsig, int *zstate, real *zvar, real *zf,
                    real dt, int large, int dynamic, const real *temp, real *ztemp, real cdt,
                    const real *sat) {
    real *out = zf + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) out[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    int model = (int)m[MAT_MODEL];
    int past = zstate[z] & ST_PAST;
    if (model == M_NULL) {
        zstate[z] = past;
        // (A zone filled later starts from the temperature it has then.)
        if (temp) ztemp[z] = zone_pore_pressure(z, ztype[z], znodes, temp);
        return;
    }
    real *zv = zvar + (long)z * ZV_STRIDE;
    real row[MAT_STRIDE];
    if (model == M_SOFTENING || model == M_DOUBLE) {
        // Properties at the zone's accumulated plastic strains.
        for (int k = 0; k < MAT_STRIDE; k++) row[k] = m[k];
        row[MAT_COHESION] = table(tab, m[MAT_TAB_COHESION], zv[ZV_SHEAR], m[MAT_COHESION]);
        row[MAT_FRICTION] = table(tab, m[MAT_TAB_FRICTION], zv[ZV_SHEAR], m[MAT_FRICTION]);
        row[MAT_DILATION] = table(tab, m[MAT_TAB_DILATION], zv[ZV_SHEAR], m[MAT_DILATION]);
        row[MAT_TENSION] = table(tab, m[MAT_TAB_TENSION], zv[ZV_TENSION], m[MAT_TENSION]);
        mohr_constants(row);
        m = row;
        if (model == M_SOFTENING) model = M_MOHR;
    }
    if (model == M_CAMCLAY && zv[ZV_VOLUME] == 0.0) cam_clay_start(z, ztype[z], m, zsig, zv);
    real pz = pp ? zone_water_pressure(z, ztype[z], znodes, pp, sat) : 0.0;
    real eth = 0.0;
    if (temp) {
        real tz = zone_pore_pressure(z, ztype[z], znodes, temp);
        eth = m[MAT_EXPANSION] * (tz - ztemp[z]);
        ztemp[z] = tz;
    }
    int state;
    real acc[10];
    switch (ztype[z]) {
    case ZT_HEX: state = zone_step<ZT_HEX>(z, znodes, m, model, tab, pos, vel, pz, beta, zsig, out, dt, zv, acc, large, eth, cdt); break;
    case ZT_TET: state = zone_step<ZT_TET>(z, znodes, m, model, tab, pos, vel, pz, beta, zsig, out, dt, zv, acc, large, eth, cdt); break;
    case ZT_WEDGE: state = zone_step<ZT_WEDGE>(z, znodes, m, model, tab, pos, vel, pz, beta, zsig, out, dt, zv, acc, large, eth, cdt); break;
    default: state = zone_step<ZT_PYRAMID>(z, znodes, m, model, tab, pos, vel, pz, beta, zsig, out, dt, zv, acc, large, eth, cdt); break;
    }
    zv[ZV_SHEAR] += acc[0];
    zv[ZV_TENSION] += acc[1];
    if (model == M_BURGERS)
        for (int c = 0; c < 6; c++) zv[ZV_KELVIN + c] = acc[4 + c];
    if (model == M_DOUBLE) {
        zv[ZV_VOLUME] += acc[2];
        zv[ZV_PC] = table(tab, m[MAT_DY_CAP], zv[ZV_VOLUME], 0.0);
    }
    if (model == M_CAMCLAY) {
        real v = zv[ZV_VOLUME];
        zv[ZV_PC] *= exp_q(v * acc[2] / (m[MAT_CC_LAMBDA] - m[MAT_CC_KAPPA]));
        zv[ZV_VOLUME] = v * (1.0 + acc[3]);
    }
    if (model == M_FINN && dynamic) {
        // The compaction strains the zone like a cooling, a third in each
        // direction: at constant volume the mean stress falls by K inc.
        real inc = finn_cycle(m, zv, acc + 4);
        int nt = zt_overlays(ztype[z]) * zt_tets(ztype[z]);
        for (int t = 0; t < nt && inc > 0.0; t++)
            for (int c = 0; c < 3; c++) zsig[((long)z * MAX_TETS + t) * 6 + c] += m[MAT_BULK] * inc;
    }
    if (state & ST_SHEAR_NOW) past |= ST_SHEAR_PAST;
    if (state & ST_TENSION_NOW) past |= ST_TENSION_PAST;
    if (state & ST_JSHEAR_NOW) past |= ST_JSHEAR_PAST;
    if (state & ST_JTENSION_NOW) past |= ST_JTENSION_PAST;
    if (state & ST_CAP_NOW) past |= ST_CAP_PAST;
    zstate[z] = past | state;
}

// Fluid flow. Grid points carry the pore pressure p and the saturation s.
// Darcy's law in each tetrahedron, q = -k (grad p - rho_w g), gives each
// corner the inflow V grad N . q (volume per unit time). Upstream weighting
// of the relative permeability kr = s^2 (3 - 2 s) (or that of the
// material's retention curve): the corners that give water give kr of
// their own saturation times their share, and the corners that receive
// share what is given, so a dry grid point gives nothing and each
// tetrahedron conserves the water. Inflows go to out[4c], their magnitudes
// to out[4c + 3] (for the flow ratio), and the corner's conductance with
// the relative permeability that weights its flow to out[4c + 1] (the
// pseudo time step of steady unsaturated flow).
HD real relative_permeability(real s) { return s * s * (3.0 - 2.0 * s); }

// van Genuchten retention: effective saturation at suction psi, the
// suction of effective saturation se, and the Mualem relative
// permeability.
HD real vg_saturation(real psi, real alpha, real n) {
    if (psi <= 0.0) return 1.0;
    return pow_q(1.0 + pow_q(alpha * psi, n), 1.0 / n - 1.0);
}

HD real vg_suction(real se, real alpha, real n) {
    if (se >= 1.0) return 0.0;
    real x = pow_q(se, -n / (n - 1.0)) - 1.0;
    return x > 0.0 ? pow_q(x, 1.0 / n) / alpha : 0.0;
}

HD real vg_permeability(real se, real n) {
    if (se >= 1.0) return 1.0;
    if (se <= 0.0) return 0.0;
    real m = 1.0 - 1.0 / n;
    real t = 1.0 - pow_q(1.0 - pow_q(se, 1.0 / m), m);
    return sqrt(se) * t * t;
}

HD void zone_flow(int z, const int *ztype, const int *znodes, const int *zmat,
                  const real *mat, const real *pos, const real *pp, const real *sat,
                  real wx, real wy, real wz, real *zf) {
    real *o = zf + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    real k = m[MAT_MOBILITY];
    if ((int)m[MAT_MODEL] == M_NULL || k <= 0.0) return;
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3], zpp[8], kr[8];
    real alpha = m[MAT_RET_ALPHA], vn = m[MAT_RET_N], sr = m[MAT_RET_SR];
    for (int c = 0; c < nn; c++) {
        long n = znodes[8 * (long)z + c];
        for (int a = 0; a < 3; a++) zp[c][a] = pos[3 * n + a];
        zpp[c] = pp[n];
        kr[c] = alpha > 0.0 ? vg_permeability((sat[n] - sr) / (1.0 - sr), vn)
                            : relative_permeability(sat[n]);
    }
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            real d[3] = {-wx, -wy, -wz};
            int c[4];
            for (int j = 0; j < 4; j++) {
                c[j] = tet_node(type, ov, t, j);
                for (int a = 0; a < 3; a++) d[a] += zpp[c[j]] * g[j][a];
            }
            real u[4], given = 0.0, total = 0.0;
            for (int i = 0; i < 4; i++) {
                u[i] = -V * k * (g[i][0] * d[0] + g[i][1] * d[1] + g[i][2] * d[2]);
                if (u[i] < 0.0) {
                    given -= kr[c[i]] * u[i];
                    total -= u[i];
                }
            }
            real share = total > 0.0 ? given / total : 0.0;
            for (int i = 0; i < 4; i++) {
                // The conductance of the corner with the relative
                // permeability that weights its flow (absolute row sum).
                real rs = 0.0;
                for (int j = 0; j < 4; j++) rs += fabs(g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2]);
                o[4 * c[i] + 1] += V * k * rs * (u[i] < 0.0 || total <= 0.0 ? kr[c[i]] : share);
                if (total <= 0.0) continue;
                real q = u[i] < 0.0 ? kr[c[i]] * u[i] : share * u[i];
                o[4 * c[i]] += q;
                o[4 * c[i] + 3] += fabs(q);
            }
        }
}

// Per-corner flow conductance (the absolute row sums of the conductance
// matrix, for the time step), pore volume, and the largest inflow or
// outflow that the weight of the water (w = rho_w g) can drive, of zone z:
// out[4c], out[4c + 1] and out[4c + 2].
HD void zone_fluid(int z, const int *ztype, const int *znodes, const int *zmat,
                   const real *mat, const real *pos, real wx, real wy, real wz, real *out) {
    real *o = out + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    if ((int)m[MAT_MODEL] == M_NULL) return;
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3];
    for (int c = 0; c < nn; c++)
        for (int a = 0; a < 3; a++) zp[c][a] = pos[3 * (long)znodes[8 * (long)z + c] + a];
    real k = m[MAT_MOBILITY] > 0.0 ? m[MAT_MOBILITY] : 0.0;
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            for (int i = 0; i < 4; i++) {
                int c = tet_node(type, ov, t, i);
                real rs = 0.0;
                for (int j = 0; j < 4; j++)
                    rs += fabs(g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2]);
                o[4 * c] += V * k * rs;
                o[4 * c + 1] += 0.25 * V * m[MAT_POROSITY];
                o[4 * c + 2] += V * k * fabs(g[i][0] * wx + g[i][1] * wy + g[i][2] * wz);
            }
        }
}

// Volume of water the skeleton of zone z expels in a mechanical step
// (velocities vel, step dt): minus the zone's volumetric strain increment
// times each corner's volume share, into out[4c] (magnitude out[4c + 3]).
HD void zone_volume(int z, const int *ztype, const int *znodes, const int *zmat,
                    const real *mat, const real *pos, const real *vel, real dt, real *zf) {
    real *o = zf + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    if ((int)m[MAT_MODEL] == M_NULL) return;
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3], zv[8][3];
    for (int c = 0; c < nn; c++) {
        long n = znodes[8 * (long)z + c];
        for (int a = 0; a < 3; a++) {
            zp[c][a] = pos[3 * n + a];
            zv[c][a] = vel[3 * n + a];
        }
    }
    real vsum = 0.0, evsum = 0.0, share[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            real div = 0.0;
            for (int j = 0; j < 4; j++) {
                int c = tet_node(type, ov, t, j);
                div += zv[c][0] * g[j][0] + zv[c][1] * g[j][1] + zv[c][2] * g[j][2];
                share[c] += 0.25 * V;
            }
            vsum += V;
            evsum += V * div * dt;
        }
    real ev = evsum / vsum;
    for (int c = 0; c < nn; c++) {
        o[4 * c] = -ev * share[c];
        o[4 * c + 3] = fabs(o[4 * c]);
    }
}

// Heat conduction (Fourier's law) in each tetrahedron, q = -k grad T: the
// heat flowing into each corner, V grad N . (-q), goes to out[4c], its
// magnitude to out[4c + 3] (for the heat ratio).
HD void zone_heat(int z, const int *ztype, const int *znodes, const int *zmat, const real *mat,
                  const real *pos, const real *temp, real *zf) {
    real *o = zf + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    real k = m[MAT_CONDUCTIVITY];
    if ((int)m[MAT_MODEL] == M_NULL || k <= 0.0) return;
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3], zt[8];
    for (int c = 0; c < nn; c++) {
        long n = znodes[8 * (long)z + c];
        for (int a = 0; a < 3; a++) zp[c][a] = pos[3 * n + a];
        zt[c] = temp[n];
    }
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            real d[3] = {0.0, 0.0, 0.0};
            int c[4];
            for (int j = 0; j < 4; j++) {
                c[j] = tet_node(type, ov, t, j);
                for (int a = 0; a < 3; a++) d[a] += zt[c[j]] * g[j][a];
            }
            for (int i = 0; i < 4; i++) {
                real q = -V * k * (g[i][0] * d[0] + g[i][1] * d[1] + g[i][2] * d[2]);
                o[4 * c[i]] += q;
                o[4 * c[i] + 3] += fabs(q);
            }
        }
}

// Per-corner heat conductance (the absolute row sums of the conductance
// matrix, for the time step), heat capacity and volume of zone z: out[4c],
// out[4c + 1] and out[4c + 2].
HD void zone_heat_capacity(int z, const int *ztype, const int *znodes, const int *zmat,
                           const real *mat, const real *pos, real *out) {
    real *o = out + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    if ((int)m[MAT_MODEL] == M_NULL) return;
    real k = m[MAT_CONDUCTIVITY], cap = m[MAT_HEAT_CAPACITY];
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3];
    for (int c = 0; c < nn; c++)
        for (int a = 0; a < 3; a++) zp[c][a] = pos[3 * (long)znodes[8 * (long)z + c] + a];
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            for (int i = 0; i < 4; i++) {
                int c = tet_node(type, ov, t, i);
                real r = 0.0;
                for (int j = 0; j < 4; j++)
                    r += fabs(V * k * (g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2]));
                o[4 * c] += r;
                o[4 * c + 1] += 0.25 * V * cap;
                o[4 * c + 2] += 0.25 * V;
            }
        }
}

HD void node_flow_q(long n, real *pp, real *sat, real Q, real D, real a, real b, int pf,
                    const real *ret, int steady, real *u);

// Temperature of grid point n from its heat sum: the conduction inflow
// fsum[4n], the applied heat qext[n] (fluxes and sources) and convection
// hconv[n] (tinf[n] - T). T changes by ta[n] times that (dt / heat
// capacity, or a local pseudo step in steady state); fixed (tfix) and
// non-conducting (ta 0) grid points keep theirs. unb[n] is the net heat
// where the grid point is free, fsum[4n + 3] adds the applied magnitudes.
// With tw (null: none), the pore water feels the temperature change:
// the water tw[n] dT expands into the pores without draining (as an
// undrained step of node_flow with ua, ub, pfix and ret).
HD void node_heat(long n, real *temp, real *fsum, const real *ta, const real *qext,
                  const real *hconv, const real *tinf, const int *tfix, real *unb,
                  const real *tw, real *pp, real *sat, const real *ua, const real *ub,
                  const int *pfix, const real *ret) {
    real T = temp[n];
    real conv = hconv[n] * (tinf[n] - T);
    real Q = fsum[4 * n] + qext[n] + conv;
    fsum[4 * n + 3] += fabs(qext[n]) + fabs(conv);
    unb[n] = 0.0;
    if (tfix[n] || ta[n] <= 0.0) return;
    temp[n] = T + ta[n] * Q;
    unb[n] = fabs(Q);
    if (tw && tw[n] != 0.0) {
        real u;
        node_flow_q(n, pp, sat, tw[n] * (temp[n] - T), 0.0, ua[n], ub[n], pfix[n], ret, 0, &u);
    }
}

#define PF_FREE 0
#define PF_FIXED 1
#define PF_SEEPAGE 2 // water leaves where the pore pressure would rise above 0

// Saturation of pore pressure p on the retention curve r (alpha, n, Sr,
// smallest effective saturation), and its derivative.
HD real ret_saturation(real p, const real *r, real *dsdp) {
    real se = vg_saturation(-p, r[0], r[1]);
    *dsdp = 0.0;
    if (p < 0.0) {
        // d Se / d psi of the curve.
        real n = r[1], m = 1.0 - 1.0 / n, x = pow_q(-r[0] * p, n);
        *dsdp = (1.0 - r[2]) * m * n * x / (-p) * se / (1.0 + x);
    }
    return r[2] + (1.0 - r[2]) * se;
}

// Grid point n with a retention curve (r: alpha, n, Sr, smallest effective
// saturation): a transient step changes the water per unit pore volume,
// w = S(p) (1 + p / K), by b Q (K = a / b, the water's bulk modulus), solved
// for p by Newton's method; a steady-state step moves p by Q over the grid
// point's conductance with relative permeability D (or by a Q without it)
// and takes the saturation of the curve.
HD void node_flow_unsaturated(long n, real *pp, real *sat, real Q, real a, real b, real D,
                              const real *r, int steady, bool seep, real *u) {
    real p = pp[n], ds;
    if (steady) {
        p += D > 0.0 ? Q / D : a * Q;
    } else {
        real K = a / b, target = sat[n] * (1.0 + p / K) + b * Q;
        for (int it = 0; it < 4; it++) {
            real s = ret_saturation(p, r, &ds);
            p -= (s * (1.0 + p / K) - target) / (ds * (1.0 + p / K) + s / K);
        }
    }
    real s = ret_saturation(p, r, &ds);
    if (s < r[2] + (1.0 - r[2]) * r[3]) {
        // As dry as the curve goes: nothing left to drain.
        s = r[2] + (1.0 - r[2]) * r[3];
        p = -vg_suction(r[3], r[0], r[1]);
        if (Q < 0.0) Q = 0.0;
    }
    if (seep && p > 0.0) p = 0.0;
    pp[n] = p;
    sat[n] = s;
    *u = fabs(Q);
}

// Pore pressure and saturation of grid point n from its net inflow Q
// (fsum[4n], plus the source qsrc[n] of wells and recharge unless qsrc is
// null): the pore pressure changes by a Q while saturated, the saturation
// by b Q while the pore pressure is 0 (a = dt / storage, b = dt / pore
// volume); with a retention curve (ret[4n] > 0, ret null: none) see
// node_flow_unsaturated. unb[n] is |Q| where the grid point is not held.
HD void node_flow(long n, real *pp, real *sat, const real *fsum, const real *fa,
                  const real *fb, const int *pfix, real *unb, const real *qsrc,
                  const real *ret, int steady) {
    real Q = fsum[4 * n] + (qsrc ? qsrc[n] : 0.0);
    node_flow_q(n, pp, sat, Q, fsum[4 * n + 1], fa[n], fb[n], pfix[n], ret, steady, unb + n);
}

// The update of node_flow from the inflow Q (D: the grid point's
// conductance with relative permeability), with |Q| to *u.
HD void node_flow_q(long n, real *pp, real *sat, real Q, real D, real a, real b, int pf,
                    const real *ret, int steady, real *u) {
    *u = 0.0;
    if (pf == PF_FIXED || a <= 0.0) return;
    real p = pp[n], s = sat[n];
    bool seep = pf == PF_SEEPAGE;
    if (seep && s >= 1.0 && Q >= 0.0) return; // outflow
    if (ret && ret[4 * n] > 0.0) {
        node_flow_unsaturated(n, pp, sat, Q, a, b, D, ret + 4 * n, steady, seep, u);
        return;
    }
    if (s >= 1.0) {
        p += a * Q;
        if (p < 0.0) {
            // The volume missing below p = 0 drains the pores.
            s = 1.0 + p * (b / a);
            p = 0.0;
        }
    } else {
        s += b * Q;
        if (s > 1.0) {
            p = (s - 1.0) * (a / b);
            s = 1.0;
        }
    }
    if (s < 0.0) {
        s = 0.0;
        if (Q < 0.0) Q = 0.0; // dry: nothing left to drain
    }
    if (seep && p > 0.0) p = 0.0;
    pp[n] = p;
    sat[n] = s;
    *u = fabs(Q);
}

// The product of the symmetric matrix d (xx, yy, zz, xy, yz, zx) with v.
HD void sym_mul(const real *d, const real *v, real *out) {
    out[0] = d[0] * v[0] + d[3] * v[1] + d[5] * v[2];
    out[1] = d[3] * v[0] + d[1] * v[1] + d[4] * v[2];
    out[2] = d[5] * v[0] + d[4] * v[1] + d[2] * v[2];
}

// Dynamic forces at grid point n, added to its force sum: mass-proportional
// damping ra m v; on a quiet boundary with an input, the force qin (twice
// the dashpots of its faces times the input velocity) scaled by motion
// qmot (the dashpots themselves act in node_update); and a load fdyn scaled
// by motion fmot (motions -1: none; mval their values). Free field
// (ffl[n] >= 0): the grid point lies between levels ffl[n] and ffl[n] + 1
// of a free-field column (at fraction ffw[n]), whose values at the levels
// follow the motions in mval from ffo on (FF_STRIDE per level: lateral and
// vertical total stress, shear stresses xz and yz, and the velocity over
// the step); the column's stresses act on the grid point's side faces
// (area vector ffa) and its velocity through their dashpots (matrix ffd,
// see node_update).
#define FF_STRIDE 7
HD void node_dynamic(long n, real *fsum, const real *vel, const real *mass, real ra,
                     const real *qin, const int *qmot, const real *fdyn, const int *fmot,
                     const real *mval, const int *ffl, const real *ffw, const real *ffa,
                     const real *ffd, int ffo) {
    real f[3] = {0.0, 0.0, 0.0};
    const real *v = vel + 3 * n;
    for (int a = 0; a < 3; a++) f[a] -= ra * mass[3 * n + a] * v[a];
    if (qmot[n] >= 0) {
        real s = mval[qmot[n]];
        for (int a = 0; a < 3; a++) f[a] += s * qin[3 * n + a];
    }
    if (fmot[n] >= 0) {
        real s = mval[fmot[n]];
        for (int a = 0; a < 3; a++) f[a] += s * fdyn[3 * n + a];
    }
    if (ffl[n] >= 0) {
        const real *c0 = mval + ffo + FF_STRIDE * ffl[n];
        real w = ffw[n], c[FF_STRIDE];
        for (int k = 0; k < FF_STRIDE; k++)
            c[k] = w > 0.0 ? (1.0 - w) * c0[k] + w * c0[FF_STRIDE + k] : c0[k];
        real bx = ffa[3 * n], by = ffa[3 * n + 1], bz = ffa[3 * n + 2];
        f[0] += c[0] * bx + c[2] * bz;
        f[1] += c[0] * by + c[3] * bz;
        f[2] += c[2] * bx + c[3] * by + c[1] * bz;
        real dv[3];
        sym_mul(ffd + 6 * n, c + 4, dv);
        for (int a = 0; a < 3; a++) f[a] += dv[a];
    }
    for (int a = 0; a < 3; a++) fsum[4 * n + a] += f[a];
}

// Per-corner scaled masses (one per direction, for a unit time step) and
// volume share of zone z: out[4*c + a] = mass of direction a, out[4*c + 3] =
// volume. The mass is mass_factor times the exact row sum of absolute
// stiffness entries of each tetrahedron (Gershgorin bound on the stiffness,
// which the volumetric averaging of the mixed discretization only lowers).
// kw: bulk modulus of the pore water in undrained steps (stiffening the
// zone by kw / porosity), else 0. zs (large strain, else null): a bound on
// each zone's stress magnitude, for the stiffness of the stress as the grid
// moves: three times V |grad Na| |grad Nb| |s| per direction, for the
// initial-stress stiffness V grad Na . s grad Nb, the turn of the stress
// with the spin (at most 2 |s|) and the change of the area vectors.
HD void zone_mass(int z, const int *ztype, const int *znodes, const int *zmat,
                  const real *mat, const real *pos, real mass_factor, real kw, const real *zs,
                  real *out) {
    real *o = out + (long)z * ZF_STRIDE;
    for (int k = 0; k < ZF_STRIDE; k++) o[k] = 0.0;
    const real *m = mat + zmat[z] * MAT_STRIDE;
    if ((int)m[MAT_MODEL] == M_NULL) return;
    int type = ztype[z];
    int nn = zt_nodes(type), nov = zt_overlays(type), nt = zt_tets(type);
    real zp[8][3];
    for (int c = 0; c < nn; c++)
        for (int a = 0; a < 3; a++) zp[c][a] = pos[3 * (long)znodes[8 * (long)z + c] + a];
    real K = m[MAT_BULK] + (kw > 0.0 ? kw / m[MAT_POROSITY] : 0.0), G = m[MAT_SHEAR];
    real lam = K - 2.0 * G / 3.0;
    for (int ov = 0; ov < nov; ov++)
        for (int t = 0; t < nt; t++) {
            real p[4][3], g[4][3];
            load_tet(&zp[0][0], type, ov, t, p);
            real V = tet_gradients(p, g) / nov;
            for (int i = 0; i < 4; i++) {
                int c = tet_node(type, ov, t, i);
                for (int a = 0; a < 3; a++) {
                    real rs = 0.0;
                    for (int j = 0; j < 4; j++) {
                        real gij = g[i][0] * g[j][0] + g[i][1] * g[j][1] + g[i][2] * g[j][2];
                        for (int b = 0; b < 3; b++)
                            rs += fabs(lam * g[i][a] * g[j][b] + (a == b ? G * gij : 0.0) +
                                       G * g[j][a] * g[i][b]);
                        if (zs)
                            rs += 3.0 * zs[z] * sqrt((g[i][0] * g[i][0] + g[i][1] * g[i][1] + g[i][2] * g[i][2]) *
                                               (g[j][0] * g[j][0] + g[j][1] * g[j][1] + g[j][2] * g[j][2]));
                    }
                    o[4 * c + a] += mass_factor * V * rs;
                }
                o[4 * c + 3] += 0.25 * V;
            }
        }
}

// A bound on the total stress magnitude of zone z: the largest Frobenius
// norm of its tetrahedra's effective stresses plus sqrt(3) times its pore
// pressure (pp null: none).
HD real zone_stress_norm(int z, const int *ztype, const int *znodes, const real *zsig,
                         const real *pp) {
    real m = 0.0;
    for (int t = 0; t < MAX_TETS; t++) {
        const real *s = zsig + ((long)z * MAX_TETS + t) * 6;
        real f = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2] +
                      2.0 * (s[3] * s[3] + s[4] * s[4] + s[5] * s[5]));
        m = f > m ? f : m;
    }
    if (pp) m += sqrt(3.0) * fabs(zone_pore_pressure(z, ztype[z], znodes, pp));
    return m;
}

// Sum the corner forces of the zones around grid point n, plus external force.
// fsum[4n..4n+4] = (fx, fy, fz, sum of force magnitudes).
// fext may be null (no external forces, as in fluid flow).
HD void node_gather(long n, const long long *off, const long long *adj, const real *zf,
                    const real *fext, real *fsum) {
    real fx = 0.0, fy = 0.0, fz = 0.0;
    if (fext) {
        fx = fext[3 * n];
        fy = fext[3 * n + 1];
        fz = fext[3 * n + 2];
    }
    real mag = sqrt(fx * fx + fy * fy + fz * fz);
    for (long long k = off[n]; k < off[n + 1]; k++) {
        const real *c = zf + adj[k] * 4; // adj = zone * 8 + corner
        fx += c[0];
        fy += c[1];
        fz += c[2];
        mag += c[3];
    }
    fsum[4 * n] = fx;
    fsum[4 * n + 1] = fy;
    fsum[4 * n + 2] = fz;
    fsum[4 * n + 3] = mag;
}

// Total at shared grid point i of `nodes`: the external force plus the
// zone-corner forces in global zone order (src >= 0: local corner, from zf;
// src < 0: received corner -(src + 1), from buf), with the same arithmetic as
// node_gather, so every rank gets bitwise the same total.
HD void node_combine(long i, const int *nodes, const int *off, const long long *src,
                     const real *fext, const real *zf, const real *buf, real *fsum) {
    long n = nodes[i];
    real fx = 0.0, fy = 0.0, fz = 0.0;
    if (fext) {
        fx = fext[3 * n];
        fy = fext[3 * n + 1];
        fz = fext[3 * n + 2];
    }
    real mag = sqrt(fx * fx + fy * fy + fz * fz);
    for (int k = off[i]; k < off[i + 1]; k++) {
        const real *c = src[k] >= 0 ? zf + src[k] * 4 : buf + (-src[k] - 1) * 4;
        fx += c[0];
        fy += c[1];
        fz += c[2];
        mag += c[3];
    }
    fsum[4 * n] = fx;
    fsum[4 * n + 1] = fy;
    fsum[4 * n + 2] = fz;
    fsum[4 * n + 3] = mag;
}

// Interfaces: pairs of grid-point copies (i on the first side, j on the
// second) joined by springs. Per pair: geom = unit normal from the first
// side to the second and area; prop = IP_* properties; ivar = IV_* state.
#define IP_KN 0      // normal stiffness (stress per relative displacement)
#define IP_KS 1      // shear stiffness
#define IP_TANPHI 2  // tangent of the friction angle
#define IP_COHESION 3
#define IP_TANPSI 4  // tangent of the dilation angle
#define IP_TENSION 5 // tensile strength (0 once broken)
#define IP_STRIDE 6
#define IV_OPEN 0    // normal relative displacement, opening positive
#define IV_DILATION 1 // opening from dilation
#define IV_SHEAR 2   // shear stress on the first side (3 components)
#define IV_NORMAL 5  // normal stress, compression positive
#define IV_SLIP 6    // accumulated slip
#define IV_STATE 7   // ST_* flags: shear = slip, tension = open
#define IV_STRIDE 8

// Interface pair k: update its stresses from the relative velocity of the
// copies over the time step and put the force on the first copy in
// iforce[3k..3k+3] (the second copy takes the opposite). The normal stress
// follows the opening; the shear stress is limited by Coulomb friction on
// the effective normal stress (pp: pore pressures, or null); an interface
// in tension beyond its tensile strength opens and carries nothing, and
// its tensile strength is lost. Slip opens a dilating interface by
// tan(dilation) times the slip.
HD void interface_pair(long k, const int *pairs, const real *geom, const real *prop,
                       const real *vel, const real *pp, real dt, real *ivar, real *iforce) {
    real *f = iforce + 3 * k;
    f[0] = 0.0;
    f[1] = 0.0;
    f[2] = 0.0;
    const real *g = geom + 4 * k;
    real A = g[3];
    if (A <= 0.0) return;
    long i = pairs[2 * k], j = pairs[2 * k + 1];
    const real *p = prop + IP_STRIDE * k;
    real *s = ivar + IV_STRIDE * k;
    real d[3];
    for (int a = 0; a < 3; a++) d[a] = (vel[3 * j + a] - vel[3 * i + a]) * dt;
    real dn = d[0] * g[0] + d[1] * g[1] + d[2] * g[2];
    s[IV_OPEN] += dn;
    real sn = -p[IP_KN] * (s[IV_OPEN] - s[IV_DILATION]);
    real tau[3];
    for (int a = 0; a < 3; a++) tau[a] = s[IV_SHEAR + a] + p[IP_KS] * (d[a] - dn * g[a]);
    int st = (int)s[IV_STATE] & (ST_SHEAR_PAST | ST_TENSION_PAST);
    real ten = (st & ST_TENSION_PAST) ? 0.0 : p[IP_TENSION];
    if (sn < -ten) {
        sn = 0.0;
        tau[0] = 0.0;
        tau[1] = 0.0;
        tau[2] = 0.0;
        st |= ST_TENSION_NOW | ST_TENSION_PAST;
    } else {
        real pw = pp ? 0.5 * (pp[i] + pp[j]) : 0.0;
        real smax = p[IP_COHESION] + p[IP_TANPHI] * (sn - pw);
        if (smax < 0.0) smax = 0.0;
        real t = sqrt(tau[0] * tau[0] + tau[1] * tau[1] + tau[2] * tau[2]);
        if (t > smax) {
            real slip = (t - smax) / p[IP_KS];
            real r = smax / t;
            for (int a = 0; a < 3; a++) tau[a] *= r;
            s[IV_SLIP] += slip;
            s[IV_DILATION] += p[IP_TANPSI] * slip;
            st |= ST_SHEAR_NOW | ST_SHEAR_PAST;
        }
    }
    for (int a = 0; a < 3; a++) {
        s[IV_SHEAR + a] = tau[a];
        f[a] = A * (tau[a] - sn * g[a]);
    }
    s[IV_NORMAL] = sn;
    s[IV_STATE] = (real)st;
}

// Add the interface forces at grid point nodes[m]: entries ent[off[m]..
// off[m + 1]] are 2 * pair + side (side 1: the pair's second copy, which
// takes the opposite force), in pair order.
HD void interface_node(long m, const int *nodes, const int *off, const int *ent,
                       const real *iforce, real *fsum) {
    real *F = fsum + 4 * (long)nodes[m];
    for (int e = off[m]; e < off[m + 1]; e++) {
        const real *f = iforce + 3 * (long)(ent[e] >> 1);
        real sg = (ent[e] & 1) ? -1.0 : 1.0;
        F[0] += sg * f[0];
        F[1] += sg * f[1];
        F[2] += sg * f[2];
        F[3] += sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    }
}

// Structural links: a node of a structural element inside zone lzone[k]
// (local zone of this rank; -1: another rank's) at the point with weights
// lw[8k..8k+8] of the zone corners. out[4k..4k+3] = velocity of that
// point, out[4k+3] = the effective confining stress (compression
// positive, from the mean of the zone's tetrahedron stresses): normal to
// the element's tangent lt[3k..3k+3] (a unit vector: lines), or on the
// plane of the element (lt twice its unit normal: surfaces).
HD void link_gather(long k, const int *lzone, const real *lw, const real *lt,
                    const int *ztype, const int *znodes, const real *vel, const real *zsig,
                    real *out) {
    real *o = out + 4 * k;
    o[0] = 0.0;
    o[1] = 0.0;
    o[2] = 0.0;
    o[3] = 0.0;
    long z = lzone[k];
    if (z < 0) return;
    for (int c = 0; c < 8; c++) {
        real w = lw[8 * k + c];
        if (w == 0.0) continue;
        long n = znodes[8 * z + c];
        for (int a = 0; a < 3; a++) o[a] += w * vel[3 * n + a];
    }
    int type = ztype[z];
    int nt = zt_overlays(type) * zt_tets(type);
    real s[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    for (int t = 0; t < nt; t++)
        for (int c = 0; c < 6; c++) s[c] += zsig[(z * MAX_TETS + t) * 6 + c];
    for (int c = 0; c < 6; c++) s[c] /= nt;
    const real *t = lt + 3 * k;
    real st[3] = {s[0] * t[0] + s[3] * t[1] + s[5] * t[2], s[3] * t[0] + s[1] * t[1] + s[4] * t[2],
                  s[5] * t[0] + s[4] * t[1] + s[2] * t[2]};
    real tt = t[0] * t[0] + t[1] * t[1] + t[2] * t[2], tst = t[0] * st[0] + t[1] * st[1] + t[2] * st[2];
    o[3] = tt > 2.0 ? -tst / tt : -0.5 * (s[0] + s[1] + s[2] - tst);
}

// Add the forces of the structural links at grid point nodes[m]: entries
// off[m]..off[m + 1] give the link (ent) and the weight of the grid point
// (ew), in link order; lforce holds 3 per link.
HD void link_node(long m, const int *nodes, const int *off, const int *ent, const real *ew,
                  const real *lforce, real *fsum) {
    real *F = fsum + 4 * (long)nodes[m];
    for (int e = off[m]; e < off[m + 1]; e++) {
        const real *f = lforce + 3 * (long)ent[e];
        real w = ew[e];
        F[0] += w * f[0];
        F[1] += w * f[1];
        F[2] += w * f[2];
        F[3] += fabs(w) * sqrt(f[0] * f[0] + f[1] * f[1] + f[2] * f[2]);
    }
}

// Contacts: out[4m..4m+3] = velocity of grid point nodes[m], out[4m+3] its
// pore pressure (pp: or null).
HD void node_pick(long m, const int *nodes, const real *vel, const real *pp, real *out) {
    long n = nodes[m];
    real *o = out + 4 * m;
    o[0] = vel[3 * n];
    o[1] = vel[3 * n + 1];
    o[2] = vel[3 * n + 2];
    o[3] = pp ? pp[n] : 0.0;
}

// Velocity and displacement update with local damping.
// fix bits: 1 = x, 2 = y, 4 = z (velocity prescribed as vfix). pos: the
// coordinates, moved with the grid points in large strain (null: small
// strain).
// unb[n] = magnitude of the unbalanced force on free components.
// vmot, mval: motion of each grid point's prescribed velocity (-1: none)
// and the motions' current values, or null. qd: per grid point the
// symmetric matrix D (xx, yy, zz, xy, yz, zx) of the dashpots of its quiet
// boundary faces (each face's area share a, normal n: normal impedance
// a n n^T plus shear impedance a (I - n n^T)), or null; the dashpots act at
// the time level of the velocities, (m / dt + D / 2) v_new = (m / dt - D / 2)
// v_old + F, which is stable for any impedance. Fixed components of such
// grid points keep their prescribed velocities.
HD void node_update(long n, real *vel, real *disp, const real *fsum, const real *mass,
                    const int *fix, const real *vfix, const int *vmot, const real *mval,
                    const real *qd, real dt, real alpha, real *unb, real *pos) {
    if (qd) {
        const real *d = qd + 6 * n;
        if (d[0] + d[1] + d[2] > 0.0 && mass[3 * n] > 0.0) {
            real md = mass[3 * n] / dt;
            real *v = vel + 3 * n;
            const real *F = fsum + 4 * n;
            real scale = vmot && vmot[n] >= 0 ? mval[vmot[n]] : 1.0;
            real dv[3];
            sym_mul(d, v, dv);
            real K[3][3] = {{md + 0.5 * d[0], 0.5 * d[3], 0.5 * d[5]},
                            {0.5 * d[3], md + 0.5 * d[1], 0.5 * d[4]},
                            {0.5 * d[5], 0.5 * d[4], md + 0.5 * d[2]}};
            real r[3], u2 = 0.0;
            for (int a = 0; a < 3; a++) {
                if (fix[n] & (1 << a)) {
                    for (int b = 0; b < 3; b++) K[a][b] = a == b ? 1.0 : 0.0;
                    r[a] = vfix[3 * n + a] * scale;
                } else {
                    r[a] = md * v[a] - 0.5 * dv[a] + F[a];
                    u2 += F[a] * F[a];
                }
            }
            // (Symmetric positive definite, or with identity rows: no pivoting.)
            for (int i = 0; i < 3; i++) {
                for (int j = i + 1; j < 3; j++) {
                    real q = K[j][i] / K[i][i];
                    for (int k = i; k < 3; k++) K[j][k] -= q * K[i][k];
                    r[j] -= q * r[i];
                }
            }
            real w[3];
            for (int i = 2; i >= 0; i--) {
                real t = r[i];
                for (int k = i + 1; k < 3; k++) t -= K[i][k] * w[k];
                w[i] = t / K[i][i];
            }
            for (int a = 0; a < 3; a++) {
                v[a] = w[a];
                disp[3 * n + a] += w[a] * dt;
                if (pos) pos[3 * n + a] += w[a] * dt;
            }
            unb[n] = sqrt(u2);
            return;
        }
    }
    real u2 = 0.0;
    real scale = vmot && vmot[n] >= 0 ? mval[vmot[n]] : 1.0;
    for (int a = 0; a < 3; a++) {
        real m = mass[3 * n + a];
        real v = vel[3 * n + a];
        if (fix[n] & (1 << a)) {
            v = vfix[3 * n + a] * scale;
        } else if (m > 0.0) {
            real F = fsum[4 * n + a];
            u2 += F * F;
            real sgn = v > 0.0 ? 1.0 : (v < 0.0 ? -1.0 : 0.0);
            v += (F - alpha * fabs(F) * sgn) * dt / m;
        } else {
            v = 0.0;
        }
        vel[3 * n + a] = v;
        disp[3 * n + a] += v * dt;
        if (pos) pos[3 * n + a] += v * dt;
    }
    unb[n] = sqrt(u2);
}
