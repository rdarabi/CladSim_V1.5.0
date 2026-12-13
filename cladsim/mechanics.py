"""Sequentially-coupled thermo-elasto-plastic FE model (small strain).

Hex8 voxel elements (2x2x2 Gauss) on a coarsened copy of the thermal grid.
J2 plasticity with temperature-dependent E, yield stress and linear isotropic
hardening; radial return; modified-Newton (elastic predictor stiffness).
Element birth: an element joins once its cells are deposited AND have been
molten (fused). Annealing: above T_anneal stress, plastic strain and thermal
strain are reset (stress-free reference follows the deformation).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

try:
    import pyamg
    HAVE_AMG = True
except Exception:  # pragma: no cover
    HAVE_AMG = False

_NODES = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
                   [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]], float)
I6 = np.array([1, 1, 1, 0, 0, 0], float)


def _hex8(h, nu):
    g = 1.0 / np.sqrt(3.0)
    B = np.zeros((8, 6, 24))
    for q, (xi, et, ze) in enumerate(_NODES * g):
        dN = np.zeros((8, 3))
        for a, (xa, ya, za) in enumerate(_NODES):
            dN[a, 0] = xa * (1 + et * ya) * (1 + ze * za) / 8 * 2 / h
            dN[a, 1] = ya * (1 + xi * xa) * (1 + ze * za) / 8 * 2 / h
            dN[a, 2] = za * (1 + xi * xa) * (1 + et * ya) / 8 * 2 / h
        for a in range(8):
            c = 3 * a
            B[q, 0, c] = dN[a, 0]
            B[q, 1, c + 1] = dN[a, 1]
            B[q, 2, c + 2] = dN[a, 2]
            B[q, 3, c + 1] = dN[a, 2]; B[q, 3, c + 2] = dN[a, 1]
            B[q, 4, c] = dN[a, 2]; B[q, 4, c + 2] = dN[a, 0]
            B[q, 5, c] = dN[a, 1]; B[q, 5, c + 1] = dN[a, 0]
    # B-bar (Hughes 1980): volumetric strain taken as the element average -> no
    # volumetric locking with incompressible plastic flow
    m = np.array([1, 1, 1, 0, 0, 0], float)
    Bavg_vol = (m @ B.mean(0))
    for q in range(8):
        B[q] = B[q] - np.outer(m, m @ B[q]) / 3.0 + np.outer(m, Bavg_vol) / 3.0
    lam = nu / ((1 + nu) * (1 - 2 * nu))
    mu = 1 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3:, 3:] = np.eye(3) * mu
    w = (h / 2) ** 3
    K = sum(B[q].T @ D @ B[q] for q in range(8)) * w
    return B, D, K, w


def von_mises(s):
    return np.sqrt(0.5 * ((s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2)
                   + 3 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


class MechModel:
    def __init__(self, tgrid, c, ms, substrate_cells, candidate_cells, clamp="bottom_fixed", log=print, mid_cells=None):
        """ms: thermal.MatSet; mid_cells: per-cell material id (0 clad, 1 substrate)."""
        self.log = log
        self.ms = ms
        self.c = c
        nx, ny, nz = (s // c for s in tgrid.shape)
        self.eshape = (nx, ny, nz)
        self.nshape = (nx + 1, ny + 1, nz + 1)
        self.h = c * tgrid.dx
        self.origin = tgrid.origin
        self.nu = ms.mats[0].nu
        self.B, self.Du, self.Ku, self.w = _hex8(self.h, self.nu)
        self.Kflat = self.Ku.ravel()
        # element candidates
        sub = self.block_mean(substrate_cells.astype(float)) >= 0.5
        cand = (self.block_mean(candidate_cells.astype(float)) > 0) | sub
        self.cand = np.nonzero(cand.ravel())[0]
        self.nc = len(self.cand)
        if mid_cells is None or len(ms) == 1:
            self.emid = np.zeros(self.nc, np.int64)
        else:
            self.emid = (self.block_mean(mid_cells.astype(float)) >= 0.5).astype(np.int64).ravel()[self.cand]
        self.Tann = ms.mats[0].T_anneal + np.zeros(self.nc)
        self.Tl_e = ms.Tl[self.emid]
        self.Ts_e = ms.Ts[self.emid]
        for i, mm in enumerate(ms.mats):
            self.Tann[self.emid == i] = mm.T_anneal
        self.sub = sub.ravel()[self.cand]
        ei, ej, ek = np.unravel_index(self.cand, self.eshape)
        NX, NY, _ = self.nshape
        nid = lambda i, j, k: i + NX * (j + NY * k)
        off = ((_NODES + 1) / 2).astype(int)
        self.conn = np.stack([nid(ei + o[0], ej + o[1], ek + o[2]) for o in off], 1)
        self.nn = int(np.prod(self.nshape))
        self.edofs = (3 * self.conn[:, :, None] + np.arange(3)).reshape(self.nc, 24)
        self.xyz = np.stack(np.unravel_index(np.arange(self.nn), self.nshape, order="F"), 1) * self.h + self.origin
        self._pattern()
        # state
        self.act = np.zeros(self.nc, bool)
        self.u = np.zeros(3 * self.nn)
        self.eps_ref = np.zeros((self.nc, 8, 6))
        self.eps_p = np.zeros((self.nc, 8, 6))
        self.alpha = np.zeros((self.nc, 8))
        self.sig = np.zeros((self.nc, 8, 6))
        self.eps_th = np.zeros(self.nc)
        self.T_prev = np.zeros(self.nc)
        self.T_now = np.zeros(self.nc)
        self.node_act = np.zeros(self.nn, bool)
        self.clamp = clamp
        self.history = []
        # cracking-risk accumulators (per candidate element)
        self.crk_ranges = None   # dict of (lo, hi) in K: btr, ddc, liq ; set by the driver
        self.eps_btr = np.zeros(self.nc)
        self.rate_btr = np.zeros(self.nc)
        self.peeq_ddc = np.zeros(self.nc)
        self.eps_liq = np.zeros(self.nc)

    def block_mean(self, a):
        c = self.c
        nx, ny, nz = self.eshape
        a = a[:nx * c, :ny * c, :nz * c]
        return a.reshape(nx, c, ny, c, nz, c).mean(axis=(1, 3, 5))

    def block_reduce(self, a, w, fn="mean"):
        c = self.c
        nx, ny, nz = self.eshape
        a = a[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c)
        w = w[:nx * c, :ny * c, :nz * c].reshape(nx, c, ny, c, nz, c).astype(float)
        if fn == "max":
            return np.where(w > 0, a, -np.inf).max(axis=(1, 3, 5)).ravel()[self.cand]
        s = w.sum(axis=(1, 3, 5))
        m = (a * w).sum(axis=(1, 3, 5)) / np.maximum(s, 1e-12)
        return m.ravel()[self.cand], s.ravel()[self.cand] / c ** 3

    def _pattern(self):
        nd = 3 * self.nn
        r = np.repeat(self.edofs, 24, axis=1).astype(np.int64)
        cl = np.tile(self.edofs, (1, 24)).astype(np.int64)
        key = (r * nd + cl).ravel()
        uk, inv = np.unique(key, return_inverse=True)
        self.map = inv.astype(np.int64).reshape(self.nc, 576)
        rows = uk // nd
        self.indices = (uk % nd).astype(np.int32)
        self.indptr = np.r_[0, np.cumsum(np.bincount(rows, minlength=nd))].astype(np.int64)
        self.nnz = len(uk)

    # ------------------------------------------------------------------
    def _bc_dofs(self, mode):
        n = np.unique(self.conn[self.act & self.sub]) if (self.act & self.sub).any() else np.unique(self.conn[self.act])
        X = self.xyz[n]
        tol = 0.25 * self.h
        if mode == "bottom_fixed":
            sel = n[X[:, 2] <= X[:, 2].min() + tol]
            return (3 * sel[:, None] + np.arange(3)).ravel()
        if mode == "clamp_xmin":
            sel = n[X[:, 0] <= X[:, 0].min() + tol]
            return (3 * sel[:, None] + np.arange(3)).ravel()
        # free: 3-2-1 on bottom nodes
        bot = n[X[:, 2] <= X[:, 2].min() + tol]
        Xb = self.xyz[bot]
        a = bot[np.argmin(Xb[:, 0] + Xb[:, 1])]
        b = bot[np.argmax(Xb[:, 0] - Xb[:, 1])]
        cc = bot[np.argmax(Xb[:, 1] - Xb[:, 0])]
        return np.array([3 * a, 3 * a + 1, 3 * a + 2, 3 * b + 1, 3 * b + 2, 3 * cc + 2])

    def _strain(self, ids):
        ue = self.u[self.edofs[ids]]
        return np.einsum("gij,ej->egi", self.B, ue)

    def _return_map(self, sig_tr, E, sy, Hp, tangent=False):
        """Radial return (J2, linear isotropic hardening). Optionally the consistent tangent
        for yielding Gauss points (Voigt, engineering shear)."""
        nu = self.nu
        G = (E / (2 * (1 + nu)))[:, None]
        p = sig_tr[..., :3].mean(-1)
        s = sig_tr.copy()
        s[..., :3] -= p[..., None]
        ss = s[..., 0] ** 2 + s[..., 1] ** 2 + s[..., 2] ** 2 + 2 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2)
        q = np.sqrt(1.5 * ss)
        f = q - sy
        yl = f > 0
        Hp = Hp[:, None]
        dg = np.where(yl, f / (3 * G + Hp), 0.0)
        qs = np.maximum(q, 1e-12)
        theta = np.where(yl, 1 - 3 * G * dg / qs, 1.0)
        sig = s * theta[..., None]
        sig[..., :3] += p[..., None]
        dep = (1.5 * dg / qs)[..., None] * s
        dep[..., 3:] *= 2.0
        if not tangent:
            return sig, dep, dg, None
        # consistent tangent on yielding elements only
        pl = np.nonzero(yl.any(1))[0]
        if len(pl) == 0:
            return sig, dep, dg, (pl, None)
        Ge = G[pl]                                           # (np,1)
        Ke = (E[pl] / (3 * (1 - 2 * nu)))[:, None]
        th = theta[pl]
        thb = np.where(yl[pl], 1.0 / (1.0 + Hp[pl] / (3 * Ge)) - (1 - th), 0.0)
        n = s[pl] / np.sqrt(np.maximum(ss[pl], 1e-30))[..., None]
        C = np.zeros(th.shape + (6, 6))
        J = np.zeros((6, 6)); J[:3, :3] = 1.0
        Idev = np.zeros((6, 6)); Idev[:3, :3] = np.eye(3) - 1.0 / 3.0; Idev[3:, 3:] = 0.5 * np.eye(3)
        C += Ke[..., None, None] * J
        C += (2 * Ge * th)[..., None, None] * Idev
        C -= (2 * Ge * thb)[..., None, None] * (n[..., :, None] * n[..., None, :])
        return sig, dep, dg, (pl, C)

    def _assemble(self, ids, E, tang):
        w = E[:, None] * self.Kflat[None, :]
        if tang is not None and len(tang[0]):
            pl, C = tang
            CB = np.einsum("egij,gjb->egib", C, self.B)
            Kp = np.einsum("gia,egib->eab", self.B, CB) * self.w
            w[pl] = Kp.reshape(len(pl), -1)
        data = np.bincount(self.map[ids].ravel(), weights=w.ravel(), minlength=self.nnz)
        return sp.csr_matrix((data, self.indices, self.indptr), shape=(3 * self.nn, 3 * self.nn))

    def _solve_equilibrium(self, bc, maxit=15, tol=5e-3):
        ids = np.nonzero(self.act)[0]
        node_act = np.zeros(self.nn, bool)
        node_act[self.conn[ids]] = True
        dof_act = np.repeat(node_act, 3)
        dof_act[bc] = False
        free = np.nonzero(dof_act)[0]
        E = self._E[ids]
        Hp = self._Hp[ids]
        Kel = self._assemble(ids, E, None)[free][:, free].tocsr()
        prec = self._make_precond(Kel, free)
        self.u[bc] = 0.0
        eth = self.eps_th[ids][:, None, None] * I6
        sy = self._sy[ids][:, None] + Hp[:, None] * self.alpha[ids]
        fscale = 200e9 * 1e-6 * self.h ** 2 * np.sqrt(len(free))
        ref = None
        nr = 0.0
        for it in range(maxit):
            eps = self._strain(ids)
            tr = (eps - self.eps_ref[ids] - eth - self.eps_p[ids]) @ self.Du.T * E[:, None, None]
            sig, dep, dg, tang = self._return_map(tr, E, sy, Hp, tangent=True)
            fe = np.einsum("gij,egi->ej", self.B, sig) * self.w
            fint = np.bincount(self.edofs[ids].ravel(), fe.ravel(), 3 * self.nn)
            R = -fint[free]
            nr = np.linalg.norm(R)
            # reference: magnitude of the internal force flow (standard ||R|| <= tol*||F|| criterion)
            fabs = np.linalg.norm(np.bincount(self.edofs[ids].ravel(), np.abs(fe).ravel(), 3 * self.nn)[free])
            ref = max(fabs, fscale)
            if nr <= tol * ref:
                break
            if tang[1] is None:
                Kt = Kel
            else:
                Kt = self._assemble(ids, E, tang)[free][:, free].tocsr()
            du = prec(Kt, R, Kt is Kel)
            # backtracking line search on the residual norm
            u0 = self.u[free].copy()
            step = 1.0
            for _ in range(5):
                self.u[free] = u0 + step * du
                e2 = self._strain(ids)
                t2 = (e2 - self.eps_ref[ids] - eth - self.eps_p[ids]) @ self.Du.T * E[:, None, None]
                s2 = self._return_map(t2, E, sy, Hp)[0]
                f2 = np.bincount(self.edofs[ids].ravel(), (np.einsum("gij,egi->ej", self.B, s2) * self.w).ravel(),
                                 3 * self.nn)[free]
                n2 = np.linalg.norm(f2)
                if n2 < nr or step < 0.1:
                    break
                step *= 0.5
            if getattr(self, "debug", False):
                print(f"     it {it}: |R|={nr:.3e} ref={ref:.3e} step={step} |R_new|={n2:.3e}")
        else:
            # the remaining residual is carried into (and removed by) the next increment
            if nr > 5e-2 * ref:
                self.log(f"  [mech] warning: equilibrium not fully converged (|R|/|F|={nr/ref:.2e})")
        self.iters = it
        return ids, eps, sig, dep, dg

    def _make_precond(self, A, free):
        """Returns solve(Kt, b, is_elastic). AMG of the elastic stiffness preconditions CG
        on the consistent tangent; direct factorisation as fallback."""
        if HAVE_AMG and A.shape[0] > 3000:
            X = self.xyz[free // 3]
            comp = free % 3
            Bn = np.zeros((len(free), 6))
            Bn[np.arange(len(free)), comp] = 1.0
            x, y, z = X[:, 0], X[:, 1], X[:, 2]
            x, y, z = x - x.mean(), y - y.mean(), z - z.mean()
            Bn[:, 3] = np.where(comp == 0, -y, np.where(comp == 1, x, 0))
            Bn[:, 4] = np.where(comp == 1, -z, np.where(comp == 2, y, 0))
            Bn[:, 5] = np.where(comp == 0, z, np.where(comp == 2, -x, 0))
            ml = pyamg.smoothed_aggregation_solver(A, B=Bn, symmetry="symmetric", max_coarse=1500,
                                                    max_levels=20, coarse_solver="splu")
            M = ml.aspreconditioner(cycle="V")

            def solve(Kt, b, el):
                try:
                    x, info = spla.cg(Kt, b, rtol=1e-4, maxiter=300, M=M)
                except TypeError:
                    x, info = spla.cg(Kt, b, tol=1e-4, maxiter=300, M=M)
                return x
            return solve
        fac = spla.factorized(A.tocsc())

        def solve(Kt, b, el):
            return fac(b) if el else spla.spsolve(Kt.tocsc(), b)
        return solve

    # ------------------------------------------------------------------
    def prop(self, fn, T, ids=None):
        """Material property evaluated with each element's own material."""
        mid = self.emid if ids is None else self.emid[ids]
        return self.ms.cell(fn, T, mid)

    def update(self, T_elem, Tpk_elem, frac, t):
        Tann = self.Tann
        newact = self.act | ((frac >= 0.5) & ((Tpk_elem >= Tann) | self.sub))
        born = newact & ~self.act
        if born.any():
            old_nodes = self.node_act.copy()
            self.act = newact
            self.node_act[:] = False
            self.node_act[self.conn[self.act]] = True
            new_nodes = np.nonzero(self.node_act & ~old_nodes)[0]
            if old_nodes.any() and len(new_nodes):
                U = self.u.reshape(-1, 3)
                NX, NY, NZ = self.nshape
                remaining = new_nodes
                for dk in range(1, NZ):
                    src = remaining - dk * NX * NY
                    ok = (src >= 0)
                    ok[ok] = old_nodes[src[ok]]
                    U[remaining[ok]] = U[src[ok]]
                    remaining = remaining[~ok]
                    if len(remaining) == 0:
                        break
            b = np.nonzero(born)[0]
            self.eps_ref[b] = self._strain(b)
            self.eps_p[b] = 0; self.alpha[b] = 0; self.eps_th[b] = 0
            # clad elements come from the melt: their first increment starts at the liquidus
            # (thermal strain still counts only below T_anneal, see min() below)
            self.T_prev[b] = np.where(self.sub[b], T_elem[b], np.maximum(T_elem[b], self.Tl_e[b]))
        self.act = newact
        if not self.act.any():
            return
        To = np.minimum(self.T_prev, Tann)
        Tn = np.minimum(T_elem, Tann)
        self.eps_th += self.prop("alpha", 0.5 * (To + Tn)) * (Tn - To)
        hot = T_elem >= Tann
        self.eps_th[hot] = 0.0
        self._E = np.maximum(self.prop("E", T_elem), 1e9)
        self._sy = np.maximum(self.prop("sy", T_elem), 1e6)
        self._Hp = self.prop("Hp", T_elem)
        self.T_now = T_elem.copy()
        ids0 = np.nonzero(self.act)[0]
        eps_old = self._strain(ids0).mean(1)
        ids, eps, sig, dep, dg = self._solve_equilibrium(self._bc_dofs(self.clamp))
        if self.crk_ranges is not None:
            self._accumulate_cracking(ids, eps.mean(1) - eps_old, self.T_prev[ids], T_elem[ids],
                                      Tpk_elem[ids], dg.mean(1), (born & self.sub)[ids])
        self._commit(ids, eps, sig, dep, dg, hot)
        self.T_prev = T_elem.copy()
        self.history.append((t, float(np.abs(self.u.reshape(-1, 3)[self.node_act]).max()),
                             float(von_mises(self.sig[self.act].mean(1)).max())))

    def _commit(self, ids, eps, sig, dep, dg, hot):
        self.eps_p[ids] += dep
        self.alpha[ids] += dg
        self.sig[ids] = sig
        h = hot[ids]
        if h.any():
            hi = ids[h]
            self.eps_ref[hi] = eps[h]
            self.eps_p[hi] = 0; self.alpha[hi] = 0; self.sig[hi] = 0

    def _accumulate_cracking(self, ids, de, To, Tn, Tpk, dgam, born):
        """Mechanical strain (total minus free thermal contraction) accumulated while
        cooling through the brittle temperature range (BTR), the liquation range of
        partially-melted material, and plastic strain in the ductility-dip range.
        The increment is apportioned by the fraction of [Tn, To] inside each range."""
        r = self.crk_ranges
        dT = Tn - To
        dem = de.copy()
        dem[:, :3] -= (self.prop("alpha", 0.5 * (To + Tn), ids) * dT)[:, None]
        Tt = np.zeros((len(ids), 3, 3))
        Tt[:, 0, 0], Tt[:, 1, 1], Tt[:, 2, 2] = dem[:, 0], dem[:, 1], dem[:, 2]
        Tt[:, 1, 2] = Tt[:, 2, 1] = 0.5 * dem[:, 3]
        Tt[:, 0, 2] = Tt[:, 2, 0] = 0.5 * dem[:, 4]
        Tt[:, 0, 1] = Tt[:, 1, 0] = 0.5 * dem[:, 5]
        e1 = np.maximum(np.linalg.eigvalsh(Tt)[:, -1], 0.0)
        a, b = np.minimum(To, Tn), np.maximum(To, Tn)

        def w(lo, hi):
            ov = np.clip(np.minimum(b, hi) - np.maximum(a, lo), 0.0, None)
            return np.where(b - a > 1e-9, ov / np.maximum(b - a, 1e-9), ((a >= lo) & (a <= hi)).astype(float))

        ok = ~born
        cool = (dT < 0) & ok
        wb = w(*r["btr"]) * cool
        self.eps_btr[ids] += wb * e1
        self.rate_btr[ids] = np.maximum(self.rate_btr[ids], np.where(wb > 0, e1 / np.maximum(-dT, 1e-9), 0.0))
        self.peeq_ddc[ids] += w(*r["ddc"]) * ok * dgam
        Ts_i = self.Ts_e[ids]
        wl = w(Ts_i - r["liq_w"], Ts_i) * cool * (Tpk < self.Tl_e[ids])
        self.eps_liq[ids] += wl * e1

    def release(self, t):
        """Remove clamps (keep a 3-2-1 statically determinate support) -> springback."""
        T = self.T_now
        self._E = np.maximum(self.prop("E", T), 1e9)
        self._sy = np.maximum(self.prop("sy", T), 1e6)
        self._Hp = self.prop("Hp", T)
        ids, eps, sig, dep, dg = self._solve_equilibrium(self._bc_dofs("free"))
        self._commit(ids, eps, sig, dep, dg, np.zeros(self.nc, bool))
        self.history.append((t, float(np.abs(self.u.reshape(-1, 3)[self.node_act]).max()),
                             float(von_mises(self.sig[self.act].mean(1)).max())))

    # ------------------------------------------------------------------
    def element_fields(self):
        """Full-grid element fields (nan where inactive)."""
        out = {}
        sh = self.eshape
        ne = int(np.prod(sh))
        def put(v):
            a = np.full(ne, np.nan)
            a[self.cand[self.act]] = v[self.act]
            return a.reshape(sh)
        s = self.sig.mean(1)
        out["von_Mises_MPa"] = put(von_mises(s) / 1e6)
        for i, n in enumerate(["sxx", "syy", "szz", "syz", "sxz", "sxy"]):
            out[n + "_MPa"] = put(s[:, i] / 1e6)
        out["PEEQ"] = put(self.alpha.mean(1))
        S = np.zeros((self.nc, 3, 3))
        S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = s[:, 0], s[:, 1], s[:, 2]
        S[:, 1, 2] = S[:, 2, 1] = s[:, 3]
        S[:, 0, 2] = S[:, 2, 0] = s[:, 4]
        S[:, 0, 1] = S[:, 1, 0] = s[:, 5]
        out["s1_max_principal_MPa"] = put(np.linalg.eigvalsh(S)[:, -1] / 1e6)
        out["eps_BTR_pct"] = put(self.eps_btr * 100)
        out["BTR_strain_rate_max_per_K"] = put(self.rate_btr)
        out["PEEQ_DDC_pct"] = put(self.peeq_ddc * 100)
        out["eps_LIQ_pct"] = put(self.eps_liq * 100)
        U = self.u.reshape(-1, 3)
        ue = U[self.conn].mean(1)
        for i, n in enumerate(["ux_mm", "uy_mm", "uz_mm"]):
            out[n] = put(ue[:, i] * 1e3)
        out["u_mag_mm"] = put(np.linalg.norm(ue, axis=1) * 1e3)
        return out
