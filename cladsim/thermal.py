"""Transient 3-D heat conduction with moving Goldak source and element birth.

Finite-volume on a uniform voxel grid; enthalpy formulation (latent heat exact),
temperature-dependent k (with melt-pool enhancement), convection + radiation on
every exposed face, contact conductance on the substrate bottom.

Explicit enthalpy stepping during deposition (numba-accelerated if available),
implicit backward-Euler (CG) during long laser-off periods and final cooling.
"""
import math
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

SIGMA = 5.670374419e-8

try:
    from numba import njit, prange
    HAVE_NUMBA = True
except Exception:  # pragma: no cover
    HAVE_NUMBA = False

if HAVE_NUMBA:
    @njit(cache=True, inline="always")
    def _lin(tab, r, x0, inv_d, x):
        """Linear interpolation in row r of a 2-D uniform table."""
        f = (x - x0) * inv_d
        n = tab.shape[1]
        if f <= 0.0:
            return tab[r, 0]
        if f >= n - 1:
            return tab[r, n - 1]
        i = int(f)
        w = f - i
        return tab[r, i] * (1.0 - w) + tab[r, i + 1] * w

    @njit(parallel=True, cache=True)
    def _explicit_numba(T, H, act, mid, Q, ktab, kT0, kinv, Ttab, H0, Hinv, es, dt, dx,
                        h_side, h_bot, Tamb, Tbot, Hn, Tn):
        nx, ny, nz = T.shape
        idx2 = 1.0 / (dx * dx)
        idx1 = 1.0 / dx
        for i in prange(nx):
            for j in range(ny):
                for k in range(nz):
                    if act[i, j, k] == 0:
                        Hn[i, j, k] = H[i, j, k]
                        Tn[i, j, k] = T[i, j, k]
                        continue
                    Tc = T[i, j, k]
                    mc = mid[i, j, k]
                    kc = _lin(ktab, mc, kT0, kinv, Tc)
                    s = 0.0
                    ne = 0
                    nb = 0
                    if i > 0 and act[i - 1, j, k]:
                        Tm = T[i - 1, j, k]; km = _lin(ktab, mid[i - 1, j, k], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    else:
                        ne += 1
                    if i < nx - 1 and act[i + 1, j, k]:
                        Tm = T[i + 1, j, k]; km = _lin(ktab, mid[i + 1, j, k], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    else:
                        ne += 1
                    if j > 0 and act[i, j - 1, k]:
                        Tm = T[i, j - 1, k]; km = _lin(ktab, mid[i, j - 1, k], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    else:
                        ne += 1
                    if j < ny - 1 and act[i, j + 1, k]:
                        Tm = T[i, j + 1, k]; km = _lin(ktab, mid[i, j + 1, k], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    else:
                        ne += 1
                    if k > 0 and act[i, j, k - 1]:
                        Tm = T[i, j, k - 1]; km = _lin(ktab, mid[i, j, k - 1], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    elif k == 0:
                        nb += 1
                    else:
                        ne += 1
                    if k < nz - 1 and act[i, j, k + 1]:
                        Tm = T[i, j, k + 1]; km = _lin(ktab, mid[i, j, k + 1], kT0, kinv, Tm)
                        s += 2.0 * kc * km / (kc + km) * (Tm - Tc)
                    else:
                        ne += 1
                    qs = h_side * (Tc - Tamb) + es[mc] * (Tc ** 4 - Tamb ** 4)
                    qb = h_bot * (Tc - Tbot)
                    hn = H[i, j, k] + dt * (s * idx2 + Q[i, j, k] - (ne * qs + nb * qb) * idx1)
                    Hn[i, j, k] = hn
                    Tn[i, j, k] = _lin(Ttab, mc, H0[mc], Hinv[mc], hn)


class MatSet:
    """One or more materials addressed by a per-cell material id (0 = clad/deposit)."""

    def __init__(self, mats):
        self.mats = list(mats)
        self.k_tab = np.ascontiguousarray(np.stack([m.k_tab for m in self.mats]))
        self.T0 = self.mats[0].T0_tab
        self.kinv = 1.0 / self.mats[0].dT_tab
        self.TofH = np.ascontiguousarray(np.stack([m.TofH_tab for m in self.mats]))
        self.H0 = np.array([m.H0_tab for m in self.mats])
        self.Hinv = np.array([1.0 / m.dH_tab for m in self.mats])
        self.es = np.array([m.eps * SIGMA for m in self.mats])
        self.Ts = np.array([m.Ts for m in self.mats])
        self.Tl = np.array([m.Tl for m in self.mats])
        self.k_max = max(m.k_max for m in self.mats)
        self.rhocp_min = min(m.rhocp_min for m in self.mats)

    def __len__(self):
        return len(self.mats)

    def cell(self, fn, T, mid):
        """Evaluate Material.<fn>(T) with each value's own material."""
        T = np.asarray(T, float)
        if len(self.mats) == 1:
            return getattr(self.mats[0], fn)(T)
        out = np.empty_like(T)
        for i, m in enumerate(self.mats):
            sel = mid == i
            if sel.any():
                out[sel] = getattr(m, fn)(T[sel])
        return out


def exposure(A):
    """Number of exposed faces per cell (sides/top) and bottom-of-domain faces."""
    Ap = np.pad(A, 1, constant_values=False)
    c = Ap[1:-1, 1:-1, 1:-1]
    ne = np.zeros(A.shape, np.int8)
    for sl in ((slice(0, -2), slice(1, -1), slice(1, -1)), (slice(2, None), slice(1, -1), slice(1, -1)),
               (slice(1, -1), slice(0, -2), slice(1, -1)), (slice(1, -1), slice(2, None), slice(1, -1)),
               (slice(1, -1), slice(1, -1), slice(2, None))):
        ne += (c & ~Ap[sl]).astype(np.int8)
    below = (c & ~Ap[1:-1, 1:-1, 0:-2])
    nb = np.zeros(A.shape, np.int8)
    nb[:, :, 0] = below[:, :, 0]
    below[:, :, 0] = False
    ne += below.astype(np.int8)
    return ne, nb


class ThermalModel:
    def __init__(self, grid, ms, env, active0, t_act, mid=None):
        self.g = grid
        self.ms = ms
        self.mid = (np.zeros(grid.shape, np.uint8) if mid is None else mid.astype(np.uint8))
        self.Ts_cell = ms.Ts[self.mid]
        self.Tamb = env["T_ambient_C"] + 273.15
        self.Tbot = env.get("T_table_C", env["T_ambient_C"]) + 273.15
        self.Tpowder = env["T_powder_C"] + 273.15
        self.h_side = float(env["h_conv"])
        self.h_bot = float(env["h_bottom"])
        self.es_cell = ms.es[self.mid]
        T0 = env["T_preheat_C"] + 273.15
        self.active = active0.copy()
        self.t_act = t_act
        self.T = np.full(grid.shape, self.Tamb)
        self.T[self.active] = T0
        self.H = ms.cell("H_of_T", self.T, self.mid)
        self.Q = np.zeros(grid.shape)
        self.Tpeak = self.T.copy()
        self.Tpeak[~self.active] = 0.0
        nan = np.full(grid.shape, np.nan, np.float32)
        self.G = nan.copy(); self.Rv = nan.copy(); self.cool = nan.copy(); self.t_sol = nan.copy()
        self._Hn = np.empty_like(self.H)
        self._Tn = np.empty_like(self.T)
        self._act8 = self.active.astype(np.uint8)
        self.ne, self.nb = exposure(self.active)
        self.energy_in = 0.0
        self.numba = HAVE_NUMBA
        # local window for heat source
        self._win = None

    # --------------------------------------------------------------
    def stable_dt(self, safety=0.9):
        dx = self.g.dx
        return safety * dx * dx * self.ms.rhocp_min / (6.0 * self.ms.k_max + 3.0 * dx * (self.h_side + 2000.0))

    def activate_cells(self, idx):
        """Switch on cells (flat indices) at the powder temperature."""
        self.active.ravel()[idx] = True
        self.T.ravel()[idx] = self.Tpowder
        mids = self.mid.ravel()[idx]
        self.H.ravel()[idx] = self.ms.cell("H_of_T", np.full(len(idx), self.Tpowder), mids)
        self.Tpeak.ravel()[idx] = np.maximum(self.Tpeak.ravel()[idx], self.Tpowder)
        self._act8.ravel()[idx] = 1
        self._exposure_dirty = True

    def set_source(self, p, d, P_abs, gp):
        """Goldak double ellipsoid, discretely normalised to P_abs [W]."""
        if self._win is not None:
            self.Q[self._win] = 0.0
            self._win = None
        if P_abs <= 0:
            return 0.0
        g = self.g
        a, b, cf, cr = gp["a"], gp["b"], gp["cf"], gp["cr"]
        R = 2.0 * max(a, cf, cr)
        lo = g.index_of(p - np.array([R, R, 2.0 * b]))
        hi = g.index_of(p + np.array([R, R, g.dx])) + 1
        win = tuple(slice(lo[i], hi[i]) for i in range(3))
        X = g.xc[win[0]][:, None, None] - p[0]
        Y = g.yc[win[1]][None, :, None] - p[1]
        Z = p[2] - g.zc[win[2]][None, None, :]
        xl = X * d[0] + Y * d[1]
        yl = -X * d[1] + Y * d[0]
        front = xl >= 0
        c = np.where(front, cf, cr)
        f = np.where(front, gp["ff"], gp["fr"])
        q = f * np.exp(-3 * xl ** 2 / c ** 2 - 3 * yl ** 2 / a ** 2 - 3 * np.maximum(Z, 0) ** 2 / b ** 2)
        q = q * (Z >= -0.5 * g.dx) * self.active[win]
        s = q.sum()
        if s <= 0:
            return 0.0
        self.Q[win] = q * (P_abs / (s * g.dx ** 3))
        self._win = win
        return P_abs

    def step_explicit(self, dt):
        ms = self.ms
        Told = self.T
        if self.numba:
            _explicit_numba(self.T, self.H, self._act8, self.mid, self.Q, ms.k_tab, ms.T0, ms.kinv,
                            ms.TofH, ms.H0, ms.Hinv, ms.es, dt, self.g.dx, self.h_side, self.h_bot,
                            self.Tamb, self.Tbot, self._Hn, self._Tn)
            if self._win is not None:
                self.energy_in += float(self.Q[self._win].sum()) * self.g.dx ** 3 * dt
            self._post(Told, self._Tn, dt)
            self.H, self._Hn = self._Hn, self.H
            self.T, self._Tn = self._Tn, self.T
        else:
            Hn, Tn = self._explicit_numpy(dt)
            if self._win is not None:
                self.energy_in += float(self.Q[self._win].sum()) * self.g.dx ** 3 * dt
            self._post(Told, Tn, dt)
            self.H, self.T = Hn, Tn

    def _explicit_numpy(self, dt):
        if getattr(self, "_exposure_dirty", False):
            self.ne, self.nb = exposure(self.active)
            self._exposure_dirty = False
        A, T, dx = self.active, self.T, self.g.dx
        k = self.ms.cell("k_eff", T, self.mid)
        div = np.zeros_like(T)
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3
            a[ax] = slice(None, -1); b[ax] = slice(1, None)
            a, b = tuple(a), tuple(b)
            both = A[a] & A[b]
            kf = np.where(both, 2 * k[a] * k[b] / (k[a] + k[b]), 0.0)
            q = kf * (T[b] - T[a])
            div[a] += q
            div[b] -= q
        qs = self.h_side * (T - self.Tamb) + self.es_cell * (T ** 4 - self.Tamb ** 4)
        qb = self.h_bot * (T - self.Tbot)
        dH = dt * (div / dx ** 2 + self.Q - (self.ne * qs + self.nb * qb) / dx)
        Hn = np.where(A, self.H + dH, self.H)
        Tn = np.where(A, self.ms.cell("T_of_H", Hn, self.mid), T)
        return Hn, Tn

    def _post(self, Told, Tn, dt):
        A = self.active
        np.maximum(self.Tpeak, np.where(A, Tn, 0.0), out=self.Tpeak)
        Ts = self.Ts_cell
        cross = A & (Told > Ts) & (Tn <= Ts)
        if cross.any():
            I = np.nonzero(cross)
            rate = (Told[I] - Tn[I]) / dt
            G = self._grad_mag(Tn, I)
            self.cool[I] = rate
            self.G[I] = G
            self.Rv[I] = rate / np.maximum(G, 1.0)
            self.t_sol[I] = self.time_now + dt if hasattr(self, "time_now") else np.nan

    def _grad_mag(self, T, I):
        A = self.active
        sh = np.array(self.g.shape)
        g2 = np.zeros(len(I[0]))
        for ax in range(3):
            ip = [np.array(c) for c in I]; im = [np.array(c) for c in I]
            ip[ax] = np.minimum(ip[ax] + 1, sh[ax] - 1)
            im[ax] = np.maximum(im[ax] - 1, 0)
            ap = A[tuple(ip)] & (ip[ax] != I[ax]); am = A[tuple(im)] & (im[ax] != I[ax])
            Tc = T[I]
            Tp = np.where(ap, T[tuple(ip)], Tc); Tm = np.where(am, T[tuple(im)], Tc)
            n = ap.astype(float) + am.astype(float)
            gr = np.where(n > 0, (Tp - Tm) / (np.maximum(n, 1) * self.g.dx), 0.0)
            g2 += gr ** 2
        return np.sqrt(g2)

    def step_implicit(self, dt, tol=1e-8):
        """Backward Euler with apparent heat capacity and linearised radiation."""
        if self._win is not None:
            self.Q[self._win] = 0.0
            self._win = None
        if getattr(self, "_exposure_dirty", False):
            self.ne, self.nb = exposure(self.active)
            self._exposure_dirty = False
        A, T, dx, ms = self.active, self.T, self.g.dx, self.ms
        n = int(A.sum())
        idx = -np.ones(self.g.shape, np.int64)
        idx[A] = np.arange(n)
        Ta = T[A]
        mA = self.mid[A]
        k = ms.cell("k_eff", T, self.mid)
        cap = ms.cell("rhocp_app", Ta, mA) / dt
        diag = cap.copy()
        rows, cols, vals = [], [], []
        for ax in range(3):
            a = [slice(None)] * 3; b = [slice(None)] * 3
            a[ax] = slice(None, -1); b[ax] = slice(1, None)
            a, b = tuple(a), tuple(b)
            both = A[a] & A[b]
            ka, kb = k[a][both], k[b][both]
            kf = 2 * ka * kb / (ka + kb) / dx ** 2
            ia, ib = idx[a][both], idx[b][both]
            rows += [ia, ib]; cols += [ib, ia]; vals += [-kf, -kf]
            diag += np.bincount(ia, kf, n) + np.bincount(ib, kf, n)
        hr = self.es_cell[A] * (Ta ** 2 + self.Tamb ** 2) * (Ta + self.Tamb)
        hs = (self.h_side + hr) * self.ne[A] / dx
        hb = self.h_bot * self.nb[A] / dx
        diag += hs + hb
        rhs = cap * Ta + hs * self.Tamb + hb * self.Tbot
        rows.append(np.arange(n)); cols.append(np.arange(n)); vals.append(diag)
        K = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
        M = sp.diags(1.0 / diag)
        try:
            x, info = spla.cg(K, rhs, x0=Ta, rtol=tol, maxiter=2000, M=M)
        except TypeError:
            x, info = spla.cg(K, rhs, x0=Ta, tol=tol, maxiter=2000, M=M)
        Told = T.copy()
        Tn = T.copy()
        Tn[A] = x
        self._post(Told, Tn, dt)
        self.T = Tn
        self.H[A] = ms.cell("H_of_T", x, mA)

    def internal_energy(self):
        """Sensible+latent energy stored in active cells relative to H(T_ambient) [J]."""
        A = self.active
        mA = self.mid[A]
        return float((self.H[A] - self.ms.cell("H_of_T", np.full(int(A.sum()), self.Tamb), mA)).sum() * self.g.dx ** 3)
