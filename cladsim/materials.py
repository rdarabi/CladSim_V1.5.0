"""Temperature-dependent material model (default: AISI 316L).

All user-facing tables use degC and engineering units (W/mK, J/kgK, GPa, MPa,
1e-6/K). Internally everything is converted to SI with temperatures in K.

Default values are representative literature data for 316L (thermophysical
data after Mills (2002) and Kim (1975, ANL-75-55); mechanical data compiled
from welding/AM simulation literature). Replace them with your own
measurements for quantitative work.
"""
import copy
import numpy as np

K0 = 273.15

DEFAULT_316L = {
    "name": "AISI 316L",
    "family": "steel",
    "rho": 7950.0,                 # kg/m3 (kept constant -> exact energy balance)
    "T_solidus_C": 1385.0,
    "T_liquidus_C": 1450.0,
    "latent_heat": 2.7e5,          # J/kg
    "melt_k_factor": 2.0,          # conductivity enhancement in the melt (Marangoni proxy)
    "emissivity": 0.45,
    "T_anneal_C": 1225.0,          # above this: stress-free (mechanical melting / annealing)
    "nu": 0.30,
    # [T_C, value]
    "k":        [[20, 14.0], [300, 17.5], [600, 21.5], [900, 25.5], [1200, 29.5], [1450, 33.0], [2500, 33.0]],
    "cp":       [[20, 500], [300, 540], [600, 580], [900, 620], [1200, 660], [1450, 720], [2500, 790]],
    "E_GPa":    [[20, 195], [200, 186], [400, 172], [600, 157], [800, 140], [1000, 115], [1200, 60], [1350, 10], [1450, 2]],
    "sy_MPa":   [[20, 300], [200, 230], [400, 200], [600, 175], [800, 130], [1000, 65], [1200, 20], [1350, 5]],
    "H_MPa":    [[20, 2000], [600, 1200], [1000, 400], [1350, 20]],
    "alpha_1e6": [[20, 15.5], [200, 16.5], [400, 17.5], [600, 18.2], [800, 18.8], [1000, 19.5], [1200, 20.0], [1450, 20.5]],
}


# Inconel 625: thermophysical data after Special Metals datasheet / Mills (2002);
# mechanical: annealed/as-deposited 625 trends.
IN625 = {
    "name": "Inconel 625", "family": "nickel",
    "rho": 8440.0, "T_solidus_C": 1290.0, "T_liquidus_C": 1350.0, "latent_heat": 2.27e5,
    "melt_k_factor": 2.0, "emissivity": 0.40, "T_anneal_C": 1050.0, "nu": 0.30,
    "k":        [[20, 9.8], [200, 12.5], [400, 15.4], [600, 18.4], [800, 21.4], [1000, 24.5], [1290, 28.5], [1350, 29.0], [2500, 29.0]],
    "cp":       [[20, 410], [200, 455], [400, 500], [600, 550], [800, 600], [1000, 645], [1290, 700], [1350, 720], [2500, 720]],
    "E_GPa":    [[20, 207], [200, 198], [400, 188], [600, 174], [800, 157], [1000, 133], [1150, 90], [1250, 30], [1350, 2]],
    "sy_MPa":   [[20, 490], [200, 450], [400, 420], [600, 400], [700, 380], [800, 300], [900, 200], [1000, 100], [1100, 40], [1250, 8]],
    "H_MPa":    [[20, 2500], [600, 2000], [900, 800], [1100, 100], [1250, 10]],
    "alpha_1e6": [[20, 12.8], [200, 13.1], [400, 13.7], [600, 14.6], [800, 15.5], [1000, 16.2], [1200, 17.0], [1350, 17.5]],
}

# Inconel 718 (non-aged, as-deposited): Special Metals datasheet / Mills (2002) / AM literature.
IN718 = {
    "name": "Inconel 718", "family": "nickel",
    "rho": 8190.0, "T_solidus_C": 1260.0, "T_liquidus_C": 1336.0, "latent_heat": 2.27e5,
    "melt_k_factor": 2.0, "emissivity": 0.40, "T_anneal_C": 1050.0, "nu": 0.29,
    "k":        [[20, 11.4], [200, 13.4], [400, 16.0], [600, 18.7], [800, 21.5], [1000, 24.5], [1260, 28.0], [1336, 29.6], [2500, 29.6]],
    "cp":       [[20, 435], [200, 460], [400, 490], [600, 530], [800, 570], [1000, 610], [1260, 650], [1336, 720], [2500, 720]],
    "E_GPa":    [[20, 200], [200, 190], [400, 180], [600, 167], [800, 152], [900, 140], [1000, 120], [1150, 60], [1260, 10], [1336, 2]],
    "sy_MPa":   [[20, 600], [400, 550], [600, 520], [700, 480], [800, 350], [900, 180], [1000, 80], [1100, 30], [1250, 5]],
    "H_MPa":    [[20, 1500], [600, 1300], [900, 500], [1100, 50], [1250, 5]],
    "alpha_1e6": [[20, 12.8], [200, 13.4], [400, 14.0], [600, 14.8], [800, 16.0], [1000, 17.0], [1200, 18.0], [1336, 18.5]],
}

# S355 structural carbon steel (substrate). NOTE: the alpha/gamma transformation is
# represented only through the cp peak; transformation strains (bainite/martensite
# in the HAZ) are not modelled.
S355 = {
    "name": "S355 carbon steel", "family": "carbon_steel",
    "rho": 7850.0, "T_solidus_C": 1450.0, "T_liquidus_C": 1510.0, "latent_heat": 2.7e5,
    "melt_k_factor": 2.0, "emissivity": 0.60, "T_anneal_C": 1100.0, "nu": 0.30,
    "k":        [[20, 51], [200, 48], [400, 42], [600, 36], [800, 26], [1000, 28], [1200, 30], [1500, 33], [2500, 33]],
    "cp":       [[20, 450], [200, 520], [400, 590], [600, 750], [700, 1000], [740, 1300], [780, 750], [800, 650], [1000, 640], [1450, 700], [2500, 750]],
    "E_GPa":    [[20, 210], [200, 200], [400, 180], [600, 130], [800, 60], [1000, 30], [1200, 10], [1450, 2]],
    "sy_MPa":   [[20, 355], [200, 320], [400, 260], [600, 150], [800, 50], [1000, 20], [1200, 8], [1400, 2]],
    "H_MPa":    [[20, 1500], [600, 600], [1000, 50], [1400, 5]],
    "alpha_1e6": [[20, 12.0], [200, 12.8], [400, 13.7], [600, 14.3], [800, 14.5], [1000, 15.0], [1450, 16.0]],
}

PRESETS = {"AISI 316L": DEFAULT_316L, "Inconel 625": IN625, "Inconel 718": IN718, "S355 carbon steel": S355}


def preset(name):
    return copy.deepcopy(PRESETS[name])


def default_material():
    return copy.deepcopy(DEFAULT_316L)


class Material:
    def __init__(self, d):
        self.d = d
        self.name = d.get("name", "material")
        self.family = d.get("family", "steel")
        self.rho = float(d["rho"])
        self.Ts = float(d["T_solidus_C"]) + K0
        self.Tl = float(d["T_liquidus_C"]) + K0
        self.L = float(d["latent_heat"])
        self.melt_k = float(d["melt_k_factor"])
        self.eps = float(d["emissivity"])
        self.T_anneal = float(d["T_anneal_C"]) + K0
        self.nu = float(d["nu"])
        self._tab = {}
        for key, scale in (("k", 1.0), ("cp", 1.0), ("E_GPa", 1e9), ("sy_MPa", 1e6),
                           ("H_MPa", 1e6), ("alpha_1e6", 1e-6)):
            a = np.asarray(d[key], float)
            order = np.argsort(a[:, 0])
            self._tab[key] = (a[order, 0] + K0, a[order, 1] * scale)
        self._build_tables()

    def _f(self, key, T):
        x, y = self._tab[key]
        return np.interp(T, x, y)

    def k(self, T):
        return self._f("k", T)

    def cp(self, T):
        return self._f("cp", T)

    def E(self, T):
        return self._f("E_GPa", T)

    def sy(self, T):
        return self._f("sy_MPa", T)

    def Hp(self, T):
        return self._f("H_MPa", T)

    def alpha(self, T):
        return self._f("alpha_1e6", T)

    # ------------------------------------------------------------------
    def _build_tables(self):
        """Uniform tables for fast lookup: k_eff(T), H(T) and T(H)."""
        self.T0_tab = 200.0
        self.dT_tab = 1.0
        Tg = np.arange(self.T0_tab, 6000.0 + 1e-9, self.dT_tab)
        ramp = np.clip((Tg - self.Tl) / 50.0, 0.0, 1.0)
        self.k_tab = self.k(Tg) * (1.0 + (self.melt_k - 1.0) * ramp)
        # volumetric enthalpy H = rho * (int cp dT + L * f_liquid)
        cp = self.cp(Tg)
        Hs = np.concatenate([[0.0], np.cumsum(0.5 * (cp[1:] + cp[:-1]) * np.diff(Tg))])
        fl = np.clip((Tg - self.Ts) / max(self.Tl - self.Ts, 1e-6), 0.0, 1.0)
        self.H_T = self.rho * (Hs + self.L * fl)
        self.T_grid = Tg
        n = 60000
        self.H0_tab = self.H_T[0]
        self.dH_tab = (self.H_T[-1] - self.H_T[0]) / (n - 1)
        Hu = self.H0_tab + self.dH_tab * np.arange(n)
        self.TofH_tab = np.interp(Hu, self.H_T, Tg)
        self.k_max = float(self.k_tab.max())
        self.rhocp_min = float(self.rho * cp.min())

    def H_of_T(self, T):
        return np.interp(T, self.T_grid, self.H_T)

    def T_of_H(self, H):
        return np.interp(H, self.H_T, self.T_grid)

    def k_eff(self, T):
        return np.interp(T, self.T_grid, self.k_tab)

    def rhocp_app(self, T):
        """Apparent volumetric heat capacity dH/dT (includes latent heat)."""
        return (self.H_of_T(T + 1.0) - self.H_of_T(T - 1.0)) / 2.0
