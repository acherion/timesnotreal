"""Separate present composition from its history. All times internally in H0^-1.

The fitting code uses CAMB's own photon and neutrino backgrounds. The tabulated
PPF fluid models an effective w; it is not a perturbation theory for a parent.
"""
from dataclasses import dataclass
from functools import lru_cache

import camb
import numpy as np
from scipy.integrate import cumulative_trapezoid

PHI = (1 + np.sqrt(5)) / 2
P = 2 / PHI**7
DEPTH = 2 * PHI**2
L = -DEPTH * np.log1p(-P)
ODE = np.exp(-L)
OM = 1 - ODE
OB = 1 - ODE * (3 - PHI)
NS = 1 - PHI**-7
MNU = 0.06
HUBBLE_GYR = 977.79222  # divide by H0 in km/s/Mpc
DRAIN = 3 * 0.133
INFLOWS = ("switch", "fading", "balanced-switch", "balanced-fading",
           "early-switch", "early-fading")
CLOCKS = ("boundary", "original", "proper", "conformal", "equality", "free")


class InvalidHistory(ValueError):
    """Physical-domain rejection, distinct from a numerical or data error."""


@lru_cache(maxsize=4)
def background_grid(refine=1):
    """u = -ln(a), today first. Tabulate a^4 rho in physical-density units."""
    u = np.r_[np.linspace(0, 2, 1600 * refine, endpoint=False),
              np.linspace(2, 20, 1800 * refine + 1)]
    p = camb.set_params(H0=67.5, ombh2=.0224, omch2=.12, mnu=MNU)
    r = camb.get_background(p, no_thermo=True)
    rho = r.get_background_densities(np.exp(-u), vars=["photon", "neutrino", "nu"])
    factor = (299792.458 / 100)**2 / 3
    light = (rho["photon"][0] + rho["neutrino"][0]) * factor
    total = light + rho["nu"] * factor
    return u, light, total, p.omnuh2


def partition(H0, rounded=False):
    """Return omega_b, omega_c, n_s; omega_m includes one massive neutrino.

    In the exact test the three ratios split today's non-radiation budget.
    The rounded option reproduces the earlier 0.312 convention as a control.
    """
    h2 = (H0 / 100)**2
    _, light, _, nu = background_grid()
    if rounded:
        return OB * h2, (.312 - OB) * h2 - MNU / 93.14, .9656
    return OB * (h2 - light), (OM - OB) * (h2 - light) - nu, NS


@dataclass
class History:
    u: np.ndarray
    E: np.ndarray
    ratio: np.ndarray          # rho_de / rho_de(today), NOT Omega_de(z)
    w: np.ndarray
    age: float                 # H0 t0
    gross: float               # integral of the positive-sign drain coefficient
    fraction: float            # surviving share of today's reservoir from arrivals
    amplitude: float           # S prefactor / (rho_crit,0 H0)

    def table(self):
        return np.exp(-self.u[::-1]), self.w[::-1].copy()

    def summary(self, H0):
        # Only sign changes, not the asymptotic approach to -1.
        y = self.w + 1
        ix = np.flatnonzero(y[1:] * y[:-1] < 0)
        crosses = [np.expm1(self.u[i] - y[i] * (self.u[i+1] - self.u[i])
                           / (y[i+1] - y[i])) for i in ix]
        return dict(Ht=self.age, age_Gyr=self.age * HUBBLE_GYR / H0,
                    w0=self.w[0], w034=np.interp(np.log1p(.34), self.u, self.w),
                    w1=np.interp(np.log(2), self.u, self.w), w_min=self.w.min(),
                    crossings=crosses, birth_over_today=self.ratio[-1],
                    gross=self.gross, F=self.fraction, source_A=self.amplitude)


def history(name, H0, wb, wc, shape=(), *, refine=1, width=.012):
    """Solve the coupled clock and expansion by fixed-point quadrature.

    With s = H0(t0-t), T = H0 t0, g = Gamma/H0 and source A f(s),
    x(s) = exp(D(s)) [x0 - A I(s)], I(s) = int_0^s exp(-D(u)) f(u) du,
    D(s) = g s for a constant drain.
    Parametrize by F = A I(T)/x0, avoiding unphysical negative birth densities.
    'balanced' enforces the birth ratio by changing the GROSS drain, not by
    silently assuming that the same amount can be spent twice. 'early'
    assigns just the extra cost to the equality clock, a timing sensitivity
    experiment; it still spends more than L.
    """
    u, _, radiation, _ = background_grid(refine)
    h2 = (H0 / 100)**2
    inv_a = np.exp(u)
    other = (wb + wc + radiation * inv_a) * inv_a**3 / h2
    de = 1 - other[0]
    if wb <= 0 or wc <= 0 or de <= 0:
        raise InvalidHistory("non-positive present density")
    F = A = 0.
    if name in INFLOWS:
        F, scale = shape
        if not (0 <= F < 1 and scale > 0 and width > 0):
            raise InvalidHistory("arrival domain")
    elif name == "empty":
        if len(shape) != 1 or not shape[0] > 0:
            raise InvalidHistory("empty history requires a positive fading time")
        F = 1.
        decay = HUBBLE_GYR / (H0 * shape[0])
    elif name not in CLOCKS:
        raise ValueError(f"unknown clock {name}")

    def integral(values):
        return cumulative_trapezoid(values, u, initial=0.)

    if name == "equality" or name.startswith("early-"):
        # Matter share normalized to unity today; a_eq uses relativistic neutrinos.
        eq = radiation[-1] / (wb + wc)
        depth = (1 + eq) / (1 + eq * inv_a)
        early = 1 - depth
        early_slope = depth * eq * inv_a / (1 + eq * inv_a)
    E = np.sqrt(other + de)
    for _ in range(32):
        ds = 1 / E
        s = integral(ds)
        T = s[-1]
        if name == "conformal":
            eta = integral(inv_a * ds)
            gross = L
            ratio = np.exp(L * eta / eta[-1])
            slope = L * inv_a * ds / eta[-1]
        elif name == "equality":
            gross = L
            ratio = np.exp(L * early)
            slope = L * early_slope
        elif name == "empty":
            # The F=1 solution is not obtained by subtracting nearly equal
            # floating-point numbers. Integrate age from the radiation end.
            age = -cumulative_trapezoid(ds[::-1], u[::-1], initial=0.)[::-1] + ds[-1]/2
            delta = decay - DRAIN
            kernel = age if abs(delta) < 1e-12 else -np.expm1(-delta * age) / delta
            gross = DRAIN * age[0]
            A = de * np.exp(gross) / kernel[0]
            ratio = np.exp(DRAIN * s) * kernel / kernel[0]
            slope = (DRAIN - np.exp(-delta * age) / kernel) * ds
        else:
            g = DRAIN
            if name == "boundary":
                g = 0.
            elif name == "proper" or name.startswith("balanced-"):
                g = (L - np.log1p(-F)) / T
            elif name == "free":
                g = 3 * shape[0]
            gross = g * T
            ratio = np.exp(g * s)
            slope = g * ds
            if name.startswith("early-"):
                # Fix the total, not the observed trajectory. Normalize the
                # early term at the same finite integration limit used for I.
                extra = -np.log1p(-F)
                gross = L + extra
                ratio = np.exp(L * s / T + extra * early / early[-1])
                slope = L * ds / T + extra * early_slope / early[-1]
            if F:
                if name.endswith("switch"):
                    # Resolve the switch before passing w(a) to a cubic spline.
                    source = .5 * (1 + np.tanh((u - np.log1p(scale)) / width))
                else:
                    source = np.exp((s - T) * HUBBLE_GYR / (H0 * scale))
                I = integral(source * ds / ratio)
                A = F * de / I[-1]
                ratio *= 1 - F * I / I[-1]
                if name.startswith("early-"):
                    slope -= A * source * ds / (de * ratio)
                else:
                    slope = (g - A * source / (de * ratio)) * ds
        new = np.sqrt(other + de * ratio)
        if np.max(np.abs(E / new - 1)) < 1e-10:
            break
        E = new
    else:
        raise InvalidHistory("no self-consistent background")
    w = -1 + slope / 3
    if not np.all(np.isfinite(w)) or w.min() < -6 or w.max() > .5:
        raise InvalidHistory("outside PPF study range")
    return History(u, new, ratio, w, T, gross, F, A)
