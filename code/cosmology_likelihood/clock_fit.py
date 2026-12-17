"""Matched clock and arrival fits. See README for inputs, bounds and run commands."""
import argparse
import json
import os
from pathlib import Path

import camb
import numpy as np
from scipy.optimize import brentq, minimize

from clock_models import (CLOCKS, INFLOWS, MNU, InvalidHistory, background_grid,
                          history, partition)
from measured import Distances

UNLOCKED = ("lcdm", "cpl", "empty-open")
CASES = UNLOCKED + ("partial", "empty") + CLOCKS + INFLOWS
BLOCKS = ("late", "planck", "joint", "planck-bao", "planck-sn")
# Starting points are near the earlier controls, not external priors.
START = dict(lcdm=68.32, partial=66.53, original=65.93, proper=65.93,
             conformal=66.9, equality=67.56, boundary=67.56, free=67.56,
             switch=67.5, fading=67.5, empty=67.58, cpl=67.5)
SHAPE = {
    # (initial value, simplex step, min, max)
    "C": (.0, .007, -.15, .30),
    "F": (.84, .04, 0., .99),
    "z_end": (.61, .035, .03, 3.),
    "t_acc": (3.65, .25, .4, 30.),
    "w0": (-.81, .035, -2., -.3),
    "wa": (-.72, .12, -3.5, 1.5),
}


def parameters(case, block):
    """(value, step, lower bound, upper bound) for the minimizer."""
    late = block == "late"
    specs = {}
    if not late:
        specs.update(H0=(START.get(case, 66.), .09, 60., 76.),
                     amp=(3.04, .005, 2.8, 3.3),
                     tau=(.055, .004, .02, .12),
                     Ap=(1.0005, .0017, .98, 1.02))
    if case in UNLOCKED:
        if late:
            specs.update(om=(.31, .012, .1, .6))
        else:
            specs.update(wb=(.0225, .00009, .019, .026),
                         wc=(.1178 if case == "lcdm" else .119, .00035, .08, .16),
                         ns=(.970 if case == "lcdm" else .966, .002, .93, 1.))
    if case == "partial" and not late:
        specs.update(wb=(.02279, .00008, .019, .026))
    if case in INFLOWS:
        keys = ("F", "z_end" if case.endswith("switch") else "t_acc")
    elif case in ("empty", "empty-open"):
        keys = ("t_acc",)
    elif case == "free":
        keys = ("C",)
    elif case == "cpl":
        keys = ("w0", "wa")
    else:
        keys = ()
    specs.update({k: SHAPE[k] for k in keys})
    return specs, keys


def model(case, point, rounded=False, refine=1, width=.012):
    H = point.get("H0", 67.5)
    h2 = (H / 100)**2
    b, c, n = partition(H, rounded)
    nu = background_grid()[3]
    if case not in UNLOCKED:
        forbidden = {"wc", "om", "ns"}
        if case != "partial":
            forbidden.add("wb")
        if forbidden.intersection(point):
            raise ValueError(f"{case}: cannot override the locked composition or tilt")
    if case == "partial":
        c += b - point.get("wb", b)
    b = point.get("wb", b)
    if "om" in point:
        c = point["om"] * h2 - b - nu
    c, n = point.get("wc", c), point.get("ns", n)
    tau, A = point.get("tau", .055), point.get("Ap", 1.)
    lnAs = point.get("amp", 3.04) + 2 * (tau - .055) + 2 * np.log(A)
    if not (2.9 <= lnAs <= 3.2):
        raise InvalidHistory("amplitude bound")
    p = camb.set_params(H0=H, ombh2=b, omch2=c, mnu=MNU, tau=tau,
                        As=1e-10 * np.exp(lnAs), ns=n, lmax=2700, lens_potential_accuracy=1)
    hist = None
    if case == "cpl":
        if point["w0"] + point["wa"] >= 0:
            raise InvalidHistory("early CPL bound")
        p.set_dark_energy(w=point["w0"], wa=point["wa"], dark_energy_model="ppf")
    elif case != "lcdm":
        _, keys = parameters(case, "joint")
        name = {"partial": "original", "empty-open": "empty"}.get(case, case)
        hist = history(name, H, b, c, [point[k] for k in keys], refine=refine, width=width)
        if name != "boundary" and np.any(hist.w != -1):
            de = camb.dark_energy.DarkEnergyPPF()
            de.set_w_a_table(*hist.table())
            p.DarkEnergy = de
    return p, hist


class Planck:
    """Same high-l Plik-lite, low TT/EE and calibration as plikfit.py."""
    def __init__(self, packages):
        from cobaya.likelihoods.planck_2018_highl_plik.TTTEEE_lite_native import TTTEEE_lite_native
        from cobaya.likelihoods.planck_2018_lowl.TT import TT
        from cobaya.likelihoods.planck_2018_lowl.EE import EE
        self.hi, self.tt, self.ee = [cls(packages_path=packages)
                                     for cls in (TTTEEE_lite_native, TT, EE)]

    def __call__(self, results, A):
        cl = results.get_total_cls(CMB_unit="muK")
        return float(self.hi.get_chi_squared(0, cl[:, 0], cl[:, 3], cl[:, 1], A)
                     - 2 * self.tt.log_likelihood(cl[:, 0], A)
                     - 2 * self.ee.log_likelihood(cl[:, 1], A) + ((A - 1) / .0025)**2)


class Study:
    def __init__(self, args):
        self.args = args
        self.data = Distances(args.data)
        self.cmb = None if args.block == "late" else Planck(args.packages)

    def evaluate(self, case, point, *, warm=False, report=False):
        """Warm-start geometry is never included in a reported fit statistic."""
        a = self.args
        p, hist = model(case, point, a.rounded, a.refine, a.width)
        late = a.block == "late"
        r = camb.get_background(p) if warm or late else camb.get_results(p)
        d = r.get_derived_params()
        pieces = self.data.scores(r, floating=late, drop_lrg2=a.drop_lrg2)
        cost = 0.
        if a.block in ("late", "joint", "planck-bao"):
            cost += pieces["bao"]
        if a.block in ("late", "joint", "planck-sn"):
            cost += pieces["sn"]
        if warm:
            return cost + ((d["thetastar"] - 1.0411) / .00031)**2 + (
                (p.ombh2 - .02237) / .00015)**2 + ((p.ombh2 + p.omch2 - .1424) / .0012)**2
        if not late:
            pieces["cmb"] = self.cmb(r, point["Ap"])
            cost += pieces["cmb"]
        if not np.isfinite(cost):
            raise InvalidHistory("non-finite score")
        if not report:
            return float(cost)
        h2 = (p.H0 / 100)**2
        out = dict(case=case, total=cost, **pieces)
        if not late:
            out.update(omega_b=p.ombh2, omega_c=p.omch2, Om=p.omegam, Ob=p.ombh2 / h2,
                       ns=p.InitPower.ns, lnAs=np.log(1e10 * p.InitPower.As),
                       theta100=d["thetastar"], rd=d["rdrag"])
            p.set_matter_power(redshifts=[0.], kmax=2.)
            out["S8"] = camb.get_results(p).get_sigma8_0() * np.sqrt(p.omegam / .3)
        if hist is not None:
            out.update(hist.summary(p.H0))
            # Verify what CAMB actually used after PPF interpolation.
            pick = np.linspace(0, len(hist.u)-1, 501, dtype=int)
            hz = r.hubble_parameter(np.expm1(hist.u[pick]))
            out["max_E_error"] = np.max(np.abs(hz / (p.H0 * hist.E[pick]) - 1))
        return out

    def fit(self, case, *, t_acc=None):
        a = self.args
        specs, keys = parameters(case, a.block)
        fixed = {}
        if a.fraction is not None:
            if case not in INFLOWS or not 0 <= a.fraction < 1:
                raise ValueError("--fraction requires an inflow model and 0 <= F < 1")
            fixed["F"] = a.fraction
            del specs["F"]
        if a.rate is not None:
            if case != "free" or not -.15 <= a.rate <= .30:
                raise ValueError("--rate requires a free clock and -.15 <= C <= .30")
            fixed["C"] = a.rate
            del specs["C"]
        if t_acc is not None:
            if case != "empty" or not .4 <= t_acc <= 30:
                raise ValueError("--times requires the empty case and times in [0.4, 30] Gyr")
            fixed["t_acc"] = t_acc
            del specs["t_acc"]
        start = {k: spec[0] for k, spec in specs.items()}
        start.update(fixed)
        bounds = {k: v[2:] for k, v in specs.items()}
        if a.block in ("planck", "planck-sn") and case == "lcdm":
            start.update(H0=67.30, wb=.02236, wc=.12006, ns=.965)
        if case in ("empty", "empty-open") and t_acc is None:
            start.update(t_acc=3.48)
        if case == "empty-open" and a.block != "late":
            start.update(H0=67.59, wb=.02236, wc=.11942)
        if a.start:
            start.update({k: v for k, v in a.start.items() if k in specs})

        def score(point, warm=False):
            if any(not lo <= point[k] <= hi for k, (lo, hi) in bounds.items()):
                return 1e12
            try:
                return self.evaluate(case, point, warm=warm)
            except InvalidHistory:
                return 1e12

        if a.block != "late" and case in INFLOWS and not a.start:
            # Find a viable start in the narrow acoustic valley. Only a seed.
            s = keys[1]
            grid = (.08, .25, .5, .7, .85, .96) if not fixed else (fixed["F"],)
            times = (.1, .3, .55, .75, 1.2) if s == "z_end" else (1., 2.5, 4., 8., 20.)
            if a.wide_seeds:
                times = (.03, *times) if s == "z_end" else (*times, 30.)
            pts = [dict(start, H0=67.55, F=f, **{s: t}) for f in grid for t in times]
            if not fixed:
                pts.append(dict(start, H0=65.94, F=0.))
            best = min(pts, key=lambda pt: score(pt, True))
            varying = ["H0", s] if fixed else ["H0", "F", s]

            def warm_point(v):
                return dict(start, **dict(zip(varying, v)))

            seed = minimize(lambda v: score(warm_point(v), True),
                            [best[k] for k in varying], method="Nelder-Mead",
                            options=dict(maxfev=300, xatol=1e-4))
            start = warm_point(seed.x)
        if not specs:  # fixed shape with both absolute scales profiled analytically
            out = self.evaluate(case, fixed, report=True)
            if fixed:
                out["point"] = fixed
            return out

        names = list(specs)
        step = np.array([specs[k][1] for k in names])
        center = np.array([start[k] for k in names])
        for i, k in enumerate(names):
            if center[i] + step[i] > bounds[k][1]:
                step[i] *= -1
        if score(start) >= 1e12:
            raise ValueError(f"Invalid initial parameters: {start}")

        def unpack(v):
            return dict(fixed, **dict(zip(names, center + v * step)))

        n = len(names)
        result = minimize(lambda v: score(unpack(v)), np.zeros(n), method="Nelder-Mead",
                          options=dict(initial_simplex=np.vstack((np.zeros(n), np.eye(n))),
                                       maxfev=a.maxfev, xatol=.0001 if a.block == "late" else .009,
                                       fatol=.003, adaptive=True))
        point = unpack(result.x)
        out = self.evaluate(case, point, report=True)
        out.update(point=point, nfev=result.nfev, converged=bool(result.success))
        if case == "free" and a.block == "late":
            def target(c):
                return score({"C": c}) - out["total"] - 1.
            out["C_profile"] = [brentq(target, -.15, point["C"]), brentq(target, point["C"], .30)]
        return out


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("block", choices=BLOCKS)
    cli.add_argument("cases", choices=CASES, nargs="+")
    cli.add_argument("--packages", default=os.environ.get("COBAYA_PACKAGES_PATH", "cobaya_packages"))
    cli.add_argument("--data", help="directory of unmodified release files; default: gh api, in memory")
    cli.add_argument("--rounded", action="store_true", help="match the earlier 0.312 convention")
    cli.add_argument("--drop-lrg2", action="store_true")
    cli.add_argument("--refine", type=int, choices=[1, 2, 4], default=1)
    cli.add_argument("--width", type=float, default=.012)
    cli.add_argument("--wide-seeds", action="store_true",
                     help="also seed the arrival fit at z_end=0.03 or t_acc=30 Gyr")
    cli.add_argument("--fraction", type=float, help="profile an inflow at a specified F")
    cli.add_argument("--rate", type=float, help="profile the free clock at a specified signed C")
    cli.add_argument("--times", type=float, nargs="+",
                     help="profile the empty limit at each specified fading time in Gyr")
    cli.add_argument("--maxfev", type=int, default=1000)
    cli.add_argument("--start", type=json.loads, help="explicit start as a JSON object, skips warm seed")
    cli.add_argument("--out", type=Path, help="optional result file, not a chain")
    args = cli.parse_args()
    exp = Study(args)
    results = []
    for case in args.cases:
        for time in args.times or [None]:
            row = exp.fit(case, t_acc=time)
            print(json.dumps(row, default=float, allow_nan=False), flush=True)
            results.append(row)
    if args.out:
        settings = {k: v for k, v in vars(args).items() if k not in ("packages", "data", "out")}
        payload = dict(settings=settings, camb=camb.__version__, results=results)
        args.out.write_text(json.dumps(payload, indent=2, default=float, allow_nan=False)
                            + "\n", encoding="utf-8")
    if not all(row.get("converged", True) for row in results):
        raise SystemExit("Evaluation limit reached; do not label unconverged rows as minima")


if __name__ == "__main__":
    main()
