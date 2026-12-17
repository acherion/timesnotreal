"""Score saved points without changing their cosmology.

Re-evaluate Planck + distances and grid sensitivity. Optionally test transfer
to ACT and SPT, optimizing only the two calibrations of each experiment.
These conditional scores must NOT be summed across overlapping skies.
"""
import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

import camb
import numpy as np
from scipy.optimize import minimize

from clock_fit import Study, model


class Transfer:
    def __init__(self, packages):
        import candl
        import spt_candl_data
        from act_dr6_cmbonly import ACTDR6CMBonly
        self.act = ACTDR6CMBonly(packages_path=packages)
        self.spt = candl.Like(spt_candl_data.SPT3G_D1_TnE_lite)

    def test(self, case, point, options):
        p, _ = model(case, point, options.rounded, options.refine, options.width)
        # Compute the full ACT window support; don't fill high multipoles with 0.
        p.set_for_lmax(9000, lens_potential_accuracy=1)
        cl = camb.get_results(p).get_total_cls(lmax=9000, CMB_unit="muK")
        act = dict(tt=cl[:, 0], te=cl[:, 3], ee=cl[:, 1])
        ell = np.arange(self.spt.ell_min, self.spt.ell_max + 1)
        spt = dict(TT=cl[ell, 0], TE=cl[ell, 3], EE=cl[ell, 1], ell=ell)

        def act_score(x):
            A, P = x
            return (self.act.chi_square(act, A, P) + ((A-1)/.01)**2
                    + ((P-1)/.02)**2)

        def spt_score(x):
            T, E = x
            params = dict(Dl=spt, Tcal=T, Ecal=E, tau=point["tau"])
            return float(self.spt.chi_square(params)) + ((T-1)/.0036)**2

        def fit(fn, limits):
            r = minimize(fn, [1., 1.], method="Nelder-Mead", bounds=limits,
                         options=dict(xatol=1e-6, fatol=1e-6))
            if not r.success:
                raise RuntimeError(r.message)
            return dict(score=r.fun, calibration=r.x.tolist())

        return dict(act=fit(act_score, [(.9, 1.1)]*2),
                    spt=fit(spt_score, [(.97, 1.03), (.95, 1.05)]))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("fits", nargs="+", type=Path)
    cli.add_argument("--packages", default=os.environ.get("COBAYA_PACKAGES_PATH", "cobaya_packages"))
    cli.add_argument("--data")
    cli.add_argument("--transfer", action="store_true")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    study = Study(SimpleNamespace(block="joint", packages=args.packages, data=args.data))
    transfer = Transfer(args.packages) if args.transfer else None
    table = []
    for path in args.fits:
        run = json.loads(path.read_text(encoding="utf-8"))
        s = run["settings"]
        if args.transfer and (s["block"] != "joint" or s["drop_lrg2"]):
            raise ValueError("ACT and SPT checks require joint fits using every DESI tracer")
        for row in run["results"]:
            if not row.get("converged", True):
                raise ValueError("Check unconverged point separately")
            case, point = row["case"], row.get("point", {})
            study.args = SimpleNamespace(**s)
            replay = study.evaluate(case, point, report=True)
            delta = replay["total"] - row["total"]
            if any(abs(replay[k] - row[k]) > .03 for k in ("total", "bao", "sn", "cmb") if k in row):
                raise ValueError(f"{case}: score replay error {delta}")
            out = dict(file=path.name, case=case, replay_error=delta)
            if s["block"] != "late" and not s["drop_lrg2"]:
                p, _ = model(case, point, s["rounded"], s["refine"], s["width"])
                no_lrg2 = study.data.scores(camb.get_background(p), drop_lrg2=True)
                out["lrg2_at_fit"] = row["bao"] - no_lrg2["bao"]
            if transfer:
                out.update(transfer.test(case, point, study.args))
            study.args.refine *= 2
            out["finer_grid_delta"] = study.evaluate(case, point) - row["total"]
            if case.endswith("switch"):
                study.args.width /= 2
                out["half_width_delta"] = study.evaluate(case, point) - row["total"]
            print(json.dumps(out, default=float, allow_nan=False), flush=True)
            table.append(out)
    if args.out:
        args.out.write_text(json.dumps(table, indent=2, default=float, allow_nan=False)
                            + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
