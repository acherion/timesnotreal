"""Publish fixed predictions from saved fits. No new redshift-dependent fits."""
import argparse
import json
from pathlib import Path

import camb
import numpy as np

from clock_fit import model
from clock_models import DRAIN, HUBBLE_GYR

HERE = Path(__file__).parent
REDSHIFTS = np.array([0., .25, .4, .6, .8, 1., 1.5, 2., 2.5])


def targets(case, point, z=REDSHIFTS):
    pars, hist = model(case, point)
    pars.set_matter_power(redshifts=z[::-1].tolist(), kmax=2.)
    pars.NonLinear = camb.model.NonLinear_none
    r = camb.get_results(pars)
    rd = r.get_derived_params()["rdrag"]
    dm = r.comoving_radial_distance(z) / rd
    dh = 299792.458 / (r.hubble_parameter(z) * rd)
    fs8 = np.asarray(r.get_fsigma8())[::-1]
    np.testing.assert_allclose(np.asarray(r.transfer_redshifts)[::-1], z)
    if hist:
        w = np.interp(np.log1p(z), hist.u, hist.w)
    else:
        w = point.get("w0", -1.) + point.get("wa", 0.) * z/(1+z)
    result = dict(w=w.tolist(), DM_rd=dm.tolist(), DH_rd=dh.tolist(),
                  F_AP=(dm/dh).tolist(), fsigma8=fs8.tolist())
    if case == "empty":
        # Unique density maximum: derivative of the difference of exponentials.
        gamma = DRAIN * pars.H0 / HUBBLE_GYR
        lam = 1 / point["t_acc"]
        peak = np.log(lam/gamma)/(lam-gamma) if lam != gamma else 1/gamma
        result["peak_Gyr"] = peak
    return result


def chain_partition(path):
    """Optional check on the historical emcee model chain (not used in fits)."""
    import emcee
    chain = emcee.backends.HDFBackend(str(path), read_only=True)
    if chain.shape[1] != 5 or chain.iteration <= 269:
        raise ValueError("Expected the earlier five-parameter model chain")
    samples = chain.get_chain(discard=269, flat=True)
    wb, H0 = samples[:, :2].T
    ob = wb / (H0/100)**2
    return dict(samples=len(samples), mean=ob.mean(), std=ob.std(), minimum=ob.min())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chain", type=Path, help="optional old mcmc_model.h5")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    output = dict(redshift=REDSHIFTS.tolist(), models={})
    for tag in ("controls", "clocks", "empty", "early", "inflow"):
        run = json.loads((HERE / f"joint_{tag}.json").read_text(encoding="utf-8"))
        for row in run["results"]:
            if not row["converged"]:
                raise ValueError("Do not extrapolate unconverged fits")
            if row["case"] != "partial":
                output["models"][row["case"]] = targets(row["case"], row["point"])
    if args.chain:
        output["historical_baryons"] = chain_partition(args.chain)
    for name, t in output["models"].items():
        idx = list(REDSHIFTS).index(1.)
        print(name, "z=1: w, DM/rd, DH/rd, F_AP, fsigma8",
              np.round([t[k][idx] for k in ("w", "DM_rd", "DH_rd", "F_AP", "fsigma8")], 5))
    if args.chain:
        print("Old chain", output["historical_baryons"])
    if args.out:
        args.out.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n", encoding="utf-8")
