"""Offline scientific regression checks: python -B -m unittest -v test_december."""
import json
import sys
import unittest
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import urlsplit
from xml.etree import ElementTree

import camb
import numpy as np
from scipy.integrate import solve_ivp

BASE = Path(__file__).resolve().parent
COSMO = BASE / "cosmology_likelihood"
WAVES = BASE / "gravitational_waves"
sys.path[:0] = [str(COSMO), str(WAVES)]

import clock_models as clocks
import o4c_power as power
from clock_fit import model
from measured import Distances, precision


def rows(name):
    return json.loads((COSMO / name).read_text(encoding="utf-8"))["results"]


class CompositionTest(unittest.TestCase):
    def test_locks_include_neutrinos_and_radiation(self):
        for H in [62, 67.5, 74]:
            p, _ = model("original", {"H0": H})
            r = camb.get_background(p, no_thermo=True)
            b, c, nu, de = [r.get_Omega(i) for i in ("baryon", "cdm", "nu", "de")]
            self.assertAlmostEqual(de / (b+c+nu+de), clocks.ODE, places=8)
            self.assertAlmostEqual(b / (b+c+nu+de), clocks.OB, places=8)
            self.assertAlmostEqual(de / (c+nu), clocks.PHI**2, places=8)
            self.assertAlmostEqual(p.InitPower.ns, clocks.NS)
        for k in ("ns", "om", "wb", "wc"):
            with self.assertRaises(ValueError):
                model("original", {k: .022})

    def test_no_source_equalities(self):
        for case in ("proper", "conformal", "equality"):
            _, hist = model(case, {})
            self.assertAlmostEqual(hist.gross, clocks.L)
            self.assertAlmostEqual(hist.ratio[0], 1)
            self.assertAlmostEqual(hist.ratio[-1], np.exp(clocks.L), places=5)
            self.assertTrue(np.all(hist.w >= -1))
        _, zero = model("free", {"C": 0.})
        _, boundary = model("boundary", {})
        np.testing.assert_array_equal(zero.E, boundary.E)
        np.testing.assert_array_equal(zero.w, -np.ones_like(zero.w))

    def test_integrating_factor_against_independent_ode(self):
        for case, shape in [("original", {}), ("fading", {"F": .85, "t_acc": 3.5}),
                            ("switch", {"F": .9, "z_end": .6})]:
            p, h = model(case, shape)
            de0 = camb.get_background(p, no_thermo=True).get_Omega("de")
            # Integrate dx/du directly; no cumulative-source normalization here.
            def rhs(u, state):
                ratio, elapsed = state
                E = np.interp(u, h.u, h.E)
                f = 0.
                if case == "switch":
                    f = .5 * (1 + np.tanh((u - np.log1p(shape["z_end"]))/.012))
                elif case == "fading":
                    f = np.exp((elapsed-h.age)*clocks.HUBBLE_GYR/(p.H0*shape["t_acc"]))
                return [(clocks.DRAIN*ratio - h.amplitude*f/de0)/E, 1/E]
            u = h.u[h.u <= 1.5]
            sol = solve_ivp(rhs, (0, 1.5), [1., 0.], t_eval=u, rtol=1e-9,
                            atol=1e-11, max_step=.003)
            self.assertTrue(sol.success)
            np.testing.assert_allclose(sol.y[0], h.ratio[:len(u)], atol=1.5e-5, rtol=0)

    def test_compensation_and_empty_limit(self):
        for case in clocks.INFLOWS:
            point = {"F": .70, "t_acc": 3.5, "z_end": .60}
            _, hist = model(case, point)
            self.assertAlmostEqual(hist.ratio[-1], .30*np.exp(hist.gross), places=10)
            if "-" in case:
                self.assertAlmostEqual(hist.gross, clocks.L-np.log(.30), places=10)
                self.assertAlmostEqual(hist.ratio[-1], np.exp(clocks.L), places=10)
        for t in (3.49, clocks.HUBBLE_GYR/(67.5*clocks.DRAIN)):
            _, exact = model("empty", {"t_acc": t})
            _, near = model("fading", {"t_acc": t, "F": .999999}, refine=2)
            self.assertLess(exact.ratio[-1], 1e-12)
            np.testing.assert_allclose(exact.E, near.E[::2], rtol=2e-6)
        with self.assertRaises(clocks.InvalidHistory):
            model("fading", {"F": 1., "t_acc": 3.5})


class DataTest(unittest.TestCase):
    def test_covariance_and_magnitude_offset(self):
        d = object.__new__(Distances)
        d.W = precision([3., .4, 2.], 2)
        np.testing.assert_allclose(d.W, [[3., .4], [.4, 2.]])
        d.weights = d.W.sum(1) / d.W.sum()
        d.zhel = np.array([.1, .2])
        d.mu = np.array([35., 38.])
        self.assertAlmostEqual(d.sn(np.array([1., 3.])), d.sn(np.array([10., 30.])))

    def test_dh_first_and_ruler_profile(self):
        d = object.__new__(Distances)
        d.bz = np.array([.5, 2., 2.])
        d.kind = np.array(["DV_over_rs", "DH_over_rs", "DM_over_rs"])
        d.values = np.array([1., 5., 4.])
        d.cov = np.eye(3)
        dm, dh = np.array([2., 8., 8.]), np.array([4., 10., 10.])
        chi2, rd = d.bao(dm, dh, None, np.ones(3, dtype=bool))
        self.assertAlmostEqual(rd, 2.)
        self.assertAlmostEqual(chi2, 0.)

    def test_saved_training_scores_exclude_holdouts(self):
        for name, terms in (("predict_sn.json", ("cmb", "bao")),
                            ("predict_bao.json", ("cmb", "sn")),
                            ("late_clocks.json", ("bao", "sn")),
                            ("planck_clocks.json", ("cmb",))):
            for row in rows(name):
                self.assertAlmostEqual(row["total"], sum(row[t] for t in terms))
        for path in COSMO.glob("joint_*.json"):
            for row in rows(path):
                self.assertTrue(row["converged"], path)
                self.assertAlmostEqual(row["total"], row["cmb"]+row["bao"]+row["sn"])
                self.assertLess(row.get("max_E_error", 0), 1e-4)

    def test_matched_controls(self):
        def fits(name):
            return {r["case"]: r for r in rows(name)}
        controls = fits("joint_controls.json")
        original = fits("joint_clocks.json")["original"]
        empty = fits("joint_empty.json")["empty"]
        self.assertAlmostEqual(original["total"] - controls["lcdm"]["total"], 232.5, delta=.1)
        self.assertAlmostEqual(empty["total"] - controls["lcdm"]["total"], -10.8, delta=.1)
        self.assertAlmostEqual(empty["crossings"][0], .442, delta=.002)
        self.assertAlmostEqual(empty["F"], 1.)
        for name, block in [("predict_sn.json", "sn"), ("predict_bao.json", "bao")]:
            points = fits(name)
            self.assertLess(points["empty"][block], points["lcdm"][block])


class BlindTest(unittest.TestCase):
    def test_lock_and_exclusion(self):
        events = power.population()
        self.assertEqual(len(events), 6)
        self.assertNotIn("GW250207_115645", events)
        self.assertTrue(all(x[-1] > 20 for x in events.values()))
        self.assertTrue(all(b <= 1792 or a >= 2112 for a, b in power.SPLITS))
        power.locked_text(power.PROTOCOL.with_name("o4c_pilot.md"), power.PILOT_LOCK)
        out = power.trial([], [], [])
        self.assertFalse(out["power_pass"])
        self.assertEqual(out["on_source"], "closed")

    def test_signal_projection_equals_time_domain_injection(self):
        rng = np.random.default_rng(11)
        event = next(iter(power.population().values()))
        white = np.diag(rng.uniform(.3, 1., power.SIZE))
        main, lines, filters, _ = power.templates(event, white)
        np.testing.assert_allclose(main @ filters.T, 0., atol=1e-11)
        noise = rng.normal(size=power.SIZE)
        injected = noise @ white + 1.7*main[0] + .2*lines[1, 1]
        np.testing.assert_allclose(injected @ filters.T,
                                   noise @ (white @ filters.T) + .2*(lines[1, 1] @ filters.T),
                                   atol=1e-11)
        # The look-elsewhere maximum is across shared k, not per event.
        example = np.zeros((1, 6, 8))
        example[0, 0, 0] = example[0, 1, 2] = 2.
        self.assertEqual(power.statistic(example)[0], 4.)

    def test_pilots_can_never_unblind(self):
        for name in ("o4c_power", "o4c_virgo", "o4c_livingston_cw"):
            row = json.loads((WAVES / f"{name}.json").read_text())
            self.assertEqual(row["protocol"], power.LOCK)
            self.assertFalse(row["power_pass"])
            self.assertEqual(row["on_source"], "closed")
            if name != "o4c_power":
                self.assertTrue(row["diagnostic_only"])
                self.assertEqual(row["pilot_protocol"], power.PILOT_LOCK)
                for test in row["primary"].values():
                    n = row["validation_catalogs"]
                    self.assertAlmostEqual(test["rate"], test["hits"]/n)
                    self.assertAlmostEqual(test["lower95"], power.wilson_lower(test["hits"], n))


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids, self.links = [], []
        self.feed(path.read_text(encoding="utf-8"))
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        for key in ("href", "src"):
            if key in attrs:
                url = urlsplit(attrs[key])
                if not url.netloc and not url.scheme:
                    self.links.append(url)


class SiteTest(unittest.TestCase):
    def test_local_links_and_ledger(self):
        root = BASE.parent
        pages = {p: Page(p) for folder in (root, root/"notes") for p in folder.glob("*.html")}
        self.assertEqual(38, sum(i.startswith("l-") for i in pages[root/"index.html"].ids))
        for path, page in pages.items():
            with self.subTest(page=path.name):
                self.assertEqual(len(page.ids), len(set(page.ids)))
                for link in page.links:
                    target = (path.parent / link.path).resolve() if link.path else path
                    self.assertTrue(target.is_file(), f"{path}: {link.geturl()}")
                    if link.fragment:
                        self.assertIn(link.fragment, pages[target].ids, f"{path}: {link.geturl()}")
        ElementTree.parse(root/"sitemap.xml")


if __name__ == "__main__":
    unittest.main()
