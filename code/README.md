# Reproducibility package — timesnotreal.com

Start with the **16 December 2026** calculations below. Earlier scripts are historical:
“locked” then meant fixed total matter and tilt, **not fixed ordinary matter**, and their SN
block generated a curve from a single ΛCDM constraint. Neither the November posterior nor
the old Laplace evidence describes the current fits. Some older scripts also require local
intermediate products. The [archive](../notes/archive.html#november-ledger) preserves the old claims.

## December 2026 — four experiments

The [clock definitions](../notes/dark-energy.html#clocks), [matched fits](../notes/squeeze.html#partition),
[source tests](../notes/squeeze.html#arrival), [field calculation](../notes/horizon-code.html#fano-fields)
and [sensitivity record](../notes/ringdown.html#o4c) give the interpretation. All reported
cosmological fit differences are **exploratory minima**, not detection significances or Bayes
factors. Use the JSON contributions, not absolute scores from different data selections.

### Setup

Python 3.12; versions used: NumPy 2.5.0, SciPy 1.18.0, CAMB 2.0.3, Cobaya 3.6.2,
SymPy 1.14.0, h5py 3.16.0, requests 2.34.2. Install the Planck likelihood data using
the command in Environment below and set `COBAYA_PACKAGES_PATH` to its **absolute**
directory, or supply `--packages PATH`. The ACT/SPT transfer check additionally uses
`act_dr6_cmbonly`, `candl-like` 2.2.0 and `spt_candl_data`. The old-chain audit alone
requires `emcee` 3.1.6 and an existing chain. For a workstation start with 4 OpenMP
threads and 1 OpenBLAS thread per process. Run the following in `cosmology_likelihood/`.

`measured.py` reads the four pinned Git blobs via the GitHub CLI (`gh api`), verifies
their blob hashes and keeps the data in memory. Alternatively pass `--data PATH` containing
the original bytes of `DES-Dovekie_HD.csv` and `STAT+SYS.npz` from
[DES-Dovekie](https://github.com/des-science/DES-SN5YR/tree/c9a4fcafc4cbd19bd750dee47fc76194a45c181f/4_DISTANCES_COVMAT)
and `desi_gaussian_bao_ALL_GCcomb_{mean,cov}.txt` from
[DESI DR2](https://github.com/CobayaSampler/bao_data/tree/bb0c1c9009dc76d1391300e169e8df38fd1096db/desi_bao_dr2).
Do not convert line endings. The SN file uses SNANA whitespace, not literal CSV separators.
We use `zHD` for the distance and `(1+zHEL)` in the luminosity factor, project out the
constant magnitude with the supplied **precision** matrix, and omit its common log constant.
BAO quantities follow the release's per-row labels, including the reversed Lyα pair.

### 1. Composition and clocks

```text
python -B clock_fit.py late lcdm original free boundary proper conformal equality
python -B clock_fit.py late lcdm original free boundary --drop-lrg2
python -B clock_fit.py planck free boundary original conformal equality lcdm
python -B clock_fit.py joint lcdm partial cpl
python -B clock_fit.py joint boundary original free conformal equality
python -B clock_fit.py joint proper
```

Append `--out NAME.json` to save an optimization. The corresponding result files
are `late_clocks`, `late_no_lrg2`, `planck_clocks`, `joint_controls`, `joint_clocks`
and `joint_proper`. `late` profiles out the BAO scale and SN magnitude independently;
H₀=67.5 there is a reference for converting times, not a measurement. `planck` uses
Plik-lite TT/TE/EE and low TT/EE with A_planck = 1 ± 0.0025. `joint` adds the actual
distances with CAMB's r_drag. Every block reports omitted scores too; only the named
blocks enter `total`. No separate CMB lensing reconstruction or growth likelihood.

`clock_models.py` uses CAMB's photon and neutrino background. Ω_b and Ω_m are fixed
shares of the non-radiation budget with one 0.06 eV massive neutrino counted in Ω_m;
`--rounded` instead uses the previous 0.312, 0.9656 and mν/93.14 convention.
Only `partial` floats baryons at fixed total matter. The fully constrained fits vary
H₀, ln(10¹⁰A_s), τ and calibration; `amp` is a transformed numerical coordinate,
not another parameter. `original` uses 0.133/E, `proper` solves the integrated budget
exactly, `boundary` has no drain, `conformal` counts conformal time and `equality`
front-loads the same integrated loss. `free` fits a signed C; use `--rate` for slices.

### 2. Arrivals, compensation and prediction checks

```text
python -B clock_fit.py joint fading switch
python -B clock_fit.py joint fading switch --fraction 0.5 --wide-seeds
python -B clock_fit.py joint fading switch --fraction 0.9999 --wide-seeds
python -B clock_fit.py joint empty
python -B clock_fit.py joint empty-open --maxfev 1400
python -B clock_fit.py joint balanced-fading balanced-switch
python -B clock_fit.py joint balanced-switch balanced-fading --refine 2 --wide-seeds
python -B clock_fit.py joint early-fading early-switch --wide-seeds
python -B clock_fit.py late empty fading switch cpl
python -B clock_fit.py joint fading switch lcdm --drop-lrg2 --wide-seeds
python -B clock_fit.py joint empty boundary --drop-lrg2
python -B clock_fit.py planck-bao lcdm empty boundary
python -B clock_fit.py planck-sn lcdm empty boundary
```

Outputs in order: `joint_inflow`, `joint_half`, `joint_limit`, `joint_empty`,
`joint_unlocked`, `joint_balanced`, `joint_balance_check`, `joint_early`,
`late_alternatives`, `joint_no_lrg2`, `no_lrg2_clocks`, `predict_sn`, `predict_bao`.
`--start` accepts a JSON object; see `settings.start` in `joint_fast_switch.json`
and `joint_slow_fading.json` for alternate starts. The best compensated switch is
on the lower redshift bound. A convergence flag is local, not global. The coarse
acoustic proxy is used only to select a starting point, never added to Planck.

`python -B clock_fit.py joint empty --times 3.25 3.0` and `--times 3.75 4.0`
give `joint_short_times.json` and `joint_long_times.json`, reoptimizing all
four nuisance/cosmological fit variables at each specified lifetime.
`joint_empty_restart.json` uses `--refine 2` and the `settings.start` object in
that file. These slices are not marginalized uncertainties. The original runs
predate some optional CLI flags: missing `times`, `rate` and `fraction` mean
unrestricted fits; the wider seed grid is identified in the commands above.

F is the surviving arrival fraction today, not integrated comoving mass. F is
searched over [0,0.99] unless profiled. The fading time is 0.4–30 Gyr; the switch
center is z=0.03–3 with tanh width 0.012 in ln(1+z). `empty` takes F=1 analytically;
`empty-open` also floats both matter densities and the tilt. `balanced-*` adds the
required gross drain uniformly, `early-*` assigns its extra part to the equality clock.
These are effective PPF fluids, not a microscopic transfer or black-hole matching theory.

```text
python -B clock_checks.py joint_controls.json joint_inflow.json joint_balanced.json --transfer
python -B clock_checks.py joint_clocks.json --transfer
python -B clock_checks.py joint_empty.json joint_early.json joint_limit.json joint_half.json joint_proper.json --transfer
python -B clock_checks.py joint_fast_switch.json joint_slow_fading.json joint_balance_check.json
python -B clock_checks.py predict_bao.json predict_sn.json joint_unlocked.json
python -B clock_targets.py
```

`clock_checks.py` replays saved points and doubles the grid; `--transfer` fits only
the ACT and SPT calibrations with cosmology fixed (results `transfer_inflow`,
`transfer_clocks`, `transfer_profiles`; extra grid checks `stability_checks`).
ACT DR6 uses theory to ℓ=9000 with the site's 1%/2% calibration penalties; SPTlite
uses 0.36% Tcal and Ecal bounded [0.95,1.05]. No extra low-ℓ EE or τ term is added.
Do not sum scores across overlapping skies. `clock_targets.json` contains dimensionless
distance and linear growth predictions. `--chain PATH_TO_mcmc_model.h5` additionally
reproduces the 44,620 post-burn-in (discard 269, no thinning) historical Ω_b values'
summary. The HDF5 file itself is not redistributed.

### 3. Scalar and Steane calculations

From `horizon_code/`, run `python -B fano_dynamics.py` (do not use `-O`).
It checks the logical supports, all 8! cubic actions, affine-plane lift, Hessian
spectra, one-loop polynomial closure and fixed points symbolically. No horizon
dynamics, golden coupling or gravity follows from symmetry alone.

### 4. O4c recovery, with on-source data excluded

From `gravitational_waves/`, run `python -B o4c_power.py`, then separately with
`--pilot virgo` and `--pilot livingston-cw`. See [the original protocol](gravitational_waves/o4c_protocol.md)
and [the non-qualifying pilot](gravitational_waves/o4c_pilot.md). Each run reads a
hash-verified GWOSC release in memory or accepts `--hdf5 PATH` for an exact local copy.
The [GWOSC discovery data](https://doi.org/10.7935/k8et-b503) are CC BY 4.0.
Outputs: `o4c_power.json`, `o4c_virgo.json`, `o4c_livingston_cw.json`. The strict
cut yielded no windows; pilot recovery is not an on-source null.

From `code/` run `python -B -m unittest -v test_december` for offline checks including
the independent ODE comparison, covariance handling, protocol and local site links.

## Historical assumptions and runs through November 2026

- Two structural inputs: the golden ratio φ and d = 2 (EM polarizations). Several cosmological parameters were fitted.
- Extraction fraction p = 2/φ⁷ = 0.06888; recursion depth today n₀ = 2φ² = 5.236.
- Present-day fractions: Ω_DE = (1−p)^n₀ = 0.688, Ω_DM = Ω_DE/φ² = 0.263, Ω_b = 1 − Ω_DE(3−φ) = 0.0490. **Ω_m = 0.312 is locked.**
- Dark energy: d ln ρ_DE/dt = −3·C·H₀ with C = n₀|ln(1−p)|/(3H₀t₀) = 0.133, i.e. w(z) = −1 + 0.133/E(z),
  E = H/H₀, solved self-consistently. Never crosses −1. Matter dilutes as a⁻³ (no energy transfer).
- Primordial tilt n_s = 1 − 1/φ⁷ = 0.9656 (fixed). Optional infrared cutoff k_min = 2.3×10⁻⁴ Mpc⁻¹.
- Proposed anchors: H₀ (or t₀) and the dimensionless α(m_p). 1/α(m_p) = (φ¹¹ + φ⁹ − 2φ²)/2 = 134.89 is a structured
  closed form whose coefficients are **not** derived. G = (k_e e²/m_p²) α^{4φ³} is a consistency relation, 0.2% high.
- The black-hole-interior picture (Part III.5 of the site) is an interpretive overlay; the cosmology scripts
  do not depend on it except through the k_min cutoff and the ringdown scripts.

## Environment

```
pip install numpy scipy camb cobaya
pip install --use-pep517 "git+https://github.com/ACTCollaboration/DR6-ACT-lite.git"
python -m cobaya install planck_2018_highl_plik.TTTEEE_lite_native planck_2018_lowl.TT planck_2018_lowl.EE act_dr6_cmbonly -p ./cobaya_packages --no-set-global
set COBAYA_PACKAGES_PATH=./cobaya_packages     (or export on Unix)
```
Run scripts from their own directory (log files are written to the working directory).
Versions used: camb 2.0.3, cobaya 3.6.2, ACT-DR6-CMBonly 1.0.0, Python 3.12, Windows.

## What each script does

### cosmology_likelihood/
| script | computes |
|---|---|
| `plikfit.py lcdm|model|modelfree` | Maximizes Planck 2018 native likelihoods (plik-lite TTTEEE + low-ℓ TT + low-ℓ EE) for ΛCDM, the locked model, and the model's w(z) with Ω_m and n_s unlocked. |
| `jointfull.py lcdm|model` | Same Planck likelihoods + DESI DR2 BAO (13 points, per-tracer DM–DH correlations) + SN shape block (Ω_m = 0.330 ± 0.015 compression). |
| `actfit.py lcdm|model` | ACT DR6 CMB-only (ℓ = 600–6500) + Planck low-ℓ EE, with ~1%/2% calibration priors. |
| `actjoint.py lcdm|model` | ACT DR6 + low-ℓ EE + BAO + SN. The A_L-anomaly-independent joint verdict. |
| `followups.py` | At the Planck best fits: k_min cutoff test on low-ℓ TT; A_lens scan. |
| `jointfit.py` | Fast version with Planck compressed distance priors (R, ℓ_A, ω_b) + BAO; four cases incl. free N_eff and Y_He. |
| `threeprobes.py` | Adds SN blocks for four compilations (Pantheon+, DES-SN5YR, DES-Dovekie, Union3). |
| `coupled.py`, `fscan.py` | Partial DE→DM energy-transfer variant; scan of the transfer fraction f. |
| `junction.py` | Junction-window variants (drain frozen or delayed above z_j). |
| `boltzmann.py`, `verify_de.py`, `run5.py` | First CAMB runs: R, θ*, σ₈, low-ℓ cutoff signature; DE-table validation. |
| `inflow_bg.py ref|scan <family>|point ...` | Inflow branch (Sept 2026): drain + parent-arrival source in the DE continuity equation, dρ/dt = −Γρ + S(t); three S(t) families (tophat = constant then off at z_end; expdec = fading with e-fold t_acc; gauss = single episode). Background scan with a θ*/ω_m CMB proxy + BAO + SN. |
| `inflowfit.py <planck|joint> <fixed|free|freeA> <family> [params]` | Full-likelihood tier for the inflow branch (same Planck native likelihoods [+ BAO + SN]), Ω_m and n_s locked, arrival parameters fixed or profiled. |
| `cplfull.py <planck|joint>` | Benchmark: ΛCDM + CPL (w0, wa) with all standard parameters free, same likelihoods. |
| `inflow_mockcpl.py`, `inflow_post.py`, `inflow_probes.py` | What a CPL analysis would infer from an inflow universe; growth/S₈, w_eff(z), birth reservoir and CPL projection at the best fits; ISW ratio and fσ₈ for the inflow histories vs committed vs ΛCDM. |
| `nufit.py lcdm|model <mnu_eV>` | Neutrino-mass profile (Oct 2026): Planck native + DESI DR2 BAO + SN shape, maximized at fixed Σmν for ΛCDM and the locked model (Ω_m lock includes the neutrino density). |
| `actnu.py lcdm|model <mnu_eV>` | Same profile with ACT DR6 CMB-only + low-ℓ EE in Planck's place (control without Planck's A_L anomaly). |
| `sptfit.py <spt|joint> <lcdm|model>` | SPT-3G D1 SPTlite (candl) cross-check of the squeeze, alone (candl default τ and Tcal priors) or with BAO + SN. Requires `pip install candl-like` and the `spt_candl_data` repository. |
| `laplace.py lcdm|model`, `laplace_lib.py` | Laplace-approximation evidence on the joint Planck + BAO + SN block: finite-difference Hessian at the best fit, Newton-refined minimum, flat-prior Occam term. |
| `mcmc_joint.py lcdm|model [nsteps]` | emcee posterior sampling on the same joint likelihood (HDF5 backend). |
| `isw_quaia.py` | ISW–galaxy cross amplitude relative to ΛCDM at the Quaia tomographic bins (z̄ = 0.97, 2.10) for the committed law and the inflow branch; two bias conventions. |

### mock_and_probes/
| script | computes |
|---|---|
| `mockfit.py`, `cplfit.py`, `robust.py` | Mock-universe discordance test: ΛCDM fitters applied to synthetic model-universe BAO/SN/CMB data. |
| `transfer.py` | Literal fuel→matter transfer vs BAO shape (excluded). |
| `growth.py`, `growth_corner.py`, `fsigma8.py` | fσ₈(z) vs 13-point RSD compilation; S₈ at the model's corners; lensing-potential ratio (A_L proxy). |
| `isw.py`, `isw_cross.py` | Late-ISW low-ℓ TT enhancement; ISW–galaxy cross-correlation amplitude ratio vs redshift. |
| `kmin_cutoff.py`, `glitch_scan.py`, `jwst_age.py` | Cutoff scale from the parent mass; DESI BAO step-feature scan (null); age at high z (negative result). |

### background_and_identities/
Dimensionless identities, the boundary-crossing (timestamp) analysis, far-future integration, Kerr-horizon
oblateness spin-meter, α-formula algebra (D² reduction, Binet form, uniqueness scan).

### gravitational_waves/
Damping-time bias of a hidden 6.9% component (`dtau_bias.py`), remnant-spin census (`spin_census.py`),
Davies point (`davies_point.py`), Foit–Kleban line spacing (`foitkleban.py`).

### horizon_code/
Golden-chain (Fibonacci anyon) diagonalization, central charges, ground-state energy density, momentum-resolved
conformal towers (`chain_lorentz.py`), and the exact horizon entropy count (`goldenentropy.py`).

## Historical results through November 2026 — superseded where noted above

The prior labels and numerical claims below are retained for comparison, not
current evidence. The mock H₀ split used a withdrawn ruler, the GWTC-5 damping
comparison was retrospective, and the fixed-parameter lensing scan was not a profile.

| test | ΛCDM | locked model | verdict |
|---|---|---|---|
| Planck 2018 native (plik-lite TTTEEE + lowTT + lowEE), −2lnL | 1003.0 (H₀ 67.3, θ* 1.04109) | 1041.0 (H₀ 66.5, θ* 1.04167, σ₈ 0.759) | **model +38.0**, two fewer parameters |
| same, model w(z) with Ω_m, n_s unlocked | — | 1004.0 (H₀ 64.3, Ω_m 0.347) | +1.0: the Ω_m lock is the entire cost |
| Planck + DESI DR2 BAO + SN, joint | 1022.8 (CMB 1006.3, BAO 12.8, SN 3.7) | 1054.9 (CMB 1040.9, BAO 11.1, SN 3.0) | **model +32.0** |
| ACT DR6 + lowEE, CMB-only | 546.4 (degenerate corner H₀ 66.0, Ω_m 0.34) | 571.1 | model +24.8 |
| ACT DR6 + lowEE + BAO + SN, joint | 571.8 (H₀ 68.4, Ω_m 0.301) | 584.9 (H₀ 66.5) | **model +13.2** (A_L-anomaly-independent) |
| A_lens scan on Planck | prefers ~1.1 (−5) | prefers ~1.2 (−17) | ~12–15 of the Planck deficit is the lensing anomaly |
| compressed distance priors + BAO (fast) | 14.7 | 28.3 | +13.6 (understates the full likelihood) |
| + free N_eff ≥ 3.044 / free Y_He | — | slides back to boundaries | early-universe escape closed |
| junction variants (drain frozen/delayed above z_j) | — | best −2.4 | high-z tail escape closed |
| partial DE→DM transfer, fraction f | — | monotonically worse (f=0.05: +7, f=0.10: +16) | coupled-sector escape closed |
| k_min cutoff on Planck low-ℓ TT | −1.4 | −1.5 | mild preference for the cutoff, both cosmologies |
| fσ₈ vs 13-pt RSD, χ² | 10.6 | 9.5–9.9 (own anchors), 12–13 (CMB corner) | draw / mild preference at own anchors |
| S₈ | 0.832 | 0.815 (own), 0.810 (Planck params), 0.774–0.785 (CMB corner) | anchor-dependent |
| lensing-potential power ratio | 1 | 0.970 (Planck params), ~0.85 (CMB corner) | A_L ≈ 0.97, headwind vs Planck's A_L > 1 |
| ISW–galaxy cross amplitude ratio | 1 | 1.04 (z=0.3) → 1.20 (z=1.0) → 1.27 (z=1.5) | committed prediction, rising with z |
| mock-universe SN-shape Ω_m read by ΛCDM | — | 0.35–0.36 | real compilations 0.330–0.356: ordering retrodicted, amplitude ~1.5σ high |
| mock BAO+BBN vs CMB apparent H₀ | — | 68.2 vs 67.3 | real 68.5 vs 67.4: retrodicted |
| DESI BAO-alone apparent Ω_m | — | 0.314 | real 0.2975 ± 0.0086: 1.9σ unexplained |
| G relation | 6.6743 ± 0.00015 ×10⁻¹¹ | 6.687 ×10⁻¹¹ | 0.2% high = 87σ as exact claim; = 0.012% in α(m_p) |
| Kerr remnant spin coincidences | — | Q = 2φ at a = 0.6856 (0.11% from 0.6865); Mω = φ³/8 at 0.693 | near, not exact; no exact coincidence claimed |
| GWTC-5.0 damping-time residual | GR = 0 | forecast +2 to +8% | measured joint +7 (+6/−5)%: inside band |
| **Inflow branch** (locked + arrival term), Planck alone | 1003.0 | 1001.5 (tophat: z_end 0.54, F 0.89, w_min −1.35) | closes the squeeze; ΛCDM + free w0wa gives 1001.8 |
| Inflow branch, Planck + BAO + SN | 1022.8 | 1014.2 tophat (z_end 0.61 ± 0.11, F 0.84, fM 0.056) / 1014.4 fading (t_acc 3.7 Gyr) / 1012.2 episode | −8.7 vs ΛCDM at equal parameter count; ΛCDM + free w0wa 1014.0 (w0 −0.83, wa −0.63, Ω_m 0.3124, n_s 0.9662) |
| z_end profile (joint, tophat, A free) | — | 0.30: 1019.9; 0.45: 1016.4; 0.61: 1014.2; 0.75: 1015.7; 0.90: 1023.5; 1.20: 1032.7 | switch-off 7.9 ± 0.8 Gyr after birth (3.0 ± 0.3 recursion levels — not evidence) |
| Inflow branch: what CPL would infer | — | (−0.74, −0.95) tophat; (−0.87, −0.43) fading; crossing z ≈ 0.4 | DESI DR2 range; degeneracy, not confirmation (fitted to the same data) |
| Inflow branch: S₈ / fσ₈ / ISW at own best fit | 0.832 / — / 1 | S₈ 0.823–0.832; fσ₈(0.4) −2%; ISW ratio 0.97 (z=1), 0.78 (z=1.5) | growth distinctives lost; ISW prediction inverts above z ≈ 1 |
| Inflow branch: birth reservoir | — | 11–23% of today's ρ_DE (committed law: 145%) | Ω_DE = (1−p)^n₀ no longer derived — the branch's main cost |
| **Neutrino-mass profile**, Planck + BAO + SN, Δχ² relative to Σmν = 0 | 0.06 eV: +3.5; 0.12: +8.7; 0.20: +17.2 (1019.3 at 0) | 0.06 eV: +14.2; 0.12: +32.7; 0.20: +60.3 (1040.6 at 0) | **the "neutrino repair" claim fails**: the locked model prefers Σmν → 0 ~4× more steeply than ΛCDM; penalty entirely in the CMB block (BAO flat) |
| Neutrino-mass profile, ACT + lowEE + BAO + SN (A_L-independent) | 0.06 eV: +3.8 (568.0 at 0) | 0.06 eV: +7.1 (577.8 at 0) | pull ~2× ΛCDM's without Planck's lensing anomaly; claim retracted on the site (Oct 2026) |
| **SPT-3G D1 (SPTlite) + candl priors**, −2lnL | 157.2 (H₀ 66.5, Ω_m 0.327, n_s 0.947) | 165.3 (H₀ 66.2) | model +8.1 |
| SPT-3G D1 + DESI DR2 BAO + SN, joint | 175.1 (H₀ 68.3, Ω_m 0.301) | 180.2 (H₀ 66.2) | **model +5.1** — vs +32 (Planck) and +13 (ACT): the verdict is Planck-driven |
| Laplace evidence, Planck + BAO + SN (flat priors over fit bounds) | occam −24.7 nats; χ²_min 1022.80 | occam −19.6 nats; χ²_min 1054.64 | ln B = −10.8 (2 ln B = −21.5) against the model after a 5.2-nat Occam credit |
| **emcee joint Planck + BAO + SN** (2500 steps; ~5τ burn-in) | best χ² 1022.996; H₀ 68.32 ± 0.28; Ω_m 0.302 ± 0.004; n_s 0.970 ± 0.003 | best χ² 1054.857; H₀ **66.52 ± 0.07**; ω_b 0.02279 ± 0.00011 | Δχ² = +31.9 confirms optimizer; Laplace H₀ pin holds; model corner ≈ SPT-3G's own ΛCDM H₀ (66.66 ± 0.60) |
| ISW–galaxy amplitude at the Quaia bins (z̄ 0.97 / 2.10) | 1 / 1 | 1.21 / 1.33 (inflow branch 0.97 / 0.62) | measured 1.19 ± 0.56 / 2.86 ± 1.62: χ² 0.9 (model) vs 1.4 (ΛCDM) vs 2.1 (inflow); consistent, direction right, not decisive |

Retractions kept visible on the site: sustained-accretion lockstep (Aug 2026); r_d ≈ 145 Mpc reading (retracted within a day);
G₂ as Lagrangian symmetry (Sept 2026); octonion non-associativity as the source of irreversibility (Sept 2026); the "neutrino-mass repair" (Oct 2026 — failed its own full-likelihood test; see the profile rows above).

## Known limitations of these analyses

- Most rows are maximum-likelihood optimizations (Nelder–Mead tolerance ~0.02–0.05). The joint Planck block also has a Laplace evidence and emcee posteriors (see rows above); full nested-sampling evidence is not yet computed.
- Plik-lite and ACT-lite are foreground-marginalized ("lite") likelihoods.
- BAO and SN blocks are Gaussian compressions; DESI DR2 central values are as tabulated in the scripts.
- RSD compilation uses diagonal errors (BOSS/WiggleZ covariances ignored).
- The model's w(a) table is built by an external iteration and passed to CAMB's PPF dark-energy module.
