# O4c hidden-line test 1 — analysis lock, 16 December 2026

Local, before inspecting on-source ringdowns; **not** public preregistration.
The preprint, event parameters and the earlier GWTC-5 GR results are public.
Do not change this specification in response to the power test. New choices
require another version and independent validation data.

## Population and observable

Use LVK [GWTC-6.0 v1, Table 4](https://arxiv.org/pdf/2612.23563v1),
non-vetoed O4c BBHs with reported median network SNR strictly above 20.
Exclude the previously published GW250207_115645 from the primary sample.
Retain the other six even where waveform systematics were flagged. These are
rounded source-frame remnant masses (solar units), redshifts, final spins
and **full-signal** network SNRs, not ringdown measurements:

    GW250328_054027   17.76  0.12  0.70  24.9
    GW250331_013448   42.10  0.13  0.70  23.9
    GW250701_231746   64.00  0.10  0.72  22.5
    GW250813_021200   60.10  0.14  0.64  21.6
    GW250830_102418   17.73  0.10  0.68  20.1
    GW251014_113323   25.70  0.14  0.67  22.0

One population test for a second damped sinusoid. It is **not** LVK's
parameterized GR damping-time measurement. Take detector time unit
M = 4.92549095 microseconds × mass × (1+z). Approximate Kerr 220 angular
frequency times M by 1.5251 − 1.1568(1−spin)^0.1292 and Q by
0.7000 + 1.4187(1−spin)^−0.499 (Berti, Cardoso & Will, gr-qc/0512160).
Use τ = 2Q/ω. At the analysis start (10 M after the measured peak), take
the putative strain amplitude to be 2/φ⁷ of the 220 envelope, not an energy
fraction. Its angular frequency is φ³/(8M); test lifetime kτ with common
k ∈ {2, 3, 5, 8}. Use independent uniform phases. Duration 1/8 s at 4096 Hz.

## Power gate before opening any event

Use **off-source** Livingston noise, [GWOSC O4c1DiscC00](https://gwosc.org/o4_eventdata_docs/),
4 kHz, 4096 s from GPS 1422962688. Never analyze offsets [1792, 2112)
(the earlier discovery is at 1935.3 s). Require finite strain, DATA and
no marked hardware injection in each used second. Use integer offsets
[0,512) for training, [512,1792) for threshold, [2112,4096) for validation.
Only if the product cannot be obtained may H1 from the same release be used
as a pilot, never to pass the gate. No synthetic fallback may pass.

Use consecutive, non-overlapping 512-sample windows. Center by the training
mean vector; whiten using training-window covariance with eigenvalues floored
at 10⁻¹⁰ of the maximum. Project out the two 220 quadratures and their
time-weighted versions (local frequency and damping freedom). For each k,
sum the squared projections on the two residualized line quadratures
across the six events. The statistic is the maximum of these four sums.
Assign windows in chronological order in groups of six; discard any incomplete
tail. Fit neither k nor a new frequency after threshold calibration.

Inject the 220 at whitened SNR **0.4 times the tabulated network SNR**,
an assumption, in a single effective noise channel per event. Reuse each
validation window and fundamental injection for both null and line cases.
Also report 1.0 times network SNR and a 50% strain line at the primary SNR
as sensitivity controls only. Use NumPy default_rng seed 20261216. Shuffle
the blinded validation conditions before scoring; reveal injection labels
only after scoring. This is a best-case feasibility study with known timing
and remnant medians, not coherent multi-detector inference.

Use the ceil[0.99(N+1)]th sorted calibration null (1-indexed); require a
strict exceedance. Require ≥1000 calibration and ≥1000 validation catalogs,
validation false-positive fraction ≤2%, and a one-sided 95% Wilson lower
bound ≥90% for recovery at **every** k at the primary settings. Report
counts; Wilson bounds are descriptive because nearby noise can be correlated.
Any failure, missing primary data, or insufficient coverage leaves the
on-source test **closed, inconclusive**, never a non-detection.

Even a pass only licenses a second, event-specific validation: require all six
events, public strain and calibration, independent peak times and remnant
posteriors, coherent detector responses, and the same power and false-alarm
gates with GR higher modes, timing and calibration uncertainty in each event's
actual noise. Lock that implementation before unblinding. No substituting
GWTC-5 or an already published single event. Do not infer a catalog-level
δτ from this line test or count other GR tests as a result.
