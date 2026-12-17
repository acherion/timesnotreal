"""Blinded injection-recovery gate, not an on-source search. See o4c_protocol.md."""
import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import h5py
import numpy as np
import requests

PROTOCOL = Path(__file__).with_name("o4c_protocol.md")
LOCK = "d5af8c5f4ebba99c3d7da5d21007c57f9130a1ca"
URL = ("https://gwosc.org/archive/data/O4c1DiscC00_4KHZ_R1/1422917632/"
       "L-L1_GWOSC_O4c1DiscC00_4KHZ_R1-1422962688-4096.hdf5")
DIGEST = "3f4b1bd706321ea7ff9e1f5e3946488f141e21b08d838659f6fd7f748120b775"
VIRGO_DIGEST = "336dedefd546ef32bbfe79e06c41305627fdfd9cb598efec00857b7dc9fd913f"
PILOT_LOCK = "7cd3c0f9480088fab1f7e5084eba2dbde0d5a16c"
FS, SIZE, GPS = 4096, 512, 1422962688
K = (2, 3, 5, 8)
PHI = (1 + math.sqrt(5)) / 2
AMPLITUDE = 2 / PHI**7
SPLITS = ((0, 512), (512, 1792), (2112, 4096))


def locked_text(path, expected):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha1(f"blob {len(raw)}\0".encode() + raw).hexdigest() != expected:
        raise ValueError("Protocol changed: use a separate version and new validation data")
    return raw.decode()


def population():
    rows = [s.split() for s in locked_text(PROTOCOL, LOCK).splitlines() if s.startswith("    GW")]
    return {key: tuple(map(float, values)) for key, *values in rows}


def noise(path=None, pilot=None):
    detector = "V1" if pilot == "virgo" else "L1"
    url = URL.replace("L-L1_", "V-V1_") if pilot == "virgo" else URL
    if path is None:
        response = requests.get(url, timeout=(20, 180))
        response.raise_for_status()
        payload = response.content
    else:
        payload = Path(path).read_bytes()
    digest = VIRGO_DIGEST if pilot == "virgo" else DIGEST
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError("Not the pinned GWOSC release")
    with h5py.File(io.BytesIO(payload), "r") as f:
        strain = f["strain/Strain"]
        if (strain.attrs["Xstart"] != GPS or strain.attrs["Xspacing"] != 1 / FS
                or f["meta/Detector"][()] != detector.encode()):
            raise ValueError("Incorrect segment")
        data_bits = list(f["quality/simple/DQShortnames"][:])
        inj_bits = list(f["quality/injections/InjShortnames"][:])
        if not inj_bits or not all(bit.startswith(b"NO_") for bit in inj_bits):
            raise ValueError("Unexpected injection-mask convention")
        data = 1 << data_bits.index(b"DATA")
        clean = (1 << len(inj_bits)) - 1
        if pilot:
            data |= 1 << data_bits.index(b"CBC_CAT1")
        if pilot == "livingston-cw":
            clean ^= 1 << inj_bits.index(b"NO_CW_HW_INJ")
        parts = []
        for start, end in SPLITS:
            # No strain reads in the 320 s exclusion interval, even for training.
            dq = f["quality/simple/DQmask"][start:end]
            inj = f["quality/injections/Injmask"][start:end]
            x = strain[FS*start:FS*end].reshape(-1, FS)
            good = ((dq & data) == data) & (inj == clean) & np.isfinite(x).all(1)
            parts.append(x[good].astype(float).reshape(-1, SIZE))
    return parts


def whitener(train):
    center = train.mean(axis=0)
    eig, vectors = np.linalg.eigh(np.cov(train, rowvar=False))
    if eig[-1] <= 0:
        raise ValueError("empty noise covariance")
    return center, vectors / np.sqrt(np.maximum(eig, eig[-1] * 1e-10))


def templates(event, white):
    """Rows are whitened sine/cosine pairs. Project out the GR tangent space."""
    mass, z, spin, snr = event
    M = mass * (1 + z) * 4.92549095e-6
    omega = (1.5251 - 1.1568 * (1 - spin)**.1292) / M
    Q = .7000 + 1.4187 * (1 - spin)**(-.499)
    tau = 2 * Q / omega
    child = PHI**3 / (8 * M)
    t = np.arange(SIZE) / FS

    def pair(w, decay):
        return np.array([np.cos(w*t), np.sin(w*t)]) * np.exp(-t / decay)

    main = pair(omega, tau)
    gr = np.vstack((main, main * t / tau)) @ white
    basis = np.linalg.qr(gr.T)[0]
    lines = np.array([pair(child, k*tau) @ white for k in K])
    filters = []
    for wave in lines:
        residual = wave.T - basis @ (basis.T @ wave.T)
        if np.linalg.matrix_rank(residual) != 2:
            raise ValueError("degenerate residual template")
        filters.append(np.linalg.qr(residual)[0].T)
    meta = dict(f220_hz=omega/(2*np.pi), line_hz=child/(2*np.pi),
                tau_ms=1000*tau, network_snr=snr, relative_offset=child/omega-1)
    return gr[:2], lines, np.vstack(filters), meta


def project(x, events, center, white, rng):
    """Compute noise and unit-SNR projections; no hypothesis classification here.

    By linearity a waveform can be added exactly in the eight-dimensional
    space of filter outputs. The fitted primary's own projection is zero.
    """
    rows = len(x) // len(events)
    catalog = x[:rows*len(events)].reshape(rows, len(events), SIZE)
    proj = np.empty((rows, len(events), 2*len(K)))
    signal = np.empty((len(K), *proj.shape))
    metadata = {}
    for j, (name, event) in enumerate(events.items()):
        main, lines, filters, metadata[name] = templates(event, white)
        phases = rng.uniform(0, 2*np.pi, (2, rows))
        phases = np.stack((np.cos(phases), np.sin(phases)), axis=-1)
        scale = event[-1] / np.linalg.norm(phases[0] @ main, axis=1)
        primary = (phases[0] @ (main @ filters.T)) * scale[:, None]
        if np.max(np.abs(primary)) > 1e-7:
            raise ArithmeticError("nuisance projection leaked the injected 220")
        proj[:, j] = (catalog[:, j] - center) @ (white @ filters.T) + .4 * primary
        for i, line in enumerate(lines):
            signal[i, :, j] = (phases[1] @ (line @ filters.T)) * scale[:, None]
    return proj, signal, metadata


def statistic(projections):
    # Blind to injected lifetime, phase, amplitude and even presence of a line.
    pairs = projections.reshape(len(projections), -1, len(K), 2)
    return np.sum(pairs**2, axis=(1, 3)).max(axis=1)


def wilson_lower(hits, trials):
    z = 1.6448536269514722
    p = hits / trials
    lower = (p + z*z/(2*trials) - z*math.sqrt((p*(1-p) + z*z/(4*trials))/trials))
    return max(0., lower / (1 + z*z/trials))


def trial(train, calibration, validation, *, pilot=None):
    events = population()
    nc, nv = (len(group) // len(events) for group in (calibration, validation))
    digest = VIRGO_DIGEST if pilot == "virgo" else DIGEST
    out = dict(protocol=LOCK, noise_sha256=digest, training_windows=len(train),
               calibration_catalogs=nc, validation_catalogs=nv, on_source="closed")
    if pilot:
        out.update(pilot=pilot, pilot_protocol=PILOT_LOCK, diagnostic_only=True)
    if min(nc, nv) < 1000 or len(train) <= SIZE:
        return dict(out, power_pass=False, reason="insufficient clean windows")
    rng = np.random.default_rng(20261216)
    center, white = whitener(train)
    cal, _, _ = project(calibration, events, center, white, rng)
    threshold = np.sort(statistic(cal))[math.ceil(.99 * (nc + 1)) - 1]
    null, response, meta = project(validation, events, center, white, rng)
    arms = {"primary": .4 * AMPLITUDE, "all_snr": AMPLITUDE, "large_line": .4 * .50}
    conditions = [null] + [null + factor * signal
                           for factor in arms.values() for signal in response]
    pool = np.concatenate(conditions)
    shuffle = rng.permutation(len(pool))
    scores = statistic(pool[shuffle])
    # Unmask only after the frozen statistic has been computed for all injections.
    hits = np.empty(len(pool), dtype=bool)
    hits[shuffle] = scores > threshold
    counts = hits.reshape(len(conditions), nv).sum(axis=1).tolist()
    out.update(events=meta, threshold=threshold, null_hits=counts[0])
    for i, arm in enumerate(arms):
        out[arm] = {str(k): dict(hits=n, rate=n/nv, lower95=wilson_lower(n, nv))
                    for k, n in zip(K, counts[1+i*len(K):])}
    out["power_pass"] = (not pilot and counts[0]/nv <= .02 and
                         all(row["lower95"] >= .90 for row in out["primary"].values()))
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--hdf5", help="optional local copy of the exact GWOSC file")
    cli.add_argument("--pilot", choices=["virgo", "livingston-cw"],
                     help="independent non-qualifying pilot; cannot pass the gate")
    cli.add_argument("--out", type=Path)
    args = cli.parse_args()
    population()  # fail before data access on a changed analysis lock
    if args.pilot:
        locked_text(PROTOCOL.with_name("o4c_pilot.md"), PILOT_LOCK)
    result = trial(*noise(args.hdf5, args.pilot), pilot=args.pilot)
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    print(text)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
