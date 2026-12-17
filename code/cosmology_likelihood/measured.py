"""DES-Dovekie and DESI DR2 measured distance likelihoods, not SN templates."""
import base64
import hashlib
import io
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np


DES = "des-science/DES-SN5YR"
DESI = "CobayaSampler/bao_data"
# Git blob IDs at DES c9a4fca and CobayaSampler/bao_data bb0c1c9.
RELEASE = {
    "DES-Dovekie_HD.csv": (DES, "f80ec4e2795edcbf3442f460c539bea56226027a"),
    "STAT+SYS.npz": (DES, "4289666487f427782ec81c327ae7f7741f0f5fe5"),
    "desi_gaussian_bao_ALL_GCcomb_mean.txt": (DESI, "8aff444fdb42c0946342aa0011ab287eda097c4c"),
    "desi_gaussian_bao_ALL_GCcomb_cov.txt": (DESI, "fd8e5697ab61379b07b52efb781ea6713417a4d9"),
}


def load_blob(filename, directory):
    repo, sha = RELEASE[filename]
    if directory:
        raw = (Path(directory) / filename).read_bytes()
    else:
        # git/blobs also serves the >1 MB compressed precision matrix.
        response = subprocess.check_output(
            ["gh", "api", f"repos/{repo}/git/blobs/{sha}"], timeout=120)
        raw = base64.b64decode(json.loads(response)["content"])
    header = f"blob {len(raw)}\0".encode("ascii")
    if hashlib.sha1(header + raw).hexdigest() != sha:
        raise ValueError(f"{filename}: release hash mismatch; use unmodified bytes")
    return io.BytesIO(raw)


def precision(packed, n):
    matrix = np.zeros((n, n))
    matrix[np.triu_indices(n)] = packed
    return matrix + np.triu(matrix, 1).T


class Distances:
    """SN intercept projected out. BAO ruler either CAMB r_drag or profiled."""

    def __init__(self, directory=None):
        with ThreadPoolExecutor(4) as pool:
            hd, inv, mean, cov = pool.map(lambda f: load_blob(f, directory), RELEASE)
        # This release is whitespace-delimited SNANA despite the filename.
        self.z, self.zhel, self.mu = np.loadtxt(
            hd, skiprows=9, usecols=(3, 4, 5), unpack=True)
        with np.load(inv, allow_pickle=False) as data:
            n = int(data["nsn"][0])
            if n != 1820 or len(self.z) != n or not np.all(self.z > 0):
                raise ValueError("unrecognized DES release or redshift cut")
            self.W = precision(data["cov"], n)  # already inverted, includes statistics
        self.weights = self.W.sum(axis=1) / self.W.sum()
        self.bz, self.values = np.loadtxt(mean, usecols=(0, 1), unpack=True)
        mean.seek(0)
        self.kind = np.loadtxt(mean, usecols=2, dtype=str)
        self.cov = np.loadtxt(cov)
        if (self.cov.shape != (13, 13) or len(self.kind) != 13
                or set(self.kind) != {"DM_over_rs", "DH_over_rs", "DV_over_rs"}):
            raise ValueError("unrecognized DESI release")
        self.all = np.ones(len(self.bz), dtype=bool)
        self.no_lrg2 = ~np.isclose(self.bz, .706)

    def sn(self, dm):
        delta = self.mu - 5 * np.log10((1 + self.zhel) * dm)
        delta -= self.weights @ delta
        return float(delta @ self.W @ delta)

    def bao(self, dm, dh, rd, keep):
        # Last two rows (Ly alpha) are DH, DM, the reverse of the galaxy rows.
        prediction = np.select(
            [self.kind == "DM_over_rs", self.kind == "DH_over_rs"],
            [dm, dh], default=np.cbrt(self.bz * dm**2 * dh))[keep]
        data = self.values[keep]
        W = np.linalg.inv(self.cov[np.ix_(keep, keep)])
        if rd is None:
            rd = (prediction @ W @ prediction) / (prediction @ W @ data)
        residual = prediction / rd - data
        return float(residual @ W @ residual), float(rd)

    def scores(self, results, *, floating=False, drop_lrg2=False):
        rd = None if floating else results.get_derived_params()["rdrag"]
        bao, ruler = self.bao(results.comoving_radial_distance(self.bz),
                             299792.458 / results.hubble_parameter(self.bz), rd,
                             self.no_lrg2 if drop_lrg2 else self.all)
        sn = self.sn(results.comoving_radial_distance(self.z))
        return dict(bao=bao, sn=sn, h_rd=ruler * results.Params.H0 / 100)
