"""
residuals_core.py - shared statistics for the residuals method and anomaly detection.

Used by co1_residuals.py and plastome_region_residuals.py.

Model
-----
Distances y are regressed on a reference curve (design matrix Z, a function of
divergence). Standardised residuals z are then modelled as

    z = G_units @ u + G_other @ v + e

where u are the effects of the units being tested (sequences or regions), v are
nuisance effects (e.g. taxon-pair effects in the plastome analysis; none for CO1)
and e is pair-level noise. Effects are estimated jointly by least squares.

Anomaly test
------------
Unit effects are expressed as robust z-scores (median / MAD, within class if
classes are given). The null hypothesis is that all unit effects are drawn from one
normal distribution. Null datasets are simulated by drawing unit effects from that
distribution, keeping nuisance effects, resampling pair-level residuals and passing
each dataset through the full pipeline (refitting the reference curve). From these
simulations we obtain:
  * per-unit p-values (pooled null of |z|), Benjamini-Hochberg q-values and
    family-wise p-values (null distribution of the maximum |z|);
  * a generalized ESD test (Rosner 1983) for up to k outliers, with critical values
    from the simulations and the per-step threshold calibrated so that the whole
    procedure has the requested false-positive rate;
  * conditional anomaly tests (is a unit anomalous after allowing for covariates?).
"""
import numpy as np

# ----------------------------------------------------------------------------- helpers
def bh(p):
    """Benjamini-Hochberg q-values."""
    p = np.asarray(p, float); m = len(p); o = np.argsort(p); q = np.empty(m)
    q[o] = np.minimum.accumulate((p[o] * m / np.arange(1, m + 1))[::-1])[::-1]
    return np.minimum(q, 1)

def pooled_p(obs_abs, null_abs):
    """P(|z_null| >= |z_obs|) using all simulated values pooled."""
    s = np.sort(np.ravel(null_abs))
    return (s.size - np.searchsorted(s, obs_abs, side="left") + 1) / (s.size + 1)

# ----------------------------------------------------------------------------- model
class ResidualModel:
    def __init__(self, y, Z, G_units, G_other=None, classes=None, seed=1):
        self.y = np.asarray(y, float); self.Z = Z; self.Hz = np.linalg.pinv(Z)
        self.nu = G_units.shape[1]
        self.G = G_units if G_other is None else np.hstack([G_units, G_other])
        self.Gp = np.linalg.pinv(self.G)
        self.classes = np.array(["all"] * self.nu) if classes is None else np.asarray(classes)
        self.rng = np.random.default_rng(seed)
        # observed fit
        self.beta = self.Hz @ self.y
        r = self.y - self.Z @ self.beta
        self.sr = r.std()
        self.r2 = 1 - (r ** 2).sum() / ((self.y - self.y.mean()) ** 2).sum()
        self.z = r / self.sr
        coef = self.Gp @ self.z
        self.u = coef[:self.nu] - coef[:self.nu].mean()
        self.v = coef[self.nu:]
        self.e = self.z - self.G @ coef
        # sampling SE of each unit effect, by resampling pair-level residuals
        Ue = np.array([(self.Gp @ self.rng.permutation(self.e))[:self.nu] for _ in range(1000)])
        self.se = Ue.std(0)
        self.zo, self.tau, self.centre = self.robust_z(self.u[None])
        self.zo = self.zo[0]; self.tau = float(self.tau[0, 0]); self.centre = self.centre[0]

    # share of residual variance explained by the effects, against shuffled data
    def variance_share(self, nshuffle=200):
        share = 1 - (self.e ** 2).sum() / (self.z ** 2).sum()
        null = []
        for _ in range(nshuffle):
            zz = self.rng.permutation(self.z); c = self.Gp @ zz
            null.append(1 - ((zz - self.G @ c) ** 2).sum() / (zz ** 2).sum())
        return share, float(np.mean(null)), float(np.max(null))

    def pipeline(self, Y):
        """Y (B, n_obs) -> unit effects (B, n_units)."""
        R = Y - (Y @ self.Hz.T) @ self.Z.T
        Zs = R / R.std(1, keepdims=True)
        C = Zs @ self.Gp.T
        U = C[:, :self.nu]
        return U - U.mean(1, keepdims=True)

    def robust_z(self, U):
        """Class-centred robust z-scores. U (B, n_units)."""
        centre = np.zeros_like(U)
        for c in np.unique(self.classes):
            ix = self.classes == c
            centre[:, ix] = np.median(U[:, ix], 1, keepdims=True)
        X = U - centre
        mad = 1.4826 * np.median(np.abs(X), 1, keepdims=True)
        tau2 = np.maximum(mad ** 2 - np.mean(self.se ** 2), 1e-6)
        return X / np.sqrt(tau2 + self.se ** 2), np.sqrt(tau2), centre

    def simulate(self, B=2000, mean_effects=None, tau=None):
        """Null datasets with normally distributed unit effects; returns simulated unit effects."""
        mean_effects = self.centre if mean_effects is None else mean_effects
        tau = self.tau if tau is None else tau
        Us = mean_effects[None] + self.rng.normal(0, tau, (B, self.nu))
        E = np.array([self.rng.permutation(self.e) for _ in range(B)])
        other = (self.G[:, self.nu:] @ self.v) if self.v.size else 0
        Y = self.Z @ self.beta + self.sr * (Us @ self.G[:, :self.nu].T + other + E)
        return self.pipeline(Y)

    # ------------------------------------------------------------------ anomaly tests
    def anomaly(self, B=2000):
        self.zs = self.robust_z(self.simulate(B))[0]
        p = pooled_p(np.abs(self.zo), np.abs(self.zs))
        fwer = (np.abs(self.zs).max(1)[:, None] >= np.abs(self.zo)[None]).mean(0)
        return dict(z=self.zo, p=p, q=bh(p), p_fwer=fwer)

    def esd(self, k=6, tail="two-sided", alpha=0.05):
        """Generalized ESD with simulation critical values and procedure-level calibration."""
        Ro, Io = esd_stats(self.zo[None], k, tail)
        Rs, _ = esd_stats(self.zs, k, tail)
        h = len(Rs) // 2
        # per-step alpha such that the whole procedure has false-positive rate alpha
        lo, hi = 1e-4, alpha
        for _ in range(30):
            a = (lo + hi) / 2
            crit = np.percentile(Rs[:h], 100 * (1 - a), 0)
            if (Rs[h:] > crit).any(1).mean() > alpha: hi = a
            else: lo = a
        a = lo
        p = (1 + (Rs >= Ro).sum(0)) / (len(Rs) + 1)
        sig = [i for i in range(k) if p[i] < a]
        n_out = max(sig) + 1 if sig else 0
        return dict(order=Io[0], R=Ro[0], p_step=p, alpha_step=a, n_outliers=n_out)

    def conditional(self, covariates, subset=None, B=1000, extra_classes=True):
        """Anomaly after regressing unit effects on covariates (and class) within a subset."""
        idx = np.arange(self.nu) if subset is None else np.asarray(subset)
        cols = [np.ones(len(idx))] + [np.asarray(c)[idx] for c in np.atleast_2d(covariates)]
        cl = self.classes[idx]
        if extra_classes:
            for c in np.unique(cl)[1:]:
                cols.append((cl == c).astype(float))
        X = np.column_stack(cols)
        def resid(U):
            b = np.linalg.lstsq(X, U[:, idx].T, rcond=None)[0]
            Rv = U[:, idx] - (X @ b).T
            mad = 1.4826 * np.median(np.abs(Rv), 1, keepdims=True)
            t2 = np.maximum(mad ** 2 - np.mean(self.se[idx] ** 2), 1e-6)
            return Rv / np.sqrt(t2 + self.se[idx] ** 2), np.sqrt(t2)
        zc, tc = resid(self.u[None]); zc = zc[0]; tc = float(tc[0, 0])
        b = np.linalg.lstsq(X, self.u[idx], rcond=None)[0]
        mean = self.u.copy(); mean[idx] = X @ b
        Us = np.tile(self.u, (B, 1))
        Us[:, idx] = mean[idx][None] + self.rng.normal(0, tc, (B, len(idx)))
        E = np.array([self.rng.permutation(self.e) for _ in range(B)])
        other = (self.G[:, self.nu:] @ self.v) if self.v.size else 0
        Y = self.Z @ self.beta + self.sr * (Us @ self.G[:, :self.nu].T + other + E)
        zz, _ = resid(self.pipeline(Y))
        z_out = np.full(self.nu, np.nan); p_out = np.full(self.nu, np.nan)
        z_out[idx] = zc; p_out[idx] = pooled_p(np.abs(zc), np.abs(zz))
        return z_out, p_out

def esd_stats(X, k, tail):
    """Rosner's R statistics for up to k steps. X (B, n) -> R (B, k), removed indices (B, k)."""
    X = X.astype(float); B, n = X.shape
    R = np.zeros((B, k)); I = np.zeros((B, k), int); mask = np.ones((B, n), bool)
    for i in range(k):
        Xm = np.where(mask, X, np.nan)
        m = np.nanmean(Xm, 1, keepdims=True); s = np.nanstd(Xm, 1, ddof=1, keepdims=True)
        dev = (Xm - m) / s if tail == "upper" else np.abs(Xm - m) / s
        dev = np.where(mask, dev, -np.inf)
        j = np.argmax(dev, 1); R[:, i] = dev[np.arange(B), j]; I[:, i] = j
        mask[np.arange(B), j] = False
    return R, I

# ----------------------------------------------------------------------------- dN/dS
def genetic_code(table="standard"):
    B = "TCAG"; aa = "FFLLSSSSYY**CCWWLLLLPPPPHHQQRRRRIIIMTTTTNNKKSSRRVVVVAAAADDEEGGGG"
    code = {a + b + c: aa[16 * i + 4 * j + k] for i, a in enumerate(B) for j, b in enumerate(B) for k, c in enumerate(B)}
    if table == "invertebrate_mito":   # NCBI table 5
        code.update({"AGA": "S", "AGG": "S", "ATA": "M", "TGA": "W"})
    return code

class NeiGojobori:
    """Nei & Gojobori (1986) synonymous/non-synonymous counts with Jukes-Cantor correction."""
    def __init__(self, table="standard"):
        import itertools
        self.code = genetic_code(table); self.it = itertools
        self.S = {c: self._syn_sites(c) for c in self.code if self.code[c] != "*"}
    def _syn_sites(self, c):
        s = 0
        for p in range(3):
            for n in "ACGT":
                if n == c[p]: continue
                m = c[:p] + n + c[p + 1:]
                if self.code[m] == "*": continue
                s += (self.code[m] == self.code[c]) / 3
        return s
    def _path(self, c1, c2):
        pos = [p for p in range(3) if c1[p] != c2[p]]; sd = nd = k = 0
        for order in self.it.permutations(pos):
            cur = c1; s = n = 0; ok = True
            for p in order:
                nx = cur[:p] + c2[p] + cur[p + 1:]
                if self.code[nx] == "*": ok = False; break
                s += self.code[nx] == self.code[cur]; n += self.code[nx] != self.code[cur]; cur = nx
            if ok: sd += s; nd += n; k += 1
        return (sd / k, nd / k) if k else (np.nan, np.nan)
    def counts(self, codons1, codons2):
        """Return (S, N, Sd, Nd) for two aligned lists of codons."""
        S = N = Sd = Nd = 0
        for c1, c2 in zip(codons1, codons2):
            if any(b not in "ACGT" for b in c1 + c2): continue
            if self.code[c1] == "*" or self.code[c2] == "*": continue
            s = (self.S[c1] + self.S[c2]) / 2; S += s; N += 3 - s
            if c1 != c2:
                a, b = self._path(c1, c2)
                if np.isfinite(a): Sd += a; Nd += b
        return S, N, Sd, Nd
    @staticmethod
    def jc(p):
        return -0.75 * np.log(1 - 4 * p / 3) if p < 0.75 else np.nan
    def dnds(self, S, N, Sd, Nd):
        dS, dN = self.jc(Sd / S), self.jc(Nd / N)
        return dN, dS, (dN / dS if dS and dS > 0 else np.nan)
