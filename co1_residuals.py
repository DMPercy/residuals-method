"""
co1_residuals.py - residuals method and anomaly detection for a single aligned locus (CO1).

Usage
-----
    python co1_residuals.py --fasta anonymised_CO1_52.fasta \
        --embeddings dnabert_s_embeddings_CO1.csv --outdir results_co1

--embeddings is optional (CSV: first column = sequence ID, remaining columns = embedding
dimensions; one row per sequence). Without it, only k-mers are analysed.

What it does
------------
1. p-distance (pairwise deletion of non-ACGT) between all aligned sequences.
2. Representations: k-mer frequency vectors (k = 3-6, normalised per k, concatenated,
   standardised column-wise) compared by Manhattan distance; embeddings (standardised
   column-wise) compared by Euclidean distance.
3. Linear regression of distance on p-distance; standardised residuals.
4. Sequence effects (r_ij = u_i + u_j + e_ij), variance partitioning, robust z-scores,
   simulation-calibrated anomaly p-values, FDR, family-wise p, generalized ESD test.
5. Correlates computed independently of any representation: GC3, and dN, dS, dN/dS against
   the consensus (Nei-Gojobori, Jukes-Cantor, invertebrate mitochondrial code).
6. Hypothesis-driven two-stage tests: the three highest and three lowest sequences by GC3
   and by dN/dS, Bonferroni-corrected for six tests, plus anomaly beyond GC3 / dN/dS.

Outputs (in --outdir): summary.txt and sequence_table.csv.
Requires numpy, scipy, pandas. Runs in a few minutes on a laptop.
"""
import argparse, itertools, os
import numpy as np, pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import pearsonr
from residuals_core import ResidualModel, NeiGojobori

def read_fasta(path):
    seqs, name = {}, None
    for line in open(path):
        line = line.strip()
        if not line: continue
        if line.startswith(">"): name = line[1:].split()[0]; seqs[name] = []
        else: seqs[name].append(line.upper())
    return {k: "".join(v) for k, v in seqs.items()}

def kmer_vector(s, ks=(3, 4, 5, 6)):
    out = []
    for k in ks:
        idx = {"".join(t): n for n, t in enumerate(itertools.product("ACGT", repeat=k))}
        v = np.zeros(4 ** k)
        for p in range(len(s) - k + 1):
            w = s[p:p + k]
            if w in idx: v[idx[w]] += 1
        out.append(v / max(v.sum(), 1))
    return np.concatenate(out)

def zscore_cols(X):
    sd = X.std(0); keep = sd > 0
    return (X[:, keep] - X[:, keep].mean(0)) / sd[keep]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--embeddings", default=None)
    ap.add_argument("--outdir", default="results_co1")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

    seqs = read_fasta(a.fasta); ids = list(seqs); N = len(ids)
    A = np.array([list(seqs[i]) for i in ids]); ok = np.isin(A, list("ACGT"))
    iu = np.triu_indices(N, 1)
    P = np.zeros((N, N))
    for i, j in zip(*iu):
        m = ok[i] & ok[j]; P[i, j] = P[j, i] = (A[i, m] != A[j, m]).mean()
    x = P[iu]

    reps = {"k-mer Manhattan": cdist(*(2 * [zscore_cols(np.array([kmer_vector(seqs[i].replace("-", "")) for i in ids]))]), "cityblock")[iu]}
    if a.embeddings:
        E = pd.read_csv(a.embeddings, index_col=0).loc[ids].values.astype(float)
        name = os.path.splitext(os.path.basename(a.embeddings))[0]
        reps[f"embedding ({name}) Euclidean"] = cdist(zscore_cols(E), zscore_cols(E))[iu]

    # ---- independent correlates: reading frame, GC3, dN/dS against the consensus
    ng = NeiGojobori("invertebrate_mito")
    stops = lambda f: sum(ng.code.get("".join(s[c:c + 3]), "X") == "*" for s in A for c in range(f, A.shape[1] - 2, 3))
    frame = min(range(3), key=stops)
    third = A[:, frame + 2::3]
    gc3 = np.array([np.isin(r, ["G", "C"]).sum() / max(np.isin(r, list("ACGT")).sum(), 1) for r in third])
    cons = "".join(max("ACGT", key=lambda b: (A[:, c] == b).sum()) for c in range(A.shape[1]))
    cods = lambda s: ["".join(s[c:c + 3]) for c in range(frame, len(s) - 2, 3)]
    dnds = np.array([ng.dnds(*ng.counts(cods(s), cods(cons))) for s in A])  # dN, dS, dN/dS
    dN, dS, w = dnds.T

    X = np.zeros((len(x), N)); X[np.arange(len(x)), iu[0]] = 1; X[np.arange(len(x)), iu[1]] = 1
    Z = np.column_stack([np.ones_like(x), x])
    table = pd.DataFrame(dict(sequence=ids, GC3=gc3, dN=dN, dS=dS, dNdS=w))
    lines = [f"CO1 residuals analysis: {N} sequences, {len(x)} pairs, reading frame offset {frame}\n"]
    def sel6(v):
        o = np.argsort(v); return list(o[-3:][::-1]) + list(o[:3])

    for rname, y in reps.items():
        M = ResidualModel(y, Z, X, seed=a.seed)
        share, nmean, nmax = M.variance_share()
        r = pearsonr(x, y)[0]; R2 = r ** 2
        res = M.anomaly(a.sims)
        lines += [f"=== {rname}",
                  f"r with p-distance = {r:.3f} (R2 = {R2:.3f})",
                  f"sequence effects explain {share:.2f} of residual variance (shuffled: mean {nmean:.3f}, max {nmax:.3f})",
                  f"variance partition: divergence {R2:.2f}, sequence effects {(1-R2)*(share-nmean)/(1-nmean):.2f}, pair remainder {(1-R2)*(1-(share-nmean)/(1-nmean)):.2f}",
                  f"sequence effects vs mean p-distance: r = {pearsonr(M.u, P.sum(1)/(N-1))[0]:+.2f}"]
        for lab, v in [("GC3", gc3), ("dN/dS", w), ("dS", dS), ("dN", dN)]:
            rr, pp = pearsonr(M.u, v); lines.append(f"  effect vs {lab}: r = {rr:+.3f} (p = {pp:.4f})")
        for tail in ["upper", "two-sided"]:
            e = M.esd(6, tail)
            flagged = [ids[i] for i in e["order"][:e["n_outliers"]]]
            lines.append(f"ESD ({tail}, up to 6, calibrated per-step alpha {e['alpha_step']:.4f}): {e['n_outliers']} outlier(s) {flagged}")
        zg, pg = M.conditional(gc3); zw, pw = M.conditional(w)
        tag = rname.split()[0]
        table[f"{tag}_effect"] = M.u; table[f"{tag}_z"] = res["z"]; table[f"{tag}_p"] = res["p"]
        table[f"{tag}_q"] = res["q"]; table[f"{tag}_p_fwer"] = res["p_fwer"]
        table[f"{tag}_p_beyond_GC3"] = pg; table[f"{tag}_p_beyond_dNdS"] = pw
        for sname, v in [("GC3", gc3), ("dN/dS", w)]:
            lines.append(f"two-stage, six selected by {sname} (Bonferroni x6):")
            for i in sel6(v):
                lines.append(f"   {ids[i]:12s} {sname}={v[i]:.4f}  z={res['z'][i]:+.2f}  p={min(res['p'][i]*6,1):.4f}  "
                             f"beyond GC3 p={min(pg[i]*6,1):.4f}  beyond dN/dS p={min(pw[i]*6,1):.4f}")
        lines.append("")
    table.round(5).to_csv(os.path.join(a.outdir, "sequence_table.csv"), index=False)
    open(os.path.join(a.outdir, "summary.txt"), "w").write("\n".join(lines))
    print("\n".join(lines))

if __name__ == "__main__":
    main()
