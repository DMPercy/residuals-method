"""
plastome_region_residuals.py - residuals method and anomaly detection with genomic regions as units.

Usage
-----
    python plastome_region_residuals.py --fasta plastome_regions_512bp.fasta --outdir results_plastome \
        [--embedding DNABERT-2:full=dnabert2_plastome_full.csv] \
        [--embedding DNABERT-S:full=dnabert_s_plastome_full.csv] \
        [--embedding DNABERT-S:sub=dnabert_s_plastome_sub.csv]

Input FASTA headers are  region::chunk::version::taxon  where version is
  full = each taxon's gap-stripped sequence for that chunk (indels retained)
  sub  = complete aligned sites only (identical length in all taxa; substitutions only).
Embedding CSVs have columns  sequence_id, n_tokens, dim_0 ... dim_n  with the same header
convention in sequence_id (their chunks may differ from those of the FASTA).

What it does
------------
1. For each region and taxon pair: substitution count (sub version), and distance for each
   representation: k-mer (k = 3-6) count vectors, Manhattan distance summed over chunks
   (full and sub); DNA-LM embeddings, token-weighted mean over chunks, standardised
   column-wise, squared Euclidean distance.
2. Pooled reference curve: log distance ~ cubic in log substitutions + quadratic in log region
   length + interaction (pairs with no substitutions excluded).
3. Region effects estimated jointly with taxon-pair effects; robust z within region class
   (gene, spacer, intron, rRNA); simulation-calibrated anomaly p, FDR, family-wise p, ESD.
4. Region covariates: gap fraction, substitution clustering (fraction of substitutions
   within 6 bp of another), length, and for genes dN/dS (Nei-Gojobori, plastid code, pooled
   over taxon pairs; codons rebuilt in the reference taxon's reading frame so that removed
   gap columns cannot shift the frame).
5. Conditional anomaly beyond covariates, and two-stage tests: genes with the three highest
   and three lowest dN/dS; the six regions with the largest gap fraction (Bonferroni x6).

Region class is taken from the region name: 'IGS_' = spacer, 'intron' = intron,
'rrn' = rRNA, otherwise gene (as produced by our region extraction).
Outputs: summary.txt and one region table per representation/version.
"""
import argparse, collections, difflib, itertools, os
import numpy as np, pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from residuals_core import ResidualModel, NeiGojobori

KIDX = {k: {"".join(t): n for n, t in enumerate(itertools.product("ACGT", repeat=k))} for k in range(3, 7)}
def kcounts(s):
    out = []
    for k in range(3, 7):
        v = np.zeros(4 ** k); idx = KIDX[k]
        for p in range(len(s) - k + 1):
            w = s[p:p + k]
            if w in idx: v[idx[w]] += 1
        out.append(v)
    return np.concatenate(out)

def region_class(r):
    if r.startswith("IGS"): return "spacer"
    if "intron" in r: return "intron"
    if r.startswith("rrn"): return "rRNA"
    return "gene"

def read_regions(path):
    recs, h = {}, None
    for line in open(path):
        line = line.strip()
        if line.startswith(">"): h = tuple(line[1:].split("::")); recs[h] = ""
        elif h: recs[h] += line.upper()
    ch = collections.defaultdict(lambda: collections.defaultdict(dict))
    for (r, c, v, t), s in recs.items(): ch[(r, v)][int(c)][t] = s
    return ch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fasta", required=True)
    ap.add_argument("--embedding", action="append", default=[], help="NAME:version=path.csv")
    ap.add_argument("--reference", default="Chenopodium_album", help="taxon whose reading frame defines codons")
    ap.add_argument("--outdir", default="results_plastome")
    ap.add_argument("--sims", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(); os.makedirs(a.outdir, exist_ok=True)

    ch = read_regions(a.fasta)
    regions = sorted({r for (r, v) in ch})
    taxa = sorted({t for d in ch.values() for c in d.values() for t in c})
    pairs = list(itertools.combinations(range(len(taxa)), 2)); NR, NP = len(regions), len(pairs)
    cls = np.array([region_class(r) for r in regions])
    cat = lambda r, v, t: "".join(ch[(r, v)][c].get(t, "") for c in sorted(ch[(r, v)]))

    # ---- substitutions, k-mer distances, covariates
    nsub = np.zeros((NR, NP)); dist = {"k-mer:full": np.zeros((NR, NP)), "k-mer:sub": np.zeros((NR, NP))}
    Lsub = np.zeros(NR); Lfull = np.zeros(NR); gap = np.zeros(NR); clu = np.full(NR, np.nan)
    for k, r in enumerate(regions):
        S = [np.array(list(cat(r, "sub", t))) for t in taxa]; Lsub[k] = len(S[0])
        fr = []
        for m, (i, j) in enumerate(pairs):
            ok = np.isin(S[i], list("ACGT")) & np.isin(S[j], list("ACGT"))
            pos = np.where((S[i] != S[j]) & ok)[0]; nsub[k, m] = len(pos)
            if len(pos) >= 2:
                g = np.diff(pos); near = np.zeros(len(pos), bool); near[1:] |= g < 6; near[:-1] |= g < 6; fr.append(near.mean())
        clu[k] = np.mean(fr) if fr else np.nan
        lf = np.array([len(cat(r, "full", t)) for t in taxa]); Lfull[k] = lf.mean(); gap[k] = 1 - Lsub[k] / lf.max()
        for v in ["full", "sub"]:
            for c in sorted(ch[(r, v)]):
                V = np.array([kcounts(ch[(r, v)][c].get(t, "")) for t in taxa])
                for m, (i, j) in enumerate(pairs): dist[f"k-mer:{v}"][k, m] += np.abs(V[i] - V[j]).sum()

    # ---- dN/dS per gene, codons rebuilt in the reference taxon's frame
    ng = NeiGojobori("standard"); w = np.full(NR, np.nan)
    for k, r in enumerate(regions):
        if cls[k] != "gene": continue
        F = cat(r, "full", a.reference); Sref = cat(r, "sub", a.reference)
        pos = []
        for tag, a1, a2, b1, b2 in difflib.SequenceMatcher(None, F, Sref, autojunk=False).get_opcodes():
            if tag == "equal": pos += list(range(a1, a2))
        if len(pos) != len(Sref): continue
        cod = [i for i in range(len(pos) - 2) if pos[i] % 3 == 0 and pos[i + 1] == pos[i] + 1 and pos[i + 2] == pos[i] + 2]
        C = [[s[i:i + 3] for i in cod] for s in (cat(r, "sub", t) for t in taxa)]
        tot = np.zeros(4)
        for i, j in pairs: tot += ng.counts(C[i], C[j])
        w[k] = ng.dnds(*tot)[2]

    # ---- DNA-LM embeddings
    for spec in a.embedding:
        label, path = spec.split("=", 1); name, ver = label.split(":")
        d = pd.read_csv(path); p = d.sequence_id.str.split("::", expand=True)
        d = d.assign(region=p[0].values, taxon=p[3].values)
        dims = [c for c in d.columns if c.startswith("dim_")]; E = d[dims].values.astype(float)
        emb = {}
        for (r, t), g in d.groupby(["region", "taxon"]):
            wt = g.n_tokens.values.astype(float); emb[(r, t)] = (E[g.index] * wt[:, None]).sum(0) / wt.sum()
        keys = sorted(emb); Mx = np.array([emb[k_] for k_ in keys]); Mx = (Mx - Mx.mean(0)) / Mx.std(0)
        Zd = {k_: Mx[i] for i, k_ in enumerate(keys)}
        dist[f"{name}:{ver}"] = np.array([[((Zd[(r, taxa[i])] - Zd[(r, taxa[j])]) ** 2).sum() for i, j in pairs] for r in regions])

    genes = np.where(cls == "gene")[0]
    def sel6(v, idx): o = idx[np.argsort(v[idx])]; return list(o[-3:][::-1]) + list(o[:3])
    selections = {"dN/dS (genes, 3 highest + 3 lowest)": sel6(w, genes), "gap fraction (6 highest)": list(np.argsort(-gap)[:6])}
    lines = [f"Plastome region analysis: {NR} regions, {len(taxa)} taxa, {NP} taxon pairs", f"classes: {dict(collections.Counter(cls))}", ""]

    for rep, D in dist.items():
        ver = rep.split(":")[1]; L = Lsub if ver == "sub" else Lfull
        ri, pi = np.nonzero((nsub >= 1) & (D > 0))
        a_ = np.log(nsub[ri, pi]); b_ = np.log(L[ri]); y = np.log(D[ri, pi]); M = len(y)
        Z = np.column_stack([np.ones(M), a_, a_ ** 2, a_ ** 3, b_, b_ ** 2, a_ * b_])
        GU = np.zeros((M, NR)); GU[np.arange(M), ri] = 1
        GP = np.zeros((M, NP)); GP[np.arange(M), pi] = 1
        med_r = np.median([np.corrcoef(nsub[k], D[k])[0, 1] for k in range(NR) if nsub[k].std() > 0])
        Mod = ResidualModel(y, Z, GU, GP, classes=cls, seed=a.seed)
        share, nmean, _ = Mod.variance_share()
        res = Mod.anomaly(a.sims)
        u = Mod.u
        zc, pc = Mod.conditional(np.vstack([gap, np.nan_to_num(clu, nan=np.nanmedian(clu))]))
        zw, pw = Mod.conditional(np.vstack([w, np.log(Lsub)]), subset=genes, extra_classes=False)
        T = pd.DataFrame(dict(region=regions, cls=cls, length=Lsub, gap_fraction=gap, clustering=clu, dNdS=w,
                              effect=u, se=Mod.se, z=res["z"], p=res["p"], q=res["q"], p_fwer=res["p_fwer"],
                              p_beyond_gap_clustering=pc, p_beyond_dNdS_length=pw))
        T.round(5).to_csv(os.path.join(a.outdir, f"regions_{rep.replace(':', '_')}.csv"), index=False)
        coding = mannwhitneyu(u[cls == "gene"], u[np.isin(cls, ["spacer", "intron"])]).pvalue
        lines += [f"=== {rep}", f"median within-region r (substitutions vs distance) = {med_r:.2f}; reference-curve R2 = {Mod.r2:.3f}",
                  f"region + pair effects explain {share:.2f} of residual variance (shuffled {nmean:.2f})",
                  f"effect vs gap fraction rho = {spearmanr(u, gap)[0]:+.2f}; vs clustering rho = {spearmanr(u, clu, nan_policy='omit')[0]:+.2f}; "
                  f"genes vs non-coding p = {coding:.2g}; genes: vs dN/dS rho = {spearmanr(u[genes], w[genes])[0]:+.2f}, vs length rho = {spearmanr(u[genes], Lsub[genes])[0]:+.2f}",
                  f"anomalous at FDR 5%: {(res['q'] < 0.05).sum()}; family-wise p < 0.05: {(res['p_fwer'] < 0.05).sum()}"]
        for tail in ["upper", "two-sided"]:
            e = Mod.esd(6, tail)
            lines.append(f"ESD ({tail}): {e['n_outliers']} outlier(s)" + (" [all six steps significant: may be more]" if e["n_outliers"] == 6 else "") +
                         ": " + ", ".join(f"{regions[i]} (z={res['z'][i]:+.1f})" for i in e["order"][:e["n_outliers"]]))
        for sname, idx in selections.items():
            lines.append(f"two-stage, selected by {sname} (Bonferroni x6):")
            for i in idx:
                lines.append(f"   {regions[i]:24s} z={res['z'][i]:+6.2f}  p={min(res['p'][i]*6,1):.4f}  beyond gap+clustering p={min(pc[i]*6,1):.4f}"
                             + (f"  beyond dN/dS+length p={min(pw[i]*6,1):.4f}" if cls[i] == "gene" else ""))
        lines.append("")
    open(os.path.join(a.outdir, "summary.txt"), "w").write("\n".join(lines)); print("\n".join(lines))

if __name__ == "__main__":
    main()
