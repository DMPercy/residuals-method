# Supplementary material: the residuals method

Minimal scripts and data to reproduce the anomaly-detection analyses and the main CO1 and plastome
residual results of *What does AI see? Separating phylogenetic from non-phylogenetic signal in
alignment-free DNA representations*. Further material is available from the authors on request.

## Contents, in order of importance

### Scripts (`scripts/`)

| Rank | File | Purpose |
|---|---|---|
| 1 | `residuals_core.py` | Shared statistics: reference-curve regression, joint estimation of unit effects, robust z-scores, simulated null, calibrated generalized ESD test, conditional anomaly tests, Nei–Gojobori dN/dS. Imported by the two analysis scripts. |
| 1 | `co1_residuals.py` | CO1 analysis: p-distance, k-mer and embedding distances, residuals, variance partitioning, GC3 and dN/dS correlates, anomaly detection and two-stage tests. |
| 2 | `plastome_region_residuals.py` | Plastome analysis with regions as units: k-mer and DNA-LM region distances (full sequence and substitutions only), pooled reference curve, region and taxon-pair effects, covariates (gap fraction, substitution clustering, length, dN/dS), anomaly detection and two-stage tests. |
| 3 | `embed_dnabert_colab.py` | Generates DNABERT-2 or DNABERT-S embeddings from a FASTA file in Google Colab, in the CSV format read by the analysis scripts. |

### Data (`data/`, about 3 MB)

| Rank | File | Contents |
|---|---|---|
| 1 | `anonymised_CO1_52.fasta` | The 52 aligned CO1 sequences (850 bp). |
| 2 | `plastome_regions_512bp.fasta` | The 146 plastome regions for 11 taxa, cut into chunks of up to 512 bp at identical alignment columns, from the inversion-corrected alignment with IRb removed. Headers are `region::chunk::version::taxon`; `full` = gap-stripped sequence (indels retained), `sub` = complete aligned sites only. |
| 3 | `dnabert_s_embeddings_CO1.csv` | DNABERT-S embeddings of the 52 CO1 sequences (768 dimensions). |

### Optional data (`data_optional/`, about 42 MB; supplied separately)

| Rank | File | Contents |
|---|---|---|
| 4 | `dnabert2_plastome_full.csv` | DNABERT-2 embeddings of the plastome region chunks (full sequence). |
| 5 | `dnabert_s_plastome_full.csv` | DNABERT-S embeddings, full sequence. |
| 6 | `dnabert_s_plastome_sub.csv` | DNABERT-S embeddings, substitutions only. |

These can be regenerated from `plastome_regions_512bp.fasta` with `embed_dnabert_colab.py`.
(They were produced from chunks of up to about 1 kb, so their chunk numbering differs from the
512 bp FASTA; the analysis combines chunks into region means, so this does not matter.)

### Example output (`results/`)

The output of the commands below, for checking a re-run.

## Running

Requires Python 3 with numpy, scipy and pandas. Each analysis takes under a minute on a laptop.

```
cd scripts
python co1_residuals.py --fasta ../data/anonymised_CO1_52.fasta \
    --embeddings ../data/dnabert_s_embeddings_CO1.csv --outdir ../results/co1

python plastome_region_residuals.py --fasta ../data/plastome_regions_512bp.fasta --outdir ../results/plastome \
    --embedding DNABERT-2:full=../data_optional/dnabert2_plastome_full.csv \
    --embedding DNABERT-S:full=../data_optional/dnabert_s_plastome_full.csv \
    --embedding DNABERT-S:sub=../data_optional/dnabert_s_plastome_sub.csv
```

The `--embedding` options can be omitted to run the k-mer analyses alone. P-values come from
simulations (2,000 by default, fixed random seed), so they can differ slightly from those in the
paper in the second significant figure.

## What the scripts reproduce

* CO1: correlations of k-mer (r = 0.88) and DNABERT-S (r = 0.48) distance with p-distance;
  sequence effects and variance partitioning; correlations with GC3, dN, dS and dN/dS;
  ESD outlier tests (no outliers); two-stage tests (test_26, test_50, test_29).
* Plastomes: region effects and their correlates; ESD outlier tests; Table 4; two-stage tests
  (*ycf2*, *trnL*-UAA intron); DNA-LM comparisons.

CO1 sequence labels (`test_1` … `test_53`; `test_41` absent) correspond to the `sample_` labels
used in the text.
