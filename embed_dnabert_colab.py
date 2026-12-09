"""
embed_dnabert_colab.py - mean-pooled DNABERT-2 or DNABERT-S embeddings for every sequence in a FASTA file.

Run in Google Colab with a GPU runtime (Runtime > Change runtime type > T4 GPU). Paste into one cell,
set MODEL and FASTA below, and run. The first two lines install the library versions that the
models' own code requires (current transformers releases fail with it, and triton must be absent).

Output: CSV with columns  sequence_id, n_tokens, dim_0 ... dim_767  (one row per FASTA record),
the format read by co1_residuals.py (first column = ID) and plastome_region_residuals.py.
Embedding = mean over all tokens of the final hidden layer.
"""
# !pip -q install "transformers==4.29.2" einops
# !pip -q uninstall -y triton

MODEL = "zhihan1996/DNABERT-S"        # or "zhihan1996/DNABERT-2-117M"
FASTA = "plastome_regions_512bp.fasta"
OUT = "embeddings.csv"

import csv, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModel

def read_fasta(path):
    ids, seqs = [], []
    for line in open(path):
        line = line.strip()
        if line.startswith(">"): ids.append(line[1:].split()[0]); seqs.append("")
        elif line: seqs[-1] += line.upper().replace("-", "")
    return ids, seqs

if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
    model = AutoModel.from_pretrained(MODEL, trust_remote_code=True).to(dev).eval()
    ids, seqs = read_fasta(FASTA); t0 = time.time()
    with open(OUT, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["sequence_id", "n_tokens"] + [f"dim_{i}" for i in range(768)])
        with torch.no_grad():
            for n, (i, s) in enumerate(zip(ids, seqs)):
                x = tok(s, return_tensors="pt")["input_ids"].to(dev)
                h = model(x)[0][0]
                w.writerow([i, x.shape[1]] + [f"{v:.6f}" for v in h.mean(0).float().cpu().numpy()])
                if n % 500 == 0: print(n, f"{time.time() - t0:.0f}s")
    print("done", len(ids), "sequences")
    try:
        from google.colab import files; files.download(OUT)
    except ImportError:
        pass
