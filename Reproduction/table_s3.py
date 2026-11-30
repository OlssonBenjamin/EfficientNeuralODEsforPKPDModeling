"""Table S3: per-subject RMSE as % of each subject's observed range.
Usage (from the repository root, after eval_individual.py): python Reproduction/table_s3.py
"""
import json, sys, io, zipfile, numpy as np, pandas as pd
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
r = json.load(open(f"{REPO}/Reproduction/individual_eval.json")); doses = r["doses"]; R = r["results"]
sel = [50, 100, 150, 200, 250]
def idx(kind):
    s = np.zeros(35, int); first, small, big = (41, 40, 200) if kind == "pk" else (46, 45, 195)
    s[1] = first; s[2] = s[1] + (200 if kind == "pk" else 195); i = 3
    while i < 35: s[i] = s[i-1] + small; s[i+1] = s[i] + big; i += 2
    if kind == "pd": s[-1] -= 10
    return s
rng = {}
for d in sel:
    with zipfile.ZipFile(f"{REPO}/Dose Size Data Zipped/PK_PD_{d}_24_8_100.csv.zip") as z:
        df = pd.read_csv(io.BytesIO(z.read([n for n in z.namelist() if n.endswith('.csv')][0])), usecols=["ID","CP","RESPONSE"])
    for kind, col in [("pk", "CP"), ("pd", "RESPONSE")]:
        s = idx(kind); y = np.array([df[df.ID == p][col].values[s] for p in range(1, 101)])
        rng[(kind, d)] = y.max(1) - y.min(1)
out = {}
for kind, models in [("pk", ["node_pk_dt1.0", "rnn_pk", "mlp_pk"]), ("pd", ["node_pd_dt2.0", "rnn_pd", "mlp_pd"])]:
    print(f"\n{kind.upper()}: per-subject RMSE as % of the subject's observed range: median [5th-95th pct], mean over 5 seeds")
    print(f"{'model':14s}" + "".join(f"{d:>20d}" for d in sel))
    for m in models:
        rm = np.array(R[m]["rmse_subject"]); row = ""
        for d in sel:
            x = 100 * rm[:, doses.index(d), :] / rng[(kind, d)][None, :]
            row += f"{np.median(x,1).mean():6.1f} [{np.percentile(x,5,1).mean():4.1f}-{np.percentile(x,95,1).mean():5.1f}]"
        print(f"{m:14s}{row}")
