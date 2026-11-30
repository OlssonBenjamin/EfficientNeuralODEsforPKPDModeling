"""Re-evaluate saved weights on the number-of-doses test set (1-15 doses of 75 mg) and compare with stored MSEs.
Usage (from the repository root): python Reproduction/eval_num_dose.py"""
import sys, io, zipfile
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
DEFS = f"{REPO}/Reproduction/eval_individual.py"
src = open(DEFS).read()
src = src[:src.index("SEEDS = {")]                       # model definitions + data helpers only
sys.argv = [DEFS, REPO, "/tmp"]
exec(compile(src, DEFS, "exec"))
import numpy as np, pandas as pd, torch

def load_n(n, kind):
    cov = pd.read_csv(f"{REPO}/Num Dose Data/75_24_{n}.csv")
    with zipfile.ZipFile(f"{REPO}/Num Dose Data/PKPD_75_24_{n}.csv.zip") as z:
        name = [m for m in z.namelist() if m.endswith(".csv")][0]
        df = pd.read_csv(io.BytesIO(z.read(name)), usecols=["ID", "time", "CP", "RESPONSE"])
    col = "CP" if kind == "pk" else "RESPONSE"; s = sample_idx(kind); y = []
    for pid in range(1, 101):
        g = df[df.ID == pid]; y.append(g[col].values[s]); t = g.time.values[s]
    x = cov.set_index("ID").loc[range(1, 101), ["WT", "AGE", "SEX"]].values
    inp = torch.tensor(np.hstack([x, np.full((100, 1), (75 - MU) / SD)]), dtype=torch.float32)
    return inp, torch.tensor(t, dtype=torch.float32), np.array(y)

SEEDS = {"pk": [0, 1, 2, 3, 4], "pd": [0, 1, 3, 4, 5]}
STEP = {"pk": 1.0, "pd": 2.0}
with torch.no_grad():
    for kind in ["pk", "pd"]:
        data = {n: load_n(n, kind) for n in range(1, 16)}
        for model in ["node", "rnn", "mlp"]:
            mine, stored = [], []
            for seed in SEEDS[kind]:
                net, wname = build(model, kind, STEP[kind] if model == "node" else None)
                if model == "node" and kind == "pd":          # the number-of-doses PD script does not clip the NODE output
                    net.forward = (lambda self: (lambda inp, dt, t: self.node(torch.cat([torch.full((inp.size(0), 1), 50.0), self.patient_encoding(inp[:, :-1]), dt, inp[:, -1:]], 1), t)[:, :, 0]))(net)
                net.load_state_dict(torch.load(f"{REPO}/Saved Weights/{wname.format(k=kind, s=seed)}", weights_only=True)); net.eval()
                row = []
                for n in range(1, 16):
                    inp, t, y = data[n]
                    dt = (torch.arange(n, dtype=torch.float32) * 24.0).expand(100, n)
                    row.append(np.mean((net(inp, dt, t).T.numpy() - y) ** 2))
                mine.append(row); stored.append(np.load(f"{REPO}/Evaluation Results/{model}_{kind}_num_dose_{seed}.npy"))
            mine, stored = np.array(mine), np.array(stored)
            print(f"{model}_{kind:3s} max rel. dev. {np.max(np.abs(mine - stored) / np.maximum(stored, 1e-6)):.2e}")
