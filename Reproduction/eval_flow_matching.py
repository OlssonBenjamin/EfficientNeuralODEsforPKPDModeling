"""Evaluate the five saved flow-matching PK models (seeds 0-4) on the dose-size test set (Table S4).

Re-implements TrainODE / TrainODEFunc from `Comparison Models/Flow Matching/Flow_Matching_PK.py`
(same module names, so the saved state_dict loads strictly with weights_only=True) and scores it
exactly like the other models: MSE over 100 subjects x 35 sampling times, plus per-subject RMSE as a
percentage of each subject's observed range.

Usage (from the repository root, after eval_individual.py): python Reproduction/eval_flow_matching.py
"""
import sys, io, json, zipfile
import numpy as np, pandas as pd, torch, torch.nn as nn
from torchdiffeq import odeint

torch.set_num_threads(2)
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
PREV = f"{REPO}/Reproduction/individual_eval.json"
DOSES = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250]
MU, SD = np.mean([100, 50, 0]), np.std([100, 50, 0])
B = 4


def sample_idx():
    s = np.zeros(35, dtype=int); s[1] = 41; s[2] = 241; i = 3
    while i < 35:
        s[i] = s[i - 1] + 40; s[i + 1] = s[i] + 200; i += 2
    return s


def load(dose):
    cov = pd.read_csv(f"{REPO}/Dose Size Data/{dose}_24_8_100.csv")
    with zipfile.ZipFile(f"{REPO}/Dose Size Data/PK_PD_{dose}_24_8_100.csv.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(io.BytesIO(z.read(name)), usecols=["ID", "time", "CP"])
    s = sample_idx(); y = []
    for pid in range(1, 101):
        g = df[df.ID == pid]; y.append(g.CP.values[s]); t = g.time.values[s]
    x = cov.set_index("ID").loc[range(1, 101), ["WT", "AGE", "SEX"]].values
    inp = torch.tensor(np.hstack([x, np.full((100, 1), (dose - MU) / SD)]), dtype=torch.float32)
    return inp, torch.tensor(t, dtype=torch.float32), np.array(y)


class NeuralODE(nn.Module):
    def __init__(self, f):
        super().__init__(); self.ode_func = f

    def forward(self, y, t):
        return odeint(self.ode_func, y, t, method="euler", options=dict(step_size=0.1))


class TrainODEFunc(nn.Module):
    def __init__(self):
        super().__init__()
        self.increasing_net = nn.Sequential(nn.Linear(B + 3, 64), nn.SiLU(), nn.Linear(64, 1), nn.Softplus())
        self.decreasing_net = nn.Sequential(nn.Linear(B + 2, 64), nn.SiLU(), nn.Linear(64, 1), nn.Softplus())
        self.peak_dose = 4

    def forward(self, t, y):
        c, steer, dt, dose = y[:, :1], y[:, 1:B + 1], y[:, B + 1:-1], y[:, -1:]
        ld = t - (dt * (dt <= t)).max(dim=1, keepdim=True)[0]
        if (ld >= self.peak_dose).any():                       # batch-wide switch, as in the original
            d = -self.decreasing_net(torch.cat([steer, ld, c], 1))
        else:
            d = self.increasing_net(torch.cat([steer, ld, c, dose], 1))
        return torch.cat([d, torch.zeros_like(steer), torch.zeros_like(dt), torch.zeros_like(dose)], -1)


class TrainODE(nn.Module):
    def __init__(self):
        super().__init__()
        self.patient_encoding = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, B))
        self.ode = TrainODEFunc()
        self.node = NeuralODE(self.ode)

    def solve(self, inp, dt, t):
        x = self.patient_encoding(inp[:, :-1])
        y0 = torch.zeros(inp.size(0), 1)
        return nn.functional.relu(self.node(torch.cat([y0, x, dt, inp[:, -1:]], 1), t)[:, :, 0])


SEEDS = [0, 1, 2, 3, 4]
models = []
for seed in SEEDS:
    m = TrainODE()
    m.load_state_dict(torch.load(f"{REPO}/Saved Weights/flow_matching_model_pk_{seed}", weights_only=True), strict=True)
    m.eval(); models.append(m)
print("parameters per model:", sum(p.numel() for p in models[0].parameters()))
dose_times = (torch.arange(9, dtype=torch.float32) * 24.0).expand(100, 9)
prev = json.load(open(PREV))["results"]
node = np.array(prev["node_pk_dt1.0"]["mse"]); rnn = np.array(prev["rnn_pk"]["mse"])
node_rm = np.array(prev["node_pk_dt1.0"]["rmse_subject"])
print("Table S4. PK test MSE, (mg/L)^2, mean (range) over five training runs; per-subject RMSE as % of range, median over subjects averaged over runs")
print(f"{'dose':>5} | {'FM mean (range)':>22} | {'NODE mean (range)':>22} | {'RNN mean':>8} | {'FM %range':>9} | {'NODE %range':>11}")
with torch.no_grad():
    for k, d in enumerate(DOSES):
        inp, t, y = load(d)
        rng = y.max(1) - y.min(1)
        mses, pcts = [], []
        for m in models:
            yhat = m.solve(inp, dose_times, t).T.numpy()
            mses.append(np.mean((yhat - y) ** 2))
            if d > 0:
                pcts.append(np.median(100 * np.sqrt(np.mean((yhat - y) ** 2, 1)) / rng))
        mses = np.array(mses)
        fm = f"{mses.mean():.3f} ({mses.min():.3f}-{mses.max():.3f})"
        nd = f"{node[:, k].mean():.3f} ({node[:, k].min():.3f}-{node[:, k].max():.3f})"
        if d > 0:
            nd_pct = np.median(100 * node_rm[:, k, :] / rng[None, :], 1).mean()
            pct = f"{np.mean(pcts):9.1f} | {nd_pct:11.1f}"
        else:
            pct = f"{'n/a':>9} | {'n/a':>11}"
        print(f"{d:5d} | {fm:>22} | {nd:>22} | {rnn[:, k].mean():8.3f} | {pct}")
