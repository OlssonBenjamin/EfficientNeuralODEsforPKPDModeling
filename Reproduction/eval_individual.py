"""Independent re-evaluation of the saved NODE / RNN / MLP weights on the dose-size test set.

Re-implements the architectures from the repository scripts (same module names, so the
saved state_dicts load with weights_only=True), then
  1. checks which Euler step size reproduces the stored MSEs in `Evaluation Results/`,
  2. computes per-subject RMSE and relative RMSE for every model, dose level and seed.

Expected output: every row matches the stored MSEs to ~1e-5, except
  * node_*_dt0.1: the same neural ODE weights solved at 0.1 h instead of the 1 h (PK) / 2 h (PD)
    used for training and for the paper; shown to document the step-size dependence;
  * mlp_pd: until Evaluation Results/mlp_pd_dose_size_*.npy is regenerated with the corrected
    Dose_Concentration_MSE_MLP_PD.py (9 dose times instead of 8).

Usage (from the repository root): python Reproduction/eval_individual.py
"""
import sys, io, zipfile, json
import numpy as np, pandas as pd, torch, torch.nn as nn
from torchdiffeq import odeint

torch.set_num_threads(2)
REPO = sys.argv[1] if len(sys.argv) > 1 else "."
OUT = sys.argv[2] if len(sys.argv) > 2 else "Reproduction"
DOSES = [0, 25, 50, 75, 100, 125, 150, 175, 200, 225, 250]
MU, SD = np.mean([100, 50, 0]), np.std([100, 50, 0])
B = 16
DOSE_TIMES = torch.arange(9, dtype=torch.float32) * 24.0      # 9 doses q24h


def sample_idx(kind):
    s = np.zeros(35, dtype=int)
    first, small, big = (41, 40, 200) if kind == "pk" else (46, 45, 195)
    s[1] = first; s[2] = s[1] + (200 if kind == "pk" else 195)
    i = 3
    while i < 35:
        s[i] = s[i - 1] + small; s[i + 1] = s[i] + big; i += 2
    if kind == "pd":
        s[-1] -= 10
    return s


def load(dose, kind):
    cov = pd.read_csv(f"{REPO}/Dose Size Data/{dose}_24_8_100.csv")
    with zipfile.ZipFile(f"{REPO}/Dose Size Data Zipped/PK_PD_{dose}_24_8_100.csv.zip") as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        df = pd.read_csv(io.BytesIO(z.read(name)), usecols=["ID", "time", "CP", "RESPONSE"])
    col = "CP" if kind == "pk" else "RESPONSE"
    s = sample_idx(kind)
    y, t = [], None
    for pid in range(1, 101):
        g = df[df.ID == pid]
        y.append(g[col].values[s]); t = g.time.values[s]
    x = cov.set_index("ID").loc[range(1, 101), ["WT", "AGE", "SEX"]].values
    d = np.full((100, 1), (dose - MU) / SD)
    inp = torch.tensor(np.hstack([x, d]), dtype=torch.float32)
    return inp, torch.tensor(t, dtype=torch.float32), np.array(y)


def mlp(i, o):
    return nn.Sequential(nn.Linear(i, 32), nn.SiLU(), nn.Linear(32, o))


def core():
    return nn.Sequential(nn.Linear(2 * B + 1, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU(), nn.Linear(32, 1))


def last_dose(t, dosing_times):
    m = dosing_times <= t
    return t - (dosing_times * m).max(dim=1, keepdim=True)[0]


def pd_bound(d, s, ld):
    up, down = (50.0 - s) / 50.0, s / 50.0
    pos = d > 0
    d = torch.where(pos & (ld > 24.0), d * up, d)
    return torch.where(~pos, d * down, d)


class ODEFunc(nn.Module):
    def __init__(self, pd):
        super().__init__(); self.net = core(); self.dose_encoding = mlp(2, B); self.pd = pd

    def forward(self, t, y):
        s, steer, dt, dose = y[:, :1], y[:, 1:B + 1], y[:, B + 1:-1], y[:, -1:]
        ld = last_dose(t, dt)
        d = self.net(torch.cat([s, steer, self.dose_encoding(torch.cat([ld, dose], 1))], 1))
        if self.pd:
            d = pd_bound(d, s, ld)
        return torch.cat([d, torch.zeros_like(steer), torch.zeros_like(dt), torch.zeros_like(dose)], 1)


class NeuralODE(nn.Module):
    def __init__(self, f, step):
        super().__init__(); self.ode_func = f; self.step = step

    def forward(self, y, t):
        return odeint(self.ode_func, y, t, method="euler", options=dict(step_size=self.step))


class LatentODE(nn.Module):
    def __init__(self, pd, step):
        super().__init__(); self.patient_encoding = mlp(3, B); self.node = NeuralODE(ODEFunc(pd), step); self.pd = pd

    def forward(self, inp, dt, t):
        x = self.patient_encoding(inp[:, :-1])
        y0 = torch.full((inp.size(0), 1), 50.0 if self.pd else 0.0)
        out = self.node(torch.cat([y0, x, dt, inp[:, -1:]], 1), t)[:, :, 0]
        return out.clamp(0, 50) if self.pd else out


class RNN(nn.Module):
    def __init__(self, pd):
        super().__init__(); self.net = core(); self.dose_encoding = mlp(2, B); self.pd = pd


class PKPDPredictor(nn.Module):
    def __init__(self, pd):
        super().__init__(); self.rnn = RNN(pd); self.patient_encoding = mlp(3, B); self.pd = pd

    def forward(self, inp, dt, t):
        steer = self.patient_encoding(inp[:, :-1]); r = self.rnn
        s = torch.full((inp.size(0), 1), 50.0 if self.pd else 0.0); out = [s.squeeze(1)]
        for j in range(len(t) - 1):
            tt = t[j + 1] if self.pd else t[j]          # PD RNN uses t_{j+1}, PK RNN uses t_j
            ld = last_dose(tt, dt)
            d = r.net(torch.cat([s, steer, r.dose_encoding(torch.cat([ld, inp[:, -1:]], 1))], 1))
            if self.pd:
                d = pd_bound(d, s, ld)
            s = s + d; out.append(s.squeeze(1))
        return torch.stack(out, 0)


class SimpleNetwork(nn.Module):
    def __init__(self, pd):
        super().__init__(); self.time_func = core(); self.dose_encoding = mlp(2, B); self.patient_encoding = mlp(3, B); self.pd = pd

    def forward(self, inp, dt, t):
        steer = self.patient_encoding(inp[:, :-1])
        out = torch.zeros(len(t), inp.size(0))
        if self.pd:
            out[0] += 50
        for j in range(1, len(t)):
            ld = last_dose(t[j], dt)
            enc = torch.cat([out[j - 1].unsqueeze(-1), steer, self.dose_encoding(torch.cat([ld, inp[:, -1:]], 1))], 1)
            out[j] = self.time_func(enc).squeeze(-1)
        return out.clamp(0, 50) if self.pd else out


def build(model, kind, step):
    pd = kind == "pd"
    if model == "node":
        return LatentODE(pd, step), "node_backprop_solver_{k}_{s}"
    if model == "rnn":
        return PKPDPredictor(pd), "rnn_{k}_{s}"
    return SimpleNetwork(pd), "mlp_{k}_{s}"


SEEDS = {"pk": [0, 1, 2, 3, 4], "pd": [0, 1, 3, 4, 5]}
STEPS = {"pk": [0.1, 1.0], "pd": [0.1, 2.0]}
data = {k: {d: load(d, k) for d in DOSES} for k in ["pk", "pd"]}
results, repro = {}, {}
with torch.no_grad():
    for kind in ["pk", "pd"]:
        for model in ["node", "rnn", "mlp"]:
            steps = STEPS[kind] if model == "node" else [None]
            for step in steps:
                key = f"{model}_{kind}" + (f"_dt{step}" if step else "")
                per_seed_mse, per_seed_rmse = [], []
                for seed in SEEDS[kind]:
                    net, wname = build(model, kind, step)
                    net.load_state_dict(torch.load(f"{REPO}/Saved Weights/{wname.format(k=kind, s=seed)}", weights_only=True))
                    net.eval()
                    mse_d, rmse_d = [], []
                    for d in DOSES:
                        inp, t, y = data[kind][d]
                        yhat = net(inp, DOSE_TIMES.expand(100, 9), t).T.numpy()     # (100, 35)
                        err = yhat - y
                        mse_d.append(np.mean(err ** 2))
                        rmse_d.append(np.sqrt(np.mean(err ** 2, axis=1)))
                    per_seed_mse.append(mse_d); per_seed_rmse.append(rmse_d)
                per_seed_mse = np.array(per_seed_mse); per_seed_rmse = np.array(per_seed_rmse)   # (5, 11), (5, 11, 100)
                stored_name = {"node": "node", "rnn": "rnn", "mlp": "mlp"}[model]
                stored = np.array([np.load(f"{REPO}/Evaluation Results/{stored_name}_{kind}_dose_size_{s}.npy") for s in SEEDS[kind]])
                repro[key] = float(np.max(np.abs(per_seed_mse - stored) / np.maximum(stored, 1e-6)))
                results[key] = {"mse": per_seed_mse.tolist(), "rmse_subject": per_seed_rmse.tolist()}
                print(f"{key:16s} max rel. dev. {repro[key]:.2e} | mine: " + " ".join(f"{v:.3g}" for v in per_seed_mse.mean(0)) + " | stored: " + " ".join(f"{v:.3g}" for v in stored.mean(0)), flush=True)

means = {k: {d: data[k][d][2].mean(axis=1).tolist() for d in DOSES} for k in ["pk", "pd"]}
json.dump({"doses": DOSES, "results": results, "repro": repro, "subject_mean_obs": means}, open(f"{OUT}/individual_eval.json", "w"))
print("saved", f"{OUT}/individual_eval.json")
