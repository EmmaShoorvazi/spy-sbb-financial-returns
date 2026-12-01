"""SB vs SBB (LightSBB-M) on standardized SPY daily log returns.

Source mu_0 = N(0,1); target mu_T = standardized SPY log returns.
  --beta 0     -> classical Schrodinger bridge (LightSB-M, K=1)
  --beta >0    -> Schrodinger-Bass bridge with that beta (K outer iterations)

Saves to results/<tag>/: generated samples, learned sigma*(t,x) and alpha*(t,x) on a grid.
Example:
  python run_spy_sbb.py --repo ../LightSBB-M --csv data/spy_daily.csv --beta 10
"""
import argparse, json, os, sys, time
import numpy as np
import pandas as pd
import torch

p = argparse.ArgumentParser()
p.add_argument("--repo", default="../LightSBB-M", help="path to the cloned LightSBB-M repo")
p.add_argument("--csv", default="data/spy_daily.csv")
p.add_argument("--beta", type=float, default=10.0, help="0 = classical SB")
p.add_argument("--eps", type=float, default=1.0)
p.add_argument("--K", type=int, default=5)
p.add_argument("--epochs", type=int, default=20000, help="epochs per stage (paper script: 20000)")
p.add_argument("--n_potentials", type=int, default=50)
p.add_argument("--batch", type=int, default=512)
p.add_argument("--n_gen", type=int, default=20000)
p.add_argument("--seed", type=int, default=42)
p.add_argument("--synthetic", action="store_true", help="use Student-t(4) instead of SPY (pipeline test)")
a = p.parse_args()

sys.path.insert(0, os.path.join(os.path.abspath(a.repo), "light_sbb"))
from lightsbm import LightSBM, MLP_network                      # noqa: E402
from train_lightsbb import training_sbb                        # noqa: E402
from train_lightsbb_beta_large import training_sbb_beta_large  # noqa: E402

torch.manual_seed(a.seed); np.random.seed(a.seed)
dev = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# ---------------- data ----------------
if a.synthetic:
    r = np.random.standard_t(4, 6000) / np.sqrt(2.0)          # unit variance
    meta = {"data": "synthetic Student-t(4)"}
else:
    px = pd.read_csv(a.csv, parse_dates=["Date"]).sort_values("Date")
    lr = np.log(px["AdjClose"]).diff().dropna().values
    mu, sd = lr.mean(), lr.std()
    r = (lr - mu) / sd
    meta = {"data": a.csv, "start": str(px["Date"].iloc[0].date()), "end": str(px["Date"].iloc[-1].date()),
            "n_returns": int(len(r)), "mean_logret": float(mu), "std_logret": float(sd)}
target = torch.tensor(r, dtype=torch.float32).unsqueeze(-1)

class Empirical:
    def __init__(self, t): self.t = t
    def sample(self, n): return self.t[torch.randint(len(self.t), (n,))].to(dev)

class Gauss:
    def sample(self, n): return torch.randn(n, 1, device=dev)

X_s, Y_s = Gauss(), Empirical(target)

# ---------------- model ----------------
is_sb = a.beta == 0
K = 1 if is_sb else a.K
large = (not is_sb) and a.beta >= 100
tag = "SB" if is_sb else f"SBB_beta{a.beta:g}"
out = os.path.join("results", tag + ("_synthetic" if a.synthetic else ""))
os.makedirs(out, exist_ok=True)

model = LightSBM(dim=1, n_potentials=a.n_potentials, epsilon=a.eps, S_diagonal_init=0.1, is_diagonal=True).to(dev)
model.init_r_by_samples(torch.cat([X_s.sample(a.n_potentials // 2),
                                   Y_s.sample(a.n_potentials - a.n_potentials // 2)]))
beta_train = 1e6 if is_sb else a.beta      # unused when K=1
t0 = time.time()
model_inv = None
if large:
    model = training_sbb_beta_large(X_s, Y_s, model, a.beta, K=K, n_epochs=a.epochs, min_epoch=a.epochs,
                                    batch_size=a.batch, lr=1e-3, eps=a.eps, safe_t=1e-2,
                                    print_every=max(1, a.epochs // 4), device=dev)
else:
    model_inv = MLP_network(input_dim=1, t_model=8, d_model=32).to(dev)
    model, model_inv = training_sbb(X_s, Y_s, model, model_inv, beta_train, K=K, n_epochs=a.epochs,
                                    min_epoch=a.epochs, batch_size=a.batch, lr=1e-3, eps=a.eps,
                                    safe_t=1e-2, print_every=max(1, a.epochs // 4), device=dev)
train_sec = time.time() - t0

# ---------------- generation (same as run_heavy_tail.py) ----------------
model.eval()
X0 = X_s.sample(a.n_gen)
T_ = 1 - 1e-2
if is_sb:
    XT = model(X0).detach()
else:
    if large:
        Y0 = (X0 - model.get_drift(torch.zeros(a.n_gen, device=dev), X0) / a.beta).detach()
    else:
        with torch.no_grad():
            Y0 = model_inv(torch.zeros((a.n_gen, 1), device=dev), X0)
    YT = model(Y0)
    XT = (YT + model.get_drift(torch.full((a.n_gen,), T_, device=dev), YT) / a.beta).detach()
np.save(os.path.join(out, "samples.npy"), XT.cpu().numpy().ravel())

# ---------------- learned controls on a grid ----------------
# X-space map: Y_t(x) (inverse network); drift alpha*(t,x) = s(t, Y_t(x));
# volatility sigma*(t,x) = sqrt(eps) * (1 + (1/beta) d/dy s(t,y)) at y = Y_t(x)   [1D, eq. after (8)]
ts = np.array([0.0, 0.25, 0.5, 0.75, 0.95])
xs = np.linspace(-6, 6, 241)
h = 1e-3
sig, alp = np.zeros((len(ts), len(xs))), np.zeros((len(ts), len(xs)))
xg = torch.tensor(xs, dtype=torch.float32, device=dev).unsqueeze(-1)
for i, t in enumerate(ts):
    tt = torch.full((len(xs),), float(t), device=dev)
    if is_sb:
        y = xg
    elif large:
        y = (xg - model.get_drift(tt, xg) / a.beta).detach()
    else:
        with torch.no_grad():
            y = model_inv(tt.unsqueeze(-1), xg)
    s0 = model.get_drift(tt, y).detach()
    alp[i] = s0.cpu().numpy().ravel()
    if is_sb:
        sig[i] = np.sqrt(a.eps)
    else:
        sp = model.get_drift(tt, y + h).detach(); sm = model.get_drift(tt, y - h).detach()
        ds = ((sp - sm) / (2 * h)).cpu().numpy().ravel()
        sig[i] = np.sqrt(a.eps) * (1 + ds / a.beta)
np.savez(os.path.join(out, "controls.npz"), t=ts, x=xs, sigma=sig, alpha=alp)
meta.update({"tag": tag, "beta": a.beta, "eps": a.eps, "K": K, "epochs": a.epochs, "seed": a.seed,
             "train_seconds": round(train_sec, 1), "device": str(dev)})
json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=2)
print(f"\nDone: {tag}  ({train_sec/60:.1f} min)  -> {out}/")
