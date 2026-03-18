"""
EXP-020: LCPFN + CNN geometric mean ensemble submission
- CNN: EXP-016 ensemble (3 models, sigma=0.011), median NLL ~3.84
- LCPFN: pre-trained PFN with log-normalized anchors + accuracy-to-error flip
- Ensemble: log p_ens = 0.95 * log p_cnn + 0.05 * log p_lcpfn
- Local test improvement: median 3.8417 → 3.8341 (delta ~-0.008)
"""
import sys, math
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np
import torch
import torch.nn as nn
import lcpfn

from src.data import load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

SEQ_LEN = 50
ALPHA_CNN = 0.95         # CNN weight in geometric mean ensemble
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS).astype(np.float32)
OUT_CSV = Path(__file__).resolve().parent.parent / "submissions" / "exp020_lcpfn_ens095.csv"


# ── CNN architecture (EXP-016) ─────────────────────────────────────────────
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch),
        )
    def forward(self, x): return torch.relu(self.net(x) + x)


class CurveNet(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        head_in = ch * 8 + emb_dim + 2
        self.head = nn.Sequential(
            nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1),
        )
    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        return self.head(torch.cat([x, self.emb(lid), meta[:, 1:]], 1)).squeeze(1)


def main():
    print("=== EXP-020: LCPFN + CNN Ensemble ===")
    print(f"Device: {DEVICE}  |  CNN α={ALPHA_CNN:.2f}, LCPFN α={1-ALPHA_CNN:.2f}")

    # Load CNN ensemble
    ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE)
    sigma = ckpt["sigma"]
    cnn_models = []
    for state in ckpt["states"]:
        m = CurveNet().to(DEVICE)
        m.load_state_dict(state)
        m.eval()
        cnn_models.append(m)
    print(f"CNN: {len(cnn_models)} models, σ={sigma:.3f}")

    # Load LCPFN
    print("Loading LCPFN model...")
    lcpfn_model = lcpfn.LCPFN("EMSIZE512_NLAYERS12_NBUCKETS1000")
    lcpfn_model.model = lcpfn_model.model.to(DEVICE)
    lcpfn_model.model.eval()
    print("LCPFN loaded")

    # Load eval data
    eval_data, eval_learner = load_eval()
    n_eval = len(eval_data)
    print(f"Eval curves: {n_eval}")

    pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)
    n_fallback = 0

    for i in range(n_eval):
        curve = eval_data[i]
        obs_idx, obs_vals = get_observed(curve)
        lid = int(eval_learner[i])

        if len(obs_idx) < 1:
            pmfs[i] = np.ones(N_BINS) / N_BINS
            n_fallback += 1
            continue

        vals = obs_vals.astype(np.float32)
        n = len(vals)
        raw = (vals[-SEQ_LEN:] if n >= SEQ_LEN
               else np.concatenate([np.full(SEQ_LEN - n, vals[0], np.float32), vals]))

        # Target: 16 anchors ahead of last observed
        last_obs_idx = obs_idx[-1]
        target_idx = min(last_obs_idx + 16, len(ANCHORS) - 1)

        # ── CNN prediction ───────────────────────────────────────────────
        seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
        meta = torch.tensor(
            [[lid, min(n, 50) / 50.0, float(ANCHORS_f[obs_idx[-1]]) / 10000.0]],
            device=DEVICE
        )
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        lv = torch.tensor([float(raw[-1])], device=DEVICE)
        with torch.no_grad():
            delta = torch.stack([m(seq, lid_t, meta) for m in cnn_models]).mean(0)
        cnn_pmf = truncnorm_pmf_batch(lv + delta, torch.full_like(lv, sigma))[0].cpu().numpy()

        # ── LCPFN prediction ─────────────────────────────────────────────
        # Convert error rate → accuracy (LCPFN trained on increasing curves)
        acc = np.clip(1.0 - obs_vals, 1e-6, 1.0 - 1e-6).astype(np.float32)
        x_tr = torch.from_numpy(
            (LOG_ANCHORS[obs_idx] / LOG_ANCHORS[136]).reshape(-1, 1)
        ).to(DEVICE)
        y_tr = torch.from_numpy(acc.reshape(-1, 1)).to(DEVICE)
        x_te = torch.tensor(
            [[LOG_ANCHORS[target_idx] / LOG_ANCHORS[136]]],
            dtype=torch.float32, device=DEVICE
        )
        with torch.no_grad():
            logits = lcpfn_model(x_train=x_tr, y_train=y_tr, x_test=x_te)
        pmf_acc = torch.softmax(logits.squeeze(), dim=-1).cpu().numpy()
        # Flip: accuracy bin i → error-rate bin (999-i)
        lcpfn_pmf = np.clip(pmf_acc[::-1].copy(), 1e-10, None)
        lcpfn_pmf /= lcpfn_pmf.sum()

        # ── Geometric mean ensemble ──────────────────────────────────────
        log_ens = ALPHA_CNN * np.log(cnn_pmf) + (1 - ALPHA_CNN) * np.log(lcpfn_pmf)
        ens_pmf = np.exp(log_ens - log_ens.max())  # numerical stability
        ens_pmf /= ens_pmf.sum()

        pmfs[i] = ens_pmf

        if i % 100 == 0:
            print(f"  [{i}/{n_eval}]")

    print(f"Done. Fallback: {n_fallback}")
    OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    make_submission(pmfs, OUT_CSV)


if __name__ == "__main__":
    main()
