"""Evaluate all existing models on local test split. Reuses trained .pt files."""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from src.data import load_train, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE

ANCHORS_f  = ANCHORS.astype(np.float32)
LOG_ANCH   = np.log1p(ANCHORS).astype(np.float32)
LOG_ANCH_N = LOG_ANCH / LOG_ANCH[-1]
SEQ_LEN    = 50

# ── Data split (same seed as all experiments) ──
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
test_idx = np.array(test_idx)

# ── Build test tasks ──
test_tasks = []
for i in test_idx:
    curve = data[i]
    valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17: continue
    kept = valid[:-16]
    ti = kept[-1] + 16
    if ti >= 137 or np.isnan(curve[ti]): continue
    test_tasks.append((i, kept, curve[kept].astype(np.float32), ti, float(curve[ti]), int(learner[i])))

print(f"Test tasks: {len(test_tasks)}")
test_targets = torch.tensor([t[4] for t in test_tasks], device=DEVICE)
results = {}

# ═══════════════════════════════════════════════════
# EXP-016: Delta CNN ensemble — exact arch from exp016_submit.py
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("EXP-016: Delta CNN ensemble")
print("="*60)
try:
    class ResBlock016(nn.Module):
        def __init__(self, ch, k=5):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
                nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
        def forward(self, x): return torch.relu(self.net(x) + x)

    class CurveNet016(nn.Module):
        def __init__(self, n_learners=12, emb_dim=16, ch=64):
            super().__init__()
            self.emb  = nn.Embedding(n_learners, emb_dim)
            self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
            self.body = nn.Sequential(ResBlock016(ch), ResBlock016(ch), ResBlock016(ch), ResBlock016(ch))
            self.pool = nn.AdaptiveAvgPool1d(8)
            self.head = nn.Sequential(
                nn.Linear(ch*8 + emb_dim + 2, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
                nn.Linear(128, 1))
        def forward(self, seq, lid, meta):
            x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
            return self.head(torch.cat([x, self.emb(lid), meta[:,1:]], 1)).squeeze(1)

    ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
    sigma_016 = ckpt["sigma"]
    models_016 = []
    for state in ckpt["states"]:
        m = CurveNet016().to(DEVICE); m.load_state_dict(state); m.eval()
        models_016.append(m)
    print(f"  Loaded {len(models_016)} models, saved σ={sigma_016:.3f}")

    # Build inputs same way as exp016_submit.py
    seqs, metas, last_vals = [], [], []
    for ci, kept, kept_vals, ti, tgt, lid in test_tasks:
        vals = kept_vals; n = len(vals)
        raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
        seqs.append(raw)
        metas.append([lid, min(n, 50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0])
        last_vals.append(float(raw[-1]))

    seqs_t = torch.from_numpy(np.stack(seqs)).to(DEVICE)
    meta_t = torch.from_numpy(np.array(metas, np.float32)).to(DEVICE)
    lid_t  = meta_t[:, 0].long()
    lv_t   = torch.tensor(last_vals, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        delta_preds = torch.stack([m(seqs_t, lid_t, meta_t) for m in models_016]).mean(0)
    preds_016 = (lv_t + delta_preds).clamp(0, 1)

    for sigma in [0.010, 0.011, 0.012, 0.013]:
        pmfs = truncnorm_pmf_batch(preds_016, torch.full_like(preds_016, sigma))
        med, mean, _ = compute_nll(pmfs, test_targets)
        tag = " ←saved" if abs(sigma - sigma_016) < 0.0005 else ""
        print(f"  σ={sigma:.3f}  NLL median={med:.4f}  mean={mean:.4f}{tag}")
        results[f"EXP-016 σ={sigma:.3f}"] = med

    pmfs_016_best = truncnorm_pmf_batch(preds_016, torch.full_like(preds_016, sigma_016))

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()
    pmfs_016_best = None

# ═══════════════════════════════════════════════════
# EXP-019: Power combo (3-ch, 96ch, 5-ens)
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("EXP-019: Power combo (3-ch, 96ch, 6-block, 5-ens)")
print("="*60)
try:
    META_DIM = 7

    class ResBlock019(nn.Module):
        def __init__(self, ch, k=5):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
                nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
        def forward(self, x): return torch.relu(self.net(x) + x)

    class CurveNet019(nn.Module):
        SIGMA_SAFE = 0.025
        def __init__(self, n_learners=12, emb_dim=16, ch=96):
            super().__init__()
            self.emb  = nn.Embedding(n_learners, emb_dim)
            self.stem = nn.Sequential(nn.Conv1d(3, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
            self.body = nn.Sequential(*[ResBlock019(ch) for _ in range(6)])
            self.pool = nn.AdaptiveAvgPool1d(8)
            head_in = ch * 8 + emb_dim + (META_DIM - 1)
            self.loc_head = nn.Sequential(
                nn.Linear(head_in, 256), nn.ReLU(), nn.Dropout(0.1),
                nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
                nn.Linear(128, 1))
            self.sig_head = nn.Sequential(
                nn.Linear(head_in, 128), nn.ReLU(),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1))
            self.sig_head[-1].bias.data.fill_(math.log(0.015))
        def forward(self, seq, lid, meta):
            x = self.stem(seq); x = self.body(x); x = self.pool(x).flatten(1)
            feat = torch.cat([x, self.emb(lid), meta[:, 1:]], 1)
            loc = self.loc_head(feat).squeeze(1)
            sig = torch.clamp(torch.exp(self.sig_head(feat).squeeze(1)), 0.003, 0.15)
            sig = 0.85 * sig + 0.15 * self.SIGMA_SAFE
            return loc, sig

    ckpt019 = torch.load("experiments/exp019_model.pt", map_location=DEVICE, weights_only=False)
    models_019 = []
    for state in ckpt019["states"]:
        m = CurveNet019().to(DEVICE); m.load_state_dict(state); m.eval()
        models_019.append(m)
    sigma_019 = ckpt019["sigma"]
    print(f"  Loaded {len(models_019)} models, saved σ={sigma_019:.3f}")

    # Build 3-channel inputs same way as exp019_submit.py
    seqs019, metas019, lv019 = [], [], []
    for ci, kept, kept_vals, ti, tgt, lid in test_tasks:
        vals = kept_vals; n = len(vals)
        raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
        diff_ch = np.concatenate([[0.0], np.diff(raw)]).astype(np.float32)
        first_v = max(float(raw[0]), 0.001)
        log_rel = np.log(np.maximum(raw, 0.001) / first_v).astype(np.float32)
        seqs019.append(np.stack([raw, diff_ch, log_rel], axis=0))

        last_val = float(raw[-1])
        k = min(5, len(raw) - 1)
        if k >= 2:
            lx = np.arange(k, dtype=np.float32)
            ly = np.log(np.maximum(raw[-k:], 0.001))
            mx, my = lx.mean(), ly.mean()
            slope = float(np.clip(np.sum((lx-mx)*(ly-my)) / (np.sum((lx-mx)**2) + 1e-8), -3.0, 0.0))
        else:
            slope = -0.3
        spread = float(np.std(raw[-min(10, len(raw)):])) if len(raw) > 1 else 0.01
        first_all = max(float(vals[0]), 0.001)
        rel_prog = float(min((first_all - last_val) / first_all, 1.0))
        metas019.append([lid, min(n, SEQ_LEN)/SEQ_LEN, float(ANCHORS_f[kept[-1]])/10000.0,
                         last_val, (slope+3.0)/3.0, min(spread*50, 1.0), rel_prog])
        lv019.append(last_val)

    seqs019_t = torch.from_numpy(np.stack(seqs019).astype(np.float32)).to(DEVICE)
    meta019_t = torch.from_numpy(np.array(metas019, np.float32)).to(DEVICE)
    lid019_t  = meta019_t[:, 0].long()
    lv019_t   = torch.tensor(lv019, dtype=torch.float32, device=DEVICE)

    with torch.no_grad():
        all_locs = [m(seqs019_t, lid019_t, meta019_t)[0] for m in models_019]
    preds_019 = (lv019_t + torch.stack(all_locs).mean(0)).clamp(0, 1)

    for sigma in [0.010, 0.011, 0.012, 0.013]:
        pmfs = truncnorm_pmf_batch(preds_019, torch.full_like(preds_019, sigma))
        med, mean, _ = compute_nll(pmfs, test_targets)
        tag = " ←saved" if abs(sigma - sigma_019) < 0.0005 else ""
        print(f"  σ={sigma:.3f}  NLL median={med:.4f}  mean={mean:.4f}{tag}")
        results[f"EXP-019 σ={sigma:.3f}"] = med

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()

# ═══════════════════════════════════════════════════
# EXP-022: Transformer
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("EXP-022: Transformer (d=128, 4 layers)")
print("="*60)
try:
    MAX_CTX = 50

    class LCTransformer022(nn.Module):
        def __init__(self, n_learners=12, d_model=128, n_head=4,
                     n_layers=4, dim_ff=256, n_bins=N_BINS, dropout=0.1):
            super().__init__()
            self.xy_enc = nn.Linear(2, d_model)
            self.lid_emb = nn.Embedding(n_learners, d_model)
            self.xt_enc = nn.Linear(1, d_model)
            self.query_sentinel = nn.Parameter(torch.zeros(d_model))
            enc_layer = nn.TransformerEncoderLayer(
                d_model=d_model, nhead=n_head, dim_feedforward=dim_ff,
                dropout=dropout, batch_first=True, norm_first=True)
            self.transformer = nn.TransformerEncoder(enc_layer, n_layers)
            self.head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, n_bins))
        def forward(self, lid, ctx_x, ctx_y, pad_mask, tgt_x):
            N, L = ctx_x.shape
            xy = torch.stack([ctx_x, ctx_y], dim=-1)
            ctx_tok = self.xy_enc(xy) + self.lid_emb(lid).unsqueeze(1)
            lid_feat = self.lid_emb(lid)
            tgt_tok = (self.xt_enc(tgt_x.unsqueeze(-1)) + self.query_sentinel + lid_feat).unsqueeze(1)
            tokens = torch.cat([ctx_tok, tgt_tok], dim=1)
            q_mask = torch.zeros(N, 1, dtype=torch.bool, device=lid.device)
            out = self.transformer(tokens, src_key_padding_mask=torch.cat([pad_mask, q_mask], dim=1))
            return self.head(out[:, -1])

    ckpt022 = torch.load("experiments/exp022_model.pt", map_location=DEVICE, weights_only=False)
    model022 = LCTransformer022().to(DEVICE)
    model022.load_state_dict(ckpt022["state"])
    model022.eval()

    all_pmfs_022 = []
    for ci, kept, kept_vals, ti, tgt, lid in test_tasks:
        ctx_n = min(len(kept), MAX_CTX)
        ctx_idx = kept[-ctx_n:]
        ctx_x = torch.from_numpy(LOG_ANCH_N[ctx_idx]).unsqueeze(0).to(DEVICE)
        ctx_y = torch.from_numpy(kept_vals[-ctx_n:]).unsqueeze(0).to(DEVICE)
        pad_mask = torch.zeros(1, ctx_n, dtype=torch.bool, device=DEVICE)
        tgt_x = torch.tensor([LOG_ANCH_N[ti]], device=DEVICE)
        lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
        with torch.no_grad():
            logits = model022(lid_t, ctx_x, ctx_y, pad_mask, tgt_x)
        all_pmfs_022.append(torch.softmax(logits.squeeze(), dim=-1))

    pmfs_022 = torch.stack(all_pmfs_022)
    med, mean, _ = compute_nll(pmfs_022, test_targets)
    print(f"  NLL median={med:.4f}  mean={mean:.4f}")
    results["EXP-022 Transformer"] = med

except Exception as e:
    print(f"  FAILED: {e}")
    import traceback; traceback.print_exc()
    pmfs_022 = None

# ═══════════════════════════════════════════════════
# EXP-023: CNN + Transformer blends
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("EXP-023: CNN + Transformer blends")
print("="*60)
try:
    if pmfs_016_best is not None and pmfs_022 is not None:
        for alpha_tfm in [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            log_ens = alpha_tfm * torch.log(pmfs_022 + 1e-10) + (1 - alpha_tfm) * torch.log(pmfs_016_best + 1e-10)
            ens_pmf = torch.softmax(log_ens, dim=-1)
            med, mean, _ = compute_nll(ens_pmf, test_targets)
            print(f"  TFM={alpha_tfm:.1f} CNN={1-alpha_tfm:.1f}  NLL median={med:.4f}  mean={mean:.4f}")
            results[f"Blend TFM={alpha_tfm:.1f}"] = med
    else:
        print("  SKIPPED (need both EXP-016 and EXP-022)")
except Exception as e:
    print(f"  FAILED: {e}")

# ═══════════════════════════════════════════════════
# Summary
# ═══════════════════════════════════════════════════
print("\n" + "="*60)
print("SUMMARY — local test NLL (lower = better)")
print("="*60)
for name, nll in sorted(results.items(), key=lambda x: x[1]):
    print(f"  {nll:.4f}  {name}")
print(f"\n  Current Kaggle best: EXP-016 = 3.837")
