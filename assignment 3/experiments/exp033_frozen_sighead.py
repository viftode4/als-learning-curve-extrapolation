"""EXP-033: Frozen loc_head + trained sig_head.

Load EXP-016 CNN, freeze everything, add a sigma head trained with NLL.
This gives per-sample sigma WITHOUT corrupting point predictions.
"""
import sys, time, math
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from src.data import load_train, load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, compute_nll, DEVICE
from src.submit import make_submission

t0 = time.time()
SEQ_LEN   = 50
ANCHORS_f = ANCHORS.astype(np.float32)
SIGMA_MIN = 0.003
SIGMA_MAX = 0.050

# ── EXP-016 architecture + sigma head ──
class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch), nn.ReLU(),
            nn.Conv1d(ch, ch, k, padding=k//2), nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x) + x)

class CurveNetSigma(nn.Module):
    def __init__(self, n_learners=12, emb_dim=16, ch=64):
        super().__init__()
        self.emb  = nn.Embedding(n_learners, emb_dim)
        self.stem = nn.Sequential(nn.Conv1d(1, ch, 5, padding=2), nn.BatchNorm1d(ch), nn.ReLU())
        self.body = nn.Sequential(ResBlock(ch), ResBlock(ch), ResBlock(ch), ResBlock(ch))
        self.pool = nn.AdaptiveAvgPool1d(8)
        # Original delta head (will be frozen)
        self.head = nn.Sequential(
            nn.Linear(ch*8 + emb_dim + 2, 256), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(0.05),
            nn.Linear(128, 1))
        # NEW: sigma head (will be trained)
        feat_dim = ch * 8 + emb_dim + 2
        self.sig_head = nn.Sequential(
            nn.Linear(feat_dim, 64), nn.ReLU(),
            nn.Linear(64, 1))
        # Initialize to predict ~0.011 (current best global sigma)
        self.sig_head[-1].bias.data.fill_(math.log(0.011))

    def forward(self, seq, lid, meta):
        x = self.stem(seq.unsqueeze(1)); x = self.body(x); x = self.pool(x).flatten(1)
        feat = torch.cat([x, self.emb(lid), meta[:,1:]], 1)
        delta = self.head(feat).squeeze(1)
        log_sigma = self.sig_head(feat).squeeze(1)
        sigma = log_sigma.exp().clamp(SIGMA_MIN, SIGMA_MAX)
        return delta, sigma

# ── Data ──
data, learner = load_train()
rng = np.random.default_rng(42)
train_idx, cal_idx, test_idx = [], [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]
    perm = rng.permutation(mask)
    n = len(perm); nt = int(n * 0.15)
    test_idx.extend(perm[:nt]); cal_idx.extend(perm[nt:2*nt]); train_idx.extend(perm[2*nt:])
train_idx, cal_idx, test_idx = map(np.array, [train_idx, cal_idx, test_idx])


class SigmaDataset(Dataset):
    """Simple dataset: one sample per curve (no multi-truncate)."""
    def __init__(self, indices):
        self.examples = []
        for i in indices:
            curve = data[i]; valid = np.where(~np.isnan(curve))[0]
            if len(valid) < 17: continue
            kept = valid[:-16]; ti = kept[-1] + 16
            if ti >= 137 or np.isnan(curve[ti]): continue
            kv = curve[kept].astype(np.float32)
            n = len(kv)
            raw = kv[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, kv[0], np.float32), kv])
            lid = int(learner[i])
            meta = np.array([lid, min(n,50)/50.0, float(ANCHORS_f[kept[-1]])/10000.0], dtype=np.float32)
            last_val = float(raw[-1])
            target = float(curve[ti])
            self.examples.append((raw, lid, meta, last_val, target))
    def __len__(self): return len(self.examples)
    def __getitem__(self, idx):
        raw, lid, meta, lv, tgt = self.examples[idx]
        return torch.from_numpy(raw), lid, torch.from_numpy(meta), lv, tgt

print("Building datasets...")
# Use train split for sigma training (but predictions are frozen)
sig_train_ds = SigmaDataset(train_idx)
cal_ds = SigmaDataset(cal_idx)
test_ds = SigmaDataset(test_idx)
print(f"  SigTrain={len(sig_train_ds)}, Cal={len(cal_ds)}, Test={len(test_ds)}")

sig_train_dl = DataLoader(sig_train_ds, batch_size=512, shuffle=True, num_workers=0)
cal_dl = DataLoader(cal_ds, batch_size=1024, shuffle=False, num_workers=0)
test_dl = DataLoader(test_ds, batch_size=1024, shuffle=False, num_workers=0)


def eval_nll(model, dl):
    model.eval()
    all_pmfs, all_tgt = [], []
    with torch.no_grad():
        for seq, lid, meta, lv, tgt in dl:
            seq, meta = seq.to(DEVICE), meta.to(DEVICE)
            lid_t = meta[:,0].long()
            lv_t = torch.tensor(lv, dtype=torch.float32, device=DEVICE)
            tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
            delta, sigma = model(seq, lid_t, meta)
            mu = (lv_t + delta).clamp(0, 1)
            pmfs = truncnorm_pmf_batch(mu, sigma)
            all_pmfs.append(pmfs)
            all_tgt.append(tgt_t)
    pmfs = torch.cat(all_pmfs)
    tgts = torch.cat(all_tgt)
    med, mean, _ = compute_nll(pmfs, tgts)
    return med, mean


# ── Load and freeze ──
print("\nLoading EXP-016 models and training sigma heads...")
ckpt = torch.load("experiments/exp016_ensemble.pt", map_location=DEVICE, weights_only=False)
results = []

for seed_i, state in enumerate(ckpt["states"]):
    print(f"\nModel {seed_i+1}/{len(ckpt['states'])}:")
    model = CurveNetSigma().to(DEVICE)

    # Load pretrained weights (skip sig_head)
    model_dict = model.state_dict()
    pretrained = {k: v for k, v in state.items() if k in model_dict}
    model_dict.update(pretrained)
    model.load_state_dict(model_dict)

    # FREEZE everything except sig_head
    for name, param in model.named_parameters():
        if 'sig_head' not in name:
            param.requires_grad = False

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Trainable params (sig_head only): {trainable}")

    # NLL loss on sigma
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=20)

    best_nll = 999; best_st = None; no_imp = 0
    for epoch in range(20):
        model.train()
        total_loss = 0; n_batch = 0
        for seq, lid, meta, lv, tgt in sig_train_dl:
            seq, meta = seq.to(DEVICE), meta.to(DEVICE)
            lid_t = meta[:,0].long()
            lv_t = torch.tensor(lv, dtype=torch.float32, device=DEVICE)
            tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
            delta, sigma = model(seq, lid_t, meta)
            mu = (lv_t + delta).clamp(0, 1)
            pmfs = truncnorm_pmf_batch(mu, sigma)
            # NLL loss
            bin_idx = (tgt_t * (N_BINS - 1)).long().clamp(0, N_BINS - 1)
            probs = pmfs[torch.arange(len(bin_idx), device=DEVICE), bin_idx]
            loss = -torch.log(probs + 1e-12).mean()
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total_loss += loss.item(); n_batch += 1
        sch.step()

        cal_med, cal_mean = eval_nll(model, cal_dl)
        marker = ""
        if cal_med < best_nll:
            best_nll = cal_med
            best_st = {k: v.clone() for k, v in model.state_dict().items()}
            no_imp = 0; marker = " *"
        else:
            no_imp += 1
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"    ep {epoch+1:3d}: loss={total_loss/n_batch:.4f}  "
                  f"cal_NLL={cal_med:.4f}/{cal_mean:.4f}{marker}")
        if no_imp >= 8:
            print("    Early stop"); break

    model.load_state_dict(best_st)
    test_med, test_mean = eval_nll(model, test_dl)
    print(f"  Best cal_NLL={best_nll:.4f}  test_NLL={test_med:.4f}")
    results.append((model, test_med))

# ── Ensemble evaluation ──
print("\n=== Ensemble with learned sigma ===")
all_pmfs, all_tgt = [], []
for model, _ in results: model.eval()
with torch.no_grad():
    for seq, lid, meta, lv, tgt in test_dl:
        seq, meta = seq.to(DEVICE), meta.to(DEVICE)
        lid_t = meta[:,0].long()
        lv_t = torch.tensor(lv, dtype=torch.float32, device=DEVICE)
        tgt_t = torch.tensor(tgt, dtype=torch.float32, device=DEVICE)
        # Average PMFs from all models
        pmf_sum = None
        for model, _ in results:
            delta, sigma = model(seq, lid_t, meta)
            mu = (lv_t + delta).clamp(0, 1)
            pmfs = truncnorm_pmf_batch(mu, sigma)
            if pmf_sum is None: pmf_sum = pmfs
            else: pmf_sum = pmf_sum + pmfs
        pmf_avg = pmf_sum / len(results)
        pmf_avg = pmf_avg / pmf_avg.sum(dim=1, keepdim=True)
        all_pmfs.append(pmf_avg)
        all_tgt.append(tgt_t)

all_pmfs = torch.cat(all_pmfs)
all_tgt = torch.cat(all_tgt)
ens_med, ens_mean, _ = compute_nll(all_pmfs, all_tgt)
print(f"  Ensemble test NLL: med={ens_med:.4f}  mean={ens_mean:.4f}")
print(f"  Global σ baseline: med=3.8139")

# ── Check sigma distribution ──
print("\n  Sigma statistics (ensemble avg):")
with torch.no_grad():
    all_sigmas = []
    for seq, lid, meta, lv, tgt in test_dl:
        seq, meta = seq.to(DEVICE), meta.to(DEVICE)
        lid_t = meta[:,0].long()
        sigs = []
        for model, _ in results:
            _, sigma = model(seq, lid_t, meta)
            sigs.append(sigma)
        avg_sig = torch.stack(sigs).mean(0)
        all_sigmas.append(avg_sig)
    all_sigmas = torch.cat(all_sigmas)
    print(f"  mean={all_sigmas.mean():.4f}  std={all_sigmas.std():.4f}  "
          f"min={all_sigmas.min():.4f}  max={all_sigmas.max():.4f}")

# ── Generate submission ──
print("\nGenerating submission...")
eval_data, eval_learner = load_eval()
eval_seqs, eval_metas, eval_lvs = [], [], []
for i, curve in enumerate(eval_data):
    obs_idx, obs_vals = get_observed(curve)
    lid = int(eval_learner[i]); vals = obs_vals.astype(np.float32); n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    eval_seqs.append(raw)
    eval_metas.append([lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0])
    eval_lvs.append(float(raw[-1]))

eval_seqs_t = torch.from_numpy(np.stack(eval_seqs)).to(DEVICE)
eval_meta_t = torch.from_numpy(np.array(eval_metas, np.float32)).to(DEVICE)
eval_lid_t = eval_meta_t[:,0].long()
eval_lv_t = torch.tensor(eval_lvs, dtype=torch.float32, device=DEVICE)

with torch.no_grad():
    pmf_sum = None
    for model, _ in results:
        delta, sigma = model(eval_seqs_t, eval_lid_t, eval_meta_t)
        mu = (eval_lv_t + delta).clamp(0, 1)
        pmfs = truncnorm_pmf_batch(mu, sigma)
        if pmf_sum is None: pmf_sum = pmfs
        else: pmf_sum = pmf_sum + pmfs
    pmf_avg = pmf_sum / len(results)
    pmf_avg = pmf_avg / pmf_avg.sum(dim=1, keepdim=True)

make_submission(pmf_avg.cpu().numpy(), "submissions/exp033_frozen_sighead.csv")
print(f"\nTotal time: {time.time()-t0:.0f}s")
