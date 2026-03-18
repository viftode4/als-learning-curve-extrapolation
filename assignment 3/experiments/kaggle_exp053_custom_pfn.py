"""
KAGGLE NOTEBOOK: Custom PFN trained on LCDB curves.

Train a PFN transformer directly on LCDB learning curves for the +16 prediction task.
Then ensemble with CNN models (trained separately).

Run on Kaggle with GPU T4. Expected runtime: ~15-20 min.
"""
import sys, time, math, os
import numpy as np
import torch
import torch.nn as nn
import h5py
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)
t0 = time.time()

# ══════════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════════
N_BINS = 1000
ANCHORS = np.ceil(16 * 2 ** (np.arange(137) / 8)).astype(int)
ANCHORS_f = ANCHORS.astype(np.float32)
LOG_ANCHORS = np.log1p(ANCHORS_f)
LOG_ANCHORS_NORM = LOG_ANCHORS / LOG_ANCHORS[-1]
MAX_CONTEXT = 50
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

if os.path.exists("/kaggle/input"):
    DATA_DIR = "/kaggle/input/lcdb-learning-curves-data"
    TRAIN_PATH = os.path.join(DATA_DIR, "LCDB11_ER_train.hdf5")
    EVAL_PATH = os.path.join(DATA_DIR, "LCDB11_ER_eval.hdf5")
    OUTPUT_DIR = "/kaggle/working"
else:
    TRAIN_PATH = "LCDB11_ER_train.hdf5"
    EVAL_PATH = "LCDB11_ER_eval.hdf5"
    OUTPUT_DIR = "submissions"

print(f"Device: {DEVICE}")

# ══════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════
def load_hdf5(path):
    with h5py.File(path, "r") as f:
        return f["error rate"][:], f["learner"][:].flatten()

data, learner = load_hdf5(TRAIN_PATH)
print(f"Loaded {len(data)} training curves")

# Split: 85% train, 15% cal (for sigma tuning)
rng = np.random.default_rng(42)
train_idx, cal_idx = [], []
for lid in range(12):
    mask = np.where(learner == lid)[0]; perm = rng.permutation(mask)
    n = len(perm); nc = int(n * 0.15)
    cal_idx.extend(perm[:nc]); train_idx.extend(perm[nc:])
train_idx, cal_idx = np.array(train_idx), np.array(cal_idx)

# Prepare valid training curves
train_curves = []
for ci in train_idx:
    curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
    if len(valid) < 17:
        continue
    train_curves.append((ci, valid, curve[valid].astype(np.float32)))
print(f"  {len(train_curves)} valid training curves, {len(cal_idx)} cal curves")

# ══════════════════════════════════════════════════════════════════════════
# BAR DISTRIBUTION
# ══════════════════════════════════════════════════════════════════════════
class BarDistribution(nn.Module):
    def __init__(self, borders):
        super().__init__()
        self.register_buffer('borders', borders)
        self.num_bars = len(borders) - 1

    def forward(self, logits, y):
        target = torch.searchsorted(self.borders, y) - 1
        target = target.clamp(0, self.num_bars - 1)
        return nn.functional.cross_entropy(logits, target)

    def pmf(self, logits):
        return torch.softmax(logits, dim=-1)

borders = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)
criterion = BarDistribution(borders).to(DEVICE)

# ══════════════════════════════════════════════════════════════════════════
# PFN MODEL
# ══════════════════════════════════════════════════════════════════════════
class LCPFN(nn.Module):
    def __init__(self, d_model=256, nhead=4, nhid=512, nlayers=6):
        super().__init__()
        self.d_model = d_model
        self.context_embed = nn.Sequential(nn.Linear(2, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.query_embed = nn.Sequential(nn.Linear(1, d_model), nn.ReLU(), nn.Linear(d_model, d_model))
        self.learner_embed = nn.Embedding(12, d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=nhid,
            dropout=0.1, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=nlayers)
        self.decoder = nn.Linear(d_model, N_BINS)

    def forward(self, context_anchors, context_values, query_anchor, learner_id):
        B, S = context_anchors.shape
        ctx_input = torch.stack([context_anchors, context_values], dim=-1)
        ctx_emb = self.context_embed(ctx_input)
        q_emb = self.query_embed(query_anchor.unsqueeze(-1))
        lid_emb = self.learner_embed(learner_id).unsqueeze(1)
        ctx_emb = ctx_emb + lid_emb
        q_emb = q_emb + lid_emb
        seq = torch.cat([ctx_emb, q_emb], dim=1)
        output = self.encoder(seq)
        query_output = output[:, -1, :]
        return self.decoder(query_output)

# ══════════════════════════════════════════════════════════════════════════
# DATA SAMPLING
# ══════════════════════════════════════════════════════════════════════════
def sample_batch(batch_size, curves_list, brng):
    ctx_anchors = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    ctx_values = torch.zeros(batch_size, MAX_CONTEXT, device=DEVICE)
    query_anchors = torch.zeros(batch_size, 1, device=DEVICE)
    targets = torch.zeros(batch_size, device=DEVICE)
    lids = torch.zeros(batch_size, dtype=torch.long, device=DEVICE)

    indices = brng.integers(0, len(curves_list), size=batch_size)
    for b in range(batch_size):
        ci, valid, vals = curves_list[indices[b]]
        lid = int(learner[ci])
        max_keep = len(valid) - 16
        min_keep = min(10, max_keep)
        n_keep = brng.integers(min_keep, max_keep + 1)

        kept = valid[:n_keep]
        target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(data[ci, target_idx]):
            # Retry with a safe truncation
            n_keep = len(valid) - 16
            kept = valid[:n_keep]
            target_idx = kept[-1] + 16
            if target_idx >= 137 or np.isnan(data[ci, target_idx]):
                targets[b] = float(vals[-1])
                query_anchors[b, 0] = float(LOG_ANCHORS_NORM[min(kept[-1] + 16, 136)])
                n_ctx = min(n_keep, MAX_CONTEXT)
                ctx_anchors[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
                ctx_values[b, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
                lids[b] = lid
                continue

        target_val = data[ci, target_idx]
        n_ctx = min(n_keep, MAX_CONTEXT)
        ctx_anchors[b, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[kept[-n_ctx:]].copy())
        ctx_values[b, :n_ctx] = torch.from_numpy(vals[:n_keep][-n_ctx:].copy())
        query_anchors[b, 0] = float(LOG_ANCHORS_NORM[target_idx])
        targets[b] = float(target_val)
        lids[b] = lid

    return ctx_anchors, ctx_values, query_anchors, targets, lids

def build_eval_set(curve_indices):
    items = []
    for ci in curve_indices:
        curve = data[ci]; valid = np.where(~np.isnan(curve))[0]
        if len(valid) < 17: continue
        vals = curve[valid].astype(np.float32)
        n_keep = len(valid) - 16; kept = valid[:n_keep]
        target_idx = kept[-1] + 16
        if target_idx >= 137 or np.isnan(curve[target_idx]): continue
        n_ctx = min(n_keep, MAX_CONTEXT)
        items.append((LOG_ANCHORS_NORM[kept[-n_ctx:]].copy(),
                      vals[:n_keep][-n_ctx:].copy(),
                      float(LOG_ANCHORS_NORM[target_idx]),
                      float(curve[target_idx]), int(learner[ci])))
    B = len(items)
    ctx_a = np.zeros((B, MAX_CONTEXT), np.float32)
    ctx_v = np.zeros((B, MAX_CONTEXT), np.float32)
    q_a = np.zeros((B, 1), np.float32)
    tgt = np.zeros(B, np.float32)
    lid_a = np.zeros(B, np.int64)
    for i, (ca, cv, qa, tv, lid) in enumerate(items):
        n = len(ca)
        ctx_a[i, :n] = ca; ctx_v[i, :n] = cv
        q_a[i, 0] = qa; tgt[i] = tv; lid_a[i] = lid
    return (torch.from_numpy(ctx_a).to(DEVICE), torch.from_numpy(ctx_v).to(DEVICE),
            torch.from_numpy(q_a).to(DEVICE), torch.from_numpy(tgt).to(DEVICE),
            torch.from_numpy(lid_a).to(DEVICE))

print("Building cal set...")
cal_data = build_eval_set(cal_idx)
print(f"  Cal: {len(cal_data[0])}")

# ══════════════════════════════════════════════════════════════════════════
# NLL HELPER
# ══════════════════════════════════════════════════════════════════════════
BIN_EDGES_T = torch.linspace(0, 1, N_BINS + 1, device=DEVICE)

def compute_nll(pmfs, targets):
    bin_idx = (targets * N_BINS).long().clamp(0, N_BINS - 1)
    probs = pmfs[torch.arange(len(targets), device=DEVICE), bin_idx]
    nlls = -torch.log(probs)
    return nlls.median().item(), nlls.mean().item()

# ══════════════════════════════════════════════════════════════════════════
# TRAINING
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Training Custom LC-PFN")
print(f"{'='*60}")

model = LCPFN(d_model=256, nhead=4, nhid=512, nlayers=6).to(DEVICE)
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,}")

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)
batch_size = 512  # bigger on T4
n_steps = 5000
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=5e-4, total_steps=n_steps, pct_start=0.05
)
scaler = torch.amp.GradScaler()

train_rng = np.random.default_rng(42)
best_cal_nll = 999; best_state = None; no_imp = 0

for step in range(n_steps):
    model.train()
    ctx_a, ctx_v, q_a, targets, lids = sample_batch(batch_size, train_curves, train_rng)

    with torch.amp.autocast(device_type="cuda"):
        logits = model(ctx_a, ctx_v, q_a, lids)
        loss = criterion(logits, targets)

    optimizer.zero_grad(set_to_none=True)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    if (step + 1) % 200 == 0 or step == 0:
        model.eval()
        with torch.no_grad():
            c_ctx_a, c_ctx_v, c_q_a, c_tgt, c_lids = cal_data
            n_cal = len(c_tgt)
            all_pmfs = []
            for i in range(0, n_cal, 2048):
                j = min(i + 2048, n_cal)
                logits_e = model(c_ctx_a[i:j], c_ctx_v[i:j], c_q_a[i:j], c_lids[i:j])
                all_pmfs.append(criterion.pmf(logits_e))
            cal_pmfs = torch.cat(all_pmfs, dim=0)
            cal_nll, cal_mean = compute_nll(cal_pmfs, c_tgt)

        if cal_nll < best_cal_nll:
            best_cal_nll = cal_nll
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0; marker = " *"
        else:
            no_imp += 1; marker = ""

        elapsed = time.time() - t0
        print(f"  Step {step+1:5d}: loss={loss.item():.3f}  cal_NLL={cal_nll:.3f}  "
              f"cal_mean={cal_mean:.3f}  lr={scheduler.get_last_lr()[0]:.6f}  "
              f"[{elapsed:.0f}s]{marker}")

        if no_imp >= 15:
            print(f"  Early stopping at step {step+1}")
            break

# Load best
model.load_state_dict({k: v.to(DEVICE) for k, v in best_state.items()})
model.eval()
print(f"\n  Best cal NLL: {best_cal_nll:.3f}")

# ══════════════════════════════════════════════════════════════════════════
# GENERATE SUBMISSION (standalone PFN)
# ══════════════════════════════════════════════════════════════════════════
print(f"\n{'='*60}")
print("Generating PFN submission")
print(f"{'='*60}")

eval_data, eval_learner = load_hdf5(EVAL_PATH)
n_eval = len(eval_data)
sub_pmfs = np.zeros((n_eval, N_BINS), dtype=np.float32)

for i in range(n_eval):
    curve = eval_data[i]
    valid = np.where(~np.isnan(curve))[0]
    lid = int(eval_learner[i])

    if len(valid) < 1:
        sub_pmfs[i] = np.ones(N_BINS) / N_BINS
        continue

    vals = curve[valid].astype(np.float32)
    n = len(vals)
    target_idx = min(valid[-1] + 16, 136)

    n_ctx = min(n, MAX_CONTEXT)
    ctx_a = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_v = torch.zeros(1, MAX_CONTEXT, device=DEVICE)
    ctx_a[0, :n_ctx] = torch.from_numpy(LOG_ANCHORS_NORM[valid[-n_ctx:]].copy())
    ctx_v[0, :n_ctx] = torch.from_numpy(vals[-n_ctx:].copy())
    q_a = torch.tensor([[float(LOG_ANCHORS_NORM[target_idx])]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)

    with torch.no_grad():
        logits = model(ctx_a, ctx_v, q_a, lid_t)
        pmf = criterion.pmf(logits)[0].cpu().numpy()
    sub_pmfs[i] = pmf

os.makedirs(OUTPUT_DIR, exist_ok=True)
out_path = os.path.join(OUTPUT_DIR, "exp053_custom_pfn.csv")
df = pd.DataFrame(sub_pmfs, columns=[f"bin_{i}" for i in range(N_BINS)])
df.insert(0, "id", np.arange(n_eval))
df.to_csv(out_path, index=False)
print(f"Saved {out_path}")

# Save model weights
torch.save({"state": best_state, "cal_nll": best_cal_nll},
           os.path.join(OUTPUT_DIR, "exp053_custom_pfn.pt"))

print(f"\nTotal time: {time.time()-t0:.1f}s")
print(f"Generic LC-PFN standalone was: NLL=5.77")
print(f"Custom LC-PFN cal NLL: {best_cal_nll:.3f}")
print(f"\nSubmit {out_path} to Kaggle.")
