"""Quick submission: 016+038 (8 models), sigma=0.010."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

import numpy as np, torch, torch.nn as nn
from src.data import load_eval, get_observed, ANCHORS, N_BINS
from src.fast_knn import truncnorm_pmf_batch, DEVICE
from src.submit import make_submission

SEQ_LEN = 50; SIGMA = 0.010
ANCHORS_f = ANCHORS.astype(np.float32)

class ResBlock(nn.Module):
    def __init__(self, ch, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch),nn.ReLU(),nn.Conv1d(ch,ch,k,padding=k//2),nn.BatchNorm1d(ch))
    def forward(self, x): return torch.relu(self.net(x)+x)

class CurveNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb=nn.Embedding(12,16); self.stem=nn.Sequential(nn.Conv1d(1,64,5,padding=2),nn.BatchNorm1d(64),nn.ReLU())
        self.body=nn.Sequential(ResBlock(64),ResBlock(64),ResBlock(64),ResBlock(64)); self.pool=nn.AdaptiveAvgPool1d(8)
        self.head=nn.Sequential(nn.Linear(64*8+16+2,256),nn.ReLU(),nn.Dropout(0.1),nn.Linear(256,128),nn.ReLU(),nn.Dropout(0.05),nn.Linear(128,1))
    def forward(self,seq,lid,meta):
        x=self.stem(seq.unsqueeze(1));x=self.body(x);x=self.pool(x).flatten(1)
        return self.head(torch.cat([x,self.emb(lid),meta[:,1:]],1)).squeeze(1)

models = []
for path in ["experiments/exp016_ensemble.pt", "experiments/exp038_augmented.pt"]:
    ckpt = torch.load(path, map_location=DEVICE)
    for state in ckpt["states"]:
        m = CurveNet().to(DEVICE); m.load_state_dict(state); m.eval(); models.append(m)
print(f"Loaded {len(models)} models, sigma={SIGMA}")

eval_data, eval_learner = load_eval()
pmfs = np.zeros((len(eval_data), N_BINS), dtype=np.float32)
for i in range(len(eval_data)):
    curve = eval_data[i]; obs_idx, obs_vals = get_observed(curve); lid = int(eval_learner[i])
    if len(obs_idx) < 1: pmfs[i] = np.ones(N_BINS)/N_BINS; continue
    vals = obs_vals.astype(np.float32); n = len(vals)
    raw = vals[-SEQ_LEN:] if n >= SEQ_LEN else np.concatenate([np.full(SEQ_LEN-n, vals[0], np.float32), vals])
    seq = torch.from_numpy(raw).unsqueeze(0).to(DEVICE)
    meta = torch.tensor([[lid, min(n,50)/50.0, float(ANCHORS_f[obs_idx[-1]])/10000.0]], device=DEVICE)
    lid_t = torch.tensor([lid], dtype=torch.long, device=DEVICE)
    lv = torch.tensor([float(raw[-1])], device=DEVICE)
    with torch.no_grad(): delta = torch.stack([m(seq, lid_t, meta) for m in models]).mean(0)
    pmfs[i] = truncnorm_pmf_batch(lv+delta, torch.full_like(lv,SIGMA))[0].cpu().numpy()

out = Path(__file__).resolve().parent.parent / "submissions" / "exp041_016_038_8m_s010.csv"
out.parent.mkdir(parents=True, exist_ok=True)
make_submission(pmfs, out)
