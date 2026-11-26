"""Measure params, FLOPS, latency, and memory for a DAP-PCF config."""
import sys, time, argparse, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.config import load_config
from data.vocabulary import Vocabulary
from models.dap_pcf import build_model_from_config

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
p.add_argument("--vocab", required=True)
p.add_argument("--batch", type=int, default=8)
p.add_argument("--t-app", type=int, default=16)
p.add_argument("--t-mot", type=int, default=10)
p.add_argument("--seq-len", type=int, default=30)
p.add_argument("--iters", type=int, default=20)
args = p.parse_args()

cfg = load_config(args.config)
vocab = Vocabulary.load(args.vocab)
m = build_model_from_config(cfg, vocab.size).cuda()
crit = torch.nn.CrossEntropyLoss()

total = sum(p.numel() for p in m.parameters())
trainable = sum(p.numel() for p in m.parameters() if p.requires_grad)
print(f"=== {Path(args.config).stem} ===")
print(f"Total params:     {total/1e6:.2f}M")
print(f"Trainable params: {trainable/1e6:.2f}M")
for name, c in m.count_parameters().items():
    print(f"  {name:<18} {c['trainable']/1e6:>8.2f}M")

B = args.batch
app = torch.randn(B, args.t_app, cfg.features.clip_dim).cuda()
mot = torch.randn(B, args.t_mot, cfg.features.vidswin_dim).cuda()
am = torch.ones(B, args.t_app, dtype=torch.bool).cuda()
mm = torch.ones(B, args.t_mot, dtype=torch.bool).cuda()
cap = torch.randint(0, vocab.size, (B, args.seq_len)).cuda()

try:
    from fvcore.nn import FlopCountAnalysis
    f = FlopCountAnalysis(lambda a,mo,x,y,z: m(a,mo,x,y,z), (app,mot,am,mm,cap))
    print(f"Forward FLOPS:    {f.total()/1e9:.2f} GFLOPs")
    print(f"Train step FLOPS: {3*f.total()/1e9:.2f} GFLOPs")
except ImportError:
    print("FLOPS: install fvcore (pip install fvcore)")

for _ in range(5):
    logits = m(app, mot, cap[:, :-1], am, mm)
    loss = crit(logits.reshape(-1, logits.size(-1)), cap[:, 1:].reshape(-1))
    loss.backward()
torch.cuda.synchronize()

t0 = time.time()
for _ in range(args.iters):
    with torch.no_grad():
        m(app, mot, cap[:, :-1], am, mm)
torch.cuda.synchronize()
fwd = (time.time()-t0)/args.iters*1000

torch.cuda.reset_peak_memory_stats()
t0 = time.time()
for _ in range(args.iters):
    logits = m(app, mot, cap[:, :-1], am, mm)
    loss = crit(logits.reshape(-1, logits.size(-1)), cap[:, 1:].reshape(-1))
    loss.backward()
torch.cuda.synchronize()
train = (time.time()-t0)/args.iters*1000

peak = torch.cuda.max_memory_allocated()/1024**2
print(f"Forward:          {fwd:.2f} ms  (batch={B})")
print(f"Train step:       {train:.2f} ms  ({train/B:.2f} ms/sample)")
print(f"Throughput:       {1000*B/train:.1f} samples/s")
print(f"Peak memory:      {peak:.1f} MB")
