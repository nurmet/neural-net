"""
══════════════════════════════════════════════════════════════════════
  Token-Predicting Neural Network  —  Python + PyTorch
  "What epsilon only dreams about"

  Usage:
    python neural_net.py                  # train from scratch
    python neural_net.py --epochs 500     # extra 500 epochs after curriculum
    python neural_net.py --infer-only     # skip training, use saved model
    python neural_net.py --reset          # delete checkpoint, start over
    python neural_net.py --plot           # show loss curve after training

  Checkpoints are saved to ./checkpoints/ automatically.
  Ctrl+C at any time saves progress and drops into interactive mode.
══════════════════════════════════════════════════════════════════════
"""

import sys
sys.stdout.reconfigure(encoding='utf-8')
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import math
import random
import numpy as np
from dataclasses import dataclass
from typing import List, Tuple, Optional
import time
import argparse
import signal
import os
import csv

torch.manual_seed(42)
random.seed(42)
np.random.seed(42)

# ── Paths ─────────────────────────────────────────────────────────────────────
CKPT_DIR  = "./checkpoints"
CKPT_FILE = os.path.join(CKPT_DIR, "model.pt")
LOG_FILE  = os.path.join(CKPT_DIR, "loss_log.csv")
os.makedirs(CKPT_DIR, exist_ok=True)

# ── Interrupt handling ────────────────────────────────────────────────────────
_interrupted = False
def _handle_sigint(sig, frame):
    global _interrupted
    print("\n\n  Ctrl+C caught - finishing current epoch then saving...")
    _interrupted = True
signal.signal(signal.SIGINT, _handle_sigint)

# ── Token alphabet ────────────────────────────────────────────────────────────
TOKENS     = list("0123456789") + ['.', '-', 'E']
TOK2ID     = {t: i for i, t in enumerate(TOKENS)}
ID2TOK     = {i: t for t, i in TOK2ID.items()}
NUM_TOKENS = len(TOKENS)

def encode_answer(ans: str) -> List[int]:
    return [TOK2ID[c] for c in ans if c in TOK2ID]

# ── Problem types ─────────────────────────────────────────────────────────────
PROBLEM_TYPES = [
    "div", "sqrt", "cbrt", "ln", "exp",
    "sin", "cos", "tan", "derivative",
    "limit", "log_base", "hypot", "compound",
]
NUM_PROBLEM_TYPES = len(PROBLEM_TYPES)
PROB2ID = {p: i for i, p in enumerate(PROBLEM_TYPES)}

# ── Formatting ────────────────────────────────────────────────────────────────
def fmt(value: float, decimals: int = 4) -> str:
    if not math.isfinite(value):
        return "0.0000"
    s = f"{value:.{decimals}f}"
    if '.' in s:
        s = s.rstrip('0')
        if s.endswith('.'): s += '0'
    return s

# ── Dataset ───────────────────────────────────────────────────────────────────
@dataclass
class Sample:
    problem_type: int
    params:       List[float]
    position:     int
    label:        int
    answer_str:   str

def make_sample(ptype, params_raw, params_norm, answer, decimals=4):
    ans_str = fmt(answer, decimals)
    tokens  = encode_answer(ans_str)
    p       = params_norm + [0.0] * (3 - len(params_norm))
    return [Sample(PROB2ID[ptype], p, pos, tok, ans_str)
            for pos, tok in enumerate(tokens)]

def rnd(lo, hi):    return random.uniform(lo, hi)
def rndint(lo, hi): return random.randint(lo, hi)

def gen_stage1_division(n):
    out = []
    for _ in range(n):
        b = rndint(1, 20); a = rndint(1, 100)
        out += make_sample("div", [a,b], [a/100, b/20], a/b)
    return out

def gen_stage2_roots(n):
    out = []
    for _ in range(n):
        a = rnd(0.1, 100.0)
        out += make_sample("sqrt", [a], [a/100], math.sqrt(a))
        out += make_sample("cbrt", [a], [a/100], a**(1/3))
    return out

def gen_stage3_logs_exp(n):
    out = []
    for _ in range(n):
        a = rnd(0.1, 50.0)
        out += make_sample("ln", [a], [a/50], math.log(a))
        b = rndint(2, 10); a2 = rnd(0.1, 100.0)
        out += make_sample("log_base", [a2,b], [a2/100, b/10], math.log(a2,b))
        a3 = rnd(0.0, 3.0)
        out += make_sample("exp", [a3], [a3/3], math.exp(a3))
    return out

def gen_stage4_trig(n):
    out = []
    for _ in range(n):
        a = rnd(0, 2*math.pi)
        out += make_sample("sin", [a], [a/(2*math.pi)], math.sin(a))
        out += make_sample("cos", [a], [a/(2*math.pi)], math.cos(a))
        a_t = rnd(-1.2, 1.2)
        out += make_sample("tan", [a_t], [(a_t+1.2)/2.4], math.tan(a_t))
        a2 = rnd(0.1, 10.0); b2 = rnd(0.1, 10.0)
        out += make_sample("hypot", [a2,b2], [a2/10, b2/10], math.hypot(a2,b2))
    return out

def gen_stage5_calculus(n):
    out = []
    for _ in range(n):
        b = rndint(1, 5); a = rnd(0.2, 4.0)
        out += make_sample("derivative", [a,b], [a/4, b/5], b*(a**(b-1)))
        b2 = rndint(1, 4); a2 = rnd(0.5, 3.0)
        out += make_sample("limit", [a2,b2], [a2/3, b2/4], b2*(a2**(b2-1)))
        a3 = rnd(0.5, math.pi)
        b3 = rnd(0.1, math.pi/2 - 0.1)
        c3 = rnd(0.5, 10.0)
        out += make_sample("compound", [a3,b3,c3],
                           [a3/math.pi, b3/(math.pi/2), c3/10],
                           math.sin(a3)/math.cos(b3) + math.log(c3))
    return out

# ── Network ───────────────────────────────────────────────────────────────────
class ResidualBlock(nn.Module):
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc   = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
    def forward(self, x):
        return x + self.drop(F.gelu(self.fc(self.norm(x))))

class TokenPredictor(nn.Module):
    PE_DIM = 16
    def __init__(self, hidden_dim=256, num_layers=4, dropout=0.1):
        super().__init__()
        input_dim = NUM_PROBLEM_TYPES + 3 + 2*self.PE_DIM
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.blocks     = nn.ModuleList([ResidualBlock(hidden_dim, dropout)
                                         for _ in range(num_layers)])
        self.norm_out   = nn.LayerNorm(hidden_dim)
        self.head       = nn.Linear(hidden_dim, NUM_TOKENS)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
                if m.bias is not None: nn.init.zeros_(m.bias)

    def sinusoidal_position(self, pos):
        pe = []
        for k in range(self.PE_DIM):
            freq = 1.0 / (10 ** (2*k/self.PE_DIM))
            pe += [math.sin(pos*freq), math.cos(pos*freq)]
        return torch.tensor(pe, dtype=torch.float32)

    def encode_input(self, problem_type, params, position):
        one_hot = torch.zeros(NUM_PROBLEM_TYPES)
        one_hot[problem_type] = 1.0
        return torch.cat([one_hot,
                          torch.tensor(params, dtype=torch.float32),
                          self.sinusoidal_position(position)])

    def forward(self, x):
        h = F.gelu(self.input_proj(x))
        for block in self.blocks: h = block(h)
        return self.head(self.norm_out(h))

# ── Loss ──────────────────────────────────────────────────────────────────────
def label_smoothed_ce(logits, target, smoothing=0.1):
    n           = logits.size(0)
    log_probs   = F.log_softmax(logits, dim=0)
    target_dist = torch.full((n,), smoothing/n)
    target_dist[target] += (1.0 - smoothing)
    return -(target_dist * log_probs).sum()

# ── Checkpoint helpers ────────────────────────────────────────────────────────
def save_checkpoint(net, optimizer, scheduler, stage, epoch, best_acc, log):
    torch.save({
        "model_state":     net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "stage":           stage,
        "epoch":           epoch,
        "best_acc":        best_acc,
        "log":             log,
    }, CKPT_FILE)

def load_checkpoint():
    if os.path.exists(CKPT_FILE):
        return torch.load(CKPT_FILE, weights_only=False)
    return None

# ── Training ──────────────────────────────────────────────────────────────────
def samples_to_tensors(samples, net):
    Xs = torch.stack([net.encode_input(s.problem_type, s.params, s.position)
                      for s in samples])
    Ys = torch.tensor([s.label for s in samples], dtype=torch.long)
    return Xs, Ys

def train_stage(net, samples, epochs, lr, label,
                stage_id=0, start_epoch=1, best_acc_init=0.0, log=None):
    """Returns (was_interrupted, best_acc, log)."""
    global _interrupted
    if log is None: log = []

    print(f"\n{'='*62}")
    print(f"  {label}")
    print(f"  samples={len(samples):,}  epochs={epochs}  lr={lr:.5f}")
    if start_epoch > 1:
        print(f"  Resuming from epoch {start_epoch}  (best so far: {best_acc_init:.1f}%)")
    print(f"{'='*62}")

    X, Y      = samples_to_tensors(samples, net)
    optimizer = AdamW(net.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr*0.05)

    # load optimizer and scheduler state if resuming
    ckpt = load_checkpoint()
    if ckpt and "optimizer_state" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state"])
        scheduler.load_state_dict(ckpt["scheduler_state"])

    best_acc = best_acc_init
    t0       = time.time()

    try:
        for ep in range(start_epoch, epochs+1):
            perm = torch.randperm(len(X))
            X, Y = X[perm], Y[perm]

            net.train()
            total_loss = 0.0; correct = 0
            for xi, yi in zip(X, Y):
                optimizer.zero_grad()
                loss = label_smoothed_ce(net(xi), yi.item())
                loss.backward()
                nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item()
                if net(xi).argmax().item() == yi.item(): correct += 1

            scheduler.step()
            acc      = 100.0 * correct / len(X)
            avg_loss = total_loss / len(X)
            cur_lr   = scheduler.get_last_lr()[0]
            if acc > best_acc: best_acc = acc

            log.append({"stage": stage_id, "epoch": ep,
                        "loss": avg_loss, "acc": acc, "lr": cur_lr})

            write_header = not os.path.exists(LOG_FILE)
            with open(LOG_FILE, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=["stage","epoch","loss","acc","lr"])
                if write_header: w.writeheader()
                w.writerow({"stage": stage_id, "epoch": ep,
                            "loss": f"{avg_loss:.6f}", "acc": f"{acc:.2f}",
                            "lr":   f"{cur_lr:.7f}"})

            if ep % max(1, epochs//10) == 0 or ep == epochs:
                print(f"  ep {ep:4d}/{epochs}  "
                      f"loss={avg_loss:.4f}  acc={acc:5.1f}%  "
                      f"lr={cur_lr:.6f}  [{time.time()-t0:.0f}s]")

            if ep % 2 == 0:
                save_checkpoint(net, optimizer, scheduler, stage_id, ep, best_acc, log)
                print(f"  Saved  (epoch {ep})")

    except KeyboardInterrupt:
        print(f"\n  Ctrl+C caught - saving checkpoint...")
        save_checkpoint(net, optimizer, scheduler, stage_id, ep, best_acc, log)
        print(f"  Saved  (stage={stage_id}, epoch={ep})")
        return True, best_acc, log

    save_checkpoint(net, optimizer, scheduler, stage_id + 1, 1, best_acc, log)
    print(f"\n  Stage done. Best accuracy: {best_acc:.1f}%")
    return False, best_acc, log

# ── Prediction ────────────────────────────────────────────────────────────────
@torch.no_grad()
def predict_with_confidence(net, ptype, params_norm, max_len=8):
    net.eval()
    result = []; confs = []
    p = params_norm + [0.0]*(3 - len(params_norm))
    for pos in range(max_len):
        logits = net(net.encode_input(PROB2ID[ptype], p, pos))
        probs  = F.softmax(logits, dim=0)
        tok_id = probs.argmax().item()
        tok    = ID2TOK[tok_id]
        confs.append(probs[tok_id].item())
        s = "".join(result)
        if tok == '.' and '.' in s: break
        result.append(tok)
        s = "".join(result)
        if pos >= 2 and '.' in s and len(s.split('.')[1]) >= 4: break
    return "".join(result), confs

# ── Tests ─────────────────────────────────────────────────────────────────────
def run_tests(net):
    print(f"\n{'='*62}")
    print("  TEST SUITE")
    print(f"{'='*62}")
    tests = [
        ("div",        [22/100, 7/20],           22/7,           "22 / 7"),
        ("sqrt",       [2/100],                  math.sqrt(2),   "sqrt(2)"),
        ("cbrt",       [8/100],                  8**(1/3),       "cbrt(8)"),
        ("ln",         [math.e/50],              1.0,            "ln(e)"),
        ("exp",        [1.0/3],                  math.exp(1),    "e^1"),
        ("sin",        [math.pi/6/(2*math.pi)],  0.5,            "sin(pi/6)"),
        ("cos",        [0.0],                    1.0,            "cos(0)"),
        ("tan",        [0.5/2.4],                math.tan(0.5),  "tan(0.5)"),
        ("hypot",      [3/10, 4/10],             5.0,            "hypot(3,4)"),
        ("log_base",   [100/100, 10/10],         2.0,            "log10(100)"),
        ("derivative", [2/4, 3/5],               3*(2**2),       "d/dx[x^3] at x=2"),
        ("limit",      [2/3, 2/4],               2*(2**(2-1)),   "lim (x^2-4)/(x-2)"),
    ]
    passed = 0
    for ptype, pnorm, exact, desc in tests:
        pred, confs = predict_with_confidence(net, ptype, pnorm)
        avg_conf = sum(confs)/len(confs) if confs else 0
        try:
            rel_err = abs(float(pred)-exact)/(abs(exact)+1e-9)*100
            ok = rel_err < 5.0
        except ValueError:
            ok = False; rel_err = 999.0
        if ok: passed += 1
        print(f"  {'OK' if ok else 'XX'} {desc:28s}  "
              f"exact={fmt(exact):10s}  pred={pred:10s}  "
              f"err={rel_err:6.2f}%  conf={avg_conf:.2f}")
    print(f"\n  Passed: {passed}/{len(tests)}")

# ── Plot ──────────────────────────────────────────────────────────────────────
def plot_loss_curve():
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("\n  matplotlib not installed. Run:  pip install matplotlib")
        return

    if not os.path.exists(LOG_FILE):
        print("\n  No loss log yet. Train first.")
        return

    stages_data = {}
    with open(LOG_FILE) as f:
        for row in csv.DictReader(f):
            s = int(row["stage"])
            stages_data.setdefault(s, {"loss":[], "acc":[]})
            stages_data[s]["loss"].append(float(row["loss"]))
            stages_data[s]["acc"].append(float(row["acc"]))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 7), sharex=False)
    fig.patch.set_facecolor('#0d0d18')
    for ax in (ax1, ax2):
        ax.set_facecolor('#11111e')
        ax.tick_params(colors='#aaaacc')
        ax.yaxis.label.set_color('#aaaacc')
        ax.xaxis.label.set_color('#aaaacc')
        for spine in ax.spines.values(): spine.set_edgecolor('#2a2a40')

    fig.suptitle("Training History", color='#e8e8f0', fontsize=13)

    colors = ["#7c6fff","#ffd166","#4fffb0","#ff6b6b","#a8d8ea","#f0a500"]
    labels = ["Stage 1: Division","Stage 2: Roots","Stage 3: Log/Exp",
              "Stage 4: Trig","Stage 5: Calculus","Extended"]

    x_offset = 0
    for i, (s, d) in enumerate(sorted(stages_data.items())):
        xs  = list(range(x_offset, x_offset + len(d["loss"])))
        c   = colors[i % len(colors)]
        lbl = labels[i] if i < len(labels) else f"Stage {s}"
        ax1.plot(xs, d["loss"], color=c, linewidth=1.8, label=lbl)
        ax2.plot(xs, d["acc"],  color=c, linewidth=1.8)
        if x_offset > 0:
            for ax in (ax1, ax2):
                ax.axvline(x=x_offset, color='#333355', linewidth=1, linestyle='--')
        x_offset += len(d["loss"])

    ax1.set_ylabel("Loss"); ax1.grid(alpha=0.15, color='#2a2a40')
    ax1.legend(fontsize=8, facecolor='#1a1a2e', labelcolor='#aaaacc', edgecolor='#2a2a40')
    ax2.set_ylabel("Token Accuracy (%)"); ax2.grid(alpha=0.15, color='#2a2a40')
    ax2.set_xlabel("Total epochs trained")
    ax2.axhline(y=90, color='#4fffb0', linewidth=0.8, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plot_path = os.path.join(CKPT_DIR, "loss_curve.png")
    plt.savefig(plot_path, dpi=150, facecolor=fig.get_facecolor())
    print(f"\n  Plot saved -> {plot_path}")
    plt.show()

# ── Interactive ───────────────────────────────────────────────────────────────
def interactive_mode(net):
    print(f"\n{'='*62}")
    print("  INTERACTIVE MODE  --  'quit' to exit, 'test' to re-run tests")
    print(f"{'='*62}")
    print("  div 22 7          ->  22/7")
    print("  sqrt 2            ->  sqrt(2)")
    print("  ln 2.718          ->  ln(2.718)")
    print("  sin 1.5707        ->  sin(pi/2)")
    print("  derivative 3 2    ->  d/dx[x^2] at x=3")
    print("  limit 3 2         ->  lim(x^2-9)/(x-3) as x->3")
    print("  compound 1 0.5 3  ->  sin(1)/cos(0.5)+ln(3)")

    norm_table = {
        "div":        lambda a,b=1,c=0: [a/100,b/20,0],
        "sqrt":       lambda a,b=0,c=0: [a/100],
        "cbrt":       lambda a,b=0,c=0: [a/100],
        "ln":         lambda a,b=0,c=0: [a/50],
        "exp":        lambda a,b=0,c=0: [a/3],
        "sin":        lambda a,b=0,c=0: [a/(2*math.pi)],
        "cos":        lambda a,b=0,c=0: [a/(2*math.pi)],
        "tan":        lambda a,b=0,c=0: [(a+1.2)/2.4],
        "hypot":      lambda a,b=0,c=0: [a/10,b/10],
        "log_base":   lambda a,b=0,c=0: [a/100,b/10],
        "derivative": lambda a,b=0,c=0: [a/4,b/5],
        "limit":      lambda a,b=0,c=0: [a/3,b/4],
        "compound":   lambda a,b=0,c=0: [a/math.pi,b/(math.pi/2),c/10],
    }
    exact_table = {
        "div":        lambda a,b=1,c=0: a/b,
        "sqrt":       lambda a,b=0,c=0: math.sqrt(abs(a)),
        "cbrt":       lambda a,b=0,c=0: a**(1/3),
        "ln":         lambda a,b=0,c=0: math.log(abs(a)) if a>0 else float('nan'),
        "exp":        lambda a,b=0,c=0: math.exp(a),
        "sin":        lambda a,b=0,c=0: math.sin(a),
        "cos":        lambda a,b=0,c=0: math.cos(a),
        "tan":        lambda a,b=0,c=0: math.tan(a),
        "hypot":      lambda a,b=0,c=0: math.hypot(a,b),
        "log_base":   lambda a,b=0,c=0: math.log(abs(a),b) if a>0 and b>0 else float('nan'),
        "derivative": lambda a,b=0,c=0: b*(a**(b-1)),
        "limit":      lambda a,b=0,c=0: b*(a**(b-1)),
        "compound":   lambda a,b=0,c=0: math.sin(a)/math.cos(b)+math.log(c) if c>0 else float('nan'),
    }

    while True:
        try:
            line = input("\n  > ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line: continue
        if line.lower() in ('quit','exit','q'): break
        if line.lower() == 'test': run_tests(net); continue

        parts = line.split()
        ptype = parts[0].lower()
        if ptype not in PROB2ID:
            print(f"  Unknown type. Options: {list(PROB2ID.keys())}")
            continue
        try:
            args = [float(x) for x in parts[1:]]
        except ValueError:
            print("  Invalid numbers."); continue

        pnorm       = norm_table[ptype](*args[:3])
        pred, confs = predict_with_confidence(net, ptype, pnorm)
        exact       = exact_table[ptype](*args[:3])

        print(f"\n  Problem   : {ptype}({', '.join(str(a) for a in args)})")
        print(f"  Predicted : {pred}")
        print(f"  Exact     : {fmt(exact)}")
        print(f"  Confidence: {[f'{c:.2f}' for c in confs]}")
        try:
            err = abs(float(pred)-exact)/(abs(exact)+1e-9)*100
            print(f"  Rel. error: {err:.2f}%")
        except Exception: pass

    print("\n  Goodbye! No epsilon was harmed.")

# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(description="Token-predicting neural net")
    parser.add_argument("--epochs",     type=int, default=0,
                        help="Extra epochs on full curriculum after the 5 stages.")
    parser.add_argument("--infer-only", action="store_true",
                        help="Load checkpoint and skip straight to interactive mode.")
    parser.add_argument("--reset",      action="store_true",
                        help="Delete checkpoint and train from scratch.")
    parser.add_argument("--plot",       action="store_true",
                        help="Show loss/accuracy curve after training.")
    args = parser.parse_args()

    print("=" * 62)
    print("  Token-Predicting Neural Net  -  Python + PyTorch")
    print("  What epsilon only dreams about")
    print("=" * 62)
    print()

    if args.reset:
        for f in [CKPT_FILE, LOG_FILE]:
            if os.path.exists(f): os.remove(f)
        print("  Checkpoint deleted - starting from scratch\n")

    net  = TokenPredictor(hidden_dim=256, num_layers=4, dropout=0.1)
    ckpt = load_checkpoint()

    resume_stage = 1; resume_epoch = 1; resume_acc = 0.0; log = []
    if ckpt:
        net.load_state_dict(ckpt["model_state"])
        resume_stage = ckpt["stage"]
        resume_epoch = ckpt["epoch"]
        resume_acc   = ckpt["best_acc"]
        log          = ckpt.get("log", [])
        print(f"  Loaded checkpoint - stage {resume_stage}, "
              f"epoch {resume_epoch}, best acc {resume_acc:.1f}%")
    else:
        print("  No checkpoint found - training from scratch")

    total_params = sum(p.numel() for p in net.parameters())
    print(f"  Network : {total_params:,} parameters")
    print(f"  Saves to: {os.path.abspath(CKPT_DIR)}\n")

    if args.infer_only:
        if not ckpt:
            print("  No checkpoint found! Train first:  python AI.py")
            sys.exit(1)
        run_tests(net)
        if args.plot: plot_loss_curve()
        interactive_mode(net)
        return

    print("  Building datasets...")
    s1 = gen_stage1_division(3000)
    s2 = gen_stage2_roots(2000)
    s3 = gen_stage3_logs_exp(2000)
    s4 = gen_stage4_trig(2000)
    s5 = gen_stage5_calculus(2000)

    schedule = [
        (1, s1,              30, 3e-3, "Stage 1 - Division"),
        (2, s1+s2,           30, 2e-3, "Stage 2 - Roots  + replay"),
        (3, s1+s2+s3,        40, 1e-3, "Stage 3 - Log / Exp  + replay"),
        (4, s1+s2+s3+s4,     40, 8e-4, "Stage 4 - Trig  + replay"),
        (5, s1+s2+s3+s4+s5,  50, 5e-4, "Stage 5 - Derivatives & Limits  (full)"),
    ]

    for (stage_id, data, epochs, lr, label) in schedule:
        if stage_id < resume_stage:
            print(f"  Skipping stage {stage_id} (checkpoint says done)")
            continue

        start_ep  = resume_epoch if stage_id == resume_stage else 1
        start_acc = resume_acc   if stage_id == resume_stage else 0.0

        interrupted, best_acc, log = train_stage(
            net, data, epochs, lr, label,
            stage_id=stage_id, start_epoch=start_ep,
            best_acc_init=start_acc, log=log,
        )
        resume_acc   = best_acc
        resume_epoch = 1

        if interrupted:
            print("  Training paused. Dropping into interactive mode.\n")
            run_tests(net)
            if args.plot: plot_loss_curve()
            interactive_mode(net)
            return

    if args.epochs > 0:
        print(f"\n  Extra training: {args.epochs} epochs on full curriculum")
        interrupted, _, log = train_stage(
            net, s1+s2+s3+s4+s5,
            epochs=args.epochs, lr=2e-4,
            label=f"Extended - {args.epochs} extra epochs",
            stage_id=6, start_epoch=1, log=log,
        )
        if interrupted:
            run_tests(net)
            if args.plot: plot_loss_curve()
            interactive_mode(net)
            return

    run_tests(net)
    if args.plot: plot_loss_curve()
    interactive_mode(net)


if __name__ == "__main__":
    main()