"""Contrastive (SimCLR) 1D convolutional encoder for Swift/BAT light curves.
Decisions D9 (augmentations) and D10 (encoder).

No labels are used. Anchors are not read by this script.

Outputs (data/processed/encoder/, not in git):
  encoder_seed<S>.pt          model weights and config
  embeddings_seed<S>.npz      representation h (64-d) for every training burst, with GRB names
  trainlog_seed<S>.csv        loss per epoch

  ckpt_seed<S>.pt             checkpoint every 10 epochs (for --resume after a crash)

Usage: .venv/bin/python src/encoder.py --seed 0 [--epochs 150] [--device mps] [--resume]
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

# Engineering, not science (does not change h; see collate): padded lengths in training are
# rounded up to a multiple of PAD_MULTIPLE bins so the Apple GPU (MPS) compiles a few dozen graph
# shapes instead of one per batch. Without it, memory grew to 55 GB by epoch 110 (2026-12-06).
PAD_MULTIPLE = 512
CKPT_EVERY = 10  # epochs between checkpoints (resume with --resume)

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
OUT = PROC / "encoder"

CONFIG = {  # D9, D10; fixed before training
    "max_shift_bins": 31, "a_min": 0.25, "a_max": 1.0,
    "channels": [32, 64, 64, 128], "blocks_per_stage": 2, "dilations": [1, 2, 4, 8],
    "downsample": 4, "rep_dim": 64, "proj_dims": [64, 32],
    "temperature": 0.1, "lr": 1e-3, "weight_decay": 1e-4, "batch_size": 128, "epochs": 150,
}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def load_training_set():
    """D8 training set: unflagged bursts (D7). Returns names, raw counts, errors, norms."""
    meta = pd.read_csv(PROC / "bat_t100_meta.csv", dtype={"grb": str, "obsid": str})
    z = np.load(PROC / "bat_t100.npz")
    flags = [c for c in meta.columns if c.startswith("flag_")]
    keep = np.flatnonzero(~meta[flags].any(axis=1).to_numpy())
    off = z["offsets"]
    C, E = z["counts"], z["errors"]  # read once: each z[...] access decompresses the whole array
    counts = [C[off[i]:off[i + 1]].astype(np.float32) for i in keep]
    errors = [E[off[i]:off[i + 1]].astype(np.float32) for i in keep]
    norms = np.array([float(meta.norm_counts.iloc[i]) for i in keep], np.float32)
    return meta.grb.iloc[keep].to_numpy(), counts, errors, norms


def augment(y, sigma, norm, rng, cfg=CONFIG):
    """One view (D9). y, sigma: [T, 4] counts and 1-sigma errors; norm: total counts (D4)."""
    a = float(np.exp(rng.uniform(np.log(cfg["a_min"]), np.log(cfg["a_max"]))))
    e1 = rng.standard_normal(y.shape).astype(np.float32) * sigma
    e2 = rng.standard_normal(y.shape).astype(np.float32) * sigma * np.sqrt(max(1 - a * a, 0.0))
    view = (a * (y + e1) + e2) / (a * norm)
    k = int(rng.integers(0, cfg["max_shift_bins"] + 1))
    if k:
        view = np.concatenate([np.zeros((k, 4), np.float32), view])
    return view


def collate(seqs, pad_multiple=1):
    """List of [T_i, 4] -> padded tensor [B, 4, T] and mask [B, T], T = T_max rounded up to a
    multiple of pad_multiple. Extra padding does not change the output (masked model)."""
    T = -(-max(len(s) for s in seqs) // pad_multiple) * pad_multiple
    x = np.zeros((len(seqs), 4, T), np.float32)
    m = np.zeros((len(seqs), T), np.float32)
    for i, s in enumerate(seqs):
        x[i, :, : len(s)] = s.T
        m[i, : len(s)] = 1.0
    return torch.from_numpy(x), torch.from_numpy(m)


class ChannelNorm(nn.Module):
    """Layer norm over channels at each time step. Unlike GroupNorm/BatchNorm it uses no
    statistics along time, so zero padding cannot change a burst's representation."""

    def __init__(self, ch):
        super().__init__()
        self.ln = nn.LayerNorm(ch)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class ResBlock(nn.Module):
    def __init__(self, ch, dilation):
        super().__init__()
        self.conv1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation)
        self.norm1 = ChannelNorm(ch)
        self.norm2 = ChannelNorm(ch)

    def forward(self, x, m):
        h = F.gelu(self.norm1(self.conv1(x * m)))
        h = self.norm2(self.conv2(h * m))
        return F.gelu(x + h) * m


class Encoder(nn.Module):
    def __init__(self, cfg=CONFIG):
        super().__init__()
        ch = cfg["channels"]
        self.stem = nn.Conv1d(4, ch[0], 7, padding=3)
        self.stages = nn.ModuleList()
        self.transitions = nn.ModuleList()
        for i, c in enumerate(ch):
            self.stages.append(nn.ModuleList(
                [ResBlock(c, cfg["dilations"][j % len(cfg["dilations"])])
                 for j in range(cfg["blocks_per_stage"] * 2)]))
            if i + 1 < len(ch):
                self.transitions.append(nn.Conv1d(c, ch[i + 1], 1))
        self.ds = cfg["downsample"]
        self.head = nn.Linear(2 * ch[-1], cfg["rep_dim"])

    def forward(self, x, m):
        m = m.unsqueeze(1)
        h = F.gelu(self.stem(x)) * m
        for i, blocks in enumerate(self.stages):
            for b in blocks:
                h = b(h, m)
            if i < len(self.transitions):
                h = h.masked_fill(m == 0, -1e4)  # padding must never win the max
                h = F.max_pool1d(h, self.ds, ceil_mode=True)
                m = F.max_pool1d(m, self.ds, ceil_mode=True)
                h = F.gelu(self.transitions[i](h)) * m
        msum = m.sum(-1).clamp(min=1.0)
        mean = (h * m).sum(-1) / msum
        mx = (h + (m - 1) * 1e4).amax(-1)
        return self.head(torch.cat([mean, mx], 1))


class Projection(nn.Module):
    def __init__(self, cfg=CONFIG):
        super().__init__()
        d0, (d1, d2) = cfg["rep_dim"], cfg["proj_dims"]
        self.net = nn.Sequential(nn.Linear(d0, d1), nn.ReLU(), nn.Linear(d1, d2))

    def forward(self, h):
        return self.net(h)


def encode_grouped(enc, seqs, group=32, device="cpu"):
    """Encode a list of [T_i, 4] arrays. Sequences are sorted by length and padded only within
    groups, which saves computation. Because padding does not change the output (masked model,
    checked in tests), the result equals encoding the whole batch padded together."""
    order = np.argsort([len(q) for q in seqs])
    out = [None] * len(seqs)
    for g in range(0, len(seqs), group):
        idx = order[g:g + group]
        x, m = collate([seqs[i] for i in idx], pad_multiple=PAD_MULTIPLE)
        h = enc(x.to(device), m.to(device))
        for k, i in enumerate(idx):
            out[i] = h[k]
    return torch.stack(out)


def nt_xent(z1, z2, tau):
    """NT-Xent loss (Chen et al. 2020, Table 2) with l2-normalized vectors."""
    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    n = z1.shape[0]
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


@torch.no_grad()
def embed(enc, counts, norms):
    """Representation h for unaugmented, normalized light curves (no shift, no noise).
    Each burst is encoded alone in float64, so h does not depend on batch composition
    (float32 batching changes h by up to about 3e-3; float64 by about 1e-14)."""
    enc = enc.cpu().double().eval()  # float64 is not supported on MPS
    out = []
    for c, n in zip(counts, norms):
        x, m = collate([c / n])
        out.append(enc(x.double(), m.double()).numpy()[0])
    enc.float()
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=CONFIG["epochs"])
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--resume", action="store_true",
                    help="continue from data/processed/encoder/ckpt_seed<S>.pt")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu",
                    help="mps = Apple GPU via Metal (not bit-reproducible across runs)")
    args = ap.parse_args()
    cfg = dict(CONFIG, epochs=args.epochs)
    torch.set_num_threads(args.threads)
    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    names, counts, errors, norms = load_training_set()
    n = len(names)
    dev = torch.device(args.device)
    enc, proj = Encoder(cfg).to(dev), Projection(cfg).to(dev)
    params = list(enc.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    print(f"seed {args.seed}: {n} bursts, {sum(p.numel() for p in params)} parameters, "
          f"{cfg['epochs']} epochs, device {args.device}")

    OUT.mkdir(parents=True, exist_ok=True)
    ckpt = OUT / f"ckpt_seed{args.seed}.pt"
    log, start = [], 0
    if args.resume and ckpt.exists():
        st = torch.load(ckpt, weights_only=False)
        assert st["config"] == cfg and st["seed"] == args.seed, "checkpoint from another run"
        enc.load_state_dict(st["encoder"]); proj.load_state_dict(st["projection"])
        opt.load_state_dict(st["optimizer"]); rng.bit_generator.state = st["rng"]
        torch.set_rng_state(st["torch_rng"])
        log, start = st["log"], st["epoch"] + 1
        print(f"resumed from {ckpt.name} after epoch {st['epoch']}", flush=True)
    for epoch in range(start, cfg["epochs"]):
        enc.train(); proj.train()
        order = rng.permutation(n)
        losses, t0 = [], time.time()
        for b in range(0, n, cfg["batch_size"]):
            idx = order[b:b + cfg["batch_size"]]
            if len(idx) < 2:
                continue
            v1 = [augment(counts[i], errors[i], norms[i], rng, cfg) for i in idx]
            v2 = [augment(counts[i], errors[i], norms[i], rng, cfg) for i in idx]
            z = proj(encode_grouped(enc, v1 + v2, device=dev))
            loss = nt_xent(z[: len(idx)], z[len(idx):], cfg["temperature"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            losses.append(loss.item())
        log.append({"epoch": epoch, "loss": float(np.mean(losses)), "seconds": time.time() - t0})
        if epoch % 10 == 0 or epoch == cfg["epochs"] - 1:
            print(f"  epoch {epoch:3d} loss {log[-1]['loss']:.4f} ({log[-1]['seconds']:.0f} s)",
                  flush=True)
        if dev.type == "mps":
            torch.mps.empty_cache()
        if (epoch + 1) % CKPT_EVERY == 0 and epoch < cfg["epochs"] - 1:
            torch.save({"encoder": enc.state_dict(), "projection": proj.state_dict(),
                        "optimizer": opt.state_dict(), "rng": rng.bit_generator.state,
                        "torch_rng": torch.get_rng_state(), "log": log, "epoch": epoch,
                        "config": cfg, "seed": args.seed}, ckpt)

    H = embed(enc, counts, norms)
    torch.save({"encoder": enc.cpu().float().state_dict(), "projection": proj.cpu().state_dict(),
                "config": cfg, "seed": args.seed, "device": args.device},
               OUT / f"encoder_seed{args.seed}.pt")
    np.savez(OUT / f"embeddings_seed{args.seed}.npz", h=H, grb=names)
    with open(OUT / f"trainlog_seed{args.seed}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["epoch", "loss", "seconds"])
        w.writeheader(); w.writerows(log)
    (OUT / f"config_seed{args.seed}.json").write_text(
        json.dumps(dict(cfg, device=args.device, torch=torch.__version__), indent=2))
    print(f"saved embeddings {H.shape} to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
