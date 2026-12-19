"""Train the evaluation network on network_selfplay.py data and write the engine blob.

The network sees the cells from the evaluating side's view, own and opposing marbles, and its
output in marbles is added to the weighted evaluation stored with each sample. Training uses the
12 symmetries of the hexagon and both points of view, with the target
lam * sigmoid(search / K) + (1 - lam) * result. The last epochs round parameters as the engine
does, so the blob reproduces the trained network exactly. Only this offline tool requires PyTorch.

Usage: python scripts/train_network.py DATA_DIR [DATA_DIR ...] --out NET.bin [--hidden 128]
       [--epochs 16] [--lam 0.4] [--lr 1e-3] [--batch 4096] [--threads 16]
Then: python scripts/embed_network.py NET.bin, and rebuild the extension and both Wasm bundles.
"""
import argparse
import glob
import math
import os
import struct
import sys
import time

import numpy as np
import torch

QA = 127
QB = 4096


def symmetries(positions):
    coords = [(r - 4, c - 5) for r, c in positions]
    index = {xy: i for i, xy in enumerate(coords)}

    def to_cube(x, y):
        return x, -y, y - x

    def from_cube(a, b, c):
        return a, -b

    perms = []
    for reflect in (False, True):
        for turns in range(6):
            perm = []
            for x, y in coords:
                a, b, c = to_cube(x, y)
                if reflect:
                    a, b = b, a
                for _ in range(turns):
                    a, b, c = -c, -a, -b
                perm.append(index[from_cube(a, b, c)])
            perms.append(perm)
    assert len({tuple(p) for p in perms}) == 12
    return np.array(perms, dtype=np.int64)


def load(dirs):
    files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, "chunk_*.npz")))
    parts = {k: [] for k in ("cells", "stm", "score", "static", "result")}
    for f in files:
        z = np.load(f)
        for k in parts:
            parts[k].append(z[k])
    data = {k: np.concatenate(v) for k, v in parts.items()}
    return data, files


def fit_k(score, result):
    best = None
    s = torch.tensor(score, dtype=torch.float64)
    r = torch.tensor(result, dtype=torch.float64)
    for k in np.geomspace(5000, 400000, 60):
        loss = float(((torch.sigmoid(s / k) - r) ** 2).mean())
        if best is None or loss < best[0]:
            best = (loss, k)
    return best[1], best[0]


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.l1 = torch.nn.Linear(122, hidden)
        self.l2 = torch.nn.Linear(hidden, 1)
        torch.nn.init.normal_(self.l1.weight, std=0.05)
        torch.nn.init.uniform_(self.l1.bias, 0.0, 0.5)
        torch.nn.init.zeros_(self.l2.weight)
        torch.nn.init.zeros_(self.l2.bias)

    quant = False

    def forward(self, x):
        if not self.quant:
            return self.l2(torch.clamp(self.l1(x), 0.0, 1.0)).squeeze(1)
        # Round every parameter as the engine does, passing gradients straight through.
        fq = lambda t, q: t + (torch.round(t * q) / q - t).detach()
        h = torch.clamp(torch.nn.functional.linear(x, fq(self.l1.weight, QA), fq(self.l1.bias, QA)), 0.0, 1.0)
        return torch.nn.functional.linear(h, fq(self.l2.weight, QB), fq(self.l2.bias, QA * QB)).squeeze(1)


def batches(data, perms, marble, idx, batch, rng):
    cells = data["cells"]
    for start in range(0, len(idx), batch):
        sel = idx[start:start + batch]
        c = cells[sel]
        stm = data["stm"][sel].astype(np.int64)
        flip = rng.random(len(sel)) < 0.5
        view = np.where(flip, 3 - stm, stm)
        sym = perms[rng.integers(0, 12, len(sel))]
        c = np.take_along_axis(c, sym, axis=1)
        own = (c == view[:, None]).astype(np.float32)
        opp = ((c != 0) & (c != view[:, None])).astype(np.float32)
        sign = np.where(flip, -1.0, 1.0).astype(np.float32)
        score = data["score"][sel] * sign
        static = data["static"][sel] * sign
        result = np.where(flip, 1.0 - data["result"][sel], data["result"][sel]).astype(np.float32)
        yield (torch.from_numpy(np.concatenate([own, opp], axis=1)), torch.from_numpy(score / marble),
               torch.from_numpy(static / marble), torch.from_numpy(result))


def evaluate(net, data, perms, marble, idx, k, lam, rng):
    total = n = 0.0
    with torch.no_grad():
        for x, score, static, result in batches(data, perms, marble, idx, 65536, rng):
            target = lam * torch.sigmoid(score * marble / k) + (1 - lam) * result
            base = torch.sigmoid(static * marble / k)
            pred = torch.sigmoid((static + net(x)) * marble / k)
            total += float(((pred - target) ** 2).sum())
            n += len(x)
    return total / n


def export(net, marble, weights, path):
    hidden = net.l1.out_features
    w = net.l1.weight.detach().numpy()  # (hidden, 122)
    b = net.l1.bias.detach().numpy()
    ow = net.l2.weight.detach().numpy()[0]
    ob = float(net.l2.bias.detach().numpy()[0])
    wi = np.clip(np.round(w * QA), -1000, 1000).astype(np.int16)
    bi = np.clip(np.round(b * QA), -4000, 4000).astype(np.int16)
    owi = np.clip(np.round(ow * QB), -32767, 32767).astype(np.int16)
    obi = int(round(ob * QA * QB))
    scale = marble / (QA * QB)
    blob = bytearray(b"ABNN")
    blob += struct.pack("<II", 2, hidden)
    blob += struct.pack("<d", scale)
    blob += struct.pack("<9d", *weights)
    # input[side][cell][hidden]: side 0 own (columns 0..60), side 1 opposing (61..121)
    blob += np.ascontiguousarray(wi.T.reshape(2, 61, hidden)).astype("<i2").tobytes()
    blob += bi.astype("<i2").tobytes()
    blob += owi.astype("<i2").tobytes()
    blob += struct.pack("<i", obi)
    with open(path, "wb") as f:
        f.write(bytes(blob))
    return wi, bi, owi, obi, scale


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--lam", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--init")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--k", type=float)
    parser.add_argument("--qat-epochs", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from abalone.ai.registry import get_agent
    from abalone.game.board import ORDERED_VALID_POSITIONS
    from abalone.ai.heuristics import FEATURE_ORDER
    agent_weights = get_agent("tournament-belgian-3").evaluator.weights
    marble = agent_weights["marble"]
    paired = [float(agent_weights[n]) for n in FEATURE_ORDER]
    perms = symmetries(list(ORDERED_VALID_POSITIONS))

    data, files = load(args.data)
    n = len(data["score"])
    k, k_loss = (args.k, None) if args.k else fit_k(data["score"], data["result"])
    print(f"samples={n} files={len(files)} K={k:.0f} result-fit loss={k_loss}", flush=True)
    rng = np.random.default_rng(1)
    order = rng.permutation(n)
    hold = order[: max(n // 50, min(20000, n // 5))]
    train = order[len(hold):]

    net = Net(args.hidden)
    if args.init:
        net.load_state_dict(torch.load(args.init))
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    zero = Net(args.hidden)
    print(f"holdout loss static only {evaluate(zero, data, perms, marble, hold, k, args.lam, np.random.default_rng(2)):.6f}", flush=True)
    for epoch in range(args.epochs):
        started = time.time()
        net.quant = epoch >= args.epochs - args.qat_epochs
        rng.shuffle(train)
        total = count = 0.0
        for x, score, static, result in batches(data, perms, marble, train, args.batch, rng):
            target = args.lam * torch.sigmoid(score * marble / k) + (1 - args.lam) * result
            pred = torch.sigmoid((static + net(x)) * marble / k)
            loss = ((pred - target) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                net.l1.weight.clamp_(-1000 / QA, 1000 / QA)
                net.l2.weight.clamp_(-32767 / QB, 32767 / QB)
            total += loss.item() * len(x)
            count += len(x)
        sched.step()
        hold_loss = evaluate(net, data, perms, marble, hold, k, args.lam, np.random.default_rng(2))
        print(f"epoch {epoch + 1} train {total / count:.6f} holdout {hold_loss:.6f} "
              f"({time.time() - started:.0f}s)", flush=True)
    torch.save(net.state_dict(), args.out + ".pt")
    export(net, marble, paired, args.out)

    # Check the exported integer network against the engine on sample positions.
    from abalone import _native
    _native._set_nnue(open(args.out, "rb").read())
    sel = hold[:300]
    worst = 0.0
    with torch.no_grad():
        for i in sel:
            cells = bytes(data["cells"][i])
            player = int(data["stm"][i])
            own = (data["cells"][i] == player).astype(np.float32)
            opp = ((data["cells"][i] != 0) & (data["cells"][i] != player)).astype(np.float32)
            fl = float(net(torch.from_numpy(np.concatenate([own, opp]))[None])[0]) * marble
            native = _native._nnue_evaluate(cells, 0, 0, player)
            worst = max(worst, abs(fl - native))
    print(f"exported {args.out}: worst float-vs-engine gap on 300 positions {worst:.1f} "
          f"({worst / marble:.4f} marbles)", flush=True)


if __name__ == "__main__":
    main()
