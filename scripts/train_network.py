"""Train the evaluation network on network_selfplay.py data and write the engine blob.

The network sees the cells from the evaluating side's view, own and opposing marbles, and predicts
the score in marbles. Positions with the evaluating side to move and the opponent to move share the
hidden layer and have separate outputs. Training uses the 12 symmetries of the hexagon and both
points of view, with the target lam * sigmoid(search / K) + (1 - lam) * result. The last epochs
round parameters as the engine does, so the blob reproduces the trained network exactly. One file
in forty is held out whole, so no game is on both sides of the split. Only this offline tool
requires PyTorch.

Usage: python scripts/train_network.py DATA_DIR [DATA_DIR ...] --out NET.bin [--hidden 512]
       [--epochs 14] [--lam 0.4] [--lr 2e-3] [--batch 8192] [--threads 16]
Then: python scripts/embed_network.py NET.bin, and rebuild the extension and the Wasm bundles.
"""
import argparse
import glob
import os
import struct
import sys
import time

import numpy as np
import torch

QA = 127
QB = 512
ONE = QA * QA * QB  # the engine's integer for an output of one marble
MAX_INPUT = 1000    # 28 marbles and the bias stay inside 16 bits
MAX_BIAS = 4000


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
    train, held = [], []
    for d in dirs:
        for index, path in enumerate(sorted(glob.glob(os.path.join(d, "chunk_*.npz")))):
            z = np.load(path)
            part = {k: z[k] for k in ("cells", "stm", "score", "result")}
            (held if index % 40 == 7 else train).append(part)
    if not train or not held:
        raise SystemExit("need at least eight chunks in one data directory")
    join = lambda parts: {k: torch.from_numpy(np.concatenate([p[k] for p in parts])) for k in parts[0]}
    return join(train), join(held)


def fit_k(score, result):
    best = None
    s = score.double()
    r = result.double()
    for k in np.geomspace(5000, 400000, 60):
        loss = float(((torch.sigmoid(s / k) - r) ** 2).mean())
        if best is None or loss < best[0]:
            best = (loss, k)
    return best[1], best[0]


class Net(torch.nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.l1 = torch.nn.Linear(122, hidden)
        self.out = torch.nn.Linear(hidden, 2)
        torch.nn.init.normal_(self.l1.weight, std=0.05)
        torch.nn.init.uniform_(self.l1.bias, 0.0, 0.5)
        torch.nn.init.zeros_(self.out.weight)
        torch.nn.init.zeros_(self.out.bias)

    quant = False

    def forward(self, x, head):
        # Round every parameter as the engine does, passing gradients straight through.
        fq = lambda t, q: t + (torch.round(t * q) / q - t).detach() if self.quant else t
        h = torch.nn.functional.linear(x, fq(self.l1.weight, QA), fq(self.l1.bias, QA))
        h = torch.clamp(h, 0.0, 1.0) ** 2
        y = torch.nn.functional.linear(h, fq(self.out.weight, QB), fq(self.out.bias, ONE))
        return y.gather(1, head[:, None]).squeeze(1)


def batches(data, perms, marble, order, size, rng):
    for start in range(0, len(order), size):
        sel = order[start:start + size]
        n = len(sel)
        cells, stm = data["cells"].index_select(0, sel), data["stm"][sel]
        flip = torch.rand(n, generator=rng) < 0.5
        view = torch.where(flip, 3 - stm, stm)
        cells = torch.gather(cells, 1, perms[torch.randint(0, len(perms), (n,), generator=rng)])
        own = cells == view[:, None]
        x = torch.cat([own, (cells != 0) & ~own], 1).float()
        score = data["score"][sel] / marble
        result = data["result"][sel]
        # Output 0 scores the side to move, output 1 its opponent.
        yield x, flip.long(), torch.where(flip, -score, score), torch.where(flip, 1 - result, result)


def error(net, x, head, score, result, scale, lam):
    target = lam * torch.sigmoid(score * scale) + (1 - lam) * result
    return ((torch.sigmoid(net(x, head) * scale) - target) ** 2).mean()


def evaluate(net, data, perms, marble, scale, lam):
    rng = torch.Generator().manual_seed(2)
    total = count = 0.0
    with torch.no_grad():
        for batch in batches(data, perms, marble, torch.arange(len(data["score"])), 65536, rng):
            total += float(error(net, *batch, scale, lam)) * len(batch[0])
            count += len(batch[0])
    return total / count


def export(net, marble, weights, path):
    hidden = net.l1.out_features
    rounded = lambda t, q, limit: np.clip(np.round(t.detach().numpy().astype(np.float64) * q), -limit, limit)
    inputs = rounded(net.l1.weight, QA, MAX_INPUT).astype("<i2")
    bias = rounded(net.l1.bias, QA, MAX_BIAS).astype("<i2")
    output = rounded(net.out.weight, QB, 32767).astype("<i2")
    output_bias = np.round(net.out.bias.detach().numpy().astype(np.float64) * ONE).astype("<i4")
    blob = b"ABNN" + struct.pack("<II", 3, hidden) + struct.pack("<d", marble / ONE) + struct.pack("<9d", *weights)
    # input[side][cell][hidden]: side 0 own (columns 0..60), side 1 opposing (61..121)
    blob += np.ascontiguousarray(inputs.T.reshape(2, 61, hidden)).tobytes()
    blob += bias.tobytes() + output.tobytes() + output_bias.tobytes()
    with open(path, "wb") as f:
        f.write(blob)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("data", nargs="+")
    parser.add_argument("--out", required=True)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--lam", type=float, default=0.4)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--batch", type=int, default=8192)
    parser.add_argument("--init")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--k", type=float)
    parser.add_argument("--qat-epochs", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(1)
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from abalone import _native
    from abalone.ai.heuristics import FEATURE_ORDER
    from abalone.ai.registry import get_agent
    from abalone.game.board import ORDERED_VALID_POSITIONS
    agent_weights = get_agent("tournament-belgian-3").evaluator.weights
    marble = agent_weights["marble"]
    perms = torch.from_numpy(symmetries(list(ORDERED_VALID_POSITIONS)))

    train, held = load(args.data)
    k, k_loss = (args.k, None) if args.k else fit_k(train["score"][::10], train["result"][::10])
    scale = marble / k
    print(f"train={len(train['score'])} held out={len(held['score'])} K={k:.0f} result-fit loss={k_loss}", flush=True)
    net = Net(args.hidden)
    if args.init:
        net.load_state_dict(torch.load(args.init))
    rng = torch.Generator().manual_seed(1)
    count = len(train["score"])
    opt = torch.optim.Adam(net.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=args.lr, total_steps=args.epochs * -(-count // args.batch), pct_start=0.05, final_div_factor=100)
    for epoch in range(args.epochs):
        started = time.time()
        net.quant = epoch >= args.epochs - args.qat_epochs
        total = 0.0
        for batch in batches(train, perms, marble, torch.randperm(count, generator=rng), args.batch, rng):
            loss = error(net, *batch, scale, args.lam)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            with torch.no_grad():
                net.l1.weight.clamp_(-MAX_INPUT / QA, MAX_INPUT / QA)
                net.l1.bias.clamp_(-MAX_BIAS / QA, MAX_BIAS / QA)
            total += loss.item() * len(batch[0])
        print(f"epoch {epoch + 1} train {total / count:.6f} "
              f"holdout {evaluate(net, held, perms, marble, scale, args.lam):.6f} "
              f"({time.time() - started:.0f}s)", flush=True)
    torch.save(net.state_dict(), args.out + ".pt")
    export(net, marble, [float(agent_weights[n]) for n in FEATURE_ORDER], args.out)

    # The engine must reproduce the rounded network, for either side to move.
    with open(args.out, "rb") as f:
        _native._set_nnue(f.read())
    net = net.double()
    worst = 0.0
    with torch.no_grad():
        for cells, stm in zip(held["cells"][:300], held["stm"][:300]):
            for view in (1, 2):
                x = torch.cat([cells == view, cells == 3 - view]).double()[None]
                own_move = view == int(stm)
                expected = float(net(x, torch.tensor([0 if own_move else 1]))[0]) * marble
                actual = _native._nnue_evaluate(cells.numpy().tobytes(), 0, 0, view, own_move)
                worst = max(worst, abs(expected - actual))
    print(f"exported {args.out}: worst gap to the engine on 600 evaluations {worst / marble:.6f} marbles", flush=True)


if __name__ == "__main__":
    main()
