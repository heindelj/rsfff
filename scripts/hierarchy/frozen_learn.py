#!/usr/bin/env python3
"""Frozen energy beyond electrostatics: closed form with bounded learned factors.

    python frozen_learn.py --train runs/pieces_f/scans --test runs/pieces_f/clusters [--with-clusters] [--exclude e2e_frames2.json] [--out runs/frozen_learn]

    E_frz - sum E_A = E_es + sum_pairs [ (1 + a) E_x(i, j) + (1 + b) E_orth(i, j) ] + [ E_orth(cluster) - sum_pairs E_orth ]

E_x: exchange between the frozen densities; E_orth = 2 tr[(sigma^-1 - 1) W_O]: first-order energy of the
orthogonalization density (frozen_energy.py). a, b = cap * tanh(network): bounded, symmetric in the pair, zero at the
start. Inputs: log density overlap, frozen electrostatic energy of the pair, the species tables of the two ions.
The last bracket (only for clusters, only with pieces that carry `ef_cluster`) is the closed-form many-body part: the
same expression with the overlap inverse of the whole cluster.

What the factors stand for: the non-additive semilocal exchange-correlation energy of the overlapping frozen
densities and the second-order energy of the orthogonalization density. This is the one place where a network output
multiplies an energy directly.
"""
import argparse, glob, json, os
import numpy as np
import torch
import torch.nn as nn
import pair_remainder as prm

KJ = 2625.4996
SPECIES = prm.SPECIES
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)


def load(folder, exclude=()):
    out = []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        name = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        if name in exclude or "ef1_pair" not in z.files:
            continue
        sym = [str(s) for s in z["symbols"]]
        n = len(sym)
        iu = np.triu_indices(n, 1)
        out.append(dict(name=name, n=n, sym=sym, si=torch.as_tensor([SPECIES.index(sym[i]) for i in iu[0]]), sj=torch.as_tensor([SPECIES.index(sym[j]) for j in iu[1]]),
                        w=T(z["w"][iu]), e=T(z["e_elst"][iu]), x=T(z["efx_pair"][iu]) * KJ, o=T(z["ef1_pair"][iu]) * KJ,
                        mb=(float(z["ef_cluster"]) - float(z["ef1_pair"][iu].sum())) * KJ if "ef_cluster" in z.files else 0.0,
                        target=(float(z["frozen"]) - float(z["e_elst"][iu].sum())) * KJ))
    return out


class FrozenNet(nn.Module):
    def __init__(self, hidden=24, cap=1.0):
        super().__init__()
        self.cap = cap
        self.register_buffer("table", torch.as_tensor(prm.species_table()))
        self.net = nn.Sequential(nn.Linear(2 + 2 * self.table.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def factors(self, fr):
        base = [((torch.log10(fr["w"].clamp(min=1e-30)) + 3.0) / 3.0)[:, None], torch.asinh(fr["e"] / 0.1)[:, None]]
        ti, tj = self.table[fr["si"]], self.table[fr["sj"]]
        out = 0.5 * (self.net(torch.cat(base + [ti, tj], 1)) + self.net(torch.cat(base + [tj, ti], 1)))
        return self.cap * torch.tanh(out / self.cap)

    def forward(self, fr, many_body=True):
        c = self.factors(fr)
        return ((1 + c[:, 0]) * fr["x"] + (1 + c[:, 1]) * fr["o"]).sum() + (fr["mb"] if many_body else 0.0)


def report(model, frames, tag, log):
    groups = {}
    with torch.no_grad():
        for fr in frames:
            key = "pairs" if fr["n"] == 2 else ("3" if fr["n"] == 3 else "4" if fr["n"] == 4 else "5-6" if fr["n"] <= 6 else "7-12")
            raw = float((fr["x"] + fr["o"]).sum())
            groups.setdefault(key, []).append((fr["target"], float(model(fr)), float(model(fr, False)), raw + fr["mb"], fr["n"]))
    res = {}
    for key, v in groups.items():
        v = np.array(v)
        f = lambda c: (float(np.abs(v[:, c] - v[:, 0]).mean()), float(np.abs(v[:, c] - v[:, 0]).max()), float(np.abs((v[:, c] - v[:, 0]) / v[:, 4]).mean()))
        res[key] = {"frames": len(v), "mean |target|": float(np.abs(v[:, 0]).mean()), "learned": f(1), "learned, pair sum only": f(2), "closed form": f(3)}
        log(f"  {tag:6s} {key:6s} ({len(v):3d})  mean |target| {res[key]['mean |target|']:7.1f}   error mean / max (per ion): learned {f(1)[0]:6.2f} / {f(1)[1]:6.2f} ({f(1)[2]:.2f})   "
            f"without the cluster term {f(2)[0]:6.2f} / {f(2)[1]:6.2f}   closed form alone {f(3)[0]:6.2f} / {f(3)[1]:6.2f}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/pieces_f/scans")
    ap.add_argument("--test", default="runs/pieces_f/clusters")
    ap.add_argument("--with-clusters", action="store_true", help="add the clusters of up to 4 ions outside --exclude to the training")
    ap.add_argument("--exclude", default="e2e_frames2.json")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/frozen_learn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = "pairs" + ("_clusters" if a.with_clusters else "")
    logf = open(f"{a.out}/log_{tag}.txt", "w")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    torch.manual_seed(a.seed)
    excl = set(json.load(open(a.exclude)))
    pairs, clusters = load(a.train), load(a.test)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pairs))
    nv = len(pairs) // 6
    val, train = [pairs[i] for i in perm[:nv]], [pairs[i] for i in perm[nv:]]
    test = [c for c in clusters if c["name"] in excl] if a.with_clusters else clusters
    if a.with_clusters:
        train += [c for c in clusters if c["name"] not in excl and c["n"] <= 4]
        rest = [c for c in clusters if c["name"] not in excl and c["n"] > 4]
    log(f"train {len(train)}  validation {len(val)}  test clusters {len(test)}")
    model = FrozenNet(cap=a.cap).double()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    for ep in range(a.epochs):
        opt.zero_grad()
        loss = sum(((model(fr) - fr["target"]) / (abs(fr["target"]) + 5.0 * fr["n"])) ** 2 for fr in train) / len(train)
        loss.backward(); opt.step(); sched.step()
        if ep % 500 == 0 or ep == a.epochs - 1:
            log(f"epoch {ep:5d}  loss {float(loss):.5f}")
    res = {"train": report(model, train, "train", log), "validation": report(model, val, "val", log), "test": report(model, test, "test", log)}
    if a.with_clusters:
        res["larger clusters, not in training"] = report(model, rest, "larger", log)
    with torch.no_grad():
        c = torch.cat([model.factors(fr) for fr in pairs])
    log(f"factors on the pair scans: exchange {float(c[:, 0].min()):+.2f} .. {float(c[:, 0].max()):+.2f}, orthogonalization {float(c[:, 1].min()):+.2f} .. {float(c[:, 1].max()):+.2f}")
    torch.save({"state": model.state_dict(), "cap": a.cap}, f"{a.out}/model_{tag}.pt")
    json.dump(res, open(f"{a.out}/results_{tag}.json", "w"), indent=1)
