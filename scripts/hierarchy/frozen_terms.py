#!/usr/bin/env python3
"""Frozen energy beyond electrostatics, second form: one bounded factor on the exchange, nothing on E_orth.

    python frozen_terms.py --train runs/pieces_f/scans --test runs/pieces_f/clusters [--with-clusters]
                           [--split runs/frozen_split_pairs.json runs/frozen_split_clusters.json] [--out runs/frozen_terms]

    E_frz - sum E_A = E_es + sum_pairs (1 + a_ij) E_x(i, j) + E_orth + E_sat

Options: --b-max puts a narrow second factor (1 + b_ij), |b| <= b_max, on the pair E_orth for the closed form's own
(Slater-fit) error, trained against the exact orthjk where --split has it; --eta learn scales the cluster term by one
learned number in [0, 1].

    E_x      exchange between the frozen densities (closed form)
    a_ij     in [a_lo, a_hi] (default 0 .. 1): the second-order energy of the orthogonalization density (exact:
             0.55 +- 0.07 of E_x, pairwise in clusters) and the net semilocal term of the pair (xc_nadd + dvx, small)
    E_orth   2 tr[(sigma^-1 - 1) W_O], unscaled: sum of the pair values + [cluster-wide value - sum of pairs] when the
             pieces carry ef_cluster (--no-cluster-term leaves the bracket out)
    E_sat    kappa * sum_pairs B_ij * [1 - (1 + rho_env / rho_pair)^(-2/3)],  B_ij = 0.3 w_ij^(2/3) (Hartree; the size of the
             non-additive semilocal energy of the pair): its saturation by the density of the other sites at the pair's
             overlap centroid. Repulsive, zero for a pair, one bounded scalar kappa in [0, kappa_max].

Why this form (frozen_split.py, claude/hierarchy_frozen_split.md): in the model's own partition the remainder of the
closed form is the second-order exchange (91 %) plus a small semilocal net; E_orth needs no factor. The factor can only
add attraction and at most a_hi |E_x|, so the all-order wall of E_orth survives any network output.

--split: exact pieces per frame (frozen_split.py + dvx). Where a frame has them, the exchange term is also trained
directly against  x + jk2 + S_xc  (weight --w-term), which keeps the factor from absorbing the errors of the other terms.
Inputs of the factor: log density overlap, pair electrostatic energy, log |E_x| / E_orth, overlap width, |lambda - 1/2|,
and (--inputs physical, default) the species tables of pair_remainder.py; --inputs pair uses the pair quantities alone.
"""
import argparse, glob, json, os
import numpy as np
import torch
import torch.nn as nn
import pair_remainder as prm

KJ, BOHR = 2625.4996, 0.529177210903
SPECIES = prm.SPECIES
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)


def centroid_densities(sym, coords, lam, shells):
    """rho_pair, rho_env (n, n): shell densities of the pair itself and of all other sites at the pair's overlap centroid."""
    X = np.asarray(coords) / BOHR
    n = len(sym)
    rc = X[:, None, :] + lam[:, :, None] * (X[None, :, :] - X[:, None, :])
    dist = np.sqrt(((rc[:, :, None, :] - X[None, None, :, :]) ** 2).sum(-1))
    rho = np.stack([sum(nn_ * b_ ** 3 / (8 * np.pi) * np.exp(-b_ * dist[:, :, c]) for nn_, _, b_ in shells[sym[c]]) for c in range(n)], -1)
    ii, jj = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    own = np.zeros((n, n, n), bool)
    own[ii, jj, ii] = own[ii, jj, jj] = True
    return (rho * own).sum(-1), (rho * ~own).sum(-1)


def load(folder, exclude=(), shells=None, split=None):
    out = []
    for f in sorted(glob.glob(f"{folder}/*.npz")):
        name = os.path.basename(f)[:-4]
        z = np.load(f, allow_pickle=True)
        if name in exclude or "ef1_pair" not in z.files:
            continue
        sym = [str(s) for s in z["symbols"]]
        n = len(sym)
        iu = np.triu_indices(n, 1)
        lam = z["cen_lambda"] if "cen_lambda" in z.files else z["lam"]
        width = z["cen_width"] if "cen_width" in z.files else z["width"]
        if "rho_pair" in z.files:
            rp, re = z["rho_pair"], z["rho_env"]
        elif n > 2 and shells is not None:
            rp, re = centroid_densities(sym, z["coords"], lam, shells)
        else:
            rp, re = np.ones((n, n)), np.zeros((n, n))
        efc = float(z["ef_cluster"]) if "ef_cluster" in z.files else float("nan")
        fr = dict(name=name, n=n, sym=sym, si=torch.as_tensor([SPECIES.index(sym[i]) for i in iu[0]]), sj=torch.as_tensor([SPECIES.index(sym[j]) for j in iu[1]]),
                  w=T(z["w"][iu]), e=T(z["e_elst"][iu]), x=T(z["efx_pair"][iu]) * KJ, o=T(z["ef1_pair"][iu]) * KJ,
                  width=T(width[iu]), dlam=T(np.abs(lam[iu] - 0.5)),
                  sat=T(1.0 - (1.0 + re[iu] / np.maximum(rp[iu], 1e-300)) ** (-2.0 / 3.0)),
                  mb=(efc - float(z["ef1_pair"][iu].sum())) * KJ if np.isfinite(efc) else 0.0,
                  target=(float(z["frozen"]) - float(z["e_elst"][iu].sum())) * KJ)
        s = (split or {}).get(name)
        if s is not None and n == 2:                 # exact exchange channel of a pair: everything but es and E_orth
            fr["term"] = s["x"] + s["j2"] + s["k2"] + s["xc_nadd"] + s["dvx"] + s["xc2"]
            fr["oterm"] = s["orthjk"]
        out.append(fr)
    return out


class FrozenTerms(nn.Module):
    def __init__(self, hidden=24, a_lo=0.0, a_hi=1.0, a0=0.6, kappa_max=3.0, inputs="physical", b_max=0.0, eta="one"):
        super().__init__()
        self.a_lo, self.a_hi, self.kappa_max, self.inputs, self.b_max, self.eta_mode = a_lo, a_hi, kappa_max, inputs, b_max, eta
        self.eta_raw = nn.Parameter(torch.tensor(2.0, dtype=torch.float64), requires_grad=(eta == "learn"))
        self.register_buffer("table", torch.as_tensor(prm.species_table()))
        nin = 5 + (2 * self.table.shape[1] if inputs == "physical" else 0)
        self.net = nn.Sequential(nn.Linear(nin, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 2))
        nn.init.zeros_(self.net[-1].weight)
        t = (a0 - a_lo) / (a_hi - a_lo)
        with torch.no_grad():
            self.net[-1].bias.copy_(torch.tensor([float(np.log(t / (1 - t))), 0.0]))
        self.kappa_raw = nn.Parameter(torch.tensor(float(np.log((1.0 / kappa_max) / (1 - 1.0 / kappa_max))), dtype=torch.float64))

    def factor(self, fr):
        return self.factors(fr)[0]

    @property
    def eta(self):
        return torch.sigmoid(self.eta_raw) if self.eta_mode == "learn" else torch.tensor(1.0 if self.eta_mode == "one" else 0.0, dtype=torch.float64)

    def orth(self, fr):
        return ((1 + self.factors(fr)[1]) * fr["o"]).sum()

    def factors(self, fr):
        """a in [a_lo, a_hi] on E_x; b in [-b_max, b_max] on E_orth (the closed form's own error; 0 with b_max = 0)."""
        base = [((torch.log10(fr["w"].clamp(min=1e-30)) + 3.0) / 3.0)[:, None], torch.asinh(fr["e"] / 0.1)[:, None],
                torch.log((fr["x"].abs() + 1e-6) / (fr["o"].abs() + 1e-6)).clamp(-6, 6)[:, None] / 3.0, fr["width"][:, None], fr["dlam"][:, None]]
        if self.inputs == "physical":
            ti, tj = self.table[fr["si"]], self.table[fr["sj"]]
            out = 0.5 * (self.net(torch.cat(base + [ti, tj], 1)) + self.net(torch.cat(base + [tj, ti], 1)))
        else:
            out = self.net(torch.cat(base, 1))
        return self.a_lo + (self.a_hi - self.a_lo) * torch.sigmoid(out[:, 0]), self.b_max * torch.tanh(out[:, 1])

    @property
    def kappa(self):
        return self.kappa_max * torch.sigmoid(self.kappa_raw)

    def exchange(self, fr):
        return ((1 + self.factor(fr)) * fr["x"]).sum()

    def saturation(self, fr):
        return self.kappa * (0.3 * KJ * fr["w"].clamp(min=0.0) ** (2.0 / 3.0) * fr["sat"]).sum()

    def forward_all(self, b, cluster_term=True):
        """Per-frame energies and exchange terms of a collated batch."""
        z = torch.zeros(b["nf"], dtype=torch.float64)
        fa, fb = self.factors(b)
        ex, orth = z.index_add(0, b["fi"], (1 + fa) * b["x"]), z.index_add(0, b["fi"], (1 + fb) * b["o"])
        sat = self.kappa * z.index_add(0, b["fi"], 0.3 * KJ * b["w"].clamp(min=0.0) ** (2.0 / 3.0) * b["sat"])
        return ex + orth + (self.eta * b["mb"] if cluster_term else 0.0) + sat, ex, orth

    def forward(self, fr, cluster_term=True, sat=True):
        return self.exchange(fr) + self.orth(fr) + (self.eta * fr["mb"] if cluster_term else 0.0) + (self.saturation(fr) if sat else 0.0)


def collate(frames):
    """All pairs of a list of frames in one set of tensors (fi: frame of each pair) for a batched forward pass."""
    cat = lambda k: torch.cat([f[k] for f in frames])
    b = {k: cat(k) for k in ("si", "sj", "w", "e", "x", "o", "width", "dlam", "sat")}
    b["fi"] = torch.cat([torch.full((len(f["x"]),), i, dtype=torch.long) for i, f in enumerate(frames)])
    b["nf"] = len(frames)
    b["mb"], b["target"], b["n"] = T([f["mb"] for f in frames]), T([f["target"] for f in frames]), T([f["n"] for f in frames])
    b["has_term"] = torch.as_tensor(["term" in f for f in frames])
    b["term"], b["oterm"] = T([f.get("term", 0.0) for f in frames]), T([f.get("oterm", 0.0) for f in frames])
    return b


def group(n):
    return "pairs" if n == 2 else "3" if n == 3 else "4" if n == 4 else "5-6" if n <= 6 else "7-8" if n <= 8 else "10-12"


def report(model, frames, tag, log, cluster_term=True):
    groups = {}
    with torch.no_grad():
        for fr in frames:
            raw = float((fr["x"] + fr["o"]).sum())
            mbt = float(model.eta) * fr["mb"] if cluster_term else 0.0
            groups.setdefault(group(fr["n"]), []).append((fr["target"], float(model(fr, cluster_term)), float(model(fr, False, False)), float(model(fr, cluster_term, False)),
                                                           raw + (fr["mb"] if cluster_term else 0.0), fr["n"]))
    res = {}
    for key in ("pairs", "3", "4", "5-6", "7-8", "10-12"):
        if key not in groups:
            continue
        v = np.array(groups[key])
        f = lambda c: (float(np.abs(v[:, c] - v[:, 0]).mean()), float(np.abs(v[:, c] - v[:, 0]).max()), float(np.abs((v[:, c] - v[:, 0]) / v[:, 5]).mean()))
        res[key] = {"frames": len(v), "mean |target|": float(np.abs(v[:, 0]).mean()), "model": f(1), "pair terms only": f(2), "without saturation": f(3), "closed form": f(4)}
        log(f"  {tag:7s} {key:6s} ({len(v):3d})  mean |target| {res[key]['mean |target|']:7.1f}   error mean / max (per ion): model {f(1)[0]:6.2f} / {f(1)[1]:6.2f} ({f(1)[2]:.2f})   "
            f"pair terms only {f(2)[0]:6.2f} ({f(2)[2]:.2f})   without saturation {f(3)[0]:6.2f} ({f(3)[2]:.2f})   closed form alone {f(4)[0]:6.2f} ({f(4)[2]:.2f})")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/pieces_f/scans")
    ap.add_argument("--test", default="runs/pieces_f/clusters")
    ap.add_argument("--with-clusters", action="store_true", help="add the clusters of up to --max-train ions outside --exclude to the training")
    ap.add_argument("--max-train", type=int, default=4)
    ap.add_argument("--exclude", default="e2e_frames2.json")
    ap.add_argument("--split", nargs="*", default=[])
    ap.add_argument("--shells", default="", help="shell_fits/shells.json: centroid densities for pieces files without rho_pair / rho_env")
    ap.add_argument("--no-cluster-term", action="store_true")
    ap.add_argument("--inputs", default="physical", choices=("physical", "pair"))
    ap.add_argument("--a-lo", type=float, default=0.0)
    ap.add_argument("--a-hi", type=float, default=1.0)
    ap.add_argument("--w-term", type=float, default=1.0)
    ap.add_argument("--b-max", type=float, default=0.0, help="bound of a second factor (1 + b) on E_orth for the closed form's own error; 0: none")
    ap.add_argument("--eta", default="one", choices=("one", "learn"), help="scale of the cluster term: 1, or one learned number in [0, 1]")
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default="runs/frozen_terms")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = a.tag or ("pairs" + ("_clusters" if a.with_clusters else ""))
    logf = open(f"{a.out}/log_{tag}.txt", "w")

    def log(s):
        print(s, flush=True); logf.write(s + "\n"); logf.flush()

    torch.manual_seed(a.seed)
    excl = set(json.load(open(a.exclude))) if a.exclude else set()
    split = {r["name"]: r for f in a.split for r in json.load(open(f)) if "dvx" in r}
    shells = None
    if a.shells:
        import slater_kernels as sk
        shells = {s: v.shells for s, v in sk.load(a.shells).items()}
    ct = not a.no_cluster_term
    pairs, clusters = load(a.train, shells=shells, split=split), load(a.test, shells=shells, split=split)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(pairs))
    nv = len(pairs) // 6
    val, train = [pairs[i] for i in perm[:nv]], [pairs[i] for i in perm[nv:]]
    test = [c for c in clusters if c["name"] in excl] if a.with_clusters else clusters
    rest = []
    if a.with_clusters:
        train += [c for c in clusters if c["name"] not in excl and c["n"] <= a.max_train]
        rest = [c for c in clusters if c["name"] not in excl and c["n"] > a.max_train]
    log(f"train {len(train)} ({sum('term' in f for f in train)} with exact terms)  validation {len(val)}  test clusters {len(test)}  larger {len(rest)}")
    model = FrozenTerms(a_lo=a.a_lo, a_hi=a.a_hi, inputs=a.inputs, b_max=a.b_max, eta=a.eta).double()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    B = collate(train)
    for ep in range(a.epochs):
        opt.zero_grad()
        E, ex, orth = model.forward_all(B, ct)
        loss = (((E - B["target"]) / (B["target"].abs() + 5.0 * B["n"])) ** 2).sum()
        if a.w_term:
            loss = loss + a.w_term * ((((ex - B["term"]) / (B["term"].abs() + 10.0)) ** 2 + ((orth - B["oterm"]) / (B["oterm"].abs() + 10.0)) ** 2) * B["has_term"]).sum()
        loss = loss / len(train)
        loss.backward(); opt.step(); sched.step()
        if ep % 500 == 0 or ep == a.epochs - 1:
            log(f"epoch {ep:5d}  loss {float(loss.detach()):.5f}  kappa {float(model.kappa.detach()):.3f}")
    res = {"train": report(model, train, "train", log, ct), "validation": report(model, val, "val", log, ct), "test": report(model, test, "test", log, ct)}
    if rest:
        res["larger clusters, not in training"] = report(model, rest, "larger", log, ct)
    with torch.no_grad():
        c = torch.cat([model.factor(fr) for fr in pairs])
        xs, os_ = torch.cat([fr["x"] for fr in pairs]), torch.cat([fr["o"] for fr in pairs])
        margin = [float(((1 + a.a_hi) * xs.abs() / os_)[os_ > t].max()) for t in (20.0, 100.0)]
        cb = torch.cat([model.factors(fr)[1] for fr in pairs])
    log(f"factor on the pair scans: {float(c.min()):.2f} .. {float(c.max()):.2f} (mean {float(c.mean()):.2f}); E_orth factor {float(cb.min()):+.3f} .. {float(cb.max()):+.3f}; "
        f"kappa {float(model.kappa.detach()):.3f}; eta {float(model.eta.detach()):.3f}")
    log(f"bound check: (1 + a_hi) |E_x| / E_orth at most {margin[0]:.2f} where E_orth > 20 kJ/mol, {margin[1]:.2f} where E_orth > 100 (below 1: repulsive for any network output)")
    torch.save({"state": model.state_dict(), "a_lo": a.a_lo, "a_hi": a.a_hi, "inputs": a.inputs, "b_max": a.b_max, "eta": a.eta}, f"{a.out}/model_{tag}.pt")
    json.dump(res, open(f"{a.out}/results_{tag}.json", "w"), indent=1)
