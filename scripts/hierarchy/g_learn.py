#!/usr/bin/env python3
"""Learned part of the stiffness: bounded multiples of the closed-form blocks.

    python g_learn.py --train runs/pieces_g/train --k4 runs/train_k4 --test runs/pieces_t/e2e4 --test-k4 runs/cluster_k4 \\
        [--cap 1] [--epochs 3000] [--no-env] [--out runs/g_learn]

    K = K_on + T + sum_j [ (1 + a) o G_es(i <- j) + (1 + b) o G_ao(i <- j) ] + (1 + c) o G_off(i, j) + t o T(i, j)

G_es: electrostatic part of the on-site G (fitted second-order densities); G_ao, G_off: static G to all orders in the
pair overlap, on-site and between sites (g_allorder.py); T: the Coulomb coupling of the modes. "o" multiplies each
block of mode kinds (dipole, r2-dipole, breathing, quadrupole, octupole) by one number: a, b are symmetric 5 x 5
tables per ordered pair, c and t 5 x 5 tables per pair (c_ji = c_ij^T, so K stays symmetric). All of them are
cap * tanh of a small network of the pair's inputs, zero at the start, so the starting point is the closed form and
the learned part can never exceed cap times a closed-form block. t is switched off with the density overlap.

Inputs per ordered pair (i <- j): log density overlap, frozen electrostatic energy, the species tables of i and j,
and (unless --no-env) two bounded environment inputs per site: the density overlap of the site with all other
neighbours (third sites), saturating.

Targets: the exact level-4 stiffness (cluster_stiffness.py). Loss: || L^-1 (K - K4) L^-T ||^2 with K_on = L L^T (the
free-ion measure), plus the squared error of the level-4 energy with the exact drive.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn as nn

import pair_remainder as prm
from rsfff.ff.cmm.channels import overlap_switch

KJ = 2625.4996
KINDS, SPECIES, NK = prm.KINDS, prm.SPECIES, prm.NK
T = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)
IU = torch.triu_indices(NK, NK)


def load(pieces, k4):
    frames = []
    for f in sorted(glob.glob(f"{pieces}/*.npz")):
        name = os.path.basename(f)[:-4]
        if not os.path.exists(f"{k4}/{name}.npz"):
            continue
        z, k = np.load(f, allow_pickle=True), np.load(f"{k4}/{name}.npz")
        if "Gao_pair" not in z.files:
            continue
        sym = [str(s) for s in z["symbols"]]
        off, n = z["off"], len(sym)
        nmax = z["Ges_pair"].shape[2]
        kind = np.full((n, nmax), NK)
        for i in range(n):
            for m, lab in enumerate(z["labels"][off[i]:off[i + 1]]):
                kind[i, m] = KINDS.index(str(lab).split("/")[1])
        gk = np.concatenate([kind[i, :off[i + 1] - off[i]] for i in range(n)])          # kind of every mode of the frame
        site = np.concatenate([np.full(off[i + 1] - off[i], i) for i in range(n)])
        Kon = z["K_on"]
        Li = np.linalg.inv(np.linalg.cholesky(Kon))
        pad = lambda G: np.stack([np.stack([_place(G[i, j], off, i) for j in range(n)]) for i in range(n)])
        frames.append(dict(name=name, n=n, sym=sym, species=torch.as_tensor([SPECIES.index(s) for s in sym]), gk=torch.as_tensor(gk),
                           site=torch.as_tensor(site), K0=T(Kon + z["T"]), Tm=T(z["T"]), Ges=T(pad(z["Ges_pair"])), Gao=T(pad(z["Gao_pair"])),
                           Goff=T(z["Goff"]), w=T(z["w"]), e=T(z["e_elst"]), K4=T(k["K4"]), d=T(k["d"]), Li=T(Li),
                           e4=float(k["e4"]), G1=T(_first(z, off)), q=[prm.species_table()[SPECIES.index(s)][0] for s in sym]))
    return frames


def _place(g, off, i):
    """(N, N) matrix with the on-site block g (nmax, nmax) of site i."""
    N, k = off[-1], off[i + 1] - off[i]
    M = np.zeros((N, N))
    M[off[i]:off[i + 1], off[i]:off[i + 1]] = g[:k, :k]
    return M


def _first(z, off):
    """The es-like stiffness correction of the frame (the default until now), for reference."""
    n = len(off) - 1
    q = [prm.species_table()[SPECIES.index(str(s))][0] for s in z["symbols"]]
    G = np.zeros((off[-1], off[-1]))
    for i in range(n):
        for j in range(n):
            if i != j:
                G += _place(z["G_pair"][i, j] if q[i] * q[j] < 0 else z["Ges_pair"][i, j], off, i)
    return G


class StiffnessNet(nn.Module):
    def __init__(self, hidden=24, cap=1.0, env=True, wscale=1e-3):
        super().__init__()
        self.cap, self.env, self.wscale = cap, env, wscale
        self.register_buffer("table", torch.as_tensor(prm.species_table()))
        nin = 2 + 2 * self.table.shape[1] + (2 if env else 0)
        self.nu = IU.shape[1]
        self.net = nn.Sequential(nn.Linear(nin, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 2 * self.nu + 2 * NK * NK))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def tables(self, fr):
        """a, b (n, n, NK, NK) symmetric tables of the ordered pairs; c, t (n, n, NK, NK) with c[j, i] = c[i, j]^T."""
        n, w = fr["n"], fr["w"]
        eye = torch.eye(n, dtype=torch.bool)
        wo = w * (~eye)
        x = [((torch.log10(w.clamp(min=1e-30)) + 3.0) / 3.0)[..., None], torch.asinh(fr["e"] / 0.1)[..., None],
             self.table[fr["species"]][:, None, :].expand(n, n, -1), self.table[fr["species"]][None, :, :].expand(n, n, -1)]
        if self.env:
            third = wo.sum(1, keepdim=True) - wo                      # overlap of i with everything but j
            x += [torch.tanh(third / self.wscale / 10.0)[..., None], torch.tanh(third.T / self.wscale / 10.0)[..., None]]
        out = self.cap * torch.tanh(self.net(torch.cat(x, -1)) / self.cap)
        sym = lambda v: _sym_table(v)
        a, b = sym(out[..., :self.nu]), sym(out[..., self.nu:2 * self.nu])
        c = out[..., 2 * self.nu:2 * self.nu + NK * NK].reshape(n, n, NK, NK)
        t = out[..., 2 * self.nu + NK * NK:].reshape(n, n, NK, NK)
        c = 0.5 * (c + c.permute(1, 0, 3, 2))
        t = 0.5 * (t + t.permute(1, 0, 3, 2)) * overlap_switch(w.clamp(min=1e-30))[..., None, None]
        return a, b, c, t

    def forward(self, fr):
        a, b, c, t = self.tables(fr)
        gk, site, n = fr["gk"], fr["site"], fr["n"]
        K = fr["K0"]
        # on-site: factor of block (kind m, kind n) of the pair (i <- j); the blocks of Ges[i, j] live on site i
        fa = a[:, :, gk][:, :, :, gk]                                  # (n, n, N, N)
        fb = b[:, :, gk][:, :, :, gk]
        mask = (~torch.eye(n, dtype=torch.bool)).to(K.dtype)[:, :, None, None]
        K = K + (mask * ((1 + fa) * fr["Ges"] + (1 + fb) * fr["Gao"])).sum((0, 1))
        # between sites: element (m on site i, n on site j) gets c[i, j, kind m, kind n]
        fc = c[site[:, None], site[None, :], gk[:, None], gk[None, :]]
        ft = t[site[:, None], site[None, :], gk[:, None], gk[None, :]]
        return K + (1 + fc) * fr["Goff"] + ft * fr["Tm"]


def _sym_table(v):
    M = torch.zeros(*v.shape[:-1], NK, NK, dtype=v.dtype)
    M[..., IU[0], IU[1]] = v
    return M + M.transpose(-1, -2) - torch.diag_embed(torch.diagonal(M, dim1=-2, dim2=-1))


def e4(K, d):
    return -0.5 * d @ torch.linalg.solve(K, d) * KJ


def losses(model, fr):
    K = model(fr)
    D = fr["Li"] @ (K - fr["K4"]) @ fr["Li"].T
    return (D * D).sum() / fr["n"], (e4(K, fr["d"]) - fr["e4"]) ** 2 / fr["n"] ** 2


def evaluate(model, frames):
    rows = []
    with torch.no_grad():
        for fr in frames:
            K = model(fr)
            base = fr["K0"] + (fr["Ges"] + fr["Gao"]).sum((0, 1)) * 1.0
            n = fr["n"]
            mask = (~torch.eye(n, dtype=torch.bool)).to(K.dtype)[:, :, None, None]
            Kao = fr["K0"] + (mask * (fr["Ges"] + fr["Gao"])).sum((0, 1)) + fr["Goff"]
            nrm = lambda M: float(torch.linalg.norm(fr["Li"] @ M @ fr["Li"].T))
            ev = lambda M: float(torch.linalg.eigvalsh(fr["Li"] @ M @ fr["Li"].T).min())
            rows.append(dict(name=fr["name"], n=n, exact=fr["e4"], learned=float(e4(K, fr["d"])), allorder=float(e4(Kao, fr["d"])),
                             eslike=float(e4(fr["K0"] + fr["G1"], fr["d"])), noG=float(e4(fr["K0"], fr["d"])),
                             m_learned=nrm(K - fr["K4"]), m_allorder=nrm(Kao - fr["K4"]), m_eslike=nrm(fr["K0"] + fr["G1"] - fr["K4"]),
                             m_G=nrm(fr["K4"] - fr["K0"]), low_exact=ev(fr["K4"]), low_learned=ev(K), like=_like(fr)))
    return rows


def _like(fr):
    q = fr["q"]
    return bool(any(q[i] * q[j] > 0 for i in range(len(q)) for j in range(i)))


def summary(rows, tag, log):
    out = {}
    groups = [("pairs, opposite charge", lambda r: r["n"] == 2 and not r["like"]), ("pairs, like charge", lambda r: r["n"] == 2 and r["like"]),
              ("3 ions", lambda r: r["n"] == 3), ("4 ions", lambda r: r["n"] == 4), ("5-6 ions", lambda r: r["n"] >= 5)]
    for name, sel in groups:
        R = [r for r in rows if sel(r)]
        if not R:
            continue
        f = lambda k: (float(np.mean([abs(r[k] - r["exact"]) for r in R])), float(np.max([abs(r[k] - r["exact"]) for r in R])))
        m = lambda k: float(np.sqrt(sum(r[k] ** 2 for r in R) / sum(r["m_G"] ** 2 for r in R)))
        out[name] = {"frames": len(R), "energy error, learned": f("learned"), "all-order static": f("allorder"), "es-like": f("eslike"), "no G": f("noG"),
                     "matrix error / |G|: learned": m("m_learned"), "all-order static ": m("m_allorder"), "es-like ": m("m_eslike"),
                     "lowest eigenvalue, worst (learned, exact)": (min(r["low_learned"] for r in R), min(r["low_exact"] for r in R))}
        o = out[name]
        log(f"  {tag:5s} {name:24s} ({len(R):3d})  energy error mean / max, kJ/mol: learned {o['energy error, learned'][0]:.2f} / {o['energy error, learned'][1]:.2f}   "
            f"all-order static {o['all-order static'][0]:.2f} / {o['all-order static'][1]:.2f}   es-like {o['es-like'][0]:.2f} / {o['es-like'][1]:.2f}   "
            f"| matrix error / |G|: {o['matrix error / |G|: learned']:.2f}, {o['all-order static ']:.2f}, {o['es-like ']:.2f}   "
            f"| lowest eigenvalue {o['lowest eigenvalue, worst (learned, exact)'][0]:.3f} (exact {o['lowest eigenvalue, worst (learned, exact)'][1]:.3f})")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="runs/pieces_g/train")
    ap.add_argument("--k4", default="runs/train_k4")
    ap.add_argument("--test", default="runs/pieces_t/e2e4")
    ap.add_argument("--test-k4", default="runs/cluster_k4")
    ap.add_argument("--cap", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=3000)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--energy-weight", type=float, default=1.0)
    ap.add_argument("--no-env", action="store_true")
    ap.add_argument("--max-train-sites", type=int, default=99)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/g_learn")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    tag = ("noenv" if a.no_env else "env") + f"_cap{a.cap:g}" + (f"_max{a.max_train_sites}" if a.max_train_sites < 99 else "")
    logf = open(f"{a.out}/log_{tag}.txt", "w")

    def log(s):
        print(s, flush=True)
        logf.write(s + "\n")
        logf.flush()

    torch.manual_seed(a.seed)
    allf = load(a.train, a.k4)
    rng = np.random.default_rng(a.seed)
    perm = rng.permutation(len(allf))
    nval = max(len(allf) // 6, 1)
    val = [allf[i] for i in perm[:nval]]
    train = [allf[i] for i in perm[nval:] if allf[i]["n"] <= a.max_train_sites]
    test = load(a.test, a.test_k4)
    cnt = lambda fs: {n: sum(1 for f in fs if f["n"] == n) for n in sorted({f["n"] for f in fs})}
    log(f"train {cnt(train)}  validation {cnt(val)}  test {cnt(test)}")
    model = StiffnessNet(cap=a.cap, env=not a.no_env).double()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    best, best_state = 1e99, None
    for ep in range(a.epochs + 1):
        if ep % 250 == 0:
            model.eval()
            with torch.no_grad():
                v = [losses(model, fr) for fr in val]
                vm, ve = float(sum(x[0] for x in v) / len(v)), float(sum(x[1] for x in v) / len(v))
            if vm + a.energy_weight * ve < best:
                best, best_state = vm + a.energy_weight * ve, {k: x.clone() for k, x in model.state_dict().items()}
            log(f"epoch {ep:5d}  validation: matrix {vm:.4e}  energy^2 per ion^2 {ve:.4e}")
            model.train()
        if ep == a.epochs:
            break
        opt.zero_grad()
        tot = 0.0
        for fr in train:
            lm, le = losses(model, fr)
            tot = tot + lm + a.energy_weight * le
        (tot / len(train)).backward()
        opt.step()
        sched.step()
    model.load_state_dict(best_state)
    model.eval()
    res = {"train": summary(evaluate(model, train), "train", log), "validation": summary(evaluate(model, val), "val", log)}
    rows = evaluate(model, test)
    res["test"] = summary(rows, "test", log)
    res["test rows"] = rows
    torch.save({"state": model.state_dict(), "cap": a.cap, "env": not a.no_env}, f"{a.out}/model_{tag}.pt")
    json.dump(res, open(f"{a.out}/results_{tag}.json", "w"), indent=1)
