"""Train the molecular cmm cluster model (:class:`rsfff.ff.mcmm.McmmModel`) on cluster frames, from one config file.

    python -m rsfff.train.mcmm CONFIG.toml [--set train.epochs=50 model.latent=8 ...]

    [model]   fragment (the stage-1 bonded model.pt), sites (the stage-0c site table json), and any field of
              :class:`rsfff.ff.mcmm.McmmConfig`
    [data]    train (extxyz files or glob patterns), test (the same; never trained on, reported), val_fraction,
              root (relative paths), stats_frames (frames for the channel scales), max_per_file (0: all; a random
              subset per training file otherwise)
    [loss]    weights: elst, pauli, disp, pol, ct (the ALMO-EDA terms, each its own loss), energy, forces, dipole,
              quadrupole; residual scales: sigma_eda [kJ/mol per molecule] + rel_eda * |label| per molecule,
              sigma_energy [kJ/mol per molecule], sigma_force [kJ/mol/A], sigma_dipole [e bohr per sqrt(molecule)],
              sigma_quadrupole [e bohr^2 per sqrt(molecule)]
    [train]   out, epochs, atoms_per_batch, lr, seed, log_every

Every EDA term is compared on its own, so POL (the coupled solve's relaxation, with the Pauli energy of the polarized
density in it) and CT (the environment-shifted bonded energy) are fitted separately. The energy target is the
interaction energy, E - sum of the isolated molecules at their cluster geometries, where the frame has the fragment
energies, and the total energy otherwise (the frozen fragment model reproduces the monomers to ~0.01 kcal/mol).
A quantity counts only the frames that carry its label. Outputs in ``train.out``: model.pt (best validation loss),
metrics.json (per file: mean absolute error per molecule of each term, the energy, forces and moments, for the
validation and test frames), log.csv.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import time
from dataclasses import asdict, fields
from pathlib import Path

import numpy as np
import torch

from ..ff.mcmm import EDA_TERMS, McmmConfig, McmmModel, SiteTable, collate_clusters, load_fragment_model, read_clusters
from ..ff.units import BOHR_ANG

KJ = 2625.499639

DEFAULTS = {
    "model": {"fragment": "", "sites": "", **{f.name: f.default for f in fields(McmmConfig)}},
    "data": {"train": [], "test": [], "val_fraction": 0.1, "root": ".", "stats_frames": 400, "max_per_file": 0},
    "loss": {"elst": 1.0, "pauli": 1.0, "disp": 1.0, "pol": 1.0, "ct": 1.0, "energy": 1.0, "forces": 1.0,
             "dipole": 0.1, "quadrupole": 0.1, "sigma_eda": 0.2, "rel_eda": 0.03, "sigma_energy": 0.2,
             "sigma_force": 4.0, "sigma_dipole": 0.02, "sigma_quadrupole": 0.1},
    "train": {"out": "output/mcmm", "epochs": 50, "atoms_per_batch": 600, "lr": 1e-3, "seed": 0, "log_every": 1},
}


def load_config(path, overrides=()):
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    raw = tomllib.loads(Path(path).read_text())
    for item in overrides:
        k, v = item.split("=", 1)
        table, key = k.split(".", 1)
        try:
            v = json.loads(v)
        except json.JSONDecodeError:
            pass
        raw.setdefault(table, {})[key] = v
    run = {}
    for table, default in DEFAULTS.items():
        given = raw.get(table, {})
        unknown = [k for k in given if k not in default]
        if unknown:
            raise ValueError(f"[{table}]: unknown keys {unknown}; known: {list(default)}")
        run[table] = {**default, **given}
    return run


def expand(root: Path, patterns) -> list[Path]:
    out = []
    for p in patterns:
        hits = sorted(glob.glob(str(root / p)))
        if not hits:
            raise FileNotFoundError(f"no files match {p!r} under {root}")
        out += [Path(h) for h in hits]
    return out


def batches(frames, atoms_per_batch, order=None):
    order = range(len(frames)) if order is None else order
    cur, n = [], 0
    for k in order:
        a = frames[k].n_atoms
        if cur and n + a > atoms_per_batch:
            yield cur
            cur, n = [], 0
        cur.append(frames[k])
        n += a
    if cur:
        yield cur


def n_mol_of(cb):
    return torch.bincount(cb.frame_of_mol, minlength=cb.n_frames).to(cb.positions.dtype)


def residuals(model, cb, create_graph, L):
    """{quantity: (per-frame or per-component residual in sigma units)}, the model output, and the forces."""
    e, f, out = model.energy_forces(cb, create_graph=create_graph)
    nm = n_mol_of(cb)
    res = {}
    for term in EDA_TERMS:
        lab = cb.eda.get(term)
        if lab is None:
            continue
        have = ~torch.isnan(lab)
        if bool(have.any()):
            pred, ref = out["terms"][term][have] / nm[have] * KJ, lab[have] / nm[have] * KJ
            res[term] = (pred - ref) / (L["sigma_eda"] + L["rel_eda"] * ref.abs())
    if cb.energy is not None:
        if cb.fragment_energies is not None and not bool(torch.isnan(cb.fragment_energies).any()):
            ref = cb.energy - torch.zeros(cb.n_frames, dtype=e.dtype).index_add(0, cb.frame_of_mol, cb.fragment_energies)
            pred = out["interaction"]
        else:
            ref, pred = cb.energy, e
        res["energy"] = (pred - ref) / nm * KJ / L["sigma_energy"]
    if cb.forces is not None:
        res["forces"] = ((f - cb.forces) * KJ / BOHR_ANG / L["sigma_force"]).reshape(-1)
    for key, lab_key in (("dipole", "dipole"), ("quadrupole", "second_moment")):
        lab = getattr(cb, lab_key)
        if lab is None:
            continue
        have = ~torch.isnan(lab.reshape(cb.n_frames, -1)[:, 0])
        if bool(have.any()):
            pred = out["dipole" if key == "dipole" else "second_moment"][have]
            scale = nm[have].sqrt().reshape(-1, *([1] * (pred.dim() - 1)))
            res[key] = ((pred - lab[have]) / scale / L[f"sigma_{key}"]).reshape(-1)
    return res, out, f


def loss_of(res, L):
    return sum(L[k] * (r ** 2).mean() for k, r in res.items() if L.get(k, 0) > 0)


@torch.no_grad()
def errors(model, frames, atoms_per_batch) -> dict:
    """Mean absolute errors: EDA terms and energy per molecule (kJ/mol), forces rms (kJ/mol/A), moments rms."""
    acc, n = {}, {}
    nonconv = 0
    for chunk in batches(frames, atoms_per_batch):
        cb = collate_clusters(chunk)
        with torch.enable_grad():
            e, f, out = model.energy_forces(cb)
        nonconv += int((~out["solver"][1]).sum())
        nm = n_mol_of(cb)
        add = lambda k, v: (acc.__setitem__(k, acc.get(k, 0.0) + float(v.sum())), n.__setitem__(k, n.get(k, 0) + v.numel()))
        for term in EDA_TERMS:
            lab = cb.eda.get(term)
            if lab is not None and bool((~torch.isnan(lab)).any()):
                h = ~torch.isnan(lab)
                add(term, ((out["terms"][term][h] - lab[h]) / nm[h] * KJ).abs())
                add(term + "_label", (lab[h] / nm[h] * KJ).abs())
        if cb.energy is not None:
            if cb.fragment_energies is not None and not bool(torch.isnan(cb.fragment_energies).any()):
                ref = cb.energy - torch.zeros(cb.n_frames, dtype=e.dtype).index_add(0, cb.frame_of_mol, cb.fragment_energies)
                add("interaction", ((out["interaction"] - ref) / nm * KJ).abs())
            else:
                add("energy", ((e - cb.energy) / nm * KJ).abs())
        if cb.forces is not None:
            add("forces_sq", ((f.detach() - cb.forces) * KJ / BOHR_ANG) ** 2)
        if cb.dipole is not None:
            h = ~torch.isnan(cb.dipole[:, 0])
            add("dipole_sq", (out["dipole"][h] - cb.dipole[h]) ** 2)
    out = {k: acc[k] / n[k] for k in acc}
    for k in [k for k in out if k.endswith("_sq")]:
        out[k[:-3] + "_rms"] = math.sqrt(out.pop(k))
    out["frames"] = len(frames)
    out["unconverged"] = nonconv
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], metavar="table.key=value")
    args = ap.parse_args(argv)
    run = load_config(args.config, args.set)
    M, D, L, T = run["model"], run["data"], run["loss"], run["train"]
    root = Path(D["root"])
    torch.manual_seed(int(T["seed"]))
    rng = np.random.default_rng(int(T["seed"]))

    files = expand(root, D["train"])
    train, val = [], {}
    for p in files:
        fr = read_clusters(p)
        if int(D["max_per_file"]):
            fr = [fr[i] for i in rng.permutation(len(fr))[: int(D["max_per_file"])]]
        perm = rng.permutation(len(fr))
        n_val = int(round(D["val_fraction"] * len(fr))) if len(fr) > 1 else 0
        val[p.stem] = [fr[i] for i in perm[:n_val]]
        train += [fr[i] for i in perm[n_val:]]
    test = {p.stem: read_clusters(p) for p in expand(root, D["test"])} if D["test"] else {}
    val_all = [c for v in val.values() for c in v]

    cfg = McmmConfig(**{k: M[k] for k in (f.name for f in fields(McmmConfig))})
    model = McmmModel(load_fragment_model(root / M["fragment"]), SiteTable(root / M["sites"]), cfg)
    model.set_statistics(collate_clusters([train[i] for i in rng.permutation(len(train))[: int(D["stats_frames"])]]))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=float(T["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(int(T["epochs"]), 1))
    out_dir = Path(T["out"])
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(train)} training and {len(val_all)} validation frames from {len(files)} files; "
          f"{sum(len(v) for v in test.values())} test frames; {sum(p.numel() for p in params)} trained parameters", flush=True)

    def val_loss():
        tot, n = 0.0, 0
        for chunk in batches(val_all, int(T["atoms_per_batch"])):
            cb = collate_clusters(chunk)
            res, _, _ = residuals(model, cb, False, L)
            tot += float(loss_of(res, L).detach()) * cb.n_frames
            n += cb.n_frames
        return tot / max(n, 1)

    def save():
        torch.save({"model": {k: (v if not isinstance(v, Path) else str(v)) for k, v in M.items()},
                    "config": asdict(cfg), "state": model.state_dict()}, out_dir / "model.pt")

    best, log, t0 = math.inf, [], time.time()
    order = np.arange(len(train))
    for epoch in range(1, int(T["epochs"]) + 1):
        rng.shuffle(order)
        tot, nf, parts = 0.0, 0, {}
        for chunk in batches(train, int(T["atoms_per_batch"]), order):
            cb = collate_clusters(chunk)
            opt.zero_grad()
            res, _, _ = residuals(model, cb, True, L)
            loss = loss_of(res, L)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            opt.step()
            tot += float(loss.detach()) * cb.n_frames
            nf += cb.n_frames
            for k, r in res.items():
                parts[k] = parts.get(k, 0.0) + float((r.detach() ** 2).mean()) * cb.n_frames
        sched.step()
        v = val_loss() if val_all else tot / nf
        log.append((epoch, tot / nf, v))
        if v < best:
            best = v
            save()
        if epoch % int(T["log_every"]) == 0 or epoch == 1:
            comp = "  ".join(f"{k} {math.sqrt(p / nf):.2f}" for k, p in sorted(parts.items()))
            print(f"epoch {epoch:4d}  train {tot / nf:9.3f}  val {v:9.3f}  best {best:9.3f}  {time.time() - t0:6.0f} s  "
                  f"[rms sigma: {comp}]", flush=True)
    if int(T["epochs"]) > 0:
        model.load_state_dict(torch.load(out_dir / "model.pt", weights_only=False)["state"])
    with open(out_dir / "log.csv", "w", newline="") as fh:
        csv.writer(fh).writerows([("epoch", "train", "val"), *log])
    ab = int(T["atoms_per_batch"])
    report = {"validation": {k: errors(model, v, ab) for k, v in val.items() if v},
              "test": {k: errors(model, v, ab) for k, v in test.items()}}
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
