"""The cmm hierarchy's reference levels behind ChemLab's worker protocol: the ``qc.hierarchy`` job.

    python -m rsfff.qcgen.hierarchy_worker run WORKDIR

Runs ``scripts/hierarchy/hierarchy.py`` (found at ``$RSFFF_SCRIPTS/hierarchy/hierarchy.py``) on one geometry:

- ``in/geometry``: an (ext)xyz frame; its first frame is the system.
- ``in/config`` (optional): a hierarchy TOML whose [method], [site], [modes], [levels] (and [[fragment]]) are taken;
  its [system] and [output] are replaced. Without ``backend`` in [method], hierarchy.py runs its legacy path (CPU,
  exact integrals, no VV10): name it (``backend = "auto"``) for gpu4pyscf.
- fragments: when the config names none, molecules are perceived for water / hydronium / hydroxide clusters,
  each H with its nearest O, the charge = (number of H) - 2.
- settings: ``modes`` (comma-separated probes of the collective modes; the site space stays the config's), ``xc``, ``basis``,
  ``set`` (``section.key=value`` overrides separated by ';'), ``check``.

Outputs: ``out/arrays.npz`` and ``out/summary.json`` (hierarchy.py's ``<prefix>.npz`` / ``.json``), ``out/run.log``,
``out/config.toml`` (the config as run).
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import numpy as np


def _settings(workdir: Path) -> dict:
    p = workdir / "in" / "settings"
    if not p.exists():
        return {}
    out = {}

    def flat(d):
        for k, v in d.items():
            if isinstance(v, dict):
                flat(v)
            else:
                out[k] = v

    flat(json.loads(p.read_text()))
    return out


def _hierarchy_module():
    root = os.environ.get("RSFFF_SCRIPTS") or str(Path(__file__).resolve().parents[2] / "scripts")
    path = Path(root) / "hierarchy" / "hierarchy.py"
    if not path.exists():
        raise FileNotFoundError(f"qc.hierarchy: no {path} (RSFFF_SCRIPTS)")
    spec = importlib.util.spec_from_file_location("rsfff_hierarchy_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def read_xyz(path):
    """[(symbol, (x, y, z))] of the first frame of an (ext)xyz file, Angstrom."""
    lines = Path(path).read_text().splitlines()
    n = int(lines[0].split()[0])
    head = lines[1]
    off = 1                                  # plain xyz: symbol x y z
    if "Properties=" in head:
        cols = head.split("Properties=", 1)[1].split()[0].strip('"').split(":")
        off = 0
        for name, _, w in zip(cols[0::3], cols[1::3], cols[2::3]):
            if name == "pos":
                break
            off += int(w)
    atoms = []
    for ln in lines[2:2 + n]:
        w = ln.split()
        atoms.append((w[0], tuple(float(x) for x in w[off:off + 3])))
    return atoms


def water_fragments(atoms):
    """Molecules of a water / hydronium / hydroxide cluster: each H with its nearest O."""
    sym = [a[0] for a in atoms]
    pos = np.array([a[1] for a in atoms])
    ox = [i for i, s in enumerate(sym) if s == "O"]
    if not ox or any(s not in ("O", "H") for s in sym):
        raise ValueError("qc.hierarchy: fragments are perceived only for O/H clusters; name them in the config")
    members = {o: [o] for o in ox}
    for i, s in enumerate(sym):
        if s == "H":
            o = ox[int(np.argmin(np.linalg.norm(pos[ox] - pos[i], axis=1)))]
            members[o].append(i)
    frags = []
    for o in ox:
        nh = len(members[o]) - 1
        if nh not in (1, 2, 3):
            raise ValueError(f"qc.hierarchy: O {o} has {nh} hydrogens")
        frags.append({"atoms": sorted(members[o]), "charge": nh - 2})
    return frags


def _toml_value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return repr(v)
    if isinstance(v, str):
        return json.dumps(v)
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_toml_value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{json.dumps(k) if not k.isidentifier() else k} = {_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def write_config(cfg, path):
    """A hierarchy config as TOML (the record of what ran; the run itself takes the dict)."""
    lines = []
    for sec, body in cfg.items():
        if sec == "fragment":
            continue
        lines.append(f"[{sec}]")
        for k, v in body.items():
            lines.append(f"{json.dumps(k) if not k.isidentifier() else k} = {_toml_value(v)}")
        lines.append("")
    for f in cfg.get("fragment", []):
        lines += ["[[fragment]]", f"atoms = {_toml_value(f['atoms'])}", f"charge = {f['charge']}", ""]
    Path(path).write_text("\n".join(lines))


def run_job(workdir) -> int:
    import tomllib

    workdir = Path(workdir).resolve()
    out = workdir / "out"
    out.mkdir(exist_ok=True)
    s = _settings(workdir)
    geom = workdir / "in" / "geometry"
    if not geom.exists():
        raise ValueError("qc.hierarchy: no geometry input")
    hier = _hierarchy_module()
    user = {}
    if (workdir / "in" / "config").exists():
        user = tomllib.loads((workdir / "in" / "config").read_text())
    for k in ("system", "output"):
        user.pop(k, None)
    atoms = read_xyz(geom)
    frags = user.pop("fragment", None) or water_fragments(atoms)
    cfg = hier.deep_update(hier.DEFAULTS, user)
    cfg["fragment"] = frags
    cfg["system"] = {"atoms": "\n".join(f"{a} {x:.10f} {y:.10f} {z:.10f}" for a, (x, y, z) in atoms),
                     "xyz": "", "unit": "angstrom"}
    if s.get("xc"):
        cfg["method"]["xc"] = str(s["xc"])
    if s.get("basis"):
        cfg["method"]["basis"] = str(s["basis"])
    modes = [m.strip() for m in str(s.get("modes") or "").split(",") if m.strip()]
    if modes:                      # the collective modes only: the site space (level 3) stays the config's
        cfg["modes"]["probes"] = modes
    for item in [x.strip() for x in str(s.get("set") or "").split(";") if x.strip()]:
        key, val = item.split("=", 1)
        sec, name = key.strip().split(".", 1)
        cfg[sec][name] = tomllib.loads(f"x = {val}")["x"]
    cfg["output"] = {**cfg["output"], "prefix": str(workdir / "result")}
    write_config(cfg, out / "config.toml")
    t0 = time.time()
    with open(out / "run.log", "w") as fh, redirect_stdout(fh), redirect_stderr(fh):
        print(f"qc.hierarchy: {len(atoms)} atoms, fragments {frags}", flush=True)
        hier.run(cfg, check=bool(s.get("check", False)))
    os.replace(workdir / "result.npz", out / "arrays.npz")
    os.replace(workdir / "result.json", out / "summary.json")
    summ = json.loads((out / "summary.json").read_text())
    report = {"hierarchy.energies": summ.get("energies_kjmol", {}),
              "hierarchy.ledger": summ.get("ledger", {}),
              "hierarchy.fragments": len(frags), "hierarchy.nao": summ.get("nao", 0),
              "hierarchy.modes": ",".join(cfg["modes"]["probes"]), "hierarchy.method": f"{cfg['method']['xc']}/{cfg['method']['basis']}",
              "hierarchy.wall_s": round(time.time() - t0, 1)}
    (workdir / "report.json").write_text(json.dumps({"data": report}, default=float))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["run"], ["verify"]) and len(argv) == 2:
        try:
            return run_job(argv[1])
        except Exception as exc:  # the protocol: a nonzero exit and the reason on stderr
            traceback.print_exc()
            sys.stderr.write(f"rsfff.qcgen.hierarchy_worker: {exc}\n")
            return 1
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
