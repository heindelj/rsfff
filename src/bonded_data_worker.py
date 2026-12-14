"""The bonded model's reference data behind ChemLab's worker protocol: the ``label.bonded`` job.

    python -m rsfff.bonded_data_worker run WORKDIR

One stage of :mod:`rsfff.bonded_data` per job, picked by the ``task`` setting:

``reference``  optimize one species (``species``, built in, or the ``geometries`` input's first frame with
               ``name``), label it with the Hessian; ``out/data.extxyz`` is the ``<name>_opt.xyz`` frame.
``sample``     Wigner samples (``wigner``, ``temperature``) and the rigid scans (``scans``) of a reference frame
               (the ``geometries`` input); no electronic structure.
``label``      every label of :func:`rsfff.bonded_data.label_frame` for every frame of ``geometries``
               (``fields``, ``field_gradient``, ``raman``, ``hessian``, ``esp``), ``workers`` frames at a time.
               With ``augment`` the input frames are already labelled: only the groups they lack are computed
               and the rest of each frame is kept (``raman`` on 0b-style frames: dalpha/dR alone).

Outputs: ``out/data.extxyz`` and ``out/run.log`` (and ``out/esp.npz`` with ``esp``). The report carries the frame
count, the frames with a positive HOMO and the wall time.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import time
import traceback
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

TASKS = ("reference", "sample", "label")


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


def run_job(workdir) -> int:
    from rsfff import bonded_data as bd

    workdir = Path(workdir).resolve()
    out = workdir / "out"
    out.mkdir(exist_ok=True)
    s = _settings(workdir)
    task = str(s.get("task") or "label")
    if task not in TASKS:
        raise ValueError(f"label.bonded: task {task!r} not in {TASKS}")
    geoms = workdir / "in" / "geometries"
    data = out / "data.extxyz"
    level_kw = {"xc": str(s.get("xc") or "wb97m-v"), "basis": str(s.get("basis") or "def2-tzvpd"),
                "grid": (int(s.get("grid_radial", 99)), int(s.get("grid_angular", 590))),
                "backend": str(s.get("backend") or "gpu4pyscf"), "analytic_hessian": bool(s.get("analytic_hessian", False))}
    flags = {"fields": bool(s.get("fields", True)), "raman": bool(s.get("raman", False)),
             "field_gradient": bool(s.get("field_gradient", True)), "hessian": bool(s.get("hessian", False)),
             "esp": bool(s.get("esp", False)), "f": float(s.get("field", 0.002)), "g": float(s.get("gradient", 0.002))}
    method = f"{level_kw['xc']}/{level_kw['basis']}"
    workers = int(s.get("workers", 1))
    gpus = int(s.get("gpus", 1))
    threads = int(s.get("threads", 0)) or None
    t0 = time.time()
    with open(out / "run.log", "w") as fh, redirect_stdout(fh), redirect_stderr(fh):
        print(f"label.bonded {task}: {json.dumps(s, sort_keys=True)}", flush=True)
        if task == "reference":
            scratch = workdir / "reference"
            scratch.mkdir(exist_ok=True)
            kw = {**level_kw, "threads": threads}
            if geoms.exists():
                xyz = workdir / "geometries.xyz"
                if not xyz.exists():
                    xyz.symlink_to(geoms)
                name = str(s.get("name") or "molecule")
                path = bd.reference(name, kw, scratch, flags, str(xyz), int(s.get("charge", 0)),
                                    int(s.get("multiplicity", 1)), method)
            else:
                name = str(s.get("species") or "")
                if name not in bd.SPECIES:
                    raise ValueError(f"label.bonded reference: species {name!r} is not built in ({' '.join(bd.SPECIES)}) "
                                     "and there is no geometries input")
                path = bd.reference(name, kw, scratch, flags, method=method)
            shutil.copyfile(path, data)
            esp = Path(str(path).rsplit(".", 1)[0] + ".esp.npz")
        else:
            if not geoms.exists():
                raise ValueError(f"label.bonded {task}: no geometries input")
            if task == "sample":
                bd.sample(geoms, data, int(s.get("wigner", 400)), float(s.get("temperature", 600.0)),
                          bool(s.get("classical", False)), bool(s.get("scans", True)),
                          (float(s.get("stretch_min", 0.75)), float(s.get("stretch_max", 1.6))),
                          float(s.get("bend", 35.0)), int(s.get("points", 13)), int(s.get("seed", 0)))
            else:
                # resumable: the per-frame parts live beside the output in the workdir
                bd.label_file(geoms, workdir / "labels.extxyz", level_kw, flags, workers, threads, method, gpus,
                              bool(s.get("augment", False)))
                shutil.copyfile(workdir / "labels.extxyz", data)
            esp = workdir / "labels.esp.npz"
        if esp.exists():
            shutil.copyfile(esp, out / "esp.npz")
    frames = bd.read_frames(data)
    unbound = sum(float(fr["info"].get("homo", "-1")) > 0 for fr in frames)
    report = {"bonded.task": task, "bonded.frames": len(frames), "bonded.unbound": int(unbound),
              "bonded.method": method if task != "sample" else "", "bonded.wall_s": round(time.time() - t0, 1)}
    (workdir / "report.json").write_text(json.dumps({"data": report}))
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] in (["run"], ["verify"]) and len(argv) == 2:
        try:
            return run_job(argv[1])
        except Exception as exc:  # the protocol: a nonzero exit and the reason on stderr
            traceback.print_exc()
            sys.stderr.write(f"rsfff.bonded_data_worker: {exc}\n")
            return 1
    sys.stderr.write(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
