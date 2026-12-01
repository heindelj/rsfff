#!/usr/bin/env python3
"""Shell fits of the frozen density and of the mode densities of every species, in the form cmm uses.

    python shell_fits.py species_wb97mv_tzvpd_m22i --set m22i --table <ions_salts8_site.json> [--out shell_fits]

Frozen density: point charge Z_eff + Slater shells n_t b_t^3 / (8 pi) e^{-b_t r}. For species in the cmm table the
table's shells are taken as they are (density fit, claude/qm_embedding_nine_ions.md); for the others (noble gases)
ln n(r) is fitted on the valence window with free populations, as in that note.

Mode densities: a mode of rank L carries the density u(r) C_Lm(direction) per unit moment (C_Lm the Racah-normalized
real harmonic of its probe). Each u is written through a spherical parent on the shell exponents,

    g(r) = sum_t sum_{k=0..3} w_tk N_k r^k e^{-b_t r},   N_k = b^(k+3) / (4 pi (k+2)!)      (each term has unit charge)

    dipole       u = -g'                         sum w = 1;  with an r^2 x mode also sum w <r^2> = 0
    r^2 x        u = -g'                         sum w = 0,  sum w <r^2> = 3/5      (trace of the third moment)
    quadrupole   u = (g'' - g'/r) / 3            sum w = 1
    octupole     u = -r^3 (1/r d/dr)^3 g / 15    sum w = 1
    breathing    u = g                           sum w = 0,  sum w <r^2> = 1

so that every Coulomb integral between modes, shells and nuclei is a derivative of the Coulomb integral between two
spherical Slater functions. The fit is in the amplitude metric int (u - u_fit)^2 / n r^2 dr, n the shell density
(cmm_site_table.py). Reported per mode: the residual and the Coulomb self-energy of the fit against the exact one;
per rank, the stability certificate (Coulomb self-interaction against the on-site stiffness; below 1). Each
mode is also fitted with one more exponent of its own (`parent_free`), for species whose response does not sit on
the exponents of the frozen density.

Writes <out>/shells.json (table), <out>/<symbol>.npz (r, n, u exact and fitted) and <out>/shell_fits.md.
"""
import argparse
import json
import math
import os

import numpy as np
from pyscf import dft
from scipy.integrate import cumulative_trapezoid as ctrapz
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares, minimize_scalar
from scipy.special import lpmv

import hierarchy as hy

BOHR = 0.529177210903
N_SHAPE = 4
RANK = {"dipole": 1, "r2dipole": 1, "quadrupole": 2, "octupole": 3, "breathing": 0}
# component used to extract the radial function, and its (L, m, cos/sin)
COMPONENT = {"x": (1, 1, "c"), "y": (1, 1, "s"), "z": (1, 0, "c"), "r2": (0, 0, "c"),
             "r2x": (1, 1, "c"), "r2y": (1, 1, "s"), "r2z": (1, 0, "c"),
             "q20": (2, 0, "c"), "q21c": (2, 1, "c"), "q21s": (2, 1, "s"), "q22c": (2, 2, "c"), "q22s": (2, 2, "s"),
             "q30": (3, 0, "c"), "q31c": (3, 1, "c"), "q31s": (3, 1, "s"), "q32c": (3, 2, "c"), "q32s": (3, 2, "s"),
             "q33c": (3, 3, "c"), "q33s": (3, 3, "s")}
# window radii (A): ionic radii as in the cmm shell fit; van der Waals radii for the noble gases
RADIUS = {"Li": 0.76, "Na": 1.02, "K": 1.38, "Rb": 1.52, "Cs": 1.67, "F": 1.33, "Cl": 1.81, "Br": 1.96, "I": 2.20,
          "He": 1.40, "Ne": 1.54, "Ar": 1.88, "Kr": 2.02, "Xe": 2.16}


def theta_lm(L, m, c):
    """Racah-normalized polar factor: C_Lm = theta_lm * {1 | sqrt2 cos m phi | sqrt2 sin m phi}."""
    return (-1) ** m * math.sqrt(math.factorial(L - m) / math.factorial(L + m)) * lpmv(m, L, c)


def harmonic(L, m, cs, x):
    r = np.linalg.norm(x, axis=1)
    c = x[:, 2] / r
    phi = np.arctan2(x[:, 1], x[:, 0])
    az = 1.0 if m == 0 else math.sqrt(2) * (np.cos(m * phi) if cs == "c" else np.sin(m * phi))
    return theta_lm(L, m, c) * az


def radial_grid(n=1600, rmin=1e-4, rmax=40.0):
    return np.geomspace(rmin, rmax, n)


def radial_functions(sp, cfg, r):
    """n(r) of the frozen density and {kind: u(r)} of the modes (mean over the components), with purity checks."""
    sym, charge = str(sp["symbol"]), int(sp["charge"])
    mol = hy.make_mol([(sym, (0.0, 0.0, 0.0))], {0}, charge, cfg)
    omega, wa = lebedev(146)
    pts = (r[:, None, None] * omega[None, :, :]).reshape(-1, 3)
    ao = mol.eval_gto("GTOval_sph", pts)
    dens = lambda D: np.einsum("pi,ij,pj->p", ao, D, ao).reshape(len(r), len(omega))
    n = dens(sp["density"]) @ wa
    out, checks = {}, {}
    per_kind = {}
    for lab, M in zip(sp["mode_label"], sp["mode_density"]):
        _, kind, comp = str(lab).split("/")
        L, m, cs = COMPONENT[comp]
        rho = dens(M + M.T)
        C = harmonic(L, m, cs, omega)
        u = (2 * L + 1) * (rho * C) @ wa
        impure = np.sqrt(np.sum(((rho - u[:, None] * C) ** 2) @ wa * r ** 2 * np.gradient(r))
                         / np.sum((rho ** 2) @ wa * r ** 2 * np.gradient(r)))
        per_kind.setdefault(kind, []).append(u)
        checks.setdefault(kind, {"impurity": 0.0})
        checks[kind]["impurity"] = max(checks[kind]["impurity"], float(impure))
    for kind, us in per_kind.items():
        us = np.array(us)
        if np.abs(us).max() < 1e-10:                 # the site space has no response of this rank (He: no d functions)
            checks.pop(kind)
            continue
        out[kind] = us.mean(0)
        checks[kind]["component_spread"] = float(np.abs(us - out[kind]).max() / np.abs(out[kind]).max())
    return n, out, checks


def lebedev(npts):
    """Directions and weights (summing to 1) of a Lebedev grid."""
    g = dft.gen_grid.MakeAngularGrid(npts)
    return g[:, :3].copy(), g[:, 3].copy()


def integ(r, f):
    return float(np.trapezoid(f, r))


def moments(r, u, L):
    """Moment of u(r) C_Lm against r^L C_Lm and against r^(L+2) C_Lm."""
    f = 4 * np.pi / (2 * L + 1)
    return f * integ(r, u * r ** (L + 2)), f * integ(r, u * r ** (L + 4))


def potential(r, u, L):
    """v(r) with the electrostatic potential of u(r) C_Lm equal to v(r) C_Lm."""
    a = ctrapz(u * r ** (L + 2), r, initial=0)
    b = -ctrapz((u * r ** (1 - L))[::-1], r[::-1], initial=0)[::-1]
    return (4 * np.pi / (2 * L + 1)) * (a / r ** (L + 1) + b * r ** L)


def self_coulomb(r, u, L):
    return (4 * np.pi / (2 * L + 1)) * integ(r, r * r * u * potential(r, u, L))


class Radial:
    """v(r) of a radial density u(r) of rank L, with asymptotic continuation."""

    def __init__(self, r, u, L):
        self.r, self.u, self.L = r, u, L
        self.v = potential(r, u, L)
        self.us = CubicSpline(np.log(r), u)
        self.vs = CubicSpline(np.log(r), self.v)

    def dens(self, x):
        out = self.us(np.log(np.clip(x, self.r[0], self.r[-1])))
        return np.where(x > self.r[-1], 0.0, out)

    def pot(self, x):
        xc = np.clip(x, self.r[0], self.r[-1])
        out = self.vs(np.log(xc))
        out = np.where(x > self.r[-1], self.v[-1] * (self.r[-1] / np.maximum(x, 1e-300)) ** (self.L + 1), out)
        return np.where(x < self.r[0], self.v[0] * (x / self.r[0]) ** self.L, out)


def penetration(a, b, Rs):
    """E_elst - q_a q_b / R of two spherical ions, each (Z, q, Radial of its electron density): Z_a s_b(R) + q_b s_a(R)
    - <n_a | s_b>, with s = N / r - v[n] the short-ranged part of the electron potential."""
    (Za, qa, fa), (Zb, qb, fb) = a, b
    r = fa.r
    sa = lambda x: (Za - qa) / np.maximum(x, 1e-300) - fa.pot(x)
    sb = lambda x: (Zb - qb) / np.maximum(x, 1e-300) - fb.pot(x)
    G = ctrapz(r * sb(r), r, initial=0)
    g = lambda x: np.interp(x, r, G)
    out = []
    for R in Rs:
        ov = 2 * np.pi / R * integ(r, r * fa.u * (g(r + R) - g(np.abs(r - R))))
        out.append(Za * sb(np.array([R]))[0] + qb * sa(np.array([R]))[0] - ov)
    return np.array(out)


def shell_density(shells, r):
    return sum(s["n"] * s["b"] ** 3 / (8 * np.pi) * np.exp(-s["b"] * r) for s in shells)


def fit_shells(sym, r, n, T, f=0.3, nlo=1e-5, nstart=12, seed=0):
    """ln n(r) on r >= f * radius, n >= nlo, T shells with free populations (shells9.py of the cmm shell fit)."""
    w = np.gradient(r)
    m = (r >= f * RADIUS[sym] / BOHR) & (n >= nlo)
    rm, wt = r[m], np.sqrt(w[m] / np.sum(w[m]))

    def res(p):
        model = sum(a * b ** 3 / (8 * np.pi) * np.exp(-b * rm) for a, b in zip(np.exp(p[T:]), np.exp(p[:T])))
        return wt * (np.log(model) - np.log(n[m]))
    rng = np.random.default_rng(seed)
    sols = []
    for _ in range(nstart):
        x0 = np.concatenate([np.log(np.sort(rng.uniform(0.8, 5.0, T))[::-1]), rng.normal(1.0, 1.0, T)])
        q = least_squares(res, x0, x_scale=0.3, max_nfev=400)
        b, a = np.exp(q.x[:T]), np.exp(q.x[T:])
        o = np.argsort(-b)
        sols.append((q.cost, a[o], b[o]))
    sols.sort(key=lambda z: z[0])
    best = sols[0]
    same = sum(1 for c, a, b in sols if np.max(np.abs(np.log(b / best[2]))) < 0.01 and np.max(np.abs(np.log(a / best[1]))) < 0.02)
    return [{"n": float(a), "b": float(b)} for a, b in zip(best[1], best[2])], float(math.sqrt(2 * best[0])), same


def ln_n_rms(sym, r, n, shells, f=0.3, nlo=1e-5):
    w = np.gradient(r)
    m = (r >= f * RADIUS[sym] / BOHR) & (n >= nlo)
    d = np.log(shell_density(shells, r[m])) - np.log(n[m])
    return float(np.sqrt(np.sum(w[m] * d * d) / np.sum(w[m])))


def parent_terms(shells, r):
    """g and its first three derivatives for every term N_k r^k e^{-b r}; also <r^2> of each term."""
    out = [[], [], [], []]
    r2 = []
    for sh in shells:
        b = sh["b"]
        e = np.exp(-b * r)
        for k in range(N_SHAPE):
            N = b ** (k + 3) / (4 * math.pi * math.factorial(k + 2))
            p = [np.zeros_like(r)] * 4
            # derivatives of r^k: coefficients k!/(k-j)! r^(k-j)
            pw = [math.factorial(k) / math.factorial(k - j) * r ** (k - j) if k >= j else np.zeros_like(r) for j in range(4)]
            d0 = pw[0]
            d1 = pw[1] - b * pw[0]
            d2 = pw[2] - 2 * b * pw[1] + b * b * pw[0]
            d3 = pw[3] - 3 * b * pw[2] + 3 * b * b * pw[1] - b ** 3 * pw[0]
            for i, d in enumerate((d0, d1, d2, d3)):
                out[i].append(N * d * e)
            r2.append((k + 4) * (k + 3) / b ** 2)
    return [np.array(o) for o in out], np.array(r2)


def mode_basis(kind, shells, r):
    (g, g1, g2, g3), r2 = parent_terms(shells, r)
    if kind in ("dipole", "r2dipole"):
        return -g1, r2
    if kind == "quadrupole":
        return (g2 - g1 / r) / 3.0, r2
    if kind == "octupole":
        return -(g3 - 3 * g2 / r + 3 * g1 / r ** 2) / 15.0, r2
    if kind == "breathing":
        return g, r2
    raise KeyError(kind)


def constraints(kind, r2, has_r2dipole):
    one = np.ones_like(r2)
    if kind == "dipole":
        return ([one, r2], [1.0, 0.0]) if has_r2dipole else ([one], [1.0])
    if kind == "r2dipole":
        return [one, r2], [0.0, 0.6]
    if kind == "breathing":
        return [one, r2], [0.0, 1.0]
    return [one], [1.0]


def constrained_fit(B, t, wt, rows, vals):
    A = (B * wt) @ B.T
    rhs = (B * wt) @ t
    n, nc = len(A), len(rows)
    M = np.zeros((n + nc, n + nc))
    M[:n, :n] = A
    for i, row in enumerate(rows):
        M[:n, n + i] = row
        M[n + i, :n] = row
    c = np.linalg.lstsq(M, np.concatenate([rhs, vals]), rcond=1e-13)[0][:n]
    res = c @ B - t
    return c, float(math.sqrt(np.sum(wt * res * res) / np.sum(wt * t * t)))


def pair_score(sym, Zval, charge, n, shells, Zeff, partners, r):
    """Weighted rms error (kJ/mol scale) of the penetration electrostatics with the candidate shells, over the pairs
    of this species with itself and with the partners {symbol: (exact triple, model triple)}; R from 0.75 of the
    sum of the radii to that sum + 2.5 A; weighting of the cmm shell fit (error / (|ref| / 10 + 1))."""
    exact = (Zval, charge, Radial(r, n, 0))
    model = (Zeff, charge, Radial(r, shell_density(shells, r), 0))
    pairs = {sym: (exact, model, RADIUS[sym])}
    pairs.update({k: (v[0], v[1], RADIUS[k]) for k, v in partners.items()})
    out = {}
    for k, (pe, pm, rad) in pairs.items():
        lo = 0.75 * (RADIUS[sym] + rad) / BOHR
        Rs = np.linspace(lo, (RADIUS[sym] + rad + 2.5) / BOHR, 14)
        ref = penetration(exact, pe, Rs) * hy.KJ
        mod = penetration(model, pm, Rs) * hy.KJ
        out[k] = float(np.sqrt(np.mean(((mod - ref) / (np.abs(ref) / 10 + 1)) ** 2)))
    return float(np.sqrt(np.mean(np.square(list(out.values()))))), out


def fit_species(sp, cfg, table, r, partners=None):
    sym, charge = str(sp["symbol"]), int(sp["charge"])
    n, us, checks = radial_functions(sp, cfg, r)
    w = np.gradient(r)
    nel = 4 * np.pi * integ(r, n * r * r)
    entry = {"symbol": sym, "charge": charge, "electrons_in_density": nel}
    if table and sym in table:
        shells = [{"n": float(s["n"]), "b": float(s["b"])} for s in table[sym]["shells"]]
        entry.update(Z=float(table[sym]["Z"]), shells=shells, shells_source="cmm table",
                     ln_n_rms=ln_n_rms(sym, r, n, shells))
    else:
        trials = {}
        for T in (1, 2):
            for f in (0.3, 0.4, 0.5):
                sh, rms, same = fit_shells(sym, r, n, T, f)
                trials[f"{T} shells, window {f}"] = {"shells": sh, "ln_n_rms": rms, "same_of_12": same,
                                                    "Z": charge + sum(s["n"] for s in sh)}
        entry["shell_trials"] = trials
        Zval = round(nel) + charge
        for name, t in trials.items():
            t["pair_score"], t["pair_scores"] = pair_score(sym, Zval, charge, n, t["shells"], t["Z"], partners or {}, r)
        ok = {k: t for k, t in trials.items() if t["same_of_12"] >= 6}
        one = min((k for k in ok if k.startswith("1 ")), key=lambda k: ok[k]["pair_score"])
        two = min((k for k in ok if k.startswith("2 ")), key=lambda k: ok[k]["pair_score"], default=None)
        # a second shell only where it lowers the pair score by more than a quarter
        name = two if two and ok[two]["pair_score"] < 0.75 * ok[one]["pair_score"] else one
        pick = trials[name]
        entry.update(Z=float(pick["Z"]), shells=pick["shells"], ln_n_rms=pick["ln_n_rms"], pair_score=pick["pair_score"],
                     shells_source=f"ln n fit ({name} x radius), chosen on the exact pair penetration")
    shells = entry["shells"]
    nmod = shell_density(shells, r)
    mask = (n > 1e-9) & (nmod > 1e-12)
    wt = w * r * r / np.where(mask, nmod, 1.0) * mask
    Pi = sp["Pi"]
    labels = [str(l).split("/")[1] for l in sp["mode_label"]]
    entry["modes"] = {}
    fits = {}
    for kind, u in us.items():
        L = RANK[kind]
        B, r2 = mode_basis(kind, shells, r)
        rows, vals = constraints(kind, r2, "r2dipole" in us)
        c, resid = constrained_fit(B, u, wt, rows, vals)
        ufit = c @ B
        # the same with one more exponent, optimized for this mode
        def with_extra(lb):
            sh2 = shells + [{"n": 0.0, "b": float(np.exp(lb))}]
            B2, r22 = mode_basis(kind, sh2, r)
            rows2, vals2 = constraints(kind, r22, "r2dipole" in us)
            c2, res2 = constrained_fit(B2, u, wt, rows2, vals2)
            return res2, c2, B2, sh2
        scan = np.linspace(np.log(0.35), np.log(9.0), 40)
        vals_ = [with_extra(x)[0] for x in scan]
        i_ = int(np.argmin(vals_))
        opt = minimize_scalar(lambda x: with_extra(x)[0], bounds=(scan[max(i_ - 1, 0)], scan[min(i_ + 1, len(scan) - 1)]),
                              method="bounded")
        resid2, c2, B2, sh2 = with_extra(opt.x)
        ufree = c2 @ B2
        i0 = labels.index(kind)
        K0 = float(Pi[i0, i0])
        J_exact, J_fit = self_coulomb(r, u, L), self_coulomb(r, ufit, L)
        m0, m2 = moments(r, u, L)
        f0, f2 = moments(r, ufit, L)
        entry["modes"][kind] = {
            "rank": L, "polarizability": K0,
            "parent": [{"b": sh["b"], "w": [float(x) for x in c[i * N_SHAPE:(i + 1) * N_SHAPE]]} for i, sh in enumerate(shells)],
            "residual": resid, "self_coulomb_exact": J_exact, "self_coulomb_fit": J_fit,
            "parent_free": [{"b": sh["b"], "w": [float(x) for x in c2[i * N_SHAPE:(i + 1) * N_SHAPE]]} for i, sh in enumerate(sh2)],
            "residual_free": resid2, "self_coulomb_free": self_coulomb(r, ufree, L),
            "moments_exact": [m0, m2], "moments_fit": [f0, f2], **checks[kind]}
        fits[kind] = (u, ufit, ufree)
    # stability: the Coulomb self-interaction of the modes of one rank against their on-site stiffness (largest
    # eigenvalue of J v = lambda K_on v; below 1). Dipole and r^2 x share a rank and are coupled in both.
    Pinv = np.asarray(sp["Pi_inv"])
    entry["stability"] = {}
    for L in sorted({RANK[k] for k in us}):
        kinds = [k for k in us if RANK[k] == L]
        idx = [labels.index(k) for k in kinds]
        Kb = Pinv[np.ix_(idx, idx)]
        for tag, col in (("exact", 0), ("fit", 1), ("free", 2)):
            Jb = np.array([[(4 * np.pi / (2 * L + 1)) * integ(r, r * r * fits[a][col] * potential(r, fits[b][col], L))
                            for b in kinds] for a in kinds])
            lam = np.linalg.eigvals(np.linalg.solve(Kb, Jb)).real.max()
            entry["stability"].setdefault("+".join(kinds), {})[tag] = float(lam)
    # on-site stiffness in the moment variables (dipole and r^2 x of the same component are coupled)
    entry["mode_labels"] = [str(l).split("/", 1)[1] for l in sp["mode_label"]]
    entry["K_on"] = np.asarray(sp["Pi_inv"]).tolist()
    entry["Z_valence"] = int(round(nel)) + charge
    return entry, dict(r=r, n=n, n_shells=nmod, **{f"u_{k}": v[0] for k, v in fits.items()},
                       **{f"ufit_{k}": v[1] for k, v in fits.items()}, **{f"ufree_{k}": v[2] for k, v in fits.items()})


def markdown(entries):
    L = ["# Shell fits (frozen density and mode densities)", "",
         "Atomic units. Shells: populations n at exponents b; Z_eff = charge + sum n. Residual: relative rms in the "
         "1/n metric. J fit / exact: Coulomb self-energy of the fitted mode density over that of the computed one. "
         "Stability: largest eigenvalue of the Coulomb self-interaction of the fitted modes of that rank against their "
         "on-site stiffness (below 1; dipole and r^2 x are one coupled block).", "",
         "The last three columns are the same fit with one more exponent, optimized for the mode.", "",
         "| species | Z_eff | shells (n, b) | ln n rms | mode | residual | J fit / exact | stability | extra b | residual | J fit / exact |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for e in entries:
        first = True
        for kind, m in e["modes"].items():
            head = (f"| {e['symbol']} | {e['Z']:.3f} | " + " ".join(f"({s['n']:.3f}, {s['b']:.3f})" for s in e["shells"])
                    + f" | {e['ln_n_rms']:.3f} |") if first else "| | | | |"
            stab = next(v["fit"] for k, v in e["stability"].items() if kind in k.split("+"))
            L.append(f"{head} {kind} | {m['residual']:.3f} | {m['self_coulomb_fit'] / m['self_coulomb_exact']:.3f} | "
                     f"{stab:.3f} | {m['parent_free'][-1]['b']:.3f} | {m['residual_free']:.3f} | "
                     f"{m['self_coulomb_free'] / m['self_coulomb_exact']:.3f} |")
            first = False
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("species_dir")
    ap.add_argument("--set", default="m22i")
    ap.add_argument("--table", nargs="*", default=[], help="cmm species tables with the adopted shells (the first that has an ion wins)")
    ap.add_argument("--out", default="shell_fits")
    ap.add_argument("--only", nargs="*", default=None)
    a = ap.parse_args()
    meta = json.load(open(f"{a.species_dir}/species.json"))
    cfg = meta["config"]
    table = {}
    for path in a.table:
        for k, v in json.load(open(path))["ions"].items():
            table.setdefault(k, v)
    os.makedirs(a.out, exist_ok=True)
    r = radial_grid()
    entries = []
    partners = {}
    for row in meta["species"]:
        sym = row["symbol"]
        if a.only and sym not in a.only:
            continue
        sp = np.load(f"{a.species_dir}/{a.set}/{sym}.npz", allow_pickle=True)
        e, arrays = fit_species(sp, cfg, table, r, partners)
        if sym in ("Na", "Cl"):                      # partners for scoring the shells of species outside the table
            partners[sym] = ((e["Z_valence"], e["charge"], Radial(r, arrays["n"], 0)),
                             (e["Z"], e["charge"], Radial(r, arrays["n_shells"], 0)))
        np.savez_compressed(f"{a.out}/{sym}.npz", **arrays)
        entries.append(e)
        print(f"{sym:2s} Z_eff {e['Z']:7.3f}  shells " + " ".join(f"({s['n']:.3f}, {s['b']:.3f})" for s in e["shells"])
              + f"  ln n rms {e['ln_n_rms']:.3f}  [{e['shells_source']}]")
        for kind, m in e["modes"].items():
            print(f"     {kind:10s} residual {m['residual']:.3f}  J fit/exact {m['self_coulomb_fit'] / m['self_coulomb_exact']:.3f}  "
                  f"| extra exponent {m['parent_free'][-1]['b']:.3f}: residual {m['residual_free']:.3f}  J {m['self_coulomb_free'] / m['self_coulomb_exact']:.3f} | "
                  f"moments exact "
                  f"{m['moments_exact'][0]:.4f} {m['moments_exact'][1]:.4f} fit {m['moments_fit'][0]:.4f} {m['moments_fit'][1]:.4f}  "
                  f"impurity {m['impurity']:.1e} spread {m['component_spread']:.1e}")
        print("     stability (J against K_on): " + "  ".join(f"{k} {v['fit']:.3f} (exact {v['exact']:.3f})" for k, v in e["stability"].items()))
    done = {e["symbol"]: e for e in entries}
    if a.only and os.path.exists(f"{a.out}/shells.json"):          # keep the species not refitted in this call
        old = json.load(open(f"{a.out}/shells.json"))["species"]
        done = {row["symbol"]: done.get(row["symbol"], old.get(row["symbol"])) for row in meta["species"]
                if row["symbol"] in done or row["symbol"] in old}
    json.dump({"form": __doc__, "level": f"{cfg['method']['xc']}/{cfg['method']['basis']}", "site_set": a.set,
               "species": done}, open(f"{a.out}/shells.json", "w"), indent=1)
    open(f"{a.out}/shell_fits.md", "w").write(markdown(list(done.values())))
