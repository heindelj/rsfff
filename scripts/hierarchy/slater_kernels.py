#!/usr/bin/env python3
"""Closed-form Coulomb kernels between the shells and mode parents of shells.json.

Everything is built from one radial function per pair of spherical Slater-type terms, each of unit charge,

    g_k(r; b) = N_k r^k e^(-b r),   N_k = b^(k+3) / (4 pi (k+2)!)

    J(R) = int int g_ka(r1; a) g_kb(|r2 - R|; b) / r12 = 1/R + e^(-aR) sum_j A_j R^j + e^(-bR) sum_j B_j R^j   (j >= -1)

The coefficients come from the partial fractions of the product of the two form factors (computed once per pair of
terms in extended precision); a point charge is the term "no form factor". Exponents closer than 25 % are merged:
the second term is re-expanded at the first exponent (r^k e^(-br) = sum_j (a-b)^j / j! r^(k+j) e^(-ar)), which
removes the cancellation between the two exponentials. The operator (1/R d/dR) maps the form onto itself, so
F_n = (1/R d/dR)^n J are of the same form, and any Cartesian derivative of J(R) is sum_n F_n(R) h_n(R vector) with
fixed polynomials h_n.

A mode density is a differential operator on its parent (shell_fits.py):

    dipole_i, r2dipole_i   -d_i g         quadrupole_m   C_2m(grad) g / 3
    octupole_m             -C_3m(grad) g / 15            breathing       g

so  T_ab = P_a(grad_A) P_b(grad_B) J[g_a, g_b](R_B - R_A),  d_es = -P_a(grad_A) (q_B / R + sum_t n_t s_t), ...

    python slater_kernels.py shell_fits/shells.json --check shell_fits/check_pairs.json
"""
import functools
import hashlib
import itertools
import json
import math
import os
import pickle
import sqlite3
import sys
from fractions import Fraction

import mpmath as mp
import numpy as np

mp.mp.dps = 60
NMAX = 6                       # highest derivative order (octupole - octupole)
MERGE = 0.25                   # relative exponent separation below which two terms are merged
NTAYLOR = 48


# ---- radial functions --------------------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _y_table(m):
    """IFT[4 pi / (s + a^2)^m] = e^(-aR) sum c a^i R^j: {(i, j): c}, exact."""
    if m == 1:
        return {(0, -1): Fraction(1)}
    prev = _y_table(m - 1)
    out = {}
    for (i, j), c in prev.items():                       # -(1 / (2 a (m-1))) d/da
        f = Fraction(-1, 2 * (m - 1))
        if i != 0:
            out[(i - 2, j)] = out.get((i - 2, j), 0) + f * i * c
        out[(i - 1, j + 1)] = out.get((i - 1, j + 1), 0) - f * c
    return out


def _formfactor(k, b):
    """Numerator polynomial in s (ascending, mp) and pole order of the unit-charge term: N(s) / (s + b^2)^(k+2)."""
    pref = b ** (k + 3) / (k + 2)
    return [pref * mp.binomial(k + 2, 2 * j + 1) * b ** (k + 1 - 2 * j) * (-1) ** j for j in range((k + 1) // 2 + 1)], k + 2


def _pmul(p, q, n=None):
    out = [mp.mpf(0)] * (len(p) + len(q) - 1)
    for i, a in enumerate(p):
        for j, c in enumerate(q):
            out[i + j] += a * c
    return out if n is None else (out + [mp.mpf(0)] * n)[:n]


def _shift(p, x0):
    """Coefficients of p(t + x0) in t."""
    out = [mp.mpf(0)] * len(p)
    for i, c in enumerate(p):
        for j in range(i + 1):
            out[j] += c * mp.binomial(i, j) * x0 ** (i - j)
    return out


def _inv_power_series(c0, q, n):
    """Series of (t + c0)^(-q) to order n."""
    return [mp.binomial(-q, i) * c0 ** (-q - i) for i in range(n)] if q else [mp.mpf(1)] + [mp.mpf(0)] * (n - 1)


def _pole_terms(num, alpha, p, others, coulomb=True):
    """Laurent coefficients C_m (m = 1..p) at s = -alpha of num(s) / (s (s + alpha)^p prod (s + beta)^q); without the
    factor 1/s for coulomb = False (overlap), and then divided by 4 pi."""
    ser = _shift(num, -alpha)
    if coulomb:
        ser = _pmul(ser, _inv_power_series(-alpha, 1, p), p)
    else:
        ser = [c / (4 * mp.pi) for c in (ser + [mp.mpf(0)] * p)[:p]]
    for beta, q in others:
        ser = _pmul(ser, _inv_power_series(beta - alpha, q, p), p)
    return {m: ser[p - m] for m in range(1, p + 1)}


def _exp_poly(a, C):
    """sum_m C_m y_m(a, R) as {j: coefficient of R^j e^(-aR)}."""
    out = {}
    for m, c in C.items():
        for (i, j), f in _y_table(m).items():
            out[j] = out.get(j, mp.mpf(0)) + c * a ** i * mp.mpf(f.numerator) / f.denominator
    return out


def _term_kernel(ka, a, kb, b, coulomb=True):
    return _term_kernel_cached(ka, None if a is None else float(a), kb, None if b is None else float(b), MERGE, coulomb)


@functools.lru_cache(maxsize=None)
def _term_kernel_cached(ka, a, kb, b, merge, coulomb=True):
    """J between unit-charge terms (k = None: point charge). Returns [(exponent, {j: coef})]; the 1/R term is implied
    (coefficient 1) and carried by the caller."""
    a = mp.mpf(a) if ka is not None else None
    b = mp.mpf(b) if kb is not None else None
    if ka is None and kb is None:
        return []
    if ka is None or kb is None:
        k, e = (kb, b) if ka is None else (ka, a)
        num, p = _formfactor(k, e)
        return [(e, _exp_poly(e, _pole_terms(num, e * e, p, [], coulomb)))]
    if a == b:
        (n1, p), (n2, q) = _formfactor(ka, a), _formfactor(kb, b)
        return [(a, _exp_poly(a, _pole_terms(_pmul(n1, n2), a * a, p + q, [], coulomb)))]
    if abs(a - b) < merge * max(a, b):                   # re-expand the b term at exponent a
        out = {}
        d = a - b
        for j in range(NTAYLOR):
            w = (b / a) ** (kb + 3) * (d / a) ** j * mp.factorial(kb + j + 2) / (mp.factorial(kb + 2) * mp.factorial(j))
            if abs(w) < mp.mpf(10) ** -22:
                break
            (n1, p), (n2, q) = _formfactor(ka, a), _formfactor(kb + j, a)
            for jj, c in _exp_poly(a, _pole_terms(_pmul(n1, n2), a * a, p + q, [], coulomb)).items():
                out[jj] = out.get(jj, mp.mpf(0)) + w * c
        return [(a, out)]
    (n1, p), (n2, q) = _formfactor(ka, a), _formfactor(kb, b)
    num = _pmul(n1, n2)
    return [(a, _exp_poly(a, _pole_terms(num, a * a, p, [(b * b, q)], coulomb))),
            (b, _exp_poly(b, _pole_terms(num, b * b, q, [(a * a, p)], coulomb)))]


class Radial:
    """f(R) = c0 / R + sum_e e^(-eR) sum_j c_ej R^j and F_n = (1/R d/dR)^n f, n = 0..NMAX."""

    def __init__(self, c0=0.0):
        self.c0 = mp.mpf(c0)
        self.terms = {}                                   # exponent (mp) -> {j: coef}
        self._num = None

    def add(self, weight, kernel, with_coulomb=True):
        weight = mp.mpf(weight)
        if with_coulomb:
            self.c0 += weight
        for e, poly in kernel:
            key = next((x for x in self.terms if abs(x - e) < mp.mpf(10) ** -30), e)
            t = self.terms.setdefault(key, {})
            for j, c in poly.items():
                t[j] = t.get(j, mp.mpf(0)) + weight * c
        self._num = None
        return self

    def _compile(self):
        levels = []
        c0, terms = self.c0, {e: dict(p) for e, p in self.terms.items()}
        for n in range(NMAX + 1):
            levels.append((float(c0), -(2 * n + 1), [(float(e), np.array(sorted(p)), np.array([float(p[j]) for j in sorted(p)]))
                                                     for e, p in terms.items() if p]))
            c0 = -(2 * n + 1) * c0                        # (1/R d/dR) R^-(2n+1) = -(2n+1) R^-(2n+3)
            new = {}
            for e, p in terms.items():
                q = {}
                for j, c in p.items():
                    if j != 0:
                        q[j - 2] = q.get(j - 2, mp.mpf(0)) + j * c
                    q[j - 1] = q.get(j - 1, mp.mpf(0)) - e * c
                new[e] = q
            terms = new
        self._num = levels

    def F(self, R):
        """(NMAX + 1, len(R)) array of F_n(R)."""
        if self._num is None:
            self._compile()
        R = np.atleast_1d(np.asarray(R, float))
        out = np.zeros((NMAX + 1, len(R)))
        for n, (c0, pw, terms) in enumerate(self._num):
            out[n] = c0 * R ** float(pw)
            for e, js, cs in terms:
                out[n] += np.exp(-e * R) * (cs[:, None] * R[None, :] ** js[:, None].astype(float)).sum(0)
        return out


def parent_terms(parent):
    """[(weight, k, b)] of a parent given as [{b, w[4]}]."""
    return [(w, k, sh["b"]) for sh in parent for k, w in enumerate(sh["w"]) if w != 0.0]


CACHE = os.environ.get("SLATER_KERNEL_CACHE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernel_cache.sqlite"))
_DB = None


def _db():
    global _DB
    if _DB is None:
        _DB = sqlite3.connect(CACHE, timeout=120)
        _DB.execute("create table if not exists radial (key text primary key, value blob)")
        _DB.commit()
    return _DB


def radial_pair(A, B, coulomb=True, cache=True):
    """Radial Coulomb function between two spherical objects, each a list of (weight, k, b); k = None is a point
    charge of that weight. coulomb = False: their overlap integral int g_a(r) g_b(r - R) instead.
    The compiled coefficients are kept in a sqlite file (CACHE) under a hash of the two term lists."""
    key = None
    if cache:
        text = repr(([(float(w).hex(), k, None if b is None else float(b).hex()) for w, k, b in A],
                     [(float(w).hex(), k, None if b is None else float(b).hex()) for w, k, b in B], coulomb, MERGE, NTAYLOR, NMAX))
        key = hashlib.sha1(text.encode()).hexdigest()
        row = _db().execute("select value from radial where key = ?", (key,)).fetchone()
        if row is not None:
            out = Radial()
            out._num = pickle.loads(row[0])
            return out
    out = Radial()
    for (wa, ka, a), (wb, kb, b) in itertools.product(A, B):
        out.add(wa * wb, _term_kernel(ka, a, kb, b, coulomb), with_coulomb=coulomb)
    if cache:
        out._compile()
        _db().execute("insert or replace into radial values (?, ?)", (key, pickle.dumps(out._num)))
        _db().commit()
    return out


# ---- angular part: derivatives of a radial function ------------------------------------------------------------
def _padd(p, q, f=1):
    for k, c in q.items():
        p[k] = p.get(k, 0) + f * c
    return p


def _pmulp(p, q):
    out = {}
    for (a, b, c), x in p.items():
        for (d, e, f), y in q.items():
            k = (a + d, b + e, c + f)
            out[k] = out.get(k, 0) + x * y
    return out


@functools.lru_cache(maxsize=None)
def _dmono(alpha):
    """d^alpha f(R) = sum_n F_n h_n(x): {n: polynomial {(i, j, k): c}} for the multi-index alpha."""
    if alpha == (0, 0, 0):
        return {0: {(0, 0, 0): 1}}
    ax = next(i for i in range(3) if alpha[i])
    low = _dmono(tuple(a - (i == ax) for i, a in enumerate(alpha)))
    out = {}
    for n, poly in low.items():
        for mono, c in poly.items():
            up = tuple(m + (i == ax) for i, m in enumerate(mono))          # F_(n+1) x_ax p
            out.setdefault(n + 1, {})
            out[n + 1][up] = out[n + 1].get(up, 0) + c
            if mono[ax]:                                                      # F_n d_ax p
                dn = tuple(m - (i == ax) for i, m in enumerate(mono))
                out.setdefault(n, {})
                out[n][dn] = out[n].get(dn, 0) + c * mono[ax]
    return out


X, Y, Z = {(1, 0, 0): 1}, {(0, 1, 0): 1}, {(0, 0, 1): 1}
_R2 = {(2, 0, 0): 1, (0, 2, 0): 1, (0, 0, 2): 1}
s3 = math.sqrt(3.0)


def _lin(*terms):
    out = {}
    for f, p in terms:
        _padd(out, p, f)
    return out


_XX, _YY, _ZZ = _pmulp(X, X), _pmulp(Y, Y), _pmulp(Z, Z)
# the probe polynomials of hierarchy.multipole_functions (r^L C_Lm), as polynomials in the gradient
SOLID = {
    "x": X, "y": Y, "z": Z, "r2x": X, "r2y": Y, "r2z": Z, "r2": {(0, 0, 0): 1}, "1": {(0, 0, 0): 1},
    "q20": _lin((1.0, _ZZ), (-0.5, _XX), (-0.5, _YY)), "q21c": _lin((s3, _pmulp(X, Z))), "q21s": _lin((s3, _pmulp(Y, Z))),
    "q22c": _lin((0.5 * s3, _XX), (-0.5 * s3, _YY)), "q22s": _lin((s3, _pmulp(X, Y))),
    "q30": _lin((1.0, _pmulp(Z, _ZZ)), (-1.5, _pmulp(Z, _XX)), (-1.5, _pmulp(Z, _YY))),
    "q31c": _lin((math.sqrt(3 / 8) * 4, _pmulp(X, _ZZ)), (-math.sqrt(3 / 8), _pmulp(X, _XX)), (-math.sqrt(3 / 8), _pmulp(X, _YY))),
    "q31s": _lin((math.sqrt(3 / 8) * 4, _pmulp(Y, _ZZ)), (-math.sqrt(3 / 8), _pmulp(Y, _XX)), (-math.sqrt(3 / 8), _pmulp(Y, _YY))),
    "q32c": _lin((0.5 * math.sqrt(15), _pmulp(Z, _XX)), (-0.5 * math.sqrt(15), _pmulp(Z, _YY))),
    "q32s": _lin((math.sqrt(15), _pmulp(X, _pmulp(Y, Z)))),
    "q33c": _lin((math.sqrt(5 / 8), _pmulp(X, _XX)), (-3 * math.sqrt(5 / 8), _pmulp(X, _YY))),
    "q33s": _lin((3 * math.sqrt(5 / 8), _pmulp(Y, _XX)), (-math.sqrt(5 / 8), _pmulp(Y, _YY))),
}
LAPLACIAN = {(2, 0, 0): 1.0, (0, 2, 0): 1.0, (0, 0, 2): 1.0}
HARMONICS = {0: ["1"], 1: ["x", "y", "z"], 2: ["q20", "q21c", "q21s", "q22c", "q22s"]}      # r^l C_lm, order of the fits
PREFACTOR = {"dipole": -1.0, "r2dipole": -1.0, "breathing": 1.0, "quadrupole": 1.0 / 3.0, "octupole": -1.0 / 15.0}
RANK = {"dipole": 1, "r2dipole": 1, "breathing": 0, "quadrupole": 2, "octupole": 3}


def operator(label, sign=1):
    """Differential operator of the mode 'kind/component' as a polynomial in grad_R, R = R_second - R_first. A mode
    density is P(grad_r) g(r - R_site) = P(-grad_site) g, so the sign is +1 for a mode on the first centre and -1 on
    the second."""
    kind, comp = label.split("/")[-2:]
    return {k: PREFACTOR[kind] * sign ** RANK[kind] * c for k, c in SOLID[comp].items()}


@functools.lru_cache(maxsize=None)
def _op_table(key):
    """{n: polynomial} of a gradient polynomial given as a sorted tuple of items."""
    out = {}
    for alpha, c in key:
        for n, poly in _dmono(alpha).items():
            _padd(out.setdefault(n, {}), poly, c)
    return {n: tuple((m, c) for m, c in p.items() if abs(c) > 1e-14) for n, p in out.items()}


def apply(op, Fn, Rvec):
    """op(grad_R) f at the vectors Rvec (npts, 3), with Fn = Radial.F(|R|)."""
    Rvec = np.atleast_2d(Rvec)
    out = np.zeros(len(Rvec))
    for n, poly in _op_table(tuple(sorted(op.items()))).items():
        h = sum(c * Rvec[:, 0] ** i * Rvec[:, 1] ** j * Rvec[:, 2] ** k for (i, j, k), c in poly)
        out += Fn[n] * h
    return out


# ---- species and pairs -------------------------------------------------------------------------------------------
class Species:
    def __init__(self, entry, parents="auto"):
        """parents: 'parent' (shell exponents), 'parent_free' (one more exponent), or 'auto': the extra exponent
        for one-shell species only."""
        self.sym, self.q, self.Z = entry["symbol"], entry["charge"], entry["Z"]
        self.shells = [(s["n"], 0, s["b"]) for s in entry["shells"]]
        if parents == "auto":
            parents = "parent_free" if len(entry["shells"]) == 1 else "parent"
        self.kind_parent = {k: parent_terms(m[parents]) for k, m in entry["modes"].items()}
        self.labels = [l for l in entry["mode_labels"] if l.split("/")[0] in entry["modes"]]
        self.index = [i for i, l in enumerate(entry["mode_labels"]) if l.split("/")[0] in entry["modes"]]
        self.K_on = np.array(entry["K_on"])[np.ix_(self.index, self.index)]


class Pair:
    """Radial functions of one ordered species pair (built once), then the kernels at any R vector."""

    def __init__(self, A, B, site_potential=None):
        self.A, self.B = A, B
        point = [(1.0, None, None)]
        kinds_a, kinds_b = list(A.kind_parent), list(B.kind_parent)
        # frozen charge distribution: point charge Z minus the shells; its potential, short-ranged part included
        self.frozen_b = [(B.Z, None, None)] + [(-n, k, b) for n, k, b in B.shells]
        self.frozen_a = [(A.Z, None, None)] + [(-n, k, b) for n, k, b in A.shells]
        self.r_ff = radial_pair(self.frozen_a, self.frozen_b)
        self.r_drive_a = {k: radial_pair(A.kind_parent[k], self.frozen_b) for k in kinds_a}
        self.r_drive_b = {k: radial_pair(self.frozen_a, B.kind_parent[k]) for k in kinds_b}
        self.r_T = {(ka, kb): radial_pair(A.kind_parent[ka], B.kind_parent[kb]) for ka in kinds_a for kb in kinds_b}

    def evaluate(self, Rvec):
        """Rvec = R_B - R_A (bohr). Returns E_elst, d_es on A's modes, d_es on B's modes, T (A x B)."""
        Rvec = np.asarray(Rvec, float).reshape(1, 3)
        R = np.linalg.norm(Rvec, axis=1)
        e = float(self.r_ff.F(R)[0, 0])
        Fa = {k: r.F(R) for k, r in self.r_drive_a.items()}
        Fb = {k: r.F(R) for k, r in self.r_drive_b.items()}
        FT = {k: r.F(R) for k, r in self.r_T.items()}
        dA = np.array([-apply(operator(l, +1), Fa[l.split("/")[0]], Rvec)[0] for l in self.A.labels])
        dB = np.array([-apply(operator(l, -1), Fb[l.split("/")[0]], Rvec)[0] for l in self.B.labels])
        T = np.zeros((len(self.A.labels), len(self.B.labels)))
        for i, la in enumerate(self.A.labels):
            oa = operator(la, +1)
            for j, lb in enumerate(self.B.labels):
                T[i, j] = apply(_pmulp(oa, operator(lb, -1)), FT[la.split("/")[0], lb.split("/")[0]], Rvec)[0]
        return e, dA, dB, T


def load(path, parents="auto"):
    doc = json.load(open(path))["species"]
    return {s: Species(e, parents) for s, e in doc.items()}


if __name__ == "__main__":
    import time
    species = {w: load(sys.argv[1], {"fit": "parent", "free": "parent_free"}[w]) for w in ("fit", "free")}
    checks = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else []
    print("pair      R    E_elst closed form - quadrature (kJ/mol)   seconds to build the pair / per geometry")
    KJ, BOHR = 2625.499639, 0.529177210903
    for row in checks:
        a, b = row["pair"].split("-")
        t0 = time.time()
        pr = Pair(species["fit"][a], species["fit"][b])
        t1 = time.time()
        e, dA, dB, T = pr.evaluate([0, 0, row["R"] / BOHR])
        t2 = time.time()
        print(f"{row['pair']:6s} {row['R']:5.2f}  {e * KJ - row['fit']['elst']:+.4f}   {t1 - t0:.1f} / {t2 - t1:.3f}")
