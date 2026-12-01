#!/usr/bin/env python3
"""Checks of slater_kernels.py that do not use the quadrature of shell_check.py."""
import math

import mpmath as mp
import numpy as np

import slater_kernels as sk


def J_numeric(ka, a, kb, b, R):
    """Coulomb integral of two unit-charge Slater terms by the one-dimensional radial formula, 30 digits."""
    N = lambda k, e: e ** (k + 3) / (4 * mp.pi * mp.factorial(k + 2))
    g = lambda r: N(ka, a) * r ** ka * mp.exp(-a * r)
    # potential of the second term: phi(x) = Q(x)/x + int_x^inf 4 pi s g_b ds, closed form by incomplete gammas
    def phi(x):
        q = mp.gammainc(kb + 3, 0, b * x) / mp.gamma(kb + 3)
        out = 4 * mp.pi * N(kb, b) * mp.gammainc(kb + 2, b * x) / b ** (kb + 2)
        return q / x + out
    f = lambda r: 2 * mp.pi / R * r * g(r) * mp.quad(lambda t: t * phi(t), [abs(r - R), r + R])
    return mp.quad(f, [0, R, 3 * R, 60])


def main():
    mp.mp.dps = 30
    print("radial function against one-dimensional integration (relative error)")
    for ka, a, kb, b, R in ((0, 1.863, 0, 3.875, 4.5), (3, 1.863, 2, 0.926, 4.5), (3, 1.863, 3, 1.840, 7.0), (2, 2.0, 3, 2.0, 5.0),
                            (3, 1.3, 3, 1.3 * 0.921, 6.0), (3, 1.3, 3, 1.3 * 0.919, 6.0), (1, 4.6, 3, 0.93, 3.0)):
        rad = sk.Radial().add(1.0, sk._term_kernel(ka, a, kb, b))
        ref = J_numeric(ka, mp.mpf(a), kb, mp.mpf(b), mp.mpf(R))
        print(f"  k {ka},{kb}  exponents {a:.3f} {b:.4f}  R {R}: {float(rad.F([R])[0, 0]):.12f}  {float(ref):.12f}  "
              f"{abs(float(rad.F([R])[0, 0]) / float(ref) - 1):.1e}")
    print("both branches at the same exponents (merge on / off), F_0 and F_6, relative difference")
    for d in (0.05, 0.15, 0.24, 0.26, 0.35):
        vals = []
        for merge in (0.9, 0.0):
            sk.MERGE = merge
            vals.append(sk.Radial().add(1.0, sk._term_kernel(3, 1.863, 3, 1.863 * (1 - d))).F([4.0, 8.0]))
        sk.MERGE = 0.25
        print(f"  separation {d:.3f}: F_0 {np.abs(vals[0][0] / vals[1][0] - 1).max():.1e}  F_6 {np.abs(vals[0][6] / vals[1][6] - 1).max():.1e}")
    print("derivative tensors against central differences of the next lower order (off-axis R)")
    rad = sk.radial_pair([(0.7, 3, 1.863), (0.3, 1, 0.926)], [(1.0, 2, 1.223), (-0.4, 0, 1.84)])
    R0 = np.array([1.7, -2.3, 3.1])
    h = 1e-4
    for la, lb in (("dipole/x", "dipole/z"), ("quadrupole/q21c", "dipole/y"), ("octupole/q32s", "quadrupole/q22c"),
                   ("octupole/q33c", "octupole/q31s"), ("r2dipole/r2y", "octupole/q30")):
        full = sk.apply(sk._pmulp(sk.operator(la, 1), sk.operator(lb, -1)), rad.F([np.linalg.norm(R0)]), R0)[0]
        # the first-centre operator applied analytically, the second by finite differences of its polynomial
        opb = sk.operator(lb, -1)
        oa = sk.operator(la, 1)
        fd = 0.0
        f = lambda x: sk.apply(oa, rad.F([np.linalg.norm(x)]), x)[0]
        for (i, j, k), c in opb.items():
            # mixed finite difference of order (i, j, k) by nested central differences
            def D(fun, order, axis):
                if order == 0:
                    return fun
                e = np.eye(3)[axis] * (h if order == 1 else 2e-3 if order == 2 else 6e-3)
                g_ = lambda x: (fun(x + e) - fun(x - e)) / (2 * np.linalg.norm(e))
                return D(g_, order - 1, axis)
            fun = f
            for axis, order in enumerate((i, j, k)):
                fun = D(fun, order, axis)
            fd += c * fun(R0)
        print(f"  {la:16s} {lb:16s} analytic {full: .9e}  finite difference {fd: .9e}")
    print("long range: T of two unit dipoles along z at R = 30 on the axis against -2 / R^3")
    rad = sk.radial_pair([(1.0, 3, 1.863)], [(1.0, 2, 2.2)])
    Rv = np.array([0, 0, 30.0])
    print("  ", sk.apply(sk._pmulp(sk.operator("dipole/z", 1), sk.operator("dipole/z", -1)), rad.F([30.0]), Rv)[0], -2 / 30.0 ** 3)


if __name__ == "__main__":
    main()
