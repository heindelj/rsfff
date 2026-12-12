"""Fock builds, response kernels and the rotation space of the cmm hierarchy, on the CPU (pyscf) or a GPU (gpu4pyscf).

One engine for every stage that produces the hierarchy's training targets: the monomer stage
(``scripts/hierarchy/species.py`` through ``hierarchy.prepare_fragment``), the exact pair / cluster targets
(``pair_targets.py``, ``cluster_targets.py``, ``cluster_stiffness.py``) and the frozen-energy split
(:mod:`rsfff.qcgen.frozen_split`). Everything crosses this module's boundary as host numpy; what runs on the GPU is
the work inside a call (J/K builds, the semilocal and VV10 potentials and kernels).

The method block (``species.json`` -> config.method, or a ``[method]`` table)::

    xc            functional (pyscf name; "hf" for Hartree-Fock)
    basis, ecp    orbital basis; ecp: a name for the elements beyond Kr, or "" for none
    nlc           VV10 on (the full functional: wB97M-V's own); off reproduces the old no-VV10 data
    density_fit   density fitting of J and K
    auxbasis      "autoaux" (pyscf's even-tempered fit of the orbital basis, per element; ECP-aware) or a name
    xc_grid       [radial, angular] per atom, or [] for pyscf's grid_level
    nlc_grid      the same for the VV10 grid
    grid_level    used when the grids are not given
    backend       "auto" (gpu4pyscf when importable), "cpu" or "gpu"
    nlc_rho_cut   gpu4pyscf drops VV10 grid points below this density. pyscf on the CPU drops them below 1e-8 in the
                  potential and the kernel alike; with the same 1e-8 the two backends agree to 1e-13 on K4 and its
                  VV10 part. gpu4pyscf's own default (1e-10) left 2 % on the VV10 part of K and a kernel 2.5 % off the
                  potential's finite differences. Set process-wide when a GPU engine is built.
    conv_tol, max_memory

The VV10 split. The gradient of the rotations is linear in the Fock matrix and the Hessian-vector product is linear
in the pair (Fock matrix, response), so every quantity separates exactly at the same orbitals into a VV10 part and the
rest: :meth:`Engine.vnlc` gives E_nlc[D] and v_nlc[D], :meth:`Engine.resp` with ``parts=True`` the response
without and with only the VV10 kernel, and :meth:`Space.hess_vec_parts` both Hessian columns from one set of response
builds. "No VV10" values in the targets are full minus the VV10 part, at the VV10-including orbitals.
"""

from __future__ import annotations

import os

import numpy as np

KJ = 2625.499639

#: Q-Chem's grids for wB97M-V (XC (99, 590), VV10 SG-1 = (50, 194)): what the ct_model EDA labels use.
XC_GRID, NLC_GRID = (99, 590), (50, 194)

METHOD_DEFAULTS = dict(xc="wb97m-v", basis="def2-tzvpd", ecp="def2-tzvpd", nlc=True, density_fit=True, auxbasis="autoaux",
                       xc_grid=list(XC_GRID), nlc_grid=list(NLC_GRID), grid_level=4, backend="auto", conv_tol=1e-10,
                       max_memory=6000, nlc_rho_cut=1e-8)

__all__ = ["KJ", "XC_GRID", "NLC_GRID", "METHOD_DEFAULTS", "method", "have_gpu", "resolve_backend", "aux_basis",
           "Engine", "Space"]


def method(m: dict | None = None) -> dict:
    """A method block with the defaults filled in. Old monomer files (written before these keys) read as what they
    were: exact integrals, pyscf grid levels, CPU."""
    m = dict(m or {})
    legacy = "backend" not in m and m
    out = dict(METHOD_DEFAULTS)
    if legacy:
        out.update(density_fit=False, auxbasis="", xc_grid=[], nlc_grid=[], nlc=False, backend="cpu")
    out.update(m)
    return out


_GPU = None


def have_gpu() -> bool:
    global _GPU
    if _GPU is None:
        try:
            import cupy  # noqa: F401
            import gpu4pyscf  # noqa: F401
            _GPU = cupy.cuda.runtime.getDeviceCount() > 0
        except Exception:  # noqa: BLE001 - any failure means no GPU backend
            _GPU = False
    return _GPU


def resolve_backend(name: str = "auto") -> str:
    name = (name or "auto").lower()
    if name == "auto":
        return "gpu" if have_gpu() else "cpu"
    if name == "gpu" and not have_gpu():
        raise RuntimeError("backend = gpu, but gpu4pyscf / a CUDA device is not available")
    if name not in ("cpu", "gpu"):
        raise ValueError(f"backend {name!r}: auto, cpu or gpu")
    return name


def _host(x):
    """Host numpy of x. gpu4pyscf returns cupy arrays and subclasses of them (tagged arrays from its own modules)."""
    if not isinstance(x, np.ndarray) and hasattr(x, "get") and hasattr(x, "__cuda_array_interface__"):
        return x.get()
    return np.asarray(x)


def _real_symbol(sym: str) -> str:
    s = sym
    for p in ("ghost-", "ghost_", "X-"):
        if s.lower().startswith(p.lower()):
            s = s[len(p):]
    return "".join(c for c in s if c.isalpha())


_AUX: dict = {}


def aux_basis(name: str, symbols, basis: str, ecp: str = ""):
    """The DF auxiliary basis. "autoaux": pyscf's even-tempered fit of the orbital basis built element by element, so
    a species' monomer file, its pairs and every cluster use the same functions. A dict keyed by the molecule's atom
    symbols (ghost atoms included)."""
    if not name or name.lower() != "autoaux":
        return name or None
    import pyscf
    from pyscf.data.elements import charge as z_of
    from pyscf.df import autoaux
    out = {}
    for sym in set(symbols):
        el = _real_symbol(sym)
        key = (el, basis.lower(), (ecp or "").lower())
        if key not in _AUX:
            z = z_of(el)
            kw = {"ecp": {el: ecp}} if ecp and z > 36 else {}
            m = pyscf.M(atom=[(el, (0.0, 0.0, 0.0))], basis=basis, spin=z % 2, verbose=0, **kw)
            a = autoaux(m)
            _AUX[key] = a[el] if isinstance(a, dict) else a
        out[sym] = _AUX[key]
    return out


def _set_gpu_nlc_cut(value):
    import importlib
    for name in ("gpu4pyscf.dft.numint", "gpu4pyscf.hessian.rks"):
        try:
            mod = importlib.import_module(name)
        except ImportError:
            continue
        if hasattr(mod, "NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD"):
            mod.NLC_REMOVE_ZERO_RHO_GRID_THRESHOLD = float(value)


class Engine:
    """Fock builds and response kernels on one molecule (fragment, pair or cluster). Host numpy in and out."""

    def __init__(self, mol, m: dict | None = None, hf: bool | None = None):
        self.m = m = method(m)
        self.mol = mol
        self.backend = resolve_backend(m["backend"])
        self.gpu = self.backend == "gpu"
        xc = str(m["xc"]).lower()
        self.is_dft = xc not in ("hf", "rhf") if hf is None else not hf
        if self.gpu:
            from gpu4pyscf import dft as gdft, scf as gscf
            _set_gpu_nlc_cut(m.get("nlc_rho_cut", 1e-8))
            mf = gdft.RKS(mol, xc=m["xc"]) if self.is_dft else gscf.RHF(mol)
        else:
            from pyscf import dft, scf
            if self.is_dft:
                mf = dft.RKS(mol)
                mf.xc = m["xc"]
            else:
                mf = scf.RHF(mol)
        if self.is_dft:
            if m.get("xc_grid"):
                mf.grids.atom_grid = tuple(m["xc_grid"])
            else:
                mf.grids.level = m["grid_level"]
            if m.get("nlc_grid"):
                mf.nlcgrids.atom_grid = tuple(m["nlc_grid"])
            if not m["nlc"]:
                mf.nlc = 0
        if m["density_fit"]:
            symbols = [mol.atom_symbol(i) for i in range(mol.natm)]
            ecp = m["ecp"] if mol.has_ecp() else ""
            mf = mf.density_fit(auxbasis=aux_basis(m["auxbasis"], symbols, m["basis"], ecp))
        mf.conv_tol = m["conv_tol"]
        mf.max_cycle = 200
        mf.max_memory = m["max_memory"]
        self.mf = mf
        self.S = _host(mf.get_ovlp())
        self._h = mf.get_hcore()
        self.h = _host(self._h)
        if self.is_dft:
            self.omega, self.alpha, self.hyb = mf._numint.rsh_and_hybrid_coeff(mf.xc, spin=0)
            if mf.grids.coords is None:
                mf.grids.build()
            self.do_nlc = bool(mf.do_nlc())
            if self.do_nlc and mf.nlcgrids.coords is None:
                mf.nlcgrids.build()
        else:
            self.omega, self.alpha, self.hyb = 0.0, 1.0, 1.0
            self.do_nlc = False
        self.nbuild = 0
        # response builds per batch (24: larger batches were no faster on an A100, 18-ion NaCl: 105 s at 24, 112 at 64,
        # 120 at 128). "resp_chunk" in the method or $HIER_RESP_CHUNK overrides.
        self.chunk = int(os.environ.get("HIER_RESP_CHUNK") or m.get("resp_chunk") or 24)

    # ---- arrays across the boundary
    def _dev(self, x):
        if self.gpu:
            import cupy
            return cupy.asarray(x)
        return np.asarray(x)

    # ---- SCF of a fragment (the monomer stage)
    def scf(self):
        mf = self.mf
        mf.kernel()
        return dict(converged=bool(mf.converged), e_tot=float(mf.e_tot), mo_coeff=_host(mf.mo_coeff),
                    mo_energy=_host(mf.mo_energy), fock=_host(mf.get_fock()))

    # ---- Fock builds
    def fock(self, D):
        """(F, E): Fock matrix and total energy of the functional (VV10 included when it is on) at D."""
        Dd = self._dev(D)
        veff = self.mf.get_veff(self.mol, Dd)
        self.nbuild += 1
        return self.h + _host(veff), float(_host(self.mf.energy_tot(Dd, self._h, veff)))

    def vnlc(self, D):
        """(E_nlc, v_nlc) of the functional's VV10 part at D; (0, 0) when VV10 is off."""
        if not self.do_nlc:
            return 0.0, np.zeros_like(np.asarray(D))
        mf, ni = self.mf, self.mf._numint
        xc = mf.xc if ni.is_nlc(mf.xc) else mf.nlc
        _, e, v = ni.nr_nlc_vxc(self.mol, mf.nlcgrids, xc, self._dev(D))
        return float(_host(e)), _host(v)

    def _chunks(self, dms, n=None):
        n = n or self.chunk
        if not hasattr(dms, "__cuda_array_interface__"):
            dms = np.asarray(dms)
        if dms.ndim == 2:
            dms = dms[None]
        for i in range(0, len(dms), n):
            yield dms[i:i + n]

    def j(self, dms):
        dms = np.asarray(dms)
        out = [_host(self.mf.get_j(self.mol, self._dev(c), hermi=1)).reshape(c.shape) for c in self._chunks(dms)]
        self.nbuild += sum(len(o) for o in out)
        out = np.concatenate(out)
        return out[0] if dms.ndim == 2 else out

    def kx(self, dms):
        """Exact-exchange operator of the functional, K_eff (HF: K), of a stack of densities."""
        dms = np.asarray(dms)
        out = []
        for c in self._chunks(dms):
            cd = self._dev(c)
            vk = np.zeros_like(c)
            if abs(self.hyb) > 1e-12:
                vk += self.hyb * _host(self.mf.get_k(self.mol, cd, hermi=1)).reshape(c.shape)
            if abs(self.omega) > 1e-12 and abs(self.alpha - self.hyb) > 1e-12:
                vk += (self.alpha - self.hyb) * _host(self.mf.get_k(self.mol, cd, hermi=1, omega=self.omega)).reshape(c.shape)
            out.append(vk)
        out = np.concatenate(out)
        return out[0] if dms.ndim == 2 else out

    def xc(self, D):
        """(Exc, vxc) of the semilocal part on the molecule's grid (no VV10)."""
        if not self.is_dft:
            return 0.0, np.zeros_like(np.asarray(D))
        _, exc, vxc = self.mf._numint.nr_rks(self.mol, self.mf.grids, self.mf.xc, self._dev(D))
        return float(_host(exc)), _host(vxc)

    def xc_potential(self, D):
        return self.xc(D)[1]

    # ---- response kernels: dF[dD] for a stack of density changes
    def resp_jk(self, dms):
        dms = _host(dms)                     # the space's hess_vec hands device arrays on a GPU
        if dms.ndim == 2:
            dms = dms[None]
        return self.j(dms) - 0.5 * self.kx(dms)

    def resp(self, C_orth, kernel="full", parts=False):
        """The response dF[dD] at the density of the orthonormal occupied orbitals C_orth.

        kernel "jk": J - K_eff/2 (no f_xc, no VV10). "full": J - K_eff/2 + f_xc + f_nlc. With ``parts`` a function
        returning (dF without the VV10 kernel, the VV10 kernel's part), from one set of builds."""
        if kernel == "jk" or not self.is_dft:
            base = self.resp_jk
            if not parts:
                return base
            def both(dms):
                f = base(dms)
                return f, np.zeros_like(f)
            return both
        mo_occ = 2.0 * np.ones(C_orth.shape[1])
        Cd, occ = self._dev(C_orth), self._dev(mo_occ)
        vbase = self.mf.gen_response(mo_coeff=Cd, mo_occ=occ, hermi=1, with_nlc=False)
        if self.do_nlc:
            if self.gpu:
                from gpu4pyscf.hessian.rks import nr_rks_fnlc_mo

                def vnl(c):
                    return nr_rks_fnlc_mo(self.mf, self.mol, Cd, occ, self._dev(c), return_in_mo=False)
            else:
                from pyscf.hessian.rks import get_vnlc_resp

                def vnl(c):
                    return get_vnlc_resp(self.mf, self.mol, C_orth, mo_occ, c, self.mf.max_memory)
        else:
            vnl = None

        def f(dms):
            """dms on the host gives host arrays back; device arrays (Space's assembly on a GPU) stay on the device."""
            on_dev = not isinstance(dms, np.ndarray) and hasattr(dms, "__cuda_array_interface__")
            xp = __import__("cupy") if on_dev else np
            dms = dms if on_dev else np.asarray(dms)
            if dms.ndim == 2:
                dms = dms[None]
            out = (lambda x: xp.asarray(x)) if on_dev else _host
            base, nl = [], []
            for c in self._chunks(dms):
                base.append(out(vbase(self._dev(c))).reshape(c.shape))
                nl.append(out(vnl(c)).reshape(c.shape) if vnl else xp.zeros_like(c))
            self.nbuild += len(dms)
            base, nl = xp.concatenate(base), xp.concatenate(nl)
            return (base, nl) if parts else base + nl
        return f

    def resp_full(self, C_orth):
        """J - K_eff/2 + f_xc (+ VV10 kernel when it is on) at the density of C_orth (the hierarchy scripts' name)."""
        return self.resp(C_orth, "full")


# ----------------------------------------------------------------------------------------------------------------------
# rotation space: energy, gradient, Hessian
# ----------------------------------------------------------------------------------------------------------------------
class Space:
    """Occupied orbitals C0 (nao, nocc), target functions T (nao, nt), allowed rotations mask (nt, nocc)."""

    def __init__(self, eng, C0, T, mask):
        self.eng, self.C0, self.T, self.mask = eng, C0, T, mask
        self.n = int(mask.sum())
        self.tidx, self.oidx = np.nonzero(mask)

    def mat(self, v):
        M = np.zeros(self.mask.shape)
        M[self.mask] = v
        return M

    def state(self, theta=None):
        S = self.eng.S
        C = self.C0 if theta is None else self.C0 + self.T @ self.mat(theta)
        sinv = np.linalg.inv(C.T @ S @ C)
        P = C @ sinv @ C.T
        return dict(C=C, sinv=sinv, P=P, D=2 * P)

    def gradient(self, st, F):
        """dE/dtheta for the Fock matrix F; linear in F (F = v_nlc gives the VV10 part)."""
        S = self.eng.S
        FCs = F @ st["C"] @ st["sinv"]
        Gc = 4.0 * (FCs - S @ st["P"] @ FCs)
        return (self.T.T @ Gc)[self.mask]

    def energy_gradient(self, theta=None):
        st = self.state(theta)
        F, E = self.eng.fock(st["D"])
        st["F"] = F
        return E, self.gradient(st, F), st

    def orthonormal_occupied(self, st=None):
        C = self.C0 if st is None else st["C"]
        w, v = np.linalg.eigh(C.T @ self.eng.S @ C)
        return C @ (v / np.sqrt(w)) @ v.T

    # The columns of K are assembled with matrix products on the engine's device (cupy on a GPU: the products are
    # nvec x nao^3 and were most of the time of a cluster's stiffness as host einsums; numpy matmul on the CPU).
    def _xp(self):
        if self.eng.gpu:
            import cupy
            return cupy
        return np

    def _ops(self, st, F):
        """The fixed matrices of one hess_vec call, on the device."""
        xp, d = self._xp(), self.eng._dev
        S, T, C, sinv, P = d(self.eng.S), d(self.T), d(st["C"]), d(st["sinv"]), d(st["P"])
        return dict(xp=xp, S=S, T=T, C=C, sinv=sinv, P=P, SP=S @ P, PS=P @ S, SC=S @ C, Csi=C @ sinv,
                    Ct=C.T, mask=d(self.mask), F=d(F))

    def _columns(self, o, vs):
        xp = o["xp"]
        M = xp.zeros((len(vs),) + self.mask.shape)
        M[:, o["mask"]] = self.eng._dev(np.asarray(vs))
        dC = o["T"] @ M                                                  # (k, nao, nocc)
        A = (dC @ o["sinv"]) @ o["Ct"]                                   # dC sinv C^T
        QA = A - o["PS"] @ A
        dP = QA + QA.transpose(0, 2, 1)
        return dC, dP

    def _assemble(self, o, dC, dP, F, dF):
        """K V from (F, dF): linear in the pair. F, dF on the device."""
        S, SP = o["S"], o["SP"]
        FCs = F @ o["Csi"]
        dsig = dC.transpose(0, 2, 1) @ o["SC"]
        dsig = dsig + dsig.transpose(0, 2, 1)
        Y = dF @ o["Csi"] + (F @ dC) @ o["sinv"] - (FCs @ dsig) @ o["sinv"]
        X = Y - SP @ Y - (S @ dP) @ FCs                                  # Q^T on the last three terms only
        dG = 4.0 * (o["T"].T @ X)
        return _host(dG[:, o["mask"]]).T

    def hess_vec(self, st, V, resp, nchunk=None):
        """K V for the columns of V (n, nvec), at the state st (which must carry F)."""
        out = np.zeros_like(V)
        nchunk = nchunk or self.eng.chunk
        o = self._ops(st, st["F"])
        for i0 in range(0, V.shape[1], nchunk):
            dC, dP = self._columns(o, V[:, i0:i0 + nchunk].T)
            dF = self.eng._dev(resp(2.0 * dP))
            out[:, i0:i0 + nchunk] = self._assemble(o, dC, dP, o["F"], dF)
        return out

    def hess_vec_parts(self, st, V, resp_parts, v_nlc, nchunk=None):
        """(K V, K_nlc V): the full Hessian columns and their VV10 part, from one set of response builds.
        ``resp_parts`` = Engine.resp(..., parts=True); ``v_nlc`` the VV10 potential at st's density."""
        full, nlc = np.zeros_like(V), np.zeros_like(V)
        nchunk = nchunk or self.eng.chunk
        o = self._ops(st, st["F"])
        vn = self.eng._dev(v_nlc)
        for i0 in range(0, V.shape[1], nchunk):
            dC, dP = self._columns(o, V[:, i0:i0 + nchunk].T)
            base, dnl = resp_parts(2.0 * dP)
            base, dnl = self.eng._dev(base), self.eng._dev(dnl)
            full[:, i0:i0 + nchunk] = self._assemble(o, dC, dP, o["F"], base + dnl)
            nlc[:, i0:i0 + nchunk] = self._assemble(o, dC, dP, vn, dnl)
        return full, nlc

    @staticmethod
    def _qt(X, S, P):
        return X - (S @ P) @ X

    def hessian(self, st, resp):
        K = self.hess_vec(st, np.eye(self.n), resp)
        return 0.5 * (K + K.T), float(np.abs(K - K.T).max())

    def hessian_parts(self, st, resp_parts, v_nlc):
        K, Kn = self.hess_vec_parts(st, np.eye(self.n), resp_parts, v_nlc)
        return 0.5 * (K + K.T), 0.5 * (Kn + Kn.T), float(np.abs(K - K.T).max())
