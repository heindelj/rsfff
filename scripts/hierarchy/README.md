# hierarchy.py: the levels of the cmm hierarchy from PySCF

Builds every level of `theory/hierarchy_reference` for a cluster of closed-shell fragments (ions or molecules), from a
TOML config, and writes the matrix elements that serve as targets for the network and for the empirical forms.

    python hierarchy.py configs/nacl_hf.toml                 # writes <prefix>.npz and <prefix>.json
    python hierarchy.py configs/nacl_hf.toml --check         # adds finite-difference checks (and level 2 for HF)
    python hierarchy.py configs/nacl_hf.toml --set method.xc='"pbe0"' --set output.prefix='"runs/nacl_pbe0"'
    python show_targets.py runs/nacl_hf                      # prints the level-4 targets

Needs `pyscf` (2.15 used), `numpy`, `scipy`, Python >= 3.11.

## What is computed

| level | calculation | keys in `energies` |
|---|---|---|
| monomer | SCF of each free fragment; valence orbitals; response functions; valence virtuals; on-site stiffness `K_ff`, inverse mass `(A-B)_ff`; probes; modes | per fragment in the json |
| F | antisymmetrized product of the free fragments, one Fock build; exact electrostatics of the frozen densities | `frozen`, `electrostatic`, `exchange_repulsion` |
| 3 | `g` and `K` at the frozen state (one J/K build per rotation), one linear solve | `level3_pol`, `level3_ct_short_range`, `level3_ct_frontier`, `level3_all` |
| 1 | minimization of the full energy in the rotations (L-BFGS preconditioned with `K`) | `level1_pol`, `level1_all`, `level1_ct` |
| 2 | the same with the Fock matrix `H0 + (J - K_x/2)[dD]` (DFT; identical to level 1 for HF) | `level2_pol`, `level2_all` |
| 4 | projection of `g`, `K` on the modes; loss from the residual gradient | `level4_pol`, `level4_all`, `level4_loss_from_residual` |
| dispersion | zero-point energy of the on-site rotations with Coulomb coupling between fragments, full space and modes | `dispersion_zpe_level3`, `dispersion_zpe_level4`, `dispersion_C6_only` |
| 0 | SCF of the cluster (optionally counterpoise) | `level0_interaction`, `level0_interaction_cp` |

`pol` = rotations of a fragment's valence orbitals into its own target functions; `all` adds the rotations into the
other fragments' response functions (short-range CT) and acceptor functions (frontier CT). `level4_all` keeps the CT
rotations unrestricted next to the modes. The `ledger` holds the steps: `d01_site_space`, `d12_semilocal_response`,
`d23_second_order`, `d34_modes_pol`, the bound on level 1 from one Fock build at the level-3 orbitals, the fraction
of the polarizability the site space retains, and the mode/full ratio of the dispersion.

## Config

| key | meaning |
|---|---|
| `[system] atoms` / `xyz`, `unit` | geometry inline (`"El x y z"` lines) or an xyz file |
| `[method] xc` | `"hf"` or a PySCF functional name; VV10 is off unless `nlc = true` |
| `[method] basis`, `ecp` | basis; `ecp` name applied to elements beyond Kr |
| `[method] density_fit`, `auxbasis` | density fitting (see the caution below) |
| `[[fragment]] atoms, charge` | one entry per fragment; optional `ncore`, `acceptor`, `nlumo` |
| `[site] response` | `"natural"`: atom-centred shells from the probe response; `"full"`: all virtuals of the fragment |
| `[site] probes` | probes whose first-order orbitals generate the response functions |
| `[site.radial]` | response shells per atom and angular momentum, `default = {s=1,p=1,d=1}`, per-element overrides |
| `[site] acceptor` | `"valence_virtual"` (unoccupied part of the IAO span: antibonds; 3s of Na+), `"lumo"`, `"none"` |
| `[site] partition` | `"hirshfeld"` or `"becke"`: atomic weights of the probes inside a multi-atom fragment |
| `[modes] probes` | `charge`, `dipole`, `quadrupole`, `breathing`, `octupole`, `r2dipole` (r^2 x, the trace of the third moment) per atom (charge only for multi-atom fragments) |
| `[rotations]` | switch the three rotation classes on or off |
| `[levels] kernel` | kernel in `K` for DFT: `"jk"` (Coulomb + exact exchange, the hierarchy note's level 3) or `"full"` (adds f_xc) |
| `[levels] level0, level1, level2, dispersion, counterpoise` | what to run |
| `[output] prefix, save_hessian, save_site_matrices` | output |

Response functions (`natural`): CPHF/CPKS of the free fragment in its full virtual space for the chosen probes; for
each atom and angular momentum the radial density matrix of the one-centre parts of the first-order orbitals is
diagonalized and the leading `n` radial functions are kept. They are then orthogonalized to the fragment's occupied
orbitals and valence virtuals. The log prints the weight each kept shell carries and the fraction of the coupled
polarizability the site space retains.

Valence: the fragment's occupied orbitals above the chemical core. For a closed-shell cation the outermost closed
shell is the valence (2s2p of Na+). For single atoms the default is the outer s,p shell (`[site] valence`).

## Output arrays (`<prefix>.npz`, atomic units)

Conventions: rotation `theta[chi, i]` adds target function `chi` to valence orbital `i`; `g = dE/dtheta`,
`K = d2E/dtheta2 = 4(A+B)`. Modes are in moment variables `m` (electron convention: `m_dipole` is the change of
`<r>` summed over electrons, so the dipole moment is `-m`). The level-4 energy is

    E4 = min_m  1/2 m^T (K_on + T + G) m + m^T (d_es + d_x)

### Targets for the empirical forms (what a classical kernel should reproduce)

| array | shape | is | cmm term |
|---|---|---|---|
| `elst_pair` | (nfrag, nfrag) | exact electrostatic energy of two frozen fragment densities, penetration included | permanent shells |
| `energies.exchange_repulsion` | scalar | `E_frz - E_elst` (HF: exchange-repulsion only; DFT: also non-additive xc) | Pauli |
| `K_on` | (nmode, nmode) | block-diagonal, free-fragment `Pi^-1`: inverse polarizabilities; for a molecule the whole intramolecular block (charge flow, atomic multipoles and their couplings) | on-site stiffness |
| `d_es` | (nmode,) | neighbours' electrostatic potential (nuclei + frozen density) acting on the mode density | electrostatic drive, with penetration |
| `d_es_field_at_atom` | (nmode,) | dipole rows: exact field of the neighbours' frozen charge distributions at the atom; `d_es` minus this is the penetration into the site's own response density | point-multipole limit |
| `T` | (nmode, nmode) | Coulomb interaction of the mode densities of two fragments | induced-induced coupling, damped |
| `frag{k}_mode_density`, `frag{k}_density` | AO matrices of the fragment | the response density of each mode and the frozen density, for fitting shell shapes | response and permanent shells |
| `energies.level3_ct_*`, `g`, `K` with `rot_class` 1, 2 | | CT energies; the CT blocks of `g` (4 x coupling) and `K` (4 x gaps and kernels) | CT coupling and gap forms |
| `energies.dispersion_zpe_*`, `frag{k}_alpha_iw`, `frag{k}_mode_freq`, `frag{k}_AmB` | | zero-point dispersion; polarizability at imaginary frequency; mode frequencies; inverse mass | dispersion |
| `frag{k}_flow_kappa`, `frag{k}_flow_bonds` | | flow stiffness on the bond graph (tree-like fragments with charge modes) | split-charge constants |

### Targets for the network (what the closures cannot give and is emitted)

| array | shape | is |
|---|---|---|
| `d_x` | (nmode,) | the rest of the projected gradient: neighbours' exchange and orthogonality (exchange-polarization drive) |
| `G` | (nmode, nmode) | `K4 - K_on - T`: change of the on-site stiffness in the cluster (diagonal blocks) and the exchange/orthogonality part of the coupling (off-diagonal blocks) |
| `V_pauli_site` | (nsite, nsite) | Coulomb + exchange of the Pauli deformation density `D(0) - sum_k D_k` in the site basis: the non-additive part of the site Hamiltonian |
| `V_xc_onsite_change` | (nsite, nsite) | DFT: change of a fragment's own semilocal potential on its own functions when the neighbours are added |
| `V_x_site[k]` | (nfrag, nsite, nsite) | exact-exchange operator of free fragment `k`; the json reports the error of the separable form `k K_kk^-1 k` |
| `moments_level1/2/3/4` | (nmode,) | induced moments at each level (levels 1-3: `G^T theta`, linearized), for dipole-type losses |

`H0_site = T_kin_site + sum_k (V_es_site[k] + V_x_site[k]) + V_pauli_site + V_xc_site` holds to 1e-13. The site
basis is `site_coeff` (AO coefficients; occupied orbitals of all fragments, then target functions), labelled by
`site_fragment` and `site_kind` (`core`, `valence`, `vv`, `resp`). `V_xc_free_site[k]` (v_xc of free fragment `k`) is
saved too, but only its own-site block is meaningful: for a meta-GGA the potential of a free fragment is large on
other sites' functions wherever its own density is small.

Rotations: `rot_target`, `rot_occ` (indices into the target and occupied lists), `rot_class` (0 polarization,
1 short-range CT, 2 frontier CT), `g`, `g_es`, `K`, `theta_level*`. `mode_matrix` maps modes to rotations
(`theta = mode_matrix @ m`), `mode_label` is `fragment/atom/kind/component`.

## Checks done

- `K_ff / 4` equals the analytic `A + B` (level differences, `4(ia|jb)`, exchange terms, also range-separated) to
  1e-14 for every fragment; reported in the json as `apb_check`. `g` and `K v` agree with finite differences.
- HF: level 2 equals level 1 to all printed digits (the energy is quadratic in the density change).
- wB97M-V, Cl-Na 2.9 A against the hierarchy note's Table 3 (in brackets; that table used the fitted site functions
  and density fitting): level 1 -36.55 (-36.16), level 2 -33.98 (-33.53), level 3 -34.07 (-33.58), modes -32.84
  (-31.36) kJ/mol. The natural response functions retain 99 % of the chloride polarizability.

| run | E_frz | pol 1 / 3 / 4 | CT (level 1) | level 0 | d01 | dispersion 3 / modes |
|---|---|---|---|---|---|---|
| Cl-Na 2.9 A, HF | -458.29 | -31.04 / -31.02 / -30.19 | -1.73 | -495.56 | -4.51 | -1.24 / -0.90 |
| Cl-Na 2.9 A, wB97M-V | -458.57 | -36.55 / -34.07 / -32.84 | -4.76 | -504.41 | -4.54 | -1.25 / -0.88 |
| I-Na 3.2 A, HF | -408.74 | -40.48 / -40.66 / -39.02 | -2.92 | -460.56 | -8.41 | -1.02 / -0.71 |
| (H2O)2, HF | -6.09 | -4.07 / -4.06 / -3.98 | -4.33 | -15.08 (CP) | -0.59 | -5.45 / -5.13 |

kJ/mol. (The I-Na row was run when 4d counted as valence; single atoms now default to the outer s,p shell.) With `site.response = "full"` (all fragment virtuals, polarization only) the polarization energy is -33.11
for Cl-Na (HF) and -4.83 for the water dimer, and the dispersion -1.66 and -7.26: the nine-function site space holds
94 % and 84 % of the polarization energy and 75 % of the dispersion.

## Cautions and limits

- Closed-shell fragments only. `K` is built explicitly, one J/K build per rotation (152 for an ion pair, 304 for the
  water dimer: 9 s and 52 s on two cores), so this is for pairs, trimers and small clusters.
- Density fitting with the default auxiliary basis changed `E_frz` of Cl-Na by 1.7 kJ/mol with def2-TZVPD; give an
  `auxbasis` or leave it off for labels.
- The split between charge flow and atomic dipoles depends on `partition`. Hirshfeld weights give water an O-H flow
  stiffness of 2.7 Eh/e^2 and a flow share of 11 % of the polarizability; the IAO charge operators of the theory note
  gave 1.07 and 25 %. The span, and the level-4 energy, hardly change; the labels do.
- Many-body parts of `d_x`, `G` and `E_xr` are obtained by running the sub-clusters and subtracting.
- Not here: geometry derivatives (the coupling `W`, charge flux, bonded constants; see `bonded.py` of the theory
  note), the parameter-free level 5 (shell fits and overlap expansions; the targets for it are what is written),
  density-share weights for the semilocal potential, the gradient of the zero-point energy, inter-fragment exchange
  in the dispersion coupling.

## Species files and ct_model frames

    python species.py configs/species_wb97mv.toml [--only Na Cl]        # monomer stage for a list of species
    python ct_model_frames.py <ct_sets>/ct-scan.jsonl --pick symbols=Na,Cl --r 2.4 [--set mi13]
    python run_ct_model_examples.py <ct_sets dir>                       # the runs behind models_plan.md

`species.py` writes `<out>/<set>/<symbol>.npz` for every site set of the config (`[sets.<name>]` overrides `[site]`)
and `species.json` / `species.md`: polarizabilities of all electrons, of the valence shell and of each site set, the
level-2 (Coulomb + exchange kernel) value, quadrupole and breathing polarizabilities, C6 (also all pairs), mode
frequencies. `ct_model_frames.py` runs one frame of a ct_model set (one fragment per atom) and prints the levels next
to the frame's ALMO-EDA label; `levels.vv10 = true` adds the functional's VV10 energy at the frozen and SCF densities
so that frozen + VV10 is the label's `frz` and level 0 + VV10 its `int`.

Options added since the first version:

| key | meaning |
|---|---|
| `[site] valence` | `auto` (outer s,p shell for atoms, chemical core for molecules), `outer_sp`, `chemcore`, `all` |
| `[site] extra_probes`, `[site.extra_radial]` | a second group of probes whose shells are added in the complement of the first (`mi13`: nine multipole functions plus s', p' from `coulomb`, `ifield`, `igradient`) |
| `[site] acceptor = "radical"` | the singly occupied orbital of the atom with one more electron (monatomic cations; used automatically where PySCF's MINAO set, which stops at Ar, cannot give the valence virtuals) |
| `[levels] vv10` | evaluate the VV10 energy separately |
| json `timing`, `n_rotations` | seconds and Fock / J/K builds per stage |

## Site space and mode set study

    python mode_study.py runs/ct_model/NaCl_2.40_m9 --sets m9,m18r,m22i,full [--scale 0.9,1.25,1.6]
    python mode_analysis.py runs/modes/NaCl_2.40_m18r            # other mode sets from the saved arrays
    python manybody_targets.py runs/ct_model/ClNaCl_2.8_90_m9    # level-4 targets: cluster against the sum over pairs
    python ct_model_frames.py <set.jsonl> --pick symbols=Na,Cl --r 2.4 --set m22i --modes 19

`mode_study.py` takes the geometry and level 0 of a stored run, repeats it in each site set (`m9`, `m18r` two radial
functions per shell, `m16f` + f', `mi13`, `m25`, `m22i` = m18r + interior s', p', `full` all virtuals) and sorts the
polarization rotations of every ion by angular momentum and parity, so that mode sets can be built channel by
channel from local probes and their loss against level 3 tabulated. `mode_analysis.py` works from the saved
`.modes.npz` (no electronic structure). Results: `mode_study.md`. Site sets `m18r`, `m22i` and `--modes 9|12|19`
(nine; + r^2 x; + octupole) are available in `ct_model_frames.py`.

## Species files in the 22-function set, shell fits, Coulomb checks

    python species.py configs/species_wb97mv_m22i.toml                      # 14 species, about 30 minutes on two cores
    python shell_fits.py species_wb97mv_tzvpd_m22i --table <cmm table.json> [<second table>] --out shell_fits
    python shell_check.py species_wb97mv_tzvpd_m22i shell_fits --pairs Na-Cl:2.4,3.0 Cs-I:3.36
    python m4_coulomb_check.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4 Cs-I:3.3606

`species.py` takes `[mode_sets]` (keys `cation`, `anion`, `neutral`, or a symbol): the moments each species carries
(19 on anions and noble gases, 4 on cations). `shell_fits.py` writes `shells.json`: Z_eff and Slater shells of the
frozen density (taken from the cmm table where the ion is in it, fitted to ln n(r) otherwise), and for every mode a
spherical parent on the shell exponents whose derivatives give the mode density (the form is in the file's header),
once on the shell exponents alone (`parent`) and once with one more exponent (`parent_free`); also K_on in the moment
variables. `shell_check.py` compares the frozen electrostatics, the electrostatic drive d_es and the mode-mode
Coulomb coupling T from the fits with the exact ones, which need only the species files (no SCF on the pair; they
reproduce the generator's d_es and T to 1e-13). `m4_coulomb_check.py` puts the fitted d_es and T into the
generator's level-4 problem. Results: `shell_fits_note.md`.

## Closed-form kernels, exact pair targets, exchange drive

    python test_kernels.py                                                  # checks of the kernels
    python pair_targets.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.0,2.4,3.0
    python exchange_terms.py species_wb97mv_tzvpd_m22i shell_fits Na-Cl:2.4 --table <cmm table.json>

`slater_kernels.py` (needs mpmath): `load(shells.json)` gives the species, `Pair(A, B).evaluate(R_B - R_A)` the
frozen electrostatics, d_es on both ions' moments and T, in closed form for any direction. `pair_targets.py` gives the
exact d, d_x, K4, G of a pair from the species files with one Fock build and one response build per moment.
`exchange_terms.py` splits d_x into its pieces and evaluates the one-centre form and cmm's site potential against
it. Results: `kernels_exchange_note.md`.

`slater_orbitals.py` fits the site functions and the target images to Slater-type orbitals and gives their two-centre
overlap and kinetic integrals in closed form; `site_drive.py ... --slater 6` builds the exchange drive from site
quantities only and reports each reduction; `g_closure.py` tests the on-site G closure. Results:
`slater_integrals_note.md`.

`g_split.py` splits the on-site G into its static and response-kernel parts; `g_first_order.py ... --slater 6` gives the
first-order closure of the static part from site quantities; `second_order_density.py` fits the second-order
densities of the mode pairs for its electrostatic piece. Results: `g_closure_note.md`.

Two definitions changed with this step. The ECP operator of a fragment is no longer counted with its
electrostatic potential (`electrostatic`, `d_es`, `V_es_site`); it goes with the exchange terms (`V_ecp_site`), so
that `electrostatic` is the label's `cls_elec` for the ECP ions too. A `[[fragment]]` may carry its own `modes`
list (`ct_model_frames.py --modes 19/4`).

A response shell that the probes do not generate (the second s' of a 1s^2 ion) is dropped instead of being filled
with a numerically arbitrary function.

## Open-shell extension (radicals)

Separate modules, Hartree-Fock only, not yet driven by the TOML config:

| file | what |
|---|---|
| `radicals.py` | `UEngine`, `USpace` (determinant of non-orthogonal alpha / beta site orbitals with rotations: level F and level 1) and `noci` (Hamiltonian and overlap between two such determinants by Lowdin pairing) |
| `hsite.py` | hydrogen site functions (1s and natural response shells) |
| `h2plus.py` | H2+: frozen, bond space, site space, two-state and second-order forms against the full basis |
| `h2.py` | H2: spin-coupled pair (singlet / triplet) with rotations, full CI in the site space and the full basis, determinant levels |
| `nacl_crossing.py` | NaCl: ionic, radical-pair singlet and triplet diabats (frozen, polarized), non-orthogonal CI, RHF / UHF / CASSCF(2,2) |
| `nacl_site_space.py` | radical atoms in the ions' site space; frontier coupling of the generator against the diabatic coupling |

New probe kinds in `hierarchy.py`, usable in `[site] probes` and `[modes] probes`: `coulomb` (1/r), `ifield`
(x/r^3, ...), `igradient` (Q_2m/r^5): the potentials of sources inside the atom. See `radicals_note.pdf`.

## Closed-form level 4 on the stored pairs (2026-11-30)

- `m4f.py species_dir fits_dir runs/pairs/*.npz --out runs/m4f_closed`: level 4 from species files, shell fits and Slater integrals; writes exact, model and residual d_x and G per geometry.
- `m4f_summary.py runs/m4f_closed > table.md`: table of errors.
- `slater_kernels.radial_pair` caches compiled radial functions in `kernel_cache.sqlite` (or `$SLATER_KERNEL_CACHE`).
- Note: `m4f_note.md`.

## Network on the many-body drive, and the second-order term (2026-11-30, evening)

- `cluster_targets.py species_dir fits_dir cluster_frames.json [--drive-only] [--rows ...]`: exact level-4 drive (and stiffness) of clusters and of their pairs; writes the strictly many-body parts to `runs/clusters/`.
- `m4f_cluster.py species_dir fits_dir runs/clusters/*.npz`: closed-form pieces per neighbour and the overlap-weighted channels (needs rsfff) -> `runs/cluster_pieces/`.
- `m4f_nn.py runs/cluster_pieces [--base closed] [--overlap-term] [--mix]`: the cmm encoder (rsfff + bb, torch) on the three-body channels, factors on the pair drive; trained on the many-body drive.
- `second_order.py`, `second_order_cluster.py`, `second_order_monopole.py`: the overlap expansion of the drive with exact integrals (pairs, many-body part, reduction to site potentials).
- `m4f.py` now also returns `o2` and the second-order drive `d_x2`; `runs/m4f_closed2/` is the 60-pair run with it.
- Notes: `m4f_nn_note.md`, `second_order_note.md`.

## Closed-form many-body drive (2026-12-01)

- `second_order_dipole.py`, `second_order_allorder.py out.json files`, `second_order_ri.py out.json files`: exact-integral tests of the field form (fails), of all orders, and of the reduction of three-centre elements to one-centre blocks.
- `m4f_allorder.py species_dir fits_dir runs/cluster_pieces/*.npz`: the drive of a cluster to all orders from closed-form pieces; adds `d_ao`, `d_ao_pairsum`, `mb_ao` to each pieces file.
- `m4f_nn.py ... --closed-many-body`: network on what the closed form leaves.
- Note: `many_body_closed_note.md`.

## All-order drive: block diagnostics and repairs (2026-12-01, afternoon)

- `allorder_blocks.py species_dir fits_dir runs/pairs/X.npz [--occ fit]`: each block of the closed-form W replaced by exact integrals (pairs). `allorder_blocks_cluster.py`: the same for the many-body drive of clusters, with variants of the three-centre expansion. `two_centre_test.py`: the two-centre block in detail.
- `allorder_pairs.py species_dir fits_dir runs/pairs/*.npz [--occ fit]`: all-order drive on the stored pairs against the first- and second-order closures.
- `occupied_density.py`: fitted products of occupied orbitals (occupied-occupied blocks of a neighbour's potential).
- `slater_orbitals.true_images`: target images built in real space (switch `TRUE_IMAGES`); `m4f_allorder.py --occ fit|point --redo`.
- `allorder_summary.py runs/cluster_pieces [other]`: many-body result by salt and size.
- Note: `allorder_progress_note.md`.

## Pair-additive all-order drive + centroid feature for the many-body network (2026-12-01, evening)

- `m4f_cluster.py species_dir fits_dir runs/clusters/*.npz [--redo] [--features-only]`: per neighbour the classical drive, the first-order and the all-order pair exchange drive (`dxao_pair`), the overlap factor, the Steinhardt channels and the centroid features (`cen_a`, `cen_b`, `cen_lambda`).
- `m4f_nn.py runs/cluster_pieces --base ao --centroid-term [--linear] [--mix] [--train-max 4] --out runs/m4f_nn2`: many-body drive on top of the pair-additive model.
- `cluster_targets.py ... --max-load / --min-load`: memory guard (basis functions x sites).
- Note: `centroid_feature_note.md`.

## Network steps: bounded inputs, larger clusters, pair remainder (2026-12-01, night)

- `m4f_nn.py ... --inputs bounded [--no-pair-factors] [--train-max 6]`: intensive encoder inputs; training-size cut.
- `cluster_targets.py ... --max-memory 1200`: direct integral builds, so clusters of 10-12 ions fit in memory.
- `pair_remainder.py runs/cluster_pieces runs/pair_scan_pieces [--hold-out K-Cl,Na-F] [--scans species_dir fits_dir runs/pairs/*.npz]`: network for the non-additive remainder of the pair drive.
- `pair_scan_frames.json`: the 90 pair-scan geometries (targets in `runs/pair_scans/`, pieces in `runs/pair_scan_pieces/`).
- Note: `network_steps_note.md`.

## Pair remainder: transferable and bounded (2026-12-01, late)

- `pair_remainder.py <pieces folders> --species physical --bounded --cap 1 [--cv] [--hold-out K-Cl,Na-F] [--scans ...]`: `--cv` leaves each species pair out in turn.
- `species_inputs.json`: physical inputs per species. `pair_scan_frames_cross.json`: scans of the cross pairs.
- Note: `pair_remainder_note.md`.

## Torch port, the whole model, noble gases (2026-12-01, night)

- `m4f_torch.py species_dir fits_dir --check FILES | --forces FILES | --pieces TARGET_FILES --out DIR [--no-g]`: the pair pieces in torch (batched, differentiable in the positions); `--pieces` writes pieces files for the networks (replaces m4f_cluster.py for that; no ECP ions).
- `m4f_model.py --pair MODEL --mb MODEL [--g es-like|all|unlike|es|none] --energies PIECES --k4 runs/cluster_k4 | --forces species_dir fits_dir FILES | --xyz species_dir fits_dir file.xyz N`: closed form + both networks; end-to-end energies against the exact stiffness, autograd forces against finite differences, extxyz frames.
- `cluster_stiffness.py`: exact stiffness of whole clusters -> `runs/cluster_k4/`; `--select` writes `e2e_frames.json` (kept out of both networks with `--exclude`).
- `conditioning_study.py`: rounding noise against `slater_orbitals.RCOND_FINAL` (now 1e-6; pieces from before used 1e-10). `compare_pieces.py A B`: pair-drive error of two sets of pieces.
- `pair_remainder.py ... --hold-out-species K`, `--cv --cv-ions`; `run_noble_tests.sh`: the transfer tests. `m4f_cluster.overlap_centroid` is closed form.
- Pieces: `runs/pieces_t/{clusters,scans,scans_cross,scans_noble,e2e}`. Models: `runs/pair_remainder4/` (ions; `with_noble/`), `runs/m4f_nn4/`. Note: `torch_port_note.md`.

## Static G to all orders (2026-12-02)

- `g_allorder.py species_dir fits_dir Na-Cl:2.4 Cl-Cl:3.2`: Hessian formula with the Fock operator fixed (checked against the generator), closed form from site quantities for pairs. `g_allorder_blocks.py`, `g_allorder_blocks2.py`: block replacement.
- `cluster_static.py species_dir fits_dir PIECES runs/cluster_k4`: exact static stiffness of clusters (one Fock build), split of the stiffness error into static and kernel parts.
- `m4f_torch.py`: pieces now carry `Gao_pair`, `Goff` (static G pair by pair, in the field of the other sites unless `--no-embed`) and `Gcl` (formula on the whole cluster). `m4f_model.py --g all-order`. Default stays `es-like`. Note: `g_allorder_note.md`.

## Learned stiffness (2026-12-02, afternoon)

- `g_learn.py --train runs/pieces_g/train --k4 runs/train_k4 --test runs/pieces_t/e2e4 --test-k4 runs/cluster_k4 [--no-env] [--max-train-sites 2]`: bounded multiples of the closed-form G blocks, trained on exact stiffness. `m4f_model.py --gnet runs/g_learn/model_env_cap1.pt` uses it in place of `--g`.
- `cluster_stiffness.py` also takes pair files; `g_train_clusters.json` lists the training clusters. Note: `g_learn_note.md`.

## Many-body drive: larger clusters and energy in the loss (2026-12-02, evening)

- `m4f_nn.py PIECES ... --train-max 12 --energy-weight 1 --gnet runs/g_learn/model_env_cap1.pt --seed S --tag _name`: energy term with the model stiffness. `e2e_frames2.json`: frames excluded from training. `m4f_torch.py --no-cluster-g` skips the whole-cluster static G. Note: `mb_energy_note.md`.

## Frozen energy (2026-12-02, evening)

- `frozen_energy.py species_dir fits_dir FOLDERS`: closed-form E_x + E_orth against the exact frozen energy. `frozen_learn.py [--with-clusters]`: bounded factors on the two terms. `m4f_torch.py` pieces carry `ef1_pair`, `efx_pair`, `ef_cluster`. Note: `frozen_energy_note.md`.

## ECP ions (2026-12-02, night)

- `ecp_separable.py`: separable form of a neighbour's ECP against exact integrals. `ecp_block.py`: the block in the Slater working basis (`fit`, `block`); used by `m4f_torch.py` for Rb, Cs, I. `ecp_pairs.py`: pair drive against `runs/pairs`. `pair_scan_frames_ecp.json`: scans. Pair network: `runs/pair_remainder5/`. Note: `ecp_block_note.md`.

## One engine for CPU and GPU, full wB97M-V with its VV10 parts (2026-12-07)

- `rsfff.qcgen.hier_engine`: `Engine` (Fock, J/K, semilocal xc, VV10 potential, response kernels) and `Space` for every
  stage here; `hierarchy.Engine` / `hierarchy.Space` and `rsfff.qcgen.frozen_split` use it. `[method] backend = "auto" |
  "cpu" | "gpu"` (gpu4pyscf), `density_fit` with `auxbasis = "autoaux"` built per element (monomers, pairs and clusters
  share the functions), `xc_grid` / `nlc_grid` (Q-Chem's (99, 590) / (50, 194)). Old species files (no `backend` key)
  read as before: exact integrals, `grid_level`, no VV10, CPU; on them the targets reproduce the stored ones to 1e-9 kJ/mol.
- The VV10 split at the same orbitals: the gradient is linear in F and the Hessian-vector product in (F, dF), so
  `Space.hess_vec_parts` gives K and its VV10 part from one set of response builds, `Space.gradient(st, v_nlc)` the drive's.
  Species files carry `energy_vv10`, `K_vv10`, `Pi_inv_vv10`, `alpha_novv10`; `frozen_split` reports
  `frozen = frozen_novv10 + vv10` (`vv10_nadd`, `vv10_orth`, `vv10_grid`) and writes `d_vv10`, `K4_vv10`, `e4_novv10`, ...
- `frozen_split.frame_record(..., stiffness=True)`: the exact K4 of the cluster and of every pair (cluster_targets.py's
  fields: K4, K_pairsum, K_mb, e4, ...), one response build per mode.
- Config: `configs/species_wb97mv_vv10_df_m22i.toml`. Tests: `tests/test_hier_engine.py` (finite differences of the full
  and of the VV10 kernel, the split against an engine with VV10 off, GPU against CPU where there is a GPU).
- ChemLab (research/ct_model): job types `ct/rsfff.species` (monomer stage -> species.tar) and `ct/rsfff.frozen_split`
  (species tar input, `stiffness`, `backend`, `gpus`); workflow `hierarchy_labels` (species -> build -> targets).
  On Perlmutter: venv `/global/common/software/m3196/heindelj/envs/hier`, rsfff in `ct_model/_deps/rsfff` (sync.sh up).

### Larger frames: device assembly, e4 by conjugate gradients, and the density-fitting ceiling (2026-12-07)

- `hier_engine.Space` assembles the Hessian columns with matrix products on the engine's device (cupy on a GPU). The
  host einsums were 64 % of an 18-ion stiffness (190 of 298 s); K4 is unchanged (1e-15 against the stored targets on
  the CPU, e4 to 1e-6 kJ/mol on the GPU). A full K4 now costs ~n^3: 105 s at 18 ions, 440 s at 27 (A100, NaCl).
- `frame_record(..., stiffness="solve")` gives e4 and e4_novv10 (and x = K4^-1 d) by conjugate gradients
  preconditioned with the on-site blocks, both systems from one pair of response builds per iteration
  (`frozen_split._solve_pcg`): 7-10 iterations at 3-32 ions, the same e4 as the dense solve to 1e-6 kJ/mol, 139 s
  instead of 440 s at 27 ions. A non-positive curvature stops the solve and reports `k4_positive = false`.
- `k4_min_eig` (full K4) reports the lowest eigenvalue of K4 at unit diagonal: e4 is only defined while it is > 0.
- gpu4pyscf keeps the DF tensors in host memory once they outgrow the GPU, and they grow ~n^3 here (diffuse TZVPD,
  autoaux, the range-separated exchange's second set): 26 GB at 27 ions, 44 GB at 32, 149 GB at 48. Clusters past
  ~40 ions need a path without density fitting, with the monomer energies evaluated in the same Hamiltonian.

### Past 40 ions: no density fitting (2026-12-07)

gpu4pyscf 1.9.3 has no direct or semi-direct density fitting: `DF.use_gpu_memory` only chooses where the whole
three-index tensor lives (GPU, or pinned host memory when it does not fit), and with a range-separated functional there
are two of them. That is the n^3 host memory of the large frames (44 GB at 32 ions, 149 GB at 48). Its non-DF J/K is
integral-direct and stores nothing, so the large frames run with `density_fit = false`
(`configs/species_wb97mv_vv10_m22i.toml`, its own monomer stage: ~55 min on one A100, I- 451 s). e4 by conjugate
gradients, one A100: 18 ions 91 s (1.9 GB host), 48 ions 734 s (8.4 GB), 64 ions 1556 s (18.8 GB), 10 iterations, K4
positive. Against DF on the same 18-ion frame: e4 -203.038 vs -203.043, frozen -6203.07 vs -6203.01 kJ/mol. The
two sets are each consistent with their own monomers; do not mix a DF species folder with non-DF clusters.
(`Engine.resp_jk` now takes the device arrays the space's `hess_vec` hands it; the jk kernel of the species stage had
failed on a GPU since the device assembly.)
