"""Tests for the infinite-cylinder C6 moire interaction map and model builder."""

import importlib.util
import logging
import math
import unittest
from pathlib import Path

import numpy as np
from alice import build_hamiltonian, build_ihamiltonian, init_imps, init_mps, observe, vumps
from alice.network.autoimpo import window_mpo
from alice.network.interaction import Interaction1Site, Interaction2Site, InteractionNSite
from alice.physics.geometry import build_geometry
from nicole import load_space

ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


imap = load_module("imoire_c6_map", ROOT / "intrcmaps/intrcmap_imoire_c6.py")
imod = load_module("imoire_c6_model", ROOT / "models/model_imoire_c6.py")
fmap = load_module("moire_c6_map", ROOT / "intrcmaps/intrcmap_moire_c6.py")
fmod = load_module("moire_c6_model", ROOT / "models/model_moire_c6.py")


def chain_geo(lx, ny=2, bcx="IBC"):
    return build_geometry({"lattice": "chain", "lx": lx, "bcx": bcx, "ny": ny})


def build(L=4, ny=2, **kwargs):
    geo = chain_geo(L, ny=ny, bcx="IBC")
    terms = imap.intrcmap_imoire_c6(geo)
    defaults = {
        "symmetry": "U1",
        "lB": 1.0,
        "ny": ny,
        "V0": 0.3,
        "lam": 2.0,
        "delta": 0.0,
        "cpl_rtol": 1e-10,
        "int_tol": 1e-12,
    }
    defaults.update(kwargs)
    spc, ops = imod.build_imoire_c6(terms, L, **defaults)
    return terms, spc, ops


class ValidationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.INFO)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_intrcmap_requires_chain_ibc(self):
        with self.assertRaisesRegex(ValueError, "bcx='IBC'"):
            imap.intrcmap_imoire_c6(chain_geo(4, ny=2, bcx="OBC"))
        with self.assertRaisesRegex(ValueError, "bcx='IBC'"):
            imap.intrcmap_imoire_c6(chain_geo(4, ny=2, bcx="PBC"))
        sq = build_geometry({"lattice": "square", "lx": 2, "ly": 2, "bcx": "IBC"})
        with self.assertRaisesRegex(ValueError, "lattice='chain'"):
            imap.intrcmap_imoire_c6(sq)

    def test_periodicity_requires_2ny_when_V0_nonzero(self):
        # C6 hopping alternates sign every ny, so L = ny is NOT periodic.
        with self.assertRaisesRegex(ValueError, "multiple of 2 \\* ny"):
            build(L=2, ny=2, V0=0.3)
        with self.assertRaisesRegex(ValueError, "multiple of 2 \\* ny"):
            build(L=6, ny=4, V0=0.3)
        # V0 == 0 lifts the 2*ny one-body periodicity requirement.
        terms, _spc, ops = build(L=2, ny=3, V0=0.0, cpl_rtol=1e-8)
        self.assertGreater(len(terms), 4)
        self.assertEqual(ops["_moire_params"]["L"], 2)

    def test_parameter_and_filling_validation(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            build(U0=1.0, C=1.0)
        with self.assertRaisesRegex(ValueError, "vtol"):
            build(vtol=1e-8)
        with self.assertRaisesRegex(ValueError, "cpl_rtol"):
            build(cpl_rtol=0.0)
        with self.assertRaisesRegex(ValueError, "lam"):
            build(lam=-1.0)
        with self.assertRaisesRegex(ValueError, "rational string"):
            build(L=6, ny=3, filling=1.0 / 3.0)
        with self.assertRaisesRegex(ValueError, "divisible by 3"):
            build(L=4, ny=2, filling="1/3")
        with self.assertRaisesRegex(ValueError, "symmetry='Z2'"):
            build(L=4, ny=2, symmetry="Z2", filling="1/2")


class AnchoringAndExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.INFO)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_destructive_interference_hops_and_sign_alternation(self):
        terms, _spc, ops = build(L=4, ny=2, V0=0.3, C=0.0, delta=0.0)
        hops = {
            intr.leading_site: intr
            for intr in terms
            if isinstance(intr, Interaction2Site) and "HOP" in intr.label
        }
        t = ops["_moire_params"]["t"]
        self.assertEqual(set(hops), {0, 1, 2, 3})
        # n = 0 and n = 2 cancel destructively; n = 1 and n = 3 carry opposite signs.
        self.assertEqual(hops[0].cpl, 0.0)
        self.assertEqual(hops[2].cpl, 0.0)
        self.assertAlmostEqual(hops[1].cpl, -2.0 * t, places=12)
        self.assertAlmostEqual(hops[3].cpl, +2.0 * t, places=12)
        self.assertNotIn("IBC", hops[1].label)
        self.assertIn("IBC", hops[3].label)

    def test_anchoring_and_hermitian_conjugate_bijection(self):
        L, ny = 4, 2
        terms, _spc, _ops = build(L=L, ny=ny, delta=0.25, cpl_rtol=1e-8)
        seen_nsite = set()
        pair_map = {}

        for intr in terms:
            if isinstance(intr, InteractionNSite):
                s_min = min(intr.sites)
                s_max = max(intr.sites)
                self.assertGreaterEqual(s_min, 0)
                self.assertLess(s_min, L)
                self.assertEqual(len(intr.tnsrs), s_max - s_min + 1)
                self.assertEqual(s_max >= L, "IBC" in intr.label)
                key = tuple(intr.sites)
                self.assertNotIn(key, seen_nsite)
                seen_nsite.add(key)
                if "PAIR" in intr.label:
                    pair_map[key] = intr.cpl

        self.assertGreater(len(pair_map), 0)
        for (m, n, k, l), cpl in pair_map.items():
            hc = (l, k, n, m)
            self.assertIn(hc, pair_map)
            self.assertAlmostEqual(pair_map[hc], cpl, places=14)
            self.assertEqual(min(m, n, k, l), min(hc))
            self.assertEqual(max(m, n, k, l), max(hc))

    def test_window_mpo_matches_finite_moire_c6(self):
        """Open window cut from infinite iMPO matches finite build_hamiltonian."""
        for ny, N, L_win, delta in [(2, 4, 8, 0.0), (2, 4, 8, 0.37), (3, 6, 12, -0.2)]:
            with self.subTest(ny=ny, N=N, L_win=L_win, delta=delta):
                inf_terms, spc_i, _ = build(
                    L=N, ny=ny, V0=0.3, U0=0.4, lam=2.0, delta=delta,
                    ph_correction=False, cpl_rtol=1e-10,
                )
                impo = build_ihamiltonian(inf_terms, N, spc_i)
                wmpo = window_mpo(impo, L_win)

                fin_geo = build_geometry({"lattice": "chain", "lx": L_win, "ny": ny})
                fin_terms = fmap.intrcmap_moire_c6(fin_geo)
                spc_f, _ = fmod.build_moire_c6(
                    fin_terms, L_win, ny=ny, V0=0.3, U0=0.4, lam=2.0, delta=delta,
                    ph_correction=False, cpl_rtol=1e-10,
                )
                fmpo = build_hamiltonian(fin_terms, L_win, spc_f)

                pspc, pops = load_space("Ferm", "U1")
                mps = init_mps(L_win, pspc, pops, bond_dim=10, seed=13)
                self.assertAlmostEqual(
                    observe(mps, wmpo), observe(mps, fmpo), places=12,
                )

    def test_bulk_particle_hole_complement_symmetry(self):
        terms, spc, ops = build(L=4, ny=2, V0=0.0, mu=0.0, ph_correction=True, cpl_rtol=1e-8)
        impo = build_ihamiltonian(terms, 4, spc, trunc={"thresh": 1e-10})
        pspc, pops = load_space("Ferm", "U1")
        imps_a = init_imps(4, pspc, pops, bond_dim=1, config=[1, 1, 0, 0])
        imps_b = init_imps(4, pspc, pops, bond_dim=1, config=[0, 0, 1, 1])
        self.assertAlmostEqual(
            vumps.energy_density(imps_a, impo, tol=1e-12),
            vumps.energy_density(imps_b, impo, tol=1e-12),
            places=10,
        )
        self.assertGreater(ops["_moire_ph_mu"], 0.0)


class VUMPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.WARNING)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_noninteracting_c6_band_energy_matches_bloch_integral(self):
        """At C=0, ny=2, delta=0, VUMPS matches the exact 4-band ground-state energy."""
        ny, L, V0, delta = 2, 4, 0.3, 0.0
        terms, spc, ops = build(
            L=L, ny=ny, V0=V0, C=0.0, delta=delta, ph_correction=False,
        )
        impo = build_ihamiltonian(terms, L, spc)

        # At ny=2, delta=0, V0>0 (t = -V0 exp(-pi/sqrt(3)) < 0), the even
        # sublattice forms a flat band at 2t = -2|t|, while the odd sublattice
        # spans [-2|t|, +6|t|]. At half filling the lowest two bands are the
        # flat band, giving exact energy per site e0 = t.
        e_exact = ops["_moire_params"]["t"]

        pspc, pops = load_space("Ferm", "U1")
        imps = init_imps(L, pspc, pops, bond_dim=8, seed=2)
        summary = vumps.run(
            imps, impo,
            vumps.Options(scheme="2s", n_iters=15, max_bond=16, grad_tol=1e-8, env_tol=1e-9),
        )
        self.assertAlmostEqual(summary.energy, e_exact, places=10)

    def test_interacting_half_filling_u1_and_z2(self):
        terms_u1, spc_u1, _ = build(L=4, ny=2, V0=0.3, C=1.0, lam=2.0, cpl_rtol=1e-8)
        impo_14 = build_ihamiltonian(terms_u1, 4, spc_u1)
        impo_8 = build_ihamiltonian(terms_u1, 4, spc_u1, trunc={"thresh": 1e-8})
        self.assertLess(max(impo_8.bond_dims), max(impo_14.bond_dims))

        pspc, pops = load_space("Ferm", "U1")
        imps = init_imps(4, pspc, pops, bond_dim=6, seed=42)
        summary = vumps.run(
            imps, impo_8,
            vumps.Options(scheme="2s", n_iters=8, max_bond=12, grad_tol=1e-6, env_tol=1e-10),
        )
        self.assertTrue(math.isfinite(summary.energy))
        self.assertLess(summary.gradients[-1], summary.gradients[0])

        terms_z2, spc_z2, _ = build(
            L=4, ny=2, symmetry="Z2", V0=0.3, C=1.0, lam=2.0, cpl_rtol=1e-8,
        )
        impo_z2 = build_ihamiltonian(terms_z2, 4, spc_z2, trunc={"thresh": 1e-8})
        pspc_z2, pops_z2 = load_space("Ferm", "Z2")
        e_u1 = vumps.energy_density(
            init_imps(4, pspc, pops, bond_dim=1, config=[1, 0, 1, 0]), impo_8, tol=1e-11,
        )
        e_z2 = vumps.energy_density(
            init_imps(4, pspc_z2, pops_z2, bond_dim=1, config=[1, 0, 1, 0]), impo_z2, tol=1e-11,
        )
        self.assertAlmostEqual(e_u1, e_z2, places=8)

    def test_shifted_u1_one_third_filling(self):
        """Shifted-U(1) filling='1/3' on C6 ny=3, L=6 reproduces product-state energy."""
        terms, spc, ops = build(
            L=6, ny=3, filling="1/3", V0=0.3, C=1.0, lam=2.0,
            ph_correction=True, cpl_rtol=1e-8,
        )
        self.assertEqual([s.charge for s in spc.sectors], [-1, 2])
        impo = build_ihamiltonian(terms, 6, spc, trunc={"thresh": 1e-7})

        config = [1, 0, 0, 1, 0, 0]
        imps = init_imps(6, spc, ops, bond_dim=1, config=config)
        measured = vumps.energy_density(imps, impo, tol=1e-11)

        B = ops["_moire_B"]
        ph_mu = ops["_moire_ph_mu"]
        dens_sum = sum(
            intr.cpl for intr in terms
            if isinstance(intr, InteractionNSite)
            and "DENS" in intr.label
            and intr.sites[0] in (0, 3)
            and (intr.sites[1] - intr.sites[0]) % 3 == 0
        )
        expected = (float(B[0, 0].real + B[3, 3].real) - 2.0 * ph_mu + dens_sum) / 6.0
        self.assertAlmostEqual(measured, expected, places=7)

    def test_build_interaction_dispatcher_with_shifted_filling(self):
        """Alice's build_interaction forwards default build_fermionic; filling='1/3' still works."""
        from alice import build_interaction

        cfg = {
            "geometry": {"lattice": "chain", "lx": 6, "bcx": "IBC", "ny": 3},
            "model": {
                "category": "fermionic", "label": "iMoireC6", "symmetry": "U1",
                "filling": "1/3", "ny": 3, "V0": 0.3, "C": 1.0, "lam": 2.0,
                "cpl_rtol": 1e-8,
            },
            "plugin": {
                "intrcmap": f"{ROOT}/intrcmaps/intrcmap_imoire_c6.py:intrcmap_imoire_c6",
                "model": f"{ROOT}/models/model_imoire_c6.py:build_imoire_c6",
            },
        }
        interactions, spc, geo = build_interaction(cfg)
        self.assertEqual(geo.L, 6)
        self.assertEqual([s.charge for s in spc.sectors], [-1, 2])
        self.assertGreater(len(interactions), 12)


if __name__ == "__main__":
    unittest.main()
