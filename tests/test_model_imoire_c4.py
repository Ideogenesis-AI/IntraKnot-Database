"""Tests for the infinite-cylinder C4 moire interaction map and model builder."""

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


imap = load_module("imoire_c4_map", ROOT / "intrcmaps/intrcmap_imoire_c4.py")
imod = load_module("imoire_c4_model", ROOT / "models/model_imoire_c4.py")
fmap = load_module("moire_c4_map", ROOT / "intrcmaps/intrcmap_moire_c4.py")
fmod = load_module("moire_c4_model", ROOT / "models/model_moire_c4.py")


def chain_geo(lx, ny=2, bcx="IBC"):
    return build_geometry({"lattice": "chain", "lx": lx, "bcx": bcx, "ny": ny})


def build(L=2, ny=2, **kwargs):
    geo = chain_geo(L, ny=ny, bcx="IBC")
    terms = imap.intrcmap_imoire_c4(geo)
    defaults = {
        "symmetry": "U1",
        "lB": 1.0,
        "ny": ny,
        "V0": 0.3,
        "lam": 2.0,
        "cpl_rtol": 1e-10,
        "int_tol": 1e-12,
    }
    defaults.update(kwargs)
    spc, ops = imod.build_imoire_c4(terms, L, **defaults)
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
            imap.intrcmap_imoire_c4(chain_geo(4, ny=2, bcx="OBC"))
        with self.assertRaisesRegex(ValueError, "bcx='IBC'"):
            imap.intrcmap_imoire_c4(chain_geo(4, ny=2, bcx="PBC"))
        sq = build_geometry({"lattice": "square", "lx": 2, "ly": 2, "bcx": "IBC"})
        with self.assertRaisesRegex(ValueError, "lattice='chain'"):
            imap.intrcmap_imoire_c4(sq)

    def test_periodicity_validation_depends_on_V0(self):
        # V0 != 0 requires L % ny == 0.
        with self.assertRaisesRegex(ValueError, "multiple of ny"):
            build(L=4, ny=3, V0=0.3)
        # V0 == 0 allows any L compatible with filling denominator (e.g. L=2 at ny=3).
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
            build(lam=0.0)
        with self.assertRaisesRegex(ValueError, "rational string"):
            build(L=3, ny=3, filling=1.0 / 3.0)
        with self.assertRaisesRegex(ValueError, "divisible by 3"):
            build(L=2, ny=2, filling="1/3")
        with self.assertRaisesRegex(ValueError, "0 < p < q"):
            build(L=2, ny=2, filling="2/2")
        with self.assertRaisesRegex(ValueError, "symmetry='Z2'"):
            build(L=2, ny=2, symmetry="Z2", filling="1/2")


class AnchoringAndExactnessTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.INFO)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_anchoring_and_hermitian_conjugate_bijection(self):
        L, ny = 4, 2
        terms, _spc, _ops = build(L=L, ny=ny, cpl_rtol=1e-8)
        seen_nsite = set()
        pair_map = {}

        for intr in terms:
            if isinstance(intr, Interaction1Site):
                self.assertGreaterEqual(intr.site, 0)
                self.assertLess(intr.site, L)
            elif isinstance(intr, Interaction2Site):
                self.assertGreaterEqual(intr.leading_site, 0)
                self.assertLess(intr.leading_site, L)
                self.assertEqual(intr.terminal_site, intr.leading_site + ny)
                self.assertEqual(intr.terminal_site >= L, "IBC" in intr.label)
            elif isinstance(intr, InteractionNSite):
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

        # Every pair term (m, n, k, l) has its exact h.c. (l, k, n, m) with
        # identical coupling and the same anchored window [s_min, s_max].
        self.assertGreater(len(pair_map), 0)
        for (m, n, k, l), cpl in pair_map.items():
            hc = (l, k, n, m)
            self.assertIn(hc, pair_map)
            self.assertAlmostEqual(pair_map[hc], cpl, places=14)
            self.assertEqual(min(m, n, k, l), min(hc))
            self.assertEqual(max(m, n, k, l), max(hc))

    def test_window_mpo_matches_finite_moire_c4(self):
        """Open window cut from infinite iMPO matches finite build_hamiltonian."""
        for ny, N, L_win in [(2, 2, 8), (3, 6, 12)]:
            with self.subTest(ny=ny, N=N, L_win=L_win):
                # ph_correction=False so finite edges and infinite bulk share
                # identical diagonal elements on the cut window.
                inf_terms, spc_i, _ = build(
                    L=N, ny=ny, V0=0.3, U0=0.4, lam=2.0,
                    ph_correction=False, cpl_rtol=1e-10,
                )
                impo = build_ihamiltonian(inf_terms, N, spc_i)
                wmpo = window_mpo(impo, L_win)

                fin_geo = build_geometry({"lattice": "chain", "lx": L_win, "ny": ny})
                fin_terms = fmap.intrcmap_moire_c4(fin_geo)
                spc_f, _ = fmod.build_moire_c4(
                    fin_terms, L_win, ny=ny, V0=0.3, U0=0.4, lam=2.0,
                    ph_correction=False, cpl_rtol=1e-10,
                )
                fmpo = build_hamiltonian(fin_terms, L_win, spc_f)

                pspc, pops = load_space("Ferm", "U1")
                mps = init_mps(L_win, pspc, pops, bond_dim=10, seed=7)
                self.assertAlmostEqual(
                    observe(mps, wmpo), observe(mps, fmpo), places=12,
                )

    def test_bulk_particle_hole_complement_symmetry(self):
        """At V0=0, mu=0, ph_correction=True, complementary product states match."""
        terms, spc, ops = build(L=4, ny=2, V0=0.0, mu=0.0, ph_correction=True, cpl_rtol=1e-8)
        impo = build_ihamiltonian(terms, 4, spc, trunc={"thresh": 1e-10})
        pspc, pops = load_space("Ferm", "U1")
        imps_a = init_imps(4, pspc, pops, bond_dim=1, config=[1, 1, 0, 0])
        imps_b = init_imps(4, pspc, pops, bond_dim=1, config=[0, 0, 1, 1])
        ea = vumps.energy_density(imps_a, impo, tol=1e-12)
        eb = vumps.energy_density(imps_b, impo, tol=1e-12)
        self.assertAlmostEqual(ea, eb, places=10)
        self.assertGreater(ops["_moire_ph_mu"], 0.0)


class VUMPSTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logging.disable(logging.WARNING)

    @classmethod
    def tearDownClass(cls):
        logging.disable(logging.NOTSET)

    def test_noninteracting_c4_band_energy_matches_bloch_integral(self):
        """At C=0, ny=2, VUMPS reproduces the exact 2-band Bloch integral."""
        ny, L, V0 = 2, 2, 0.3
        terms, spc, _ops = build(L=L, ny=ny, V0=V0, C=0.0, ph_correction=False)
        impo = build_ihamiltonian(terms, L, spc)

        # For ny=2, even sites have onsite +2t and hop t at distance 2 (same
        # sublattice), giving bands E_+(k) = +2t + 2t cos(k) and
        # E_-(k) = -2t + 2t cos(k). At half filling, fill all k with E < 0:
        # E_+ >= 0 everywhere and E_- <= 0 everywhere, so the entire lower band
        # is filled -> energy per site = (1/2) * mean(E_-) = -t.
        t = V0 * math.exp(-0.5 * math.pi)
        e_exact = -t

        pspc, pops = load_space("Ferm", "U1")
        imps = init_imps(L, pspc, pops, bond_dim=4, seed=1)
        summary = vumps.run(
            imps, impo,
            vumps.Options(scheme="2s", n_iters=15, max_bond=8, grad_tol=1e-8, env_tol=1e-9),
        )
        self.assertAlmostEqual(summary.energy, e_exact, places=8)

    def test_interacting_half_filling_u1_and_z2(self):
        """Interacting C4 at ny=2 runs cleanly in both U1 and Z2 symmetries."""
        terms_u1, spc_u1, _ = build(L=2, ny=2, V0=0.3, C=1.0, lam=2.0, cpl_rtol=1e-8)
        impo_14 = build_ihamiltonian(terms_u1, 2, spc_u1)
        impo_8 = build_ihamiltonian(terms_u1, 2, spc_u1, trunc={"thresh": 1e-8})
        self.assertLess(max(impo_8.bond_dims), max(impo_14.bond_dims))

        pspc, pops = load_space("Ferm", "U1")
        imps = init_imps(2, pspc, pops, bond_dim=6, seed=42)
        summary = vumps.run(
            imps, impo_8,
            vumps.Options(scheme="2s", n_iters=10, max_bond=12, grad_tol=1e-6, env_tol=1e-10),
        )
        self.assertTrue(math.isfinite(summary.energy))
        self.assertLess(summary.gradients[-1], summary.gradients[0])

        # Z2 grand-canonical energy density on an even-parity 4-site cell matches U1.
        terms_u1_4, spc_u1_4, _ = build(L=4, ny=2, V0=0.3, C=1.0, lam=2.0, cpl_rtol=1e-8)
        impo_u1_4 = build_ihamiltonian(terms_u1_4, 4, spc_u1_4, trunc={"thresh": 1e-7})
        terms_z2, spc_z2, _ = build(
            L=4, ny=2, symmetry="Z2", V0=0.3, C=1.0, lam=2.0, cpl_rtol=1e-8,
        )
        impo_z2 = build_ihamiltonian(terms_z2, 4, spc_z2, trunc={"thresh": 1e-7})
        pspc_z2, pops_z2 = load_space("Ferm", "Z2")
        e_u1 = vumps.energy_density(
            init_imps(4, pspc, pops, bond_dim=1, config=[1, 0, 1, 0]), impo_u1_4, tol=1e-11,
        )
        e_z2 = vumps.energy_density(
            init_imps(4, pspc_z2, pops_z2, bond_dim=1, config=[1, 0, 1, 0]), impo_z2, tol=1e-11,
        )
        self.assertAlmostEqual(e_u1, e_z2, places=8)

    def test_shifted_u1_one_third_filling(self):
        """Shifted-U(1) filling='1/3' reproduces exact product-state energy density."""
        terms, spc, ops = build(
            L=3, ny=3, filling="1/3", V0=0.3, C=1.0, lam=2.0,
            ph_correction=True, cpl_rtol=1e-8,
        )
        self.assertEqual([s.charge for s in spc.sectors], [-1, 2])
        impo = build_ihamiltonian(terms, 3, spc, trunc={"thresh": 1e-7})

        # Product state [1, 0, 0] repeats with occupied sites at 0, 3, 6, ...
        imps = init_imps(3, spc, ops, bond_dim=1, config=[1, 0, 0])
        measured = vumps.energy_density(imps, impo, tol=1e-11)

        B = ops["_moire_B"]
        ph_mu = ops["_moire_ph_mu"]
        dens_sum = sum(
            intr.cpl for intr in terms
            if isinstance(intr, InteractionNSite)
            and "DENS" in intr.label
            and intr.sites[0] == 0
            and (intr.sites[1] - intr.sites[0]) % 3 == 0
        )
        expected = (float(B[0, 0].real) - ph_mu + dens_sum) / 3.0
        self.assertAlmostEqual(measured, expected, places=7)

    def test_build_interaction_dispatcher_with_shifted_filling(self):
        """Alice's build_interaction forwards default build_fermionic; filling='1/3' still works."""
        from alice import build_interaction

        cfg = {
            "geometry": {"lattice": "chain", "lx": 3, "bcx": "IBC", "ny": 3},
            "model": {
                "category": "fermionic", "label": "iMoireC4", "symmetry": "U1",
                "filling": "1/3", "ny": 3, "V0": 0.3, "C": 1.0, "lam": 2.0,
                "cpl_rtol": 1e-8,
            },
            "plugin": {
                "intrcmap": f"{ROOT}/intrcmaps/intrcmap_imoire_c4.py:intrcmap_imoire_c4",
                "model": f"{ROOT}/models/model_imoire_c4.py:build_imoire_c4",
            },
        }
        interactions, spc, geo = build_interaction(cfg)
        self.assertEqual(geo.L, 3)
        self.assertEqual([s.charge for s in spc.sectors], [-1, 2])
        self.assertGreater(len(interactions), 6)


if __name__ == "__main__":
    unittest.main()
