"""Check the C6 moire cylinder against the projected six-harmonic potential.

The coefficient checks follow the cylinder reduction: six equal-length
harmonics, an onsite cosine, and a sine-modulated hop of length `ny` that is
not wrapped. Passing a positive amplitude into `_c6_harmonics` reproduces the
note's positive-coefficient benchmark. The builder stores the opposite sign:
settings `V0` assigns each harmonic the Fourier coefficient `-V0`.
"""

import importlib.util
import logging
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from alice.network import build_hamiltonian, init_mps, observe
from alice.network.interaction import Interaction1Site, Interaction2Site
from alice.network.observe import _real_scalar
from nicole import Direction, einsum, identity


ROOT = Path(__file__).resolve().parents[1]


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


model = load_module("moire_c6_model", ROOT / "models/model_moire_c6.py")
intrcmap = load_module("moire_c6_map", ROOT / "intrcmaps/intrcmap_moire_c6.py")

logging.getLogger("moire_c6_model").setLevel(logging.WARNING)
logging.getLogger("moire_c6_map").setLevel(logging.WARNING)
logging.getLogger("alice").setLevel(logging.WARNING)


def note_closed_form(N, ny, t, delta=0.0):
    """Onsite cosine and `ny`-step sine, stopping at the open window edge."""
    matrix = np.zeros((N, N), dtype=float)
    for n in range(N):
        matrix[n, n] = 2.0 * t * np.cos(2.0 * np.pi * n / ny + 2.0 * delta)
        m = n + ny
        if m < N:
            hop = -2.0 * t * np.sin(np.pi * n / ny + delta)
            matrix[m, n] = hop
            matrix[n, m] = hop
    return matrix


def build(N=6, ny=2, **parameters):
    terms = intrcmap.intrcmap_moire_c6(SimpleNamespace(lx=N, cfg={"ny": ny}))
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
    defaults.update(parameters)
    space, info = model.build_moire_c6(terms, N, **defaults)
    return terms, space, info


def matrix_element(bra, ket, mpo):
    """Return ⟨bra|mpo|ket⟩ for two product states in one charge sector."""
    env = identity(bra[0].indices[0])
    env.retag([0, 1], ["braL", "ketL"])
    env.insert_index(1, direction=Direction.OUT, itag=mpo[0].itags[0])
    for i in range(len(bra)):
        bra_site = bra[i].clone()
        ket_site = ket[i].clone()
        bra_site.retag([0, 1], [f"b{i:02d}", f"b{i + 1:02d}"])
        ket_site.retag([0, 1], [f"k{i:02d}", f"k{i + 1:02d}"])
        if i == 0:
            env.retag([0, 2], ["b00", "k00"])
        env = einsum(
            "aob,acr,oprs,bds->cpd", env, bra_site.conj(), mpo[i], ket_site,
        )
    return _real_scalar(env, "⟨bra|H|ket⟩")


def safe_observe(mps, mpo):
    try:
        return observe(mps, mpo)
    except StopIteration:
        return 0.0


class GeometryTests(unittest.TestCase):
    def test_benchmark_lengths(self):
        a, Ly, _alpha, G, dX = model._c6_geometry(1.0, 2)
        self.assertAlmostEqual(a, 2.693547374177197)
        self.assertAlmostEqual(Ly, 2.0 * a)
        # ΔX = √3 a / (2 Ny) and also 2π ℓ_B² / Ly.
        self.assertAlmostEqual(dX, np.sqrt(3.0) * a / 4.0)
        self.assertAlmostEqual(G * dX, np.pi)

    def test_projected_amplitude(self):
        f6 = np.exp(-np.pi / np.sqrt(3.0))
        self.assertAlmostEqual(f6, 0.16303353482158048)
        self.assertAlmostEqual(0.3 * f6, 0.04891006044647414)


class OneBodyTests(unittest.TestCase):
    def test_benchmark_matrix(self):
        lB, ny, N, amplitude = 1.0, 2, 6, 0.3
        _a, Ly, _alpha, G, _dX = model._c6_geometry(lB, ny)
        matrix = model.onebody_matrix(N, Ly, lB, model._c6_harmonics(amplitude, G))
        t = amplitude * np.exp(-np.pi / np.sqrt(3.0))
        scale = np.array([
            [2, 0, 0, 0, 0, 0],
            [0, -2, 0, -2, 0, 0],
            [0, 0, 2, 0, 0, 0],
            [0, -2, 0, -2, 0, 2],
            [0, 0, 0, 0, 2, 0],
            [0, 0, 0, 2, 0, -2],
        ], dtype=float)
        np.testing.assert_allclose(matrix.real, t * scale, atol=1e-12)
        self.assertLess(np.max(np.abs(matrix.imag)), 1e-12)

    def test_closed_form_grid(self):
        """The note's validation set, plus a nonzero origin phase."""
        amplitude = 0.3
        t = amplitude * np.exp(-np.pi / np.sqrt(3.0))
        for ny in (1, 2, 3, 4, 7):
            N = 6 * ny
            _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, ny)
            for delta in (0.0, 0.37, -1.2):
                x0 = 2.0 * delta / G
                matrix = model.onebody_matrix(
                    N, Ly, 1.0, model._c6_harmonics(amplitude, G), x0=x0,
                )
                reference = note_closed_form(N, ny, t, delta)
                self.assertLess(np.max(np.abs(matrix.real - reference)), 1e-12)

    def test_negative_amplitude_flips_the_matrix(self):
        _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, 3)
        positive = model.onebody_matrix(12, Ly, 1.0, model._c6_harmonics(0.3, G))
        negative = model.onebody_matrix(12, Ly, 1.0, model._c6_harmonics(-0.3, G))
        np.testing.assert_allclose(negative, -positive, atol=1e-12)

    def test_open_window_does_not_wrap(self):
        _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, 3)
        matrix = model.onebody_matrix(5, Ly, 1.0, model._c6_harmonics(0.3, G))
        # Only separations of ny = 3 are generated. A wrapped bond would land
        # on some other separation, for example 4 → 7 ≡ 2.
        for i in range(5):
            for j in range(5):
                if i != j and abs(i - j) != 3:
                    self.assertLess(abs(matrix[i, j]), 1e-14)
        # n = 0 is the sine zero; n = 1 is a real open-window bond.
        self.assertLess(abs(matrix[3, 0]), 1e-12)
        self.assertGreater(abs(matrix[4, 1]), 1e-8)

    def test_ny1_hopping_vanishes_at_zero_twist(self):
        _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, 1)
        matrix = model.onebody_matrix(8, Ly, 1.0, model._c6_harmonics(0.3, G))
        off = matrix.copy()
        np.fill_diagonal(off, 0.0)
        self.assertLess(np.max(np.abs(off)), 1e-12)

    def test_oblique_pair_cancels_on_the_benchmark_zero_bond(self):
        """The zero entries are interference, not omitted harmonics."""
        _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, 2)
        harmonics = model._c6_harmonics(0.3, G)
        forward = [harmonic for harmonic in harmonics if harmonic[1] > 0]
        self.assertEqual(len(forward), 2)
        parts = [
            model.onebody_matrix(6, Ly, 1.0, [harmonic], imag_tol=1.0)
            for harmonic in forward
        ]
        t = 0.3 * np.exp(-np.pi / np.sqrt(3.0))
        # Each harmonic has weight t; together they cancel on bond 0 → 2.
        self.assertAlmostEqual(abs(parts[0][2, 0]), t)
        self.assertAlmostEqual(abs(parts[1][2, 0]), t)
        self.assertLess(abs(parts[0][2, 0] + parts[1][2, 0]), 1e-12)

    def test_twist_matches_guiding_center_offset(self):
        lB, ny, phi_y = 1.0, 4, 0.8
        _a, Ly, _alpha, G, _dX = model._c6_geometry(lB, ny)
        delta = phi_y / (2.0 * ny)
        x0 = lB ** 2 * phi_y / Ly
        harmonics = model._c6_harmonics(0.3, G)
        from_delta = model.onebody_matrix(16, Ly, lB, harmonics, x0=2.0 * delta / G)
        from_twist = model.onebody_matrix(16, Ly, lB, harmonics, x0=x0)
        np.testing.assert_allclose(from_delta, from_twist, atol=1e-12)

    def test_open_chain_lies_in_the_bulk_band(self):
        """For a positive Fourier coefficient the chain spans [-6t, 3t]."""
        ny, N, amplitude = 5, 200, 0.3
        _a, Ly, _alpha, G, _dX = model._c6_geometry(1.0, ny)
        matrix = model.onebody_matrix(N, Ly, 1.0, model._c6_harmonics(amplitude, G))
        t = amplitude * np.exp(-np.pi / np.sqrt(3.0))
        evals = np.linalg.eigvalsh(matrix.real)
        self.assertGreaterEqual(evals.min(), -6.0 * t - 1e-8)
        self.assertLessEqual(evals.max(), 3.0 * t + 1e-8)


class BuilderTests(unittest.TestCase):
    def test_hopping_count_and_site_dependent_sign(self):
        N, ny = 6, 2
        terms, _space, info = build(N=N, ny=ny, C=0.0)
        hops = [
            term for term in terms
            if isinstance(term, Interaction2Site) and "HOP" in term.label
        ]
        self.assertEqual(len(hops), N - ny)
        matrix = info["_moire_B"]
        t = info["_moire_params"]["t"]
        # n = 0 is a destructive zero and is dropped. n = 1 carries -2t,
        # and t = -V0 exp(−π/√3).
        by_i = {term.leading_site: term for term in hops}
        self.assertEqual(by_i[0].cpl, 0.0)
        self.assertAlmostEqual(by_i[1].cpl, -2.0 * t)
        self.assertAlmostEqual(by_i[1].cpl, matrix[1 + ny, 1].real)
        self.assertAlmostEqual(by_i[3].cpl, 2.0 * t)

    def test_zero_potential_drops_one_body(self):
        """With the particle-hole term off, V0 = 0 leaves no one-body couplings."""
        terms, _space, info = build(N=6, V0=0.0, C=0.0, ph_correction=False)
        stats = info["_moire_discard"]["one-body"]
        self.assertEqual(stats["ref"], 0.0)
        self.assertEqual(stats["n_drop"], stats["n_total"])
        self.assertGreater(stats["n_total"], 0)
        self.assertTrue(all(
            term.cpl == 0.0 for term in terms
            if isinstance(term, (Interaction1Site, Interaction2Site))
        ))

    def test_metadata_records_V0(self):
        _terms, _space, info = build(N=6, V0=-0.2, delta=0.1)
        params = info["_moire_params"]
        self.assertEqual(params["V0"], -0.2)
        self.assertEqual(params["delta"], 0.1)
        self.assertEqual(params["mu"], 0.0)
        self.assertIs(params["ph_correction"], True)
        self.assertAlmostEqual(params["C"], 1.0)
        self.assertAlmostEqual(params["U0"], 1.0 / np.sqrt(2.0 * np.pi))
        self.assertAlmostEqual(params["t"], -params["V0"] * params["f6"])


class InteractionTests(unittest.TestCase):
    def test_table_symmetries(self):
        _a, Ly, _alpha, _G, _dX = model._c6_geometry(1.0, 2)
        table, _err = model.interaction_table(8, Ly, 1.0, 1.0, 2.0)
        for p in range(4):
            for r in range(4):
                self.assertAlmostEqual(table[p, r], model.lookup_V(table, -p, r))
                self.assertAlmostEqual(table[p, r], model.lookup_V(table, p, -r))

    def test_circumference_differs_from_square(self):
        _a6, Ly6, _alpha, _G, _dX = model._c6_geometry(1.0, 2)
        Ly4 = 2.0 * np.sqrt(2.0 * np.pi)
        self.assertGreater(abs(Ly6 - Ly4), 0.1)
        table6, _err6 = model.interaction_table(
            6, Ly6, 1.0, 1.0, 2.0, int_tol=1e-14,
        )
        table4, _err4 = model.interaction_table(
            6, Ly4, 1.0, 1.0, 2.0, int_tol=1e-14,
        )
        self.assertGreater(abs(table6[0, 0] - table4[0, 0]), 1e-4)

    def test_pair_energy_via_observe(self):
        terms, space, info = build(N=6, V0=0.0, ph_correction=False)
        mpo = build_hamiltonian(terms, 6, space, compact_every=0)
        table = info["_moire_V"]
        for i, j in [(0, 1), (0, 2), (1, 3)]:
            config = [0] * 6
            config[i] = config[j] = 1
            mps = init_mps(6, space, info, bond_dim=1, config=config, target_qn=-2)
            value = safe_observe(mps, mpo)
            reference = float(table[0, j - i] - table[j - i, 0])
            self.assertAlmostEqual(value, reference, places=8)

    def test_onebody_diagonal_observe(self):
        terms, space, info = build(N=6, C=0.0)
        mpo = build_hamiltonian(terms, 6, space, compact_every=0)
        matrix = info["_moire_B"]
        config = [1, 0, 1, 0, 0, 0]
        mps = init_mps(6, space, info, bond_dim=1, config=config, target_qn=-2)
        value = safe_observe(mps, mpo)
        reference = float(matrix[0, 0].real + matrix[2, 2].real)
        self.assertAlmostEqual(value, reference, places=8)

    def test_pair_energy_includes_particle_hole_shift(self):
        terms, space, info = build(N=6, V0=0.0, mu=0.0)
        mpo = build_hamiltonian(terms, 6, space, compact_every=0)
        table = info["_moire_V"]
        mu_profile = info["_moire_mu_profile"]
        i, j = 0, 2
        config = [0] * 6
        config[i] = config[j] = 1
        mps = init_mps(6, space, info, bond_dim=1, config=config, target_qn=-2)
        value = safe_observe(mps, mpo)
        pair = float(table[0, j - i] - table[j - i, 0])
        reference = pair - float(mu_profile[i] + mu_profile[j])
        self.assertAlmostEqual(value, reference, places=8)
        self.assertGreater(abs(float(mu_profile[i])), 1e-6)


class FillingTests(unittest.TestCase):
    def test_u0_converts_with_the_c4_factor(self):
        _terms, _space, info = build(N=4, U0=1.0)
        params = info["_moire_params"]
        self.assertAlmostEqual(params["C"], np.sqrt(2.0 * np.pi))
        self.assertEqual(params["U0"], 1.0)

    def test_u0_and_legacy_C_are_rejected_together(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            build(N=4, U0=1.0, C=1.0)

    def test_uniform_mu_shifts_every_diagonal(self):
        terms, _space, info = build(
            N=6, V0=0.0, C=0.0, mu=0.25, ph_correction=False,
        )
        matrix = info["_moire_B"]
        diags = [term for term in terms if isinstance(term, Interaction1Site)]
        self.assertEqual(len(diags), 6)
        for term in diags:
            expected = matrix[term.site, term.site].real - 0.25
            self.assertAlmostEqual(term.cpl, expected)

    def test_ph_profile_is_half_the_retained_density_row(self):
        terms, _space, info = build(N=6, V0=0.0, mu=0.1, ph_correction=True)
        row = info["_moire_density_row_sum"]
        ph = info["_moire_ph_mu_profile"]
        mu_profile = info["_moire_mu_profile"]
        np.testing.assert_allclose(ph, 0.5 * row)
        np.testing.assert_allclose(mu_profile, 0.1 + ph)
        self.assertGreater(np.max(np.abs(ph)), 0.0)
        for term in terms:
            if isinstance(term, Interaction1Site):
                self.assertAlmostEqual(term.cpl, -mu_profile[term.site])

    def test_ph_off_keeps_only_the_uniform_shift(self):
        terms, _space, info = build(N=6, mu=0.1, ph_correction=False)
        matrix = info["_moire_B"]
        self.assertGreater(np.max(np.abs(info["_moire_ph_mu_profile"])), 0.0)
        for term in terms:
            if isinstance(term, Interaction1Site):
                site = term.site
                expected = matrix[site, site].real - 0.1
                self.assertAlmostEqual(term.cpl, expected)


class OneParticleTests(unittest.TestCase):
    def test_one_particle_matrix_matches_B(self):
        """The AutoMPO one-body term reproduces B, including the signed hop."""
        N = 6
        terms, space, info = build(N=N, ny=2, C=0.0)
        mpo = build_hamiltonian(terms, N, space, compact_every=0)
        matrix = info["_moire_B"].real
        states = []
        for site in range(N):
            config = [0] * N
            config[site] = 1
            states.append(init_mps(
                N, space, info, bond_dim=1, config=config, target_qn=2 - N,
            ))
        measured = np.zeros((N, N))
        for i in range(N):
            for j in range(N):
                measured[i, j] = matrix_element(states[i], states[j], mpo)
        np.testing.assert_allclose(measured, matrix, atol=1e-12)
        # Positive V0 gives Fourier coefficient -V0, so bond 1 → 3 flips
        # relative to the note's positive-coefficient benchmark.
        self.assertGreater(measured[3, 1], 0.0)


if __name__ == "__main__":
    unittest.main()
