# Copyright (C) 2026 Changkai Zhang.
#
# This file is part of IntraKnot.
#
# IntraKnot is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published
# by the Free Software Foundation, either version 3 of the License,
# or (at your option) any later version.
#
# IntraKnot is distributed in the hope that it will be useful, but
# WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU
# General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with IntraKnot. If not, see <https://www.gnu.org/licenses/>.


"""LLL-projected C6 moire model builder for Alice.

Projects the six-harmonic triangular potential of Abouelkomsan, Paul, Stern,
and Fu, PRL 134, 176501 (2025), onto the same Landau-gauge cylinder orbitals
as the C4 model. The one-body matrix is an onsite cosine plus a sine-modulated
hopping over `ny` orbitals. The screened Yukawa table is the C4 kernel
recomputed at the triangular circumference.
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from numpy.polynomial.legendre import leggauss

from nicole import Direction, Index, Tensor, einsum, identity

from alice.network.interaction import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
)
from alice.physics.system import build_fermionic

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Local 4-order MPO helpers (mirrors alice.physics.system private helpers)
# ---------------------------------------------------------------------------

def _make_leading4(op3: Tensor) -> Tensor:
    op4 = op3.clone()
    op4.insert_index(0, direction=Direction.IN, itag='_aux_')
    return op4.permute([0, 3, 1, 2])


def _make_terminal4(op3: Tensor) -> Tensor:
    op4 = op3.clone()
    op4.insert_index(3, direction=Direction.OUT, itag='_aux_')
    return op4.permute([2, 3, 0, 1])


def _make_intermid4(string_op: Tensor, leading_tnsr: Tensor) -> Tensor:
    op_idx_out = leading_tnsr.indices[1]
    op_id = identity(op_idx_out.flip())
    return einsum('op,rs->oprs', op_id, string_op)


def _channel_templates(ops: Dict[str, Tensor]) -> Dict[str, Tensor]:
    """Derive single-channel fermionic templates from build_fermionic ops."""
    C4 = _make_leading4(ops['C'])
    C4dag = _make_terminal4(ops['Cd'])
    F4 = _make_leading4(ops['F'])
    F4dag = _make_terminal4(ops['Fd'])
    return {
        'C4': C4,
        'C4dag': C4dag,
        'C4mid': _make_intermid4(ops['Z'], C4),
        'F4': F4,
        'F4dag': F4dag,
        'F4mid': _make_intermid4(ops['Z'], F4),
        'I4': ops['I4'],
        'N4': ops['N4'],
        'G4': ops['G4'],
        'G4dag': ops['G4dag'],
        'Z4mid': ops['Z4mid'],
    }


def _onebody_window(i: int, j: int, ch: Dict[str, Tensor]) -> List[Tensor]:
    """MPO window for c†_j c_i on the contiguous span [min(i,j), max(i,j)].

    Alice's JW-dressed channels match G4 with positive coupling for both
    directions, so no extra minus is applied.
    """
    if i == j:
        return [ch['N4'].clone()]
    left, right = (i, j) if i < j else (j, i)
    span = right - left + 1
    if j > i:
        leading, mid, terminal = ch['F4'], ch['F4mid'], ch['F4dag']
    else:
        leading, mid, terminal = ch['C4'], ch['C4mid'], ch['C4dag']
    window = [leading.clone()]
    for _ in range(span - 2):
        window.append(mid.clone())
    window.append(terminal.clone())
    return window


def _four_op_window(m: int, n: int, k: int, l: int, ch: Dict[str, Tensor]) -> List[Tensor]:
    """Concatenate two disjoint one-body windows for (c†_m c_l)(c†_n c_k)."""
    a_hi = max(m, l)
    b_lo = min(n, k)
    if a_hi >= b_lo:
        raise ValueError(
            f"Factors not disjoint/ordered for (m,n,k,l)=({m},{n},{k},{l})"
        )
    win_a = _onebody_window(l, m, ch)
    win_b = _onebody_window(k, n, ch)
    gap = [ch['I4'].clone() for _ in range(b_lo - a_hi - 1)]
    return win_a + gap + win_b


# ---------------------------------------------------------------------------
# Geometry / harmonic helpers
# ---------------------------------------------------------------------------

def _c6_geometry(
    lB: float, ny: int,
) -> Tuple[float, float, float, float, float]:
    """Return `(a, Ly, alpha, G, dX)` for one flux per triangular cell.

    The primitive cell has area `(√3/2) a² = 2π ℓ_B²`, so
    `a = √(4π/√3) ℓ_B` and `Ly = ny * a`. There is no evenness requirement
    on `ny`. The guiding-center spacing stays `ΔX = 2π ℓ_B² / Ly`, which
    equals `√3 a / (2 ny)` once the one-flux condition is imposed. `G` is
    the common length of the six shortest reciprocal vectors.
    """
    if ny < 1:
        raise ValueError(f"moire_c6 requires ny >= 1, got {ny}")
    a = np.sqrt(4.0 * np.pi / np.sqrt(3.0)) * lB
    Ly = ny * a
    alpha = 2.0 * np.pi * lB / Ly
    G = 4.0 * np.pi / (np.sqrt(3.0) * a)
    dX = 2.0 * np.pi * (lB ** 2) / Ly
    return float(a), float(Ly), float(alpha), float(G), float(dX)


def _c6_harmonics(V0: float, G: float) -> List[Tuple[float, float, complex]]:
    """Six shortest triangular reciprocal vectors, each with amplitude `V0`.

    The star is `±(G, 0)`, `±(G/2, √3 G/2)`, `±(G/2, −√3 G/2)`. All six
    vectors are distinct and have length `G`, so they share one LLL form
    factor `exp(−π/√3)`. `V0` is the signed Fourier coefficient of each
    harmonic, the same role it has in the C4 builder. Reversing all six
    amplitudes is not a real-space translation.
    """
    half = 0.5 * G
    gy = 0.5 * np.sqrt(3.0) * G
    amp = complex(V0)
    return [
        (G, 0.0, amp),
        (-G, 0.0, amp),
        (half, gy, amp),
        (-half, gy, amp),
        (half, -gy, amp),
        (-half, -gy, amp),
    ]


def _c6_closed_form(N: int, ny: int, t: float, delta: float) -> np.ndarray:
    """Onsite cosine and `ny`-step sine hopping, without wrapping.

    For guiding-center offset `δ`,

        ε_n = 2 t cos(2π n / ny + 2δ),
        h_n = −2 t sin(π n / ny + δ),

    where `h_n` multiplies both `c†_{n+ny} c_n` and its Hermitian partner.
    The second bond is omitted when `n + ny` falls outside `[0, N)`. The
    `π/2` hidden in the midpoint phase is what turns the oblique harmonics
    into a sine; a cosine hopping is a different model.
    """
    B = np.zeros((N, N), dtype=float)
    for n in range(N):
        B[n, n] = 2.0 * t * np.cos(2.0 * np.pi * n / ny + 2.0 * delta)
        m = n + ny
        if m < N:
            hop = -2.0 * t * np.sin(np.pi * n / ny + delta)
            B[m, n] = hop
            B[n, m] = hop
    return B


# ---------------------------------------------------------------------------
# One-body matrix B
# ---------------------------------------------------------------------------

def onebody_matrix(
    N: int,
    Ly: float,
    lB: float,
    harmonics: Sequence[Tuple[float, float, complex]],
    *,
    x0: float = 0.0,
    comm_tol: float = 1e-10,
    imag_tol: float = 1e-10,
) -> np.ndarray:
    """Build the complex one-body matrix B from reciprocal harmonics.

    Guiding centers are `X_n = x0 + n ΔX` with `ΔX = 2π ℓ_B² / Ly`. Each
    harmonic contributes only to the orbital shift `s = gy Ly / (2π)`, and
    only when both orbitals lie inside the open window. Out-of-window
    elements are left at zero; they are not folded back modulo `N`. Summing
    every harmonic already fills both triangles of a Hermitian `B`.

    Parameters
    ----------
    N:
        Number of retained orbitals.
    Ly:
        Cylinder circumference.
    lB:
        Magnetic length.
    harmonics:
        Sequence of `(gx, gy, Vg)` triples. `Vg` is the signed Fourier
        coefficient of that harmonic.
    x0:
        Guiding-center offset `X_*`. The C6 origin phase is `δ = G X_* / 2`.
        A cylinder twist `φ_y` at the original potential origin corresponds
        to `δ = φ_y / (2 ny)`, hence `X_* = ℓ_B² φ_y / Ly`.
    comm_tol:
        Tolerance for the commensurability check on `gy * Ly / (2π)`.
    imag_tol:
        Maximum allowed imaginary part after assembly (Alice `cpl` is real).

    Returns
    -------
    ndarray
        Complex `(N, N)` matrix. For the C6 star it is real up to `imag_tol`.
    """
    B = np.zeros((N, N), dtype=complex)
    X = x0 + 2.0 * np.pi * (lB ** 2) * np.arange(N) / Ly

    for gx, gy, Vg in harmonics:
        s_raw = gy * Ly / (2.0 * np.pi)
        s = int(round(s_raw))
        if abs(s_raw - s) > comm_tol:
            raise ValueError(
                f"Incommensurate harmonic gy={gy}: s_raw={s_raw} not near "
                f"integer (tol={comm_tol})"
            )
        # Use the commensurate gy to remove roundoff.
        gy_c = 2.0 * np.pi * s / Ly
        form = np.exp(-0.25 * (lB ** 2) * (gx ** 2 + gy_c ** 2))
        for n in range(N):
            m = n + s
            if 0 <= m < N:
                phase = np.exp(1j * gx * (X[m] + X[n]) / 2.0)
                B[m, n] += Vg * form * phase

    if np.max(np.abs(B - B.conj().T)) > imag_tol:
        raise ValueError("One-body matrix B is not Hermitian within tolerance")
    if np.max(np.abs(B.imag)) > imag_tol:
        raise ValueError(
            f"One-body matrix B has imaginary parts up to "
            f"{np.max(np.abs(B.imag))}; Alice couplings must be real"
        )
    return B


# ---------------------------------------------------------------------------
# Yukawa interaction table V_{p,r} (Eq. 22–24)
# ---------------------------------------------------------------------------

def _integrate_I(a: float, b: float, tol: float) -> Tuple[float, float]:
    """Evaluate the nonoscillatory integral I(a,b) of Eq. (24).

    Uses Gauss-Legendre quadrature on [0, v_max] with v_max = asinh(w_max / b),
    doubling the node count until successive estimates differ by less than
    `tol`.
    """
    if b <= 0.0:
        raise ValueError("Finite screening requires b > 0")

    # Tail bound: ΔV <= P * exp(-w_max^2/2) / w_max^2; for the dimensionless
    # integral allocate tol/2 to the tail → choose w_max large enough that
    # exp(-w^2/2)/w^2 <= tol/2 (P handled by the caller).
    w_max = 8.0
    while True:
        tail = np.exp(-0.5 * w_max ** 2) / (w_max ** 2)
        if tail <= tol / 2.0:
            break
        w_max += 2.0
        if w_max > 40.0:
            break
    v_max = float(np.arcsinh(w_max / b))

    def integrand(v: np.ndarray) -> np.ndarray:
        return np.exp(
            -0.5 * (b ** 2) * np.sinh(v) ** 2
            - 0.5 * (a ** 2) / np.cosh(v) ** 2
        )

    n_nodes = 16
    prev = None
    estimate = 0.0
    for _ in range(12):
        x, w = leggauss(n_nodes)
        # Map [-1, 1] → [0, v_max]
        v = 0.5 * v_max * (x + 1.0)
        jac = 0.5 * v_max
        estimate = float(jac * np.dot(w, integrand(v)))
        if prev is not None and abs(estimate - prev) < tol / 2.0:
            err = abs(estimate - prev) + float(tail)
            return estimate, err
        prev = estimate
        n_nodes *= 2

    return estimate, abs(estimate - (prev or estimate)) + float(tail)


def interaction_table(
    N: int,
    Ly: float,
    lB: float,
    C: float,
    lam: float,
    *,
    int_tol: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute the N×N Yukawa table V_{p,r} for p,r = 0…N-1.

    Returns
    -------
    V:
        Real table of shape `(N, N)`.
    err:
        Estimated absolute error per entry, same shape.
    """
    alpha = 2.0 * np.pi * lB / Ly
    kappa = lB / lam
    V = np.zeros((N, N), dtype=float)
    err = np.zeros((N, N), dtype=float)

    if C == 0.0:
        return V, err

    for p in range(N):
        Pp = (2.0 * C / Ly) * np.exp(-0.5 * (alpha * p) ** 2)
        b = np.sqrt((alpha * p) ** 2 + kappa ** 2)
        # Absolute tolerance on I: int_tol / (2 Pp) when Pp > 0.
        i_tol = int_tol / (2.0 * Pp) if Pp > 0.0 else int_tol
        for r in range(N):
            a = alpha * abs(r)
            I_val, I_err = _integrate_I(a, b, i_tol)
            V[p, r] = Pp * I_val
            err[p, r] = Pp * I_err

    return V, err


def lookup_V(V: np.ndarray, p: int, r: int) -> float:
    """Retrieve V_{p,r} using absolute indices (isotropic symmetries)."""
    return float(V[abs(p), abs(r)])


def ordered_pair_W(V: np.ndarray, m: int, n: int, k: int, l: int) -> float:
    """Ordered-pair coefficient W_{mnkl} (Eq. 32), or 0 if m+n ≠ k+l.

    Parameters
    ----------
    V:
        Yukawa table from `interaction_table`, indexed by `(|p|, |r|)`.
    m, n, k, l:
        Orbital indices of `c†_m c†_n c_k c_l`, ordered as `m < n` and `l < k`.

    Returns
    -------
    float
        Coefficient multiplying `c†_m c†_n c_k c_l` in the ordered-pair sum.

    Notes
    -----
    The two-body term is carried as a sum over ordered pairs alone,

        H_int = Σ_{m<n, l<k} W_{mnkl} c†_m c†_n c_k c_l,

    which is the half-weighted convention: it equals
    `1/2 Σ_{mnkl} A_{mnkl} c†_m c†_n c_k c_l` with all four indices summed
    freely, where `A_{mnkl} = V[m-l, m-k]` is the bare matrix element.
    Collapsing that unrestricted sum onto its ordered representatives gathers
    the four permutations `(m,n,k,l)`, `(n,m,k,l)`, `(m,n,l,k)` and `(n,m,l,k)`
    — whose operator strings coincide up to sign — into
    `2 (A_{mnkl} - A_{mnlk})`. The `1/2` cancels that factor and leaves the
    antisymmetrized difference returned here.

    The convention is observable, not cosmetic: it fixes the two-body scale `C`
    relative to the one-body scale `V0`. A source writing the interaction
    unrestricted, `H_int = Σ_{mnkl} A_{mnkl} c†c†cc`, is twice as strong at
    equal `C`, so couplings taken from one convention must be halved or doubled
    before being used in the other.
    """
    if m + n != k + l:
        return 0.0
    return lookup_V(V, m - l, m - k) - lookup_V(V, m - k, m - l)


# ---------------------------------------------------------------------------
# Discard accounting
# ---------------------------------------------------------------------------

class _ChannelTally:
    """Running discard accounting for one coupling channel.

    The threshold is relative to a channel reference scale so that the same
    `cpl_rtol` means the same relative accuracy at every point of a parameter
    scan: `max|B|` is linear in `V0` and `V[0,0]` is linear in `C`, so an
    absolute threshold would drift in aggressiveness as either is varied.

    The reported figure of merit is the summed discarded magnitude, not the
    largest one: the energy error from dropping terms is bounded by that sum
    (occupation factors are at most one), and a maximum alone cannot
    distinguish a handful of negligible terms from millions of them.
    """

    def __init__(self, name: str, ref: float, cpl_rtol: float) -> None:
        self.name = name
        self.ref = ref
        self.thresh = cpl_rtol * ref
        self.n_total = 0
        self.n_drop = 0
        self.sum_total = 0.0
        self.sum_drop = 0.0
        self.max_drop = 0.0

    def keep(self, cpl: float, *, force: bool = False) -> bool:
        """Record `cpl` and report whether it survives the threshold.

        A zero reference means the channel vanishes identically (`V0 = 0` and
        no chemical-potential profile, or `C = 0`), in which case every term
        is dropped unless `force` is set. The particle-hole diagonal uses
        `force` so that correction is retained even when it is smaller than
        the truncation threshold. A relative comparison against a zero
        reference would otherwise retain every coupling as an explicit zero.
        """
        mag = abs(cpl)
        self.n_total += 1
        self.sum_total += mag
        if not force and (self.ref == 0.0 or mag < self.thresh):
            self.n_drop += 1
            self.sum_drop += mag
            self.max_drop = max(self.max_drop, mag)
            return False
        return True

    @property
    def fraction(self) -> float:
        """Discarded share of the total coupling weight in this channel."""
        if self.sum_total == 0.0:
            return 0.0
        return self.sum_drop / self.sum_total

    def report(self, warn_frac: float) -> None:
        """Log the discard budget, warning when it exceeds `warn_frac`."""
        logger.info(
            f"  {self.name}: kept {self.n_total - self.n_drop}/{self.n_total}, "
            f"ref={self.ref:.3e}, thresh={self.thresh:.3e}"
        )
        logger.info(
            f"    discarded weight {self.sum_drop:.3e} of {self.sum_total:.3e} "
            f"(fraction {self.fraction:.2e}, largest {self.max_drop:.3e})"
        )
        if self.fraction > warn_frac:
            logger.warning(
                f"  {self.name} truncation discards {self.fraction:.2%} of the "
                f"total coupling weight, above warn_frac={warn_frac:.1e}. The "
                f"energy error is bounded by {self.sum_drop:.3e}; lower cpl_rtol."
            )


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_moire_c6(
    interactions: List[Interaction],
    L: int,
    *,
    symmetry: str = 'U1',
    lB: float = 1.0,
    ny: int = 2,
    V0: float = 0.3,
    U0: Optional[float] = None,
    C: Optional[float] = None,
    mu: float = 0.0,
    ph_correction: bool = True,
    lam: float = 2.0,
    delta: float = 0.0,
    cpl_rtol: float = 1e-10,
    warn_frac: float = 1e-6,
    comm_tol: float = 1e-10,
    int_tol: float = 1e-12,
    space_fn: Optional[Callable] = None,
    **_ignored,
) -> Tuple[Index, Dict[str, Tensor]]:
    """Populate interactions for the LLL-projected C6 moire model.

    Parameters
    ----------
    interactions:
        List from `intrcmap_moire_c6`. Modified in place.
    L:
        Chain length (number of orbitals). Must equal `N` used by the
        interaction map.
    symmetry:
        Fermion symmetry; must be `'U1'`.
    lB:
        Magnetic length.
    ny:
        Number of triangular periods along the cylinder circumference. The
        one-body hopping distance is `ny`. The coefficients repeat every
        `2 ny` orbitals in this gauge; that is a property of the orbital
        chain, not a second band per triangular cell.
    V0:
        Potential amplitude in the PRL convention. Each of the six reciprocal
        harmonics is assembled with Fourier coefficient `-V0`. The projected
        amplitude is `t = -V0 exp(−π/√3)`. Positive `V0` is the sign used for
        the PRL main-text potential.
    U0:
        Yukawa strength in the physical convention `C = sqrt(2π) * U0`, the
        same conversion the C4 builder uses. The default corresponds to the
        legacy `C = 1` model.
    C:
        Legacy interaction-strength parameter, accepted for frozen configs.
        Specify either `U0` or `C`. Its scale relative to `V0` depends on the
        half-weighted two-body convention documented in `ordered_pair_W`.
        A finite `lam` is a screened cylinder model. The PRL's unscreened
        Coulomb torus is a different interaction.
    mu:
        Uniform offset `-mu * sum_i n_i` added to the orbital-dependent
        particle-hole term. That term has coefficient `sum_{j != i} U_ij / 2`
        from the retained density-density couplings. At `V0 = 0`, `mu = 0`
        restores particle-hole symmetry of the interacting Hamiltonian.
    ph_correction:
        Include the orbital-dependent particle-hole correction. Set to `False`
        to omit it while retaining the uniform `mu` term.
    lam:
        Screening length λ, as a bare length in the same units as `lB`. Sources
        that quote λ in units of the orbital spacing `2π lB² / Ly` must be
        converted before being passed here. The `p = 0` Coulomb integral
        diverges if this length is taken to infinity.
    delta:
        Potential-origin phase `δ = G X_* / 2`. Zero is the origin used by
        Eq. (6). A cylinder twist `φ_y` at that origin is `δ = φ_y / (2 ny)`;
        it shifts guiding centers relative to the potential and does not twist
        a periodically closed orbital chain.
    cpl_rtol:
        Relative coupling-truncation threshold. A term is discarded when its
        magnitude falls below `cpl_rtol` times its channel reference scale:
        `max(max|B|, max|mu_i|)` for the one-body terms and `V[0,0]` for the
        two-body terms. The particle-hole correction, when enabled, is always
        retained on the diagonal. This is the only truncation control — the
        interaction map enumerates every admissible term, since only this
        stage knows the coefficients. Exact zeros from destructive
        interference of two oblique harmonics are dropped here.
    warn_frac:
        Warn when the discarded coupling weight of either channel exceeds this
        fraction of that channel's total weight.
    comm_tol:
        Commensurability tolerance for potential harmonics.
    int_tol:
        Absolute integration tolerance per V-table entry.
    space_fn:
        Optional replacement for `build_fermionic`.
    """
    if symmetry != 'U1':
        raise ValueError(f"moire_c6 requires symmetry='U1', got '{symmetry}'")
    if U0 is not None and C is not None:
        raise ValueError("Specify model.U0 or legacy model.C, not both")
    if U0 is not None:
        if not math.isfinite(U0):
            raise ValueError(f"model.U0 must be finite, got {U0}")
        C = math.sqrt(2.0 * math.pi) * U0
    elif C is None:
        C = 1.0
    if not math.isfinite(C):
        raise ValueError(f"model.C must be finite, got {C}")
    if not isinstance(mu, (int, float)) or not math.isfinite(mu):
        raise ValueError(f"model.mu must be a finite number, got {mu!r}")
    if type(ph_correction) is not bool:
        raise ValueError(
            f"model.ph_correction must be a boolean, got {ph_correction!r}"
        )
    U0 = C / math.sqrt(2.0 * math.pi)

    _space = space_fn if space_fn is not None else build_fermionic
    spc, ops = _space(symmetry)
    ch = _channel_templates(ops)

    a, Ly, alpha, G, dX = _c6_geometry(lB, ny)
    # δ = G X_*/2, so a requested origin phase moves every guiding center
    # together. The hop distance stays ny.
    x0 = 2.0 * delta / G
    f6 = float(np.exp(-np.pi / np.sqrt(3.0)))
    # The PRL main text assigns each C6 harmonic the coefficient -V0.
    coeff = -V0
    t_amp = coeff * f6
    harmonics = _c6_harmonics(coeff, G)
    B = onebody_matrix(
        L, Ly, lB, harmonics, x0=x0, comm_tol=comm_tol,
    )
    # The closed form is an independent reduction of the same six harmonics.
    # A mismatch means the midpoint phase, the orbital shift, or a spurious
    # wrap has entered the assembled matrix.
    B_form = _c6_closed_form(L, ny, t_amp, delta)
    form_err = float(np.max(np.abs(B.real - B_form)))
    if form_err > 1e-9:
        raise ValueError(
            f"C6 harmonic assembly disagrees with the sine/cosine reduction "
            f"by {form_err:.3e}"
        )
    Vtable, Verr = interaction_table(L, Ly, lB, C, lam, int_tol=int_tol)

    logger.info("─" * 60)
    logger.info("Moire C6 Coefficients".center(60))
    logger.info("─" * 60)
    logger.info("")
    logger.info(f"  lB={lB}, ny={ny}, a={a:.6f}, Ly={Ly:.6f}, dX={dX:.6f}")
    logger.info(f"  alpha={alpha:.6f}, G={G:.6f}, V0={V0}, t={t_amp:.6e}")
    logger.info(
        f"  delta={delta}, x0={x0:.6e}, U0={U0}, C={C}, mu={mu}, "
        f"ph_correction={ph_correction}, lam={lam}"
    )
    logger.info(f"  max|B|={np.max(np.abs(B)):.6e},  V00={Vtable[0, 0]:.6e}")
    logger.info(f"  cpl_rtol={cpl_rtol:.1e}, warn_frac={warn_frac:.1e}")
    logger.info("")

    twobody = _ChannelTally('two-body', float(Vtable[0, 0]), cpl_rtol)
    density_row_sum = np.zeros(L, dtype=float)

    # Cached only for the density-density channel (p == 0), where the window is
    # [N4, I4 ... I4, N4] and its span |r| + 1 is fixed by r alone. Pair-hopping
    # windows depend on the absolute site positions, not just (p, r), so they
    # cannot be shared and are rebuilt per term.
    dens_window_cache: Dict[int, List[Tensor]] = {}

    for intr in interactions:
        if isinstance(intr, InteractionNSite) and (
            'PAIR' in intr.label or 'DENS' in intr.label
        ):
            if len(intr.sites) != 4:
                raise ValueError(
                    f"Expected sites=[m,n,k,l], got {intr.sites}"
                )
            m, n, k, l = intr.sites
            W = ordered_pair_W(Vtable, m, n, k, l)
            if not twobody.keep(W):
                intr.cpl = 0.0
                continue
            intr.cpl = float(W)

            p = m - l
            if p == 0:
                density_row_sum[m] += W
                density_row_sum[n] += W
                # Density-density n_m n_n on [m, n]. The window is fixed by the
                # separation n - m = |r| alone, so one template serves every m
                # at that separation. Pair hopping (p != 0) has no such
                # invariance: its window depends on the absolute positions.
                key = n - m
                if key not in dens_window_cache:
                    win = [ch['N4'].clone()]
                    for _ in range(key - 1):
                        win.append(ch['I4'].clone())
                    win.append(ch['N4'].clone())
                    dens_window_cache[key] = win
                intr.tnsrs = [t.clone() for t in dens_window_cache[key]]
            else:
                intr.tnsrs = _four_op_window(m, n, k, l, ch)
            continue

    # mu_i = mu + (1/2) sum_{j != i} U_ij when the particle-hole correction is
    # on. The half row sum uses only density-density couplings that survived
    # truncation. The onsite MPO entry is B_ii - mu_i.
    ph_mu_profile = density_row_sum / 2.0
    mu_profile = np.full(L, float(mu))
    if ph_correction:
        mu_profile += ph_mu_profile
    onebody_ref = max(
        float(np.max(np.abs(B))), float(np.max(np.abs(mu_profile))),
    )
    onebody = _ChannelTally('one-body', onebody_ref, cpl_rtol)
    for intr in interactions:
        if isinstance(intr, Interaction1Site) and 'DIAG' in intr.label:
            cpl = float(B[intr.site, intr.site].real) - mu_profile[intr.site]
            if onebody.keep(cpl, force=ph_correction):
                intr.cpl = cpl
                intr.tnsr = ch['N4'].clone()
            else:
                intr.cpl = 0.0
        elif isinstance(intr, Interaction2Site) and 'HOP' in intr.label:
            i, j = intr.leading_site, intr.terminal_site
            # Hermitian hopping over ny orbitals. G4/G4dag already sums
            # c†_i c_j with its conjugate, so cpl is the single real matrix
            # element B_ji = -2 t sin(π i / ny + δ). The amplitude changes
            # from bond to bond. The reverse element is this same number.
            cpl = float(B[j, i].real)
            if onebody.keep(cpl):
                intr.cpl = cpl
                intr.leading_tnsr = ch['G4'].clone()
                intr.terminal_tnsr = ch['G4dag'].clone()
                if j > i + 1:
                    intr.intermid_tnsr = ch['Z4mid'].clone()
            else:
                intr.cpl = 0.0

    logger.info(
        "  PH correction enabled=%s; profile min=%.6g max=%.6g; uniform mu=%g",
        ph_correction,
        float(np.min(ph_mu_profile)),
        float(np.max(ph_mu_profile)),
        mu,
    )
    if not ph_correction or V0 != 0.0 or mu != 0.0:
        logger.info(
            "  PH restoration of the interacting Hamiltonian requires "
            "ph_correction=true, V0=0, and mu=0."
        )
    onebody.report(warn_frac)
    twobody.report(warn_frac)
    logger.info("")

    # AutoMPO compresses the running sum. A long decay followed by a jump back
    # to a large coupling can make that redistribution ill-conditioned.
    # Sorting by |cpl| is algebraically neutral. Zero terms move last and stay
    # filtered.
    interactions.sort(key=lambda interaction: abs(interaction.cpl), reverse=True)

    # Attach coefficient tables on the ops dict for tests / inspection.
    ops['_moire_B'] = B
    ops['_moire_V'] = Vtable
    ops['_moire_Verr'] = Verr
    ops['_moire_density_row_sum'] = density_row_sum
    ops['_moire_ph_mu_profile'] = ph_mu_profile
    ops['_moire_mu_profile'] = mu_profile
    # Expose the discard budget so it can be audited programmatically rather
    # than only scraped from the log.
    ops['_moire_discard'] = {
        t.name: {
            'ref': t.ref, 'thresh': t.thresh,
            'n_total': t.n_total, 'n_drop': t.n_drop,
            'sum_total': t.sum_total, 'sum_drop': t.sum_drop,
            'max_drop': t.max_drop, 'fraction': t.fraction,
        }
        for t in (onebody, twobody)
    }
    ops['_moire_params'] = {
        'lB': lB, 'ny': ny, 'a': a, 'Ly': Ly, 'alpha': alpha,
        'G': G, 'dX': dX, 'V0': V0, 'f6': f6, 't': t_amp,
        'delta': delta, 'x0': x0, 'U0': U0, 'C': C, 'mu': mu,
        'ph_correction': ph_correction, 'lam': lam,
    }

    return spc, ops
