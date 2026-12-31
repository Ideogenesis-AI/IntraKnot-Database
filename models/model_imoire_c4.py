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


"""LLL-projected infinite-cylinder C4 moire model builder for Alice.

Implements the translationally periodic C4 cylinder one-body matrix B from
reciprocal harmonics and adaptively evaluates the screened Yukawa interaction
W(p, q) until the infinite tail falls below `cpl_rtol * V[0,0]`, then populates
unit-cell Interaction1Site / Interaction2Site / InteractionNSite objects
anchored at `min(sites) in [0, L)` for `build_ihamiltonian`.

Supports:
- `symmetry='U1'` at half filling (`filling=None` or `'1/2'`, using standard
  Nicole `Ferm/U1`) or arbitrary rational filling `filling='p/q'` via a
  shifted-U(1) physical space with charges `(-p, q - p)` when `L % q == 0`.
- `symmetry='Z2'` (grand canonical, filling controlled via `mu`).
"""

from __future__ import annotations

import logging
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
from numpy.polynomial.legendre import leggauss

from nicole import Direction, Index, Sector, Tensor, capcup, einsum, identity, oplus
from nicole.symmetry import U1Group

from alice.network.interaction import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
    InteractionNSite,
)
from alice.physics.system import build_fermionic

logger = logging.getLogger('alice.plugins.model_imoire_c4')

# Hard safety caps for adaptive infinite-range scans (only reached for
# unphysically huge screening lengths or vanishing thresholds).
_MAX_ADAPTIVE_Q = 10_000
_MAX_ADAPTIVE_U = 2_000


# ---------------------------------------------------------------------------
# Local 4-order MPO helpers (mirrors alice.physics.system private helpers)
# ---------------------------------------------------------------------------

def _make_i4(spc: Index) -> Tensor:
    op4 = identity(spc).clone()
    op4.insert_index(0, direction=Direction.IN, itag='_aux_')
    op4.insert_index(1, direction=Direction.OUT, itag='_aux_')
    return op4


def _make_onsite4(op2: Tensor) -> Tensor:
    op4 = op2.clone()
    op4.insert_index(0, direction=Direction.IN, itag='_aux_')
    op4.insert_index(1, direction=Direction.OUT, itag='_aux_')
    return op4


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
    """MPO window for c†_j c_i on the contiguous span [min(i,j), max(i,j)]."""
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
# Shifted-U(1) physical space for rational filling nu = p / q
# ---------------------------------------------------------------------------

def _parse_filling(
    filling: Optional[Union[str, Sequence[int]]],
) -> Tuple[int, int]:
    """Parse an exact rational filling `p / q` into reduced coprime `(p, q)`.

    Accepts `None` (defaults to `(1, 2)`), a fraction string such as `'1/3'`
    or `'2/3'`, or a two-integer sequence `(p, q)`. Floats are rejected so
    rational denominators are never guessed from decimal approximations.
    """
    if filling is None:
        return 1, 2
    if isinstance(filling, bool) or isinstance(filling, float):
        raise ValueError(
            f"model.filling must be a rational string 'p/q' or pair (p, q), "
            f"not {type(filling).__name__} ({filling!r})"
        )
    if isinstance(filling, str):
        parts = filling.strip().split('/')
        if len(parts) != 2:
            raise ValueError(
                f"model.filling string must have form 'p/q', got {filling!r}"
            )
        try:
            p = int(parts[0].strip())
            q = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"model.filling must contain integers 'p/q', got {filling!r}"
            ) from exc
    elif isinstance(filling, (tuple, list)) and len(filling) == 2:
        p, q = filling
        if type(p) is not int or type(q) is not int:
            raise ValueError(
                f"model.filling pair must contain integers, got {filling!r}"
            )
    else:
        raise ValueError(
            f"model.filling must be 'p/q' or a two-integer sequence, got {filling!r}"
        )

    if q <= 1 or p <= 0 or p >= q:
        raise ValueError(
            f"model.filling must satisfy 0 < p < q, got {p}/{q}"
        )
    g = math.gcd(p, q)
    return p // g, q // g


def _build_shifted_fermionic_u1(p: int, q: int) -> Tuple[Index, Dict[str, Tensor]]:
    """Build spinless-fermion space with shifted U(1) charges `(-p, q - p)`.

    Assigns charge `-p` to the empty state `|0>` and `q - p` to the occupied
    state `|1>`. A unit cell of length `L` divisible by `q` carrying `L * p / q`
    particles has net charge zero and tiles cleanly as a U(1)-symmetric iMPS.
    """
    group = U1Group()
    q_empty = -p
    q_occ = q - p

    spc = Index(
        direction=Direction.IN,
        group=group,
        sectors=(
            Sector(charge=q_empty, dim=1),
            Sector(charge=q_occ, dim=1),
        ),
    )

    # F|1> = |0>: (IN, OUT, OUT) -> (+1)*q_empty + (-1)*q_occ + (-1)*q_aux = 0
    # -> q_aux = q_empty - q_occ = -q.
    aux_F = Index(
        direction=Direction.OUT,
        group=group,
        sectors=(Sector(charge=-q, dim=1),),
    )
    F = Tensor(
        indices=(spc, spc.flip(), aux_F),
        itags=('_init_', '_init_', '_aux_'),
        data={(q_empty, q_occ, -q): torch.tensor([[[1.0]]], dtype=torch.float64)},
        dtype=torch.float64,
        label='Operator',
    )
    F.normalize_sectors()

    Z = Tensor(
        indices=(spc, spc.flip()),
        itags=('_init_', '_init_'),
        data={
            (q_empty, q_empty): torch.tensor([[1.0]], dtype=torch.float64),
            (q_occ, q_occ): torch.tensor([[-1.0]], dtype=torch.float64),
        },
        dtype=torch.float64,
        label='Operator',
    )

    vac = Index(
        direction=Direction.IN,
        group=group,
        sectors=(Sector(charge=0, dim=1),),
    )

    # Derive Alice's standard fermionic operator dictionary identically to
    # `alice.physics.system.build_fermionic`.
    C = F.conj().permute([1, 0, 2])
    Fd = F.conj().permute([1, 0, 2])
    Cd = C.conj().permute([1, 0, 2])
    capcup(C, 2, Cd, 2)
    for op in (F, C, Fd, Cd):
        op.indices = (spc, spc.flip()) + op.indices[2:]

    G = oplus(F, C, axes=2)
    Gdag = oplus(Fd, Cd, axes=2)
    G4 = _make_leading4(G)
    G4dag = _make_terminal4(Gdag)
    N = einsum('rso,svo->rv', Fd, F)

    ops: Dict[str, Tensor] = {
        'F': F,
        'Z': Z,
        'vac': vac,
        'C': C,
        'Fd': Fd,
        'Cd': Cd,
        'G': G,
        'Gdag': Gdag,
        'G4': G4,
        'G4dag': G4dag,
        'N': N,
        'N4': _make_onsite4(N),
        'I4': _make_i4(spc),
        'Z4': _make_onsite4(Z),
        'Z4mid': _make_intermid4(Z, G4),
    }
    return spc, ops


# ---------------------------------------------------------------------------
# Geometry / harmonic helpers
# ---------------------------------------------------------------------------

def _c4_geometry(lB: float, ny: int) -> Tuple[float, float, float, float]:
    """Return `(a0, Ly, alpha, g0)` for one flux per square cell."""
    if ny < 1:
        raise ValueError(f"imoire_c4 requires ny >= 1, got {ny}")
    a0 = np.sqrt(2.0 * np.pi) * lB
    Ly = ny * a0
    alpha = 2.0 * np.pi * lB / Ly
    g0 = 2.0 * np.pi / a0
    return float(a0), float(Ly), float(alpha), float(g0)


def _c4_harmonics(V0: float, g0: float) -> List[Tuple[float, float, complex]]:
    """Four C4 harmonics with amplitude `V0` at `(±g0, 0)` and `(0, ±g0)`."""
    return [
        (g0, 0.0, complex(V0)),
        (-g0, 0.0, complex(V0)),
        (0.0, g0, complex(V0)),
        (0.0, -g0, complex(V0)),
    ]


def onebody_matrix(
    N: int,
    Ly: float,
    lB: float,
    harmonics: Sequence[Tuple[float, float, complex]],
    *,
    comm_tol: float = 1e-10,
    imag_tol: float = 1e-10,
) -> np.ndarray:
    """Build the complex one-body matrix `B` from reciprocal harmonics on `[0, N)`."""
    B = np.zeros((N, N), dtype=complex)
    X = 2.0 * np.pi * (lB ** 2) * np.arange(N) / Ly

    for gx, gy, Vg in harmonics:
        s_raw = gy * Ly / (2.0 * np.pi)
        s = int(round(s_raw))
        if abs(s_raw - s) > comm_tol:
            raise ValueError(
                f"Incommensurate harmonic gy={gy}: s_raw={s_raw} not near "
                f"integer (tol={comm_tol})"
            )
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
# Adaptive Yukawa interaction evaluation V_{p,r}
# ---------------------------------------------------------------------------

def _integrate_I(a: float, b: float, tol: float) -> Tuple[float, float]:
    """Evaluate the nonoscillatory Yukawa integral `I(a, b)` via Gauss-Legendre."""
    if b <= 0.0:
        raise ValueError("Finite screening requires b > 0")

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
        v = 0.5 * v_max * (x + 1.0)
        jac = 0.5 * v_max
        estimate = float(jac * np.dot(w, integrand(v)))
        if prev is not None and abs(estimate - prev) < tol / 2.0:
            err = abs(estimate - prev) + float(tail)
            return estimate, err
        prev = estimate
        n_nodes *= 2

    return estimate, abs(estimate - (prev or estimate)) + float(tail)


def _adaptive_yukawa(
    Ly: float,
    lB: float,
    C: float,
    lam: float,
    cpl_rtol: float,
    L: int,
    *,
    int_tol: float = 1e-12,
) -> Dict[str, object]:
    """Adaptively enumerate all infinite-cylinder Yukawa terms above threshold.

    Because `V_{p,r} > 0` is strictly decreasing in both `p >= 0` and `r >= 0`,
    stopping the `q` scan once `max(V[u, q], V[q, u]) < thresh` guarantees
    `|W(u, q')| = |V[u, q'] - V[q', u]| < thresh` for every `q' >= q` up to
    infinity, even if `W` crosses zero at an intermediate `q`. Likewise,
    stopping the outer `u` scan once `max(V[u, u + 1], V[u + 1, u]) < thresh`
    bounds the entire remaining half-plane `(u' >= u, q' >= u' + 1)`.
    """
    if C == 0.0:
        return {
            'V00': 0.0,
            'thresh': 0.0,
            'kept_dens': [],
            'kept_pairs': [],
            'q_max_dens': 0,
            'p_max': 0,
            'q_max_pair': 0,
            'max_span': 0,
            'tail_bound': 0.0,
            'V_cache': {},
            'tally': _ChannelTally('two-body', 0.0, cpl_rtol),
        }

    alpha = 2.0 * np.pi * lB / Ly
    kappa = lB / lam
    V_cache: Dict[Tuple[int, int], float] = {}

    def get_V(p: int, r: int) -> float:
        key = (abs(p), abs(r))
        cached = V_cache.get(key)
        if cached is not None:
            return cached
        p_abs, r_abs = key
        Pp = (2.0 * C / Ly) * math.exp(-0.5 * (alpha * p_abs) ** 2)
        if Pp == 0.0:
            V_cache[key] = 0.0
            return 0.0
        b = math.sqrt((alpha * p_abs) ** 2 + kappa ** 2)
        i_tol = int_tol / (2.0 * Pp)
        I_val, _ = _integrate_I(alpha * r_abs, b, i_tol)
        val = float(Pp * I_val)
        V_cache[key] = val
        return val

    V00 = get_V(0, 0)
    tally = _ChannelTally('two-body', abs(V00), cpl_rtol)
    thresh = tally.thresh

    kept_dens: List[Tuple[int, float]] = []
    kept_pairs: List[Tuple[int, int, float]] = []
    q_max_dens = 0
    p_max = 0
    q_max_pair = 0
    max_span = 0
    tail_bound = 0.0

    # --- Density-density channel (u = 0, q >= 1) ---
    prev_env = abs(V00)
    stopped_dens = False
    for q in range(1, _MAX_ADAPTIVE_Q + 1):
        v0q = get_V(0, q)
        vq0 = get_V(q, 0)
        env = max(abs(v0q), abs(vq0))
        if env < thresh:
            ratio = min(env / prev_env, 0.9999) if prev_env > 0.0 else 0.0
            tail_bound += L * (env / (1.0 - ratio))
            stopped_dens = True
            break
        W = v0q - vq0
        if tally.keep(W, weight=L):
            kept_dens.append((q, W))
            q_max_dens = max(q_max_dens, q)
            max_span = max(max_span, q)
        prev_env = env

    if not stopped_dens:
        raise RuntimeError(
            f"Adaptive Yukawa density scan exceeded q={_MAX_ADAPTIVE_Q} "
            f"(lam={lam}, ny circumference Ly={Ly:.4g}, cpl_rtol={cpl_rtol:.1e})"
        )

    # --- Pair-hopping channels (u = |p| >= 1, q >= u + 1; both p = ±u) ---
    stopped_u = False
    for u in range(1, _MAX_ADAPTIVE_U + 1):
        v_top = max(abs(get_V(u, u + 1)), abs(get_V(u + 1, u)))
        if v_top < thresh:
            stopped_u = True
            break

        prev_env = v_top
        stopped_q = False
        for q in range(u + 1, _MAX_ADAPTIVE_Q + 1):
            vuq = get_V(u, q)
            vqu = get_V(q, u)
            env = max(abs(vuq), abs(vqu))
            if env < thresh:
                ratio = min(env / prev_env, 0.9999) if prev_env > 0.0 else 0.0
                tail_bound += 2 * L * (env / (1.0 - ratio))
                stopped_q = True
                break
            W = vuq - vqu
            if tally.keep(W, weight=2 * L):
                kept_pairs.append((u, q, W))
                p_max = max(p_max, u)
                q_max_pair = max(q_max_pair, q)
                max_span = max(max_span, u + q)
            prev_env = env

        if not stopped_q:
            raise RuntimeError(
                f"Adaptive Yukawa pair scan exceeded q={_MAX_ADAPTIVE_Q} at u={u} "
                f"(lam={lam}, Ly={Ly:.4g}, cpl_rtol={cpl_rtol:.1e})"
            )

    if not stopped_u:
        raise RuntimeError(
            f"Adaptive Yukawa pair scan exceeded u={_MAX_ADAPTIVE_U} "
            f"(lam={lam}, Ly={Ly:.4g}, cpl_rtol={cpl_rtol:.1e})"
        )

    tally.add_tail_bound(tail_bound)

    return {
        'V00': V00,
        'thresh': thresh,
        'kept_dens': kept_dens,
        'kept_pairs': kept_pairs,
        'q_max_dens': q_max_dens,
        'p_max': p_max,
        'q_max_pair': q_max_pair,
        'max_span': max_span,
        'tail_bound': tail_bound,
        'V_cache': V_cache,
        'tally': tally,
    }


# ---------------------------------------------------------------------------
# Discard accounting
# ---------------------------------------------------------------------------

class _ChannelTally:
    """Running discard accounting for one coupling channel over one unit cell."""

    def __init__(self, name: str, ref: float, cpl_rtol: float) -> None:
        self.name = name
        self.ref = ref
        self.thresh = cpl_rtol * ref
        self.n_total = 0
        self.n_drop = 0
        self.sum_total = 0.0
        self.sum_drop = 0.0
        self.max_drop = 0.0
        self.tail_bound = 0.0

    def keep(self, cpl: float, *, force: bool = False, weight: int = 1) -> bool:
        """Record `weight` copies of `cpl` and report whether it survives."""
        mag = abs(cpl)
        self.n_total += weight
        self.sum_total += weight * mag
        if not force and (self.ref == 0.0 or mag < self.thresh):
            self.n_drop += weight
            self.sum_drop += weight * mag
            self.max_drop = max(self.max_drop, mag)
            return False
        return True

    def add_tail_bound(self, bound: float) -> None:
        """Add an analytical upper bound for the un-enumerated infinite tail."""
        self.tail_bound += bound
        self.sum_drop += bound
        self.sum_total += bound

    @property
    def fraction(self) -> float:
        if self.sum_total == 0.0:
            return 0.0
        return self.sum_drop / self.sum_total

    def report(self, warn_frac: float) -> None:
        logger.info(
            f"  {self.name}: kept {self.n_total - self.n_drop}/{self.n_total}, "
            f"ref={self.ref:.3e}, thresh={self.thresh:.3e}"
        )
        logger.info(
            f"    discarded weight {self.sum_drop:.3e} of {self.sum_total:.3e} "
            f"(fraction {self.fraction:.2e}, largest {self.max_drop:.3e}, "
            f"tail bound {self.tail_bound:.3e})"
        )
        if self.fraction > warn_frac:
            logger.warning(
                f"  {self.name} truncation discards {self.fraction:.2%} of the "
                f"total coupling weight, above warn_frac={warn_frac:.1e}. The "
                f"unit-cell energy error is bounded by {self.sum_drop:.3e}; "
                "lower cpl_rtol."
            )


# ---------------------------------------------------------------------------
# Model builder
# ---------------------------------------------------------------------------

def build_imoire_c4(
    interactions: List[Interaction],
    L: int,
    *,
    symmetry: str = 'U1',
    filling: Optional[Union[str, Sequence[int]]] = None,
    lB: float = 1.0,
    ny: int = 2,
    V0: float = 0.3,
    U0: Optional[float] = None,
    C: Optional[float] = None,
    mu: float = 0.0,
    ph_correction: bool = True,
    lam: float = 2.0,
    cpl_rtol: float = 1e-10,
    warn_frac: float = 1e-6,
    comm_tol: float = 1e-10,
    int_tol: float = 1e-12,
    space_fn: Optional[Callable] = None,
    **_ignored,
) -> Tuple[Index, Dict[str, Tensor]]:
    """Populate unit-cell interactions for the infinite-cylinder C4 moire model.

    Parameters
    ----------
    interactions:
        One-body interaction list from `intrcmap_imoire_c4`. Modified in place:
        one-body terms are populated and anchored two-body `InteractionNSite`
        terms (`min(sites) in [0, L)`) are appended adaptively.
    L:
        Unit-cell length (`geo.L`). Must be a positive multiple of `ny` when
        `V0 != 0`, and a multiple of the filling denominator `q` under `'U1'`.
    symmetry:
        Fermion symmetry: `'U1'` (conserves particle number at exact rational
        filling `filling`) or `'Z2'` (grand canonical, filling set by `mu`).
    filling:
        Exact rational filling `'p/q'` or `(p, q)` under `'U1'`. Defaults to
        half filling `'1/2'` (standard Nicole `Ferm/U1`). Any other rational
        filling constructs a shifted-U(1) physical space with charges
        `(-p, q - p)`. Must be `None` when `symmetry='Z2'` or `space_fn` is
        provided.
    lB:
        Magnetic length (positive finite float).
    ny:
        Number of square flux cells around the cylinder circumference.
    V0:
        C4 potential amplitude.
    U0:
        Yukawa strength in the physical convention `C = sqrt(2*pi) * U0`.
    C:
        Legacy interaction-strength parameter (defaults to `1.0` if neither
        `U0` nor `C` is given). Specify either `U0` or `C`, not both.
    mu:
        Uniform chemical potential `-mu * sum_i n_i`.
    ph_correction:
        Include the uniform bulk particle-hole shift
        `-sum_{q >= 1} W(0, q) * n_i` by default. At `V0 = 0, mu = 0` this
        restores particle-hole symmetry of the interacting Hamiltonian.
    lam:
        Yukawa screening length `lambda > 0` in the same units as `lB`.
    cpl_rtol:
        Positive relative coupling-truncation threshold (`0 < cpl_rtol < 1`).
        Two-body terms are scanned adaptively until the infinite-tail envelope
        falls below `cpl_rtol * V[0,0]`. For VUMPS runs, pair `cpl_rtol` with
        an `impo_thresh` slightly above it (e.g. `cpl_rtol = 1e-10`,
        `impo_thresh = 1e-8`) to drop the cutoff-edge Hankel singular values.
    warn_frac:
        Warn when the discarded weight fraction of either channel exceeds this.
    comm_tol:
        Commensurability tolerance for reciprocal harmonics.
    int_tol:
        Absolute integration tolerance per `V_{p,r}` entry.
    space_fn:
        Optional replacement for `build_fermionic`.
    """
    if symmetry not in {'U1', 'Z2'}:
        raise ValueError(
            f"imoire_c4 requires symmetry in {{'U1', 'Z2'}}, got '{symmetry}'"
        )
    if L < 1:
        raise ValueError(f"imoire_c4 requires L >= 1, got {L}")
    if ny < 1:
        raise ValueError(f"imoire_c4 requires ny >= 1, got {ny}")
    if not isinstance(lB, (int, float)) or isinstance(lB, bool) or not math.isfinite(lB) or lB <= 0.0:
        raise ValueError(f"model.lB must be positive and finite, got {lB!r}")
    if not isinstance(V0, (int, float)) or isinstance(V0, bool) or not math.isfinite(V0):
        raise ValueError(f"model.V0 must be finite, got {V0!r}")
    if U0 is not None and C is not None:
        raise ValueError("Specify model.U0 or legacy model.C, not both")
    if U0 is not None:
        if isinstance(U0, bool) or not math.isfinite(U0):
            raise ValueError(f"model.U0 must be finite, got {U0!r}")
        C = math.sqrt(2.0 * math.pi) * U0
    elif C is None:
        C = 1.0
    if isinstance(C, bool) or not math.isfinite(C):
        raise ValueError(f"model.C must be finite, got {C!r}")
    if isinstance(mu, bool) or not isinstance(mu, (int, float)) or not math.isfinite(mu):
        raise ValueError(f"model.mu must be a finite number, got {mu!r}")
    if type(ph_correction) is not bool:
        raise ValueError(
            f"model.ph_correction must be a boolean, got {ph_correction!r}"
        )
    if isinstance(lam, bool) or not isinstance(lam, (int, float)) or not math.isfinite(lam) or lam <= 0.0:
        raise ValueError(f"model.lam must be positive and finite, got {lam!r}")
    if (
        isinstance(cpl_rtol, bool)
        or not isinstance(cpl_rtol, (int, float))
        or not math.isfinite(cpl_rtol)
        or cpl_rtol <= 0.0
        or cpl_rtol >= 1.0
    ):
        raise ValueError(
            f"model.cpl_rtol must satisfy 0 < cpl_rtol < 1, got {cpl_rtol!r}"
        )
    if 'vtol' in _ignored:
        raise ValueError(
            "'vtol' has been replaced by 'cpl_rtol', which is relative to the "
            "channel reference scale. Set 'cpl_rtol' explicitly."
        )

    if V0 != 0.0 and L % ny != 0:
        raise ValueError(
            f"imoire_c4 with V0 != 0 requires unit cell L ({L}) to be a "
            f"multiple of ny ({ny}) for one-body periodicity"
        )

    filling_pq: Optional[Tuple[int, int]] = None
    if symmetry == 'Z2':
        if filling is not None:
            raise ValueError(
                "model.filling cannot be set with symmetry='Z2' (grand canonical; "
                "tune model.mu instead)"
            )
        _space = space_fn if space_fn is not None else build_fermionic
        spc, ops = _space('Z2')
    else:
        custom_space = space_fn is not None and space_fn is not build_fermionic
        if custom_space and filling is not None:
            raise ValueError(
                "Specify either model.filling or custom space_fn, not both"
            )
        filling_pq = _parse_filling(filling)
        p_fill, q_fill = filling_pq
        if custom_space:
            spc, ops = space_fn('U1')
        else:
            if L % q_fill != 0:
                raise ValueError(
                    f"imoire_c4 with U1 filling {p_fill}/{q_fill} requires unit "
                    f"cell L ({L}) to be divisible by {q_fill}"
                )
            if filling_pq == (1, 2):
                spc, ops = build_fermionic('U1')
            else:
                spc, ops = _build_shifted_fermionic_u1(p_fill, q_fill)

    U0 = C / math.sqrt(2.0 * math.pi)
    ch = _channel_templates(ops)

    a0, Ly, alpha, g0 = _c4_geometry(lB, ny)
    harmonics = _c4_harmonics(V0, g0)

    if V0 != 0.0:
        # Assemble across two cells plus hopping span and verify strict
        # period-L translational invariance of both diagonal and hopping terms.
        B_full = onebody_matrix(2 * L + ny, Ly, lB, harmonics, comm_tol=comm_tol)
        diag_err = max(
            abs(B_full[s + L, s + L] - B_full[s, s]) for s in range(L)
        )
        hop_err = max(
            abs(B_full[s + L + ny, s + L] - B_full[s + ny, s]) for s in range(L)
        )
        if max(diag_err, hop_err) > 1e-10:
            raise ValueError(
                f"C4 one-body matrix is not periodic with cell length L={L} "
                f"(diag_err={diag_err:.3e}, hop_err={hop_err:.3e})"
            )
        B = B_full[:L + ny, :L + ny]
    else:
        B = np.zeros((L + ny, L + ny), dtype=complex)

    yk = _adaptive_yukawa(Ly, lB, C, lam, cpl_rtol, L, int_tol=int_tol)
    twobody: _ChannelTally = yk['tally']
    kept_dens: List[Tuple[int, float]] = yk['kept_dens']
    kept_pairs: List[Tuple[int, int, float]] = yk['kept_pairs']

    filling_str = f"{filling_pq[0]}/{filling_pq[1]}" if filling_pq is not None else "grand-canonical (Z2)"

    logger.info("─" * 60)
    logger.info("Infinite Moire C4 Coefficients".center(60))
    logger.info("─" * 60)
    logger.info("")
    logger.info(f"  L={L}, lB={lB}, ny={ny}, a0={a0:.6f}, Ly={Ly:.6f}")
    logger.info(
        f"  symmetry={symmetry}, filling={filling_str}, alpha={alpha:.6f}"
    )
    logger.info(
        f"  V0={V0}, U0={U0}, C={C}, mu={mu}, ph_correction={ph_correction}, lam={lam}"
    )
    logger.info(
        f"  max|B|={np.max(np.abs(B)):.6e},  V00={yk['V00']:.6e},  "
        f"cpl_rtol={cpl_rtol:.1e}, warn_frac={warn_frac:.1e}"
    )
    logger.info(
        f"  adaptive range: q_max_dens={yk['q_max_dens']}, p_max={yk['p_max']}, "
        f"q_max_pair={yk['q_max_pair']}, max_span={yk['max_span']}"
    )
    logger.info("")

    # --- Append anchored two-body InteractionNSite terms ---
    # Density-density: n_s n_{s+q} anchored at s in [0, L).
    for q, W in kept_dens:
        win = [ch['N4'].clone()] + [ch['I4'].clone() for _ in range(q - 1)] + [ch['N4'].clone()]
        for s in range(L):
            tags = ['V', 'DENS', 'IBC'] if s + q >= L else ['V', 'DENS']
            interactions.append(InteractionNSite(
                cpl=float(W),
                label=tags,
                sites=[s, s + q, s + q, s],
                tnsrs=[t.clone() for t in win],
            ))

    # Pair-hopping: p = -u and its Hermitian conjugate p = +u both anchor at
    # min(sites) = s in [0, L) on the exact same window [s, s + u + q].
    for u, q, W in kept_pairs:
        win_neg = _four_op_window(0, u + q, q, u, ch)
        win_pos = _four_op_window(u, q, u + q, 0, ch)
        for s in range(L):
            tags = ['V', 'PAIR', 'IBC'] if s + u + q >= L else ['V', 'PAIR']
            interactions.append(InteractionNSite(
                cpl=float(W),
                label=tags,
                sites=[s, s + u + q, s + q, s + u],
                tnsrs=[t.clone() for t in win_neg],
            ))
            interactions.append(InteractionNSite(
                cpl=float(W),
                label=tags,
                sites=[s + u, s + q, s + u + q, s],
                tnsrs=[t.clone() for t in win_pos],
            ))

    # --- Uniform bulk particle-hole shift & one-body terms ---
    # On an infinite cylinder every orbital sees the exact same density-density
    # neighbors at ±q, so (1/2) sum_{j != i} U_{ij} = sum_{q >= 1} W(0, q).
    ph_mu = float(sum(W for _, W in kept_dens))
    mu_eff = float(mu) + (ph_mu if ph_correction else 0.0)

    onebody_ref = max(float(np.max(np.abs(B))), abs(mu_eff))
    onebody = _ChannelTally('one-body', onebody_ref, cpl_rtol)

    for intr in interactions:
        if isinstance(intr, Interaction1Site) and 'DIAG' in intr.label:
            if not (0 <= intr.site < L):
                raise ValueError(
                    f"DIAG site {intr.site} outside unit cell [0, {L})"
                )
            cpl = float(B[intr.site, intr.site].real) - mu_eff
            if onebody.keep(cpl, force=ph_correction):
                intr.cpl = cpl
                intr.tnsr = ch['N4'].clone()
            else:
                intr.cpl = 0.0
        elif isinstance(intr, Interaction2Site) and 'HOP' in intr.label:
            i, j = intr.leading_site, intr.terminal_site
            if not (0 <= i < L) or j != i + ny:
                raise ValueError(
                    f"Unexpected C4 HOP bond ({i}, {j}) for L={L}, ny={ny}"
                )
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
        "  PH correction enabled=%s; bulk ph_mu=%.6g; uniform mu=%g; mu_eff=%.6g",
        ph_correction, ph_mu, mu, mu_eff,
    )
    if not ph_correction or V0 != 0.0 or mu != 0.0:
        logger.info(
            "  PH restoration of the interacting Hamiltonian requires "
            "ph_correction=true, V0=0, and mu=0."
        )
    onebody.report(warn_frac)
    twobody.report(warn_frac)
    logger.info("")

    # Attach coefficient metadata on ops for tests / inspection.
    ops['_moire_B'] = B
    ops['_moire_V'] = yk['V_cache']
    ops['_moire_ph_mu'] = ph_mu
    ops['_moire_mu_eff'] = mu_eff
    ops['_moire_discard'] = {
        t.name: {
            'ref': t.ref, 'thresh': t.thresh,
            'n_total': t.n_total, 'n_drop': t.n_drop,
            'sum_total': t.sum_total, 'sum_drop': t.sum_drop,
            'max_drop': t.max_drop, 'tail_bound': t.tail_bound,
            'fraction': t.fraction,
        }
        for t in (onebody, twobody)
    }
    ops['_moire_params'] = {
        'L': L, 'lB': lB, 'ny': ny, 'a0': a0, 'Ly': Ly, 'alpha': alpha,
        'V0': V0, 'U0': U0, 'C': C, 'mu': mu, 'ph_correction': ph_correction,
        'lam': lam, 'g0': g0, 'symmetry': symmetry, 'filling': filling_pq,
        'q_max_dens': yk['q_max_dens'], 'p_max': yk['p_max'],
        'q_max_pair': yk['q_max_pair'], 'max_span': yk['max_span'],
    }

    return spc, ops
