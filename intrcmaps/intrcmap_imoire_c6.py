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


"""Interaction map for the LLL-projected C6 moire model on an infinite cylinder.

Emits the unit-cell one-body slots (onsite diagonal potential and `ny`-step
hopping, with cross-cell hops tagged `'IBC'`). Because the oblique C6
harmonics produce a sine-modulated hopping `h_n = -2 t sin(pi n / ny + delta)`
whose sign alternates every `ny` orbitals, the one-body Hamiltonian repeats
every `2 ny` orbitals in the Landau gauge. Screened Yukawa two-body
interactions are generated adaptively by `build_imoire_c6`.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, List

from alice.network.interaction import (
    Interaction,
    Interaction1Site,
    Interaction2Site,
)

if TYPE_CHECKING:
    from alice.physics.geometry import Geometry

# Alice loads file plugins under the generic module name ``_alice_plugin``.
# Use an explicit Alice-child logger so INFO records inherit Alice's handlers
# and are written to both alice.log and the runner's combined iknot.log.
logger = logging.getLogger('alice.plugins.intrcmap_imoire_c6')


def intrcmap_imoire_c6(geo: Geometry) -> List[Interaction]:
    """Enumerate unit-cell one-body interaction slots for infinite moire_c6.

    Reads from `geo.cfg`:

    - `lattice` — must be `'chain'`
    - `bcx` — must be `'IBC'`
    - `lx` — unit-cell length `N` (number of Landau-gauge orbitals in the cell)
    - `ny` — triangular periods around the cylinder; also the hopping distance

    Bonds where the two oblique C6 harmonics cancel destructively (e.g.
    `n = 0` at `delta = 0`) are still emitted here and dropped to `cpl = 0.0`
    by `build_imoire_c6`. Two-body `InteractionNSite` terms are appended
    adaptively by `build_imoire_c6` once the Yukawa parameters (`lam`,
    `cpl_rtol`) are known.
    """
    if geo.lattice != 'chain':
        raise ValueError(
            f"imoire_c6 interaction map requires lattice='chain', got '{geo.lattice}'"
        )

    bcx = geo.cfg.get('bcx', 'OBC').upper()
    if bcx != 'IBC':
        raise ValueError(
            f"imoire_c6 interaction map requires bcx='IBC', got '{bcx}'"
        )

    N = int(geo.lx)
    ny = int(geo.cfg.get('ny', 2))
    if N < 1:
        raise ValueError(f"imoire_c6 requires lx >= 1, got {N}")
    if ny < 1:
        raise ValueError(f"imoire_c6 requires ny >= 1, got {ny}")

    interactions: List[Interaction] = []

    logger.info("─" * 60)
    logger.info("Infinite Moire C6 Interaction Map".center(60))
    logger.info("─" * 60)
    logger.info("")
    logger.info(f"  Unit cell N = {N},  ny = {ny},  bcx = {bcx}")
    logger.info("")

    # --- One-body diagonal potential slots ---
    for site in range(N):
        interactions.append(Interaction1Site(
            label=['B', 'DIAG'],
            site=site,
        ))

    # --- One-body hopping at separation ny (oblique C6 harmonics) ---
    n_ibc_hop = 0
    for n in range(N):
        terminal = n + ny
        tags = ['B', 'HOP', 'IBC'] if terminal >= N else ['B', 'HOP']
        if terminal >= N:
            n_ibc_hop += 1
        interactions.append(Interaction2Site(
            label=tags,
            leading_site=n,
            terminal_site=terminal,
        ))

    logger.info(f"  Diagonal one-body:          {N}")
    logger.info(f"  Hopping (sep={ny}):          {N} ({n_ibc_hop} crossing cell boundary)")
    logger.info("  Two-body terms:             generated adaptively by build_imoire_c6")
    logger.info("")

    return interactions
