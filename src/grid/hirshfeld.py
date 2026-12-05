# GRID is a numerical integration module for quantum chemistry.
#
# Copyright (C) 2011-2020 The GRID Development Team.
#
# This file is part of GRID.
#
# GRID is free software; you can redistribute it and/or
# modify it under the terms of the GNU General Public License
# as published by the Free Software Foundation; either version 3
# of the License, or (at your option) any later version.
#
# GRID is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program; if not, see <http://www.gnu.org/licenses/>
# --
"""Hirshfeld Weights Module."""

from importlib.resources import files

import numpy as np
from scipy.interpolate import CubicSpline


class HirshfeldWeights:
    """Hirshfeld weights functions holder class."""

    def __init__(self):
        """Initialize class."""

    @staticmethod
    def _load_npz_proatom(num):
        """Return radial grid points and neutral density for a given atomic number."""
        data = np.load(files("grid.data.proatoms").joinpath(f"a{num:03d}.npz"))
        return data["r"], data["dn"]

    @staticmethod
    def _get_proatom_log_density(num, coords_radial):
        """Evaluate log-density of pro-atom on the given radial points.

        Interpolates ``log(rho)`` with a natural cubic spline over the strictly
        positive tabulated radial grid and extrapolates linearly in log-space
        (exponential decay) beyond the tabulated upper bound so the
        reconstructed density remains strictly non-negative and free of
        polynomial oscillation.

        Parameters
        ----------
        num: int
            Atomic number of pro-atom.
        coords_radial: np.ndarray(K,)
            Radial grid points.

        Returns
        -------
        np.ndarray(K,)
            Natural logarithm of pro-atom densities evaluated on :math:`K`
            radial grid points.
        """
        rad, rho = HirshfeldWeights._load_npz_proatom(num)
        pos = rho > 0
        if np.count_nonzero(pos) < 2:
            raise ValueError(
                "Pro-atom density table must contain at least two strictly positive entries."
            )
        rad = rad[pos]
        log_rho = np.log(rho[pos])

        r = np.asarray(coords_radial, dtype=float).ravel()
        cspline = CubicSpline(rad, log_rho, bc_type="natural", extrapolate=False)

        r_clipped = np.clip(r, rad[0], rad[-1])
        out = cspline(r_clipped)

        above = r > rad[-1]
        if np.any(above):
            tail_slope = min(float(cspline(rad[-1], 1)), 0.0)
            if tail_slope == 0.0:
                out[above] = log_rho[-1]
            else:
                out[above] = log_rho[-1] + tail_slope * (r[above] - rad[-1])

        below = r < rad[0]
        if np.any(below):
            head_slope = float(cspline(rad[0], 1))
            if head_slope == 0.0:
                out[below] = log_rho[0]
            else:
                out[below] = log_rho[0] + head_slope * (r[below] - rad[0])

        return out

    @staticmethod
    def _get_proatom_density(num, coords_radial):
        """Evaluate density of pro-atom on the given points.

        Parameters
        ----------
        num: int
            Atomic number of pro-atom.
        coords_radial: np.ndarray(K,)
            Radial grid points.

        Returns
        -------
        np.ndarray(K,)
            Pro-atom densities evaluated on :math:`K` radial grid points.
        """
        return np.exp(HirshfeldWeights._get_proatom_log_density(num, coords_radial))

    @staticmethod
    def generate_proatom(points, coord, num):
        """Evaluate pro-atom densities on the given grid points.

        Parameters
        ----------
        points: np.ndarray(N, 3)
            Cartesian coordinates of :math:`N` grid points.
        coord: np.ndarray(3,)
            Cartesian coordinates of the atom.
        num: int
            Atomic number of the atom.

        Returns
        -------
        np.ndarray(N,)
            Pro-atom densities evaluated on :math:`N` grid points.
        """
        # compute distance of grid points from atom
        dist = np.linalg.norm(points[:, None] - coord, axis=-1)
        # compute pro-atom density
        return HirshfeldWeights._get_proatom_density(num, dist)

    def __call__(self, points, atcoords, atnums, indices):
        """Evaluate integration weights on the given grid points.

        Parameters
        ----------
        points: np.ndarray(N,3)
            Cartesian coordinates of :math:`N` grid points.
        atcoords: np.ndarray(M,3)
            Cartesian coordinates of the :math:`M` atoms in molecule.
        atnums: np.ndarray(M,)
            Atomic number of :math:`M` atoms in molecule.
        indices : np.ndarray(M+1,)
            Indices of atomic grid points for each :math:`M` atoms in molecule.

        Return
        ------
        np.ndarray(N,)
            Hirshfeld integration weights evaluated on :math:`N` grid points.
        """
        if atnums.dtype != int:
            raise TypeError(f"Parameter atnums dtype {atnums.dtype} should be int.")
        n_points = len(points)
        n_atoms = len(atnums)
        log_aim_weights = np.full(n_points, -np.inf, dtype=float)
        covered = np.zeros(n_points, dtype=bool)
        max_log = np.full(n_points, -np.inf, dtype=float)
        sum_exp = np.zeros(n_points, dtype=float)
        # Shifted online log-sum-exp keeps the denominator O(1) at all finite radii
        # (avoiding float64 ULP absorption at large r such as 1e16) in O(N) memory.
        log_density_fn = type(self)._get_proatom_log_density
        for index, atnum in enumerate(atnums):
            dist = np.linalg.norm(points[:, None] - atcoords[index], axis=-1)
            log_proatom = log_density_fn(atnum, dist)
            new_max = np.maximum(max_log, log_proatom)
            both_neg_inf = np.isneginf(new_max)
            safe_max = np.where(both_neg_inf, 0.0, new_max)
            prev_scale = np.where(np.isneginf(max_log), 0.0, np.exp(max_log - safe_max))
            curr_term = np.where(both_neg_inf, 0.0, np.exp(log_proatom - safe_max))
            sum_exp = sum_exp * prev_scale + curr_term
            max_log = new_max
            start, end = indices[index], indices[index + 1]
            log_aim_weights[start:end] = log_proatom[start:end]
            covered[start:end] = True

        aim_weights = np.zeros(n_points, dtype=float)
        positive_denom = sum_exp > 0.0
        if np.any(positive_denom):
            aim_weights[positive_denom] = (
                np.exp(log_aim_weights[positive_denom] - max_log[positive_denom])
                / sum_exp[positive_denom]
            )
        # For points where all pro-atom log-densities underflowed to -inf (e.g. r == inf),
        # assign equal finite weights 1 / M to covered atoms rather than emitting NaN.
        zero_denom_covered = (~positive_denom) & covered
        if np.any(zero_denom_covered) and n_atoms > 0:
            aim_weights[zero_denom_covered] = 1.0 / n_atoms
        return aim_weights
