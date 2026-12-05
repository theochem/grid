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
"""Tests for HirshfeldWeights module."""

import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose

from grid.atomgrid import AtomGrid
from grid.hirshfeld import HirshfeldWeights
from grid.molgrid import MolGrid
from grid.onedgrid import GaussChebyshevLobatto, GaussLaguerre, GaussLegendre
from grid.rtransform import BeckeRTransform


@pytest.mark.parametrize("atnum", [1, 6, 7, 8])
def test_proatom_density_knots_and_non_negative_tail(atnum):
    """Pro-atom spline reproduces tabulated knots and decays monotonically without negatives."""
    rad, rho = HirshfeldWeights._load_npz_proatom(atnum)
    at_knots = HirshfeldWeights._get_proatom_density(atnum, rad)
    assert_allclose(at_knots, rho, rtol=1e-12, atol=0.0)

    radii = np.concatenate([np.linspace(0.0, 150.0, 500), np.array([250.0, 500.0])])
    dens = HirshfeldWeights._get_proatom_density(atnum, radii)
    assert dens.shape == radii.shape
    assert np.all(np.isfinite(dens))
    assert np.all(dens >= 0.0)
    assert np.all(dens[radii <= 50.0] > 0.0)

    tail_radii = np.array([rad[-1], rad[-1] + 5.0, rad[-1] + 20.0, 500.0])
    log_tail = HirshfeldWeights._get_proatom_log_density(atnum, tail_radii)
    assert np.all(np.isfinite(log_tail))
    assert_allclose(log_tail[0], np.log(rho[-1]), rtol=1e-12, atol=0.0)
    assert np.all(np.diff(log_tail) <= 0.0)


@pytest.mark.parametrize("atnum", [1, 6, 7, 8])
def test_generate_proatom_matches_radial_density(atnum):
    """Public generate_proatom matches _get_proatom_density across near, mid, and far points."""
    coord = np.array([0.2, -0.3, 0.5])
    points = np.array(
        [
            coord,
            coord + np.array([1.0, 0.0, 0.0]),
            coord + np.array([0.0, 20.0, 0.0]),
            coord + np.array([0.0, 0.0, 500.0]),
        ]
    )
    dists = np.linalg.norm(points - coord, axis=1)
    actual = HirshfeldWeights.generate_proatom(points, coord, atnum)
    expected = HirshfeldWeights._get_proatom_density(atnum, dists)
    assert actual.shape == (len(points),)
    assert np.all(np.isfinite(actual))
    assert np.all(actual >= 0.0)
    assert_allclose(actual, expected, rtol=1e-14, atol=0.0)


def test_hydrogen_proatom_matches_analytic_exponential():
    """Log-density spline reproduces exact H 1s exponential density without oscillation."""
    radii = np.array([0.0, 0.5, 1.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0])
    expected = np.exp(-2.0 * radii) / np.pi
    actual = HirshfeldWeights._get_proatom_density(1, radii)
    assert_allclose(actual, expected, rtol=1e-12, atol=0.0)


def test_hirshfeld_analytic_h2_weights_near_and_far_field():
    """H2 Hirshfeld weights match exact analytic logistic ratio through r = 1e16."""
    hw = HirshfeldWeights()
    atcoords = np.array([[0.0, 0.0, -1.0], [0.0, 0.0, 1.0]])
    atnums = np.array([1, 1])

    # Equidistant points (exact 0.5) and off-axis points (exact 1/(1 + exp(+-4))).
    shared_pts = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 500.0],
            [500.0, 0.0, 0.0],
            [2.5e15, 0.0, 0.0],
            [1.0e16, 0.0, 0.0],
        ]
    )
    n_pts = len(shared_pts)
    points = np.vstack([shared_pts, shared_pts])
    indices = np.array([0, n_pts, 2 * n_pts])

    weights = hw(points, atcoords, atnums, indices)
    w0, w1 = weights[:n_pts], weights[n_pts:]

    r0 = np.linalg.norm(shared_pts - atcoords[0], axis=1)
    r1 = np.linalg.norm(shared_pts - atcoords[1], axis=1)
    # Exact H 1s weight: 1 / (1 + exp(-2 * (r1 - r0))).
    expected_w0 = 1.0 / (1.0 + np.exp(-2.0 * (r1 - r0)))
    expected_w1 = 1.0 / (1.0 + np.exp(-2.0 * (r0 - r1)))

    assert_allclose(w0, expected_w0, rtol=1e-12, atol=1e-14)
    assert_allclose(w1, expected_w1, rtol=1e-12, atol=1e-14)
    assert_allclose(w0 + w1, np.ones(n_pts), rtol=0.0, atol=1e-14)


def test_hirshfeld_weights_bounded_and_accurate_on_molecular_grids():
    """Weights stay in [0, 1] and integrate accurately across Laguerre and Becke grids."""
    hw = HirshfeldWeights()
    c0, c1 = np.array([0.0, 0.0, -0.5]), np.array([0.0, 0.0, 0.5])

    # H2 on GaussLaguerre(50) (far radial tail beyond r = 19 bohr).
    atg1 = AtomGrid.from_pruned(
        GaussLaguerre(50), 0.5, r_sectors=np.array([]), d_sectors=np.array([17]), center=c0
    )
    atg2 = AtomGrid.from_pruned(
        GaussLaguerre(50), 0.5, r_sectors=np.array([]), d_sectors=np.array([17]), center=c1
    )
    mg_laguerre = MolGrid(np.array([1, 1]), [atg1, atg2], hw)
    assert np.all(np.isfinite(mg_laguerre.aim_weights))
    assert np.all(mg_laguerre.aim_weights >= 0.0)
    assert np.all(mg_laguerre.aim_weights <= 1.0)
    d0 = np.linalg.norm(mg_laguerre.points - c0, axis=1)
    d1 = np.linalg.norm(mg_laguerre.points - c1, axis=1)
    fn = np.exp(-2.0 * d0) / np.pi + 1.5 * np.exp(-2.0 * d1) / np.pi
    assert_allclose(mg_laguerre.integrate(fn), 2.5, rtol=1e-4)

    # H2 on BeckeRTransform + closed GaussChebyshevLobatto (contains trimmed r = 1e16 shell).
    radial_closed = BeckeRTransform(1e-3, 1.5).transform_1d_grid(GaussChebyshevLobatto(20))
    mg_closed = MolGrid(
        np.array([1, 1]),
        [
            AtomGrid(radial_closed, degrees=[11], center=c0),
            AtomGrid(radial_closed, degrees=[11], center=c1),
        ],
        hw,
    )
    assert np.all(np.isfinite(mg_closed.aim_weights))
    assert np.all(mg_closed.aim_weights >= 0.0)
    assert np.all(mg_closed.aim_weights <= 1.0)

    # H2 on BeckeRTransform + GaussLegendre(50).
    radial = BeckeRTransform(1e-3, 1.5).transform_1d_grid(GaussLegendre(50))
    mg_becke = MolGrid(
        np.array([1, 1]),
        [
            AtomGrid(radial, degrees=[11], center=np.array([0.0, 0.0, 0.0])),
            AtomGrid(radial, degrees=[11], center=np.array([2.0, 0.0, 0.0])),
        ],
        hw,
    )
    assert np.all(np.isfinite(mg_becke.aim_weights))
    assert np.all(mg_becke.aim_weights >= 0.0)
    assert np.all(mg_becke.aim_weights <= 1.0)


def test_hirshfeld_weights_h2o_partition_of_unity():
    """Heteronuclear H2O weights sum to 1 across near, mid, and float64-underflow radii."""
    hw = HirshfeldWeights()
    atcoords = np.array([[0.0, 0.0, 0.0], [1.8, 0.0, 0.0], [0.0, 1.8, 0.0]])
    atnums = np.array([8, 1, 1])

    shared_pts = np.array([[0.5, 0.5, 0.0], [10.0, 5.0, 0.0], [50.0, 0.0, 0.0], [500.0, 0.0, 0.0]])
    n_shared = len(shared_pts)
    points = np.vstack([shared_pts, shared_pts, shared_pts])
    indices = np.array([0, n_shared, 2 * n_shared, 3 * n_shared])

    weights = hw(points, atcoords, atnums, indices)
    assert np.all(np.isfinite(weights))
    assert np.all(weights >= 0.0)
    assert np.all(weights <= 1.0)
    weight_sum = weights[:n_shared] + weights[n_shared : 2 * n_shared] + weights[2 * n_shared :]
    assert_allclose(weight_sum, np.ones(n_shared), rtol=0.0, atol=1e-14)


def test_hirshfeld_infinite_coordinates_return_finite_equal_weights():
    """Infinite radial coordinates return finite 1/M weights without NaNs or warnings."""
    hw = HirshfeldWeights()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        w_single = hw(
            np.array([[np.inf, 0.0, 0.0], [0.0, 0.0, 0.0]]),
            np.array([[0.0, 0.0, 0.0]]),
            np.array([7]),
            np.array([0, 2]),
        )
        w_pair = hw(
            np.array([[np.inf, 0.0, 0.0], [np.inf, 0.0, 0.0]]),
            np.array([[0.0, 0.0, -0.5], [0.0, 0.0, 0.5]]),
            np.array([1, 1]),
            np.array([0, 1, 2]),
        )
    assert not caught
    assert_allclose(w_single, np.array([1.0, 1.0]), atol=0.0)
    assert_allclose(w_pair, np.array([0.5, 0.5]), atol=0.0)


def test_hirshfeld_synthetic_tail_clamp_head_extrap_and_zero_entries(monkeypatch):
    """Test positive/zero tail clamping, r < rad[0] extrapolation, and trailing zero density."""
    # 1. Non-negative right-endpoint slope is clamped to 0 and handles r == inf without NaN.
    rad_inc = np.array([1.0, 2.0, 3.0, 4.0])
    rho_inc = np.exp(np.array([-1.0, -2.0, -2.0, -1.0]))
    monkeypatch.setattr(
        HirshfeldWeights, "_load_npz_proatom", staticmethod(lambda _n: (rad_inc, rho_inc))
    )
    out_tail = HirshfeldWeights._get_proatom_log_density(99, np.array([4.0, 10.0, np.inf]))
    assert_allclose(out_tail, np.full(3, -1.0), atol=1e-14)

    # 2. r < rad[0] uses linear log-head extrapolation (and flat head_slope == 0 handles -inf).
    rad_shift = np.array([1.0, 2.0, 3.0, 4.0])
    rho_exp = np.exp(-2.0 * rad_shift)
    monkeypatch.setattr(
        HirshfeldWeights, "_load_npz_proatom", staticmethod(lambda _n: (rad_shift, rho_exp))
    )
    out_head = HirshfeldWeights._get_proatom_log_density(99, np.array([0.0, 0.5, 1.0]))
    assert_allclose(out_head, np.array([0.0, -1.0, -2.0]), rtol=1e-12, atol=1e-14)

    rho_const = np.full(4, 0.5)
    monkeypatch.setattr(
        HirshfeldWeights, "_load_npz_proatom", staticmethod(lambda _n: (rad_shift, rho_const))
    )
    out_const = HirshfeldWeights._get_proatom_log_density(
        99, np.array([-np.inf, 0.0, 10.0, np.inf])
    )
    assert_allclose(out_const, np.full(4, np.log(0.5)), atol=1e-14)

    # 3. Trailing zero entries in custom tables are filtered cleanly instead of failing np.log.
    rad_zeros = np.array([0.0, 1.0, 2.0, 3.0, 10.0])
    rho_zeros = np.array([1.0, np.exp(-2.0), np.exp(-4.0), 0.0, 0.0])
    monkeypatch.setattr(
        HirshfeldWeights, "_load_npz_proatom", staticmethod(lambda _n: (rad_zeros, rho_zeros))
    )
    out_z = HirshfeldWeights._get_proatom_density(99, np.array([0.0, 2.0, 5.0]))
    assert_allclose(out_z, np.exp(-2.0 * np.array([0.0, 2.0, 5.0])), rtol=1e-12, atol=0.0)

    # 4. Fewer than two strictly positive entries raises ValueError.
    monkeypatch.setattr(
        HirshfeldWeights,
        "_load_npz_proatom",
        staticmethod(lambda _n: (np.array([0.0, 1.0]), np.array([1.0, 0.0]))),
    )
    with pytest.raises(ValueError, match="strictly positive"):
        HirshfeldWeights._get_proatom_log_density(99, np.array([0.5]))


def test_hirshfeld_shapes_empty_inputs_and_invalid_atnums():
    """Verify scalar/2D/empty radial shapes, empty slices/points, and TypeError on float atnums."""
    hw = HirshfeldWeights()
    assert HirshfeldWeights._get_proatom_density(1, 1.0).shape == (1,)
    assert HirshfeldWeights._get_proatom_density(1, np.array([[0.0], [1.0]])).shape == (2,)
    assert HirshfeldWeights._get_proatom_density(1, np.array([])).shape == (0,)

    empty_w = hw(np.zeros((0, 3)), np.array([[0.0, 0.0, 0.0]]), np.array([1]), np.array([0, 0]))
    assert empty_w.shape == (0,)

    # Zero-length slice for middle atom + covered points for outer atoms.
    pts = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 3.0]])
    w_slices = hw(
        pts,
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 2.0]]),
        np.array([1, 1, 1]),
        np.array([0, 1, 1, 3]),
    )
    assert w_slices.shape == (3,)
    assert np.all(np.isfinite(w_slices))
    assert np.all((w_slices >= 0.0) & (w_slices <= 1.0))

    with pytest.raises(TypeError, match="should be int"):
        hw(np.zeros((2, 3)), np.zeros((1, 3)), np.array([1.0]), np.array([0, 2]))
