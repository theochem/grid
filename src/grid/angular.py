# GRID is a numerical integration module for quantum chemistry.
#
# Copyright (C) 2011-2019 The GRID Development Team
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
"""
Angular grid module for constructing integration grids on the unit sphere.

The Lebedev grid points used were obtained from the theochem/HORTON package.
Their calculations were based on F77 translation by Dr. Christoph van Wuellen
and these are the comments from that translation.

This subroutine is part of a set of subroutines that generate
Lebedev grids [1]_ [2]_ [3]_ [4]_ [5]_ [6]_ for integration on a sphere. The original
C-code [1]_ was kindly provided by Dr. Dmitri N. Laikov and
translated into Fortran by Dr. Christoph van Wuellen.
This subroutine was translated from C to fortran77 by hand.
Users of this code are asked to include reference [1]_ in their
publications, and in the user- and programmers-manuals
describing their codes.
This code was distributed through CCL (http://www.ccl.net/).

The symmetric spherical t-design were obtained from reference [7]_.

The icosahedral grids are nested: the points of each grid are the first points of the next
larger grid. Level n has ``10 * 4**n + 2`` points, made by n midpoint subdivisions of the
icosahedron [8]_ with the new points pushed onto the unit sphere. The weights are positive, equal
on each orbit of the icosahedral group :math:`I_h`, and integrate all spherical harmonics up to
the grid degree exactly. Among such weights, the ones closest to the spherical Voronoi cell areas
of the points were chosen.

References
----------
The following references are for the Lebedev grid points.

.. [1] V.I. Lebedev, and D.N. Laikov
   "A quadrature formula for the sphere of the 131st algebraic order of accuracy"
   Doklady Mathematics, Vol. 59, No. 3, 1999, pp. 477-481.
.. [2] V.I. Lebedev "A quadrature formula for the sphere of 59th algebraic order of accuracy"
   Russian Acad. Sci. Dokl. Math., Vol. 50, 1995, pp. 283-286.
.. [3] V.I. Lebedev, and A.L. Skorokhodov "Quadrature formulas of orders 41, 47, and 53 for
   the sphere" Russian Acad. Sci. Dokl. Math., Vol. 45, 1992, pp. 587-592.
.. [4] V.I. Lebedev "Spherical quadrature formulas exact to orders 25-29"
   Siberian Mathematical Journal, Vol. 18, 1977, pp. 99-107.
.. [5] V.I. Lebedev "Quadratures on a sphere" Computational Mathematics and Mathematical
   Physics, Vol. 16, 1976, pp. 10-24.
.. [6] V.I. Lebedev "Values of the nodes and weights of ninth to seventeenth order Gauss-Markov
   quadrature formulae invariant under the octahedron group with inversion" Computational
   Mathematics and Mathematical Physics, Vol. 15, 1975, pp. 44-51.

The following references are for the symmetric spherical t-design points:

.. [7] R. S. Womersley, Efficient Spherical Designs with Good Geometric Properties.
   In: Dick J., Kuo F., Wozniakowski H. (eds) Contemporary Computational Mathematics -
   A Celebration of the 80th Birthday of Ian Sloan. Springer (2018) pp. 1243-1285
   https://doi.org/10.1007/978-3-319-72456-0_57

The following reference is for the icosahedral grid points:

.. [8] J. R. Baumgardner, and P. O. Frederickson "Icosahedral Discretization of the Two-Sphere"
   SIAM Journal on Numerical Analysis, Vol. 22, No. 6, 1985, pp. 1107-1115.
   https://doi.org/10.1137/0722066

"""

from __future__ import annotations

import warnings
from bisect import bisect_left
from importlib.resources import files

import numpy as np

from grid.basegrid import Grid

# Lebedev dictionary for grid's number of points (keys) and degrees (values)
LEBEDEV_NPOINTS = {
    6: 3,
    18: 5,
    26: 7,
    38: 9,
    50: 11,
    74: 13,
    86: 15,
    110: 17,
    146: 19,
    170: 21,
    194: 23,
    230: 25,
    266: 27,
    302: 29,
    350: 31,
    434: 35,
    590: 41,
    770: 47,
    974: 53,
    1202: 59,
    1454: 65,
    1730: 71,
    2030: 77,
    2354: 83,
    2702: 89,
    3074: 95,
    3470: 101,
    3890: 107,
    4334: 113,
    4802: 119,
    5294: 125,
    5810: 131,
}
SPHERICAL_NPOINTS = {
    2: 1,
    6: 3,
    12: 5,
    32: 7,
    48: 9,
    70: 11,
    94: 13,
    120: 15,
    156: 17,
    192: 19,
    234: 21,
    278: 23,
    328: 25,
    380: 27,
    438: 29,
    498: 31,
    564: 33,
    632: 35,
    706: 37,
    782: 39,
    864: 41,
    948: 43,
    1038: 45,
    1130: 47,
    1228: 49,
    1328: 51,
    1434: 53,
    1542: 55,
    1656: 57,
    1772: 59,
    1894: 61,
    2018: 63,
    2148: 65,
    2280: 67,
    2418: 69,
    2558: 71,
    2704: 73,
    2852: 75,
    3006: 77,
    3162: 79,
    3324: 81,
    3488: 83,
    3658: 85,
    3830: 87,
    4008: 89,
    4188: 91,
    4374: 93,
    4562: 95,
    4756: 97,
    4952: 99,
    5154: 101,
    5358: 103,
    5568: 105,
    5780: 107,
    5998: 109,
    6218: 111,
    6444: 113,
    6672: 115,
    6906: 117,
    7142: 119,
    7384: 121,
    7628: 123,
    7878: 125,
    8130: 127,
    8388: 129,
    8648: 131,
    8914: 133,
    9182: 135,
    9456: 137,
    9732: 139,
    10014: 141,
    10298: 143,
    10588: 145,
    10880: 147,
    11178: 149,
    11478: 151,
    11784: 153,
    12092: 155,
    12406: 157,
    12722: 159,
    13044: 161,
    13368: 163,
    13698: 165,
    14030: 167,
    14368: 169,
    14708: 171,
    15054: 173,
    15402: 175,
    15756: 177,
    16112: 179,
    16474: 181,
    16838: 183,
    17208: 185,
    17580: 187,
    17958: 189,
    18338: 191,
    18724: 193,
    19112: 195,
    19506: 197,
    19902: 199,
    20304: 201,
    20708: 203,
    21118: 205,
    21530: 207,
    21948: 209,
    22368: 211,
    22794: 213,
    23222: 215,
    23656: 217,
    24092: 219,
    24534: 221,
    24978: 223,
    25428: 225,
    25880: 227,
    26338: 229,
    26798: 231,
    27264: 233,
    27732: 235,
    28206: 237,
    28682: 239,
    29164: 241,
    29648: 243,
    30138: 245,
    30630: 247,
    31128: 249,
    31628: 251,
    32134: 253,
    32642: 255,
    33156: 257,
    33672: 259,
    34194: 261,
    34718: 263,
    35248: 265,
    35780: 267,
    36318: 269,
    36858: 271,
    37404: 273,
    37952: 275,
    38506: 277,
    39062: 279,
    39624: 281,
    40188: 283,
    40758: 285,
    41330: 287,
    41908: 289,
    42488: 291,
    43074: 293,
    43662: 295,
    44256: 297,
    44852: 299,
    45454: 301,
    46058: 303,
    46668: 305,
    47280: 307,
    47898: 309,
    48518: 311,
    49144: 313,
    49772: 315,
    50406: 317,
    51042: 319,
    51684: 321,
    52328: 323,
    52978: 325,
}
MAX_DET_NPOINTS = {(degree + 1) ** 2: degree for degree in range(1, 200)}
AHRENS_BEYLKIN_NPOINTS = {
    72: 14,
    132: 19,
    192: 23,
    312: 29,
    372: 32,
    432: 35,
    492: 37,
    572: 39,
    612: 41,
    672: 44,
    732: 45,
    792: 47,
    912: 51,
    972: 53,
    1032: 54,
    1092: 56,
    1272: 60,
    1332: 62,
    1392: 63,
    1512: 66,
    1572: 67,
    1632: 69,
    1692: 70,
    1812: 72,
    1932: 75,
    1992: 76,
    2112: 78,
    2172: 79,
    2232: 80,
    2292: 81,
    2412: 84,
    2472: 85,
    2712: 89,
    2772: 90,
    2832: 91,
    3012: 94,
    3312: 98,
    3372: 99,
    3432: 100,
    3492: 101,
    3612: 103,
    3792: 105,
    4212: 111,
    4332: 113,
    4572: 116,
    4692: 117,
    4992: 121,
    5232: 124,
    5472: 127,
    5592: 128,
    5772: 130,
    6192: 135,
    6312: 136,
    6912: 143,
    7512: 149,
    15012: 210,
}
# Nested icosahedral grids: level n has 10 * 4**n + 2 points
ICOSAHEDRAL_NPOINTS = {12: 5, 42: 9, 162: 15, 642: 27, 2562: 51, 10242: 101}

# Lebedev/Spherical dictionary of grid's degrees (keys) and numbers of points (values)
LEBEDEV_DEGREES = dict([(v, k) for k, v in LEBEDEV_NPOINTS.items()])
SPHERICAL_DEGREES = dict([(v, k) for k, v in SPHERICAL_NPOINTS.items()])
MAX_DET_DEGREES = dict([(v, k) for k, v in MAX_DET_NPOINTS.items()])
AHRENS_BEYLKIN_DEGREES = dict([(v, k) for k, v in AHRENS_BEYLKIN_NPOINTS.items()])
ICOSAHEDRAL_DEGREES = dict([(v, k) for k, v in ICOSAHEDRAL_NPOINTS.items()])

# Cache is used to store the angular grid
LEBEDEV_CACHE = {}
SPHERICAL_CACHE = {}
MAX_DET_CACHE = {}
AHRENS_BEYLKIN_CACHE = {}
ICOSAHEDRAL_CACHE = {}


class AngularGrid(Grid):
    r"""Angular grid for integrating functions on the unit sphere.

    This class numerically evaluates the surface integral of a function
    :math:`f: S^2 \rightarrow \mathbb{R}` over the unit-sphere:

    .. math::
        \int_{S^2} f d\Omega  = \int_0^{2\pi} \int_0^\pi f(\theta, \phi) \sin(\phi)
         d\theta d\phi \approx \sum_{i}^{N} w_i f(\phi_i, \theta_i),

    where :math:`S^2` is the unit-sphere parameterized by the quadrature points
    :math:`\theta_i \in [0, 2\pi]` and :math:`\phi_i \in [0, \pi)`\, and
    :math:`w_{i}` are the weights of the :math:`N` quadrature points. The
    :math:`4\pi` normalization factor present in the original quadrature scheme
    is included in the integration weights.

    Two types of angular grids are supported: Lebedev-Laikov grid and symmetric
    spherical t-design. Specifically, for spherical t-design, the weights are constant
    value of :math:`4 \pi / N`\, where :math:`N` is the number of points in the grid.
    The weights are chosen so that the spherical harmonics are normalized.

    """

    def __init__(
        self,
        degree: int | None = 50,
        *,
        size: int | None = None,
        cache: bool = True,
        method: str = "lebedev",
    ):
        r"""Generate angular grid for a given degree or size.

        Parameters
        ----------
        degree : int or None, optional
            Maximum angular degree :math:`l` of spherical harmonics that the angular grid
            can integrate accurately. If the angular grid corresponding to the given angular
            degree is not supported, the next largest degree is used. If `size` is provided,
            `degree` is ignored.
        size : int or None, optional, keyword-only
            Number of angular grid points. If the angular grid corresponding to the given size is
            not supported, the next largest size is used. If both `degree` and `size` are given,
            `size` is used for constructing the angular grid.
        cache : bool, optional, keyword-only
            If True, then store the points and weights of the AngularGrid in cache
            to avoid duplicate grids that have the same `degree`\.
        method: str, optional, keyword-only
            Method for constructing the angular grid. Options are "lebedev" (for Lebedev-Laikov),
            "spherical" (for symmetric spherical t-design), "maxdet" (for maximum determinant
            grids), "ahrens_beylkin" (for Ahrens-Beylkin grids), and "icosahedral" (for nested
            icosahedral grids). Default is "lebedev".

        Returns
        -------
        AngularGrid
            An instance of angular grid with points and weights on a unit sphere.

        Notes
        -----
        - Sometimes the weights for Lebedev-Laikov grids can be negative. Choosing degrees that have
          positive weights can mitigate round-off errors. Degrees equal to 13, 25 or 27 have
          negative weights. See https://github.com/theochem/grid/issues/158.
        - Icosahedral grids are nested: the points of a grid are the first points of the next
          larger grid, so the integral on the larger grid can reuse the function values of the
          smaller one (e.g., to estimate the error of the smaller grid).

        """
        # check if the method is supported
        method = method.lower()
        if method == "lebedev":
            cache_dict = LEBEDEV_CACHE
        elif method == "spherical":
            cache_dict = SPHERICAL_CACHE
        elif method == "maxdet":
            cache_dict = MAX_DET_CACHE
        elif method == "ahrens_beylkin":
            cache_dict = AHRENS_BEYLKIN_CACHE
        elif method == "icosahedral":
            cache_dict = ICOSAHEDRAL_CACHE
        else:
            raise ValueError(
                f"Method {method} is not supported, choose "
                "'lebedev', 'spherical', 'maxdet', 'ahrens_beylkin' or 'icosahedral'"
            )

        # allow only one of degree or size to be given
        if size is not None:
            warnings.warn(
                # f"Size is used for making the angular grid, degree={degree} is ignored!",
                "Size is used for making the angular grid, degree is ignored!",
                RuntimeWarning,
                stacklevel=2,
            )
            degree = None

        # map degree and size to the supported (i.e., pre-computed) degree and size
        degree, size = self._get_degree_and_size(degree=degree, size=size, method=method)
        # load pre-computed angular points & weights and make angular grid
        if degree not in cache_dict:
            points, weights = self._load_precomputed_angular_grid(degree, size, method)
            # store the points and weights in cache_dict which updates the global cache
            # dictionary for the given method (i.e., LEBEDEV_CACHE or SPHERICAL_CACHE)
            # in this case, if another instance of AngularGrid is created with the same degree,
            # the points and weights are not recomputed.
            if cache:
                cache_dict[degree] = points, weights
        else:
            points, weights = cache_dict[degree]
        self._degree = degree
        # Multiply weights by 4 pi, so that the spherical harmonics are orthonormal,
        #   etc. \int Y_l1 Y_l2 = \delta_{l1, l2}
        # (not necessary for maxdet, ahrens_beylkin and icosahedral, their weights sum to 4 pi)
        if method in ["maxdet", "ahrens_beylkin", "icosahedral"]:
            super().__init__(points, weights)
        else:
            super().__init__(points, weights * 4 * np.pi)

        if method == "lebedev" and np.any(weights < 0.0):
            # Lebedev degrees 13, 25, 27 have negative weights. Symmetric spherical t-design
            # have positive weights (see https://github.com/theochem/grid/issues/158)
            warnings.warn(
                "Lebedev weights are negative which can introduce round-off errors.", stacklevel=2
            )

        self._method = method

    @property
    def degree(self):
        r"""int: The degree of spherical harmonics that this angular grid can integrate exactly."""
        return self._degree

    @property
    def method(self):
        r"""str: Method used for constructing the angular grid."""
        return self._method

    @staticmethod
    def convert_angular_sizes_to_degrees(sizes: np.ndarray, method: str):
        """
        Convert given Lebedev/Spherical design grid sizes to degrees.

        Parameters
        ----------
        sizes : ndarray[int]
            Sequence of angular grid sizes (e.g., number of points for each atomic shell).
        method: str
            Method for constructing the angular grid. Options are "lebedev" (Lebedev-Laikov),
            "spherical" (symmetric spherical t-design), "maxdet" (maximum determinant grids),
            "ahrens_beylkin" (for Ahrens-Beylkin grids), or "icosahedral" (for nested
            icosahedral grids).

        Returns
        -------
        ndarray[int]
            Sequence of the corresponding angular degree of the angular grid corresponding to
            its size.

        """
        degrees = np.zeros(len(sizes), dtype=int)
        for size in np.unique(sizes):
            # get the degree corresponding to the given (unique) size
            deg = AngularGrid._get_degree_and_size(degree=None, size=size, method=method)[0]
            # set value of degree to corresponding to the given size equal to deg
            degrees[np.where(sizes == size)] = deg
        return degrees

    @staticmethod
    def _get_degree_and_size(degree: int | None, size: int | None, method: str):
        """
        Map the given degree and/or size to the degree and size of a supported angular grid.

        Parameters
        ----------
        degree : int or None
            Maximum angular degree :math:`l` of spherical harmonics that the angular grid
            can integrate accurately. If the angular grid corresponding to the given angular
            degree is not supported, the next largest degree is used. Use None, if `size` is given.
        size : int or None
            Number of angular grid points. If the angular grid corresponding to the given size is
            not supported, the next largest size is used. If both degree and size are given,
            degree is used for constructing the grid. Use None, if `degree` is given. If both
            `degree` and `size` are given `degree` is used for constructing the grid.
        method: str
            Method for constructing the angular grid. Options are "lebedev" (for Lebedev-Laikov),
            "spherical" (for symmetric spherical t-design), "maxdet" (for maximum determinant
            grids), "ahrens_beylkin" (for Ahrens-Beylkin grids), and "icosahedral" (for nested
            icosahedral grids).

        Returns
        -------
        (int, int)
            Degree and size of a supported angular grid (equal to or larger than the
            given degree or size). If both `degree` and `size` are given `degree` is used for
            assigning the degree and size.

        """
        # assign the dictionary of degrees and number of points to use
        if method == "lebedev":
            dict_degrees, dict_npoints = LEBEDEV_DEGREES, LEBEDEV_NPOINTS
        elif method == "spherical":
            dict_degrees, dict_npoints = SPHERICAL_DEGREES, SPHERICAL_NPOINTS
        elif method == "maxdet":
            dict_degrees, dict_npoints = MAX_DET_DEGREES, MAX_DET_NPOINTS
        elif method == "ahrens_beylkin":
            dict_degrees, dict_npoints = AHRENS_BEYLKIN_DEGREES, AHRENS_BEYLKIN_NPOINTS
        elif method == "icosahedral":
            dict_degrees, dict_npoints = ICOSAHEDRAL_DEGREES, ICOSAHEDRAL_NPOINTS
        else:
            raise ValueError(
                f"Method {method} is not supported, choose "
                "'lebedev', 'spherical', 'maxdet', 'ahrens_beylkin' or 'icosahedral'"
            )

        # check whether degree and size are valid
        if not (degree is None or (isinstance(degree, int | np.integer) and degree >= 0)):
            raise ValueError(f"Argument degree should be a positive integer or None, got {degree}!")
        if not (size is None or (isinstance(size, int | np.integer) and size >= 0)):
            raise ValueError(f"Argument size should be a positive integer or None, got {size}!")

        if degree and size:
            warnings.warn(
                "Both degree and size arguments are given, so only degree is used!",
                RuntimeWarning,
                stacklevel=2,
            )

        if degree is not None:
            ang_degs = list(dict_degrees.keys())
            max_degree = max(ang_degs)
            if degree < 0 or degree > max_degree:
                raise ValueError(
                    f"Argument degree should be a positive integer <= {max_degree}, got {degree}"
                )
            # match the given degree to the existing angular degree or the next largest degree
            degree = degree if degree in dict_degrees else ang_degs[bisect_left(ang_degs, degree)]
            return degree, dict_degrees[degree]

        elif size is not None:
            ang_npts = list(dict_npoints.keys())
            max_size = max(ang_npts)
            if size < 0 or size > max_size:
                raise ValueError(
                    f"Argument size should be a positive integer <= {max_size}, got {size}"
                )
            # match the given size to the existing angular size or the next largest size
            size = size if size in dict_npoints else ang_npts[bisect_left(ang_npts, size)]
            return dict_npoints[size], size

        else:
            raise ValueError("Both degree and size cannot be None. Provide at least one of them!")

    @staticmethod
    def _load_precomputed_angular_grid(degree: int, size: int, method: str):
        """
        Load the .npz file containing the pre-computed angular grid points and weights.

        Parameters
        ----------
        degree : int
            Maximum angular degree :math:`l` of spherical harmonics that the angular grid
            can integrate accurately.
        size : int
            Number of angular grid points.
        method: str
            Method for constructing the angular grid. Options are "lebedev" (for Lebedev-Laikov),
            "spherical" (for symmetric spherical t-design), "maxdet" (for maximum determinant
            grids), "ahrens_beylkin" (for Ahrens-Beylkin grids), and "icosahedral" (for nested
            icosahedral grids).

        Returns
        -------
        (ndarray(N, 3), ndarray(N,))
            The three-dimensional Cartesian coordinates & weights of :math:`N` grid
            points on a unit sphere.

        """
        # assign the dictionary of degrees and number of points to use
        if method == "lebedev":
            dict_degrees, dict_npoints = LEBEDEV_DEGREES, LEBEDEV_NPOINTS
            file_path = "grid.data.lebedev"
        elif method == "spherical":
            dict_degrees, dict_npoints = SPHERICAL_DEGREES, SPHERICAL_NPOINTS
            file_path = "grid.data.spherical_design"
        elif method == "maxdet":
            dict_degrees, dict_npoints = MAX_DET_DEGREES, MAX_DET_NPOINTS
            file_path = "grid.data.maxdet"
        elif method == "ahrens_beylkin":
            dict_degrees, dict_npoints = AHRENS_BEYLKIN_DEGREES, AHRENS_BEYLKIN_NPOINTS
            file_path = "grid.data.ahrens_beylkin"
        elif method == "icosahedral":
            dict_degrees, dict_npoints = ICOSAHEDRAL_DEGREES, ICOSAHEDRAL_NPOINTS
            file_path = "grid.data.icosahedral"
        else:
            raise ValueError(
                f"Method {method} is not supported, choose "
                "'lebedev', 'spherical', 'maxdet', 'ahrens_beylkin' or 'icosahedral'"
            )

        # check whether degree and size are valid
        if not (degree is None or (isinstance(degree, int | np.integer) and degree >= 0)):
            raise ValueError(f"Argument degree should be a positive integer or None, got {degree}!")
        if not (size is None or (isinstance(size, int | np.integer) and size >= 0)):
            raise ValueError(f"Argument size should be a positive integer or None, got {size}!")

        # check whether degree & size are supported
        if degree not in dict_degrees:
            raise ValueError(f"Given degree={degree} is not supported, choose from {dict_degrees}")
        if size not in dict_npoints:
            raise ValueError(f"Given size={size} is not supported, choose from {dict_npoints}")

        # check whether the degree and size match
        if dict_degrees[degree] != size:
            raise ValueError(
                f"Degree {degree} does not match size {size} for {method} grid! "
                f"Expected {dict_degrees[degree]} size."
            )

        # load npz file corresponding to the given degree & size
        filename = f"{method}_{degree}_{size}.npz"
        data = np.load(files(file_path).joinpath(filename))
        if len(data["weights"]) == 1:
            return data["points"], np.ones(len(data["points"])) * data["weights"]
        return data["points"], data["weights"]
