"""Module implementing periodic boundary conditions."""

import numpy as np


class PhaseShift():
    r"""A simple phase shift to center points inside the unit cube.

    This class analyses points in each periodic dimenions and shifts them
    such that the largest gap between points extends over the boundary.

    Attributes
    ----------
    periodic : numpy.ndarray
        Indices of the parameters that are periodic.
    centers : numpy.ndarray
        The new centers along each periodic dimension.

    """

    @classmethod
    def compute(cls, points, periodic):
        """Compute the phase shift.

        Parameters
        ----------
        points : numpy.ndarray with shape (n_points, n_dim)
            A 2-D array where each row represents a point.
        periodic : numpy.ndarray or None
            Indices of the parameters that are periodic.

        Returns
        -------
        bound : PhaseShift
            The bound.

        """
        pass

    def transform(self, points, inverse=False):
        """Apply the phase shift.

        Parameters
        ----------
        points : numpy.ndarray
            A 1-D or 2-D array containing single point or a collection of
            points. If more than one-dimensional, each row represents a point.
        inverse : bool, optional
            If False, to apply the phase shift. If True, reverse it. Default
            is False.

        Returns
        -------
        points_t : numpy.ndarray
            Transformed points.

        """
        pass

    def write(self, group):
        """Write the bound to an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group to write to.

        """
        pass

    @classmethod
    def read(cls, group, rng=None):
        """Read the bound from an HDF5 group.

        Parameters
        ----------
        group : h5py.Group
            HDF5 group to write to.
        rng : None or numpy.random.Generator, optional
            Determines random number generation. Default is None.

        Returns
        -------
        bound : PhaseShift
            The bound.

        """
        pass
