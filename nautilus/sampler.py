"""Module implementing the Nautilus sampler."""

try:
    import h5py
except ImportError:
    pass
import numpy as np

from functools import partial
from pathlib import Path
from scipy.special import logsumexp
from shutil import get_terminal_size
from threadpoolctl import threadpool_limits
from time import time
from warnings import warn

from .bounds import UnitCube, NautilusBound
from .pool import likelihood_worker, NautilusPool


class Sampler():
    """A dynamic sampler built upon the framework of importance nested sampling.

    Attributes
    ----------
    prior : function or nautilus.Prior
        Prior describing the mapping of the unit hypercube to physical
        parameters.
    likelihood : function
        Function returning the natural logarithm of the likelihood.
    n_dim : int
        Number of dimensions of the likelihood function.
    n_live : int
        Number of live points.
    n_update : int
        The maximum number of additions to the live set before a new bound is
        created.
    n_like_new_bound : int
        The maximum number of likelihood calls before a new bounds is created.
    enlarge_per_dim : float
        Along each dimension, outer ellipsoidal bounds are enlarged by this
        factor.
    n_points_min : int or None
        The minimum number of points each ellipsoid should have. Effectively,
        ellipsoids with less than twice that number will not be split further.
    split_threshold: float
        Threshold used for splitting the multi-ellipsoidal bound used for
        sampling. If the volume of the bound prior enlarging is larger than
        `split_threshold` times the target volume, the multi-ellipsiodal
        bound is split further, if possible.
    periodic : numpy.ndarray or None
        Indices of the parameters that are periodic.
    n_networks : int
        Number of networks used in the estimator.
    neural_network_kwargs : dict
        Keyword arguments passed to the constructor of
        `sklearn.neural_network.MLPRegressor`.
    n_batch : int
        Number of likelihood evaluations that are performed at each step.
    vectorized : bool
        If True, the likelihood function can receive multiple input sets at
        once.
    pass_dict : bool
        If True, the likelihood function expects model parameters as
        dictionaries.
    pool_l : object
        Pool used to parallelize likelihood calls.
    pool_s : object
        Pool used to parallelize sampler calculations.
    rng : np.random.Generator
        Random number generator of the sampler.
    n_like : int
        Total number of likelihood evaluations.
    explored : bool
        Whether the space has been explored and the shells have been
        constructed.
    bounds : list
        List of all the constructed bounds.
    points : list
        List of arrays where each array at position i lists the points
        belonging to the i-th bound/shell.
    log_l : list
        Log likelihood values of each point. Same ordering as `points`.
    blobs : list or None
        Blobs associated with each point, if avaiable. Same ordering as
        `points`.
    blobs_dtype : numpy.dtype or None
        Data type of the blobs.
    _discard_exploration : bool
        Whether to exclude points in the exploration phase.
    shell_n : numpy.ndarray
        Number of points for each bound/shell.
    shell_n_sample : numpy.ndarray
        Number of points sampled in each bound.
    shell_n_eff : numpy.ndarray
        Effective sample size for each bound/shell.
    shell_log_l_min : numpy.ndarray
        Minimum logarithm of the likelihood required for an update in each
        bound/shell.
    shell_log_l : numpy.ndarray
        Logarithm of the mean likelihood of points in each bound/shell.
    shell_log_v : numpy.ndarray
        Logarithm of the volume of each bound/shell.
    shell_n_sample_exp : numpy.ndarray
        Number of points sampled in each bound during the exploration phase.
    shell_end_exp : numpy.ndarray
        Index at which points are coming from the sampling phase instead of the
        exploration phase.
    points_t : numpy.ndarray
        Set of points that may be transferred to the latest bound if
        exploration stage isn't finished, yet.
    shell_t : numpy.ndarray
        Shell indices from which the transfer points came from.
    log_l_t : numpy.ndarray
        Likelihood values of the points that may be transferred.
    blobs_t : numpy.ndarray
        Blobs of the points that may be transferred.

    """

    def __init__(self, prior, likelihood, n_dim=None, n_live=2000,
                 n_update=None, enlarge_per_dim=1.1, n_points_min=None,
                 split_threshold=100, periodic=None, n_networks=4,
                 neural_network_kwargs=dict(), prior_args=[],
                 prior_kwargs=dict(), likelihood_args=[],
                 likelihood_kwargs=dict(), n_batch=None,
                 n_like_new_bound=None, vectorized=False, pass_dict=None,
                 pool=None, seed=None, blobs_dtype=None, filepath=None,
                 resume=True):
        r"""Initialize the sampler.

        Parameters
        ----------
        prior : function or nautilus.Prior
            Prior describing the mapping of the unit hypercube to the
            parameters.
        likelihood : function
            Function returning the natural logarithm of the likelihood.
        n_dim : int, optional
            Number of dimensions of the likelihood function. If not specified,
            it will be inferred from the `prior` argument. But this requires
            `prior` to be an instance of `nautilus.Prior`.
        n_live : int, optional
            Number of so-called live points. New bounds are constructed so that
            they encompass the live points. Default is 3000.
        n_update : None or int, optional
            The maximum number of additions to the live set before a new bound
            is created. If None, use `n_live`. Default is None.
        enlarge_per_dim : float, optional
            Along each dimension, outer ellipsoidal bounds are enlarged by this
            factor. Default is 1.1.
        n_points_min : int or None, optional
            The minimum number of points each ellipsoid should have.
            Effectively, ellipsoids with less than twice that number will not
            be split further. If None, uses `n_points_min = n_dim + 50`.
            Default is None.
        split_threshold: float, optional
            Threshold used for splitting the multi-ellipsoidal bound used for
            sampling. If the volume of the bound prior enlarging is larger than
            `split_threshold` times the target volume, the multi-ellipsiodal
            bound is split further, if possible. Default is 100.
        periodic : numpy.ndarray or None, optional
            Indices of the parameters that are periodic. Default is None.
        n_networks : int, optional
            Number of networks used in the estimator. Default is 4.
        neural_network_kwargs : dict, optional
            Non-default keyword arguments passed to the constructor of
            MLPRegressor.
        prior_args : list, optional
            List of extra positional arguments for `prior`. Only used if
            `prior` is a function.
        prior_kwargs : dict, optional
            Dictionary of extra keyword arguments for `prior`. Only used if
            `prior` is a function.
        likelihood_args : list, optional
            List of extra positional arguments for `likelihood`.
        likelihood_kwargs : dict, optional
            Dictionary of extra keyword arguments for `likelihood`.
        n_batch : int or None, optional
            Number of likelihood evaluations that are performed at each step.
            If likelihood evaluations are parallelized, should be multiple
            of the number of parallel processes. If None, will be the smallest
            multiple of the pool size used for likelihood calls that is at
            least 100. Default is None.
        n_like_new_bound : None or int, optional
            The maximum number of likelihood calls before a new bounds is
            created. If None, use 10 times `n_live`. Default is None.
        vectorized : bool, optional
            If True, the likelihood function can receive multiple input sets
            at once. For example, if the likelihood function receives arrays,
            it should be able to take an array with shape (n_points, n_dim)
            and return an array with shape (n_points). Similarly, if the
            likelihood function accepts dictionaries, it should be able to
            process dictionaries where each value is an array with shape
            (n_points). Default is False.
        pass_dict : bool or None, optional
            If True, the likelihood function expects model parameters as
            dictionaries. If False, it expects regular numpy arrays. Default is
            to set it to True if prior was a nautilus.Prior instance and False
            otherwise.
        pool : None, object, int or tuple, optional
            Pool used for parallelization of likelihood calls and sampler
            calculations. If None, no parallelization is performed. If an
            integer, the sampler will use a multiprocessing.Pool object with
            the specified number of processes. Finally, if specifying a tuple,
            the first one specifies the pool used for likelihood calls and the
            second one the pool for sampler calculations. Supported pools
            include instances of `multiprocessing.Pool` and
            `dask.distributed.client.Client`. Default is None.
        seed : None or int, optional
            Seed for random number generation used for reproducible results
            accross different runs. If None, results are not reproducible.
            Default is None.
        blobs_dtype : object or None, optional
            Object that can be converted to a data type object describing the
            blobs. If None, this will be inferred from the first blob. Default
            is None.
        filepath : string, pathlib.Path or None, optional
            Path to the file where results are saved. Must have a '.h5' or
            '.hdf5' extension. If None, no results are written. Default is
            None.
        resume : bool, optional
            If True, resume from previous run if `filepath` exists. If False,
            start from scratch and overwrite any previous file. Default is
            True.

        Raises
        ------
        ValueError
            If `prior` is a function and `n_dim` is not given or `pass_struct`
            is set to True. If the dimensionality of the problem is less than
            2.

        """
        if callable(prior):
            self.prior = partial(prior, *prior_args, **prior_kwargs)
        else:
            self.prior = prior
        self.likelihood = partial(
            likelihood, *likelihood_args, **likelihood_kwargs)

        if callable(prior):
            if n_dim is None:
                raise ValueError("When passing a function as the 'prior' " +
                                 "argument, 'n_dim' cannot be None.")
            self.n_dim = n_dim
            if pass_dict is None:
                pass_dict = False
        else:
            self.n_dim = prior.dimensionality()
            if pass_dict is None:
                pass_dict = True

        if self.n_dim <= 1:
            raise ValueError(
                'Cannot run Nautilus with less than 2 parameters.')

        self.n_live = n_live

        if n_update is None:
            n_update = n_live
        self.n_update = n_update

        if n_like_new_bound is None:
            n_like_new_bound = 10 * n_live
        self.n_like_new_bound = n_like_new_bound

        self.enlarge_per_dim = enlarge_per_dim

        if n_points_min is None:
            n_points_min = self.n_dim + 50
        self.n_points_min = n_points_min

        self.split_threshold = split_threshold
        self.periodic = periodic

        self.n_networks = n_networks

        self.neural_network_kwargs = neural_network_kwargs
        self.vectorized = vectorized
        self.pass_dict = pass_dict

        try:
            pool = list(pool)
        except TypeError:
            pool = [pool]

        for i in range(len(pool)):
            if pool[i] in [None, 1]:
                pool[i] = None
            elif i == 0 and isinstance(pool[i], int):
                pool[i] = NautilusPool(pool[i], likelihood=self.likelihood)
                self.likelihood = likelihood_worker
            else:
                pool[i] = NautilusPool(pool[i])

        self.pool_l = pool[0]
        self.pool_s = pool[-1]

        if n_batch is None:
            s = 1 if self.pool_l is None else self.pool_l.size
            n_batch = (100 // s + (100 % s != 0)) * s
        self.n_batch = n_batch

        self.rng = np.random.default_rng(seed)

        # The following variables carry the information about the run.
        self.n_like = 0
        self.explored = False
        self.bounds = []
        self.points = []
        self.log_l = []
        self.blobs = None
        self.blobs_dtype = blobs_dtype
        self._discard_exploration = False
        self.shell_n = np.zeros(0, dtype=int)
        self.shell_n_sample = np.zeros(0, dtype=int)
        self.shell_n_eff = np.zeros(0, dtype=float)
        self.shell_log_l_min = np.zeros(0, dtype=float)
        self.shell_log_l = np.zeros(0, dtype=float)
        self.shell_log_v = np.zeros(0, dtype=float)
        self.shell_n_sample_exp = np.zeros(0, dtype=int)
        self.shell_end_exp = np.zeros(0, dtype=int)
        self.points_t = np.zeros((0, self.n_dim))
        self.shell_t = np.zeros(0, dtype=int)
        self.log_l_t = np.zeros(0)
        self.blobs_t = None

        self.filepath = filepath
        if resume and filepath is not None and Path(filepath).exists():
            with h5py.File(filepath, 'r') as fstream:

                group = fstream['sampler']

                self.rng.bit_generator.state = dict(
                    bit_generator='PCG64',
                    state=dict(
                        state=int(group.attrs['rng_state']),
                        inc=int(group.attrs['rng_inc'])),
                    has_uint32=group.attrs['rng_has_uint32'],
                    uinteger=group.attrs['rng_uinteger'])

                for key in ['n_like', 'explored', '_discard_exploration',
                            'shell_n', 'shell_n_sample', 'shell_n_eff',
                            'shell_log_l_min', 'shell_log_l', 'shell_log_v',
                            'shell_n_sample_exp', 'shell_end_exp',
                            'n_update_iter', 'n_like_iter']:
                    setattr(self, key, group.attrs[key])

                for shell in range(len(self.shell_n)):
                    self.points.append(
                        np.array(group['points_{}'.format(shell)]))
                    self.log_l.append(
                        np.array(group['log_l_{}'.format(shell)]))
                    if 'blobs_{}'.format(shell) in group:
                        if shell == 0:
                            self.blobs = []
                        self.blobs.append(
                            np.array(group['blobs_{}'.format(shell)]))
                        if shell == 0:
                            self.blobs_dtype = self.blobs[-1].dtype

                for key in ['shell_t', 'points_t', 'log_l_t', 'blobs_t']:
                    if key in group:
                        setattr(self, key, np.array(group[key]))

                self.bounds = [
                    UnitCube.read(fstream['bound_0'], rng=self.rng), ]
                for i in range(1, len(self.shell_n)):
                    self.bounds.append(NautilusBound.read(
                        fstream['bound_{}'.format(i)], rng=self.rng))

    def run(self, f_live=0.01, n_shell=1, n_eff=10000, n_like_max=np.inf,
            discard_exploration=False, timeout=np.inf, verbose=False):
        """Run the sampler until convergence.

        Parameters
        ----------
        f_live : float, optional
            Maximum fraction of the evidence contained in the live set before
            building the initial shells terminates. Default is 0.01.
        n_shell : int, optional
            Minimum number of points in each shell. The algorithm will sample
            from the shells until this is reached. Default is 1.
        n_eff : float, optional
            Minimum effective sample size. The algorithm will sample from the
            shells until this is reached. Default is 10000.
        n_like_max : int, optional
            Maximum total (accross multiple runs) number of likelihood
            evaluations. Regardless of progress, the sampler will not start new
            likelihood computations if this value is reached. Note that this
            value includes likelihood calls from previous runs, if applicable.
            Default is infinity.
        discard_exploration : bool, optional
            Whether to discard points drawn in the exploration phase. This is
            required for a fully unbiased posterior and evidence estimate.
            Default is False.
        timeout : float, optional
            Timeout interval in seconds. The sampler will not start new
            likelihood computations if this limit is reached. Unlike for
            `n_like_max`, this maximum only refers to the current function
            call. Default is infinity.
        verbose : bool, optional
            If True, print information about sampler progress. Default is
            False.

        Returns
        -------
        success : bool
            Whether the run finished successfully without stopping prematurely.
            False if the run finished because the `n_like_max` or `timeout`
            limits were reached and True otherwise.

        """
        pass

    @property
    def discard_exploration(self):
        """Return whether the exploration phase is discarded.

        Returns
        -------
        discard_exploration : bool
            Whether the exploration phase is discarded.

        """
        pass

    @discard_exploration.setter
    def discard_exploration(self, discard_exploration):
        """Set whether exploration phase should be discarded.

        Parameters
        ----------
        discard_exploration : bool
            Whether the exploration phase is discarded.

        Raises
        ------
        ValueError
            If `discard_exploration` is not a bool.

        """
        pass

    def posterior(self, return_as_dict=None, equal_weight=False,
                  equal_weight_boost=1.0, return_blobs=False):
        """Return the posterior sample estimate.

        Parameters
        ----------
        return_as_dict : bool or None, optional
            If True, return `points` as a dictionary. If None, will default to
            False unless one uses custom prior that only returns dictionaries.
            Default is None.
        equal_weight : bool, optional
            If True, return an equal-weighted posterior. This is done by
            randomly sampling each point from the unequal-weighted posterior
            proportional to its weight. Note that this effectively downgrades
            the posterior. For high-precision estimates of the posterior,
            use the unequal-weighted posterior. Default is False.
        equal_weight_boost : float, optional
            For the equal-weighted posterior, each point is sampled n times,
            where n is drawn from a nearest-integer distribution with
            mean value w / max(w) * `equal_weight_boost`. Here, max(w) is the
            maximum weight across all points in the posterior. For
            `equal_weight_boost`=1, this means that each point is at most
            sampled once, i.e., the posterior estimate contains no
            duplicates. For `equal_weight_boost` > 1, duplicates are possible
            but the equal-weighted posterior is a better approximation to the
            unequal-weight posterior. Note that the number of points returned
            is, on average, proportional to `equal_weight_boost`. Default is
            1.0.
        return_blobs : bool, optional
            If True, return the blobs. Default is False.

        Returns
        -------
        points : numpy.ndarray or dict
            Points of the posterior.
        log_w : numpy.ndarray
            Weights of each point of the posterior.
        log_l : numpy.ndarray
            Logarithm of the likelihood at each point of the posterior.
        blobs : numpy.ndarray, optional
            Blobs for each point of the posterior. Only returned if
            `return_blobs` is True.

        Raises
        ------
        ValueError
            If `return_as_dict` or `return_blobs` are True but the sampler has
            not been run in a way that that's possible.

        """
        pass

    @property
    def n_eff(self):
        r"""Estimate the total effective sample size :math:`N_{\rm eff}`.

        Returns
        -------
        n_eff : float
            Estimate of the total effective sample size :math:`N_{\rm eff}`.

        """
        pass

    def effective_sample_size(self):
        r"""Estimate the total effective sample size :math:`N_{\rm eff}`.

        Returns
        -------
        n_eff : float
            Estimate of the total effective sample size :math:`N_{\rm eff}`.

        """
        pass

    @property
    def log_z(self):
        r"""Estimate the global evidence :math:`\log \mathcal{Z}`.

        Returns
        -------
        log_z : float or None
            Estimate of the global evidence :math:`\log \mathcal{Z}`.

        """
        pass

    def evidence(self):
        r"""Estimate the global evidence :math:`\log \mathcal{Z}`.

        Returns
        -------
        log_z : float
            Estimate of the global evidence :math:`\log \mathcal{Z}`.

        """
        pass

    @property
    def eta(self):
        r"""Estimate the asymptotic sampling efficiency :math:`\eta`.

        The asymptotic sampling efficiency is defined as
        :math:`\eta = \lim_{N_{\rm like} \to \infty} N_{\rm eff} / N_{\rm like}`.
        This is set after the exploration phase. However, the estimate will be
        updated based on what is found in the sampling phase.

        Returns
        -------
        eta : float
            Estimate of the asymptotic sampling efficiency.

        """
        pass

    def asymptotic_sampling_efficiency(self):
        r"""Estimate the asymptotic sampling efficiency :math:`\eta`.

        The asymptotic sampling efficiency is defined as
        :math:`\eta = \lim_{N_{\rm like} \to \infty} N_{\rm eff} / N_{\rm like}`.
        This is set after the exploration phase. However, the estimate will be
        updated based on what is found in the sampling phase.

        Returns
        -------
        eta : float
            Estimate of the asymptotic sampling efficiency.

        """
        pass

    def sample_shell(self, index, shell_t=None):
        """Sample a batch of points uniformly from a shell.

        The shell at index :math:`i` is defined as the volume enclosed by the
        bound of index :math:`i` and enclosed by not other bound of index
        :math:`k` with :math:`k > i`.

        Parameters
        ----------
        index : int
            Index of the shell.
        shell_t : np.ndarray or None, optional
            If not None, an array of shell associations of possible transfer
            points.

        Returns
        -------
        points : numpy.ndarray
            Array of shape (n_shell, n_dim) containing points sampled uniformly
            from the shell.
        n_bound : int
            Number of points drawn within the bound at index :math:`i`. Will
            be different from `n_shell` if there are bounds with index
            :math:`k` with :math:`k > i`.
        idx_t : np.ndarray, optional
            Indeces of the transfer candidates that should be transferred. Only
            returned if `shell_t` is not None.

        """
        pass

    def evaluate_likelihood(self, points):
        """Evaluate the likelihood for a given set of points.

        Parameters
        ----------
        points : numpy.ndarray
            Points at which to evaluate the likelihood.

        Returns
        -------
        log_l : numpy.ndarray
            Natural log of the likelihood of each point.
        blobs : list, dict or None
            Blobs associated with the points, if any.

        Raises
        ------
        ValueError
            If `self.blobs_dtype` is not None but the likelihood function does
            not return blobs.

        """
        pass

    def update_shell_info(self, index):
        """Update the shell information for calculation of summary statistics.

        Parameters
        ----------
        index: int
            Index of the shell.

        """
        pass

    def print_status(self, status='', header=False, end='\n'):
        """Print current summary statistics.

        Parameters
        ----------
        status: string, optional
            Status of the sampler to be printed. Default is ''.
        header : bool, optional
            If True, print a static header. Default is False.
        end : str, optional
            String printed at the end. Default is newline.

        """
        pass

    def add_bound(self, verbose=False):
        """Try building a new bound from existing points.

        If the new bound would be larger than the previous bound, reject the
        new bound.

        Parameters
        ----------
        verbose : bool, optional
            If True, print additional information. Default is False.

        Returns
        -------
        success : boolean
            Whether a new bound has been added.

        """
        pass

    def add_samples(self, shell, verbose=False):
        """Add samples to a shell.

        The number of new points added is always equal to the batch size.

        Parameters
        ----------
        shell : int
            The index of the shell for which to add points.
        verbose : bool, optional
            If True, print additional information. Default is False.

        Returns
        -------
        n_update : int
            Number of new samples with likelihood equal or higher than the
            likelihood threshold of the bound.

        """
        pass

    @property
    def f_live(self):
        """Estimate the fraction of the evidence contained in the live set.

        This estimate can be used as a stopping criterion.

        Returns
        -------
        f_live : float
            Estimate of the fraction of the evidence in the live set.

        """
        pass

    @property
    def log_v_live(self):
        """Estimate the volume that is currently contained in the live set.

        Returns
        -------
        log_v_live : float
            Estimate of the volume in the live set.

        """
        pass

    def shell_association(self, points, n_max=None):
        """Determine the shells each point belongs to.

        Parameters
        ----------
        points : numpy.ndarray
            points for which to determine shell association.
        n_max : int, optional
            The maximum number of shells to consider. Effectively, this
            determines the shell association at step `n_max` in the exploration
            phase. Default is to consider all shells.

        Returns
        -------
        shell: int
            Shell association for each point.

        """
        pass

    def shell_bound_occupation(self, fractional=True):
        """Determine how many points of each shell are also part of each bound.

        Parameters
        ----------
        fractional : bool, optional
            Whether to return the absolute or fractional dependence. Default
            is True.

        Returns
        -------
        m : numpy.ndarray
            Two-dimensional array with occupation numbers. The element at index
            :math:`(i, j)` corresponds to the occupation of points in shell
            shell :math:`i` that also belong to bound :math:`j`. If
            `fractional` is True, this is the fraction of all points in shell
            :math:`i` and otherwise it is the absolute number.

        """
        pass

    def write(self, filepath, overwrite=False):
        """Write the sampler to disk.

        Parameters
        ----------
        filepath : string or pathlib.Path
            Path to the file. Must have a '.h5' or '.hdf5' extension.
        overwrite : bool, optional
            Whether to overwrite an existing file. Default is False.

        Raises
        ------
        ValueError
            If file extension is not '.h5' or '.hdf5'.
        RuntimeError
            If file exists and `overwrite` is False.

        """
        pass

    def write_shell_update(self, filepath, shell):
        """Update the sampler data for a single shell.

        Parameters
        ----------
        filepath : string or pathlib.Path
            Path to the file. Must have a '.h5' or '.hdf5' extension.
        shell : int
            Shell index for which to write the upate.

        """
        pass
