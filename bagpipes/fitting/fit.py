from __future__ import print_function, division, absolute_import

import numpy as np
import os
import time
import warnings
import h5py
import contextlib

from copy import deepcopy

try:
    with open(os.devnull, "w") as f, contextlib.redirect_stdout(f):
        import pymultinest as pmn
    multinest_available = True
except (ImportError, RuntimeError, SystemExit):
    print("Bagpipes: PyMultiNest import failed, fitting will use the Nautilus" +
          " sampler instead.")
    multinest_available = False

try:
    from nautilus import Sampler
    nautilus_available = True
except (ImportError, RuntimeError, SystemExit):
    print("Bagpipes: Nautilus import failed, fitting with Nautilus will be " +
          "unavailable.")
    nautilus_available = False

# detect if run through mpiexec/mpirun
try:
    from mpi4py import MPI
    rank = MPI.COMM_WORLD.Get_rank()
    size = MPI.COMM_WORLD.Get_size()
    from mpi4py.futures import MPIPoolExecutor

except ImportError:
    rank = 0

from .. import config
from .. import version
from .. import utils
from .. import plotting

from .fitted_model import fitted_model
from .posterior import posterior


class fit(object):
    """
    Top-level class for fitting models to observational data.

    Interfaces with MultiNest or nautilus to sample from the posterior
    distribution of a fitted_model object. Performs loading and saving of
    results.

    Parameters
    ----------
    galaxy : bagpipes.galaxy
        A galaxy object containing the photomeric and/or spectroscopic
        data you wish to fit.

    fit_instructions : dict
        A dictionary containing instructions on the kind of model which
        should be fitted to the data.

    run : string - optional
        The subfolder into which outputs will be saved, useful e.g. for
        fitting more than one model configuration to the same data.

    time_calls : bool - optional
        Whether to print information on the average time taken for
        likelihood calls.

    n_posterior : int - optional
        How many equally weighted samples should be generated from the
        posterior once fitting is complete. Default is 500.
    """

    def __init__(self, galaxy, fit_instructions, run=".", time_calls=False,
                 n_posterior=500):

        self.run = run
        self.galaxy = galaxy
        self.fit_instructions = deepcopy(fit_instructions)
        self.n_posterior = n_posterior

        # Set up the directory structure for saving outputs.
        if rank == 0:
            utils.make_dirs(run=run)

        # The base name for output files.
        self.fname = utils.working_dir + "/pipes/posterior/" + run + "/" + self.galaxy.ID + "_"

        # A dictionary containing properties of the model to be saved.
        self.results = {}

        # a dictonary containing the relevent configurations used during this fit
        self.config = {
            "bagpipes_version":version.version,
            "max_redshift":str(config.max_redshift),
            "R_spec":str(config.R_spec),
            "R_phot":str(config.R_phot),
            "R_other":str(config.R_other),
            "solar_metallicity":str(config.solar_metallicity),
            "stellar_grid_name":config.stellar_grid_name,
            "neb_grid_name":config.neb_grid_name,
            "dust_grid_name":config.dust_grid_name,
            "igm_grid_name":config.igm_grid_name
        }

        # If a posterior file already exists load it.
        if os.path.exists(self.fname[:-1] + ".h5"):
            self.load()

        # Set up the model which is to be fitted to the data.
        self.fitted_model = fitted_model(galaxy, self.fit_instructions,
                                         time_calls=time_calls)

    def load(self):
        # load an existing posterior .h5 file
        file = h5py.File(self.fname[:-1] + ".h5", "r")

        self.posterior = posterior(self.galaxy, run=self.run,
                                    n_samples=self.n_posterior)

        # load fit instructions
        # Check if this is an old deepdish format file
        if 'DEEPDISH_IO_VERSION' in file.attrs:
            self.fit_instructions = utils.convert_deepdish_group(file['fit_instructions'])
        else:
            fit_info_str = file.attrs["fit_instructions"]
            fit_info_str = fit_info_str.replace("array", "np.array")
            fit_info_str = fit_info_str.replace("float", "np.float")
            fit_info_str = fit_info_str.replace("np.np.", "np.")
            self.fit_instructions = eval(fit_info_str)

        # load config
        if "config" not in file.attrs.keys():
            warnings.warn("Posterior file does not have a bagpipes configuration. " 
                            +  "Assuming current bagpipes configuration. " 
                            + "Grids used might differ to those in the fit.")
        else:
            config_str = file.attrs["config"]
            saved_config = eval(config_str)
            for key in self.config:
                if key not in saved_config.keys():
                    warnings.warn(f"Posterior file does not have config entry {key}. " 
                    + "Assuming current bagpipes configuration.")
                elif self.config[key] != saved_config[key]:
                    if key == "bagpipes_version":
                        warnings.warn(
                            f"This fit was performed in Bagpipes version {saved_config[key]}, "
                            + f"currently using Bagpipes version {self.config[key]}"
                            )
                    else:
                        warnings.warn(f"Loaded config for {key} is {saved_config[key]}, "
                        + f"mismatching with current bagpipes config {self.config[key]}.")
            self.config = saved_config

        # load results
        for k in file.keys():
            if k not in ['fit_instructions', 'config']:
                self.results[k] = np.array(file[k])
                if np.sum(self.results[k].shape) == 1:
                    self.results[k] = self.results[k][0]

        if rank == 0:
            print("\nResults loaded from " + self.fname[:-1] + ".h5\n")

    def fit(self, verbose=False, n_live=400, use_MPI=True,
            sampler="multinest", n_eff=0, discard_exploration=False,
            n_networks=4, pool=1):
        """ Fit the specified model to the input galaxy data.

        Parameters
        ----------

        verbose : bool - optional
            Set to True to get progress updates from the sampler.

        n_live : int - optional
            Number of live points: reducing speeds up the code but may
            lead to unreliable results.

        sampler : string - optional
            The sampler to use. Available options are "multinest" and
            "nautilus".

        n_eff : float - optional
            Target minimum effective sample size. Only used by nautilus.

        discard_exploration : bool - optional
            Whether to discard the exploration phase to get more accurate
            results. Only used by nautilus.

        n_networks : int - optional
            Number of neural networks. Only used by nautilus.

        pool : int - optional
            Pool size used for parallelization. Only used by nautilus.
            MultiNest is parallelized with MPI.

        """
        if "lnz" in list(self.results):
            if rank == 0:
                print("Fitting not performed as results have already been"
                      + " loaded from " + self.fname[:-1] + ".h5. To start"
                      + " over delete this file or change run.\n")

            return

        # Figure out which sampling algorithm to use
        sampler = sampler.lower()

        if (sampler == "multinest" and not multinest_available and
                nautilus_available):
            sampler = "nautilus"
            print("MultiNest not available. Switching to nautilus.")

        elif (sampler == "nautilus" and not nautilus_available and
                multinest_available):
            sampler = "multinest"
            print("Nautilus not available. Switching to MultiNest.")

        elif sampler not in ["multinest", "nautilus"]:
            raise ValueError("Sampler {} not supported.".format(sampler))

        elif not (multinest_available or nautilus_available):
            raise RuntimeError("No sampling algorithm could be loaded.")

        if rank == 0 or not use_MPI:
            print("\nBagpipes: fitting object " + self.galaxy.ID + "\n")

            start_time = time.time()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            os.environ["PYTHONWARNINGS"] = "ignore"

            if sampler == "multinest":
                pmn.run(self.fitted_model.lnlike,
                        self.fitted_model.prior.transform,
                        self.fitted_model.ndim, n_live_points=n_live,
                        importance_nested_sampling=False, verbose=verbose,
                        sampling_efficiency="model",
                        outputfiles_basename=self.fname, use_MPI=use_MPI)

            elif sampler == "nautilus":
                n_sampler = Sampler(self.fitted_model.prior.transform,
                                    self.fitted_model.lnlike, n_live=n_live,
                                    n_networks=n_networks, pool=pool,
                                    n_dim=self.fitted_model.ndim,
                                    filepath=self.fname + ".h5")

                n_sampler.run(verbose=verbose, n_eff=n_eff,
                              discard_exploration=discard_exploration)

            os.environ["PYTHONWARNINGS"] = ""

        if rank == 0 or not use_MPI:
            runtime = time.time() - start_time

            print("\nCompleted in " + str("%.1f" % runtime) + " seconds.\n")

            # Load MultiNest outputs and save basic quantities to file.
            if sampler == "multinest":
                samples2d = np.loadtxt(self.fname + "post_equal_weights.dat")
                lnz_line = open(self.fname + "stats.dat").readline().split()
                self.results["samples2d"] = samples2d[:, :-1]
                self.results["lnlike"] = samples2d[:, -1]
                self.results["lnz"] = float(lnz_line[-3])
                self.results["lnz_err"] = float(lnz_line[-1])

            elif sampler == "nautilus":
                samples2d = np.zeros((0, self.fitted_model.ndim))
                log_l = np.zeros(0)
                while len(samples2d) < self.n_posterior:
                    result = n_sampler.posterior(equal_weight=True)
                    samples2d = np.vstack((samples2d, result[0]))
                    log_l = np.concatenate((log_l, result[2]))
                self.results["samples2d"] = samples2d
                self.results["lnlike"] = log_l
                self.results["lnz"] = n_sampler.log_z
                self.results["lnz_err"] = 1.0 / np.sqrt(n_sampler.n_eff)

            self.results["median"] = np.median(samples2d, axis=0)
            self.results["conf_int"] = np.percentile(self.results["samples2d"],
                                                     (16, 84), axis=0)

            file = h5py.File(self.fname[:-1] + ".h5", "w")

            # This is necessary for converting large arrays to strings
            np.set_printoptions(threshold=10**7)
            file.attrs["fit_instructions"] = str(self.fit_instructions)
            file.attrs["config"] = str(self.config)
            np.set_printoptions(threshold=10**4)

            for k in self.results.keys():
                file.create_dataset(k, data=self.results[k], compression="gzip" if type(self.results[k]) is np.ndarray else None)

            self.results["fit_instructions"] = self.fit_instructions

            file.close()

            # remove temporary files, replace all spaces in fname with "\ "
            os.system("rm " + self.fname.replace(" ","\\ ") + "*")

            self._print_results()

            # Create a posterior object to hold the results of the fit.
            self.posterior = posterior(self.galaxy, run=self.run,
                                       n_samples=self.n_posterior)

    def _print_results(self):
        """ Print the 16th, 50th, 84th percentiles of the posterior. """

        print("{:<25}".format("Parameter")
              + "{:>31}".format("Posterior percentiles"))

        print("{:<25}".format(""),
              "{:>10}".format("16th"),
              "{:>10}".format("50th"),
              "{:>10}".format("84th"))

        print("-"*58)

        for i in range(self.fitted_model.ndim):
            print("{:<25}".format(self.fitted_model.params[i]),
                  "{:>10.3f}".format(self.results["conf_int"][0, i]),
                  "{:>10.3f}".format(self.results["median"][i]),
                  "{:>10.3f}".format(self.results["conf_int"][1, i]))

        print("\n")

    def plot_corner(self, show=False, save=True):
        return plotting.plot_corner(self, show=show, save=save)

    def plot_1d_posterior(self, show=False, save=True):
        return plotting.plot_1d_posterior(self, show=show, save=save)

    def plot_sfh_posterior(self, show=False, save=True, colorscheme="bw"):
        return plotting.plot_sfh_posterior(self, show=show, save=save,
                                           colorscheme=colorscheme)

    def plot_spectrum_posterior(self, show=False, save=True):
        return plotting.plot_spectrum_posterior(self, show=show, save=save)

    def plot_calibration(self, show=False, save=True):
        return plotting.plot_calibration(self, show=show, save=save)
