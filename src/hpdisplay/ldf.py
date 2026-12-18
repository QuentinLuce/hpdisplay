from __future__ import annotations

import logging
import numpy as np
from dataclasses import dataclass, replace
from enum import Enum
from typing import Callable

import hpdisplay.event as evt
import hpdisplay.geometry as geom
import hpdisplay.calibration as calib
import hpdisplay.minuit as mnt
import hpdisplay.custom_logger as cstmlog
from hpdisplay.constants import DEG_TO_RAD
from hpdisplay.station import StationError, read_station_file
from hpdisplay.event_reader import process_one_event


class Verbosity(Enum):
    """Level of verbosity for the display of messages."""

    #: Debug level (from :mod:`logging`).
    DEBUG = logging.DEBUG  # 10
    #: Scan level (from :class:`~hpdisplay.custom_logger.CustomLogger`).
    SCAN = cstmlog.CustomLogger.SCAN  # 15
    #: Process level (from :class:`~hpdisplay.custom_logger.CustomLogger`).
    PROCESS = cstmlog.CustomLogger.PROCESS  # 16
    #: Info level (from :mod:`logging`). Use as default level.
    DEFAULT = logging.INFO  # 20

    @property
    def display_name(self):
        """Get the name of the level of verbosity selected.

        Returns
        -------
        str
        """
        match self:
            case self.DEBUG:
                return "Debug level"
            case self.SCAN:
                return "Scan level"
            case self.PROCESS:
                return "Main steps level"
            case self.DEFAULT:
                return "Default level"

    @classmethod
    def from_name(cls, name: str) -> int:
        """Get the value of the level of verbosity from a name.

        Raise a :exc:`ValueError` if the name does not match any level,

        Parameters
        ----------
        name
            Name of the level of verbosity.

        Returns
        -------
        int
        """
        for level in cls:
            if level.display_name == name:
                return level.value

        raise ValueError(f"Unknown verbosity level: {name}")

    @classmethod
    def from_value(cls, value: int) -> str:
        """Get the name of the level of verbosity from a value.

        Raise a :exc:`ValueError` if the value does not match any level,

        Parameters
        ----------
        value
            Value of the level of verbosity.

        Returns
        -------
        str
        """
        for level in cls:
            if level.value == value:
                return level.display_name

        raise ValueError(f"Unknown verbosity level: {level}")


# Definition of the logger for redirection to Tk widget.
LOGGER = cstmlog.LoggerFactory.get("ldf", Verbosity.DEFAULT.value)


class FitPlane(Enum):
    """Plane coordinates options.

    Define whether the coordinates of the core of the shower are computed
    on the shower plane or on the ground plane.
    """

    #: Ground plane.
    GROUND = "ground plane"
    #: Shower plane.
    SHOWER = "shower plane"


class Normalization(Enum):
    r"""Normalization of the LDF options."""

    #: Shower size at 600 m, in particles per square meter.
    RHO600 = "\u03c1(600)"
    #: Normalization constant, in arbitrary units.
    K = "k"


@dataclass(frozen=True)
class LDFOptions:
    r"""Options to build the LDF model to fit and configure the minization."""

    #: Density threshold beyond which stations participate in the fit.
    #: Default is ``0.3``:math:`\mathrm{m}^{-2}`.
    density_threshold: float = 0.3
    #: Normalization of the LDF, :math:`\rho(600)` or :math:`k` (see
    #: :class:`Normalization`). Default is :attr:`Normalization.RHO600`.
    normalization_to_fit: Normalization = Normalization.RHO600
    #: Whether or not scanning over different positions of the shower core
    #: as initial values. Default is ``False``.
    change_core: bool = False
    #: Plane coordinates options (see :class:`FitPlane`).
    #: Default is :attr:`FitPlane.GROUND`.
    fit_plane: FitPlane = FitPlane.GROUND
    #: Minimizer algorithm (see :class:`~hpdisplay.minuit.MyMinuit`).
    #: Default is ``migrad``.
    minimizer: str = "migrad"
    #: Whether or not modifying the function of the lateral profile to better
    #: accomodate the large distances [Coy1997]_.
    use_large_distance: bool = False
    #: Level of verbosity (see :class:`Verbosity`).
    #: Default is :attr:`Verbosity.DEFAULT.value`.
    verbosity: int = Verbosity.DEFAULT.value

    def print_options(self) -> None:
        """Print the options for the fit of the LDF."""
        LOGGER.info(
            "[LDF] - Options for the LDF reconstruction:\n"
            f"{'Density threshold:':30} {self.density_threshold} "
            f"m\u207b\u00b2\n"
            f"{'Fit of:':30} {self.normalization_to_fit.value}\n"
            f"{'Fit in:':30} {self.fit_plane.value}\n"
            f"{'Change core starting point in the fit:':30} "
            f"{self.change_core}\n"
            f"{'Use large distance LDF shape:':30} {self.use_large_distance}\n"
            f"{'Minimizer:':30} {self.minimizer}\n"
        )


@dataclass(slots=True)
class LDFData:
    """Relevant data from the selected stations to the LDF fit.

    Optimization of the performances by vectorizing the procedure using these
    numpy arrays.
    """

    #: Coordinates of the stations.
    coordinates: np.ndarray
    #: Densities of the stations.
    densities: np.ndarray
    #: Weights apply to the station data in the :math:`\chi^2` function,
    #: and computed as: :math:`1 / (\sqrt{2} \sigma_\rho)^2`, where
    #: :math:`\sigma_\rho` is :attr:`~hpdisplay.station.Station.density_error`.
    weights: np.ndarray
    #: Rotation matrix for projection into the shower plane.
    rotation_matrix: np.ndarray

    def get_shower_plane_positions(
        self,
        core: np.ndarray
    ) -> np.ndarray:
        """Compute the projection of the stations into the plane.

        The plane is supported by the rotation matrix defined by the arrival
        direction of the event.

        Parameters
        ----------
        core
            Ground coordinates of the core if :attr:`FitPlane.GROUND`, or
            ground coordinates of A1 (reference) if :attr:`FitPlane.SHOWER`.

        Returns
        -------
        numpy.ndarray
            Shower plane coordinates of the stations.
        """
        return geom.get_shower_plane_coordinates(
            self.coordinates, core, self.rotation_matrix
        )


class LDFModel:
    r"""Builder of the model to be minimized during the LDF fit procedure.

    - Define the parameters of the fit: position of the shower core, slope of
      the LDF, shower size and normalization constant.
    - Check the multiplicity of the event,
    - Build the dictionary of parameters,
    - Estimate the initial value of the fit parameters,
    - Define the shape of the LDF.

    Parameters
    ----------
    event : ~hpdisplay.event.Event
        Event to be analyzed.
    density_threshold : float
        Density threshold beyond which stations participate in the fit.
        Default is ``0.3``:math:`\mathrm{m}^{-2}`.
    use_large_distance : bool
        Whether or not modifying the LDF at large distances.
        Default is ``False``.

    Attributes
    ----------
    reference_distance : float
        Distance at which the shower size is computed, fixed at ``600`` m.
    reference_position : numpy.ndarray(3,)
        Reference position of the Haverah Park array is the position
        of station 'A1', [0.1, 0.1, 0.1], in meters.
    density_threshold : float
        Density threshold beyond which stations participate in the fit.
    use_large_distance : bool
        Whether or not modifying the LDF at large distances.
    xcore : ~hpdisplay.minuit.FitParameter
        x coordinate of the shower core, in meters.
    ycore : ~hpdisplay.minuit.FitParameter
        y coordinate of the shower core, in meters.
    zcore : ~hpdisplay.minuit.FitParameter
        z coordinate (altitude) of the shower core, in meters.
    eta : ~hpdisplay.minuit.FitParameter
        Slope of the LDF.
    rho600 : ~hpdisplay.minuit.FitParameter
        Shower size of the lateral profile, in particles per sqaure meter.
    k : ~hpdisplay.minuit.FitParameter
        Normalization constant of the LDF, in arbitrary unit.
    """

    def __init__(
        self,
        event: Event,
        density_threshold: float = 0.3,
        use_large_distance: bool = False
    ):
        self.reference_distance = 600.
        self.reference_position = np.array([0.1, 0.1, 0.1])  # A1
        self.density_threshold = density_threshold
        self.use_large_distance = use_large_distance

        eta = self.get_slope(event.theta, -1)
        rho600 = self.get_normalization(
            event, eta, self.density_threshold, self.normalized_shape
        )
        k = self.get_normalization(
            event, eta, self.density_threshold, self.shape
        )

        # Parameters of the fit.
        self.xcore = mnt.FitParameter(
            "xcore", event.xcore, -3000., 3000., 0.0, False
        )
        self.ycore = mnt.FitParameter(
            "ycore", event.ycore, -3000., 3000., 0.0, False
        )
        self.zcore = mnt.FitParameter(
            "zcore", event.zcore, -2000., 2000., 0.0, False
        )
        self.eta = mnt.FitParameter("eta", eta, 0, 10., 0.0, False)
        self.rho600 = mnt.FitParameter(
            "rho600", rho600, 0, np.inf, 0.0, False
        )
        self.k = mnt.FitParameter("k", k, 0, np.inf, 0.0, False)

    def check_multiplicity(self, multiplicity: float) -> tuple[bool, bool]:
        """Define the status of the altitude and slope parameters.

        Check if the alitutde and slope of the LDF can be free in the
        minization procedure (arbitrary conditions to be improved).
        The condition to let a parameter free is:
        - for eta, a multiplicity > ``6`` stations
        - for the altitude, a multiplicity > ``4`` stations

        Parameters
        ----------
        multiplicity
            Number of active stations selected for the minimization.

        Returns
        -------
        tuple[bool, bool]
            :attr:`eta.is_fixed <hpdisplay.minuit.FitParameter.is_fixed>`,
            :attr:`zcore.is_fixed <hpdisplay.minuit.FitParameter.is_fixed>`
        """
        if multiplicity < 6:
            self.eta = self.eta.with_fixed(True)
            LOGGER.info("[LDF] - Multiplicity too low to fit \u03b7!")
        if multiplicity < 4:
            self.zcore = self.zcore.with_fixed(True)
            LOGGER.info("[LDF] - Multiplicity too low to fit zcore!")

        return self.eta.is_fixed, self.zcore.is_fixed

    def get_parameters_dictionary(
        self,
        normalization_to_fit: Normalization
    ) -> dict[str, mnt.FitParameter]:
        """Build the dictionary of the parameters of the fit.

        Parameters
        ----------
        normalization_to_fit
            Normalization option of the fit.

        Returns
        -------
        dict[str, :class:`~hpdisplay.minuit.FitParameter`]
            Dictionary of the fit parameters.
        """
        if normalization_to_fit is Normalization.RHO600:
            norm = self.rho600
        else:
            norm = self.k

        return {
            "normalization": norm,
            "xcore": self.xcore,
            "ycore": self.ycore,
            "zcore": self.zcore,
            "eta": self.eta,
        }

    def set_options(
        self,
        density_threshold: float,
        use_large_distance: bool
    ) -> None:
        r"""Set the options density threshold and use of large distances.

        Allow for a modification of the initial setting of the option
        :attr:`density_threshold` and :attr:`use_large_distance`.

        Parameters
        ----------
        density_threshold
            Minimum density required to include the station in the estimation,
            in m\ :sup:`-2`.
        use_large_distance
            Whether or not modifying the LDF at large distances.
        """
        self.density_threshold = density_threshold
        self.use_large_distance = use_large_distance

    # Annotation of callable: Callable[[list of arg.'s types], return's type]
    def estimate_normalization(
        self,
        event: Event,
        eta: float,
        density_threshold: float,
        shape: Callable[[float, float], float]
    ) -> float | None:
        r"""Compute an estimation of the normalization of the LDF.

        The normalization is estimated by performing a weighted least-squares
        fit of the measured station densities, fixing the slope and shape of
        the LDF.

        Only stations satisfying the following conditions are considered:

        - The error code is :attr:`~hpdisplay.station.Station.NO_ERROR`,
        - The measured density is greater than or equal to
          :attr:`density_threshold`,
        - The density uncertainty is not ``0.0``.

        Then, the normalization is estimated as:

        .. math::

            k\,\mathrm{or}\,\rho(600) = \frac{
                \sum_i \rho_i f(\eta, r_i) / \sigma_i^2
            }{
                \sum_if(\eta, r_i)^2 / \sigma_i^2
            },

        where :math:`\rho_i`, :math:`\sigma_i` are respectively the density
        and its uncertainties at station :math:`i`, :math:`r_i` is the
        distance from the shower axis, and :math:`f(\eta, r_i)` is the shape
        of the LDF evaluated at that distance.

        Parameters
        ----------
        event
            Event to be analyzed.
        eta
            Slope of the LDF.
        density_threshold
            Minimum density required to include the station in the estimation,
            in m\ :sup:`-2`.
        shape
            Function describing the shape of the LDF, using ``eta`` and
            :attr:`~hpdisplay.station.Station.distance`.

        Returns
        -------
        float or None
            Estimated normalization or ``None`` if no station contributes to
            the estimation.
        """
        numerator = 0.0
        denominator = 0.0
        for station in event.stations:
            if station.error_code is not StationError.NO_ERROR:
                continue
            if station.density < density_threshold:
                continue
            if station.density_error > 0:
                f = shape(eta, station.distance)
                w = 1.0 / station.density_error**2
                numerator += station.density * f * w
                denominator += f**2 * w
            else:
                continue

        if denominator == 0:
            return None

        return np.round(numerator / denominator, 2)

    def get_normalization(
        self,
        event: Event,
        eta: float,
        density_threshold: float,
        shape: Callable[[float, float], float]
    ) -> float:
        r"""Get the estimated value of the normalization.

        If :func:`estimate_normalization` returns ``None`` because no stations
        are satisfying the selection criteria, the density threshold is set to
        ``0.0`` m\ :sup:`-2` and the estimation is performed again.
        If it is still returning ``None``, the normalization is set to ``1.0``
        m\ :sup:`-2`.

        Parameters
        ----------
        event
            Event to be analyzed.
        eta
            Slope of the LDF
        density_threshold
            Minimum density required to include the station in the estimation,
            in m\ :sup:`-2`.
        shape
            Function describing the shape of the LDF, using ``eta`` and
            :attr:`~hpdisplay.station.Station.distance`.

        Returns
        -------
        float
            Constant normalization :math:`k`, or shower size :math:`\rho(600)`.
        """
        normalization = self.estimate_normalization(
            event, eta, density_threshold, shape
        )
        if normalization is None:
            LOGGER.info(
                f"[LDF] - No stations found above threshold = "
                f"{density_threshold} m\u207b\u00b2 "
                f"-> threshold condition removed!"
            )
            self.density_threshold = 0
            normalization = self.estimate_normalization(
                event, eta, self.density_threshold, shape
            )

            if normalization is None:
                LOGGER.info(
                    f"[LDF] - Error while estimating the normalization: "
                    f"normalization set to 1.0!"
                )
                normalization = 1.0

        return normalization

    def get_normalization_from_shower_size(
        self,
        eta: float,
        rho600: float
    ) -> float:
        r"""Convert the shower size into the constant normalization.

        The constant normalization :math:`k` is computed as:

        .. math::
            k = \rho(600) / f(\eta, 600),

        where :math:`f(\eta, 600)` is the value of the LDF evaluated at a
        the reference distance of 600 m.

        Notes
        -----
        The reference distance can be changed, modifying
        :attr:`reference_distance`.

        Parameters
        ----------
        eta
            Slope of the LDF.
        rho600
            Shower size in particles per square meter.

        Returns
        -------
        float
            Constant normalization :math:`k`.
        """
        return rho600 / self.shape(eta, self.reference_distance)

    def get_slope(self, theta: float, energy: float = -1) -> float:
        r"""Compute the slope of the LDF as in [Coy1997]_.

        If the energy of the shower is not provided, the slope is computed as:

        .. math::
            \begin{aligned}
                \eta &= 2.20 - 1.29\,(\sec\theta -1) + 0.165\,\lg\left(
                    \frac{E}{0.1\,\mathrm{EeV}}
                \right), &\mathrm{if }\,E > -1,\\
                \eta &= 3.78 - 1.44\sec\theta, &\mathrm{otherwise},
            \end{aligned}

        where :math:`\theta` is the zenith angle of the shower, and :math:`E`
        is the energy of the cosmic ray.

        Parameters
        ----------
        theta
            Zenith angle of the shower, in degrees.
        energy
            Energy of the event, in EeV. Default is ``-1.0`` EeV.

        Returns
        -------
        float
            Slope of the LDF, :math:`\eta` if strictly positive,
            ``0.0`` otherwise.
        """
        theta_rad = theta * DEG_TO_RAD
        if energy > -1:
            eta = 2.20 - 1.29 * (1. / np.cos(theta_rad) - 1) \
                + 0.165 * np.log10(energy / 1e17)
        else:
            eta = 3.78 - 1.44 / np.cos(theta_rad)

        return eta if eta > 0 else 0

    def shape(
        self, eta: float, distance: float | np.ndarray
    ) -> float | np.ndarray:
        r"""Shape function describing the LDF [Coy1997]_.

        The Haverah Park experiment adopted the following function
        to parametrize the lateral profile of the shower:

        .. math::
            \begin{aligned}
                f(\eta, r) &= \left(
                    \frac{1}{800}
                \right)^\beta r^{-(\eta + r/r_0) + \beta},
                &\mathrm{if\,use\_large\_distance}, \\
                f(\eta, r) &= r^{-(\eta + r/r_0)}, &\mathrm{otherwise},
            \end{aligned}

        where :math:`\eta` is the slope of the LDF, :math:`r` is the distance,
        in meters, at which the LDF is evaluated, :math:`r_0 = 4000` m and
        :math:`\beta = 1.03`.

        Parameters
        ----------
        eta
            Slope of the LDF.
        distance
            Distance(s) at which the value of the LDF is evaluated.

        Returns
        -------
        float or numpy.ndarray
            Value(s) of the shape of the LDF.
        """
        distance = np.asarray(distance, dtype=float)

        exponent = eta + distance / 4000.
        beta = 1.03
        current_ldf = distance**(-exponent)
        large_ldf = 800**(-beta) * distance**(-exponent + beta)

        result = np.where(
            self.use_large_distance and distance > 800,
            large_ldf, current_ldf
        )

        return result.item() if result.ndim == 0 else result

    def normalized_shape(
        self, eta: float, distance: float | np.ndarray
    ) -> float | np.ndarray:
        r"""Compute the value of the LDF, normalized at the reference distance.

        It returns:

        .. math::
            g(\eta, r) = f(\eta, r) / f(\eta, 600),

        where :math:`f(\eta, r)` and :math:`f(\eta, 600)` are respectively the
        LDF evaluated at a distance :math:`r` and ``600`` m.

        Parameters
        ----------
        eta
            Slope of the LDF.
        distance
            Distance(s) at which the value of the LDF is evaluated.

        Returns
        -------
        float or numpy.ndarray
            Value(s) of the shape of the LDF normalized at the reference
            distance.
        """
        shape_at_r = self.shape(eta, distance)
        shape_at_reference = self.shape(eta, self.reference_distance)
        return shape_at_r / shape_at_reference


class LDFFitter:
    """Fitter of the LDF.

    Centralize and manage the options and model of the LDF. Initiate
    :class:`LDFData`, define the function to be minimized by minuit
    algorithm and perform the minimization before displaying the results.

    Parameters
    ----------
    event : ~hpdisplay.event.Event
        Event to be analyzed.
    options
        Options to build the model to fit and configure the minization.
    model
        Builder of the model to be minimized during the fit procedure.

    Attributes
    ----------
    event : :class:`~hpdisplay.event.Event`
        Event to be analyzed.
    ldf_options : LDFOptions
        Options to build the model to fit and configure the minization.
    ldf_model : LDFModel
        Builder of the model to be minimized during the fit procedure.
    ldf_data : LDFData
        Relevant data of the stations for the fit.
    is_first_line : bool
        Flag of the first line for the display of the results in the
        scan of the slope.
    minuit : minuit.MyMinuit
        Custom Minuit object used for the minimization.
    results : list[FitParameter]
        List of the parameters of the fit: xcore, ycore, zcore, slope and
        normalization of the LDF. Default is ``None``.
    fit_tolerance : float
        Tolerance of the fit. Default is ``0.001``.
    absolute_altitude_limit : float
        Upper limit of the absolute altitude of the core of the shower.
        As a reminder, the lowest altitude of the stations is -76.2 m
        (station C1) and the highest altitude is 23.2 m (station K).
        Fixed at ``75`` m.
    scan_eta_step : float
        Size of the step for the scan in the slope of the LDF. Fixed at
        ``0.1``.
    scan_eta_min : float
        Lower limit of the scan in the slope of the LDF. Fixed at ``0.1``.
    scan_eta_max : float
        Upper limit of the scan in the slope of the LDF. Fixed at ``4.0``.
    scan_core_step : float
        Size of the step for the scan in the position of the core. Fixed at
        ``1000`` m.
    scan_core_min : float
        Lower limit of the scan in position of the core. Fixed at ``-2000`` m.
    scan_core_max : float
        Lower limit of the scan in position of the core. Fixed at ``2000`` m.
    multiplicity : int
        Number of selected stations participating in the fit.
    """

    def __init__(
        self,
        event: Event,
        options: LDFOptions,
        model: LDFModel
    ) -> None:

        self.event = event
        self.ldf_options = options
        self.ldf_model = model
        self.ldf_model.set_options(
            self.ldf_options.density_threshold,
            self.ldf_options.use_large_distance
        )
        self.is_first_line = True

        # Update parameters
        # center_of_gravity = event.get_center_of_gravity()
        # self.ldf_model.xcore = replace(
        #     self.ldf_model.xcore, value=center_of_gravity[0]
        # )
        # self.ldf_model.ycore = replace(
        #     self.ldf_model.ycore, value=center_of_gravity[1]
        # )
        # self.ldf_model.zcore = replace(
        #     self.ldf_model.zcore, value=center_of_gravity[2]
        # )

        # Store stations in arrays
        self.initiate_ldf_data()

        # Create Minuit
        self.minuit = mnt.MyMinuit(
            self.chi2_function,
            self.ldf_model.get_parameters_dictionary(
                self.ldf_options.normalization_to_fit
            )
        )

        self.results = None

        # Other parameters for the fit.
        self.fit_tolerance = 1e-3
        self.absolute_altitude_limit = 75
        self.scan_eta_step = 0.1
        self.scan_eta_min = 0.1
        self.scan_eta_max = 4
        self.scan_core_step = 1000
        self.scan_core_min = -2000
        self.scan_core_max = 2000

    @property
    def get_normalization_parameter(self) -> Normalization:
        r"""Return the normalization parameter to consider in the fit.

        Returns
        -------
        Normalization
            Shower size, :math:`\rho(600)` if the normalization option is
            :attr:`Normalization.RHO600`, constant normalization :math:`k`
            otherwise.
        """
        if self.ldf_options.normalization_to_fit is Normalization.RHO600:
            return self.ldf_model.rho600

        return self.ldf_model.k

    def initiate_ldf_data(self) -> None:
        """Build the station data used during the minimization.

        Gather the coordinates, densities, density uncertainties of the
        stations with:

        - Error flag is :attr:`~StationError.NO_ERROR`,
        - Measured density greater than or equal to the density threshold.

        Compute the rotation matrix, initiate :class:`LDFData` and compute
        the multiplicity of the event.
        """
        coordinates = []
        densities = []
        errors = []

        for station in self.event.stations:
            if (station.error_code is StationError.NO_ERROR) and (
                station.density >= self.ldf_options.density_threshold
            ):
                coordinates.append(np.array([station.x, station.y, station.z]))
                densities.append(station.density)
                errors.append(station.density_error)

        weights = 1.0 / np.asarray(errors)**2

        rotation_matrix = geom.get_shower_rotation_matrix(self.event.axis)

        self.ldf_data = LDFData(
            np.asarray(coordinates),
            np.asarray(densities),
            np.asarray(weights),
            rotation_matrix
        )

        self.multiplicity = len(self.ldf_data.densities)

    def chi2_function(
        self,
        normalization: float,
        xcore: float,
        ycore: float,
        zcore: float,
        eta: float
    ) -> float:
        r"""Chi-squared function to be minimized by minuit algorithm.

        Compute distances and expected densities according to the provided
        set of parameters.

        If :attr:`~LDFOptions.fit_plane` is :attr:`FitPlane.SHOWER`, the
        coordinates of the core are evaluated in the shower plane passing
        through station `A1`, else they are evaluated on the ground plane.

        If :attr:`~LDFOptions.normalization_to_fit` is
        :attr:`Normalization.RHO600`, the normalization used is the shower
        size and the shape of the LDF is :func:`LDFModel.normalized_shape`,
        else it is the constant normalization and :func:`LDFModel.shape`.

        Parameters
        ----------
        normalization
            Constant normalization :math:`k` or shower size :math:`\rho(600)`.
        xcore
            x coordinate of the shower core, in meters.
        ycore
            y coordinate of the shower core, in meters.
        zcore
            z coordinate (altitude) of the shower core, in meters.
        eta
            Slope of the LDF.

        Returns
        -------
        float
            Chi-squared value for the set of parameters provided.
        """
        if self.ldf_options.fit_plane is FitPlane.SHOWER:
            shower_core = np.array([xcore, ycore, zcore])
            positions = self.ldf_data.get_shower_plane_positions(
                self.ldf_model.reference_position
            )
            distances = geom.get_norm(positions - shower_core)
        else:
            ground_core = np.array([xcore, ycore, zcore])
            positions = self.ldf_data.get_shower_plane_positions(ground_core)
            distances = geom.get_norm(positions)

        if self.ldf_options.normalization_to_fit is Normalization.RHO600:
            model = normalization \
                * self.ldf_model.normalized_shape(eta, distances)
        else:
            model = normalization * self.ldf_model.shape(eta, distances)

        chi2 = np.sum(
            (model - self.ldf_data.densities)**2 * self.ldf_data.weights
        )

        return chi2

    def minimization_process(self, core: np.ndarray) -> Minuit:
        r"""Minimization process for a starting core position.

        Perform minimization starting with a specified core position,
        following this procedure:

        1. :math:`\eta` is fixed, check if ``zcore`` can be free. If first
            fit result of the absolute value of ``zcore`` is below the
            :attr:`absolute_altitude_limit`, then
            :attr:`zcore.is_fixed <hpdisplay.minuit.FitParameter.is_fixed>` is
            ``False``, else it is ``True``.
        2. Variation of the slope :math:`\eta` from :attr:`scan_eta_min` to
           :attr:`scan_eta_max` by steps of :attr:`scan_eta_step`. The best
           fit is taken as the one with the lowest chi-squared value.
        3. Refinement around the previous best fit parameters with the slope
           as a free parameter.

        Parameters
        ----------
        core: numpy.ndarray(3,)
            Starting position of the core of the shower.

        Returns
        -------
        Minuit
            Best fit results.
        """
        # Step 1: eta fixed
        # - is z constrained?
        LOGGER.process(
            f"[LDF] - Core starting point: "
            f"({core[0]:.2f}, {core[1]:.2f}, {core[2]:.2f})"
        )

        normalization = self.get_normalization_parameter
        values_dict = {
            "normalization": normalization.value,
            "xcore": core[0],
            "ycore": core[1],
            "zcore": core[2],
            "eta": self.ldf_model.eta.value
        }

        fixed_dict = {
            "normalization": normalization.is_fixed,
            "xcore": self.ldf_model.xcore.is_fixed,
            "ycore": self.ldf_model.ycore.is_fixed,
            "zcore": self.ldf_model.zcore.is_fixed,
            "eta": True
        }
        best_fit = self.minuit.minimize(
            values_dict,
            fixed_dict,
            self.ldf_options.minimizer,
            self.fit_tolerance
        )

        LOGGER.process(
            f"[LDF] - Step 1, Init. \u03b7 fixed: \u03c7\u00b2="
            f"{best_fit.fmin.fval:.2f}, valid={best_fit.valid}, "
            f"norm.={best_fit.values[0]:.2f}, xc={best_fit.values[1]:.2f}, "
            f"yc={best_fit.values[2]:.2f}, zc={best_fit.values[3]:.2f}, "
            f"\u03b7={best_fit.values[4]:.2f}"
        )

        if self.ldf_model.zcore.is_fixed:
            fixed_altitude = True
        elif (
            np.abs(best_fit.values[3]) > self.absolute_altitude_limit
            and self.ldf_options.fit_plane is FitPlane.GROUND
        ):
            fixed_altitude = True

            LOGGER.process(
                f"[LDF] - Step 1: Altitude of the core, z="
                f"{best_fit.values[3]:.2f} m too high! "
                f"Fixed to the altitude of the center of gravity."
            )
        else:
            fixed_altitude = False

        # - if zcore not constrained enough, redo the fit
        if fixed_altitude:
            fixed_dict['zcore'] = fixed_altitude
            best_fit = self.minuit.minimize(
                values_dict,
                fixed_dict,
                self.ldf_options.minimizer,
                self.fit_tolerance
            )

            LOGGER.process(
                f"[LDF] - Step 1, Init. \u03b7 and altitude fixed: "
                f"\u03c7\u00b2={best_fit.fmin.fval:.2f}, "
                f"valid={best_fit.valid}, "
                f"norm.={best_fit.values[0]:.2f}, "
                f"xc={best_fit.values[1]:.2f}, "
                f"yc={best_fit.values[2]:.2f}, "
                f"zc={best_fit.values[3]:.2f}, "
                f"\u03b7={best_fit.values[4]:.2f}"
            )

        # Step 2: variation of eta
        if self.ldf_model.eta.is_fixed:
            LOGGER.process(
                f"[LDF] - Step 2: \u03b7 fixed to "
                f"{self.ldf_model.eta.value:.2f}: no scan performed."
            )
        else:
            LOGGER.process(
                f"[LDF] - Step 2: Scan of \u03b7 from ["
                f"{self.scan_eta_min}, {self.scan_eta_max}]"
            )
            etas = np.arange(
                self.scan_eta_min, self.scan_eta_max, self.scan_eta_step
            )
            best_fit = min(
                (self.minuit.minimize(
                    values={
                        "normalization": normalization.value,
                        "xcore": core[0],
                        "ycore": core[1],
                        "zcore": core[2],
                        "eta": eta
                    },
                    fixed=fixed_dict,
                    minimizer=self.ldf_options.minimizer,
                    tolerance=self.fit_tolerance,
                    print_fcn=self.print_eta_scan_results
                ) for eta in etas),
                key=lambda m: m.fmin.fval
            )

            LOGGER.process(
                f"[LDF] - Step 2: \u03c7\u00b2={best_fit.fmin.fval:.2f}, "
                f"valid={best_fit.valid}, "
                f"norm.={best_fit.values[0]:.2f}, xc={best_fit.values[1]:.2f},"
                f" yc={best_fit.values[2]:.2f}, "
                f"zc={best_fit.values[3]:.2f}, \u03b7={best_fit.values[4]:.2f}"
            )

        # Step 3: refinement
        values_dict = {
            "normalization": best_fit.values[0],
            "xcore": best_fit.values[1],
            "ycore": best_fit.values[2],
            "zcore": best_fit.values[3],
            "eta": best_fit.values[4]
        }
        fixed_dict['eta'] = self.ldf_model.eta.is_fixed
        best_fit = self.minuit.minimize(
            values_dict,
            fixed_dict,
            self.ldf_options.minimizer,
            self.fit_tolerance
        )

        LOGGER.process(
            f"[LDF] - Step 3, Refinement: \u03c7\u00b2="
            f"{best_fit.fmin.fval:.2f}, valid={best_fit.valid}, "
            f"norm.={best_fit.values[0]:.2f}, xc={best_fit.values[1]:.2f}, "
            f"yc={best_fit.values[2]:.2f}, "
            f"zc={best_fit.values[3]:.2f}, \u03b7={best_fit.values[4]:.2f}"
        )

        return best_fit

    def run_minimization(self) -> None:
        """Control the procedure of the minimization.

        Print the options of :class:`LDFOptions` and check the multiplicity
        of the event.

        Scan over an array of starting core position if
        :attr:`LDFOptions.change_core` is ``True`` and both
        :attr:`xcore.is_fixed <hpdisplay.minuit.FitParameter.is_fixed>`, and
        :attr:`ycore.is_fixed <hpdisplay.minuit.FitParameter.is_fixed>` are
        ``False``.

        Fill the parameters with their best fit values and print the final
        results.
        """
        LOGGER.setLevel(self.ldf_options.verbosity)

        LOGGER.info(f"[LDF] Event {self.event.event_id}:")
        LOGGER.info(
            f"[LDF] From MR file: \u03c1(600)="
            f"{self.event.rho600:.2f} m\u207b\u00b2, "
            f"xc={self.event.xcore:.2f} m, yc={self.event.ycore:.2f} m, "
            f"zc={self.event.zcore:.2f} m\n"

            f"[LDF] First estimation: \u03c1(600)="
            f"{self.ldf_model.rho600.value:.2f} m\u207b\u00b2, "
            f"\u03b7={self.ldf_model.eta.value:.2f} "
            f"(from core zenith and core position of MR file)\n"
        )
        self.ldf_options.print_options()

        self.ldf_model.check_multiplicity(self.multiplicity)

        # Scan over an array of starting positions?
        if self.ldf_options.change_core is True\
            and self.ldf_model.xcore.is_fixed is False\
                and self.ldf_model.ycore.is_fixed is False:

            xcores = np.arange(
                self.scan_core_min, self.scan_core_max, self.scan_core_step
            )
            ycores = np.arange(
                self.scan_core_min, self.scan_core_max, self.scan_core_step
            )
            xcores_map, ycores_map = np.meshgrid(xcores, ycores)
            xcores_map = xcores_map.flatten()
            ycores_map = ycores_map.flatten()

            if self.ldf_options.fit_plane is FitPlane.SHOWER:
                best_fit = min((
                    self.minimization_process(
                        np.array([xcores_map[i], ycores_map[i], 0])
                    ) for i in range(len(xcores_map.flatten()))),
                    key=lambda m: m.fmin.fval
                )
            else:
                best_fit = min((
                        self.minimization_process(
                            np.array([
                                xcores_map[i], ycores_map[i],
                                self.ldf_model.zcore.value
                            ])
                        ) for i in range(len(xcores_map.flatten()))
                    ),
                    key=lambda m: m.fmin.fval
                )

            LOGGER.process(
                f"[LDF] - Step 4, Scan of the core: {best_fit.fmin.fval:.2f}, "
                f"{best_fit.valid}, {best_fit.values[0]:.2f}, "
                f"{best_fit.values[1]:.2f}, {best_fit.values[2]:.2f}, "
                f"{best_fit.values[3]:.2f}, {best_fit.values[4]:.2f}"
            )
            m = best_fit
        else:
            if self.ldf_options.fit_plane is FitPlane.SHOWER:
                m = self.minimization_process(
                    np.array([
                        self.ldf_model.xcore.value,
                        self.ldf_model.ycore.value,
                        0
                    ])
                )
            else:
                m = self.minimization_process(
                    np.array([
                        self.ldf_model.xcore.value,
                        self.ldf_model.ycore.value,
                        self.ldf_model.zcore.value
                    ])
                )

        # Fill the parameters of the fit with their best values.
        if self.ldf_options.normalization_to_fit is Normalization.RHO600:
            self.ldf_model.rho600 = replace(
                self.ldf_model.rho600,
                value=m.values[0],
                error=m.errors[0]
            )
        else:
            self.ldf_model.k = replace(
                self.ldf_model.k,
                value=m.values[0],
                error=m.errors[0]
            )
            rho600 = m.values[0] * self.ldf_model.shape(m.values[4], 600.)
            self.ldf_model.rho600 = \
                self.ldf_model.rho600.with_value(rho600)

        self.ldf_model.xcore = replace(
            self.ldf_model.xcore,
            value=m.values[1],
            error=m.errors[1]
        )
        self.ldf_model.ycore = replace(
            self.ldf_model.ycore,
            value=m.values[2],
            error=m.errors[2]
        )
        self.ldf_model.zcore = replace(
            self.ldf_model.zcore,
            value=m.values[3],
            error=m.errors[3]
        )
        self.ldf_model.eta = replace(
            self.ldf_model.eta,
            value=m.values[4],
            error=m.errors[4]
        )
        self.results = m

        self.print_final_results()

    def print_eta_scan_results(self, m: Minuit) -> None:
        """Print the best fit results of the scan in eta."""
        if self.is_first_line:
            self.is_first_line = False
            LOGGER.scan(
                f"{"":-^119}\n"
                f"|{"\u03b7":^10}|{"\u03c7\u00b2":^10}|{"valid?":^10}|"
                f"{"Norm. (fixed?)":^20}|{"xcore (fixed?)":^20}|"
                f"{"ycore (fixed?)":^20}|{"zcore (fixed?)":^20}|\n"
                f"{"":-^119}\n"
            )

        LOGGER.scan(
            f"|{f'{m.values[4]:.2f}':^11}|{f'{m.fmin.fval:.2f}':^10}|"
            f"{f'{m.valid}':^10}|"
            f"{f'{m.values[0]:.2f} ({m.fixed["normalization"]})':^20}|"
            f"{f'{m.values[1]:.2f} ({m.fixed["xcore"]})':^20}|"
            f"{f'{m.values[2]:.2f} ({m.fixed["ycore"]})':^20}|"
            f"{f'{m.values[3]:.2f} ({m.fixed["zcore"]})':^20}|\n"
        )

    def print_final_results(self) -> None:
        """Print the final fit results."""
        ndof = self.multiplicity - self.results.fixed[:].count(False)

        LOGGER.info("\n[LDF] Results of the LDF reconstruction:")
        LOGGER.info(
            f"  \u03c7\u00b2 / ndof = {self.results.fmin.fval:.2f} /"
            f" {ndof}, valid = {self.results.valid}"
        )
        if self.ldf_options.normalization_to_fit is Normalization.RHO600:
            LOGGER.info(
                f"  \u03c1(600) / m\u207b\u00b2 = "
                f"{self.ldf_model.rho600.value:.2f} "
                f"\u00b1 {self.ldf_model.rho600.error:.2f}"
            )
        else:
            LOGGER.info(
                f"  Normalization k = {self.ldf_model.k.value:.2e} "
                f"\u00b1 {self.ldf_model.k.error:.2e}"
            )
        LOGGER.info(
            f"  xcore / m = {self.ldf_model.xcore.value:.2f} "
            f"\u00b1 {self.ldf_model.xcore.error:.2f}\n"
            f"  ycore / m = {self.ldf_model.ycore.value:.2f} "
            f"\u00b1 {self.ldf_model.ycore.error:.2f}\n"
            f"  zcore / m = {self.ldf_model.zcore.value:.2f} "
            f"\u00b1 {self.ldf_model.zcore.error:.2f}\n"
            f"  \u03b7 = {self.ldf_model.eta.value:.2f} "
            f"\u00b1 {self.ldf_model.eta.error:.2f}\n"
        )


###############################################################################
###############################################################################
def _set_logger() -> None:
    """Customize logger: change the format of the output."""
    handler = cstmlog.StreamHandler()

    formatter = logging.Formatter('%(message)s')
    handler.setFormatter(formatter)
    LOGGER.addHandler(handler)


def main():
    """Test of the module 'ldf.py' with event 17684312."""
    print("Module ldf")

    _set_logger()

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    ldf_options = LDFOptions(verbosity=logging.DEBUG)
    ldf_model = LDFModel(hpevent, ldf_options.density_threshold)
    ldf_fitter = LDFFitter(hpevent, ldf_options, ldf_model)
    ldf_fitter.run_minimization()


if __name__ == "__main__":
    main()
