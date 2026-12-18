from __future__ import annotations

import logging
import numpy as np
from enum import Enum
from itertools import combinations
from dataclasses import dataclass, replace

import hpdisplay.custom_logger as cstmlog
from hpdisplay import minuit as mnt
from hpdisplay.constants import DEG_TO_RAD, LIGHT_SPEED
from hpdisplay.geometry import get_distance
from hpdisplay.station import read_station_file
from hpdisplay.event_reader import process_one_event


#: Time error values in data file.
ERROR_TIME = (-100.0, 0.0)
#: A-like stations (central stations of the array).
ALLOWED_STATIONS = frozenset({"A1", "A2", "A3", "A4", "A12", "A13", "A14"})


# For the reconstruction of the arrival direction
class SelectedStations(Enum):
    """Selection options for the fit."""

    #: All stations with a valid timing information
    #: (not in :attr:`ERROR_TIME`).
    ALL_STATIONS = "all stations with timing"
    #: Only the A-like stations defined in :attr:`ALLOWED_STATIONS`, with
    #: a valid timing information.
    A_STATIONS = "'A' stations"


class FrontShape(Enum):
    """Front shape options.

    If the ``CURVED`` option is selected, the radius of curvature of the
    shower front is added as a parameter in the fit procedure.
    """

    #: Front plane.
    PLANE = "plane"
    #: Curved plane.
    CURVED = "curved"


class Verbosity(Enum):
    """Level of verbosity for the display of messages."""

    #: Debug level (from :mod:`logging`).
    DEBUG = logging.DEBUG
    #: Process level (from :class:`~hpdisplay.custom_logger.CustomLogger`).
    PROCESS = cstmlog.CustomLogger.PROCESS
    #: Info level (from :mod:`logging`). Use as default level.
    DEFAULT = logging.INFO

    @property
    def display_name(self) -> str:
        """Get the name of the level of verbosity selected.

        Returns
        -------
        str
        """
        match self:
            case self.DEBUG:
                return "Debug level"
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
LOGGER = cstmlog.LoggerFactory.get("time", Verbosity.DEFAULT.value)


@dataclass(frozen=True)
class GeometryOptions:
    """Options to build the model to fit and configure the minization."""

    #: Which station use as a reference, as the reconstruction of the
    #: arrival direction is performed with relative times.
    reference_station: evt.Station
    #: Whether use all stations with timing information or only 'A' stations.
    #: See :class:`SelectedStations`. Default is
    #: :attr:`SelectedStations.ALL_STATIONS.`
    selected_stations: SelectedStations = SelectedStations.ALL_STATIONS
    #: Front shape option. See :class:`FrontShape`.
    #: Default is :attr:`FrontShape.PLANE`.
    front_shape: FrontShape = FrontShape.PLANE
    #: Minimizer algorithm. See :class:`~hpdisplay.minuit.MyMinuit`.
    #: Default is ``migrad``.
    minimizer: str = "migrad"
    #: Level of verbosity. See :class:`Verbosity`.
    #: Default is :attr:`Verbosity.DEFAULT.value`.
    verbosity: int = Verbosity.DEFAULT.value

    def print_options(self) -> None:
        """Print the options for the fit of the arrival direction."""
        LOGGER.info(
            "[TIME] - Options for the  reconstruction of the arrival "
            "direction:\n"
            f"{'Selected stations:':20} {self.selected_stations.value}\n"
            f"{'Front shape:':20} {self.front_shape.value}\n"
            f"{'Reference station:':20} {self.reference_station.station_id}\n"
            f"{'Minimizer:':20} {self.minimizer}\n"
        )


@dataclass(frozen=True, slots=True)
class GeometryData:
    """Relevant data from the stations to the fit."""

    #: Time differences relative to the reference station.
    dt: np.ndarray
    #: x coordinate differences relative to the reference station.
    dx: np.ndarray
    #: y coordinate differences relative to the reference station.
    dy: np.ndarray
    #: z coordinate differences relative to the reference station.
    dz: np.ndarray
    #: Positions of the stations relative to the reference station.
    relative_positions: np.ndarray
    #: Weights apply to the station data in the :math:`\chi^2` function,
    #: and computed as: :math:`1 / (\sqrt{2} \sigma_t)^2`, where
    #: :math:`\sigma_t` is :attr:`~hpdisplay.station.Station.time_error`.
    weights: np.ndarray

    def get_projections(self, u: float, v: float) -> np.ndarray:
        r"""Project station displacement onto the shower direction.

        The Haverah Park convention is the following:

        - :math:`u = \sin\theta \cos\phi` [northing / y component]
        - :math:`v  = \sin\theta \sin\phi`  [easting / x component]
        - :math:`w = \sqrt{1 - u^2 - v^2}`

        Therefore, the projection of the station onto the shower axis is:

        .. math::
            v\,dx + u\,dy + w\,dz\,.

        Parameters
        ----------
        u
            Directional cosine along the Northing component.
        v
            Directional cosine along the Easting component.

        Returns
        -------
        numpy.ndarray
        """
        sin2theta = u**2 + v**2
        if sin2theta > 1.0:
            raise ValueError(
                f"Invalid direction: (u={u})² + (v={v})² > 1"
            )

        w = np.sqrt(1.0 - sin2theta)

        return v * self.dx + u * self.dy + w * self.dz

    def get_distances(self, u: float, v: float) -> np.ndarray:
        """Compute the distances of the stations from the shower axis.

        Parameters
        ----------
        u
            Directional cosine along the Northing component.
        v
            Directional cosine along the Easting component.

        Returns
        -------
        numpy.ndarray
        """
        sin2theta = u**2 + v**2
        if sin2theta > 1.0:
            raise ValueError(
                f"Invalid direction: (u={u})² + (v={v})² > 1"
            )

        w = np.sqrt(1.0 - sin2theta)
        axis = np.asarray([u, v, w])

        distances = [get_distance(axis, p) for p in self.relative_positions]

        return np.asarray(distances)


class GeometryModel:
    """Builder of the model to be minimized during the fit procedure.

    - Select only the stations with valid timing information and with a
      value of error code < 2
      (:attr:`~hpdisplay.station.StationError.NO_ERROR` or
      :attr:`~hpdisplay.station.StationError.SATURATED`),
    - Build the relevant data to the fit,
    - Build the dictionary of parameters,
    - Estimate the initial value of the fit parameters.

    Parameters
    ----------
    event : :class:`~hpdisplay.event.Event`
        Event to be analyzed.

    Attributes
    ----------
    u : float
        Directional cosine along the Northing component.
    v : float
        Directional cosine along the Easting component.
    curvature : float
        Radius of curvature of the front of the shower, in kilometers.
    """

    def __init__(self, event: evt.Event) -> None:
        self.sort_station(event)

        self.u = mnt.FitParameter("u", event.axis[0], -1.0, 1.0, 0.0, False)
        self.v = mnt.FitParameter("v", event.axis[1], -1.0, 1.0, 0.0, False)
        self.curvature = mnt.FitParameter(
            "curvature", 100, 1.0, 1e3, 0.0, False
        )

    @property
    def zenith(self) -> float:
        """Return the value of the zenith angle."""
        return self.get_zenith(self.u.value, self.v.value)

    @property
    def azimuth(self) -> float:
        """Return the value of the azimuth angle."""
        return self.get_azimuth(self.u.value, self.v.value)

    def get_parameters_dictionary(self) -> dict[str, mnt.FitParameter]:
        """Build the dictionary of the parameters of the fit.

        Returns
        -------
        dict[str, :class:`~hpdisplay.minuit.FitParameter`]
            Dictionary of the fit parameters.
        """
        return {
            "u": self.u,
            "v": self.v,
            "curvature": self.curvature
        }

    def sort_station(
        self,
        event: evt.Event,
        selected_stations: SelectedStations = SelectedStations.ALL_STATIONS
    ) -> None:
        """Extract and sort by time the relevant stations for the fit.

        Parameters
        ----------
        event
            Event to be analyzed.
        """
        if selected_stations is SelectedStations.A_STATIONS:
            stations = [
                station for station in event.stations
                if station.time not in ERROR_TIME
                and station.error_code.value < 2
                and station.station_id in ALLOWED_STATIONS
            ]
        else:
            stations = [
                station for station in event.stations
                if station.time not in ERROR_TIME
                and station.error_code.value < 2
            ]

        self.stations = sorted(stations, key=lambda x: x.time)

    def estimate_arrival_direction(self) -> None:
        """Estimate the arrival direction cosines (u, v).

        The estimate is computed as the mean of the possible combinations of
        three available stations. The function could also be used to identify
        some outliers in terms of timing data.
        """
        us, vs = [], []
        for c in combinations(self.stations[1:], 2):
            result = self.estimate_uv(self.stations[0], c[0], c[1])

            if result is None:
                continue
            else:
                us.append(result["u"])
                vs.append(result["v"])

        u = np.mean(us)
        v = np.mean(vs)
        theta = self.get_zenith(u, v)
        phi = self.get_azimuth(u, v)

        LOGGER.process(
            f"[TIME] - Estimation of the arrival direction from sets of 3"
            f" stations:\n  <u>={u:.2f}, <v>={v:.2f}"
            f"  \u03b8/\u00b0={theta:.2f}, \u03c6/\u00b0={phi:.2f}"
        )

    def estimate_uv(
        self,
        st1: evt.Station,
        st2: evt.Station,
        st3: evt.Station,
    ) -> dict[str, float] | None:
        r"""Estimate :math:`(u, v)` based on three stations relative times.

        The first station is used as the reference, and the estimate of
        :math:`(u, v)` is done by solving this sytem:

        .. math::
            \begin{aligned}
                c\Delta t_{12} &= v\Delta x_{12} + u\Delta y_{12}, \\
                c\Delta t_{13} &= v\Delta x_{13} + u\Delta y_{13},
            \end{aligned}

        where :math:`\Delta t_{ij}, \Delta x_{ij}, \Delta y_{ij}` are the
        differences of time, x coordinate, y coordinate respectively, and
        :math:`c` is the speed of light.

        Notes
        -----
        The altitude is neglected in the computation. One might add it
        implementing the contribution of a fourth station.

        Parameters
        ----------
        st1
            First station.
        st2
            Second station.
        st3
            Third station.

        Returns
        -------
        dict[str, float] or None
            Dictionary of the parameters :math:`(u, v)` or ``None`` if
            :math:`u^2 + v^2 > 1`.
        """
        t21, x21, y21, z21 = self.stations_differences(st2, st1)
        t31, x31, y31, z31 = self.stations_differences(st3, st1)

        # to recover HP published results, u is associated with northing/y and
        # v is associated with easting/x, so this choice for the axis.
        u = LIGHT_SPEED * ((t21 * x31 - t31 * x21) / (x21 * y31 - x31 * y21))
        v = LIGHT_SPEED * ((t21 * y31 - t31 * y21) / (x31 * y21 - x21 * y31))

        if np.abs(u**2 + v**2) > 1:
            return None

        theta = self.get_zenith(u, v)
        phi = self.get_azimuth(u, v)

        LOGGER.debug(
            f"[TIME] - Test with st1: {st1.station_id}, st2: {st2.station_id},"
            f" st3: {st3.station_id}\n"
            f"  u={u:.2f}, v={v:.2f}\n"
            f"  \u03b8={theta:.2f}\u00b0, \u03c6={phi:.2f}\u00b0"
        )

        return {"u": u, "v": v}

    def stations_differences(
        self, st1: evt.Station, st2: evt.Station
    ) -> tuple[float, float, float, float]:
        """Compute time, coordinates differences between two stations.

        Parameters
        ----------
        st1
            First station.
        st2
            Second station.

        Returns
        -------
        tuple[float, float, float, float]
            Respectively the time, x, y and z differences.
        """
        t = (st2.time - st1.time)
        x = st2.x - st1.x
        y = st2.y - st1.y
        z = st2.z - st1.z

        return t, x, y, z

    def get_expected_times(
        self,
        projections: float | np.ndarray,
        distances: float | np.ndarray,
        front_shape: FrontShape,
        curvature: float | None = None,
    ) -> float | np.ndarray:
        """Compute the expected time(s) relative to the passage of the shower.

        Parameters
        ----------
        projections
            Project station displacement onto the shower direction.
        distances
            Perpendicular distances to the shower axis.
        front_shape
            Shape of the shower front. See :attr:`FrontShape`.
        curvature
            Radius of curvature of the shower front, in kilometers.

        Returns
        -------
        float or numpy.ndarray
        """
        if front_shape is FrontShape.PLANE:
            times = -projections / LIGHT_SPEED
        else:
            times = -projections / LIGHT_SPEED \
                + distances**2 / (2.0 * curvature * 1e3 * LIGHT_SPEED)

        return times

    def get_zenith(self, u: float, v: float) -> float:
        """Compute the zenith angle of the arrival direction.

        Parameters
        ----------
        u
            Directional cosine along the Northing component.
        v
            Directional cosine along the Easting component.

        Returns
        -------
        float
            Zenith angle, in degrees.
        """
        return np.asin(np.sqrt(u**2 + v**2)) / DEG_TO_RAD

    def get_azimuth(self, u: float, v: float) -> float:
        """Compute the azimuth angle of the arrival direction.

        Parameters
        ----------
        u
            Directional cosine along the Northing component.
        v
            Directional cosine along the Easting component.

        Returns
        -------
        float
            Azimuth angle, in degrees.
        """
        phi = np.atan2(v, u) / DEG_TO_RAD
        return phi % 360.0


class GeometryFitter:
    """Fitter of the arrival direction.

    Centralize and manage the options and model of the geometry. Initiate
    :class:`GeometryData`, define the function to be minimized by minuit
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
    geom_options : GeometryOptions
        Options to build the model to fit and configure the minization.
    geom_model : GeometryModel
        Builder of the model to be minimized during the fit procedure.
    geom_data : GeometryData
        Relevant data of the stations for the fit.
    minuit : minuit.MyMinuit
        Custom Minuit object used for the minimization.
    results : list[FitParameter]
        List of the parameters of the fit: zenith, azimuth and radius of
        curvature. Default is ``None``.
    fit_tolerance : float
        Tolerance of the fit. Default is ``0.001``.
    theta : float
        Zenith angle of the shower direction, in degrees.
    phi : float
        Azimuth angle of the shower direction, in degrees.
    """

    def __init__(
        self,
        event: evt.Event,
        options: GeometryOptions,
        model: GeometryModel
    ) -> None:

        self.event = event
        self.geom_options = options
        self.geom_model = model

        self.geom_model.sort_station(
            self.event, self.geom_options.selected_stations
        )

        # Store useful variables for the fit into np.ndarray
        self.initiate_geometry_data()

        # Create Minuit
        self.minuit = mnt.MyMinuit(
            self.chi2_function,
            self.geom_model.get_parameters_dictionary()
        )

        self.results = None
        self.fit_tolerance = 1e-3
        self.theta = event.theta
        self.phi = event.phi

    def initiate_geometry_data(self) -> None:
        """Build the station data used during the minimization.

        Compute thetiming and position of the stations relative
        to the reference station and initiate :class:`GeometryData`.
        """
        dts, dxs, dys, dzs, weights = [], [], [], [], []
        positions, distances = [], []

        for station in self.geom_model.stations:

            dt, dx, dy, dz = self.geom_model.stations_differences(
                self.geom_options.reference_station, station
            )
            dts.append(dt)
            dxs.append(dx)
            dys.append(dy)
            dzs.append(dz)
            positions.append([dx, dy, dz])
            weights.append(1.0 / (np.sqrt(2) * station.time_error)**2)

        self.geom_data = GeometryData(
            np.asarray(dts),
            np.asarray(dxs),
            np.asarray(dys),
            np.asarray(dzs),
            np.asarray(positions),
            np.asarray(weights)
        )

    def chi2_function(
        self, u: float, v: float, curvature: float
    ) -> float:
        r"""Chi-squared function to be minimized by minuit algorithm.

        Compute distances and expected times according to the provided
        set of parameters.
        To avoid non-physical results, if :math:`u^2 = v^2 > 1`, return
        ``1e6``.

        Parameters
        ----------
        u : float
            Directional cosine along the Northing component.
        v : float
            Directional cosine along the Easting component.
        curvature : float
            Radius of curvature of the front of the shower, in kilometers.

        Returns
        -------
        float
            Chi-squared value for the set of parameters provided.
        """
        if u**2 + v**2 > 1.0:
            return 1e6

        projections = self.geom_data.get_projections(u, v)

        distances = 0.
        if self.geom_options.front_shape is FrontShape.CURVED:
            distances = self.geom_data.get_distances(u, v)

        model = self.geom_model.get_expected_times(
            projections=projections,
            distances=distances,
            front_shape=self.geom_options.front_shape,
            curvature=curvature
        )

        chi2 = np.sum((model - self.geom_data.dt)**2 * self.geom_data.weights)

        return chi2

    def fix_curvature(self) -> bool:
        """Define whether the radius of curvature is fixed or free.

        Returns
        -------
        bool
            ``True`` if the shower front is :attr:`FrontShape.PLANE`,
            ``False`` if it is :attr:`FrontShape.CURVED`.
        """
        if self.geom_options.front_shape is FrontShape.PLANE:
            return True
        else:
            return self.geom_model.curvature.is_fixed

    def run_minimization(self) -> None:
        """Control the procedure of the minimization.

        Build the dictionaries of values and fixed status of the parameters
        and run the minimization procedure before displaying the results.
        """
        LOGGER.setLevel(self.geom_options.verbosity)
        LOGGER.info(f"[TIME] - Event {self.event.event_id}:")

        self.geom_options.print_options()
        self.geom_model.estimate_arrival_direction()

        # Computation of the multiplicity: removal of the reference station
        self.multiplicity = len(self.geom_model.stations[1:])

        LOGGER.process(
            f"[TIME] - List of stations for the fit (sorted by time): "
            f"{[station.station_id for station in self.geom_model.stations]}"
        )

        # Fixed curvature?
        fixed_curvature = self.fix_curvature()

        values_dict = {
            "u": self.geom_model.u.value,
            "v": self.geom_model.v.value,
            "curvature": self.geom_model.curvature.value,
        }

        fixed_dict = {
            "u": self.geom_model.u.is_fixed,
            "v": self.geom_model.v.is_fixed,
            "curvature": fixed_curvature
        }

        self.results = self.minuit.minimize(
            values=values_dict,
            fixed=fixed_dict,
            minimizer=self.geom_options.minimizer,
            tolerance=self.fit_tolerance,
        )

        self.geom_model.u = replace(
            self.geom_model.u,
            value=self.results.values[0],
            error=self.results.errors[0]
        )
        self.geom_model.v = replace(
            self.geom_model.v,
            value=self.results.values[1],
            error=self.results.errors[1]
        )
        self.geom_model.curvature = replace(
            self.geom_model.curvature,
            value=self.results.values[2],
            error=self.results.errors[2]
        )

        self.print_final_results()

    def print_final_results(self) -> None:
        """Display the best fit results of the minimization."""
        ndof = self.multiplicity - self.results.fixed[:].count(False)

        LOGGER.info(
            "\n[TIME] - Results of the arrival direction reconstruction:\n"
            f"  \u03c7\u00b2 / ndof = {self.results.fmin.fval:.2f} / {ndof}, "
            f"valid = {self.results.valid}\n"
            f"  u = {self.geom_model.u.value:.2f}"
            f" \u00b1 {self.geom_model.u.error:.2f}\n"
            f"  v = {self.geom_model.v.value:.2f}"
            f" \u00b1 {self.geom_model.v.error:.2f}"
        )
        if self.geom_options.front_shape is FrontShape.CURVED:
            LOGGER.info(
                f"  curvature / km = {self.geom_model.curvature.value:.2f}"
                f" \u00b1 {self.geom_model.curvature.error:.2f}"
            )
        self.theta = self.geom_model.get_zenith(
            self.geom_model.u.value, self.geom_model.v.value
        )
        self.phi = self.geom_model.get_azimuth(
            self.geom_model.u.value, self.geom_model.v.value
        )
        LOGGER.info(
            f"  \u03b8 / \u00b0 = {np.round(self.theta, 2)}\n"
            f"  \u03c6 / \u00b0 = {np.round(self.phi, 2)}\n"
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
    """Test of the module 'arrival_direction.py' with event 17684312."""
    print("Module arrival direction")

    _set_logger()

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../scripts/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    geom_model = GeometryModel(hpevent)
    geom_options = GeometryOptions(
        reference_station=geom_model.stations[0],
        verbosity=logging.DEBUG,
        front_shape=FrontShape.CURVED
    )
    geom_fitter = GeometryFitter(hpevent, geom_options, geom_model)
    geom_fitter.run_minimization()

    # cstmlog.show_logging_tree()


if __name__ == "__main__":
    main()
