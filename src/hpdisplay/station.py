import logging
import numpy as np
from enum import Enum
from functools import total_ordering
from importlib.resources import files
from dataclasses import dataclass, field

import hpdisplay.calibration as calib
from hpdisplay.constants import DEG_TO_RAD
from hpdisplay.utils import check_files


STATIONS_FILE = files("hpdisplay").joinpath("data/ListOfStations.dat")


class StationError(Enum):
    """Station error types."""

    #: No error.
    NO_ERROR = 0
    #: Signal of the station saturated.
    SATURATED = 1
    #: Station not operational at the observation time?
    NOT_OPERATIONAL = 2
    #: Station not installed at the observation time?
    NOT_INSTALLED = 3
    #: Station removed by the user.
    REMOVED_BY_USER = 4


@total_ordering
@dataclass
class Station:
    r"""Station data read from the data files of Haverah Park.

    Stations are compared and ordered by
    :py:attr:`~hpdisplay.station.Station.station_id`.

    References
    ----------
    .. [Lawrence1991] M.A. Lawrence, R.J.O. Reid and A.A. Watson,
            `J. Phys. G: Nucl. Part. Phys. 17 733
            <https://iopscience.iop.org/article/10.1088/0954-3899/17/5/019>`__
    """

    #: Identifier of the station.
    station_id: int
    #: x position of the station, in meters.
    x: float
    #: y position of the station, in meters.
    y: float
    #: Altitude of the station, in meters.
    z: float
    #: Area of the dectector, in square meter.
    area: float
    #: Status flag of the station.
    error_code: StationError
    #: Arrival time of the shower front at the station relative to a fiducial
    #: mark (``100``), such that :math:`dt = \rm{time} - 100`, in microseconds.
    #: More details in [Lawrence1991]_.
    time: float
    #: Measured particle density, in particles per square meter.
    density: float
    #: Uncertainty on the measured time, in microseconds. Default is
    #: ``0.1 μs``.
    time_error: float = 100.0 * 1e-3  # μs
    # time_error: float = 25. / np.sqrt(12) * 1e-3  # μs
    # time_error: float = 40.0 * 1e-3  # μs
    #: Uncertainty on the measured density, in particles per square meter.
    #: Default is ``0.0``:math:`\rm{m}^{-2}`.
    density_error: float = field(default=0.0, init=False)
    #: Perpendicular distance to the shower axis, in meters.
    #: Default is ``0.0``.
    distance: float = field(default=0.0, init=False)

    def __post_init__(self):
        logging.debug(
            f"[STATION] {self.station_id}, {self.x}, {self.y}, {self.z}, "
            f"{self.area}, {self.density}, {self.time}"
        )

    def __eq__(self, other: object) -> bool:
        """Equality comparison."""
        if not isinstance(other, Station):
            return NotImplemented
        return self.station_id == other.station_id

    def __lt__(self, other: object) -> bool:
        """Lower than comparison."""
        if not isinstance(other, Station):
            return NotImplemented
        return self.station_id < other.station_id

    # @property
    # def selected(self):  # useful?
    #     if self.error_code is StationError.NO_ERROR:
    #         return True
    #     else:
    #         return False

    def get_density_error(self) -> float:
        r"""Compute the error on the measured density.

        The error follows [Edge1977]_:

        .. math::

            \sigma_\rho = \sqrt{(0.05\,\rho)^2 + \frac{0.4}{A}\,\rho},

        where :math:`\rho` is the measured density
        (:py:attr:`~hpdisplay.station.Station.density`) and :math:`A` is the
        area of detector (:py:attr:`~hpdisplay.station.Station.area`).

        Returns
        -------
        float
            The error on the density, in particle per square meter. ``1.0`` is
            returned if the station has an error code or if the quantity under
            square root is negative.

        References
        ----------
        .. [Edge1977] Edge et al.,
           `Proceedings 15th ICRC, 9 (1977) 137
           <https://ui.adsabs.harvard.edu/abs/1977ICRC....9..137E>`__
        """
        arg = (0.05 * self.density)**2 + 0.4 / self.area * self.density
        if (self.error_code is not StationError.NO_ERROR) or (arg < 0):
            return 1.0
        else:
            return np.sqrt(arg)


def read_station_file() -> list[list[str, float, float, float, float]]:
    """Extract the position and area of the stations.

    Returns
    -------
    list[list[str, float, float, float, float]]
        Characteristics of the stations:
        [identifier, x, y, z, area].
    """
    check_files(STATIONS_FILE)

    logging.debug("Reading of stations positions")

    hppositions = []
    with open(STATIONS_FILE, 'r') as file:
        return [[
            items[0],
            float(items[1]),
            float(items[2]),
            float(items[3]),
            float(items[4])
        ] for items in (line.split() for line in file)]
