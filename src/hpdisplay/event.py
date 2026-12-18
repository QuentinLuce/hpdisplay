import logging
import numpy as np
import datetime as dt
from dataclasses import dataclass, field
from functools import total_ordering

from hpdisplay.constants import DEG_TO_RAD, REFERENCE_ID, REFERENCE_DATE
import hpdisplay.station as st

# __all__ = [
#     'Event', 'YellowBookEvent', 'get_observation_time', 'get_observation_id'
# ]


@total_ordering
@dataclass
class Event:
    """Event data read from the data files of Haverah Park.

    Events are compared and ordered by
    :py:attr:`~hpdisplay.event.Event.event_id`.
    """

    #: Identifier of the event. It also indicates the time at which each
    #: the event was recorded (in units of 0.5 minutes since the original
    #: experiment commenced). As a reference, event 5000000 corresponds to
    #: an observation on 21 December 1967 at 18:20:00.
    event_id: int
    #: Zenith angle of the shower, in degrees.
    theta: float
    #: Azimuth angle of the shower, in degrees.
    phi: float
    #: Right ascension of the arrival direction, in degrees.
    ra: float
    #: Declination of the arrival direction, in degrees.
    dec: float
    #: Shower size: density reconstructed at 600 m from the shower axis,
    #: in particles per square meter.
    rho600: float
    #: Reconstructed energy of the cosmic-ray, in eV.
    energy: float
    #: x coordinate of the position of the core, in meters.
    xcore: float
    #: y coordinate of the position of the core, in meters.
    ycore: float
    #: z coordinate (altitude) of the position of the core, in meters.
    zcore: float
    #: Default reconstruction of distance from the shower axis of station A1,
    #: in meters.
    r1: float
    #: Default reconstruction of distance from the shower axis of station A2,
    #: in meters.
    r2: float
    #: Default reconstruction of distance from the shower axis of station A3,
    #: in meters.
    r3: float
    #: Default reconstruction of distance from the shower axis of station A4,
    #: in meters.
    r4: float
    #: Status flag of the default reconstruction. If false, then parameters
    #: theta, phi, ra, dec, rho600, energy, xcore, ycore, zcore, r1, r2, r3
    #: and r4 are null.
    has_default: bool
    #: List of the stations.
    stations: list[st.Station]
    #: Unit vector coordinates (u, v, w) of the axis of the shower. Computed
    #: from the value of theta and phi.
    axis: np.ndarray = field(init=False)
    #: Observation time of the event, computed from the event identifier.
    datetime: dt.datetime = field(init=False)

    def __post_init__(self):
        self.datetime = get_observation_time(self.event_id)

        if not self.has_default:
            self.theta = 90.0
            self.phi = 0.0
            self.rho600 = 0.0
            self.energy = 0.0
            self.xcore, self.ycore, self.zcore = self.get_center_of_gravity()

        theta_rad = self.theta * DEG_TO_RAD
        phi_rad = self.phi * DEG_TO_RAD

        self.axis = np.array([
            np.sin(theta_rad) * np.cos(phi_rad),
            np.sin(theta_rad) * np.sin(phi_rad),
            np.cos(theta_rad)
        ])

        logging.debug(
            f"[EVENT] Event {self.event_id} with theta = {self.theta} and "
            f"rho600 = {self.rho600} m^-2"
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Event):
            return NotImplemented
        return self.event_id == other.event_id

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, Event):
            return NotImplemented
        return self.event_id < other.event_id

    def get_zenith_error(self) -> float:
        r"""Compute the uncertainty on the zenith angle.

        The uncertainty follows [Lawrence1989]_:

        .. math::

            \sigma_\theta = 2.5\,\sec\theta,

        where :math:`\theta` is zenith angle.

        Returns
        -------
        float
            Zenith uncertainties in degrees.

        References
        ----------
        .. [Lawrence1989] M.A. Lawrence et al.,
            `PRL 63 (1989) 1121
            <https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.63.1121>`__

        """
        return 2.5 / np.cos(self.theta * DEG_TO_RAD)

    def get_center_of_gravity(self) -> np.ndarray:
        """Compute the position of the center of gravity of the event.

        Only stations with a valid density (station.Station.error_code =
        NO_ERROR or SATURATED).

        Returns
        -------
        numpy.ndarray
            Coordinates (x, y, z) of the center of gravity.
        """
        sumx = sumy = sumz = sumw = 0.0

        for station in self.stations:
            if (station.error_code.value < 2) and (station.density > 0.3):
                w = station.density
                sumx += w*station.x
                sumy += w*station.y
                sumz += w*station.z
                sumw += w

        if sumw == 0.0:
            return np.array([0.0, 0.0, 0.0])
        else:
            return np.array([sumx/sumw, sumy/sumw, sumz/sumw])

    def get_station_from_id(self, station_id: int) -> st.Station:
        """Extract a station from its id.

        Parameters
        ----------
        station_id
            Identifier of the station to be extracted.

        Returns
        -------
        :class:`~hpdisplay.station.Station`
        """
        return [
            station for station in self.stations
            if station.station_id == station_id
        ][0]


@total_ordering
@dataclass
class YellowBookEvent:
    r"""Haverah Park event published in the 'Yellow Book' in 1980 [Wada1980]_.

    Events are compared and ordered by
    :py:attr:`~hpdisplay.event.YellowBookEvent.event_id`.

    References
    ----------
    .. [Wada1980] M. Wada, J. Linsley, R.J.O Reid and A.A Watson,
        `Catalogue of the Highest Energy Cosmic Rays
        <https://inspirehep.net/literature/1293873>`__
    """

    #: Identifier of the event.
    #: (See event.Event.event_id for more details.)
    event_id: int
    #: Zenith angle of the shower, in degrees.
    theta: float
    #: Shower size as if the shower were vertical (:math:`\theta=0^\circ`),
    #: in particles per square meters.
    rho_lambda: float
    #: Reconstructed energy of the cosmic-ray, in eV.
    energy: float

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, YellowBookEvent):
            return NotImplemented
        return self.event_id == other.event_id

    def __lt__(self, other: object) -> bool:
        if not isinstance(other, YellowBookEvent):
            return NotImplemented
        return self.event_id < other.event_id


def get_observation_time(event_id: int) -> dt.datetime:
    """Return the time of the observation from its id."""
    # number of minutes since reference_date
    number_of_minutes = (event_id - REFERENCE_ID) / 2

    return REFERENCE_DATE + dt.timedelta(minutes=number_of_minutes)


def get_observation_id(date: dt.datetime) -> int:
    """Return the id from its time of the observation."""
    duration = (date - REFERENCE_DATE).total_seconds()
    number_of_minutes, rest_seconds = divmod(duration, 60)

    # Haverah Park timestamps every half minute.
    if rest_seconds >= 30:
        number_of_minutes += 0.5

    return int(2 * number_of_minutes + REFERENCE_ID)
