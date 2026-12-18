import os
import logging
import numpy as np
import datetime as dt
from typing import NamedTuple
# from typing_extensions import Doc

import hpdisplay.calibration as calib
import hpdisplay.event as evt
import hpdisplay.station as st
from hpdisplay.utils import check_files
from hpdisplay.geometry import get_distance


STATION_LINES = [
    13, 14, 15, 16, 17, 18, 19, 58, 59, 60, 61, 63, 64, 65, 66, 67, 68, 69,
    70, 71, 72, 73, 74, 75, 79, 80, 81, 101, 102, 103, 104, 97, 98, 99, 100,
    95, 91, 89, 92, 96, 83, 85, 86, 109, 108, 107, 106, 112, 110, 111
]

STATION_IDS = [
    'A1', 'A2', 'A3', 'A4', 'A12', 'A13', 'A14', 'B3', 'C1', 'D2', 'F2', 'B1',
    'C3', 'D4', 'E1', 'E2', 'E3', 'E4', 'F1', 'G1', 'G2', 'G3', 'G4', 'H',
    'J', 'K', 'L', 'I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I7', 'I8', 'I9', 'I10',
    'I11', 'I12', 'I13', 'I14', 'I15', 'I16', 'I17', 'I18', 'I19', 'I20',
    'A102', 'A103', 'A104'
]


class ProcessedEvents(NamedTuple):
    """Events processed from a Haverah Park data file."""

    #: Events with a default reconstruction (plus failed ones if
    #: parameter ``keep_failed`` of :func:`~process_haverah_park_file`
    #: is true).
    selected: list[evt.Event]
    #: Identifiers of `selected`.
    selected_id: list[int]
    #: Events without default reconstruction.
    failed: list[evt.Event]
    #: Identifiers of `failed`.
    failed_id: list[int]


def read_yellow_book(
    filename: str
) -> tuple[list[evt.YellowBookEvent], list[int]]:
    r"""Read of the Yellow Book data as published in [Wada1980]_.

    The file is structured as:

        event id, :math:`\theta / ^\circ`, :math:`\rho_\lambda / m^{-2}`,
        :math:`E / 10\, \rm{EeV}`

    Parameters
    ----------
    filename
        Path of the file containing the Yellow Book data.

    Returns
    -------
    yb_events: list[:class:`~hpdisplay.event.YellowBookEvent`]
        List of Yellow Book events.
    yb_events_id: list[int]
        List of the event identifiers.
    """
    check_files(filename)

    yb_events = []
    yb_events_id = []
    with open(filename, 'r') as file:
        for line in file:
            items = line.split()

            event_id = int(items[0])
            if event_id > evt.get_observation_id(
                dt.datetime(1974, 1, 1, 00, 00, 00)
            ):
                yb_events.append(
                    evt.YellowBookEvent(
                        event_id,
                        float(items[1]),
                        float(items[6]),
                        float(items[7]) * 1e19
                    )
                )
                yb_events_id.append(event_id)

    yb_events.sort()
    yb_events_id.sort()

    return yb_events, yb_events_id


def process_event(
    event: list[tuple[str, str]],
    station_positions: list[tuple[str, float, float, float]]
) -> evt.Event:
    r"""Process one event of a data file.

    Parameters
    ----------
    event
        120 lines of data file.
    station_positions
        Positions and areas of the detector stations.
        See :func:`~hpdisplay.station.read_station_file`

    Returns
    -------
    :class:`~hpdisplay.event.Event`
    """
    event_id = int(float(event[0][0]))
    theta = float(event[8][0])
    phi = float(event[9][0])
    ra = float(event[10][0])
    dec = float(event[11][0])
    rho600 = float(event[29][0])
    energy = calib.get_energy(
        rho600,
        theta,
        calib.AttenuationModel["Edge"],
        calib.EnergyModel["Coy"]
    )
    xcore = float(event[31][0])
    ycore = float(event[32][0])
    zcore = float(event[33][0])
    r1 = float(event[48][0])
    r2 = float(event[49][0])
    r3 = float(event[50][0])
    r4 = float(event[51][0])

    if (theta > 0.0) and (theta < 90.0):
        has_default = True
    else:
        has_default = False

    stations = []
    stations_to_check = ['B3', 'C1', 'D2', 'F2']

    for i, station_id in enumerate(STATION_IDS):
        station = st.Station(
            station_id=station_id,
            x=float(station_positions[i][1]),
            y=float(station_positions[i][2]),
            z=float(station_positions[i][3]),
            area=float(station_positions[i][4]),
            density=float(event[STATION_LINES[i]][0]),
            time=float(event[STATION_LINES[i]][1]),
            error_code=st.StationError.NO_ERROR
        )
        # check A12, A13 and A14 -> not always at lines 17, 18 and 19 but at
        # lines 93, 88 and 94.
        if (station.station_id == 'A12') and (station.density == 1000.0):
            station.density = float(event[93][0])

        if (station.station_id == 'A13') and (station.density == 1000.0):
            station.density = float(event[88][0])

        if (station.station_id == 'A14') and (station.density == 1000.0):
            station.density = float(event[94][0])

        if (station_id in stations_to_check) and (
            (event_id >= 16010106) and (event_id <= 16864234)
        ):
            station.density = -100.0
            station.time = -100.0

        stations.append(station)

    hpevent = evt.Event(
        event_id, theta, phi, ra, dec, rho600, energy, xcore, ycore, zcore,
        r1, r2, r3, r4, has_default, stations
    )    

    for station in hpevent.stations:

        position = np.asarray([
            station.x - xcore, station.y - ycore, station.z - zcore 
        ])

        station.distance = get_distance(hpevent.axis, position)
        if station.density == 1000.0:
            if station.distance < 500.:
                # station not operational at the time of observation or
                # saturated?
                station.error_code = st.StationError.SATURATED
            else:
                # station not operational at the time of observation?
                station.error_code = st.StationError.NOT_OPERATIONAL
        if station.density == -100.0:
            # station not working/installed at the time of observation?
            station.error_code = st.StationError.NOT_INSTALLED

        if station.error_code is st.StationError.NO_ERROR:
            station.density_error = station.get_density_error()

    return hpevent


def process_haverah_park_file(
    filename: str,
    station_positions: list[tuple[str, float, float, float]],
    is_year_mode: bool = True,
    keep_failed: bool = False,
) -> ProcessedEvents | None:
    """Process Haverah Park data file.

    Parameters
    ----------
    filename
        Path of the data file.
    station_positions
        Positions and areas of the detector stations.
        See :func:`~hpdisplay.station.read_station_file`
    is_year_mode
        Whether the input file contains the yearly header (121 lines).
        Default = True.
    keep_failed
        Whether events without a default reconstruction should be included
        in the selected events.
        Default = False.

    Returns
    -------
    :class:`ProcessedEvents` or None
        :class:`~hpdisplay.event_reader.ProcessedEvents` is returned if at
        least one event is found in the data file. Return ``None`` otherwise.
    """
    header_lines = 121 if is_year_mode else 0
    event_lines = 120

    logging.info(f"Reading of file: {filename}")

    hpevents_selected = []
    hpevents_selected_id = []
    hpevents_failed = []
    hpevents_failed_id = []
    event = []
    total_events = total_reconstructed = 0

    with open(filename, 'r') as file:
        for i, line in enumerate(file):
            if i < header_lines:
                continue

            items = line.split()
            event.append(items)

            if len(event) == event_lines:
                if float(event[0][0]) > 1e7:
                    hpevent = process_event(event, station_positions)
                    total_events += 1
                    if hpevent.has_default:
                        total_reconstructed += 1
                        hpevents_selected.append(hpevent)
                        hpevents_selected_id.append(hpevent.event_id)
                    else:
                        if keep_failed:
                            hpevents_selected.append(hpevent)
                            hpevents_selected_id.append(hpevent.event_id)
                        else:
                            hpevents_failed.append(hpevent)
                            hpevents_failed_id.append(hpevent.event_id)
                        logging.info(
                            f"Event {hpevent.event_id}: "
                            f"no default reconstruction found."
                        )

                event.clear()

    if total_events == 0:
        logging.warning(f"  No events found in {filename}!")
        return None
    else:
        logging.info(
            f"  --> {total_events} events found "
            f"({(100 * (total_reconstructed / total_events)):.2f}% "
            f"reconstructed)\n"
        )

    processed_event = ProcessedEvents(
        selected=hpevents_selected,
        selected_id=hpevents_selected_id,
        failed=hpevents_failed,
        failed_id=hpevents_failed_id
    )

    return processed_event


def process_one_event(
    filename: str,
    station_positions: list[tuple[str, float, float, float]],
    event_id: int,
    is_year_mode: bool = True,
) -> evt.Event | None:
    """Process one specified event from Haverah Park data file.

    Parameters
    ----------
    filename
        Path of the data file.
    station_positions
        Positions and areas of the detector stations.
        See :func:`~hpdisplay.station.read_station_file`
    event_id
        Identifier of the event to process.
    is_year_mode
        Whether the input file contains the yearly header (121 lines).
        Default = True.

    Returns
    -------
    :class:`~hpdisplay.event.Event` or None
        :class:`~hpdisplay.event.Event` is returned if the specified event
        is found in the data file. Return ``None`` otherwise.
    """
    header_lines = 121 if is_year_mode else 0
    event_lines = 120

    logging.info(f"Reading of file: {filename}")

    event = []

    with open(filename, 'r') as file:
        for i, line in enumerate(file):
            if i < header_lines:
                continue

            items = line.split()
            event.append(items)

            if len(event) == event_lines:
                if float(event[0][0]) > 1e7:
                    hpevent = process_event(event, station_positions)

                    if hpevent.event_id == event_id:
                        logging.info(f"Found event {hpevent.event_id}\n")
                        return hpevent

                event.clear()

    logging.warning(f"Event {event_id} not found in {filename}!\n")
    return None


def read_haverah_park_file(
    filename: str,
    list_ids: list[int],
    is_year_mode: bool = True
) -> list[list[list[str, str]]]:
    """Read Haverah Park data file.

    Use for the extraction of a list of events from data file
    Create a new data file containing only the searched events and print any
    missing events.

    Parameters
    ----------
    filename
        Path of the data file.
    list_ids
        List of event identifiers.
    is_year_mode
        Whether the input file contains the yearly header (121 lines).
        Default = True.

    Returns
    -------
    list[list[list[str, str]]]
        List of events formatted as the Haverah Park data file.
    """
    header_lines = 121 if is_year_mode else 0
    event_lines = 120

    logging.info(f"Reading of file: {filename}")

    hpevents = []
    hpevents_id = []
    event = []

    print(list_ids)

    with open(filename, 'r') as file:
        for i, line in enumerate(file):
            if i < header_lines:
                continue

            items = line.split()
            event.append(items)

            if len(event) == event_lines:
                if float(event[0][0]) > 1e7:
                    event_id = int(float(event[0][0]))
                    if event_id in list_ids:
                        hpevents.append(event)
                        hpevents_id.append(event_id)
                        logging.info(f"- event {event_id} has been found")

                event = []

    missing_events = [
        event_id for event_id in list_ids if event_id not in hpevents_id
    ]
    logging.info(
        f"{len(hpevents)}/{len(list_ids)} events found in {filename}.\n"
        f"Missing events = {missing_events}\n"
    )

    return hpevents


###############################################################################
###############################################################################
def main() -> None:
    """Test of the module 'event_reader.py' with event 17684312."""
    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)

    station_positions = st.read_station_file()
    hpevent = process_one_event(
        filename="../../scripts/event_17684312.txt",
        station_positions=station_positions,
        is_year_mode=False,
        event_id=17684312
    )

if __name__ == "__main__":
    main()
