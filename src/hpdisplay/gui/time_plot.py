from __future__ import annotations

import numpy as np
from enum import Enum
from dataclasses import dataclass, field
from typing import Callable

import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from hpdisplay.event import Event
from hpdisplay import arrival_direction as ad
from hpdisplay.gui import geometry_popup as geomp
from hpdisplay.event_reader import process_one_event
from hpdisplay.utils import update_errorbar, resize_figures
from hpdisplay.station import Station, StationError, read_station_file


class StationType(Enum):
    """Type of the stations."""

    #: Selected station used for the reconstruction of arrival direction.
    SELECTED = "selected"
    #: Station removed by the user from the reconstruction.
    REMOVED = "removed"


@dataclass
class PlotData:
    """Relevant data for the plot of the time profile."""

    #: List of the selected stations.
    stations_time: list[Station] = field(default_factory=list)
    #: List of the stations removed by the user.
    stations_time_removed: list[Station] = field(default_factory=list)

    #: Expected times of the shower front from the default reconstruction,
    #: in microseconds.
    expected_time: list[float] = field(default_factory=list)
    #: Expected times of the shower front from the reconstruction of the user,
    #: in microseconds.
    reconstructed_time: list[float] = field(default_factory=list)


class PlotModel:
    """Builder of the model to display the lateral profile.

    Attributes
    ----------
    geom_fitter : ~hpdisplay.arrival_direction.GeometryFitter
        Fitter of the arrival direction. Default is ``None``.
    time_reconstructed
        Status of the reconstruction of the arrival direction.
        Default is ``False``.
    station_ref : ~hpdisplay.station.Station
        Station to use as the reference point in time and space.
    """

    def __init__(self) -> None:
        self.geom_fitter = None
        self.time_reconstructed = False
        self.station_ref = None

    def reset_values(self) -> None:
        """Reset the attributes of `PlotModel`."""
        self.geom_fitter = None
        self.time_reconstructed = False
        self.station_ref = None

    def set_geometry_fitter(self, event: Event) -> ad.GeometryFitter:
        """Define a fitter for the arrival direction with the default options.

        Parameters
        ----------
        event
            Event to display.

        Returns
        -------
        ~hpdisplay.arrival_direction.GeometryFitter
        """
        geom_model = ad.GeometryModel(event)
        geom_options = ad.GeometryOptions(geom_model.stations[0])

        return ad.GeometryFitter(
            event,
            geom_options,
            geom_model
        )

    def set_reconstruction(
        self,
        event: Event,
        geom_fitter: ad.GeometryFitter | None = None
    ) -> ad.GeometryFitter:
        """Define the reconstruction and sort the data.

        If no :class:`~hpdisplay.arrival_direction.GeometryFitter` is
        provided, create a default one with :func:`set_geom_fitter`.

        Parameters
        ----------
        event
            Event to be displayed.
        geom_fitter
            Fitter of the arrival direction. Default is ``None``.

        Returns
        -------
        ~hpdisplay.arrival_direction.GeometryFitter
        """
        if geom_fitter is None:
            if self.geom_fitter is None:
                # Condiftion added to avoid the recomputation of the fitter
                # in case of a refresh of the plot after a station selection.
                self.geom_fitter = self.set_geometry_fitter(event)
        else:
            self.geom_fitter = geom_fitter
            self.time_reconstructed = True

        self.sort_data(event)

        return self.geom_fitter

    def sort_data(self, event: Event) -> None:
        """Sort the stations in selected or removed lists.

        Reset :class:`PlotData` before sorting the stations.

        Parameters
        ----------
        event
            Event to be displayed.
        """
        self.plot_data = PlotData()

        for station in event.stations:

            if station.time not in ad.ERROR_TIME:
                if station.error_code is StationError.NO_ERROR:
                    self.plot_data.stations_time.append(station)
                elif station.error_code is StationError.REMOVED_BY_USER:
                    self.plot_data.stations_time_removed.append(station)
                else:
                    continue

    def get_time_data(
        self, event: Event,
        station_type: StationType = StationType.SELECTED
    ) -> tuple[list[float], list[float], list[float], list[int]]:
        """Get the data of the requested type of stations.

        Parameters
        ----------
        station_type
            Type of stations from which to extract the data.

        Returns
        -------
        tuple[list[float], list[float], list[float], list[int]]
            Projections, times, time uncertainties and IDs of the
            requested stations.
        """
        match station_type:
            case StationType.SELECTED:
                stations = self.plot_data.stations_time
            case StationType.REMOVED:
                stations = self.plot_data.stations_time_removed

        if not stations:
            return [], [], [], []

        stations = sorted(stations, key=lambda x: x.time)

        if station_type is StationType.SELECTED:
            self.station_ref = stations[0]

        projections, times, times_error, ids = [], [], [], []
        for station in stations:
            dx = station.x - self.station_ref.x
            dy = station.y - self.station_ref.y
            dz = station.z - self.station_ref.z

            if self.time_reconstructed:
                u = self.geom_fitter.geom_model.u.value
                v = self.geom_fitter.geom_model.v.value
                w = np.sqrt(1.0 - u**2 - v**2)
                projection = dx * v + dy * u + dz * w
            else:
                projection =\
                    dx * event.axis[1]\
                    + dy * event.axis[0]\
                    + dz * event.axis[2]
            projections.append(projection)

            times.append(station.time - self.station_ref.time)
            times_error.append(station.time_error)
            ids.append(station.station_id)

        return projections, times, times_error, ids

    def get_time_model(self) -> None:
        """Compute the data for the display of time model."""
        self.time_model = self.geom_fitter.geom_model

        # self.time_model.estimate_arrival_direction()

        stations = self.plot_data.stations_time
        stations = sorted(stations, key=lambda x: x.time)

        u = self.time_model.u.value
        v = self.time_model.v.value
        w = np.sqrt(1.0 - u**2 - v**2)
        curvature = self.time_model.curvature.value

        projections, times, ids = [], [], []
        for station in stations:
            dt, dx, dy, dz = self.time_model.stations_differences(
                self.station_ref, station
            )

            # To recover HP published results, u is associated with northing/y
            # and v is associated with easting/x, so this choice for the
            # projection.
            projection = dx * v + dy * u + dz * w
            projections.append(projection)

            time = self.time_model.get_expected_times(
                projection,
                station.distance,
                self.geom_fitter.geom_options.front_shape,
                curvature
            )

            times.append(time)
            ids.append(station.station_id)

        return projections, times, ids


class TimePlot:
    """Interface for the display of the time profile.

    Parameters
    ----------
    event
        Event to be displayed.
    axes
        Subplot where to plot the artists.
    canvas
        Tkinter window of the matplotlib figure.
    annotation_artists_dict
        Dictionary for the annotations of the ID of stations.
    on_fit_finished
        Function defining what to do after a successful reconstruction.

    Attributes
    ----------
    event : Event
        Reference to the event to be displayed.
    axes : matplotlib.axes._axes.Axes
        Reference to the subplot where to plot the artists.
    canvas : matplotlib.backends.backend_tkagg.FigureCanvasTkAgg
        Reference to the Tkinter window of the matplotlib figure.
    annotation_artists_dict : dict
        Reference to the dictionary for the annotations of the ID of stations.
    on_fit_finished : Callable
        Reference to the function defining what to do after a successful
        reconstruction.
    plot_model : PlotModel
        Builder of the model to display the lateral profile.
    geom_popup : ~hpdisplay.gui.geometry_popup.GeometryPopUpFrame or None
        Popup window of the reconstruction of the arrival direction.
        Default is ``None``.
    time_reconstructed : bool
        Status of the reconstruction of the arrival direction.
        Default is ``False``.
    drawings_popup : tkinter.Toplevel
        Popup window of the drawings options of the lateral profile.
    """

    def __init__(
        self,
        event: Event,
        axes: matplotlib.axes._axes.Axes,
        canvas: matplotlib.backends.backend_tkagg.FigureCanvasTkAgg,
        on_fit_finished: Callable,
        annotation_artists_dict: dict | None = None
    ) -> None:

        self.event = event
        self.axes = axes
        self.canvas = canvas
        self.annotation_artists_dict = annotation_artists_dict
        self.on_fit_finished = on_fit_finished

        self.plot_model = PlotModel()
        self.geom_popup = None
        self.time_reconstructed = False
        self.drawings_popup = None

    def create_artists(self):
        """Create the required matplotlib artists.

        - errorbars for the times of selected and removed stations,
        - errorbars for the times of the model,
        - same errorbars (selected, removed and expected) for the
          reconstruction performed by the user,
        - annotate artist to display the ID of a station,
        - dictionary of all the annotable artists.
        """
        self.selected_time_plot = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="black",
            ecolor="black",
            label="measured time"
        )

        self.removed_time_plot = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="x",
            color="gray",
            ecolor="gray",
            label="removed time"
        )

        self.expected_time_plot = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="red",
            ecolor="red",
            label="expected time from default reconstruction",
            alpha=0.7
        )

        self.selected_time_plot_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="black",
            ecolor="black",
            label="measured time after reconstruction"
        )

        self.expected_time_plot_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="red",
            ecolor="red",
            label="expected time from reconstruction",
            alpha=0.7
        )

        self.artists = [
            self.selected_time_plot,
            self.removed_time_plot,
            self.expected_time_plot,
            self.selected_time_plot_reconstructed,
            self.expected_time_plot_reconstructed
        ]

    def draw_time(self) -> None:
        """Set the errorbars and annotations for the default reconstruction.

        Notes
        -----
        Need to be optimized.
        """
        projections, times, times_error, ids = self.plot_model.get_time_data(
            self.event, StationType.SELECTED
        )
        update_errorbar(
            self.selected_time_plot,
            projections,
            times,
            times_error
        )
        if self.annotation_artists_dict is not None:
            self.annotation_artists_dict[
                self.selected_time_plot
            ].station_ids = ids

        projections, times, times_error, ids = self.plot_model.get_time_data(
            self.event, StationType.REMOVED
        )
        update_errorbar(
            self.removed_time_plot,
            projections,
            times,
            times_error
        )
        if self.annotation_artists_dict is not None:
            self.annotation_artists_dict[
                self.removed_time_plot
            ].station_ids = ids

        if self.event.has_default:
            projections, times, ids = self.plot_model.get_time_model()
            update_errorbar(
                self.expected_time_plot,
                projections,
                times
            )
            if self.annotation_artists_dict is not None:
                self.annotation_artists_dict[
                    self.expected_time_plot
                ].station_ids = ids

    def draw_reconstructed_time(self) -> None:
        """Set the errorbars and annotations for the default reconstruction.

        Modify the marker style of the errorbars of the default reconstruction.
        """
        projections, times, times_error, ids = self.plot_model.get_time_data(
            self.event, StationType.SELECTED
        )
        update_errorbar(
            self.selected_time_plot_reconstructed,
            projections,
            times,
            times_error
        )
        if self.annotation_artists_dict is not None:
            self.annotation_artists_dict[
                self.selected_time_plot_reconstructed
            ].station_ids = ids

        projections, times, ids = self.plot_model.get_time_model()
        update_errorbar(
            self.expected_time_plot_reconstructed,
            projections,
            times
        )
        if self.annotation_artists_dict is not None:
            self.annotation_artists_dict[
                self.expected_time_plot_reconstructed
            ].station_ids = ids

        self.selected_time_plot.lines[0].set_markerfacecolor('none')
        self.expected_time_plot.lines[0].set_markerfacecolor('none')
        self.removed_time_plot.lines[0].set_markerfacecolor('none')

    def set_drawings_window(self) -> None:
        """Open a popup window to control the visibility of the artists.

        The following options are available:

        - Show or hide stations removed by the user.
        - Show or hide default reconstruction if the event has been
          reconstructed by the user.
        - Show or hide expected times.
        """
        self.drawings_popup = tk.Toplevel()
        self.drawings_popup.title("")
        row_index = 0

        label_title = tk.Label(
            self.drawings_popup,
            text=f"Time plot: drawings set-up",
            font='Helvetica 10 bold'
        )
        label_title.grid(row=row_index, column=0, columnspan=3, sticky="ew")
        row_index += 1

        kwargs = {
            "column": 0,
            "columnspan": 2,
            "padx": 5,
            "pady": 5,
            "sticky": "w"
        }

        self.check_var_show_removed = tk.BooleanVar(value=True)
        self.check_button_show_removed = ttk.Checkbutton(
            self.drawings_popup,
            text="Show removed stations",
            variable=self.check_var_show_removed,
            command=self.show_removed
        )
        self.check_button_show_removed.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_default_times = tk.BooleanVar(value=True)
        self.check_button_show_default_times = ttk.Checkbutton(
            self.drawings_popup,
            text="Show time(s) from MR file parameters",
            variable=self.check_var_show_default_times,
            command=self.show_default_times
        )
        self.check_button_show_default_times.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_expected_times = tk.BooleanVar(value=True)
        self.check_button_show_expected_times = ttk.Checkbutton(
            self.drawings_popup,
            text="Show expected time(s)",
            variable=self.check_var_show_expected_times,
            command=self.show_expected_times
        )
        self.check_button_show_expected_times.grid(row=row_index, **kwargs)
        row_index += 1

    def show_removed(self) -> None:
        """Configure the visibility of the removed stations."""
        visible = self.check_var_show_removed.get()

        self.removed_time_plot.lines[0].set_visible(visible)
        self.removed_time_plot.lines[2][0].set_visible(visible)

        self.canvas.draw_idle()

    def show_default_times(self) -> None:
        """Configure the visibility of the default reconstruction."""
        if self.time_reconstructed:
            visible = self.check_var_show_default_times.get()
        else:
            print("No other reconstruction to displayed.")
            self.check_var_show_default_times.set(True)
            visible = True

        self.selected_time_plot.lines[0].set_visible(visible)
        self.selected_time_plot.lines[2][0].set_visible(visible)

        if self.event.has_default:
            self.expected_time_plot.lines[0].set_visible(visible)
            self.expected_time_plot.lines[2][0].set_visible(visible)
        else:
            self.expected_time_plot.lines[0].set_visible(False)
            self.expected_time_plot.lines[2][0].set_visible(False)

        self.canvas.draw_idle()

    def show_expected_times(self) -> None:
        """Configure the visibility of the plot of the expected times."""
        visible = self.check_var_show_expected_times.get()

        if self.event.has_default:
            self.expected_time_plot.lines[0].set_visible(visible)
            self.expected_time_plot.lines[2][0].set_visible(visible)
        else:
            self.expected_time_plot.lines[0].set_visible(False)
            self.expected_time_plot.lines[2][0].set_visible(False)

        self.expected_time_plot_reconstructed.lines[0].set_visible(visible)
        self.expected_time_plot_reconstructed.lines[2][0].set_visible(visible)

        self.canvas.draw_idle()

    def popup_geometry(self) -> None:
        """Open a popup window to configure and do the time reconstruction."""
        window = tk.Toplevel()
        window.wm_title("Reconstruction of the arrival direction")

        self.geom_popup = geomp.GeometryPopUpFrame(
            event=self.event,
            master=window,
            geom_options=self.plot_model.geom_fitter.geom_options,
            geom_model=self.plot_model.geom_fitter.geom_model,
            on_fit_finished=self.on_fit_finished
        )


###############################################################################
###############################################################################
def _on_fit_finished():
    """Pass as the reconstruction is performed elsewhere."""
    pass


def main(do_the_fit: bool = False) -> None:
    """Test of the module 'time_plot.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - maps")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    geom_model = ad.GeometryModel(hpevent)
    geom_options = ad.GeometryOptions(
        reference_station=geom_model.stations[0]
    )
    geom_fitter = ad.GeometryFitter(hpevent, geom_options, geom_model)

    figure, axes = plt.subplots(figsize=(8, 5))
    plt.subplots_adjust(bottom=0.2, top=0.92, left=0.15, right=0.96)
    canvas = FigureCanvasTkAgg(figure, master=window)
    canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
    window.bind(
        "<Configure>",
        lambda evt: resize_figures(evt, figure, canvas)
    )

    time_plot = TimePlot(hpevent, axes, canvas, _on_fit_finished)
    time_plot.create_artists()

    if do_the_fit:
        geom_fitter.run_minimization()
        time_plot.time_reconstructed = True
        time_plot.plot_model.set_reconstruction(hpevent, geom_fitter)
        time_plot.draw_reconstructed_time()
    else:
        time_plot.plot_model.set_reconstruction(hpevent)
        time_plot.draw_time()

    first_id = str(time_plot.plot_model.station_ref.station_id)
    axes.set_xlabel(
        rf"$\hat{{a}}\cdot(\vec{{x}} - "
        rf"\vec{{x}}_\mathrm{{{first_id}}})$ / m"
    )
    axes.set_ylabel(rf'$t - t_\mathrm{{{first_id}}}$ / $\mu s$')
    axes.relim(True)
    axes.autoscale_view()
    canvas.draw_idle()

    window.mainloop()


if __name__ == "__main__":
    main(True)
