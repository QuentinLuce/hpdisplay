from __future__ import annotations

import logging
import numpy as np
from enum import Enum
from typing import Callable
from dataclasses import dataclass, field

import tkinter as tk
from tkinter import ttk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from hpdisplay import ldf
import hpdisplay.geometry as geom
from hpdisplay.event import Event
from hpdisplay.event_reader import process_one_event
from hpdisplay.utils import update_errorbar, resize_figures
from hpdisplay.station import Station, StationError, read_station_file
from hpdisplay.gui import ldf_popup as ldfp


class StationType(Enum):
    """Type of the stations."""

    #: Selected station used for the reconstruction of the LDF.
    SELECTED = "selected"
    #: Saturated station (not used for the reconstruction).
    SATURATED = "saturated"
    #: Station with a density lower than the threshold (not used for the
    #: reconstruction).
    SUBTHRESHOLD = "subthreshold"
    #: Station removed by the user from the reconstruction.
    REMOVED = "removed"


@dataclass
class PlotData:
    """Relevant data for the plot of the lateral profile."""

    #: List of the selected stations.
    stations_selected: list[Station] = field(default_factory=list)
    #: List of the saturated stations.
    stations_saturated: list[Station] = field(default_factory=list)
    #: List of the subthreshold stations.
    stations_subthreshold: list[Station] = field(default_factory=list)
    #: List of the stations removed by the user.
    stations_removed: list[Station] = field(default_factory=list)

    #: Distances used to display the LDF, in meters.
    distances_ldf: list = field(default_factory=list)
    #: Densities used to display the LDF, computed from the default
    #: reconstruction reported in the data file, in particles per
    #: square meter.
    densities_ldf: list = field(default_factory=list)
    #: Reconstructed densities used to display the LDF, in particles
    #: per square meter.
    densities_ldf_reconstructed: list = field(default_factory=list)
    #: Shower size reported in the data file, in particles per square meter.
    rho600: float = 0
    #: Reconstructed shower size, in particles per square meter.
    rho600_reconstructed: float = 0


class PlotModel:
    """Builder of the model to display the lateral profile.

    - Set the fitter of the LDF.
    - Sort the stations by :class:`~hpdisplay.station.StationError`.
    - Compute the distances of the stations from the shower axis after the
      reconstruction by the user.
    - Compute the relevant data for the plot of the stations and of the LDF.

    Attributes
    ----------
    distances_ldf : numpy.ndarray
        Distances from the shower axis used for the display of the LDF,
        in meters.
    ldf_fitter : ~hpdisplay.ldf.LDFFitter
        Fitter of the LDF.
    ldf_reconstructed : bool
        Status of the LDF reconstruction. Default is ``False``.
    """

    def __init__(self) -> None:
        self.distances_ldf = np.linspace(1, 5000)
        self.ldf_fitter = None
        self.ldf_reconstructed = False

    def reset_values(self) -> None:
        """Reset the attributes of `PlotModel`."""
        self.ldf_fitter = None
        self.ldf_reconstructed = False

    def set_ldf_fitter(self, event: Event) -> ldf.LDFFitter:
        """Define a fitter of the LDF with the default options.

        Parameters
        ----------
        event
            Event to be displayed.

        Returns
        -------
        ldf.LDFFitter
            :class:`~hpdisplay.ldf.LDFFitter` with the default options and
            model.
        """
        ldf_options = ldf.LDFOptions()
        ldf_model = ldf.LDFModel(event, ldf_options.density_threshold)

        return ldf.LDFFitter(
            event,
            ldf_options,
            ldf_model
        )

    def set_reconstruction(
        self,
        event: Event,
        ldf_fitter: ldf.LDFFitter | None = None
    ) -> ldf.LDFFitter:
        """Define the reconstruction and get the reconstructed data.

        If no :class:`~hpdisplay.ldf.LDFFitter` is provided, create a
        default one with :func:`set_ldf_fitter`.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF. Default is ``None``.

        Returns
        -------
        ~hpdisplay.ldf.LDFFitter
        """
        if ldf_fitter is None:
            if self.ldf_fitter is None:
                # Condiftion added to avoid the recomputation of the fitter
                # in case of a refresh of the plot after a station selection.
                self.ldf_fitter = self.set_ldf_fitter(event)

            self.sort_data(event, self.ldf_fitter)
            self.set_ldf_data(self.ldf_fitter)
        else:
            self.ldf_fitter = ldf_fitter
            self.ldf_reconstructed = True
            self.sort_data(event, self.ldf_fitter)
            self.compute_reconstructed_distances(event, self.ldf_fitter)
            self.set_ldf_data(self.ldf_fitter)

        return self.ldf_fitter

    def sort_data(self, event: Event, ldf_fitter: ldf.LDFFitter) -> None:
        """Sort the stations in selected, subthreshold or saturated or removed.

        Reset :class:`PlotData` before sorting the stations.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF.
        """
        self.plot_data = PlotData()

        for station in event.stations:

            if (
                station.error_code is StationError.NO_ERROR
                and station.density > ldf_fitter.ldf_options.density_threshold
            ):
                self.plot_data.stations_selected.append(station)
            elif (
                station.error_code is StationError.NO_ERROR
                and station.density > 0
            ):
                self.plot_data.stations_subthreshold.append(station)
            elif station.error_code is StationError.SATURATED:
                self.plot_data.stations_saturated.append(station)
            elif station.error_code is StationError.REMOVED_BY_USER:
                self.plot_data.stations_removed.append(station)
            else:
                continue

    def get_plot_data(
        self,
        station_type: StationType,
        ldf_reconstructed: bool = False
    ) -> tuple[list[float], list[float], list[float], list[int]]:
        """Get the data of the requested type of stations.

        Parameters
        ----------
        station_type
            Type of stations from which to extract the data.
        ldf_reconstructed
            Status of the LDF reconstruction. Default is ``False``.

        Returns
        -------
        tuple[list[float], list[float], list[float], list[int]]
            Distances, densities, density uncertainties and IDs of the
            requested stations.
        """
        match station_type:
            case StationType.SELECTED:
                stations = self.plot_data.stations_selected
            case StationType.SATURATED:
                stations = self.plot_data.stations_saturated
            case StationType.SUBTHRESHOLD:
                stations = self.plot_data.stations_subthreshold
            case StationType.REMOVED:
                stations = self.plot_data.stations_removed

        distances, densities, densities_error, ids = [], [], [], []
        for station in stations:
            distance = station.distance_reconstructed\
                if ldf_reconstructed else station.distance
            distances.append(np.log10(distance))
            densities.append(np.log10(station.density))
            densities_error.append(
                station.density_error / (station.density * np.log(10))
            )
            ids.append(station.station_id)

        return distances, densities, densities_error, ids

    def compute_reconstructed_distances(
        self,
        event: Event,
        ldf_fitter: ldf.LDFFitter
    ) -> None:  # to be improved
        """Compute the reconstructed distances from the fitter of the LDF.

        Store the reconstructed distances in
        :attr:`~hpdisplay.station.Station.distance_reconstructed`.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF.
        """
        model = ldf_fitter.ldf_model

        core = np.array(
            [model.xcore.value, model.ycore.value, model.zcore.value]
        )

        for station in event.stations:

            coordinates = np.array([station.x, station.y, station.z])

            if ldf_fitter.ldf_options.fit_plane is ldf.FitPlane.SHOWER:
                position = geom.get_shower_plane_coordinates(
                    coordinates,
                    ldf_fitter.ldf_model.reference_position,
                    ldf_fitter.ldf_data.rotation_matrix
                )
                station.distance_reconstructed =\
                    geom.get_norm(position - core)
            else:
                position = geom.get_shower_plane_coordinates(
                    coordinates,
                    core,
                    ldf_fitter.ldf_data.rotation_matrix
                )
                station.distance_reconstructed = geom.get_norm(position)

    def set_ldf_data(
        self,
        ldf_fitter: ldf.LDFFitter,
    ) -> None:
        """Compute the data for the display of the LDF.

        Parameters
        ----------
        ldf_fitter
            Fitter of the LDF.
        """
        model = ldf_fitter.ldf_model
        options = ldf_fitter.ldf_options

        self.plot_data.distances_ldf = self.distances_ldf

        if self.ldf_reconstructed:
            if options.normalization_to_fit is ldf.Normalization.RHO600:
                self.plot_data.densities_ldf_reconstructed =\
                    model.rho600.value\
                    * model.normalized_shape(
                        model.eta.value, self.distances_ldf
                    )
            else:
                self.plot_data.densities_ldf_reconstructed =\
                    model.k.value\
                    * model.shape(model.eta.value, self.distances_ldf)

            self.plot_data.rho600_reconstructed = np.log10(model.rho600.value)

        else:
            self.plot_data.densities_ldf =\
                model.k.value\
                * model.shape(model.eta.value, self.distances_ldf)
            self.plot_data.rho600 = np.log10(model.rho600.value)


class LDFPlot:
    """Interface for the display of the lateral profile.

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
    ldf_popup : ~hpdisplay.gui.ldf_popup.LDFPopUpFrame or None
        Popup window of the LDF reconstruction. Default is ``None``.
    ldf_reconstructed : bool
        Status of the LDF reconstruction. Default is ``False``.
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
        self.ldf_popup = None
        self.ldf_reconstructed = False
        self.drawings_popup = None

    def create_artists(self) -> None:
        """Create the required matplotlib artists.

        - plot lines for LDF and reconstructed LDF,
        - plot lines to indicate the value of the shower size
          :attr:`~plot_model.plot_data.rho600` or
          :attr:`~plot_model.plot_data.rho600_reconstructed`,
        - errorbars for the saturated, selected and subthreshold stations,
        - same errorbars for the reconstruction performed by the user,
        - annotate artist to display the ID of a station,
        - dictionary of all the annotable artists.
        """
        self.ldf_line = self.axes.plot(
            [], [],
            color='red'
        )
        self.ldf_line_reconstructed = self.axes.plot(
            [], [],
            color='red'
        )

        self.rho600_xline = self.axes.plot(
            [], [],
            color="red",
            linestyle="dotted",
            visible=False
        )

        self.rho600_yline = self.axes.plot(
            [], [],
            color="red",
            linestyle="dotted",
            visible=False
        )

        self.ldf_saturated = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="^",
            color="red",
            ecolor="red",
            label="saturated"
        )
        self.ldf_selected = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="black",
            ecolor="black",
            label="selected"
        )
        self.ldf_subthreshold = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="v",
            color="green",
            ecolor="green",
            label="subthreshold"
        )
        self.ldf_removed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="X",
            color="gray",
            ecolor="gray",
            label="removed"
        )

        self.ldf_saturated_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="^",
            color="red",
            ecolor="red",
            label="saturated"
        )
        self.ldf_selected_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="o",
            color="black",
            ecolor="black",
            label="selected"
        )
        self.ldf_subthreshold_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="v",
            color="green",
            ecolor="green",
            label="subthreshold"
        )
        self.ldf_removed_reconstructed = self.axes.errorbar(
            [], [],
            yerr=[],
            fmt="X",
            color="gray",
            ecolor="gray",
            label="removed"
        )

        self.artists = [
            self.ldf_line,
            self.ldf_line_reconstructed,
            self.ldf_saturated,
            self.ldf_selected,
            self.ldf_subthreshold,
            self.ldf_removed,
            self.ldf_saturated_reconstructed,
            self.ldf_selected_reconstructed,
            self.ldf_subthreshold_reconstructed,
            self.ldf_removed_reconstructed
        ]

    def set_points(
        self,
        errorbar: matplotlib.container.ErrorbarContainer,
        station_type: StationType
    ) -> None:
        """Update the errorbar and annotation of a specified type of stations.

        Parameters
        ----------
        errorbar
            Errorbar of the type of stations to updated.
        station_type
            Type of the stations.
        """
        distances, densities, densities_error, ids =\
            self.plot_model.get_plot_data(station_type, self.ldf_reconstructed)
        update_errorbar(
            errorbar,
            distances,
            densities,
            densities_error
        )
        if self.annotation_artists_dict is not None:
            self.annotation_artists_dict[errorbar].station_ids = ids

    def draw_data_points(self) -> None:
        """Set the errorbars for the default reconstruction."""
        self.set_points(self.ldf_saturated, StationType.SATURATED)
        self.set_points(self.ldf_subthreshold, StationType.SUBTHRESHOLD)
        self.set_points(self.ldf_removed, StationType.REMOVED)
        self.set_points(self.ldf_selected, StationType.SELECTED)

    def draw_data_points_reconstructed(self) -> None:
        """Set the errorbars for the user reconstruction.

        Modify the marker style of the errorbars of the default reconstruction.
        """
        self.set_points(
            self.ldf_saturated_reconstructed, StationType.SATURATED
        )
        self.set_points(
            self.ldf_subthreshold_reconstructed, StationType.SUBTHRESHOLD
        )
        self.set_points(self.ldf_removed_reconstructed, StationType.REMOVED)
        self.set_points(self.ldf_selected_reconstructed, StationType.SELECTED)

        self.ldf_saturated.lines[0].set_markerfacecolor('none')
        self.ldf_selected.lines[0].set_markerfacecolor('none')
        self.ldf_subthreshold.lines[0].set_markerfacecolor('none')
        self.ldf_removed.lines[0].set_markerfacecolor('none')

    def draw_ldf(self) -> None:
        """Set the data of the plot lines of the LDF."""
        if self.ldf_reconstructed:
            self.ldf_line_reconstructed[0].set_data(
                np.log10(self.plot_model.plot_data.distances_ldf),
                np.log10(self.plot_model.plot_data.densities_ldf_reconstructed)
            )
            self.ldf_line[0].set_linestyle('dotted')
        else:
            if self.event.has_default is False:
                logging.info("[EVT] No default reconstruction.")
            elif self.event.theta > 60:
                logging.info(
                    "[EVT] \u03b8 > 60\u00b0: "
                    "too horizontal event, no default LDF."
                )
            else:
                self.ldf_line[0].set_data(
                    np.log10(self.plot_model.plot_data.distances_ldf),
                    np.log10(self.plot_model.plot_data.densities_ldf)
                )

    def draw_rho600(self) -> None:
        r"""Set the data of the plot lines of the shower size.

        The value of :attr:`~plot_model.plot_data.rho600_reconstructed` or
        :attr:`~plot_model.plot_data.rho600` is used whether or not a
        reconstruction has been performed by the user.

        If the event has no default reconstruction or a zenith higher than
        :math:`60^\circ`, the lines are not shown if the user has not
        reconstructed the event.
        """
        if self.ldf_reconstructed:
            self.rho600_xline[0].set_data(
                [self.axes.get_xlim()[0], np.log10(600)],
                [self.plot_model.plot_data.rho600_reconstructed,
                    self.plot_model.plot_data.rho600_reconstructed]
            )
            self.rho600_yline[0].set_data(
                [np.log10(600), np.log10(600)],
                [self.axes.get_ylim()[0],
                    self.plot_model.plot_data.rho600_reconstructed]
            )
        else:
            if (self.event.theta > 60) or (self.event.has_default is False):
                return

            self.rho600_xline[0].set_data(
                [self.axes.get_xlim()[0], np.log10(600)],
                [self.plot_model.plot_data.rho600,
                    self.plot_model.plot_data.rho600]
            )
            self.rho600_yline[0].set_data(
                [np.log10(600), np.log10(600)],
                [self.axes.get_ylim()[0], self.plot_model.plot_data.rho600]
            )

    def set_drawings_window(self) -> None:
        """Open a popup window to control the visibility of the artists.

        The following options are available:

        - Show or hide the shower size.
        - Show or hide stations removed by the user.
        - Show or hide saturated stations.
        - Show or hide subthreshold stations.
        - Show or hide the LDF lines (default and reconstructed).
        - Show or hide the stations with the default reconstruction if the
          event has been reconstructed by the user.
        """
        self.drawings_popup = tk.Toplevel()
        self.drawings_popup.title("")
        row_index = 0

        label_title = tk.Label(
            self.drawings_popup,
            text=f"LDF plot: drawings set-up",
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

        self.check_var_show_rho600 = tk.BooleanVar(value=False)
        check_button_show_rho600 = ttk.Checkbutton(
            self.drawings_popup,
            text="Show \u03c1(600)",
            variable=self.check_var_show_rho600,
            command=self.show_rho600
        )
        check_button_show_rho600.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_removed = tk.BooleanVar(value=True)
        self.check_button_show_removed = ttk.Checkbutton(
            self.drawings_popup,
            text="Show removed stations",
            variable=self.check_var_show_removed,
            command=self.show_removed
        )
        self.check_button_show_removed.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_saturated = tk.BooleanVar(value=True)
        check_button_show_saturated = ttk.Checkbutton(
            self.drawings_popup,
            text="Show saturated stations",
            variable=self.check_var_show_saturated,
            command=self.show_saturated
        )
        check_button_show_saturated.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_subthreshold = tk.BooleanVar(value=True)
        check_button_show_subthreshold = ttk.Checkbutton(
            self.drawings_popup,
            text="Show sub-threshold stations",
            variable=self.check_var_show_subthreshold,
            command=self.show_subthreshold
        )
        check_button_show_subthreshold.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_ldf = tk.BooleanVar(value=True)
        check_button_show_ldf = ttk.Checkbutton(
            self.drawings_popup,
            text="Show LDF",
            variable=self.check_var_show_ldf,
            command=self.show_ldf
        )
        check_button_show_ldf.grid(row=row_index, **kwargs)
        row_index += 1

        self.check_var_show_default_reconstruction = tk.BooleanVar(value=True)
        self.check_button_show_default_reconstruction = ttk.Checkbutton(
            self.drawings_popup,
            text="Show results from MR file parameters",
            variable=self.check_var_show_default_reconstruction,
            command=self.show_default_reconstruction
        )
        self.check_button_show_default_reconstruction.grid(
            row=row_index, **kwargs
        )
        row_index += 1

    def show_rho600(self, plot_view: str = "LDF") -> None:
        """Configure the visibility of the lines shower size.

        Parameters
        ----------
        plot_view
            Current view in :class:`~hpdisplay.gui.reconstruction_plots`.
        """
        if plot_view == "LDF":
            visible = self.check_var_show_rho600.get()
        else:
            visible = False
            self.check_var_show_rho600.set(False)

        self.rho600_xline[0].set_visible(visible)
        self.rho600_yline[0].set_visible(visible)

        self.canvas.draw_idle()

    def show_removed(self) -> None:
        """Configure the visibility of the removed stations."""
        visible = self.check_var_show_removed.get()

        self.ldf_removed.lines[0].set_visible(visible)
        self.ldf_removed.lines[2][0].set_visible(visible)
        self.ldf_removed_reconstructed.lines[0].set_visible(visible)
        self.ldf_removed_reconstructed.lines[2][0].set_visible(visible)

        self.canvas.draw_idle()

    def show_saturated(self) -> None:
        """Configure the visibility of the saturated stations."""
        visible = self.check_var_show_saturated.get()

        self.ldf_saturated.lines[0].set_visible(visible)
        self.ldf_saturated.lines[2][0].set_visible(visible)
        self.ldf_saturated_reconstructed.lines[0].set_visible(visible)
        self.ldf_saturated_reconstructed.lines[2][0].set_visible(visible)

        self.canvas.draw_idle()

    def show_subthreshold(self) -> None:
        """Configure the visibility of the subthreshold stations."""
        visible = self.check_var_show_subthreshold.get()

        self.ldf_subthreshold.lines[0].set_visible(visible)
        self.ldf_subthreshold.lines[2][0].set_visible(visible)
        self.ldf_subthreshold_reconstructed.lines[0].set_visible(visible)
        self.ldf_subthreshold_reconstructed.lines[2][0].set_visible(visible)

        self.canvas.draw_idle()

    def show_ldf(self) -> None:
        """Configure the visibility of the LDF lines."""
        visible = self.check_var_show_ldf.get()

        if self.event.has_default:
            self.ldf_line[0].set_visible(visible)
        else:
            self.ldf_line[0].set_visible(False)
        self.ldf_line_reconstructed[0].set_visible(visible)

        self.canvas.draw_idle()

    def show_default_reconstruction(self) -> None:
        """Configure the visibility of the artists of default reconstruction.

        Notes
        -----
        It needs to be optimized when a reconstruction is performed by the
        user and with the switch of the view to "TIME" in
        :class:`~hpdisplay.gui.reconstruction_plots`.
        """
        if self.ldf_reconstructed:
            visible = self.check_var_show_default_reconstruction.get()
        else:
            logging.info("No other reconstruction to displayed.")
            self.check_var_show_default_reconstruction.set(True)
            visible = True

        self.ldf_saturated.lines[0].set_visible(visible)
        self.ldf_saturated.lines[2][0].set_visible(visible)
        self.ldf_selected.lines[0].set_visible(visible)
        self.ldf_selected.lines[2][0].set_visible(visible)
        self.ldf_subthreshold.lines[0].set_visible(visible)
        self.ldf_subthreshold.lines[2][0].set_visible(visible)
        self.ldf_removed.lines[0].set_visible(visible)
        self.ldf_removed.lines[2][0].set_visible(visible)

        if self.event.has_default:
            self.ldf_line[0].set_visible(visible)
        else:
            self.ldf_line[0].set_visible(False)

        self.canvas.draw_idle()

    def popup_ldf(self) -> None:
        r"""Open a popup window to configure and do the LDF reconstruction.

        Notes
        -----
        It opens a messagebox in case of an event without a default
        reconstruction or a initial zenith :math:`\theta > 60^\circ` to inform
        the user that the reconstruction might be uncertain.
        """
        if self.event.theta < 60 and self.event.has_default:
            proceed = True
        else:
            # or deacitvate the pop up button?
            # tk.messagebox.showerror(
            #     f"Event {self.event.event_id}",
            #     f"\u03b8 > 60\u00b0: no ldf reconstruction available"
            # )
            if self.event.has_default:
                proceed = tk.messagebox.askyesno(
                    f"Event {self.event.event_id}",
                    f"\u03b8 > 60\u00b0: do you want to proceed with the "
                    f"reconstruction?",
                )
            else:
                proceed = tk.messagebox.askyesno(
                    f"Event {self.event.event_id}",
                    f"No default value, so unknown arrival direction:\n"
                    f"do you want to proceed with the reconstruction?"
                )

        if not proceed:
            return

        window = tk.Toplevel()
        window.wm_title("Reconstruction of the LDF")

        self.ldf_popup = ldfp.LDFPopUpFrame(
            event=self.event,
            master=window,
            ldf_options=self.plot_model.ldf_fitter.ldf_options,
            ldf_model=self.plot_model.ldf_fitter.ldf_model,
            on_fit_finished=self.on_fit_finished
        )

    def update_ldf_popup(self) -> None:
        """Update the pop-up window."""
        if self.ldf_popup is None:
            return

        self.ldf_popup.update_popup(
            self.event,
            self.plot_model.ldf_fitter.ldf_options,
            self.plot_model.ldf_fitter.ldf_model
        )


###############################################################################
###############################################################################
def _on_fit_finished():
    """Pass as the reconstruction is performed elsewhere."""
    pass


def main(do_the_fit: bool = False) -> None:
    """Test of the module 'ldf_plot.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - maps")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    ldf_options = ldf.LDFOptions()
    ldf_model = ldf.LDFModel(hpevent, ldf_options.density_threshold)
    ldf_fitter = ldf.LDFFitter(hpevent, ldf_options, ldf_model)

    figure, axes = plt.subplots(figsize=(8, 5))
    plt.subplots_adjust(bottom=0.2, top=0.92, left=0.15, right=0.96)
    axes.set_xlabel('lg(r / m)')
    axes.set_ylabel(r'lg($\rho$ / m$^{-2}$)')
    canvas = FigureCanvasTkAgg(figure, master=window)
    canvas.get_tk_widget().grid(row=0, column=0, sticky="nsew")
    window.bind(
        "<Configure>",
        lambda evt: resize_figures(evt, figure, canvas)
    )

    ldf_plot = LDFPlot(hpevent, axes, canvas, _on_fit_finished)
    ldf_plot.create_artists()

    if do_the_fit:
        ldf_fitter.run_minimization()
        ldf_plot.ldf_reconstructed = True
        ldf_plot.plot_model.set_reconstruction(hpevent, ldf_fitter)
        ldf_plot.draw_data_points_reconstructed()
    else:
        ldf_plot.plot_model.set_reconstruction(hpevent)
        ldf_plot.draw_data_points()

    ldf_plot.draw_ldf()

    axes.relim(True)
    axes.autoscale_view()
    canvas.draw_idle()

    window.mainloop()


if __name__ == "__main__":
    main()
