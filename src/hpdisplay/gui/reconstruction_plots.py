from __future__ import annotations

import numpy as np
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Callable

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from importlib.resources import files

import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)

from hpdisplay.event import Event
from hpdisplay.event_reader import process_one_event
from hpdisplay.utils import update_errorbar, resize_figures
from hpdisplay.station import Station, StationError, read_station_file
from hpdisplay import ldf
from hpdisplay import arrival_direction as ad
from hpdisplay.gui import ldf_plot as ldfplt
from hpdisplay.gui import time_plot as timeplt
from hpdisplay.gui import custom_widgets as cstmwidget
from hpdisplay.gui import station_selection_popup as stsel


class PlotView(Enum):
    """Profile view of the plot: lateral or time."""

    #: Lateral profile.
    LDF = "LDF"
    #: Time profile.
    TIME = "Time plot"


@dataclass
class AnnotationData:
    """Annotation ID of the event to display on plots."""

    #: 2D lines of the errorbars.
    artist: matplotlib.lines.lines2D
    #: Profile to display.
    plot_view: PlotView
    #: List of the IDs. Default is ``[]``.
    station_ids: list[int] = field(default_factory=list[int])


class ReconstructionPlots:
    """Central interface for the display of the lateral and time profile.

    Parameters
    ----------
    rec_frame
        Parent widget.
    ldf_fit_finished
        Function defining what to do after a successful LDF reconstruction.
    geom_fit_finished
        Function defining what to do after a successful time reconstruction.
    selection_finished
        Function defining what to do once the selection is applied.
    highlight_station_on_map
        Function to highlight a station in
        :class:`~hpdisplay,gui.maps.PlotMaps`.

    Attributes
    ----------
    rec_frame : tkinter.Misc
        Reference to the parent widget.
    on_ldf_fit_finished : Callable
        Reference to the function defining what to do after a successful LDF
        reconstruction.
    on_geom_fit_finished : Callable
        Reference to the function defining what to do after a successful time
        reconstruction.
    on_selection_finished : Callable
        Reference to what to do after the selection.
    highlight_station_on_map
        Reference to the highlight function.
    plot_view : PlotView
        Profile to display.
    event
        Event to be displayed.
    """

    def __init__(
        self,
        rec_frame: tk.Misc,
        ldf_fit_finished: Callable | None = None,
        geom_fit_finished: Callable | None = None,
        selection_finished: Callable | None = None,
        highlight_station_on_map: Callable | None = None
    ) -> None:

        self.rec_frame = rec_frame

        if ldf_fit_finished is not None:
            self.on_ldf_fit_finished = ldf_fit_finished
        else:
            self.on_ldf_fit_finished = self._on_ldf_fit_finished

        if geom_fit_finished is not None:
            self.on_geom_fit_finished = geom_fit_finished
        else:
            self.on_geom_fit_finished = self._on_geom_fit_finished

        if selection_finished is not None:
            self.on_selection_finished = selection_finished
        else:
            self.on_selection_finished = self._on_selection_finished

        if highlight_station_on_map is not None:
            self.highlight_station_on_map = highlight_station_on_map
        else:
            self.highlight_station_on_map = lambda *args: None

        self.build_UI()

        self.plot_view = PlotView.LDF
        # self.create_artists()

    def build_UI(self) -> None:
        """Construct the interface to display the LDF or time profile.

        The interface is composed of:

        - a matplotlib figure and axes,
        - a canvas to embed the matplotlib figure into a tkinter window,
        - a frame options,
        - a vertical toolbar with:
            - a button to remove stations from the selection,
            - a button to set the drawings for the profile,
            - a button to perform the reconstruction of the profile
            - a swap button to switch the display the lateral or time profile.
        """
        self.fig_rec, self.ax_rec = plt.subplots(figsize=(8, 5))
        plt.subplots_adjust(bottom=0.2, top=0.92, left=0.15, right=0.96)
        self.fig_rec.canvas.mpl_connect(
            'motion_notify_event', self.show_station_id
        )

        self.rec_frame_options = ttk.Frame(self.rec_frame)
        self.rec_frame_options.grid(row=0, column=0, sticky="ns")
        self.rec_frame_options.rowconfigure(0, weight=1)
        self.rec_frame_options.columnconfigure(0, weight=1)

        self.canvas_rec = FigureCanvasTkAgg(
            self.fig_rec, master=self.rec_frame
        )
        self.canvas_rec.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        self.canvas_rec_toolbar = cstmwidget.VerticalNavigationToolbar2Tk(
            self.canvas_rec,
            self.rec_frame_options
        )
        self.canvas_rec_toolbar.update()
        self.canvas_rec_toolbar.grid(row=0, column=0, sticky="ns")
        self.rec_frame.bind(
            "<Configure>",
            lambda event: resize_figures(
                event, self.fig_rec, self.canvas_rec
            )
        )

        # Station selection button
        remove_image = Image.open(
            files("hpdisplay").joinpath("gui/image/remove_station_logo.png")
        )
        remove_image = remove_image.resize((25, 25))
        self.remove_logo = ImageTk.PhotoImage(remove_image)
        self.remove_plots_button = tk.Button(
            self.rec_frame_options,
            image=self.remove_logo,
            cursor='hand2',
            command=self.select_stations,
            relief=tk.FLAT
        )
        self.remove_plots_button.grid(row=1, column=0, sticky="s")
        self.remove_plots_button_tooltip = cstmwidget.ToolTip(
            self.remove_plots_button,
            "Remove stations"
        )

        # Drawings options button
        drawings_image = Image.open(
            files("hpdisplay").joinpath("gui/image/drawing_options.png")
        )
        drawings_image = drawings_image.resize((25, 25))
        self.drawinfs_logo = ImageTk.PhotoImage(drawings_image)
        self.drawings_button = tk.Button(
            self.rec_frame_options,
            image=self.drawinfs_logo,
            cursor='hand2',
            command=self.set_drawings_window,
            relief=tk.FLAT
        )
        self.drawings_button.grid(row=2, column=0, sticky="s")
        self.drawings_button_tooltip = cstmwidget.ToolTip(
            self.drawings_button,
            "Set drawings"
        )

        # Reconstruction button
        reconstruction_image = Image.open(
            files("hpdisplay").joinpath("gui/image/fit_logo.png")
        )
        reconstruction_image = reconstruction_image.resize((25, 25))
        self.reconstruction_logo = ImageTk.PhotoImage(reconstruction_image)
        self.reconstruction_button = tk.Button(
            self.rec_frame_options,
            image=self.reconstruction_logo,
            cursor='hand2',
            command=self.popup_window,
            relief=tk.FLAT
        )
        self.reconstruction_button.grid(row=3, column=0, sticky="s")
        self.reconstruction_button_tooltip = cstmwidget.ToolTip(
            self.reconstruction_button,
            "Reconstruct the LDF of the current event"
        )

        # Swap button
        swap_image = Image.open(
            files("hpdisplay").joinpath("gui/image/swap.png")
        )
        swap_image = swap_image.resize((25, 25))
        self.swap_logo = ImageTk.PhotoImage(swap_image)
        self.swap_plots_button = tk.Button(
            self.rec_frame_options,
            image=self.swap_logo,
            cursor='hand2',
            command=self.swap_plots,
            relief=tk.FLAT
        )
        self.swap_plots_button.grid(row=4, column=0, sticky="s")
        self.swap_plots_button_tooltip = cstmwidget.ToolTip(
            self.swap_plots_button,
            "Swap timing/ldf plots"
        )

    def initiate_plots(self, event: evt.Event) -> None:
        """Initiate the plots of the profile and set the event to display.

        It creates the objects :class:`~hpdisplay.gui.ldf_plot.LDFPlot` and
        :class:`~hpdisplay.gui.time_plot.TinePlot`, with the dictionary of
        all the artists, before setting both reconstructions.

        Parameters
        ----------
        event
            Event to display.
        """
        self.event = event

        self.annotation_artists_dict = {}

        self.ldf_plot = ldfplt.LDFPlot(
            self.event,
            self.ax_rec,
            self.canvas_rec,
            self.on_ldf_fit_finished,
            self.annotation_artists_dict
        )

        self.time_plot = timeplt.TimePlot(
            self.event,
            self.ax_rec,
            self.canvas_rec,
            self.on_geom_fit_finished,
            self.annotation_artists_dict
        )

        self.reset_plots()

        self.ldf_plot.plot_model.reset_values()
        self.ldf_plot.plot_model.set_reconstruction(self.event)

        self.time_plot.plot_model.reset_values()
        self.time_plot.plot_model.set_reconstruction(self.event)

        self.time_reconstructed = False

    def reset_plots(self) -> None:
        """Reset the plots: clear and recreate artists."""
        self.ax_rec.cla()
        self.create_artists()

    def create_artists(self) -> None:
        """Create all the matplotlib artists required.

        See :meth:`~hpdisplay.gui.ldf_plot.LDFPlot.create_artists` and
        :meth:`~hpdisplay.gui.time_plot.TimePlot.create_artists`.
        """
        self.ldf_plot.create_artists()
        self.time_plot.create_artists()

        # self.scatter_highlight = self.ax_rec.scatter(
        #     [], [], s=100, c="orange"
        # )

        for artist in self.ldf_plot.artists:
            if not isinstance(artist, ErrorbarContainer):
                continue

            self.annotation_artists_dict[artist] = AnnotationData(
                artist.lines[0],
                PlotView.LDF,
            )

        for artist in self.time_plot.artists:
            if not isinstance(artist, ErrorbarContainer):
                continue

            self.annotation_artists_dict[artist] = AnnotationData(
                artist.lines[0],
                PlotView.TIME,
            )

        self.id_annotation = self.ax_rec.annotate(
            text='',
            xy=(0, 0),
            xytext=(5, 5),
            textcoords='offset points',
            # If annotation_clip=True, hide it if xy outside the axes.
            annotation_clip=False,
            bbox={'boxstyle': 'round', 'fc': 'w'},
            alpha=0.4,
            visible=False
        )
        self.annotated_station_id = None

    def update_legend(self) -> None:
        """Set the handles to be displayed in the legend."""
        handles = []
        if self.plot_view is PlotView.LDF:
            plot = self.ldf_plot
            if self.ldf_plot.ldf_reconstructed:
                if plot.ldf_saturated_reconstructed.lines[0].get_xdata():
                    handles.append(plot.ldf_saturated_reconstructed)
                handles.append(plot.ldf_selected_reconstructed)
                if plot.ldf_subthreshold_reconstructed.lines[0].get_xdata():
                    handles.append(plot.ldf_subthreshold_reconstructed)
                if plot.ldf_removed_reconstructed.lines[0].get_xdata():
                    handles.append(plot.ldf_removed_reconstructed)
            else:
                if plot.ldf_saturated.lines[0].get_xdata():
                    handles.append(plot.ldf_saturated)
                handles.append(plot.ldf_selected)
                if plot.ldf_subthreshold.lines[0].get_xdata():
                    handles.append(plot.ldf_subthreshold)
                if plot.ldf_removed.lines[0].get_xdata():
                    handles.append(plot.ldf_removed)
        else:
            if self.event.has_default:
                handles = [
                    self.time_plot.selected_time_plot,
                    self.time_plot.expected_time_plot
                ]
            else:
                handles = [
                    self.time_plot.selected_time_plot,
                ]

        self.ax_rec.legend(handles=handles, draggable=True, fontsize=14)

    def plot_ldf(self) -> None:
        """Plot the points and LDF lines for the default reconstruction."""
        self.ax_rec.set_xlabel('lg(r / m)')
        self.ax_rec.set_ylabel(r'lg($\rho$ / m$^{-2}$)')

        self.ldf_plot.draw_data_points()
        self.ldf_plot.draw_ldf()

        self.update_legend()
        self.ax_rec.relim(True)
        self.ax_rec.autoscale_view()

        self.ldf_plot.draw_rho600()

        self.canvas_rec.draw_idle()

    def update_ldf(self) -> None:
        """Update the plot of points and LDF.

        Update it with user reconstruction, when the event is changed or the
        profile is swapped.
        """
        self.ax_rec.set_xlabel('lg(r / m)')
        self.ax_rec.set_ylabel(r'lg($\rho$ / m$^{-2}$)')

        if self.ldf_plot.ldf_reconstructed:
            self.ldf_plot.draw_data_points_reconstructed()
        else:
            self.ldf_plot.draw_data_points()

        self.ldf_plot.draw_ldf()

        self.update_legend()
        self.ax_rec.relim(True)
        self.ax_rec.autoscale_view()

        self.ldf_plot.draw_rho600()

    def set_errorbar_data_visible(
        self,
        errorbar: matplotlib.container.ErrorbarContainer,
        visible: bool
    ) -> None:
        """Configure the visibility of an errorbar.

        Parameters
        ----------
        errorbar
            Errorbar to show or hide.
        visible
            Visibility status.
        """
        errorbar.lines[0].set_visible(visible)
        errorbar.lines[2][0].set_visible(visible)

    def hide_and_show_ldf_plot(self, visible: bool) -> None:
        """Configure the visibility of the lateral profile artists.

        Parameters
        ----------
        visible
            Visibility status.
        """
        for artist in self.ldf_plot.artists:
            if isinstance(artist, ErrorbarContainer):
                self.set_errorbar_data_visible(artist, visible)
            else:
                artist[0].set_visible(visible)

        if self.ldf_plot.drawings_popup is not None:
            self.ldf_plot.show_rho600(self.plot_view.value)

    def plot_time(self) -> None:
        """Plot the observed and expected times of the shower front."""
        self.time_plot.draw_time()
        first_id = str(self.time_plot.plot_model.station_ref.station_id)

        self.ax_rec.set_xlabel(
            rf"$\hat{{a}}\cdot(\vec{{x}} - "
            rf"\vec{{x}}_\mathrm{{{first_id}}})$ / m"
        )
        self.ax_rec.set_ylabel(rf"$t - t_\mathrm{{{first_id}}}$ / $\mu s$")

        self.update_legend()

        self.ax_rec.relim(True)
        self.ax_rec.autoscale_view()

        self.canvas_rec.draw_idle()

    def update_time_plot(self) -> None:
        """Update the time plot.

        Update it with user reconstruction, when the event is changed or the
        profile is swapped.
        """
        if self.time_plot.time_reconstructed:
            self.time_plot.draw_reconstructed_time()
        else:
            self.time_plot.draw_time()

        first_id = str(self.time_plot.plot_model.station_ref.station_id)

        self.ax_rec.set_xlabel(
            rf"$\hat{{a}}\cdot(\vec{{x}} - "
            rf"\vec{{x}}_\mathrm{{{first_id}}})$ / m"
        )
        self.ax_rec.set_ylabel(rf"$t - t_\mathrm{{{first_id}}}$ / $\mu s$")

        self.update_legend()

        self.ax_rec.relim(True)
        self.ax_rec.autoscale_view()

    def hide_and_show_time_plot(self, visible: bool) -> None:
        """Configure the visibility of the time profile artists.

        Parameters
        ----------
        visible
            Visibility status.
        """
        for artist in self.time_plot.artists:
            if isinstance(artist, ErrorbarContainer):
                self.set_errorbar_data_visible(artist, visible)

    def swap_plots(self) -> None:
        """Swap the LDF/time profiles."""
        if self.plot_view is PlotView.LDF:
            self.plot_view = PlotView.TIME
        else:
            self.plot_view = PlotView.LDF

        self.refresh_plot()

    def refresh_plot(self) -> None:
        """Control the visibility of the LDF or time profile artists."""
        if self.plot_view is PlotView.TIME:
            self.reconstruction_button_tooltip.set_text(
                "Reconstruct the arrival direction of the current event"
            )
            self.hide_and_show_time_plot(True)
            self.hide_and_show_ldf_plot(False)
            self.update_time_plot()
        else:
            self.reconstruction_button_tooltip.set_text(
                "Reconstruct the LDF of the current event"
            )
            self.hide_and_show_time_plot(False)
            self.hide_and_show_ldf_plot(True)
            self.update_ldf()

        self.update_drawings_window()

        self.canvas_rec.draw_idle()

    def set_drawings_window(self) -> None:
        """Open the popup window to control the visibility of the artists.

        Depending on the profile displayed, it opens
        :meth:`~hpdisplay.gui.ldf_plot.LDFPlot.set_drawings_window` or
        :meth:`~hpdisplay.gui.time_plot.TimePlot.set_drawings_window`.
        """
        if self.plot_view is PlotView.LDF:
            self.ldf_plot.set_drawings_window()
        else:
            self.time_plot.set_drawings_window()

    def update_drawings_window(self) -> None:
        """Update the drawings window.

        It is updated when the profile is swapped or when a reconstruction,
        or a selection is performed.
        """
        if self.plot_view is PlotView.LDF:
            if self.time_plot.drawings_popup is None:
                return
            else:
                if self.time_plot.drawings_popup.winfo_exists():
                    self.time_plot.drawings_popup.destroy()
                    self.time_plot.drawings_popup = None
                    self.ldf_plot.set_drawings_window()
        else:
            if self.ldf_plot.drawings_popup is None:
                return
            else:
                if self.ldf_plot.drawings_popup.winfo_exists():
                    self.ldf_plot.drawings_popup.destroy()
                    self.ldf_plot.drawings_popup = None
                    self.time_plot.set_drawings_window()

    def select_stations(self) -> None:
        """Open the popup window to remove stations from the selection."""
        selection_popup = stsel.StationSelectionPopUpWindow(
            self.event,
            self.on_selection_finished
        )

    def _on_selection_finished(self) -> None:
        """Define what to do when a selection of stations is done."""
        self.initiate_plots(self.event)
        self.refresh_plot()

    def popup_window(self) -> None:
        """Open the popup window to configure the reconstruction.

        Depending on the profile displayed, it opens
        :meth:`~hpdisplay.gui.ldf_plot.LDFPlot.popup_ldf` or
        :meth:`~hpdisplay.gui.time_plot.TimePlot.popup_geometry`.
        """
        if self.plot_view is PlotView.LDF:
            self.ldf_plot.popup_ldf()
        else:
            self.time_plot.popup_geometry()

    def _on_ldf_fit_finished(self, ldf_fitter: ldf.LDFFitter) -> None:
        """Define what to do at the end of the LDF reconstruction.

        Parameters
        ----------
        ldf_fitter
            New fitter of the LDF.
        """
        self.ldf_plot.ldf_reconstructed = True
        self.ldf_plot.plot_model.set_reconstruction(self.event, ldf_fitter)

        self.refresh_plot()

    def _on_geom_fit_finished(self, geom_fitter: ad.GeometryFitter) -> None:
        """Define what to do at the end of the time reconstruction.

        Parameters
        ----------
        geom_fitter
            New fitter of the arrival direction.
        """
        self.time_plot.time_reconstructed = True
        self.time_plot.plot_model.set_reconstruction(self.event, geom_fitter)

        self.refresh_plot()

    def find_station_in_plot(
        self, event: matplotlib.backend_bases.MouseEvent
    ) -> tuple[float, float, int] | None:
        """Find the position and ID of the point hovered over by the mouse.

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).

        Returns
        -------
        tuple[float, float, int] or None
            Position and ID of the point. Return ``None`` if the mouse does
            not hover a point of the scatter plot of the profile.
        """
        for annotation_artist in self.annotation_artists_dict.values():

            if annotation_artist.plot_view is not self.plot_view:
                continue

            artist = annotation_artist.artist
            hit, info = artist.contains(event)
            if not hit:
                continue

            index = info["ind"][0]
            x = artist.get_xdata()[index]
            y = artist.get_ydata()[index]

            return x, y, annotation_artist.station_ids[index]

        return None

    def show_station_id(
        self, event: matplotlib.backend_bases.MouseEvent
    ) -> None:
        """Annotate the plot with the ID of station hovered over by the mouse.

        If :func:`find_station_in_plot` returns ``None``, the annotation is
        removed or hided.

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).
        """
        station_data = self.find_station_in_plot(event)

        if station_data is None:
            if self.annotated_station_id is not None:
                self.id_annotation.set_visible(False)
                self.annotated_station_id = None
                self.canvas_rec.draw_idle()
                self.highlight_station_on_map()

            return

        x, y, station_id = station_data

        self.annotated_station_id = station_id

        self.id_annotation.xy = (x, y)
        self.id_annotation.set_text(str(station_id))
        self.id_annotation.set_visible(True)
        self.highlight_station_on_map(station_id)

        self.canvas_rec.draw_idle()

    # def find_station_to_highlight(
    #     self, station_id: int, annotation_artist: AnnotationData
    # ) -> tuple[float, float]:
    #     """Find the station to highlight in the plot of the map.

    #     Parameters
    #     ----------
    #     station_id
    #         ID of the station to highlight.
    #     """
    #     station_ids = annotation_artist.station_ids
    #     if not station_ids:
    #         return None, None

    #     index =  next(
    #         iter([i for i, st_id in enumerate(station_ids)
    #        if st_id == station_id]),
    #         None
    #     )
    #     if index is not None:
    #         artist  = annotation_artist.artist
    #         x = artist.get_xdata()[index]
    #         y = artist.get_ydata()[index]
    #         return x, y
    #     else:
    #         return None, None

    def highlight_station_on_ldf(
        self, station_id: int | None = None
    ) -> None:
        """Highlight a chosen station in the profile.

        Parameters
        ----------
        station_id
            ID of the station to highlight.

        Notes
        -----
        Not implemented.
        """
        pass
        # if station_id is None:
        #     self.scatter_highlight.set_offsets(
        #        np.column_stack(([], []))
        #     )
        # else:
        #     for annotation_artist in self.annotation_artists_dict.values():

        #         if annotation_artist.plot_view is not self.plot_view:
        #             continue

        #         if self.event_reconstructed !=\
        #             annotation_artist.is_reconstructed:
        #             continue

        #         x, y = self.find_station_to_highlight(
        #             station_id, annotation_artist
        #         )
        #         if x is None:
        #             continue
        #         else:
        #             break

        #     if x is None:
        #         self.scatter_highlight.set_offsets(
        #             np.column_stack(([], []))
        #         )
        #     else:
        #         self.scatter_highlight.set_offsets(
        #             np.column_stack((x, y))
        #         )

        # self.canvas_rec.draw_idle()


###############################################################################
###############################################################################
def main() -> None:
    """Test of the module 'reconstruction_plots.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - reconstruction plots")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    if hpevent is None:
        return

    rec_plot = ReconstructionPlots(window)
    rec_plot.initiate_plots(hpevent)
    rec_plot.refresh_plot()

    window.mainloop()


if __name__ == "__main__":
    main()
