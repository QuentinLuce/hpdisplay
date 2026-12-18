import numpy as np
from enum import Enum, auto
from dataclasses import dataclass, field
from typing import Callable

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from importlib.resources import files

import matplotlib
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)

from hpdisplay.event import Event
from hpdisplay.utils import resize_figures
from hpdisplay import ldf
from hpdisplay import arrival_direction as ad
import hpdisplay.geometry as geom
import hpdisplay.gui.custom_widgets as cstmwidget
from hpdisplay.station import StationError, read_station_file
from hpdisplay.event_reader import process_one_event


class MapView(Enum):
    """Plane in which the map is displayed."""

    #: Ground plane.
    GROUND = auto()
    #: Shower plane.
    SHOWER = auto()


@dataclass
class MapData:
    """Data needed to plot the map of the array."""

    #: Plane in which the map is displayed. Default is :attr:`~MapView.GROUND`.
    map_view: MapView = MapView.GROUND
    #: x-coordinates of the selected stations on ground.
    station_x_ground: list = field(default_factory=list)
    #: y-coordinates of the selected stations on ground.
    station_y_ground: list = field(default_factory=list)
    #: x-coordinates of the selected stations into the shower plane.
    station_x_shower: list = field(default_factory=list)
    #: y-coordinates of the selected stations into the shower plane.
    station_y_shower: list = field(default_factory=list)
    #: x-coordinates of the removed stations on ground.
    removed_x_ground: list = field(default_factory=list)
    #: y-coordinates of the removed stations on ground.
    removed_y_ground: list = field(default_factory=list)
    #: x-coordinates of the removed stations into the shower plane.
    removed_x_shower: list = field(default_factory=list)
    #: y-coordinates of the removed stations into the shower plane.
    removed_y_shower: list = field(default_factory=list)
    #: IDs of the stations.
    station_ids: list = field(default_factory=list)
    #: Position of the shower core.
    core: list = field(default_factory=list)
    #: Position of the reconstructed shower core.
    reconstructed_core: list = field(default_factory=list)

    @property
    def current_view(self) -> MapView:
        """Get the current plane in which the map is displayed."""
        return self.map_view

    @property
    def station_x_current(self) -> list[float]:
        """Get the x-coordinates of selected stations in :attr:`MapView`."""
        if self.map_view is MapView.GROUND:
            return self.station_x_ground
        else:
            return self.station_x_shower

    @property
    def station_y_current(self) -> list[float]:
        """Get the y-coordinates of selected stations in :attr:`MapView`."""
        if self.map_view is MapView.GROUND:
            return self.station_y_ground
        else:
            return self.station_y_shower

    @property
    def removed_x_current(self) -> list[float]:
        """Get the x-coordinates of removed stations in :attr:`MapView`."""
        if self.map_view is MapView.GROUND:
            return self.removed_x_ground
        else:
            return self.removed_x_shower

    @property
    def removed_y_current(self) -> list[float]:
        """Get the y-coordinates of removed stations in :attr:`MapView`."""
        if self.map_view is MapView.GROUND:
            return self.removed_y_ground
        else:
            return self.removed_y_shower


class MapModel:
    """Builder of the model to display the map of the array.

    - Set the fitters of the arrival direction and of the LDF.
    - Compute the coordinates of the stations into the shower plane.
    - Compute the position of the shower core from the default reconstruction
      reported in the Haverah Park files.
    - Compute the position of the shower core reconstructed by the user.

    Attributes
    ----------
    map_data
        Data needed for the display (see :class:`MapData`).
    ldf_fitter
        Fitter of the LDF.
    geom_fitter
        Fitter of the arrival direction.
    """

    def __init__(self):
        self.map_data = MapData()
        self.ldf_fitter = None
        self.geom_fitter = None

    def set_ldf_fitter(self, event: Event) -> ldf.LDFFitter:
        """Define the LDFFitter to build the reconstructed map.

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

        return ldf.LDFFitter(event, ldf_options, ldf_model)

    def set_geom_fitter(self, event: Event) -> ad.GeometryFitter:
        """Define the GeometryFitter to build the reconstructed map.

        Parameters
        ----------
        event
            Event to be displayed.

        Returns
        -------
        ad.GeometryFitter
            :class:`~hpdisplay.arrival_direction.LDFFitter` with the default
            options, model and first station as reference.
        """
        geom_model = ad.GeometryModel(event)
        geom_options = ad.GeometryOptions(
            reference_station=geom_model.stations[0]
        )

        return ad.GeometryFitter(event, geom_options, geom_model)

    def set_reconstruction(
        self,
        event: Event,
        ldf_fitter: ldf.LDFFitter | None = None,
        geom_fitter: ad.GeometryFitter | None = None
    ) -> None:
        """Define the reconstruction and get the reconstructed data.

        If no :class:`~hpdisplay.ldf.LDFFitter` is provided, create a
        default one with :func:`set_ldf_fitter`.
        If no :class:`~hpdisplay.arrival_direction.GeometryFitter` is provided,
        create a default one with :func:`set_geom_fitter`.

        Compute the positions of the stations into the shower plane, the
        position of the shower core and the position of the reconstructed
        shower core.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF. Default is ``None``.
        geom_fitter
            Fitter of the arrival direction. Default is ``None``.
        """
        if ldf_fitter is None:
            if self.ldf_fitter is None:
                # Condiftion added to avoid the recomputation of the fitter
                # in case of a refresh of the plot after a station selection.
                self.ldf_fitter = self.set_ldf_fitter(event)
        else:
            self.ldf_fitter = ldf_fitter

        if geom_fitter is None:
            if self.geom_fitter is None:
                # To avoid recomputation at each reconstruction try.
                self.geom_fitter = self.set_geom_fitter(event)
        else:
            self.geom_fitter = geom_fitter

        u = self.geom_fitter.geom_model.u.value
        v = self.geom_fitter.geom_model.v.value
        w = np.sqrt(1.0 - u**2 - v**2)
        axis = np.array([u, v, w])
        self._rotation_matrix = geom.get_shower_rotation_matrix(axis)

        self.compute_shower_positions(event, self.ldf_fitter, self.geom_fitter)
        self.compute_core_positions(event, self.ldf_fitter, self.geom_fitter)
        self.compute_reconstructed_core_positions(self.ldf_fitter)

    def compute_ground_positions_and_ids(self, event: Event) -> None:
        """Store the positions on ground and IDs of the stations."""
        self.map_data.station_x_ground = [
            station.x for station in event.stations
        ]
        self.map_data.station_y_ground = [
            station.y for station in event.stations
        ]
        self.map_data.station_ids = [
            station.station_id for station in event.stations
        ]

    def compute_ground_positions_for_removed(self, event: Event) -> None:
        """Store the positions on ground and IDs of the removed stations."""
        self.map_data.removed_x_ground = [
            station.x for station in event.stations
            if station.error_code is StationError.REMOVED_BY_USER
        ]
        self.map_data.removed_y_ground = [
            station.y for station in event.stations
            if station.error_code is StationError.REMOVED_BY_USER
        ]

    def compute_shower_positions(
        self,
        event: Event,
        ldf_fitter: ldf.LDFFitter,
        geom_fitter: ad.GeometryFitter
    ) -> None:
        """Compute and store the positions of the stations into shower plane.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF.
        geom_fitter
            Fitter of the arrival direction.
        """
        self.map_data.station_x_shower = []
        self.map_data.station_y_shower = []
        self.map_data.removed_x_shower = []
        self.map_data.removed_y_shower = []

        shower_core = np.array([
            ldf_fitter.ldf_model.xcore.value,
            ldf_fitter.ldf_model.ycore.value,
            ldf_fitter.ldf_model.zcore.value
        ])

        phi = geom_fitter.geom_model.azimuth

        for station in event.stations:

            # Compute the coordinates of the stations into the shower plane.
            coordinates = np.array([station.x, station.y, station.z])
            # Case: fit in shower plane
            if ldf_fitter.ldf_options.fit_plane is ldf.FitPlane.SHOWER:
                position = geom.get_shower_plane_coordinates(
                    coordinates,
                    ldf_fitter.ldf_model.reference_position,
                    # ldf_fitter.ldf_data.rotation_matrix
                    self._rotation_matrix
                )
                position -= shower_core
            # Case: fit in ground plane
            else:
                position = geom.get_shower_plane_coordinates(
                    coordinates,
                    shower_core,
                    # ldf_fitter.ldf_data.rotation_matrix
                    self._rotation_matrix
                )

            # Compensate for the value of azimuth (just for visual purposes).
            self.map_data.station_x_shower.append(
                position[0] * np.cos(phi * ad.DEG_TO_RAD)
                - position[1] * np.sin(phi * ad.DEG_TO_RAD)
            )
            self.map_data.station_y_shower.append(
                position[0] * np.sin(phi * ad.DEG_TO_RAD)
                + position[1] * np.cos(phi * ad.DEG_TO_RAD)
            )

            if station.error_code is StationError.REMOVED_BY_USER:
                self.map_data.removed_x_shower.append(
                    position[0] * np.cos(phi * ad.DEG_TO_RAD)
                    - position[1] * np.sin(phi * ad.DEG_TO_RAD)
                )
                self.map_data.removed_y_shower.append(
                    position[0] * np.sin(phi * ad.DEG_TO_RAD)
                    + position[1] * np.cos(phi * ad.DEG_TO_RAD)
                )

    def compute_core_positions(
        self,
        event: Event,
        ldf_fitter: ldf.LDFFitter,
        geom_fitter: ad.GeometryFitter
    ) -> None:
        """Compute and store the default position of the shower core.

        Parameters
        ----------
        event
            Event to be displayed.
        ldf_fitter
            Fitter of the LDF.
        geom_fitter
            Fitter of the arrival direction.
        """
        shower_core_reconstructed = np.array([
            ldf_fitter.ldf_model.xcore.value,
            ldf_fitter.ldf_model.ycore.value,
            ldf_fitter.ldf_model.zcore.value
        ])

        ground_core = np.array([
            event.xcore,
            event.ycore,
            event.zcore
        ])

        phi = geom_fitter.geom_model.azimuth

        # Case: fit in shower plane
        if ldf_fitter.ldf_options.fit_plane is ldf.FitPlane.SHOWER:
            ground_core_projected = geom.get_shower_plane_coordinates(
                ground_core,
                ldf_fitter.ldf_model.reference_position,
                # ldf_fitter.ldf_data.rotation_matrix
                self._rotation_matrix
            )
            ground_core_projected -= shower_core_reconstructed

            self.map_data.core = ground_core_projected
        # Case: fit in ground plane
        else:
            ground_core_projected = geom.get_shower_plane_coordinates(
                ground_core,
                shower_core_reconstructed,
                # ldf_fitter.ldf_data.rotation_matrix
                self._rotation_matrix
            )
            # Compensate for the value of azimuth (just for visual purposes).
            self.map_data.core = np.array([
                ground_core_projected[0] * np.cos(phi * ad.DEG_TO_RAD)
                - ground_core_projected[1] * np.sin(phi * ad.DEG_TO_RAD),
                ground_core_projected[0] * np.sin(phi * ad.DEG_TO_RAD)
                + ground_core_projected[1] * np.cos(phi * ad.DEG_TO_RAD),
                0  # no need for it in the visualization
            ])

    def compute_reconstructed_core_positions(
        self,
        ldf_fitter: ldf.LDFFitter,
    ) -> None:
        """Compute and store the position of the reconstructed core.

        Parameters
        ----------
        ldf_fitter
            Fitter of the LDF.
        """
        # Case: fit in shower plane
        if ldf_fitter.ldf_options.fit_plane is ldf.FitPlane.SHOWER:
            shower_core = np.array([
                ldf_fitter.ldf_model.xcore.value,
                ldf_fitter.ldf_model.ycore.value,
                ldf_fitter.ldf_model.zcore.value
            ])
            self.map_data.reconstructed_core =\
                geom.get_ground_plane_coordinates(
                    shower_core,
                    ldf_fitter.ldf_model.reference_position,
                    # ldf_fitter.ldf_data.rotation_matrix
                    self._rotation_matrix
                )
        # Case: fit in ground plane
        else:
            self.map_data.reconstructed_core = np.array([
                ldf_fitter.ldf_model.xcore.value,
                ldf_fitter.ldf_model.ycore.value,
                ldf_fitter.ldf_model.zcore.value
            ])


class PlotMaps():
    """Interface for the display of the map of the array.

    Parameters
    ----------
    map_frame
        Parent widget.

    Attributes
    ----------
    map_frame
        Reference to the parent widget.
    map_model
        Builder of the model to display the map.
    ldf_reconstructed : bool
        Status of the LDF reconstruction. Default is ``False``.
    time_reconstructed : bool
        Status of the reconstruction of the arrival direction. Default is
        ``False``.
    """

    def __init__(self, map_frame: tk.Misc):

        self.map_frame = map_frame
        self.map_model = MapModel()

        self.ldf_reconstructed = False
        self.time_reconstructed = False

        self.build_UI()
        self.create_artists()

    def build_UI(self) -> None:
        """Construct the interface to display the map of the array."""
        self.fig_map, self.ax_map = plt.subplots(figsize=(5, 5))
        self.ax_map.set_aspect('equal', adjustable='box')
        plt.subplots_adjust(bottom=0.2, top=0.92, left=0.15, right=0.96)
        self.ax_map.set_xlabel('x / m')
        self.ax_map.set_ylabel('y / m')
        self.fig_map.canvas.mpl_connect(
            'motion_notify_event', self.show_station_id
        )

        map_frame_options = ttk.Frame(self.map_frame)
        map_frame_options.grid(row=0, column=0, sticky="ns")
        map_frame_options.rowconfigure(0, weight=1)
        map_frame_options.columnconfigure(0, weight=1)

        self.canvas_map = FigureCanvasTkAgg(
            self.fig_map, master=self.map_frame
        )
        self.canvas_map.get_tk_widget().grid(row=0, column=1, sticky="nsew")
        canvas_map_toolbar = cstmwidget.VerticalNavigationToolbar2Tk(
            self.canvas_map,
            map_frame_options
        )
        canvas_map_toolbar.update()
        canvas_map_toolbar.grid(row=0, column=0, sticky="ns")
        self.map_frame.bind(
            "<Configure>",
            lambda event: resize_figures(event, self.fig_map, self.canvas_map)
        )

        text_image = Image.open(
            files("hpdisplay").joinpath("gui/image/text_logo.png")
        )
        text_image = text_image.resize((25, 25))
        self._text_logo = ImageTk.PhotoImage(text_image)
        self.display_densities_button = cstmwidget.ToggleButton(
            map_frame_options,
            image=self._text_logo,
            cursor='hand2',
            command=self.display_densities,
            relief=tk.FLAT
        )
        self.display_densities_button.grid(row=1, column=0, sticky="s")
        self.display_densities_button_tooltip = cstmwidget.ToolTip(
            self.display_densities_button,
            "Display densities"
        )

        swap_image = Image.open(
            files("hpdisplay").joinpath("gui/image/swap.png")
        )
        swap_image = swap_image.resize((25, 25))
        self._swap_logo = ImageTk.PhotoImage(swap_image)
        self.swap_maps_button = tk.Button(
            map_frame_options,
            image=self._swap_logo,
            cursor='hand2',
            command=self.swap_maps,
            relief=tk.FLAT
        )
        self.swap_maps_button.grid(row=2, column=0, sticky="s")
        self.swap_maps_button_tooltip = cstmwidget.ToolTip(
            self.swap_maps_button,
            "Swap ground/shower maps"
        )

    def create_artists(self) -> None:
        """Create the required matplotlib artists.

        The artists are:

        - a scatter plot for the map of the array,
        - a scatter plot for the map of removed stations,
        - a scatter plot for the highlight of the hovered station in the
          lateral profile,
        - a scatter plot for the core position,
        - a scatter plot for the reconstructed core position,
        - an arrow for the arrival direction,
        - a list of labels for the display of the densities.
        """
        self.scatter_map = self.ax_map.scatter([], [], s=[], c="black")
        self.scatter_removed =\
            self.ax_map.scatter([], [], s=20, c="gray", marker="x")
        self.scatter_highlight = self.ax_map.scatter([], [], s=30, c="orange")

        self.core_point = self.ax_map.scatter([], [], s=20, c="red")
        self.core_point_reconstructed =\
            self.ax_map.scatter([], [], s=20, c="red")

        self.arrival_direction =\
            self.ax_map.arrow(0, 0, 1000, 1000, color='red')
        self.arrival_direction_reconstructed =\
            self.ax_map.arrow(0, 0, 1000, 1000, color='red', visible=False)

        self.ax_density_labels = []

        self.id_annotation = self.ax_map.annotate(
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

    def initiate_map(self, event: Event) -> None:
        """Initiate the map for the provided event.

        It computes and stores all the relevant data.

        Notes
        -----
        If the event has no default reconstruction reported in the Haverah
        Park file data, the display in the shower plane is not possible before
        the user performs a reconstruction.

        Parameters
        ----------
        event
            Event to be displayed.
        """
        self.event = event

        self.reset_map()

        self.map_model.set_reconstruction(self.event)
        self.map_model.compute_ground_positions_and_ids(self.event)
        self.compute_labels_and_sizes()

        if self.event.has_default is False:
            self.swap_maps_button.configure(state="disabled")
            self.swap_maps_button_tooltip.set_text(
                "Shower map display not available!"
            )
        else:
            self.swap_maps_button.configure(state="normal")
            self.swap_maps_button_tooltip.set_text(
                "Swap ground/shower maps"
            )

        if self.display_densities_button.is_checked():
            self.draw_density_labels()

        self.ldf_reconstructed = False

    def reset_map(self) -> None:
        """Reset the map: clear and recreate the artists."""
        self.ax_map.clear()
        self.ax_map.set_aspect('equal', adjustable='box')
        self.ax_map.set_xlabel('x / m')
        self.ax_map.set_ylabel('y / m')

        self.create_artists()

        # Reset it from previous event.
        self.map_model = MapModel()

    def set_axes_limits(
        self,
        x: list[float],
        y: list[float],
        margin: float = 1000
    ) -> None:
        """Set limits of the axes of the map if the station list in not empty.

        Parameters
        ----------
        x
            x coordinates of the stations, in meters.
        y
            y coordinates of the stations, in meters.
        margin
            Add a margin to min and max of x and y. Default is ``1000 m``.
        """
        if not x:
            return

        self.ax_map.set_xlim(min(x) - margin, max(x) + margin)
        self.ax_map.set_ylim(min(y) - margin, max(y) + margin)

    def compute_labels_and_sizes(self) -> None:
        """Compute sizes of the points and define density labels associated."""
        self.s = []
        self.ax_density_labels = []

        for station in self.event.stations:
            if station.error_code is StationError.REMOVED_BY_USER:
                self.s.append(1e-4)
                label = f"{station.density:.1f}"
            elif station.density > 1:
                self.s.append(np.log10(station.density))
                label = f"{station.density:.1f}"
            elif station.density > 0:
                self.s.append(0.01)
                label = f"{station.density:.1f}"
            else:
                self.s.append(0)
                label = ""

            self.ax_density_labels.append(
                self.ax_map.text(
                    station.x + 20,
                    station.y + 20,
                    label,
                    ha="left",
                    va="top",
                    color='gray',
                    fontsize=10,
                    visible=False
                )
            )

    def draw_stations(self) -> None:
        """Draw the stations in the map."""
        # Not removed stations
        x = self.map_model.map_data.station_x_current
        y = self.map_model.map_data.station_y_current

        self.scatter_map.set_offsets(
            np.column_stack((x, y))
        )
        self.scatter_map.set_sizes(np.array(self.s) * 20)

        self.set_axes_limits(x, y)
        self.update_density_labels(x, y)

        # Removed stations
        x = self.map_model.map_data.removed_x_current
        y = self.map_model.map_data.removed_y_current
        self.scatter_removed.set_offsets(
            np.column_stack((x, y))
        )

    def highlight_station_on_map(
        self, station_id: int | None = None
    ) -> None:
        """Highlight a selected station.

        Parameters
        ----------
        station_id
            ID of the station to highlight.

        Notes
        -----
        If the ID of the station is ``None``, the highlight is removed.
        """
        if station_id is None:
            self.scatter_highlight.set_offsets(
               np.column_stack(([], []))
            )
        else:
            index = next(
                i for i, station in enumerate(self.event.stations)
                if station.station_id == station_id
            )

            x = self.map_model.map_data.station_x_current[index]
            y = self.map_model.map_data.station_y_current[index]

            self.scatter_highlight.set_offsets(
                np.column_stack((x, y))
            )

        self.canvas_map.draw_idle()

    def draw_core(self, x: float, y: float) -> None:
        """Draw point of the shower core in the map.

        Change the marker style depending on whether or not a reconstruction
        has been performed by the user.

        Parameters
        ----------
        x
            x coordinate of the core, in meters.
        y
            y coordinate of the core, in meters.
        """
        self.core_point.set_offsets([x, y])
        self.core_point.set_color('red')
        if self.ldf_reconstructed:
            self.core_point.set_facecolors("none")
        else:
            self.core_point.set_facecolors("red")

    def draw_reconstructed_core(self, x: float, y: float) -> None:
        """Draw point of the reconstructed shower core in the map.

        The point is set visible only if a reconstruction has been performed
        by the user.

        Parameters
        ----------
        x
            x coordinate of the reconstructed core, in meters.
        y
            y coordinate of the reconstructed core, in meters.
        """
        self.core_point_reconstructed.set_offsets([x, y])
        if self.ldf_reconstructed:
            self.core_point_reconstructed.set_visible(True)
        else:
            self.core_point_reconstructed.set_visible(False)

    def draw_arrival_direction(self, x: float, y: float) -> None:
        """Draw the arrival direction arrow in the map.

        Parameters
        ----------
        x
            x coordinate of the (reconstructed) core, in meters.
        y
            y coordinate of the (reconstructed) core, in meters.

        Notes
        -----
        As a reminder, the convention to reproduce Haverah Park published
        results associate the x-coordinate with the :math:`u` cosine and
        the y-coordinate with the :math:`v` cosine.

        If the event does not present a default reconstruction in the data
        file, the arrival direction is hided.
        """
        arrow_length =\
            250 / np.cos(self.event.theta * ad.DEG_TO_RAD)  # in meters
        self.arrival_direction.set_data(
            x=x,
            y=y,
            dx=arrow_length * np.sin(self.event.phi * ad.DEG_TO_RAD),
            dy=arrow_length * np.cos(self.event.phi * ad.DEG_TO_RAD)
        )

        if self.event.has_default:
            self.arrival_direction.set_visible(True)
        else:
            self.arrival_direction.set_visible(False)

    def draw_arrival_direction_reconstructed(
        self, geom_fitter: ad.GeometryFitter, x: float, y: float
    ) -> None:
        """Draw the arrival direction arrow reconstructed in the map.

        Parameters
        ----------
        geom_fitter
            New fitter of the arrival direction.
        x
            x coordinate of the (reconstructed) core, in meters.
        y
            y coordinate of the (reconstructed) core, in meters.
        """
        theta = geom_fitter.geom_model.zenith
        phi = geom_fitter.geom_model.azimuth

        arrow_length = 250 / np.cos(theta * ad.DEG_TO_RAD)  # in meters.
        self.arrival_direction_reconstructed.set_data(
            x=x,
            y=y,
            dx=arrow_length * np.sin(phi * ad.DEG_TO_RAD),
            dy=arrow_length * np.cos(phi * ad.DEG_TO_RAD)
        )
        self.arrival_direction_reconstructed.set_visible(True)
        self.arrival_direction.set(linestyle=(0, (5, 10)))

        if self.event.has_default:
            self.arrival_direction.set_visible(True)
        else:
            self.arrival_direction.set_visible(False)

    def draw_density_labels(self) -> None:
        """Show the density labels near the points."""
        for label in self.ax_density_labels:
            label.set_visible(True)

    def hide_density_labels(self) -> None:
        """Hide the density labels."""
        for label in self.ax_density_labels:
            label.set_visible(False)

    def plot_ground_plane_map(self) -> None:
        """Draw the map on the array on the ground plane.

        Plot the stations, shower core and arrival direction.
        """
        self.ax_map.set_title("Ground Plane", fontsize=18, loc="right")
        self.draw_stations()
        self.draw_core(self.event.xcore, self.event.ycore)
        self.draw_arrival_direction(self.event.xcore, self.event.ycore)

        self.ldf_reconstructed = False
        self.time_reconstructed = False

        self.canvas_map.draw_idle()

    def update_ground_plane_map(self) -> None:
        """Update the map on the array on the ground plane.

        Plot the stations, (reconstructed) shower core and (reconstructed)
        arrival direction.
        """
        self.ax_map.set_title("Ground Plane", fontsize=18, loc="right")
        self.draw_stations()
        self.draw_core(self.event.xcore, self.event.ycore)

        if self.ldf_reconstructed:
            xcore = self.map_model.map_data.reconstructed_core[0]
            ycore = self.map_model.map_data.reconstructed_core[1]
        else:
            xcore = self.event.xcore
            ycore = self.event.ycore

        self.draw_reconstructed_core(xcore, ycore)

        if self.time_reconstructed:
            self.draw_arrival_direction_reconstructed(
                self.map_model.geom_fitter, xcore, ycore
            )
        else:
            self.draw_arrival_direction(xcore, ycore)

    def update_shower_plane_map(self) -> None:
        """Update the map on the array on the shower plane.

        Plot the stations, (reconstructed) shower core in the shower plane.
        As the projection into the shower plane, the arrival direction points
        towards the observed and thus is not represented.
        """
        self.ax_map.set_title("Shower Plane", fontsize=18, loc="right")
        self.draw_stations()
        self.draw_reconstructed_core(0, 0)

        self.arrival_direction.set_visible(False)
        self.arrival_direction_reconstructed.set_visible(False)

        if self.ldf_reconstructed:
            self.draw_core(
                self.map_model.map_data.core[0],
                self.map_model.map_data.core[1]
            )
        else:
            self.draw_core(0, 0)

    def display_densities(self) -> None:
        """Show/hide the density labels."""
        if self.display_densities_button.is_checked():
            self.draw_density_labels()
        else:
            self.hide_density_labels()

        self.canvas_map.draw_idle()

    def update_density_labels(self, x: list[float], y: list[float]) -> None:
        """Update the positions of the labels when switching :class:`MapView`.

        Parameters
        ----------
        x
            New x positions of the labels.
        y
            New y positions of the labels.
        """
        for i, text in enumerate(self.ax_density_labels):
            text.set(
                x=x[i] + 20,
                y=y[i] + 20
            )

    def refresh_map(self) -> None:
        """Refresh the map with ground or shower plane representation."""
        if self.map_model.map_data.current_view is MapView.GROUND:
            self.update_ground_plane_map()
        else:
            self.update_shower_plane_map()

        self.canvas_map.draw_idle()

    def swap_maps(self) -> None:
        """Choose to whether display the ground or shower plane map."""
        if self.map_model.map_data.current_view is MapView.GROUND:
            self.map_model.map_data.map_view = MapView.SHOWER
        else:
            self.map_model.map_data.map_view = MapView.GROUND

        self.refresh_map()

    def set_highlight_station_on_ldf(
        self, highlight_station_on_ldf: Callable | None = None
    ) -> None:
        """Set the callable for the highlight of the stations on the LDF."""
        if highlight_station_on_ldf is not None:
            self.highlight_station_on_ldf = highlight_station_on_ldf
        else:
            self.highlight_station_on_ldf = lambda *args: None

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
            not hover a point of the scatter plot of the map.
        """
        artist = self.scatter_map
        hit, info = artist.contains(event)

        if not hit:
            return None
        else:
            artist_data = artist.get_offsets()
            index = info["ind"][0]
            x = artist_data[index][0]
            y = artist_data[index][1]

            return x, y, self.map_model.map_data.station_ids[index]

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
                self.canvas_map.draw_idle()
                self.highlight_station_on_ldf()

            return

        x, y, station_id = station_data

        self.annotated_station_id = station_id

        self.id_annotation.xy = (x, y)
        self.id_annotation.set_text(str(station_id))
        self.id_annotation.set_visible(True)
        self.highlight_station_on_ldf(station_id)

        self.canvas_map.draw_idle()


###############################################################################
###############################################################################
def main() -> None:
    """Test of the module 'maps.py' with event 17684312."""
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
    ldf_fitter.run_minimization()

    plot_maps = PlotMaps(window)
    plot_maps.initiate_map(hpevent)
    plot_maps.set_highlight_station_on_ldf()
    plot_maps.plot_ground_plane_map()
    plot_maps.ldf_reconstructed = True
    plot_maps.map_model.set_reconstruction(hpevent, ldf_fitter)

    window.mainloop()


if __name__ == "__main__":
    main()
