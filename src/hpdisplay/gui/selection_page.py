from __future__ import annotations

import operator
import numpy as np
import datetime as dt
from enum import Enum
from dataclasses import dataclass, field
from typing import Callable

import tkinter as tk
from tkinter import ttk
from importlib.resources import files

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)

from hpdisplay.utils import resize_figures
from hpdisplay.event import get_observation_id
from hpdisplay.gui import custom_widgets as cstmwidget
from hpdisplay import selector as sel


@dataclass
class AnnotationData:
    """Annotation ID of the event to display on plots."""

    #: Collection of paths created by scatter plot.
    artist: matplotlib.collections.PathCollection
    #: List of the IDs. Default is ``[]``.
    event_ids: list[int] = field(default_factory=list[int])


@dataclass
class PlotParameters:
    """Parameter constructor of the plot."""

    #: Name of the parameter.
    entry_name: str
    #: Name of the attribute of the parameter in
    #: :class:`~hpdisplay.event.Event`.
    data_name: str
    #: Label to display on the plot axis.
    label: str
    #: Margin extension.
    margin: float
    #: Binning edges. Default is ``[]``.
    bins: list[float] = field(default_factory=list)


class PlotOptions(Enum):
    """Possible parameters to display.

    The values of the parameters are extracted from the "default"
    reconstruction written in the Haverah Park data files.
    """

    #: Default entry (not a parameter).
    DEFAULT = PlotParameters(
        entry_name="Choose a parameter",
        data_name="",
        label="",
        margin=0.0
    )
    #: Shower size.
    RHO600 = PlotParameters(
        entry_name="lg(\u03c1(600))",
        data_name="rho600",
        label=r"$\lg\rho(600)$ / m",
        margin=0.05
    )
    #: Energy of the cosmic ray.
    ENERGY = PlotParameters(
        entry_name="lg(E)",
        data_name="energy",
        label="lg(E / EeV)",
        margin=0.01
    )
    #: Zenith angle of the arrival direction.
    ZENITH = PlotParameters(
        entry_name="zenith",
        data_name="theta",
        label=r"$\theta$ / $^\circ$",
        margin=0.05
    )
    #: x-coordinate of the shower core.
    XCORE = PlotParameters(
        entry_name="xcore",
        data_name="xcore",
        label="x / m",
        margin=0.05
    )
    #: y-coordinate of the shower core.
    YCORE = PlotParameters(
        entry_name="ycore",
        data_name="ycore",
        label="y / m",
        margin=0.05
    )

    @classmethod
    def from_entry_name(cls, entry_name: str) -> PlotOptions:
        """Get the options from its entry name.

        Parameters
        ----------
        entry_name
            Name of the parameter.

        Returns
        -------
        PlotOptions
            Parameter to display. Raise a :exc:`ValueError` if the name does
            not match any plotting option.
        """
        for option in cls:
            if option.value.entry_name == entry_name:
                return option

        raise ValueError(f"Unknown option: {entry_name}")


@dataclass
class DataLists:
    """Selected and rejected data for the plots.

    Define the property methods to get the data for each parameter option,
    set the binning edges and remove the events without a default
    reconstruction from the list for both the selected and rejected events.
    """

    #: Selected events. Default is ``[]``.
    selected_events: list[evt.Event] = field(default_factory=list)
    #: Rejected events. Default is ``[]``.
    rejected_events: list[evt.Event] = field(default_factory=list)

    #: Parameter to display on the x-axis. Default is
    #: :attr:`~PlotOptions.RHO600`.
    parameter_x: PlotOptions = PlotOptions.RHO600
    #: Parameter to display on the y-axis. Default is
    #: :attr:`~PlotOptions.ZENITH`.
    parameter_y: PlotOptions = PlotOptions.ZENITH

    def __post_init__(self):
        self.remove_failed_events()

    @property
    def get_xcores(self) -> tuple[list[float], list[float]]:
        """Get the x-coordinate of the core positions for the plot of the map.

        Returns
        -------
        tuple[list[float], list[float]]
            x-coordinates of the selected and rejected events.
        """
        selected = [
            self.get_data(event, "xcore") for event in self.selected_events
        ]
        rejected = [
            self.get_data(event, "xcore") for event in self.rejected_events
        ]
        return selected, rejected

    @property
    def get_ycores(self) -> tuple[list[float], list[float]]:
        """Get the y-coordinate of the core positions for the plot of the map.

        Returns
        -------
        tuple[list[float], list[float]]
            y-coordinates of the selected and rejected events.
        """
        selected = [
            self.get_data(event, "ycore") for event in self.selected_events
        ]
        rejected = [
            self.get_data(event, "ycore") for event in self.rejected_events
        ]
        return selected, rejected

    @property
    def get_data_x(self) -> tuple[list[float], list[float]]:
        """Get the data of the parameter to display on the x-axis.

        Returns
        -------
        tuple[list[float], list[float]]
            Data to display of the selected and rejected events.
        """
        selected = [
            self.get_data(
                event, self.parameter_x.value.data_name
            ) for event in self.selected_events
        ]
        rejected = [
            self.get_data(
                event, self.parameter_x.value.data_name
            ) for event in self.rejected_events
        ]
        return selected, rejected

    @property
    def get_data_y(self) -> tuple[list[float], list[float]]:
        """Get the data of the parameter to display on the y-axis.

        Returns
        -------
        tuple[list[float], list[float]]
            Data to display of the selected and rejected events.
        """
        selected = [
            self.get_data(
                event, self.parameter_y.value.data_name
            ) for event in self.selected_events
        ]
        rejected = [
            self.get_data(
                event, self.parameter_y.value.data_name
            ) for event in self.rejected_events
        ]
        return selected, rejected

    @property
    def get_data_id(self) -> tuple[list[int], list[int]]:
        """Get the IDs of the selected and rejected events.

        Returns
        -------
        tuple[list[int], list[int]]
            IDs of the selected and rejected events to display.
        """
        selected = [
            self.get_data(event, "event_id") for event in self.selected_events
        ]
        rejected = [
            self.get_data(event, "event_id") for event in self.rejected_events
        ]
        return selected, rejected

    def remove_failed_events(self) -> None:
        """Remove the events not reconstructed in the data files."""
        self.selected = [
            event for event in self.selected_events if event.has_default
        ]

        self.rejected = [
            event for event in self.rejected_events if event.has_default
        ]

    def get_counts(self, data: list[float], bins: np.ndarray) -> np.ndarray:
        """Get the number of the events in the bins of the parameter.

        Parameters
        ----------
        data
            Data to display in a histogram.
        bins
            Binning edges of the parameter.

        Returns
        -------
        numpy.ndarray
            Number of events in each bin.
        """
        counts, _ = np.histogram(data, bins=bins)
        return counts

    def get_data(self, event: evt.Event, data_name: str) -> float:
        """Return the value of the required attribute.

        Parameters
        ----------
        event
            Event to be analyzed.
        data_name
            Name of the attribute to extract.

        Returns
        -------
        float
            Value of the attribute. Return the logarithm of the value
            of the attribute for :attr:`~hpdisplay.event.Event.rho600` and
            :attr:`~hpdisplay.event.Event.energy`. Return ``0`` if the event
            has no "default" reconstruction.

            Raise a :exc:`AttributeError` if the provided name does not match
            any attribute of :class:`~hpdisplay.event.Event`.
        """
        if event.has_default is False:
            return 0

        if (data_name == "rho600") or (data_name == "energy"):
            return np.log10(getattr(event, data_name))
        else:
            return getattr(event, data_name)

    def get_extrema(self, data_name: str) -> tuple[float, float]:
        """Return the extrema of the required attribute.

        Parameters
        ----------
        data_name
            Name of the attribute to extract.

        Returns
        -------
        tuple[float, float]
            Minimum and maximum values of the parameter.
        """
        min_value = self.get_data(
            min(
                self.selected_events,
                key=lambda event: getattr(event, data_name)
            ), data_name
        )
        max_value = self.get_data(
            max(
                self.selected_events,
                key=lambda event: getattr(event, data_name)
            ), data_name
        )
        return min_value, max_value

    def set_options_bins(self) -> None:
        """Define the bins edges for each possible parameter to display."""
        rho600_extrema = self.get_extrema("rho600")
        PlotOptions.RHO600.value.bins = np.linspace(
            rho600_extrema[0], rho600_extrema[1], 100
        )

        energy_extrema = self.get_extrema("energy")
        PlotOptions.ENERGY.value.bins = np.linspace(
            energy_extrema[0], energy_extrema[1], 100
        )

        PlotOptions.ZENITH.value.bins = np.linspace(0, 90, 91)

        xcore_extrema = self.get_extrema("xcore")
        PlotOptions.XCORE.value.bins = np.linspace(
            xcore_extrema[0], xcore_extrema[1], 100
        )

        ycore_extrema = self.get_extrema("ycore")
        PlotOptions.YCORE.value.bins = np.linspace(
            ycore_extrema[0], ycore_extrema[1], 100
        )


class SelectionPage(tk.Frame):
    """Frame displaying and managing the selection of Haverah Park events.

    Parameters
    ----------
    parent
        Parent widget.
    app
        Main application instance.
    search_event
        Search function from
        :class:`~hpdisplay.gui.event_page.EventPage`.

    Attributes
    ----------
    app : __main__.HaverahParkDisplay
        Reference to the main application.
    events : ~hpdisplay.gui.event_state.EventState
        Event state managed by the main application.
    search_event
        Search function to select event in
        :class:`~hpdisplay.gui.event_page.EventPage`.
    data_list
        Selected and rejected data for the plots.
    """

    def __init__(
        self,
        parent: tk.Tk,
        app: __main__.HaverahParkDisplay,
        search_event: Callable
    ):
        super().__init__(parent)

        self.app = app
        self.search_event = search_event

        self.data_list = DataLists()

        self.initiate_lists()
        self.build_UI()
        self.initiate_plots()
        self.plot_core_position()
        self.plot_default()

    def build_UI(self) -> None:
        """Construct the selection interface.

        The interface is divided into four areas:

        - Selection criteria (entries and buttons)
        - Map of the core positions.
        - 2D display and histograms of the selected or rejected data.
        """
        self.rowconfigure(0, weight=1)
        self.rowconfigure(1, weight=1)
        # self.rowconfigure(2, weight=1)
        self.columnconfigure(0, weight=0)
        self.columnconfigure(1, weight=0)
        self.columnconfigure(2, weight=2)
        self.columnconfigure(3, weight=1)
        self.columnconfigure(4, weight=1)

        # Selection UI
        self._build_selection_frame()

        # Core position
        self.core_position_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.core_position_frame.grid(
            row=1, column=0, rowspan=1, columnspan=2, sticky="nsew"
        )
        self.core_position_frame.rowconfigure(0, weight=1)
        self.core_position_frame.columnconfigure(0, weight=0)
        self.core_position_frame.columnconfigure(1, weight=1)

        # Plots
        self._build_plots_frame()

    def _build_selection_frame(self) -> None:
        """Construct the interface of the selection criteria.

        It creates labels and buttons for the following options:

        - Lower cut in energy.
        - Upper cut in zenith.
        - Range of x and y coordinates of the shower core.
        - Date selection.
        - Display the rejected events instead of the selected ones.

        It adds a text widget to display the statistics of the cuts alongside.
        """
        self.selection_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.selection_frame.grid(
            row=0, column=0, rowspan=1, columnspan=2, sticky="nsew"
        )

        # self.selection_frame.columnconfigure(0, weight=0)
        # self.selection_frame.columnconfigure(1, weight=1)
        # self.selection_frame.columnconfigure(2, weight=0)
        # self.selection_frame.columnconfigure(3, weight=0)
        # self.selection_frame.columnconfigure(4, weight=0)
        # self.selection_frame.columnconfigure(5, weight=0)

        row_index = 0
        label_selection = ttk.Label(
            self.selection_frame,
            text="Selection criteria",
            font='Helvetica 11 bold'
        )
        label_selection.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        # Energy criteria
        label_energy = ttk.Label(
            self.selection_frame,
            text="Energy threshold:",
            font='Helvetica 10 bold'
        )
        label_energy.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        label_energy_cut = ttk.Label(
            self.selection_frame,
            text="Energy / EeV > "
        )
        label_energy_cut.grid(
            row=row_index, column=1, padx=5, pady=5, sticky="e"
        )
        self.entry_energy_cut = tk.DoubleVar(value=0)
        self.set_energy_cut = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_energy_cut,
            justify=tk.CENTER
        )
        self.set_energy_cut.grid(row=row_index, column=2, padx=5, pady=5)
        row_index += 1

        # Zenith criteria
        label_zenith = ttk.Label(
            self.selection_frame,
            text="Maximum zenith angle:",
            font='Helvetica 10 bold'
        )
        label_zenith.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        label_zenith_cut = ttk.Label(
            self.selection_frame,
            text="Zenith / \u00b0 < "
        )
        label_zenith_cut.grid(
            row=row_index, column=1, padx=5, pady=5, sticky="e"
        )
        self.entry_zenith_cut = tk.DoubleVar(value=90)
        self.set_zenith_cut = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_zenith_cut,
            justify=tk.CENTER
        )
        self.set_zenith_cut.grid(row=row_index, column=2, padx=5, pady=5)
        row_index += 1

        # Core criteria
        label_core = ttk.Label(
            self.selection_frame,
            text="Core position range:",
            font='Helvetica 10 bold'
        )
        label_core.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        # Cut on x-coordinate.
        label_xcore = ttk.Label(
            self.selection_frame,
            text="xcore / m = ["
        )
        label_xcore.grid(
            row=row_index, column=1, padx=5, pady=5, sticky="e"
        )
        self.entry_xcore_min = tk.DoubleVar(value=-2500)
        self.set_xcore_min = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_xcore_min,
            justify=tk.CENTER
        )
        self.set_xcore_min.grid(
            row=row_index, column=2, padx=5, pady=5
        )
        self.entry_xcore_max = tk.DoubleVar(value=2500)
        self.set_xcore_max = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_xcore_max,
            justify=tk.CENTER
        )
        self.set_xcore_max.grid(
            row=row_index, column=3, padx=5, pady=5
        )
        label_xcore_end = ttk.Label(self.selection_frame, text="]")
        label_xcore_end.grid(
            row=row_index, column=4, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        # Cut on y-coordinate.
        label_ycore = ttk.Label(
            self.selection_frame, text="ycore / m = ["
        )
        label_ycore.grid(
            row=row_index, column=1, padx=5, pady=5, sticky="e"
        )
        self.entry_ycore_min = tk.DoubleVar(value=-2500)
        self.set_ycore_min = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_ycore_min,
            justify=tk.CENTER
        )
        self.set_ycore_min.grid(row=row_index, column=2, padx=5, pady=5)
        self.entry_ycore_max = tk.DoubleVar(value=2500)
        self.set_ycore_max = ttk.Entry(
            self.selection_frame,
            width=10,
            textvariable=self.entry_ycore_max,
            justify=tk.CENTER
        )
        self.set_ycore_max.grid(row=row_index, column=3, padx=5, pady=5)
        label_ycore_end = ttk.Label(self.selection_frame, text="]")
        label_ycore_end.grid(
            row=row_index, column=4, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        # Select time interval.
        label_date = ttk.Label(
            self.selection_frame,
            text="Choose a specific date:",
            font='Helvetica 10 bold'
        )
        label_date.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        self.entry_date = tk.StringVar(value="YYYY-MM-DD")
        self.set_date = ttk.Entry(
            self.selection_frame,
            width=20,
            textvariable=self.entry_date,
            justify=tk.CENTER
        )
        self.set_date.grid(
            row=row_index, column=2, columnspan=2, padx=5, pady=5
        )
        row_index += 2

        # Select multiplicity.
        # label_multiplicity = ttk.Label(
        #     self.selection_frame,
        #     text=u"Multiplicity \u2265",
        #     font='Helvetica 10 bold'
        # )
        # label_multiplicity.grid(
        #     row=row_index, column=0, padx=5, pady=5, columnspan=2, sticky="w"
        # )
        # self.combo_var_multiplicity = tk.StringVar(value="3")
        # multiplicities = [f"{i+3}" for i in range(8)]
        # combobox_multiplicity = ttk.Combobox(
        #     self.selection_frame,
        #     values=multiplicities,
        #     textvariable=self.combo_var_multiplicity
        # )
        # combobox_multiplicity.grid(
        #     row=row_index, column=2, padx=5, pady=5, sticky="w"
        # )
        # row_index += 1

        select_button = ttk.Button(
            self.selection_frame,
            text="Update selection",
            command=self.update_selection
        )
        select_button.grid(
            row=row_index, column=1, columnspan=3, sticky="ew"
        )
        row_index += 1

        # Option to show rejected events instead of selected ones.
        self.check_var_show_rejected = tk.BooleanVar(value=False)
        check_button_show_rejected = ttk.Checkbutton(
            self.selection_frame,
            text="Show not selected events",
            variable=self.check_var_show_rejected,
            command=self.toggle_show_not_selected
        )
        check_button_show_rejected.grid(
            row=row_index, column=0, columnspan=2, padx=5, pady=5, sticky="w"
        )
        row_index += 1

        self.selection_text = tk.Text(
            self.selection_frame, width=30, font='Helvetica 11'
        )
        self.selection_text.grid(
            row=0, column=5, rowspan=row_index, sticky="ns"
        )
        if self.app.hpfiles.is_year_mode:
            total_number_events = np.sum([
                len(self.app.events.hpevents_selected[iyear])
                + len(self.app.events.hpevents_rejected[iyear])
                for iyear, year in enumerate(self.app.hpfiles.years)
            ])
        else:
            total_number_events = len(self.app.events.hpevents_selected[0])\
                + len(self.app.events.hpevents_rejected[0])
        self.selection_text.insert(
            '1.0', f"Total events: {total_number_events}\n"
        )
        self.selection_text.configure(state='disabled')

        for i in range(row_index+1):
            if i == 9:
                self.selection_frame.rowconfigure(i, weight=1)
            else:
                self.selection_frame.rowconfigure(i, weight=0)

    def _build_plots_frame(self) -> None:
        """Construct the interface of the plots frame.

        It also creates labels and buttons for the paramter options.
        """
        self.plots_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.plots_frame.grid(
            row=0, column=2, rowspan=2, columnspan=3, sticky="nsew"
        )
        self.plots_frame.rowconfigure(0, weight=0)
        self.plots_frame.rowconfigure(1, weight=1)
        self.plots_frame.columnconfigure(0, weight=1)

        self.plots_toolbar_frame = ttk.Frame(self.plots_frame)
        self.plots_toolbar_frame.grid(row=0, column=0, sticky="ew")
        self.plots_toolbar_frame.rowconfigure(0, weight=1)
        self.plots_toolbar_frame.columnconfigure(0, weight=1)

        # Choice of y-parameter
        label_display_1 = ttk.Label(
            self.plots_toolbar_frame,
            text="Display:",
            font='Helvetica 10',
            justify=tk.RIGHT
        )
        label_display_1.grid(row=0, column=0, padx=5, sticky="w")

        self.combo_var_display_y = tk.StringVar(
            value="Choose a parameter"
        )
        self.combobox_display_y = ttk.Combobox(
            self.plots_toolbar_frame,
            values=[option.value.entry_name for option in PlotOptions],
            textvariable=self.combo_var_display_y
        )
        self.combobox_display_y.bind(
            '<<ComboboxSelected>>', self.fill_combobox_x
        )
        self.combobox_display_y.grid(row=0, column=1, padx=5, sticky="w")

        # Choice of x-parameter
        label_display_2 = ttk.Label(
            self.plots_toolbar_frame,
            text="= f(", font='Helvetica 10',
            justify=tk.CENTER
        )
        label_display_2.grid(row=0, column=2, padx=5, sticky="w")

        self.combo_var_display_x = tk.StringVar(
            value="Choose a parameter"
        )
        self.combobox_display_x = ttk.Combobox(
            self.plots_toolbar_frame,
            values=[option.value.entry_name for option in PlotOptions],
            textvariable=self.combo_var_display_x
        )
        self.combobox_display_x.bind(
            '<<ComboboxSelected>>', self.fill_combobox_y
        )
        self.combobox_display_x.grid(row=0, column=3, padx=5, sticky="w")

        label_display_3 = ttk.Label(
            self.plots_toolbar_frame,
            text=")",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_display_3.grid(row=0, column=4, padx=5, sticky="w")

        # To modify as a toggle button!?
        self.validate_image = tk.PhotoImage(
            file=files("hpdisplay").joinpath("gui/image/validate.png")
        )
        self.validate_logo = self.validate_image.subsample(35)
        self.validate_button = tk.Button(
            self.plots_toolbar_frame,
            image=self.validate_logo,
            cursor='hand2',
            command=self.update_plots,
            relief=tk.FLAT
        )
        self.validate_button.grid(row=0, column=5, sticky='nw')

        # Separator with NavigationToolbar2Tk.
        ttk.Separator(
            self.plots_toolbar_frame,
            orient=tk.VERTICAL
        ).grid(row=0, column=6, sticky="ns")

    def initiate_plots(self) -> None:
        """Initiate the figures, canvas and annotations."""
        # Map of the core positions.
        self.fig_core_position, self.ax_core_position = plt.subplots(
            figsize=(3, 6)
        )
        self.ax_core_position.set_aspect('equal', adjustable='box')
        plt.subplots_adjust(bottom=0.2, top=0.92, left=0.15, right=0.96)
        self.ax_core_position.set_xlabel('x / m')
        self.ax_core_position.set_ylabel('y / m')

        self.canvas_core_position = FigureCanvasTkAgg(
            self.fig_core_position, master=self.core_position_frame
        )
        self.canvas_core_position.get_tk_widget().grid(
            row=0, column=1, sticky="nsew"
        )
        self.canvas_core_position_toolbar =\
            cstmwidget.VerticalNavigationToolbar2Tk(
                self.canvas_core_position, self.core_position_frame
            )
        self.canvas_core_position_toolbar.update()
        self.canvas_core_position_toolbar.grid(row=0, column=0, sticky="ns")
        self.core_position_frame.bind(
            "<Configure>",
            lambda event: resize_figures(
                event,
                self.fig_core_position,
                self.canvas_core_position
            )
        )

        self.scatter_core_position_selected = self.ax_core_position.scatter(
            [], [], s=5, c="black", alpha=0.2
        )
        self.scatter_core_position_rejected = self.ax_core_position.scatter(
            [], [], s=5, c="black", alpha=0.2
        )
        self.scatter_map = self.ax_core_position.scatter(
            [], [], s=20, c="red"
        )

        # 2D plots
        self.fig_plots = plt.figure(
            figsize=(6, 8), constrained_layout=True
        )
        # plt.grid(color='lightgray', alpha=0.5, zorder=1)
        gs = self.fig_plots.add_gridspec(
            nrows=2,
            ncols=2,
            width_ratios=(4, 1),
            height_ratios=(1, 4),
            hspace=0.05,
            wspace=0.05,
        )
        self.ax_plots = self.fig_plots.add_subplot(gs[1, 0])
        self.fig_plots.canvas.mpl_connect(
            'motion_notify_event', self.show_event_id
        )
        self.fig_plots.canvas.mpl_connect(
            'button_press_event', self.select_event
        )

        # Top histogram
        self.ax_top = self.fig_plots.add_subplot(
            gs[0, 0],
            sharex=self.ax_plots
        )

        # Right histogram
        self.ax_right = self.fig_plots.add_subplot(
            gs[1, 1],
            sharey=self.ax_plots
        )

        # Hide duplicate tick labels
        self.ax_top.tick_params(axis='x', labelbottom=False)
        self.ax_right.tick_params(axis='y', labelleft=False)

        self.canvas_plots = FigureCanvasTkAgg(
            self.fig_plots, master=self.plots_frame
        )
        self.canvas_plots.get_tk_widget().grid(row=1, column=0, sticky="nsew")

        self.canvas_plots_toolbar = NavigationToolbar2Tk(
            self.canvas_plots,
            self.plots_toolbar_frame,
            pack_toolbar=False
        )
        self.canvas_plots_toolbar.configure(height=30)
        self.canvas_plots_toolbar.update()
        self.canvas_plots_toolbar.grid(row=0, column=7, sticky="ew")
        self.plots_frame.bind(
            "<Configure>",
            lambda event: resize_figures(
                event,
                self.fig_plots,
                self.canvas_plots
            )
        )

        self.scatter_plots_selected = self.ax_plots.scatter(
            [], [], s=20, c="black", alpha=0.2, zorder=2, visible=True
        )
        self.scatter_plots_rejected = self.ax_plots.scatter(
            [], [], s=20, c="black", alpha=0.2, zorder=2, visible=False
        )

        # ID annotations on the 2D plots
        self.annotation_plots_selected = AnnotationData(
            self.scatter_plots_selected
        )
        self.annotation_plots_rejected = AnnotationData(
            self.scatter_plots_rejected
        )

        self.id_annotation = self.ax_plots.annotate(
            text='',
            xy=(0, 0),
            xytext=(5, 5),
            textcoords='offset points',
            bbox={'boxstyle': 'round', 'fc': 'w'},
            alpha=0.4,
            visible=False,
            # if annotation_clip=True, hide annotation if xy outside the axes
            annotation_clip=True,
        )
        self.id_annotation.set_in_layout(False)

        self.annotated_event_id = None

    def fill_combobox_x(self, tk_evt: tk.Event) -> None:
        """Fill the list of values of :attr:`combobox_display_x`.

        By choosing one option as a x parameter to display, it removes it
        from the list of options of y-paramter.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind`
            (``'<<ComboboxSelected>>'``).
        """
        vary = self.combobox_display_y.get()
        self.combobox_display_x.configure(values=[
            option.value.entry_name
            for option in PlotOptions if (option.value.entry_name != vary)
        ])

    def fill_combobox_y(self, tk_evt: tk.Event) -> None:
        """Fill the list of values of :attr:`combobox_display_y`.

        By choosing one option as a y parameter to display, it removes it
        from the list of options of x-paramter.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind`
            (``'<<ComboboxSelected>>'``).
        """
        varx = self.combobox_display_x.get()
        self.combobox_display_y.configure(values=[
            option.value.entry_name
            for option in PlotOptions if (option.value.entry_name != varx)
        ])

    def toggle_show_not_selected(self, *_: tuple) -> None:
        """Display selected or rejected events.

        Parameters
        ----------
        _
            Additional positional arguments.
        """
        visible = self.check_var_show_rejected.get()

        self.scatter_core_position_selected.set_visible(not visible)
        self.scatter_core_position_rejected.set_visible(visible)

        self.scatter_plots_selected.set_visible(not visible)
        self.scatter_plots_rejected.set_visible(visible)

        self.top_hist_selected.set_visible(not visible)
        self.top_hist_rejected.set_visible(visible)

        self.right_hist_selected.set_visible(not visible)
        self.right_hist_rejected.set_visible(visible)

        self.canvas_core_position.draw_idle()
        self._set_axes_limits()
        self.canvas_plots.draw_idle()

    def initiate_lists(self) -> None:
        """Initiate the list of selected events.

        Read and store the events of
        :class:`~hpdisplay.gui.event_state.EventState` and define the binning
        edges of each parameter of :class:`PlotOptions`.
        """
        if self.app.hpfiles.is_year_mode:
            for iyear, year in enumerate(self.app.events.hpevents_selected):
                for event in self.app.events.hpevents_selected[iyear]:
                    self.data_list.selected_events.append(event)
        else:
            for event in self.app.events.hpevents_selected[0]:
                self.data_list.selected_events.append(event)

        self.data_list.set_options_bins()

    def _set_axes_limits(self) -> None:
        """Set the limits for the 2D plot.

        For 2D plot, the limits are set considering the margin of the
        parameter, :attr:`~PlotParameter.margin`, while for the histograms,
        the margin is set to 10% of the maximum.
        """
        margin = self.data_list.parameter_x.value.margin
        margin_x = np.abs(self.data_list.parameter_x.value.bins[0]) * margin
        self.ax_plots.set_xlim(
            self.data_list.parameter_x.value.bins[0] - margin_x,
            self.data_list.parameter_x.value.bins[-1] + margin_x
        )

        margin = self.data_list.parameter_y.value.margin
        margin_y = np.abs(self.data_list.parameter_y.value.bins[0]) * margin
        self.ax_plots.set_ylim(
            self.data_list.parameter_y.value.bins[0] - margin_y,
            self.data_list.parameter_y.value.bins[-1] + margin_y
        )

        # The '+1' event is to avoid having identical low and high limits in
        # case there is no event in one list or the other.
        if self.check_var_show_rejected.get():
            self.ax_top.set_ylim(0, np.max(self.counts_x_rejected) * 1.1 + 1)
            self.ax_right.set_xlim(0, np.max(self.counts_y_rejected) * 1.1 + 1)
        else:
            self.ax_top.set_ylim(0, np.max(self.counts_x_selected) * 1.1 + 1)
            self.ax_right.set_xlim(0, np.max(self.counts_y_selected) * 1.1 + 1)

    def plot_core_position(self) -> None:
        """Plot the position of the core on top of Haverah Park map."""
        event = self.app.events.current_event
        x, y = [], []
        for station in event.stations:
            x.append(station.x)
            y.append(station.y)

        # Get the relevant data.
        xcores_selected, xcores_rejected = self.data_list.get_xcores
        ycores_selected, ycores_rejected = self.data_list.get_ycores

        # Fill the scatter plots.
        self.scatter_core_position_selected.set_offsets(
            np.column_stack((xcores_selected, ycores_selected))
        )

        self.scatter_core_position_rejected.set_offsets(
            np.column_stack((xcores_rejected, ycores_rejected))
        )

        # Fill the station positions.
        self.scatter_map.set_offsets(np.column_stack((x, y)))

        # cut_radius = plt.Circle(
        #     (0.1, 0.1), 300., color='red', fill=False, linestyle='dashed'
        # )
        # self.ax_core_position.add_patch(cut_radius)

        self.ax_core_position.set_xlim(min(x) - 500, max(x) + 500)
        self.ax_core_position.set_ylim(min(y) - 500, max(y) + 500)

        self.canvas_core_position.draw_idle()

    def plot_default(self) -> None:
        r"""Plot the default 2D plot and projections.

        The default choise is :math:`\theta = f(\rho(600))`.
        """
        self.ax_plots.set_xlabel(r'$\lg\rho(600)$ / m')
        self.ax_plots.set_ylabel(r'$\theta$ / $^{\circ}$')

        # Get the relevant data and get the counts for the histograms.
        data_x_selected, data_x_rejected = self.data_list.get_data_x
        data_y_selected, data_y_rejected = self.data_list.get_data_y
        self.counts_x_selected = self.data_list.get_counts(
            data_x_selected,
            self.data_list.parameter_x.value.bins
        )
        self.counts_x_rejected = self.data_list.get_counts(
            data_x_rejected,
            self.data_list.parameter_x.value.bins
        )
        self.counts_y_selected = self.data_list.get_counts(
            data_y_selected,
            self.data_list.parameter_y.value.bins
        )
        self.counts_y_rejected = self.data_list.get_counts(
            data_y_rejected,
            self.data_list.parameter_y.value.bins
        )

        # Fill the scatter plots.
        self.scatter_plots_selected.set_offsets(np.column_stack((
            data_x_selected, data_y_selected
        )))
        self.scatter_plots_rejected.set_offsets(np.column_stack((
            data_x_rejected, data_y_rejected
        )))

        # Annotation list of IDs.
        selected_ids, rejected_ids = self.data_list.get_data_id
        self.annotation_plots_selected.event_ids = selected_ids
        self.annotation_plots_rejected.event_ids = rejected_ids

        # Construct histograms' display.
        self.top_hist_selected = self.ax_top.stairs(
            self.counts_x_selected,
            self.data_list.parameter_x.value.bins,
            baseline=0,
            color="black"
        )
        self.right_hist_selected = self.ax_right.stairs(
            self.counts_y_selected,
            self.data_list.parameter_y.value.bins,
            baseline=0,
            color="black",
            orientation="horizontal"
        )

        self.top_hist_rejected = self.ax_top.stairs(
            self.counts_x_rejected,
            self.data_list.parameter_x.value.bins,
            baseline=0,
            color="black",
            visible=False
        )
        self.right_hist_rejected = self.ax_right.stairs(
            self.counts_y_rejected,
            self.data_list.parameter_y.value.bins,
            baseline=0,
            color="black",
            orientation="horizontal",
            visible=False
        )

        # self.ax_plots.autoscale_view()
        self._set_axes_limits()
        self.canvas_plots.draw_idle()

    def update_all_plots(self) -> None:
        """Update the map and plots with the data passing the selection."""
        # self.check_var_show_rejected.set(False)
        self.update_core_position_plot()
        self.update_plots()

    def update_core_position_plot(self) -> None:
        """Update the map with the data passing the selection."""
        xcores_selected, xcores_rejected = self.data_list.get_xcores
        ycores_selected, ycores_rejected = self.data_list.get_ycores

        self.scatter_core_position_selected.set_offsets(
            np.column_stack((xcores_selected, ycores_selected))
        )

        self.scatter_core_position_rejected.set_offsets(
            np.column_stack((xcores_rejected, ycores_rejected))
        )

        self.canvas_core_position.draw_idle()

    def update_plots(self) -> None:
        """Update the 2D plot with the data passing the selection."""
        # Get parameters to display.
        plot_options_x = PlotOptions.from_entry_name(
            self.combobox_display_x.get()
        )
        if plot_options_x is PlotOptions.DEFAULT:
            self.data_list.parameter_x = PlotOptions.RHO600
        else:
            self.data_list.parameter_x = PlotOptions.from_entry_name(
                self.combobox_display_x.get()
            )

        plot_options_y = PlotOptions.from_entry_name(
            self.combobox_display_y.get()
        )
        if plot_options_y is PlotOptions.DEFAULT:
            self.data_list.parameter_y = PlotOptions.ZENITH
        else:
            self.data_list.parameter_y = PlotOptions.from_entry_name(
                self.combobox_display_y.get()
            )

        self.ax_plots.set_xlabel(self.data_list.parameter_x.value.label)
        self.ax_plots.set_ylabel(self.data_list.parameter_y.value.label)

        # Get the relevant data.
        data_x_selected, data_x_rejected = self.data_list.get_data_x
        data_y_selected, data_y_rejected = self.data_list.get_data_y
        self.counts_x_selected = self.data_list.get_counts(
            data_x_selected,
            self.data_list.parameter_x.value.bins
        )
        self.counts_x_rejected = self.data_list.get_counts(
            data_x_rejected,
            self.data_list.parameter_x.value.bins
        )
        self.counts_y_selected = self.data_list.get_counts(
            data_y_selected,
            self.data_list.parameter_y.value.bins
        )
        self.counts_y_rejected = self.data_list.get_counts(
            data_y_rejected,
            self.data_list.parameter_y.value.bins
        )

        # Fill the scatter plots.
        self.scatter_plots_selected.set_offsets(np.column_stack((
            data_x_selected, data_y_selected
        )))
        self.scatter_plots_rejected.set_offsets(np.column_stack((
            data_x_rejected, data_y_rejected
        )))

        # Prepare annotations.
        selected_ids, rejected_ids = self.data_list.get_data_id
        self.annotation_plots_selected.event_ids = selected_ids
        self.annotation_plots_rejected.event_ids = rejected_ids

        # Fill the histograms.
        self.top_hist_selected.set_data(
            values=self.counts_x_selected,
            edges=self.data_list.parameter_x.value.bins,
            baseline=0
        )
        self.right_hist_selected.set_data(
            values=self.counts_y_selected,
            edges=self.data_list.parameter_y.value.bins,
            baseline=0
        )

        self.top_hist_rejected.set_data(
            values=self.counts_x_rejected,
            edges=self.data_list.parameter_x.value.bins,
            baseline=0
        )
        self.right_hist_rejected.set_data(
            values=self.counts_y_rejected,
            edges=self.data_list.parameter_y.value.bins,
            baseline=0
        )

        # self.ax_plots.autoscale_view()
        self._set_axes_limits()
        self.canvas_plots.draw_idle()

    def update_selection(self) -> None:
        """Apply the user selection cuts and display the results."""
        self.data_list.selected_events.clear()
        self.data_list.rejected_events.clear()

        # Convert the selected date in ID.
        selected_date = self.entry_date.get()
        try:
            dt.date.fromisoformat(selected_date)
            year, mth, day = [int(x) for x in self.entry_date.get().split("-")]
            date_start_id = get_observation_id(
                dt.datetime(year, mth, day, 00, 00, 00)
            )
            date_stop_id = get_observation_id(
                dt.datetime(year, mth, day, 23, 59, 59)
            )
        except ValueError:
            date_start_id = 0
            date_stop_id = 3e7
            self.entry_date.set("YYYY-MM-DD")
            raise ValueError("Incorrect date format, should be YYYY-MM-DD !")

        # Define the cuts.
        selector = sel.EventSelector([
            sel.Comparison(
                "energy", operator.gt, self.entry_energy_cut.get() * 1e18
            ),
            sel.Comparison("theta", operator.lt, self.entry_zenith_cut.get()),
            sel.Between(
                "xcore", self.entry_xcore_min.get(), self.entry_xcore_max.get()
            ),
            sel.Between(
                "ycore", self.entry_ycore_min.get(), self.entry_ycore_max.get()
            ),
            sel.Between("event_id", date_start_id, date_stop_id),
        ])

        # Evaluate the cuts for each event and update the lists of events.
        first_position = (0, 0)
        if self.app.hpfiles.is_year_mode:
            for iyear, year in enumerate(self.app.hpfiles.years):
                all_events =\
                    self.app.events.hpevents_selected[iyear]\
                    + self.app.events.hpevents_rejected[iyear]
                all_events.sort()
                all_events_id =\
                    self.app.events.hpevents_selected_id[iyear]\
                    + self.app.events.hpevents_rejected_id[iyear]
                all_events_id.sort()
                self.app.events.hpevents_selected[iyear].clear()
                self.app.events.hpevents_selected_id[iyear].clear()
                self.app.events.hpevents_rejected[iyear].clear()
                self.app.events.hpevents_rejected_id[iyear].clear()

                for event in all_events:

                    selected, rejected = selector.evaluate(event)

                    if selected:
                        self.app.events.hpevents_selected[iyear].append(event)
                        self.app.events.hpevents_selected_id[iyear].append(
                            event.event_id
                        )

                        self.data_list.selected_events.append(event)
                    else:
                        self.app.events.hpevents_rejected[iyear].append(event)
                        self.app.events.hpevents_rejected_id[iyear].append(
                            event.event_id
                        )

                        self.data_list.rejected_events.append(event)

            for iyear, year in enumerate(self.app.hpfiles.years):
                if len(self.app.events.hpevents_selected[iyear]):
                    first_position = (iyear, 0)
                    break

        else:
            all_events =\
                self.app.events.hpevents_selected[0]\
                + self.app.events.hpevents_rejected[0]
            all_events.sort()
            all_events_id =\
                self.app.events.hpevents_selected_id[0]\
                + self.app.events.hpevents_rejected_id[0]
            all_events_id.sort()
            self.app.events.hpevents_selected[0].clear()
            self.app.events.hpevents_selected_id[0].clear()
            self.app.events.hpevents_rejected[0].clear()
            self.app.events.hpevents_rejected_id[0].clear()

            for event in all_events:

                selected, rejected = selector.evaluate(event)

                if selected:
                    self.app.events.hpevents_selected[0].append(event)
                    self.app.events.hpevents_selected_id[0].append(
                        event.event_id
                    )

                    self.data_list.selected_events.append(event)
                else:
                    self.app.events.hpevents_rejected[0].append(event)
                    self.app.events.hpevents_rejected_id[0].append(
                        event.event_id
                    )

                    self.data_list.rejected_events.append(event)

        self.update_all_plots()

        # Display the statistics.
        self.selection_text.configure(state='normal')
        self.selection_text.delete('1.0', tk.END)
        self.selection_text.insert(tk.END, selector.statistics())
        self.selection_text.configure(state='disabled')

        if not len(self.data_list.selected_events):
            tk.messagebox.showinfo(
                title="Selection criteria too strict!",
                message=(
                    f"No events found with the applied criteria!\n"
                    f"The displayed list of events cannot be updated!"
                )
            )
        else:
            self.app.event_page.update_events_list(
                self.app.events.hpevents_selected,
                self.app.events.hpevents_selected_id,
                first_position
            )

    def find_event_in_plot(
        self,
        event: matplotlib.backend_bases.MouseEvent
    ) -> tuple[float, float, int] | None:
        """Find the position and ID of the point hovered over by the mouse.

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).

        Returns
        -------
        tuple[float, float, int] or None
            x-, y-coordinates and ID of the point if it is contained by the
            hovered artist. Return ``None`` if the cursor of the mouse does
            not hover the artist.
        """
        if self.scatter_plots_selected.get_visible():
            annotation_data = self.annotation_plots_selected
        else:
            annotation_data = self.annotation_plots_rejected

        hit, info = annotation_data.artist.contains(event)
        if not hit:
            return None

        index = info["ind"][0]
        artist_data = annotation_data.artist.get_offsets()
        x = artist_data[index][0]
        y = artist_data[index][1]

        return x, y, annotation_data.event_ids[index]

    def get_text_alignment(
        self, event: matplotlib.backend_bases.MouseEvent
    ) -> tuple[str, str]:
        """Get the aligment needed to display the annotation.

        The aligment of the text depends on the corner of the plot where it
        is displayed, to avoid displaying an annotation outside the plot.

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).

        Returns
        -------
        tuple[str, str]
            X alignment (``"right"`` or ``"left"``) and Y alignment
            (``"top"`` or ``"bottom"``).
        """
        bbox = self.ax_plots.get_window_extent()

        is_above_center_x = event.x > bbox.x0 + bbox.width / 2
        is_above_center_y = event.y > bbox.y0 + bbox.height / 2

        return (
            "right" if is_above_center_x else "left",
            "top" if is_above_center_y else "bottom"
        )

    def show_event_id(
        self, event: matplotlib.backend_bases.MouseEvent
    ) -> None:
        """Annotate plot with the ID of the event hovered over by the mouse.

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).
        """
        event_data = self.find_event_in_plot(event)

        # Mouse not hover any point or has left a point, hide annotation.
        if event_data is None:
            if self.annotated_event_id is not None:
                self.id_annotation.set_visible(False)
                self.annotated_event_id = None
                self.canvas_plots.draw_idle()

            return

        # Get the aligment of the annotation.
        x, y, event_id = event_data
        ha, va = self.get_text_alignment(event)

        # Already on this point, nothing change.
        if (
            self.annotated_event_id == event_id
            and self.id_annotation.get_ha() == ha
            and self.id_annotation.get_va() == va
        ):
            return

        # Show/update the annotation.
        self.annotated_event_id = event_id

        self.id_annotation.xy = (x, y)
        self.id_annotation.set_ha(ha)
        self.id_annotation.set_va(va)
        self.id_annotation.set_text(str(event_id))
        self.id_annotation.set_visible(True)

        self.canvas_plots.draw_idle()

    def select_event(self, event: matplotlib.backend_bases.MouseEvent) -> None:
        """Select the event hovered over by the mouse.

        Select the event and display it in the event tab
        (:class:`~hpdisplay.gui.event_page.EventPage`).

        Parameters
        ----------
        event
            MouseEvent (keys, positions, etc.).
        """
        self.search_event(self.annotated_event_id)

    ###########################################################################
    ###########################################################################
    # For debugging.
    def _print_plot_sizes(self):
        self.canvas_plots.draw()

        fig_width, fig_height = self.fig_plots.canvas.get_width_height()
        tk_width = self.canvas_plots.get_tk_widget().winfo_width()
        tk_height = self.canvas_plots.get_tk_widget().winfo_height()

        print(f"Tk widget : {tk_width} × {tk_height} px")
        print(f"Figure    : {fig_width} × {fig_height} px")

        for name, ax in (
            ("top", self.ax_top),
            ("plots", self.ax_plots),
            ("right", self.ax_right),
        ):
            bbox = ax.get_window_extent()
            print(
                f"{name:>6}: "
                f"{bbox.width:.1f} × {bbox.height:.1f} px "
                f"at ({bbox.x1:.1f}, {bbox.y1:.1f})"
            )
