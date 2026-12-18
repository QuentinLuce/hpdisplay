import logging
import threading
import numpy as np
from dataclasses import replace
from typing import Callable

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from tkinter import filedialog as fd

from hpdisplay import ldf
from hpdisplay.event import Event
from hpdisplay.custom_logger import LoggingHandler
from hpdisplay.event_reader import process_one_event
from hpdisplay.station import StationError, read_station_file


_ROW_HEIGHT = 5
_COLUMN_WIDTH = 5
_ENTRY_WIDTH = 10


class LDFPopUpFrame(ttk.Frame):
    """Popup window to configure and run the reconstruction of the LDF.

    Parameters
    ----------
    event
        Event to be analyzed.
    ldf_options
        Options to build the model to fit and configure the minization.
    ldf_model
        Builder of the model to be minimized during the fit procedure.
    master
        Parent widget.
    is_global
        Whether or not the window is merged with the popup window of the
        geometry.
    on_fit_finished
        Function defining what to do after a successful reconstruction.
    **kwargs
        Additional keyword arguments passed to
        :class:`~tkinter.ttk.Frame`.

    Attributes
    ----------
    event : ~hpdisplay.event.Event
        Reference to the event to analyze.
    master : tkinter.ttk.Frame
        Reference to the parent widget.
    ldf_options : ~hpdisplay.ldf.LDFOptions
        Reference to the options of the LDF reconstruction.
    ldf_model : ~hpdisplay.ldf.LDFModel
        Reference to the model builder of the LDF reconstruction.
    on_fit_finished : Callable
        Reference to what to do after the selection.
    logger
        Logger for the display of the results in a :class:`tk.ScrolledText`.
    """

    def __init__(
        self,
        event: Event,
        ldf_options: ldf.LDFOptions,
        ldf_model: ldf.LDFModel,
        master: tk.Misc,
        is_global: bool = False,
        on_fit_finished: Callable | None = None,
        **kwargs
    ) -> None:
        super().__init__(master, **kwargs)

        self.event = event
        self.master = master
        self.ldf_options = ldf_options
        self.ldf_model = ldf_model
        if on_fit_finished is not None:
            self.on_fit_finished = on_fit_finished
        else:
            self.on_fit_finished = lambda *args: None

        self.logger = logging.getLogger("hpdisplay.ldf")

        if not is_global:
            self.grid(sticky="nsew")
            self.build_UI(is_global)
            self.update_button_for_multiplicity()

    def build_UI(self, is_global: bool = False, row_index: int = 1) -> int:
        r"""Construct the interface to reconstruct the LDF.

        It is composed of the following widgets:

        - For the configuration of the options:

            - an entry for the density threshold,
            - a combobox to fit the core coordinates in ground/shower plane,
            - a combobox to fit :math:`k` or :math:`\rho(600)` ,
            - a combobox to select minimizer [migrad, minos, simplex],
            - a combobox to select the level of verbosity,
            - a checkbutton to choose whether or not using modified LDF for
              large distances
            - a checkbutton to choose whether or not scanning in core position
              over the array.

        - For each fit parameter, entries to set the initial value, the lower
          and upper limits, and a checkbutton to fix the parameter are coded.
          The parameters to be fitted are:

            - the normalization :math:`k`, or the shower size
              :math:`\rho(600)`,
            - the x coordinate of the shower core, xcore,
            - the y coordinate of the shower core, ycore,
            - the z coordinate of the shower core, zcore,
            - the slope of the LDF, :math:`eta`.

        - A ScrolledText window to display the results of the reconstruction.

        Parameters
        ----------
        is_global
            Whether or not the window is merged with the popup window of the
            geometry. Default is ``False``.
        row_index
            Starting row to place a widget. Default is ``1``.

        Returns
        -------
        int
            Index of the last row used to place a widget.
        """
        label_general = ttk.Label(
            self,
            text="General options of the LDF fit:",
            font='Helvetica 10 bold'
        )
        label_general.grid(row=row_index, column=0, columnspan=3, sticky="w")
        row_index += 1

        # Density threshold option
        label_density_threshold = ttk.Label(
            self,
            text="Density threshold / m\u207b\u00b2:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_density_threshold.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.entry_density_threshold = tk.DoubleVar(
            value=self.ldf_options.density_threshold
        )
        set_density_threshold = ttk.Entry(
            self,
            width=20,
            textvariable=self.entry_density_threshold
        )
        set_density_threshold.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Choice of the plane where to do the fit
        label_fitplane = ttk.Label(
            self,
            text="Fit core coordinates in:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_fitplane.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_fitplane = tk.StringVar(value="ground plane")
        combobox_fitplane = ttk.Combobox(
            self,
            values=[plane.value for plane in ldf.FitPlane],
            textvariable=self.combo_var_fitplane
        )
        combobox_fitplane.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Choice of the normalization
        label_fit_normalization = ttk.Label(
            self,
            text="Fit k or \u03c1(600):",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_fit_normalization.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_normalization = tk.StringVar(value="\u03c1(600)")
        self.combo_var_normalization.trace_add(
            "write", self.toggle_normalization_mode
        )
        combobox_fit_normalization = ttk.Combobox(
            self,
            values=[
                normalization.value for normalization in ldf.Normalization
            ],
            textvariable=self.combo_var_normalization
        )
        combobox_fit_normalization.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Choice of the minimizer
        label_minimizer = ttk.Label(
            self,
            text="Minimizer:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_minimizer.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_minimizer = tk.StringVar(value="migrad")
        combobox_minimizer = ttk.Combobox(
            self,
            values=["migrad", "minos", "simplex"],
            textvariable=self.combo_var_minimizer
        )
        combobox_minimizer.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Choice of the verbosity level
        label_verbosity = ttk.Label(
            self,
            text="Verbosity level:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_verbosity.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_verbosity = tk.StringVar(value="Default level")
        combobox_verbosity = ttk.Combobox(
            self,
            values=[level.display_name for level in ldf.Verbosity],
            textvariable=self.combo_var_verbosity
        )
        combobox_verbosity.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Option to use the large distance LDF
        self.check_var_large_distance = tk.BooleanVar(value=False)
        check_button_large_distance = tk.Checkbutton(
            self,
            text="Use of large distance LDF shape?",
            variable=self.check_var_large_distance
        )
        check_button_large_distance.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w")
        row_index += 1

        # Option to scan for different initial values of the core position
        self.check_var_changecore = tk.BooleanVar(value=False)
        check_button_changecore = tk.Checkbutton(
            self,
            text="Allow for scan in core position?",
            variable=self.check_var_changecore
        )
        check_button_changecore.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Set and reset buttons
        set_options_button = ttk.Button(
            self,
            text="Set options",
            command=self.set_options
        )
        set_options_button.grid(row=row_index-4, column=4)

        reset_options_button = ttk.Button(
            self,
            text="Reset options",
            command=self.reset_options
        )
        reset_options_button.grid(row=row_index-3, column=4)

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=1, columnspan=3, sticky="ew")
        row_index += 1

        # Parameters part
        label_parameters = ttk.Label(
            self,
            text="Parameters of the LDF fit:",
            font='Helvetica 10 bold'
        )
        label_parameters.grid(
            row=row_index,
            column=0,
            columnspan=3,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            sticky="w"
        )
        row_index += 1

        label_parameter_value = ttk.Label(
            self,
            text="Value",
            font='Helvetica 10'
        )
        label_parameter_value.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_min = ttk.Label(
            self,
            text="Lower limit",
            font='Helvetica 10'
        )
        label_parameter_min.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_max = ttk.Label(
            self,
            text="Upper limit",
            font='Helvetica 10'
        )
        label_parameter_max.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_fixed = ttk.Label(
            self,
            text="Fixed?",
            font='Helvetica 10'
        )
        label_parameter_fixed.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Normalization
        self.label_normalization_to_fit = ttk.Label(
            self,
            text="\u03c1(600) / m\u207b\u00b2",
            font='Helvetica 10'
        )
        self.label_normalization_to_fit.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_normalization_to_fit = tk.DoubleVar(
            value=self.ldf_model.rho600.value
        )
        set_value_normalization_to_fit = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_normalization_to_fit,
            justify=tk.CENTER
        )
        set_value_normalization_to_fit.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_normalization_to_fit = tk.DoubleVar(
            value=self.ldf_model.rho600.min_value
        )
        set_min_normalization_to_fit = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_normalization_to_fit,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_min_normalization_to_fit.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_normalization_to_fit = tk.DoubleVar(
            value=self.ldf_model.rho600.max_value
        )
        set_max_normalization_to_fit = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_normalization_to_fit,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_max_normalization_to_fit.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_normalization_to_fit = tk.BooleanVar(
            value=self.ldf_model.rho600.is_fixed
        )
        check_button_normalization_to_fit = tk.Checkbutton(
            self, text="", variable=self.check_var_normalization_to_fit
        )
        check_button_normalization_to_fit.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # x core
        label_xcore = ttk.Label(
            self, text="xcore / m", font='Helvetica 10'
        )
        label_xcore.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_xcore = tk.DoubleVar(
            value=np.round(self.ldf_model.xcore.value, 2)
        )
        set_value_xcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_xcore,
            justify=tk.CENTER
        )
        set_value_xcore.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_xcore = tk.DoubleVar(
            value=self.ldf_model.xcore.min_value
        )
        set_min_xcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_xcore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_min_xcore.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_xcore = tk.DoubleVar(
            value=self.ldf_model.xcore.max_value
        )
        set_max_xcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_xcore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_max_xcore.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_xcore = tk.DoubleVar(
            value=self.ldf_model.xcore.is_fixed
        )
        check_button_xcore = tk.Checkbutton(
            self, text="", variable=self.check_var_xcore
        )
        check_button_xcore.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # y core
        label_ycore = ttk.Label(
            self, text="ycore / m", font='Helvetica 10'
        )
        label_ycore.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_ycore = tk.DoubleVar(
            value=np.round(self.ldf_model.ycore.value, 2)
        )
        set_value_ycore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_ycore,
            justify=tk.CENTER
        )
        set_value_ycore.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_ycore = tk.DoubleVar(
            value=self.ldf_model.ycore.min_value
        )
        set_min_ycore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_ycore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_min_ycore.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_ycore = tk.DoubleVar(
            value=self.ldf_model.ycore.max_value
        )
        set_max_ycore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_ycore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_max_ycore.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_ycore = tk.DoubleVar(
            value=self.ldf_model.ycore.is_fixed
        )
        check_button_ycore = tk.Checkbutton(
            self, text="", variable=self.check_var_ycore
        )
        check_button_ycore.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # z core
        label_zcore = ttk.Label(
            self, text="zcore / m", font='Helvetica 10'
        )
        label_zcore.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_zcore = tk.DoubleVar(
            value=np.round(self.ldf_model.zcore.value, 2)
        )
        set_value_zcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_zcore,
            justify=tk.CENTER
        )
        set_value_zcore.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_zcore = tk.DoubleVar(
            value=self.ldf_model.zcore.min_value
        )
        self.set_min_zcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_zcore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        self.set_min_zcore.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_zcore = tk.DoubleVar(
            value=self.ldf_model.zcore.max_value
        )
        self.set_max_zcore = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_zcore,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        self.set_max_zcore.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_zcore = tk.IntVar(value=0)
        self.check_button_zcore = tk.Checkbutton(
            self, text="", variable=self.check_var_zcore
        )
        self.check_button_zcore.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Slope of the LDF
        label_eta = ttk.Label(
            self, text="\u03b7", font='Helvetica 10'
        )
        label_eta.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_eta = tk.DoubleVar(
            value=np.round(self.ldf_model.eta.value, 2)
        )
        set_value_eta = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_eta,
            justify=tk.CENTER
        )
        set_value_eta.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_eta = tk.DoubleVar(
            value=self.ldf_model.eta.min_value
        )
        self.set_min_eta = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_eta,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        self.set_min_eta.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_eta = tk.DoubleVar(
            value=self.ldf_model.eta.max_value
        )
        self.set_max_eta = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_eta,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        self.set_max_eta.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_eta = tk.IntVar(value=0)
        self.check_button_eta = tk.Checkbutton(
            self, text="", variable=self.check_var_eta
        )
        self.check_button_eta.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Set and reset values buttons
        set_values_button = ttk.Button(
            self, text="Set values", command=self.set_values
        )
        set_values_button.grid(row=row_index, column=1)

        reset_values_button = ttk.Button(
            self, text="Reset values", command=self.reset_values
        )
        reset_values_button.grid(row=row_index, column=2)
        row_index += 1

        # In case, this popup is merged with the geometry one, stop here.
        if is_global:
            return row_index

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=1, columnspan=3, sticky="ew")
        row_index += 1

        # Run and exit buttons
        reconstruction_button = ttk.Button(
            self, text="Do the fit", command=self.reconstruct_event
        )
        reconstruction_button.grid(row=row_index, column=1, columnspan=2)

        exit_button = ttk.Button(
            self, text="Exit", command=self.destroy_popup
        )
        exit_button.grid(row=row_index, column=4)

        # ScrolledText to display the results
        self.rowconfigure(0, weight=1)
        self.columnconfigure(6, weight=1)

        self.ldf_scrolledtext = ScrolledText(self, state="disabled")
        self.ldf_scrolledtext.grid(
            row=0, column=6, rowspan=row_index, columnspan=5, sticky="nsew"
        )
        self.ldf_handler = LoggingHandler(self.ldf_scrolledtext)
        formatter = logging.Formatter('%(message)s')
        self.ldf_handler.setFormatter(formatter)
        self.logger.addHandler(self.ldf_handler)

        clear_button = ttk.Button(
            self, text="Clear log", command=self.clear_log
        )
        clear_button.grid(row=row_index, column=7)

        save_button = ttk.Button(
            self, text="Save log", command=self.save_log
        )
        save_button.grid(row=row_index, column=8)

        return 1

    def update_button_for_multiplicity(self) -> None:
        """Update the buttons of eta and zcore.

        Depending on the number of stations participating in the
        reconstruction (multiplicity), the slope of the LDF and/or
        the altitude of the shower core might not be constrained
        enough and thus are fixed during the minimization.

        See :meth:`~hpdisplay.ldf.LDFModel.check_multiplicity` for
        more details.
        """
        multiplicity = len([
            station for station in self.event.stations
            if ((station.error_code is StationError.NO_ERROR)
                and (station.density > self.ldf_options.density_threshold))
        ])

        fixed_eta, fixed_altitude =\
            self.ldf_model.check_multiplicity(multiplicity)

        value = 1 if fixed_altitude else 0
        state = "disabled" if fixed_altitude else "normal"
        self.check_var_zcore.set(value)
        self.set_min_zcore.configure(state=state)
        self.set_max_zcore.configure(state=state)
        self.check_button_zcore.configure(state=state)

        value = 1 if fixed_eta else 0
        state = "disabled" if fixed_eta else "normal"
        self.check_var_eta.set(value)
        self.set_min_eta.configure(state=state)
        self.set_max_eta.configure(state=state)
        self.check_button_eta.configure(state=state)

    def update_popup(
        self,
        event: Event,
        ldf_options: ldf.LDFOptions,
        ldf_model: ldf.LDFModel
    ) -> None:
        """Update the entries and buttons of the pop-up window.

        Parameters
        ----------
        event
            New event to analyze.
        ldf_options
            New options to configure the minization.
        ldf_model
            New builder of the model to be minimized during the fit procedure.

        Notes
        -----
        If the popup window does not exit, do nothing.
        """
        if not self.winfo_exists():
            return

        self.event = event
        self.ldf_options = ldf_options
        self.ldf_model = ldf_model

        self.entry_density_threshold.set(ldf_options.density_threshold)
        self.combo_var_normalization.set(
            ldf_options.normalization_to_fit.value
        )
        self.check_var_changecore.set(ldf_options.change_core)
        self.combo_var_fitplane.set(ldf_options.fit_plane.value)
        self.combo_var_verbosity.set(
            ldf.Verbosity.from_value(ldf_options.verbosity)
        )
        self.combo_var_minimizer.set(ldf_options.minimizer)
        self.check_var_large_distance.set(ldf_options.use_large_distance)

        rho600 = ldf_model.rho600
        self.entry_value_normalization_to_fit.set(np.round(rho600.value, 2))
        self.entry_min_normalization_to_fit.set(np.round(rho600.min_value, 2))
        self.entry_max_normalization_to_fit.set(np.round(rho600.max_value, 2))
        self.check_var_normalization_to_fit.set(rho600.is_fixed)

        xcore = ldf_model.xcore
        self.entry_value_xcore.set(np.round(xcore.value, 2))
        self.entry_min_xcore.set(np.round(xcore.min_value, 2))
        self.entry_max_xcore.set(np.round(xcore.max_value, 2))
        self.check_var_xcore.set(xcore.is_fixed)

        ycore = ldf_model.ycore
        self.entry_value_ycore.set(np.round(ycore.value, 2))
        self.entry_min_ycore.set(np.round(ycore.min_value, 2))
        self.entry_max_ycore.set(np.round(ycore.max_value, 2))
        self.check_var_ycore.set(ycore.is_fixed)

        zcore = ldf_model.zcore
        self.entry_value_zcore.set(np.round(zcore.value, 2))
        self.entry_min_zcore.set(np.round(zcore.min_value, 2))
        self.entry_max_zcore.set(np.round(zcore.max_value, 2))
        self.check_var_zcore.set(zcore.is_fixed)

        eta = ldf_model.eta
        self.entry_value_eta.set(np.round(eta.value, 2))
        self.entry_min_eta.set(np.round(eta.min_value, 2))
        self.entry_max_eta.set(np.round(eta.max_value, 2))
        self.check_var_eta.set(eta.is_fixed)

        self.update_button_for_multiplicity()

    def destroy_popup(self) -> None:
        """Destroy the pop-up window and clear the handler list."""
        self.logger.handlers.clear()
        self.master.destroy()

    def save_log(self) -> None:
        """Save the log printed on the ScrolledText widget."""
        filename = fd.asksaveasfilename(
            defaultextension=".dat",
            initialdir="./logs/",
            filetypes=[("Data files", "*.dat"), ("All files", "*.*")],
            initialfile=f"ldf_log_{self.event.event_id}.dat"
        )
        try:
            with open(filename, "w") as file:
                content = self.ldf_scrolledtext.get(1., tk.END)
                file.write(content)

        except tk.TclError:
            print("Error while saving file")
            return

    def clear_log(self) -> None:
        """Clear the ScrolledText widget."""
        self.ldf_scrolledtext.configure(state='normal')
        self.ldf_scrolledtext.delete('1.0', tk.END)
        self.ldf_scrolledtext.configure(state='disabled')

    def toggle_normalization_mode(self, *_) -> None:
        """Switch the label and entry of the normalization or shower size."""
        normalization_to_fit = ldf.Normalization(
            self.combo_var_normalization.get()
        )
        if normalization_to_fit is ldf.Normalization.RHO600:
            self.label_normalization_to_fit.config(
                text="\u03c1(600) / m\u207b\u00b2"
            )
            parameter = self.ldf_model.rho600
        else:
            self.label_normalization_to_fit.config(text="normalization k")
            parameter = self.ldf_model.k

        self.entry_value_normalization_to_fit.set(parameter.value)
        self.entry_min_normalization_to_fit.set(parameter.min_value)
        self.entry_max_normalization_to_fit.set(parameter.max_value)
        self.check_var_normalization_to_fit.set(parameter.is_fixed)

    def set_options(self) -> None:
        """Pass the options into the LDFOptions object."""
        self.ldf_options = replace(
            self.ldf_options,
            density_threshold=self.entry_density_threshold.get(),
            normalization_to_fit=ldf.Normalization(
                self.combo_var_normalization.get()
            ),
            change_core=self.check_var_changecore.get(),
            fit_plane=ldf.FitPlane(self.combo_var_fitplane.get()),
            minimizer=self.combo_var_minimizer.get(),
            use_large_distance=self.check_var_large_distance.get(),
            verbosity=ldf.Verbosity.from_name(self.combo_var_verbosity.get())
        )

        # To avoid starting from a previous reconstruction
        self.reset_values()

    def reset_options(self) -> None:
        """Reset the options of the LDFOptions object to the default ones."""
        del self.ldf_options

        self.ldf_options = ldf.LDFOptions()
        self.entry_density_threshold.set(self.ldf_options.density_threshold)
        self.combo_var_normalization.set(
            self.ldf_options.normalization_to_fit.value
        )
        self.check_var_changecore.set(self.ldf_options.change_core)
        self.combo_var_fitplane.set(self.ldf_options.fit_plane.value)
        self.combo_var_minimizer.set(self.ldf_options.minimizer)
        self.check_var_large_distance.set(self.ldf_options.use_large_distance)
        self.combo_var_verbosity.set(
            ldf.Verbosity.from_value(self.ldf_options.verbosity)
        )

        self.reset_values()

    def set_values(self):
        """Pass the values into the LDFModel object."""
        normalization_to_fit = ldf.Normalization(
            self.combo_var_normalization.get()
        )
        norm_value = self.entry_value_normalization_to_fit.get()
        norm_min = self.entry_min_normalization_to_fit.get()
        norm_max = self.entry_max_normalization_to_fit.get()
        norm_is_fixed = self.check_var_normalization_to_fit.get()

        if normalization_to_fit is ldf.Normalization.RHO600:
            self.ldf_model.rho600 = replace(
                self.ldf_model.rho600,
                value=norm_value,
                min_value=norm_min,
                max_value=norm_max,
                is_fixed=norm_is_fixed
            )
        else:
            self.ldf_model.k = replace(
                self.ldf_model.k,
                value=norm_value,
                min_value=norm_min,
                max_value=norm_max,
                is_fixed=norm_is_fixed
            )

        self.ldf_model.xcore = replace(
            self.ldf_model.xcore,
            value=self.entry_value_xcore.get(),
            min_value=self.entry_min_xcore.get(),
            max_value=self.entry_max_xcore.get(),
            is_fixed=self.check_var_xcore.get()
        )

        self.ldf_model.ycore = replace(
            self.ldf_model.ycore,
            value=self.entry_value_ycore.get(),
            min_value=self.entry_min_ycore.get(),
            max_value=self.entry_max_ycore.get(),
            is_fixed=self.check_var_ycore.get()
        )

        self.ldf_model.zcore = replace(
            self.ldf_model.zcore,
            value=self.entry_value_zcore.get(),
            min_value=self.entry_min_zcore.get(),
            max_value=self.entry_max_zcore.get(),
            is_fixed=self.check_var_zcore.get()
        )

        self.ldf_model.eta = replace(
            self.ldf_model.eta,
            value=self.entry_value_eta.get(),
            min_value=self.entry_min_eta.get(),
            max_value=self.entry_max_eta.get(),
            is_fixed=self.check_var_eta.get()
        )

    def reset_values(self):
        """Reset the parameter values of the LDFModel to the default ones."""
        del self.ldf_model

        self.ldf_model = ldf.LDFModel(
            self.event, self.ldf_options.density_threshold
        )

        if self.ldf_options.normalization_to_fit is ldf.Normalization.RHO600:
            parameter = self.ldf_model.rho600
        else:
            parameter = self.ldf_model.k

        self.entry_value_normalization_to_fit.set(
            np.round(parameter.value, 2)
        )
        self.entry_min_normalization_to_fit.set(
            np.round(parameter.min_value, 2)
        )
        self.entry_max_normalization_to_fit.set(
            np.round(parameter.max_value, 2)
        )
        self.check_var_normalization_to_fit.set(parameter.is_fixed)

        self.entry_value_xcore.set(np.round(self.ldf_model.xcore.value, 2))
        self.entry_min_xcore.set(np.round(self.ldf_model.xcore.min_value, 2))
        self.entry_max_xcore.set(np.round(self.ldf_model.xcore.max_value, 2))
        self.check_var_xcore.set(self.ldf_model.xcore.is_fixed)

        self.entry_value_ycore.set(np.round(self.ldf_model.ycore.value, 2))
        self.entry_min_ycore.set(np.round(self.ldf_model.ycore.min_value, 2))
        self.entry_max_ycore.set(np.round(self.ldf_model.ycore.max_value, 2))
        self.check_var_ycore.set(self.ldf_model.ycore.is_fixed)

        self.entry_value_zcore.set(np.round(self.ldf_model.zcore.value, 2))
        self.entry_min_zcore.set(np.round(self.ldf_model.zcore.min_value, 2))
        self.entry_max_zcore.set(np.round(self.ldf_model.zcore.max_value, 2))
        self.check_var_zcore.set(self.ldf_model.zcore.is_fixed)

        self.entry_value_eta.set(np.round(self.ldf_model.eta.value, 2))
        self.entry_min_eta.set(np.round(self.ldf_model.eta.min_value, 2))
        self.entry_max_eta.set(np.round(self.ldf_model.eta.max_value, 2))
        self.check_var_eta.set(self.ldf_model.eta.is_fixed)

        self.update_button_for_multiplicity()

    def reconstruct_event(self) -> None:
        """Reconstruct the event in parallel to the display of the results."""
        self.logger.setLevel(self.ldf_options.verbosity)

        thread = threading.Thread(
            target=self.run_reconstruction,
            daemon=True
        )
        thread.start()

    def run_reconstruction(self) -> None:
        """Run the reconstruction of the event.

        Define the fitter of the LDF with the options and parameters as set
        in the interface.
        """
        ldf_fitter = ldf.LDFFitter(
            self.event,
            self.ldf_options,
            self.ldf_model
        )
        ldf_fitter.run_minimization()

        self.on_fit_finished(ldf_fitter)


###############################################################################
###############################################################################
def _on_fit_finished_debug(ldf_fitter: ldf.LDFFitter) -> None:
    print("Fit finished successfully!")


def main() -> None:
    """Test of the module 'ldf_popup.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - ldf pop-up")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    if hpevent is None:
        return

    ldf_options = ldf.LDFOptions()
    ldf_model = ldf.LDFModel(hpevent, ldf_options.density_threshold)
    ldf_popup = LDFPopUpFrame(
        event=hpevent,
        ldf_options=ldf_options,
        ldf_model=ldf_model,
        master=window,
        on_fit_finished=_on_fit_finished_debug
    )

    window.mainloop()


if __name__ == "__main__":
    main()
