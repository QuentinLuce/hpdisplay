import logging
import threading
import numpy as np
from dataclasses import replace
from typing import Callable

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from tkinter import filedialog as fd

from hpdisplay.event import Event
import hpdisplay.arrival_direction as ad
from hpdisplay.custom_logger import LoggingHandler
from hpdisplay.event_reader import process_one_event
from hpdisplay.station import StationError, read_station_file


_ROW_HEIGHT = 5
_COLUMN_WIDTH = 5
_ENTRY_WIDTH = 10


class GeometryPopUpFrame(ttk.Frame):
    """Popup window to configure and run the time reconstruction.

    Parameters
    ----------
    event
        Event to be analyzed.
    geom_options
        Options to build the model to fit and configure the minization.
    geom_model
        Builder of the model to be minimized during the fit procedure.
    master
        Parent widget.
    is_global
        Whether or not the window is merged with the popup window of the
        LDF.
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
    geom_options : ~hpdisplay.arrival_direction.GeometryOptions
        Reference to the options of the time reconstruction.
    geom_model : ~hpdisplay.arrival_direction.GeometryModel
        Reference to the model builder of the time reconstruction.
    on_fit_finished : Callable
        Reference to what to do after the selection.
    logger
        Logger for the display of the results in a :class:`tk.ScrolledText`.
    """

    def __init__(
        self,
        event: Event,
        geom_options: ad.GeometryOptions,
        geom_model: ad.GeometryModel,
        master: tk.Toplevel | tk.Tk,
        is_global: bool = False,
        on_fit_finished: Callable | None = None,
        **kwargs
    ) -> None:
        super().__init__(master, **kwargs)

        self.event = event
        self.master = master
        self.geom_options = geom_options
        self.geom_model = geom_model
        if on_fit_finished is None:
            self.on_fit_finished = lambda *args: None
        else:
            self.on_fit_finished = on_fit_finished

        self.logger = logging.getLogger("hpdisplay.time")

        if not is_global:
            self.grid(sticky="nsew")
            self.build_UI(is_global)

    def build_UI(self, is_global: bool = False, row_index: int = 1) -> int:
        r"""Construct the interface to reconstruct the arrival direction.

        It is composed of the following widgets:

        - For the configuration of the options:

            - a combobox to do the reconstruction with all stations or just
              the A-stations,
            - a combobox choose the reference station among the selected ones,
            - a combobox to choose the shape of the front [plane, curved],
            - a combobox to select minimizer [migrad, minos, simplex],
            - a combobox to select the level of verbosity.

        - For each fit parameter, entries to set the initial value, the lower
          and upper limits, and a checkbutton to fix the parameter are coded.
          The parameters to be fitted are:

            - cosine :math:`u`
            - cosine :math:`v`
            - the radius of curvature of the shower front.

        - A ScrolledText window to display the results of the reconstruction.

        Parameters
        ----------
        is_global
            Whether or not the window is merged with the popup window of the
            LDF. Default is ``False``.
        row_index
            Starting row to place a widget. Default is ``1``.

        Returns
        -------
        int
            Index of the last row used to place a widget.
        """
        label_general = ttk.Label(
            self,
            text="General options of the geometrical fit:",
            font='Helvetica 10 bold'
        )
        label_general.grid(row=row_index, column=0, columnspan=4, sticky="w")
        row_index += 1

        # Selection of the stations
        label_selection = ttk.Label(
            self,
            text="Selected stations:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_selection.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_selection = tk.StringVar(
            value="all stations with timing"
        )
        combobox_selection = ttk.Combobox(
            self,
            values=[selection.value for selection in ad.SelectedStations],
            textvariable=self.combo_var_selection
        )
        combobox_selection.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        combobox_selection.bind(
            '<<ComboboxSelected>>', self.fill_combobox_reference
        )
        row_index += 1

        # Selection of the station to use as reference
        label_reference = ttk.Label(
            self,
            text="Reference station:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_reference.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_reference = tk.StringVar(
            value=self.geom_model.stations[0].station_id
        )
        self.combobox_reference = ttk.Combobox(
            self,
            values=[
                station.station_id for station in self.geom_model.stations
            ],
            textvariable=self.combo_var_reference
        )
        self.combobox_reference.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        row_index += 1

        # Selection of the shape of the front
        label_front = ttk.Label(
            self,
            text="Shape of the shower front:",
            font='Helvetica 10',
            justify=tk.LEFT
        )
        label_front.grid(
            row=row_index,
            column=0,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        self.combo_var_front = tk.StringVar(
            value=ad.FrontShape.PLANE.value
        )
        combobox_front = ttk.Combobox(
            self,
            values=[front.value for front in ad.FrontShape],
            textvariable=self.combo_var_front
        )
        combobox_front.grid(
            row=row_index,
            column=2,
            padx=_COLUMN_WIDTH,
            pady=_ROW_HEIGHT,
            columnspan=2,
            sticky="w"
        )
        combobox_front.bind(
            '<<ComboboxSelected>>', self.toggle_curvature
        )
        row_index += 1

        # Choice of the minimizer
        label_minimizer = ttk.Label(
            self, text="Minimizer:", font='Helvetica 10', justify=tk.LEFT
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
            values=[level.display_name for level in ad.Verbosity],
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

        # Set and reset buttons
        set_options_button = ttk.Button(
            self, text="Set options", command=self.set_options
        )
        set_options_button.grid(row=row_index-4, column=4)

        reset_options_button = ttk.Button(
            self, text="Reset options", command=self.reset_options
        )
        reset_options_button.grid(row=row_index-3, column=4)

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=1, columnspan=3, sticky="ew")
        row_index += 1

        # Parameters part
        label_parameters = ttk.Label(
            self,
            text="Parameters of the geometrical fit:",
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
            self, text="Value", font='Helvetica 10'
        )
        label_parameter_value.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_min = ttk.Label(
            self, text="Lower limit", font='Helvetica 10'
        )
        label_parameter_min.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_max = ttk.Label(
            self, text="Upper limit", font='Helvetica 10'
        )
        label_parameter_max.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        label_parameter_fixed = ttk.Label(
            self, text="Fixed?", font='Helvetica 10'
        )
        label_parameter_fixed.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Cosine u
        label_u = ttk.Label(self, text="u", font='Helvetica 10')
        label_u.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_u = tk.DoubleVar(
            value=np.round(self.geom_model.u.value, 2)
        )
        set_value_u = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_u,
            justify=tk.CENTER
        )
        set_value_u.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_u = tk.DoubleVar(
            value=self.geom_model.u.min_value
        )
        set_min_u = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_u,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_min_u.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_u = tk.DoubleVar(
            value=self.geom_model.u.max_value
        )
        set_max_u = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_u,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_max_u.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_u = tk.DoubleVar(
            value=self.geom_model.u.is_fixed
        )
        check_button_u = tk.Checkbutton(
            self, text="", variable=self.check_var_u
        )
        check_button_u.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Cosine v
        label_v = ttk.Label(self, text="v", font='Helvetica 10')
        label_v.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_v = tk.DoubleVar(
            value=np.round(self.geom_model.v.value, 2)
        )
        set_value_v = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_v,
            justify=tk.CENTER
        )
        set_value_v.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_v = tk.DoubleVar(
            value=self.geom_model.v.min_value
        )
        set_min_v = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_v,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_min_v.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_v = tk.DoubleVar(
            value=self.geom_model.v.max_value
        )
        set_max_v = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_v,
            justify=tk.CENTER,
            disabledbackground="lightgrey"
        )
        set_max_v.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_v = tk.DoubleVar(
            value=self.geom_model.v.is_fixed
        )
        check_button_v = tk.Checkbutton(
            self, text="", variable=self.check_var_v
        )
        check_button_v.grid(
            row=row_index, column=4, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        row_index += 1

        # Radius of curvature
        if self.combo_var_front.get() == ad.FrontShape.CURVED.value:
            state = "normal"
        else:
            state = "disabled"

        label_curvature = ttk.Label(
            self, text="curvature / km", font='Helvetica 10'
        )
        label_curvature.grid(
            row=row_index, column=0, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_value_curvature = tk.DoubleVar(
            value=np.round(self.geom_model.curvature.value, 2)
        )
        self.set_value_curvature = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_value_curvature,
            justify=tk.CENTER,
            disabledbackground="lightgrey",
            state=state
        )
        self.set_value_curvature.grid(
            row=row_index, column=1, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_min_curvature = tk.DoubleVar(
            value=self.geom_model.curvature.min_value
        )
        self.set_min_curvature = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_min_curvature,
            justify=tk.CENTER,
            disabledbackground="lightgrey",
            state=state
        )
        self.set_min_curvature.grid(
            row=row_index, column=2, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.entry_max_curvature = tk.DoubleVar(
            value=self.geom_model.curvature.max_value
        )
        self.set_max_curvature = tk.Entry(
            self,
            width=_ENTRY_WIDTH,
            textvariable=self.entry_max_curvature,
            justify=tk.CENTER,
            disabledbackground="lightgrey",
            state=state
        )
        self.set_max_curvature.grid(
            row=row_index, column=3, padx=_COLUMN_WIDTH, pady=_ROW_HEIGHT
        )
        self.check_var_curvature = tk.DoubleVar(
            value=self.geom_model.curvature.is_fixed
        )
        self.check_button_curvature = tk.Checkbutton(
            self,
            text="",
            variable=self.check_var_curvature,
            state=state
        )
        self.check_button_curvature.grid(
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

        # In case, this popup is merged with the LDF one, stop here.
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

        self.time_scrolledtext = ScrolledText(self, state="disabled")
        self.time_scrolledtext.grid(
            row=0, column=6, rowspan=row_index, columnspan=5, sticky="nsew"
        )
        self.time_handler = LoggingHandler(self.time_scrolledtext)
        formatter = logging.Formatter('%(message)s')
        self.time_handler.setFormatter(formatter)
        self.logger.addHandler(self.time_handler)

        clear_button = ttk.Button(
            self, text="Clear log", command=self.clear_log
        )
        clear_button.grid(row=row_index, column=7)

        save_button = ttk.Button(
            self, text="Save log", command=self.save_log
        )
        save_button.grid(row=row_index, column=8)

        return 1

    def fill_combobox_reference(self, tk_evt: tk.Event) -> None:
        """Adapt the list of station to the selected stations.

        Parameters
        ----------
        tk_evt
            Combobox event of the station selection.
        """
        selection = self.combo_var_selection.get()

        if ad.SelectedStations(selection) is ad.SelectedStations.ALL_STATIONS:
            self.combobox_reference.configure(values=[
                station.station_id for station in self.geom_model.stations
            ])
            self.combo_var_reference.set(
                self.geom_model.stations[0].station_id
            )
        else:
            allowed_stations = [
                station for station in self.geom_model.stations
                if station.station_id in ad.ALLOWED_STATIONS
            ]
            self.combobox_reference.configure(values=[
                station.station_id for station in allowed_stations
            ])
            self.combo_var_reference.set(allowed_stations[0].station_id)

    def toggle_curvature(self, tk_evt: tk.Event) -> None:
        """Adapt the curvature interface depending on the front shape.

        Parameters
        ----------
        tk_evt
            Combobox event of the shape of the front.
        """
        if self.combo_var_front.get() == ad.FrontShape.CURVED.value:
            state = "normal"
        else:
            state = "disabled"

        self.set_value_curvature.config(state=state)
        self.set_min_curvature.config(state=state)
        self.set_max_curvature.config(state=state)
        self.check_button_curvature.config(state=state)

    def update_popup(self) -> None:
        """Update the popup window. To be implemented."""
        raise NotImplementedError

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
            initialfile=f"time_log_{self.event.event_id}.dat"
        )
        try:
            with open(filename, "w") as file:
                content = self.time_scrolledtext.get(1., tk.END)
                file.write(content)

        except tk.TclError:
            print("Error while saving file")
            return

    def clear_log(self) -> None:
        """Clear the ScrolledText widget."""
        self.time_scrolledtext.configure(state='normal')
        self.time_scrolledtext.delete('1.0', tk.END)
        self.time_scrolledtext.configure(state='disabled')

    def set_options(self) -> None:
        """Pass the options into the LDFOptions object."""
        self.geom_options = replace(
            self.geom_options,
            reference_station=self.event.get_station_from_id(
                self.combo_var_reference.get()
            ),
            selected_stations=ad.SelectedStations(
                self.combo_var_selection.get()
            ),
            front_shape=ad.FrontShape(self.combo_var_front.get()),
            minimizer=self.combo_var_minimizer.get(),
            verbosity=ad.Verbosity.from_name(self.combo_var_verbosity.get())
        )

        # To avoid starting from a previous reconstruction
        self.reset_values()

    def reset_options(self) -> None:
        """Reset the options of the LDFOptions object to the default ones."""
        del self.geom_options

        first_station = self.geom_model.stations[0]

        self.geom_options = ad.GeometryOptions(first_station)
        self.combo_var_selection.set(ad.SelectedStations.ALL_STATIONS.value)
        self.combo_var_reference.set(first_station.station_id)
        self.combo_var_front.set(ad.FrontShape.PLANE.value)
        self.combo_var_minimizer.set(self.geom_options.minimizer)
        self.combo_var_verbosity.set(
            ad.Verbosity.from_value(self.geom_options.verbosity)
        )

        self.reset_values()

    def set_values(self) -> None:
        """Pass the values into the GeometryModel object."""
        self.geom_model.u = replace(
            self.geom_model.u,
            value=self.entry_value_u.get(),
            min_value=self.entry_min_u.get(),
            max_value=self.entry_max_u.get(),
            is_fixed=self.check_var_u.get()
        )

        self.geom_model.v = replace(
            self.geom_model.v,
            value=self.entry_value_v.get(),
            min_value=self.entry_min_v.get(),
            max_value=self.entry_max_v.get(),
            is_fixed=self.check_var_v.get()
        )

        self.geom_model.curvature = replace(
            self.geom_model.curvature,
            value=self.entry_value_curvature.get(),
            min_value=self.entry_min_curvature.get(),
            max_value=self.entry_max_curvature.get(),
            is_fixed=self.check_var_curvature.get()
        )

    def reset_values(self) -> None:
        """Reset the GeometryModel parameter values to the default ones."""
        del self.geom_model

        self.geom_model = ad.GeometryModel(self.event)

        self.entry_value_u.set(np.round(self.geom_model.u.value, 2))
        self.entry_min_u.set(np.round(self.geom_model.u.min_value, 2))
        self.entry_max_u.set(np.round(self.geom_model.u.max_value, 2))
        self.check_var_u.set(self.geom_model.u.is_fixed)

        self.entry_value_v.set(np.round(self.geom_model.v.value, 2))
        self.entry_min_v.set(np.round(self.geom_model.v.min_value, 2))
        self.entry_max_v.set(np.round(self.geom_model.v.max_value, 2))
        self.check_var_v.set(self.geom_model.v.is_fixed)

        self.entry_value_curvature.set(
            np.round(self.geom_model.curvature.value, 2)
        )
        self.entry_min_curvature.set(
            np.round(self.geom_model.curvature.min_value, 2)
        )
        self.entry_max_curvature.set(
            np.round(self.geom_model.curvature.max_value, 2)
        )
        self.check_var_curvature.set(self.geom_model.curvature.is_fixed)

    def reconstruct_event(self) -> None:
        """Reconstruct the event in parallel to the display of the results."""
        thread = threading.Thread(
            target=self.run_reconstruction,
            daemon=True
        )
        thread.start()

    def run_reconstruction(self) -> None:
        """Run the reconstruction of the event.

        Define the fitter of the arrival direction with the options and
        parameters as set in the interface.
        """
        geom_fitter = ad.GeometryFitter(
            self.event,
            self.geom_options,
            self.geom_model
        )

        geom_fitter.run_minimization()

        self.on_fit_finished(geom_fitter)


###############################################################################
###############################################################################
def _on_fit_finished_debug(geom_fitter: ad.GeometryFitter) -> None:
    print("Fit finished successfully!")


def main() -> None:
    """Test of the module 'geometry_popup.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - geometry pop-up")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    if hpevent is None:
        return

    geom_model = ad.GeometryModel(hpevent)
    geom_options = ad.GeometryOptions(geom_model.stations[0])
    geom_popup = GeometryPopUpFrame(
        event=hpevent,
        geom_options=geom_options,
        geom_model=geom_model,
        master=window,
        on_fit_finished=_on_fit_finished_debug
    )

    window.mainloop()


if __name__ == "__main__":
    main()
