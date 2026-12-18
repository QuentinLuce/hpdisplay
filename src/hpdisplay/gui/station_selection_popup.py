import logging
import threading
import numpy as np
from dataclasses import replace
from typing import Callable

import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageTk
from importlib.resources import files

from hpdisplay.event import Event
from hpdisplay.arrival_direction import ERROR_TIME
from hpdisplay.gui.custom_widgets import ToggleCheckButton
from hpdisplay.station import StationError, read_station_file
from hpdisplay.event_reader import process_one_event


class StationSelectionPopUpWindow(tk.Toplevel):
    """Popup window to remove stations from the selection.

    Only stations with the error_code
    :attr:`~hpdisplay.station.StationError.NO_ERROR` can be removed by the
    user.

    Parameters
    ----------
    event
        Event to be analyzed.
    on_selection_finished
        Function defining once the selection is applied.

    Attributes
    ----------
    event : ~hpdisplay.event.Event
        Reference to the event to analyze.
    on_selection_finished : Callable
        Reference to what to do after the selection.
    """

    def __init__(
        self,
        event: Event,
        on_selection_finished: Callable | None = None,
    ):
        super().__init__()
        # tk.Toplevel.__init__(self)

        self.event = event
        if on_selection_finished is not None:
            self.on_selection_finished = on_selection_finished
        else:
            self.on_selection_finished = lambda *args: None

        self.wm_title("Station selection")

        self.build_UI()

    def build_UI(self) -> None:
        r"""Construct the interface to select the stations.

        The interface is divided in five areas depending on the area of the
        stations:

        - 34 m\ :sup:`2`: A1, A2, A3, A4,
        - 13 m\ :sup:`2`: B3, C1, D2, F2, B1, C3, D4, E1, E2, E3, E4, F1, G1,
          G2, G3, G4, H,
        - 9 m\ :sup:`2`: A12, A13, A14,
        - 2.25 m\ :sup:`2`: J, K, L,
        - 1 m\ :sup:`2`: A102, A103, A104 and I-like stations.

        Each station is associated with a :class:`~tkinter.ttk.CheckButton`.
        """
        label_selection = ttk.Label(
            self, text="List of stations:", font='Helvetica 10 bold'
        )
        label_selection.grid(row=0, column=0, columnspan=3, pady=5)

        img_up = Image.open(
            files("hpdisplay").joinpath("gui/image/triangle_up.png")
        )
        img_up = img_up.resize((10, 10))
        self.tk_img_up = ImageTk.PhotoImage(img_up)

        img_down = Image.open(
            files("hpdisplay").joinpath("gui/image/triangle_down.png")
        )
        img_down = img_down.resize((10, 10))
        self.tk_img_down = ImageTk.PhotoImage(img_down)

        frame_34m2 = ttk.Frame(self)
        frame_34m2.grid(row=2, column=0, columnspan=5, sticky="nsew")

        checkbutton_34m2 = ToggleCheckButton(
            self,
            text='  34 m\u00b2 stations',
            toggle=False,
            image=self.tk_img_up,
            selectimage=self.tk_img_down,
            command=lambda: self.toggle_hide_frame(
                checkbutton_34m2, frame_34m2
            )
        )
        checkbutton_34m2.grid(
            row=1, column=0, columnspan=3, pady=5, sticky='w'
        )

        frame_13m2 = ttk.Frame(self)
        frame_13m2.grid(row=4, column=0, columnspan=5, sticky="nsew")

        checkbutton_13m2 = ToggleCheckButton(
            self,
            text='  13 m\u00b2 stations',
            toggle=False,
            image=self.tk_img_up,
            selectimage=self.tk_img_down,
            command=lambda: self.toggle_hide_frame(
                checkbutton_13m2, frame_13m2
            )
        )
        checkbutton_13m2.grid(
            row=3, column=0, columnspan=3, pady=5, sticky='w'
        )

        frame_9m2 = ttk.Frame(self)
        frame_9m2.grid(row=9, column=0, columnspan=5, sticky="nsew")

        checkbutton_9m2 = ToggleCheckButton(
            self,
            text='  9 m\u00b2 stations',
            toggle=False,
            image=self.tk_img_up,
            selectimage=self.tk_img_down,
            command=lambda: self.toggle_hide_frame(checkbutton_9m2, frame_9m2)
        )
        checkbutton_9m2.grid(
            row=8, column=0, columnspan=3, pady=5, sticky='w'
        )

        frame_225m2 = ttk.Frame(self)
        frame_225m2.grid(row=11, column=0, columnspan=5, sticky="nsew")

        checkbutton_225m2 = ToggleCheckButton(
            self,
            text='  2.25 m\u00b2 stations',
            toggle=False,
            image=self.tk_img_up,
            selectimage=self.tk_img_down,
            command=lambda: self.toggle_hide_frame(
                checkbutton_225m2, frame_225m2
            )
        )
        checkbutton_225m2.grid(
            row=10, column=0, columnspan=3, pady=5, sticky='w'
        )

        frame_1m2 = ttk.Frame(self)
        frame_1m2.grid(row=13, column=0, columnspan=5, sticky="nsew")

        checkbutton_1m2 = ToggleCheckButton(
            self,
            text='  1 m\u00b2 stations',
            toggle=False,
            image=self.tk_img_up,
            selectimage=self.tk_img_down,
            command=lambda: self.toggle_hide_frame(checkbutton_1m2, frame_1m2)
        )
        checkbutton_1m2.grid(
            row=12, column=0, columnspan=3, pady=5, sticky='w'
        )

        self.check_vars = []
        self.station_checkbuttons = []
        grid_lines = {
            34.0: {'frame': frame_34m2, 'count': 0},
            13.0: {'frame': frame_13m2, 'count': 0},
            9.0: {'frame': frame_9m2, 'count': 0},
            2.25: {'frame': frame_225m2, 'count': 0},
            1.0: {'frame': frame_1m2, 'count': 0}
        }

        for station in self.event.stations:
            grid_line = grid_lines[station.area]

            if station.time not in ERROR_TIME:
                text_button = f"{station.station_id}*"
            else:
                text_button = station.station_id

            check_var = tk.BooleanVar(value=False)
            check_button = ttk.Checkbutton(
                grid_line['frame'], text=text_button, variable=check_var
            )
            if (
                station.error_code is StationError.NO_ERROR
                or station.error_code is StationError.REMOVED_BY_USER
            ):
                check_var.set(True)
                check_button.config(state='normal')
            else:
                check_var.set(False)
                check_button.config(state='disabled')

            irow = grid_line['count'] // 5
            icolumn = grid_line['count'] % 5
            grid_line['count'] += 1

            check_button.grid(row=irow, column=icolumn, padx=15, sticky="w")
            self.check_vars.append(check_var)
            self.station_checkbuttons.append(check_button)

        self.check_var_infill = tk.BooleanVar(value=False)
        checkbutton_infill = ttk.Checkbutton(
            frame_1m2,
            text="Remove all 1 m\u00b2 stations",
            variable=self.check_var_infill,
            command=self.toggle_remove_infill
        )
        checkbutton_infill.grid(
            row=18, column=0, columnspan=3, padx=15, sticky="w"
        )

        label_has_time = ttk.Label(
            self,
            text="* stations with timing information",
            font='Helvetica 9',
            justify='left'
        )
        label_has_time.grid(row=19, column=0, columnspan=3, pady=5, sticky="w")

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=20, columnspan=5, sticky="ew")

        self.apply_button = tk.Button(
            self, text="Apply", command=self.apply_function
        )
        self.apply_button.grid(row=21, column=1, sticky="e")

        self.reset_button = tk.Button(
            self, text="Reset", command=self.reset_function
        )
        self.reset_button.grid(row=21, column=2, sticky="e")

        self.exit_button = tk.Button(
            self, text="Exit", command=self.destroy_popup
        )
        self.exit_button.grid(row=21, column=4)

    def toggle_hide_frame(
        self, check_button: ttk.Checkbutton, frame: ttk.Frame
    ) -> None:
        """Show or hide a frame of stations.

        Parameters
        ----------
        check_button
            Checkbutton to verified.
        frame
            Frame to show or hide.
        """
        if check_button.is_checked():
            frame.grid_remove()
        else:
            frame.grid()

    def toggle_remove_infill(self, *_) -> None:
        """Check or uncheck the buttons of the infill (I-like) stations.

        Parameters
        ----------
        _
            Additional positional arguments passed to
            :class:`~tkinter.ttk.Checkbutton`.
        """
        for i, station in enumerate(self.event.stations):
            if station.area != 1.0:
                continue

            if self.check_var_infill.get():
                self.check_vars[i].set(False)
            else:
                self.check_vars[i].set(True)

    def apply_function(self) -> None:
        """Apply the selection of stations.

        Stations unchecked by the user get the error code
        :attr:`~hpdisplay.station.StationError.REMOVED_BY_USER`.
        """
        for i, check_var in enumerate(self.check_vars):
            error_code = self.event.stations[i].error_code
            if (
                error_code is not StationError.NO_ERROR
                and error_code is not StationError.REMOVED_BY_USER
            ):
                continue

            if check_var.get():
                self.event.stations[i].error_code = StationError.NO_ERROR
            else:
                self.event.stations[i].error_code =\
                    StationError.REMOVED_BY_USER

        self.on_selection_finished()

    def reset_function(self) -> None:
        """Reset the selection of stations.

        Stations previously unchecked by the user get the error code
        :attr:`~hpdisplay.station.StationError.NO_ERROR`.
        """
        for i, check_var in enumerate(self.check_vars):
            error_code = self.event.stations[i].error_code
            if error_code is StationError.REMOVED_BY_USER:
                self.event.stations[i].error_code = StationError.NO_ERROR
                check_var.set(True)
            else:
                continue

        self.check_var_infill.set(False)

        self.on_selection_finished()

    def destroy_popup(self) -> None:
        """Destroy the pop-up window."""
        self.destroy()


###############################################################################
###############################################################################
def main() -> None:
    """Test of the module 'station_selection_popup.py' with event 17684312."""
    window = tk.Tk()
    window.title("Haverah Park Display - station selection popup")

    station_positions = read_station_file()
    hpevent = process_one_event(
        filename="../../../scripts/events/event_17684312.txt",
        station_positions=station_positions,
        event_id=17684312,
        is_year_mode=False
    )

    if hpevent is None:
        return

    selection_popup = StationSelectionPopUpWindow(hpevent)
    window.mainloop()


if __name__ == "__main__":
    main()
