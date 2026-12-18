import logging
import threading
import numpy as np
from dataclasses import replace
from typing import Callable

import tkinter as tk
from tkinter import ttk
from tkinter.scrolledtext import ScrolledText
from tkinter import filedialog as fd

import hpdisplay.event as evt
import hpdisplay.arrival_direction as ad
from  hpdisplay import ldf
from hpdisplay.global_fit import GlobalFitter
from hpdisplay.gui.geometry_popup import GeometryPopUpFrame
from hpdisplay.gui.ldf_popup import LDFPopUpFrame
from hpdisplay.custom_logger import LoggingHandler


ROW_HEIGHT = 5
COLUMN_WIDTH = 5
ENTRY_WIDTH = 10


class GlobalPopUpWindow(tk.Toplevel):
    """ Container of the pop-up window to configure and perform the 
    reconstruction of the arrival direction of an event.

    Parameters
    ----------

    Attributes
    ----------

    """
    def __init__(
        self,
        event: evt.Event,
        geom_options: ad.GeometryOptions,
        geom_model: ad.GeometryModel,
        ldf_options: ldf.LDFOptions,
        ldf_model: ldf.LDFModel,
        on_fit_finished: Callable | None = None
    ) -> None:
        super().__init__()

        self.event = event

        self.geom_options = geom_options
        self.geom_model = geom_model
        self.ldf_options = ldf_options
        self.ldf_model = ldf_model

        self.on_fit_finished = on_fit_finished

        self.wm_title("Global reconstruction")

        self.build_UI()


    def build_UI(self) -> None:
        
        row_index = 0

        self.geom_frame = GeometryPopUpFrame(
            event=self.event,
            geom_options=self.geom_options,
            geom_model=self.geom_model,
            master=self,
            is_global=True
        )
        self.geom_frame.grid(
            row=row_index, column=0, columnspan=2, sticky="nsew"
        )
        self.geom_frame.build_UI(True)
        row_index += 1

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=0, columnspan=2, sticky="ew")
        row_index += 1

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=0, columnspan=2, sticky="ew")
        row_index += 1

        self.ldf_frame = LDFPopUpFrame(
            event=self.event,
            ldf_options=self.ldf_options,
            ldf_model=self.ldf_model,
            master=self,
            is_global=True
        )
        self.ldf_frame.grid(
            row=row_index, column=0, columnspan=2, sticky="nsew"
        )
        self.ldf_frame.build_UI(True)
        row_index += 1

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=0, columnspan=2, sticky="ew")
        row_index += 1

        ttk.Separator(
            self, orient=tk.HORIZONTAL
        ).grid(row=row_index, column=0, columnspan=2, sticky="ew")
        row_index += 1

        reconstruction_button = ttk.Button(
            self, text="Do the fit", command=self.reconstruct_event
        )
        reconstruction_button.grid(row=row_index, column=0, sticky="e")

        exit_button = ttk.Button(
            self, text="Exit", command=self.destroy_popup
        )
        exit_button.grid(row=row_index, column=1, sticky="e")

        self.rowconfigure(0, weight=1)
        self.columnconfigure(6, weight=1)
        self.columnconfigure(11, weight=1)

        self.time_scrolledtext = ScrolledText(self, state="disabled")
        self.time_scrolledtext.grid(
            row=0, column=6, rowspan=row_index, columnspan=5, sticky="nsew"
        )
        self.time_handler = LoggingHandler(self.time_scrolledtext)
        formatter = logging.Formatter('%(message)s')
        self.time_handler.setFormatter(formatter)
        self.geom_frame.logger.addHandler(self.time_handler)

        self.ldf_scrolledtext = ScrolledText(self, state="disabled")
        self.ldf_scrolledtext.grid(
            row=0, column=11, rowspan=row_index, columnspan=5, sticky="nsew"
        )
        self.ldf_handler = LoggingHandler(self.ldf_scrolledtext)
        formatter = logging.Formatter('%(message)s')
        self.ldf_handler.setFormatter(formatter)
        self.ldf_frame.logger.addHandler(self.ldf_handler)

        # clear_button = ttk.Button(
        #     self, text="Clear logs", command=self.clear_log
        # )
        # clear_button.grid(row=row_index, column=7)

        # save_button = ttk.Button(
        #     self, text="Save logs", command=self.save_log
        # )
        # save_button.grid(row=row_index, column=8)


    def reconstruct_event(self) -> None:
        
        geom_fitter = ad.GeometryFitter(
            self.event, 
            self.geom_frame.geom_options,
            self.geom_frame.geom_model
        )
        
        ldf_fitter = ldf.LDFFitter(
            self.event, 
            self.ldf_frame.ldf_options,
            self.ldf_frame.ldf_model
        )

        self.global_fitter = GlobalFitter(
            geom_fitter,
            ldf_fitter
        )

        self.global_fitter.run_minimization()


    def destroy_popup(self) -> None:

        self.geom_frame.destroy_popup()
        self.ldf_frame.destroy_popup()



###############################################################################
###############################################################################
def on_fit_finished_debug(geom_fitter: ad.GeometryFitter) -> None:
    print("Fit finished successfully!")


def main() -> None:

    window = tk.Tk()
    window.title("Haverah Park Display - global pop-up")

    station_positions = evt.read_positions()
    hpevent = evt.process_haverah_park_file(
        filename="../../../scripts/event_17684312.txt",
        # filename="../../../scripts/event_15092070.txt",
        station_positions=station_positions,
        is_year_mode=False,
        event_id=17684312
        # event_id=15092070
    )

    if hpevent is None:
        return

    geom_model = ad.GeometryModel(hpevent)
    geom_options = ad.GeometryOptions(geom_model.stations[0])
    ldf_options = ldf.LDFOptions()
    ldf_model = ldf.LDFModel(hpevent, ldf_options.density_threshold)

    global_popup = GlobalPopUpWindow(
        event=hpevent,
        geom_options=geom_options,
        geom_model=geom_model,
        ldf_options=ldf_options,
        ldf_model=ldf_model,
        on_fit_finished=on_fit_finished_debug
    )


    window.mainloop()


if __name__ == "__main__":
    main()