import sys
import logging
import argparse
from importlib.resources import files
from dataclasses import dataclass, field

import tkinter as tk
from tkinter import ttk
from tkinter import filedialog as fd

from hpdisplay.fonts import format_matplotlib_to_mnras

from hpdisplay import event_reader as reader
from hpdisplay.station import read_station_file
from hpdisplay.custom_logger import LoggerFactory, StreamHandler
from hpdisplay.gui.event_page import EventPage
from hpdisplay.gui.event_state import EventState
from hpdisplay.gui.selection_page import SelectionPage
from hpdisplay.gui.references_page import ReferencesPage
from hpdisplay.gui.custom_widgets import DetachableNotebook


# Set the logger and handler
logger = logging.getLogger()
logger.setLevel(logging.INFO)
handler = StreamHandler()
formatter = logging.Formatter('%(message)s')
handler.setFormatter(formatter)
logger.addHandler(handler)


# Available years
FIRST_YEAR = 1974
LAST_YEAR = 1987
YELLOW_BOOK_FILE = "data/YellowBookData.dat"


@dataclass
class HaverahParkFiles:
    """Haverah Park data files and setup.

    If it reads the Haverah Park files reported a year of observation with
    the :attr:`is_year_mode` = ``True``, then :attr:`years` is a list of
    the years selected by the user.

    If a user-made file (formatted as an Haverah Park file) is selected,
    then :attr:`years` is empty.
    """

    #: List of years. Empty if "Other" is selected.
    years: list[int] = field(default_factory=list)
    #: Flag of the selected mode: ``True`` if in year mode, ``False``
    #: otherwise.
    is_year_mode: bool = True
    #: Path of the selected "Other" file.
    file: str = ""
    #: Path of the directory containing the yearly raw files data.
    data_directory: str = ""
    #: Flag to keep, or not, the failed reconstruction in the list of
    #: displayed events.
    keep_failed: bool = False


class HaverahParkDisplay:
    """Root of Haverah Park User Interface.

    Parameters
    ----------
    master
        Tkinter window.
    hpfiles
        List of file(s) in the format of Haverah Park

    Attributes
    ----------
    master : tkinter.Tk
        Reference to the Tkinter window.
    hpfiles : HaverahParkFiles
        Reference to the list of Haverah Park files to read.
    style : tkinter.ttk.Style
        Style used to build the interface.
    notebook : ~hpdisplay.gui.custom_widgets.DetachableNotebook
        Notebook of the :class:`~hpdisplay.gui.event_page.EventPage`,
        :class:`~hpdisplay.gui.selection_page.SelectionPage` and
        :class:`~hpdisplay.gui.references_page.ReferencesPage`.
    events : ~hpdisplay.gui.event_state.EventState
        Lists and dictionaries of Haverah Park events.
    ybevents : list[~hpdisplay.event.YellowBookEvent]
        Events reported in the Yellow Book Catalog.
    ybevents_id : list[int]
        IDs of the events reported in the Yellow Book Catalog.
    """

    def __init__(self, master: tk.Tk, hpfiles: HaverahParkFiles) -> None:

        self.master = master
        self.master.title("Haverah Park Event Display")

        self.hpfiles = hpfiles

        self.style = ttk.Style(self.master)
        self.style.theme_use("clam")
        self.style.layout(
            "LabeledProgressbar",
            [('LabeledProgressbar.trough', {
                'children': [
                    ('LabeledProgressbar.pbar',
                        {'side': 'left', 'sticky': 'ns'}),
                    ("LabeledProgressbar.label", {"sticky": ""})
                ],
                'sticky': 'nswe'})]
        )
        self.style.configure("LabeledProgressbar", text="100 %")  # TBF

        self.style.configure("TNotebook.Tab", padding=[15, 2])
        self.notebook = DetachableNotebook(self.master)
        self.notebook.pack(fill=tk.BOTH, expand=True)

        # Read events
        station_positions = read_station_file()
        yellow_book_data = files("hpdisplay").joinpath(YELLOW_BOOK_FILE)
        self.yb_events, self.yb_events_id = reader.read_yellow_book(
                                                yellow_book_data)
        self.events = EventState()
        self.load_files(station_positions)

        # Define Notebooks
        self.event_page = EventPage(self.notebook, self)
        self.selection_page = SelectionPage(
            self.notebook,
            self,
            self.event_page.search_event
        )
        self.references_page = ReferencesPage(self.notebook)

        self.notebook.add_frame(self.event_page, text="Event")
        self.notebook.add_frame(self.selection_page, text="Selection")
        # self.notebook.add_frame(self.references_page, text="References")

    def load_files(
        self,
        station_positions: list[list[str, float, float, float, float]]
    ) -> None:
        """Load and process Haverah Park data file(s).

        Parameters
        ----------
        station_positions
            ID, position and area of the stations of the Haverah Park array.
        """
        # If several years to display
        if self.hpfiles.is_year_mode:
            for year in self.hpfiles.years:
                filename = f"{self.hpfiles.data_directory}/marest.{year}"
                evtlist, evtlist_id, evtlist_failed, evtlist_failed_id =\
                    reader.process_haverah_park_file(
                        filename=filename,
                        station_positions=station_positions,
                        is_year_mode=self.hpfiles.is_year_mode,
                        keep_failed=self.hpfiles.keep_failed
                    )
                self.events.hpevents_selected.append(evtlist)
                self.events.hpevents_selected_id.append(evtlist_id)
                self.events.hpevents_failed.append(evtlist_failed)
                self.events.hpevents_failed_id.append(evtlist_failed_id)
                self.events.hpevents_rejected.append([])
                self.events.hpevents_rejected_id.append([])
            self.events.update_id_to_index()

        # If one selected "Other" file
        else:
            evtlist, evtlist_id, evtlist_failed, evtlist_failed_id =\
                reader.process_haverah_park_file(
                    filename=self.hpfiles.file,
                    station_positions=station_positions,
                    is_year_mode=self.hpfiles.is_year_mode,
                    keep_failed=self.hpfiles.keep_failed
                )
            self.events.hpevents_selected.append(evtlist)
            self.events.hpevents_selected_id.append(evtlist_id)
            self.events.hpevents_failed.append(evtlist_failed)
            self.events.hpevents_failed_id.append(evtlist_failed_id)
            self.events.hpevents_rejected.append([])
            self.events.hpevents_rejected_id.append([])
            self.events.update_id_to_index()


class Opening:
    """Configuration window of the Haverah Park display.

    Parameters
    ----------
    master
        Tkinter window.
    options
        Options passed from :class:`App`.

    Attributes
    ----------
    master : tkinter.Tk
        Reference to the Tkinter window.
    style : tkinter.ttk.Style
        Style used to build the interface.
    options : argparse.Namespace
        Reference to the passed options.
    """

    def __init__(self, master: tk.Tk, options: argparse.Namespace) -> None:

        self.master = master
        self.master.title("Opening")

        self.style = ttk.Style()
        self.style.theme_use("clam")

        self.options = options
        self.build_UI()

    def build_UI(self) -> None:
        """Construct the interface of the app configuration window.

        The window contains:

        - check buttons, one for each year from 1974 to 1987,
        - check button to select one "Other" file,
        - check button to keep the failed events in the list.
        """
        self.config_frame = ttk.Frame(self.master, relief=tk.RAISED)
        self.config_frame.pack(fill=tk.BOTH)

        label_years = ttk.Label(
            self.config_frame,
            text="Choose the year to display:",
            font='Helvetica 10 bold'
        )
        label_years.grid(column=0, row=0, columnspan=3, padx=10)

        self.check_var = []
        self.year_checkbuttons = []
        for year in range(FIRST_YEAR, LAST_YEAR+1):
            check_var_year = tk.BooleanVar()
            check_var_year.set(False)
            check_button = ttk.Checkbutton(
                self.config_frame,
                text=str(year),
                variable=check_var_year
            )
            irow = (year - FIRST_YEAR)//5 + 1
            icolumn = (year - FIRST_YEAR) % 5
            check_button.grid(column=icolumn, row=irow, padx=15, sticky="w")
            self.check_var.append(check_var_year)
            self.year_checkbuttons.append(check_button)

        self.check_var_other = tk.BooleanVar(value=False)
        self.check_var_other.trace_add("write", self.toggle_otherfile_mode)
        check_button = ttk.Checkbutton(
            self.config_frame,
            text="Other",
            variable=self.check_var_other
        )
        check_button.grid(column=0, row=4, padx=15, sticky="w")

        ttk.Separator(
            self.config_frame, orient=tk.HORIZONTAL
        ).grid(row=5, columnspan=5, sticky="ew")

        self.check_var_failed_reconstruction = tk.BooleanVar(value=False)
        check_button_failed_reconstruction = ttk.Checkbutton(
            self.config_frame,
            text="Keep failed reconstructed event?",
            variable=self.check_var_failed_reconstruction
        )
        check_button_failed_reconstruction.grid(
            row=6, column=0, columnspan=3, sticky="w"
        )

        self.start_button = tk.Button(
            self.config_frame,
            text="Start",
            command=self.click_start,
            state="disabled"
        )
        self.start_button.grid(row=7, column=2)
        for var in self.check_var + [self.check_var_other]:
            var.trace_add("write", self.update_start_button)

    def toggle_otherfile_mode(self, *_: tuple) -> None:
        """Switch the state of the check buttons depending on the selection.

        Parameters
        ----------
        _
            Additional positional arguments passed to
            :class:`~tkinter.Checkbutton`.
        """
        state = "disabled" if self.check_var_other.get() else "normal"
        # Store refs when building
        for i, cb in enumerate(self.year_checkbuttons):
            self.check_var[i].set(False)
            cb.configure(state=state)

    def update_start_button(self, *_: tuple) -> None:
        """Switch the state of the "Start" button.

        Once a checkbutton is checked, update the state of "Start" from
        ``disabled`` to ``normal``. Reverse update if all the checkbuttons
        are unchecked.

        Parameters
        ----------
        _
            Additional positional arguments passed to
            :class:`~tkinter.Checkbutton`.
        """
        any_selected =\
            any(v.get() for v in self.check_var + [self.check_var_other])
        self.start_button.configure(
            state="normal" if any_selected else "disabled"
        )

    def ask_for_file(self) -> str:
        """Ask for a file when "Other" button is checked.

        Returns
        -------
        str
            Path of the "Other" file to read.
        """
        path = files("hpdisplay").joinpath("data/events/")
        file = fd.askopenfilename(
            title="Open files",
            filetypes=[("All files", "*.*")],
            initialdir=path
        )
        return file

    def click_start(self) -> None:
        """Set :class:`HaverahParkFiles` and launch the display."""
        # check if a year button or other has been checked.
        years = [
            FIRST_YEAR+iyear
            for iyear in range(0, LAST_YEAR - FIRST_YEAR+1)
            if self.check_var[iyear].get()
        ]

        if years:
            print('\033[1m Chosen year(s):\033[0m\n  ', years, '\n')
            hpfiles = HaverahParkFiles(
                years=years,
                is_year_mode=True,
                data_directory=self.options.data_directory,
                keep_failed=self.check_var_failed_reconstruction.get()
            )

        elif self.check_var_other.get():
            file = self.ask_for_file()
            if not file:
                return

            hpfiles = HaverahParkFiles(
                file=file,
                is_year_mode=False,
                data_directory=self.options.data_directory,
                keep_failed=self.check_var_failed_reconstruction.get()
            )

        else:
            print('\033[1m WARNING: No year or file selected!\033[0m\n')
            return

        self.launch_display(hpfiles)

    def launch_display(self, hpfiles: HaverahParkFiles) -> None:
        """Launch :class:`HaverahParkDisplay`.

        Parameters
        ----------
        hpfiles
            Haverah Park data files and setup.
        """
        # for widgets in self.config_frame.winfo_children():
        #   widgets.destroy()
        self.config_frame.destroy()
        HaverahParkDisplay(self.master, hpfiles)


class App:
    """Main app of the Haverah Park User Interface.

    Parameters
    ----------
    options
        Options passed from the user.

    Attributes
    ----------
    window : tkinter.Tk
        Main window of the application.
    options : argparse.Namespace
        Reference to the passed options.
    """

    def __init__(self, options: argparse.Namespace) -> None:

        self.window = tk.Tk()
        self.window.title("Haverah Park Display")

        # Application language
        self.window.tk.eval("::msgcat::mclocale en")

        self.options = options

        self.build_menu()
        self.create_frame()

        self.window.mainloop()

    def build_menu(self) -> None:
        """Construct the menu 'File' of the app.

        The 'File' menu contains:

            - 'Reset': destroy and reconstruct the app,
            - 'Exit': close the app.
        """
        self.file_menu_bar = tk.Menu(self.window)
        self.file_menu = tk.Menu(self.file_menu_bar, tearoff=0)
        self.file_menu.add_command(
            label="Reset",
            command=lambda: self.reset_frame()
        )
        self.file_menu.add_separator()
        self.file_menu.add_command(label="Exit", command=self.window.quit)
        self.file_menu_bar.add_cascade(label="File", menu=self.file_menu)
        self.window.config(menu=self.file_menu_bar)

    def create_frame(self) -> None:
        """Create the configuration window of the app."""
        Opening(self.window, self.options)

    def reset_frame(self) -> None:
        """Destroy and reconstruct the app."""
        for widgets in self.window.winfo_children():
            widgets.destroy()

        self.build_menu()
        self.create_frame()


def main() -> None:
    """Set the options and launch the Haverah Park application."""
    parser = argparse.ArgumentParser(
        description='Test one Haverah Park event',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    parser.add_argument(
        "-d",
        dest="data_directory",
        help="Path of the data directory?",
        default="/home/luce/Work/Experiments/HaverahPark/Data/"
    )

    options = parser.parse_args()

    format_matplotlib_to_mnras(20)
    App(options)


if __name__ == "__main__":
    main()
