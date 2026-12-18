from __future__ import annotations

import logging
import numpy as np

import tkinter as tk
from tkinter import ttk
from importlib.resources import files

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

import hpdisplay.calibration as calib
from hpdisplay.utils import resize_image
from hpdisplay.gui.maps import PlotMaps
from hpdisplay.gui.reconstruction_plots import ReconstructionPlots


class EventPage(tk.Frame):
    """Frame displaying and managing the selected Haverah Park events.

    Parameters
    ----------
    parent
        Parent widget.
    app
        Main application instance.

    Attributes
    ----------
    app : __main__.HaverahParkDisplay
        Reference to the main application.
    events : ~hpdisplay.gui.event_state.EventState
        Event state managed by the main application.
    """

    def __init__(self, parent: tk.Tk, app: __main__.HaverahParkDisplay):
        super().__init__(parent)

        self.app = app
        self.events = self.app.events

        logging.info(f"[EVT] Event {self.events.current_id}")

        self.build_UI()
        self.initiate_plots()
        self.plot_map()
        self.plot_reconstruction()
        self.display_info()
        self.display_traces()
        self.navigate()

    def build_UI(self) -> None:
        """Construct the event display interface.

        The interface is divided into five areas:

        - Event list, including event selection and navigation.
        - Map display.
        - LDF and timing reconstruction plots.
        - Event information.
        - Detector traces.
        """
        self.rowconfigure(0, weight=3)
        self.rowconfigure(1, weight=2)
        self.columnconfigure(0, weight=1)
        self.columnconfigure(1, weight=2)
        self.columnconfigure(2, weight=2)

        # List of events
        evtlist_frame = ttk.Frame(self, relief=tk.SUNKEN)
        evtlist_frame.grid(row=0, column=0, rowspan=2, sticky="nsew")
        evtlist_frame.rowconfigure(1, weight=1)
        evtlist_frame.columnconfigure(0, weight=1)

        # Add an entry to go to a specific event
        self._entry_id = tk.IntVar()
        if (
            self.events.hpevents_selected_id
            and self.events.hpevents_selected_id[0]
        ):
            self._entry_id.set(self.events.current_id)
        set_id = ttk.Entry(
            evtlist_frame, textvariable=self._entry_id
        )
        set_id.grid(row=0, column=0, sticky='nsew')
        self._search_image = tk.PhotoImage(
            file=files("hpdisplay").joinpath("gui/image/loupe.png")
        )
        self._search_logo = self._search_image.subsample(25)
        search_button = tk.Button(
            evtlist_frame,
            image=self._search_logo,
            cursor='hand2',
            command=self.search_event
        )
        search_button.grid(row=0, column=1, columnspan=2, sticky='ne')
        set_id.bind("<Return>", self._search_key)

        # Treeview
        self._tree = ttk.Treeview(
            evtlist_frame,
            selectmode='browse',
            height=20
        )
        tree_scrollbar = ttk.Scrollbar(
            evtlist_frame,
            orient="vertical",
            command=self._tree.yview
        )
        tree_scrollbar.grid(row=1, column=2, sticky='nsew')
        self._tree.configure(yscrollcommand=tree_scrollbar.set)

        self._tree.heading("#0", text="Event list")
        self.build_tree()
        self._tree.grid(row=1, column=0, columnspan=2, sticky='nsew')
        self._tree.bind("<Double-1>", self.select_event)

        self._status_var = tk.StringVar(value="Ready")
        ttk.Label(
            evtlist_frame,
            textvariable=self._status_var
        ).grid(row=2, column=0, columnspan=2, sticky="nsew")

        # Map frame
        self.map_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.map_frame.grid(row=0, column=1, sticky="nsew")
        self.map_frame.rowconfigure(0, weight=1)
        self.map_frame.columnconfigure(0, weight=0)
        self.map_frame.columnconfigure(1, weight=1)

        # LDF/time plot frame
        self.rec_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.rec_frame.grid(row=0, column=2, sticky="nsew")
        self.rec_frame.rowconfigure(0, weight=1)
        self.rec_frame.columnconfigure(0, weight=0)
        self.rec_frame.columnconfigure(1, weight=1)

        # Info frame
        self.info_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.info_frame.grid(row=1, column=1, sticky="nsew")
        self.info_frame.rowconfigure(0, weight=1)
        self.info_frame.columnconfigure(0, weight=1)

        # Traces frame
        self.traces_frame = ttk.Frame(self, relief=tk.SUNKEN)
        self.traces_frame.grid(row=1, column=2, sticky="nsew")
        self.traces_frame.rowconfigure(0, weight=1)
        self.traces_frame.rowconfigure(1, weight=0)
        self.traces_frame.columnconfigure(0, weight=1)

    def initiate_plots(self) -> None:
        """Initiate the figures and canvas."""
        # Maps plot
        self.map = PlotMaps(self.map_frame)

        # LDF/time plots
        self.rec_plot = ReconstructionPlots(
            self.rec_frame,
            self.on_ldf_fit_finished,
            self.on_geom_fit_finished,
            self.on_selection_finished,
            self.map.highlight_station_on_map
        )

        self.map.set_highlight_station_on_ldf(
            self.rec_plot.highlight_station_on_ldf
        )

        # Info display
        self.fig_info, self.ax_info = plt.subplots()
        # self.ax_info.axis("off")
        self.canvas_info = FigureCanvasTkAgg(
            self.fig_info, master=self.info_frame
        )
        self.canvas_info.get_tk_widget().grid(row=0, column=0, sticky="nsew")

        # Traces display
        self.canvas_image = tk.Canvas(self.traces_frame)
        self.canvas_image.grid(row=0, column=0, sticky='nsew')
        self.images_list = []
        self.scale_image = tk.Scale(
            self.traces_frame,
            orient=tk.HORIZONTAL,
            from_=1,
            to=1,
            resolution=1,
            showvalue=False,
            command=self.next_image
        )
        self.scale_image.grid(row=1, column=0, sticky='ew')
        self.canvas_image.bind("<Button-1>", self.open_full_image)
        self.traces_frame.bind(
            "<Configure>",
            lambda event: resize_image(event, self.canvas_image)
        )

        self.current_image_index = None

    def build_tree(self) -> None:
        """Build and fill the tree displaying the list of events."""
        self.events.tree_items.clear()
        self.events.position_to_item.clear()
        for item in self._tree.get_children():
            self._tree.delete(item)

        if self.app.hpfiles.is_year_mode:
            for iyear, year in enumerate(self.app.hpfiles.years):
                tree_parent_year = self._tree.insert(
                    "",
                    "end",
                    text=str(year),
                    values=" "
                )

                for ievt, event in enumerate(
                    self.events.hpevents_selected[iyear]
                ):
                    item = self._tree.insert(
                        tree_parent_year,
                        "end",
                        text=f"{ievt+1}) {event.event_id}"
                    )
                    self.events.tree_items[item] = (iyear, ievt)
                    self.events.position_to_item[(iyear, ievt)] = item

        else:
            tree_parent_year = self._tree.insert(
                "",
                "end",
                text=self.app.hpfiles.file[
                    self.app.hpfiles.file.rfind("/")+1:
                ],
                values=" "
            )
            iyear = 0
            for ievt, event in enumerate(
                self.events.hpevents_selected[iyear]
            ):
                item = self._tree.insert(
                    tree_parent_year,
                    "end",
                    text=f"{ievt+1}) {event.event_id}"
                )
                self.events.tree_items[item] = (iyear, ievt)
                self.events.position_to_item[(iyear, ievt)] = item

    ###########################################################################
    # Navigation
    ###########################################################################
    def navigate(self) -> None:
        """Navigate through the list of events binding keys of the keboard.

        Modify the hierarchy of bindtags of the treeview to not be triggered.
        """
        # Put event_page before Treeview in the event chain, else the
        # navigation always returns to top.
        tags = list(self._tree.bindtags())
        tags.insert(0, str(self))
        self._tree.bindtags(tuple(tags))

        self.bind("<Left>", self.previous_event)
        self.bind("<Right>", self.next_event)
        self.bind("<Return>", self.select_event)

    def previous_event(self, tk_evt: tk.Event) -> None:
        """Display the previous event in the list.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind` (``"<Left>"``).
        """
        if self.events.previous():
            self.after_idle(self.update_UI)
            self._status_var.set("")
        else:
            self._status_var.set("Already at first event!")

    def next_event(self, tk_evt: tk.Event) -> None:
        """Display the next event in the list.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind` (``"<Right>"``).
        """
        if self.events.next():
            self.after_idle(self.update_UI)
            self._status_var.set("")
        else:
            self._status_var.set("Already at last event!")

    def _search_key(self, tk_evt: tk.Event) -> None:
        """Search for an event through a bound function.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind`
            (``"<Return>"``).
        """
        self.search_event()

    def search_event(self, id_from_selection: int | None = None) -> None:
        """Search for and display an event.

        Parameters
        ----------
        id_from_selection
            ID to find in the event list. Default is ``None``.
            If ``None``, the ID to find is extracted from the entry of the
            search bar, otherwise the ID is the one selected in
            :func:`~hpdisplay,gui.selection_page.select_event`.
        """
        if id_from_selection is None:
            event_id = self._entry_id.get()
        else:
            event_id = id_from_selection

        if event_id not in self.events.id_to_index:
            self._status_var.set(f"Event {event_id} not found!")
            return

        self.events.update_position(self.events.id_to_index[event_id])
        self.update_UI()

    def select_event(self, tk_evt: tk.Event) -> None:
        """Select an event in the tree and display it.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind`
            (``"<Double-1>"``).
        """
        selection = self._tree.selection()
        if not selection:
            return

        item = selection[0]
        if item in self.events.tree_items:
            self.events.update_position(self.events.tree_items[item])
            self.update_UI()

    def highlight_tree_selection(self) -> None:
        """Highlight the position of the event in the tree."""
        item = self.events.position_to_item[self.events.current_position]
        parent = self._tree.parent(item)

        self._tree.item(parent, open=True)
        self._tree.selection_set(item)
        self._tree.focus(item)
        self._tree.see(item)

    def update_UI(self) -> None:
        """Update the event interface."""
        event = self.events.current_event
        event_id = self.events.current_id

        self._entry_id.set(event_id)
        logging.info(f"[EVT] Event {event_id}")
        self.highlight_tree_selection()
        self.plot_map()
        self.plot_reconstruction()
        self.display_info()
        self.display_traces()

    def update_events_list(
        self,
        hpevents: list[list[evt.Event]],
        hpevents_id: list[list[int]],
        first_position: tuple[int, int] = (0, 0)
    ) -> None:
        """Update the list of selected events and update the display.

        Parameters
        ----------
        hpevents
            New selected events, grouped by year.
        hpevents_id
            New IDs of selected events, grouped by year.
        first_position
            First position of the event to display. Default is ``(0, 0)``.
        """
        self.events.current_position = first_position
        self.events.hpevents_selected = hpevents
        self.events.hpevents_selected_id = hpevents_id
        self.events.update_id_to_index()

        self.build_tree()
        self.update_UI()

    ###########################################################################
    # Reconstruction of the LDF
    ###########################################################################
    def on_ldf_fit_finished(self, ldf_fitter: ldf.LDFFitter) -> None:
        """Update the interface after a LDF reconstruction.

        Parameters
        ----------
        ldf_fitter
            New fitter of the LDF.
        """
        event = self.events.current_event
        self.ldf_reconstructed = True
        self.update_map(ldf_fitter=ldf_fitter)
        self.update_ldf(ldf_fitter)
        self.update_info(ldf_fitter)

    ###########################################################################
    # Reconstruction of the arrival direction
    ###########################################################################
    def on_geom_fit_finished(self, geom_fitter: ad.GeometryFitter) -> None:
        """Update the interface after a geometrical reconstruction.

        Parameters
        ----------
        geom_fitter
            New fitter of the arrival direction.
        """
        event = self.events.current_event
        self.time_reconstructed = True
        self.update_map(geom_fitter=geom_fitter)
        self.update_time_plot(geom_fitter)

    ###########################################################################
    # Selection of stations
    ###########################################################################
    def on_selection_finished(self) -> None:
        """Update the interface after selection of events."""
        event = self.events.current_event

        # self.rec_plot.ldf_plot.plot_model.set_reconstruction(event)
        self.rec_plot.initiate_plots(event)
        self.rec_plot.refresh_plot()

        self.map.map_model.set_reconstruction(event)
        self.map.map_model.compute_ground_positions_for_removed(event)
        self.map.compute_labels_and_sizes()
        self.map.refresh_map()

    ###########################################################################
    # Plot of the maps
    ###########################################################################
    def plot_map(self) -> None:
        """Plot the map of the array (on ground plane by default)."""
        event = self.events.current_event

        self.map.initiate_map(event)
        self.map.plot_ground_plane_map()

    def update_map(
        self,
        ldf_fitter: ldf.LDFFitter | None = None,
        geom_fitter: ad.GeometryFitter | None = None
    ) -> None:
        """Update the map of the array after a reconstruction.

        If a :class:`~hpdisplay.ldf.LDFFitter` OR a
        :class:`~hpdisplay.arrival_direction.GeometryFitter` is
        passed, it update the plot of the array.

        The case where both fitters are passed is not yet implemented.

        Parameters
        ----------
        ldf_fitter
            New fitter of the LDF. Default is ``None``.
        geom_fitter
            New fitter of the arrival direction. Default is ``None``.
        """
        event = self.events.current_event

        if ldf_fitter is not None:
            self.map.ldf_reconstructed = self.ldf_reconstructed
            self.map.map_model.set_reconstruction(
                event=event, ldf_fitter=ldf_fitter
            )

        if geom_fitter is not None:
            self.map.time_reconstructed = self.time_reconstructed
            self.map.map_model.set_reconstruction(
                event=event, geom_fitter=geom_fitter
            )

        self.map.refresh_map()

    ###########################################################################
    # Plots of the reconstruction of the arrival direction / LDF
    ###########################################################################
    def plot_reconstruction(self) -> None:
        """Plot the lateral profile."""
        event = self.events.current_event

        self.rec_plot.initiate_plots(event)

        self.rec_plot.refresh_plot()
        self.rec_plot.ldf_plot.update_ldf_popup()

    def update_ldf(self, ldf_fitter: ldf.LDFFitter) -> None:
        """Update the LDF after a LDF reconstruction.

        Parameters
        ----------
        ldf_fitter
            New fitter of the LDF.
        """
        event = self.events.current_event

        self.rec_plot.ldf_plot.ldf_reconstructed = self.ldf_reconstructed
        self.rec_plot.ldf_plot.plot_model.set_reconstruction(event, ldf_fitter)
        self.rec_plot.refresh_plot()

    def update_time_plot(self, geom_fitter: ad.GeometryFitter) -> None:
        """Update the time plot after a reconstruction.

        Parameters
        ----------
        geom_fitter
            New fitter of the arrival direction.
        """
        event = self.events.current_event

        self.rec_plot.time_plot.time_reconstructed = self.time_reconstructed
        self.rec_plot.time_plot.plot_model.set_reconstruction(
            event, geom_fitter
        )
        self.rec_plot.refresh_plot()

    ###########################################################################
    # Display of the event information
    ###########################################################################
    def _add_text(
        self, text: str, x: float, y: float, fontsize: int = 14
    ) -> float:
        """Add Text to ax_info.

        Parameters
        ----------
        text
            Text to display.
        x
            x position of the text.
        y
            y position of the text.
        fontsize
            Size of the font. Default is ``14``.

        Returns
        -------
        y
            y position of the text.
        """
        self.ax_info.text(x, y, text, fontsize=fontsize)
        return y

    def display_info(self) -> None:
        """Display the information of the event.

        The following information are displayed:

            - arrival direction, shower size and energy of the default
              reconstruction
            - shower size and energy of the Yellow book if possible
        """
        self.ax_info.clear()
        self.ax_info.axis("off")

        event = self.events.current_event

        self.delta_y = 0.06

        self._add_text(
            text=rf"\textbf{{Event {event.event_id}}} ~ "
                 rf"({event.datetime.strftime("%d/%m/%Y, %H:%M")})",
            x=-0.1,
            y=1.05
        )

        self.pos_y = self._add_text("Arrival direction:", x=-0.02, y=0.96)
        if event.has_default:
            self.pos_y = self._add_text(
                rf"($\theta$, $\varphi$) / $^\circ$ = "
                f"({event.theta:.2f}, {event.phi:.2f})",
                x=0.02,
                y=self.pos_y - self.delta_y
            )
            self._add_text(
                rf"(R.A., DEC.) / $^\circ$ = "
                f"({event.ra:.2f}, {event.dec:.2f})",
                x=0.02,
                y=self.pos_y - self.delta_y
            )
        else:
            self.pos_y = self._add_text(
                "No default reconstruction",
                x=0.02,
                y=self.pos_y - self.delta_y
            )

        self.pos_y = self._add_text("Energy estimator:", x=-0.02, y=0.75)
        if event.has_default:
            self.pos_y = self._add_text(
                "- default reconstruction:",
                x=0.02,
                y=self.pos_y - self.delta_y
            )
            self.pos_y = self._add_text(
                rf"$\mathrm{{\rho}}(600)$ / $\mathrm{{m}}^{{-2}}$ = "
                f"{event.rho600:.2f}",
                x=0.06,
                y=self.pos_y - self.delta_y
            )
            energy_str = 'N/A' if event.energy == 0\
                else f"{event.energy / 1.e18:.2f}"
            self.pos_y = self._add_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = {energy_str}",
                x=0.06,
                y=self.pos_y - self.delta_y
            )
        else:
            self.pos_y = self._add_text(
                "No default reconstruction",
                x=0.02, y=self.pos_y - self.delta_y
            )

        if event.event_id in self.app.yb_events_id:
            yb_event = self.app.yb_events[
                self.app.yb_events_id.index(event.event_id)
            ]
            rho_600 = calib.get_rho600(
                yb_event.rho_lambda,
                yb_event.theta,
                calib.AttenuationModel["Edge"]
            )
            self.pos_y = self._add_text(
                "- from Yellow book:", x=0.02, y=self.pos_y - 2*self.delta_y
            )
            self.pos_y = self._add_text(
                rf"$\mathrm{{\rho}}(600)$ / $\mathrm{{m}}^{{-2}}$ = "
                f"{rho_600:.2f}",
                x=0.06,
                y=self.pos_y - self.delta_y
            )
            self.pos_y = self._add_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{yb_event.energy / 1e18:.2f}",
                x=0.06,
                y=self.pos_y - self.delta_y
            )

        self.pos_y = self._add_text(
            "- user reconstruction:",
            x=0.02,
            y=self.pos_y - 2*self.delta_y
        )
        self.ax_info.texts[-1].set_visible(False)

        self.canvas_info.draw_idle()

    def update_info(self, ldf_fitter: ldf.LDFFitter) -> None:
        """Update the information if a LDF reconstruction has been performed.

        Parameters
        ----------
        ldf_fitter
            New fitter of the LDF.
        """
        event = self.events.current_event

        if not self.ldf_reconstructed:
            return

        self.ax_info.texts[-1].set_visible(True)

        rho600 = ldf_fitter.ldf_model.rho600.value
        energy_data = calib.get_energy(
            rho600,
            event.theta,
            calib.AttenuationModel["Edge"],
            calib.EnergyModel["Coy"]
        )
        energy_proton = calib.get_energy(
            rho600,
            event.theta,
            calib.AttenuationModel["Ave"],
            calib.EnergyModel["Ave_proton"]
        )
        energy_iron = calib.get_energy(
            rho600,
            event.theta,
            calib.AttenuationModel["Ave"],
            calib.EnergyModel["Ave_iron"]
        )

        # if a reconstruction has already been displayed, just update the text
        if self.ax_info.texts[-1].get_text() != "- user reconstruction:":
            self.ax_info.texts[-4].set_text(
                rf"$\mathrm{{\rho}}(600)$ / $\mathrm{{m}}^{{-2}}$ = "
                f"{ldf_fitter.ldf_model.rho600.value:.2f}",
            )
            self.ax_info.texts[-3].set_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_data / 1e18:.2f} (from Edge et al.)",
            )
            self.ax_info.texts[-2].set_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_proton / 1e18:.2f} (proton, from Ave et al.)",
            )
            self.ax_info.texts[-1].set_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_iron / 1e18:.2f} (iron, from Ave et al.)",
            )
        else:
            pos_y = self._add_text(
                rf"$\mathrm{{\rho}}(600)$ / $\mathrm{{m}}^{{-2}}$ = "
                f"{ldf_fitter.ldf_model.rho600.value:.2f}",
                x=0.06,
                y=self.pos_y - self.delta_y
            )
            pos_y = self._add_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_data / 1e18:.2f} (from Edge et al.)",
                x=0.06,
                y=pos_y - self.delta_y
            )
            pos_y = self._add_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_proton / 1e18:.2f} (proton, from Ave et al.)",
                x=0.06,
                y=pos_y - self.delta_y
            )
            pos_y = self._add_text(
                rf"$\mathrm{{energy}}$ / $\mathrm{{EeV}}$ = "
                f"{energy_iron / 1e18:.2f} (iron, from Ave et al.)",
                x=0.06,
                y=pos_y - self.delta_y
            )

        self.canvas_info.draw_idle()

    ###########################################################################
    # Display of the traces
    ###########################################################################
    def display_traces(self) -> None:
        """Display the pictures of the traces when available."""
        available_traces = [17066414, 17684312, 22271534]

        event_id = self.events.current_id

        if event_id in available_traces:

            path = f"{self.app.hpfiles.data_directory}/traces/{event_id}_1.png"
            self.trace_image = tk.PhotoImage(file=path)
            self.trace_image_reduced = self.trace_image.subsample(2)

            path = f"{self.app.hpfiles.data_directory}/traces/{event_id}_2.png"
            self.summary_image = tk.PhotoImage(file=path)
            self.summary_image_reduced = self.summary_image.subsample(2)
            self.scale_image.grid(row=1, column=0, sticky='ew')

            self.images_list = [
                self.trace_image_reduced, self.summary_image_reduced
            ]
            self.scale_image.configure(to=len(self.images_list))
            self.scale_image.set(1)

            self.current_image_index = 0
            self._display_current_image()

        else:
            self.canvas_image.delete("all")
            self.images_list = []
            self.scale_image.grid_remove()

            if self.current_image_index is not None:
                self.current_image_index = None

            return

    def next_image(self, index: str) -> None:
        """Show next image.

        Parameters
        ----------
        index
            Index of the image to be shown.
        """
        self.current_image_index = int(index) - 1
        self._display_current_image()

    def _display_current_image(self) -> None:
        """Display the image."""
        if self.current_image_index is None:
            return

        self.canvas_image.delete('image')

        self.canvas_image.create_image(
            self.canvas_image.winfo_width() // 2,
            self.canvas_image.winfo_height() // 2,
            anchor='center',
            image=self.images_list[self.current_image_index],
            tags='image'
        )

    def open_full_image(self, tk_evt: tk.Event) -> None:
        """Open a pop-up window to enlarge the picture of the traces.

        Parameters
        ----------
        tk_evt
            Event passed through :meth:`~tkinter.Widget.bind`
            (``"<Button-1>"``).
        """
        if self.current_image_index is None:
            return

        event_id = self.events.current_id
        if self.current_image_index == 0:
            image_to_display = self.trace_image
        else:
            image_to_display = self.summary_image

        top_image = tk.Toplevel(self)
        top_image.title(f"Trace {event_id}")
        label_image = tk.Label(top_image, image=image_to_display)
        label_image.pack(fill="both", expand=True)
