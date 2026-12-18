"""References used to display and reconstruct Haverah Park events."""
import tkinter as tk

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from hpdisplay.utils import resize_figures


class ReferencesPage(tk.Frame):
    """Frame displaying the references about the Haverah Park experiment.

    Parameters
    ----------
    parent
        Parent widget.
    """

    def __init__(self, parent: tk.Tk):
        super().__init__(parent)

        self.build_UI()
        self.initiate_plot()
        self.display_references()

    def build_UI(self) -> None:
        """Build the frame."""
        # self = ttk.Frame(self, relief=tk.SUNKEN)
        # self.grid(
        #     row=0, column=0, sticky="nsew"
        # )
        self.rowconfigure(0, weight=1)
        self.columnconfigure(0, weight=1)

    def initiate_plot(self) -> None:
        """Initiate the plot."""
        self.fig_reference, self.ax_reference = plt.subplots(figsize=(6, 2))
        plt.subplots_adjust(bottom=0.2, top=0.7, left=0.15, right=0.96)
        self.canvas_reference = FigureCanvasTkAgg(
            self.fig_reference, master=self
        )
        self.canvas_reference.get_tk_widget().grid(
            row=0, column=0, sticky="nsew"
        )
        self.bind(
            "<Configure>",
            lambda event: resize_figures(
                event,
                self.fig_reference,
                self.canvas_reference
            )
        )

    def display_references(self) -> None:
        """Display the references used in this application."""
        self.ax_reference.clear()
        self.ax_reference.axis("off")

        self.ax_reference.text(-0.18, 1.3, r"\textbf{References}", fontsize=14)

        text = (
            f"M.Wada, J.Linsley, R.J.O.Reid and A.A.Watson, "
            f"Catalogue of the Highest Energy Cosmic Rays\n"
            f"M.Ave et al., Astropart.Phys. 19 (2003) 47-60\n"
        )

        self.ax_reference.text(-0.1, 0.50, text, fontsize=14)
        self.canvas_reference.draw_idle()
