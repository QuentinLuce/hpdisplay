from __future__ import annotations

import tkinter as tk
from tkinter import ttk
from matplotlib.backends.backend_tkagg import (
    FigureCanvasTkAgg, NavigationToolbar2Tk)


class ToggleCheckButton(tk.Checkbutton):
    """Checkbutton with a toggle display behavior.

    This widget removes the standard checkbutton box by a flat button
    appearance. It can display different images depending on its checked
    state.

    The checked state is managed internally through a
    :class:`tkinter.BooleanVar`.

    Parameters
    ----------
    master
        Parent widget.
    *args
        Additional positional arguments passed to
        :class:`~tkinter.Checkbutton`.
    toggle
        Initial checked state. Default is ``False``.
    text
        Text displayed alongside the button (optional).
    image
        Image displayed when the button is unchecked (optional).
    selectimage
        Image displayed when the button is checked (optional).
    **kwargs
        Additional keyword arguments passed to
        :class:`~tkinter.Checkbutton`.

    Notes
    -----
    The widget uses ``indicatoron=False`` and overrides several visual
    options to provide a flat toggle-button appearance. Some visual
    options supplied through ``kwargs`` may therefore be overridden.
    """

    def __init__(
        self,
        master: tk.Misc,
        *args,
        toggle: bool = False,
        text: str = "",
        image: PIL.ImageTk.PhotoImage | None = None,
        selectimage: PIL.ImageTk.PhotoImage | None = None,
        **kwargs
    ):

        self._checked = tk.BooleanVar(value=toggle)

        super().__init__(master=master, *args, **kwargs)

        self.configure(
            text=text,
            justify='left',
            font='Helvetica 10',
            compound='left',
            image=image,
            selectimage=selectimage,
            indicatoron=False,
            offrelief=tk.FLAT,
            overrelief=tk.FLAT,
            activebackground="#d9d9d9",
            highlightbackground="#d9d9d9",
            selectcolor="#d9d9d9",
            variable=self._checked,
            borderwidth=0,
            highlightthickness=0
        )

    def is_checked(self) -> bool:
        """Return whether the button is checked."""
        return self._checked.get()

    def set_checked(self, checked: bool) -> None:
        """Set the checked state of the button.

        Parameters
        ----------
        checked
            New checked state.
        """
        self._checked.set(checked)


class ToggleButton(tk.Button):
    """Button with a toggle behavior (inspired from [stck_togglebutton]_).

    This widget updates the appearance of the button (``relief``, ``bg`` and
    ``activebackground``) when clicked (checked or unchecked).

    The checked state is managed internally through a
    :class:`tkinter.BooleanVar`.

    Parameters
    ----------
    master
        Parent widget.
    *args
        Additional positional arguments passed to
        :class:`~tkinter.Checkbutton`.
    toggle
        Initial checked state. Default is ``False``.
    **kwargs
        Additional keyword arguments passed to
        :class:`~tkinter.Checkbutton`.

    Notes
    -----
    The widget overrides several visual options (``borderwidth`` and
    ``highlightthickness``). Some visual options supplied through ``kwargs``
    may therefore be overridden.

    References
    ----------
    .. [stck_togglebutton] Stack Overflow, Toggle Button,
        `Link <https://stackoverflow.com/a/73204160>`__
    """

    def __init__(
        self,
        master: tk.Misc,
        *args,
        toggle: bool = False,
        **kwargs
    ):

        self._checked = toggle

        super().__init__(master=master, *args, **kwargs)

        self.configure(
            borderwidth=2,
            highlightthickness=0
        )

        self.bind("<Button-1>", self._on_click)
        self._update_appearance()

    def is_checked(self) -> bool:
        """Return whether the button is checked."""
        return self._checked

    def set_checked(self, checked: bool) -> None:
        """Set the checked state of the button and update appearance.

        Parameters
        ----------
        checked
            New checked state.
        """
        self._checked = checked
        self._update_appearance()

    def _update_appearance(self) -> None:
        """Update the relief, color and background of the button."""
        if self._checked:
            self.configure(
                relief=tk.SUNKEN,
                bg="#ededed",
                activebackground="#d9d9d9",
            )
        else:
            self.configure(
                relief=tk.FLAT,
                bg="#d9d9d9",
                activebackground="#ededed",
            )

    def _on_click(self, event: tkinter.Event) -> None:
        """Define the response of the button when clicked.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Button.bind`.
        """
        self._checked = not self._checked
        self._update_appearance()


class VerticalNavigationToolbar2Tk(NavigationToolbar2Tk):
    """Switch the horizontal NavigationToolbar to a vertical layout.

    Override the horizontal layout of the labels, buttons and vertical
    separators by a vertical layout with horizontal separators.

    Parameters
    ----------
    canvas
        Tkinter canvas (embed a Matplotlib plot inside a Tkinter window).
    window
        Parent widget.
    """

    def __init__(
        self,
        canvas: matplotlib.backends.backend_tkagg.FigureCanvasTkAgg,
        window: tkinter.ttk.Frame
    ):
        super().__init__(
            canvas,
            window,
            pack_toolbar=False
        )

        # Erase the horizontal layout.
        for child in self.winfo_children():
            child.pack_forget()

            if isinstance(child, tk.Label):
                continue

            # Replace vertical separators by horizontal ones.
            if isinstance(child, tk.Frame):
                child.destroy()

                separator = ttk.Separator(
                    self,
                    orient=tk.HORIZONTAL
                )

                separator.pack(
                    side=tk.TOP,
                    fill=tk.X,
                    pady=5
                )

                continue

            # Pack vertically the buttons and checkbuttons.
            child.pack(
                side=tk.TOP,
                anchor="center"
            )

        self.configure(width=30)

    def set_message(self, s: str) -> None:
        """Define how to print the text in the label widget.

        Parameters
        ----------
        s
            Message to display.

        Notes
        -----
        For a vertical layout, displaying the (x, y) position of the cursor
        is not possible without setting a large width of the toolbar.

        Need to be improved.
        """
        pass


class ToolTip:
    """Custom ToolTip mimicking the tooltip of the NavigationToolbar.

    Display a short message in a pop-up window to provide additional
    information when the mouse cursor hovers over widget.

    The display is controlled by the events ``<Enter>`` and ``<Leave>``
    via the method :meth:`~tkinter.Widget.bind`.

    Parameters
    ----------
    widget
        Parent widget over which the tooltip should be displayed.
    text
        Text to display.

    Attributes
    ----------
    tip : tkinter.Toplevel
        Toplevel window where to display the text of the tooltip.
    """

    def __init__(self, widget, text):
        self.widget = widget
        self.text = text
        self.tip = None

        widget.bind("<Enter>", self.enter)
        widget.bind("<Leave>", self.leave)

    def set_text(self, text: str) -> None:
        """Set the text to display."""
        self.text = text

    def enter(self, event: tkinter.Event) -> None:
        """Define what to do when the mouse cursor hovers over the widget.

        Show the tooltip and change the relief of the widget to ``RAISED``.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`.
        """
        self.widget.configure(relief=tk.RAISED)
        self.show()

    def leave(self, event: tkinter.Event) -> None:
        """Define what to do when the mouse cursor leaves the widget.

        Hide the tooltip and change the relief of the widget to ``FLAT``.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`.
        """
        self.widget.configure(relief=tk.FLAT)
        self.hide()

    def show(self, event: tkinter.Event | None = None) -> None:
        """Create and pack the tooltip pop-up window.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`.
            Default is ``None`` if the mouse cursor is not hovering the
            widget or leaving it.
        """
        # Define the position of the tooltip window.
        x = self.widget.winfo_rootx() + 30
        y = self.widget.winfo_rooty()

        # Create the Toplevel
        self.tip = tk.Toplevel(self.widget)
        self.tip.wm_overrideredirect(True)
        self.tip.geometry(f"+{x}+{y}")

        # Create the label where to display the text.
        label = tk.Label(
            self.tip,
            text=self.text,
            bg="#d9d9d9",
            relief="solid",
            borderwidth=1
        )
        label.pack()

    def hide(self, event: tkinter.Event | None = None) -> None:
        """Destroy the tooltip pop-up window.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`.
            Default is ``None`` if the mouse cursor is not leaving the
            widget.
        """
        if self.tip:
            self.tip.destroy()
            self.tip = None


class DetachableNotebook(ttk.Notebook):
    """Custom Notebook with detachable tabs if dragged long enough.

    This Notebook enables the attachment of new tab and identifies which
    tabs is clicked, dragged and if dragged on a long enough pixel distance,
    detaches the tab. Then closing the tab will reattach it to the notebook.

    Parameters
    ----------
    master
        Parent widget.
    **kwargs
        Additional keyword arguments passed to
        :class:`~tkinter.ttk.Notebook`.
    """

    def __init__(self, master, **kwargs) -> None:
        super().__init__(master, **kwargs)

        self._index = 0
        self._tabs = {}
        self._detached = {}
        self._drag = None
        self._is_detachable = False

        # Append bindings to the default existing ones with add="+"
        self.bind("<ButtonPress-1>", self.tab_clicked, add="+")
        self.bind("<B1-Motion>", self.tab_dragged, add="+")
        self.bind("<ButtonRelease-1>", self.tab_released, add="+")

    def add_frame(self, frame: tk.Frame, text: str) -> None:
        """Add a frame as a tab of the notebook.

        It keeps the count on the number of tabs attached.

        Parameters
        ----------
        frame
            Frame to attach.
        text
            Text to display on the tab of the notebook.
        """
        self.add(frame, text=text)
        self._tabs[frame] = self._index
        self._index += 1

    def tab_clicked(self, event: tkinter.Event) -> None:
        """Identify the pressed tab.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`
            (``"<ButtonPress-1>"``).
        """
        # Find the frame clicked
        try:
            index = self.tk.call(
                self._w, "identify", "tab", event.x, event.y
            )
        except tk.TclError:
            return

        if index == "":
            return

        frame_path = self.tabs()[int(index)]
        frame = self.nametowidget(frame_path)

        # Check if the frame is already detached
        if frame in self._detached:
            return

        self._drag = {
            "frame": frame,
            "x0": event.x,
            "y0": event.y
        }

    def tab_dragged(self, event: tkinter.Event) -> None:
        """Compute the drag length.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`
            (``"<B1-Motion>"``).
        """
        if self._drag is None:
            return

        dx = event.x - self._drag["x0"]
        dy = event.y - self._drag["y0"]

        if dx * dx + dy * dy > 100**2:
            self._is_detachable = True
        else:
            self._is_detachable = False

    def tab_released(self, event: tkinter.Event) -> None:
        """Detach the tab if dragged enough when released.

        Parameters
        ----------
        event
            Event passed through :meth:`~tkinter.Widget.bind`
            (``<ButtonRelease-1>``)
        """
        if not self._is_detachable:
            self._drag = None
            return

        frame = self._drag["frame"]

        if len(self.tabs()) > 1:
            self.detach_tab(frame)

        self._is_detachable = False
        self._drag = None

    def detach_tab(self, frame: tk.Frame) -> None:
        """Turn an existing notebook tab into a top-level window.

        Parameters
        ----------
        frame
            Tab frame to detach from the notebook.

        Notes
        -----
            It is working with tk.Frame, tk.LabelFrame or tk.Toplevel only.
        """
        # Check if the tab is already detached
        if frame in self._detached:
            return

        tab_text = self.tab(frame, "text")

        # To keep the same dimension
        width = self.tk.call("winfo", "width", str(frame))
        height = self.tk.call("winfo", "height", str(frame))
        x = self.tk.call("winfo", "rootx", str(frame))
        y = self.tk.call("winfo", "rooty", str(frame))

        # Remove the frame from the notebook without destroying it
        # self.tk.call("wm", "forget", str(frame))
        self.forget(frame)

        # Manage the frame as Toplevel window
        # (here ttk.Frame are not manageable)
        # Tcl command => wm manage .!frame ?
        self.tk.call("wm", "manage", str(frame))

        self.tk.call(
            "wm", "geometry", str(frame), f"{width}x{height}+{x}+{y}"
        )

        # Restore the tab when the Toplevel window is closed
        callback = self.register(
            lambda f=frame, t=tab_text: self.reattach_tab(f, t)
        )
        self.tk.call(
            "wm", "protocol", str(frame), "WM_DELETE_WINDOW", callback
        )

        self._detached[frame] = (tab_text, callback, self._tabs[frame])

    def reattach_tab(
        self, frame: str, tab_text: str | None = None
    ) -> None:
        """Reattach the frame to the notebook.

        The tab could be rename if needed.
        It reattaches the tab at the same position it was before being
        detached.

        Parameters
        ----------
        frame
            Frame to reattach in the notebook.
        tab_text
            Text of the tab if is not ``None``.
        """
        # Check if the frame is detached
        if frame not in self._detached:
            return

        # Recover the name and callback function, and erase it from the dict
        saved_text, callback, index = self._detached.pop(frame)
        if tab_text is None:
            tab_text = saved_text

        # Stop managing the frame as a window
        self.tk.call("wm", "forget", str(frame))

        # Add the frame to the notebook
        # Check if the index is the last one.
        if index == self._index - 1:
            self.add(frame, text=tab_text)
        else:
            self.insert(index, frame, text=tab_text)
        self.select(frame)

        # Release the registered Tcl callback
        self.deletecommand(callback)
