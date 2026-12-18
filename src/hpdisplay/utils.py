from __future__ import annotations

import os
import sys
import errno
import logging
from psutil import Process


def export(fn):
    """Export decorator to avoid writing __all__ in each module.

    References
    ----------
    https://stackoverflow.com/questions/44834/what-does-all-mean-in-python
    """
    mod = sys.modules[fn.__module__]
    if hasattr(mod, '__all__'):
        mod.__all__.append(fn.__name__)
    else:
        mod.__all__ = [fn.__name__]
    return fn


def check_files(filename: str) -> None:
    """Check the existence of a file.

    Parameters
    ----------
    filename
        Path of the file.
    """
    if os.path.exists(filename):
        logging.info(f"File {filename} exists.")
    else:
        logging.error(f"File {filename} not found.")
        raise FileNotFoundError(
            errno.ENOENT, os.strerror(errno.ENOENT), filename
        )


def memory_usage() -> float:
    """Check the memory usage of the current process."""
    process = psutil.Process(os.getpid())
    return process.memory_info().rss / (1024 * 1024)  # Memory in MB


def update_errorbar(
    errorbar: matplotlib.container.ErrorbarContainer,
    x: list[float],
    y: list[float],
    yerr: list[float] = []
) -> None:
    """Update the errorbar of matplotlib."""
    # Update data (could use set_xdata or set_ydata)
    errorbar.lines[0].set_data(x, y)

    # Update error bars
    segments = [
        [[xi, yi - ei], [xi, yi + ei]] for xi, yi, ei in zip(x, y, yerr)
    ]
    errorbar.lines[2][0].set_segments(segments)

    # Update caps
    if len(errorbar.lines[1]) == 2:
        errorbar.lines[1][0].set_data(x, y - yerr)
        errorbar.lines[1][1].set_data(x, y + yerr)


def resize_figures(event, fig, canvas) -> None:
    """Resize canvas to 10x10 min."""
    if event.width < 10 or event.height < 10:
        return

    dpi = fig.get_dpi()
    fig.set_size_inches(event.width / dpi, event.height / dpi)
    canvas.draw_idle()


def resize_image(event, canvas) -> None:
    """Resize image."""
    canvas.coords(
        "image",
        event.width // 2,
        event.height // 2
    )
