import logging
from tkinter import END
from tkinter.scrolledtext import ScrolledText


IGNORED_MSG = ("font.family must be one of",)


# Loggers
class CustomLogger(logging.Logger):
    """Logger displaying the outputs of the minimization procedure.

    Two intermediate levels are added to the standard ones:

    ========= ===== =============================
    Level     Value Method
    ========= ===== =============================
    DEBUG        10 :meth:`~logging.Logger.debug`
    SCAN         15 :meth:`scan`
    PROCESS      16 :meth:`process`
    INFO         20 :meth:`~logging.Logger.info`
    ========= ===== =============================

    Notes
    -----
    The level names are registered with :func:`logging.addLevelName` when
    this module is imported, which affects the whole process.
    """

    #: Numeric value of the SCAN level.
    SCAN = 15
    #: Numeric value of the PROCESS level.
    PROCESS = 16

    logging.addLevelName(SCAN, "SCAN")
    logging.addLevelName(PROCESS, "PROCESS")

    def scan(self, msg: str, *args, **kwargs) -> None:
        """Log a message with level SCAN.

        Parameters
        ----------
        msg
            Message to log, optionally containing ``%`` format specifiers.
        *args
            Arguments merged into `msg` by string formatting.
        **kwargs
            Keyword arguments passed to :meth:`logging.Logger.log`
            (e.g. ``exc_info``, ``extra``).
        """
        if self.isEnabledFor(self.SCAN):
            self._log(self.SCAN, msg, args, **kwargs)

    def process(self, msg: str, *args, **kwargs) -> None:
        """Log a message with level PROCESS.

        Parameters
        ----------
        msg
            Message to log, optionally containing ``%`` format specifiers.
        *args
            Arguments merged into `msg` by string formatting.
        **kwargs
            Keyword arguments passed to :meth:`logging.Logger.log`
            (e.g. ``exc_info``, ``extra``).
        """
        if self.isEnabledFor(self.PROCESS):
            self._log(self.PROCESS, msg, args, **kwargs)


class LoggerFactory:
    """Factory of :class:`CustomLogger` instances.

    This class is not meant to be instantiated: use :meth:`get`.
    """

    @classmethod
    def get(cls, name: str, level: int) -> CustomLogger:
        """Return the logger ``hpdisplay.<name>``.

        Parameters
        ----------
        name
            Name of the logger, without the ``hpdisplay.`` prefix.
        level
            Logging level applied to the logger (e.g. ``logging.INFO``).

        Returns
        -------
        CustomLogger
            The logger, with propagation to parent loggers disabled.

        Notes
        -----
        This method calls :func:`logging.setLoggerClass`, which changes the
        logger class globally for all loggers created afterwards, not only
        those of this package. The level is reset to `default` at each call.
        """
        logging.setLoggerClass(CustomLogger)

        logger = logging.getLogger(
            f"hpdisplay.{name}"
        )
        logger.setLevel(level)
        logger.propagate = False

        return logger


# Some utilities for debugging.
def _show_logging_tree():
    """Display name, level and propagation status of all loggers."""
    root = logging.getLogger()

    def level_name(logger: logging.Logger | CustomLogger) -> str:
        """Get the level name of a logger.

        Parameters
        ----------
        logger
            Logger to be examined.
        """
        return logging.getLevelName(logger.level)

    logging.debug(
        f"{"root":40} level={level_name(root)} "
        f"propagate={root.propagate}"
    )

    for name, obj in logging.getLogger().manager.loggerDict.items():
        if isinstance(obj, logging.Logger):
            print(
                f"- {name:40} "
                f"level={level_name(obj):8} "
                f"propagate={obj.propagate}"
            )


# Handlers
class StreamHandler(logging.StreamHandler):
    """StreamHandler with messages regarding unknown font family removed."""

    def __init__(self):
        logging.StreamHandler.__init__(self)

    def emit(self, record: logging.LogRecord) -> None:
        """Display a record.

        Parameters
        ----------
        record
            Record to be displayed.
        """
        msg = record.getMessage()

        if any(msg.startswith(text) for text in IGNORED_MSG):
            return

        self.stream.write(msg + "\n")
        self.flush()


class LoggingHandler(logging.Handler):
    """LoggingHandler displaying the outputs in a :class:`tk.ScrolledText`."""

    def __init__(self, scrolled_text: ScrolledText) -> None:
        logging.Handler.__init__(self)
        #: ScrolledText widget where to displayed the output.
        self.scrolled_text = scrolled_text

    def emit(self, record: logging.LogRecord) -> None:
        """Display a record.

        Parameters
        ----------
        record
            Record to be displayed.
        """
        msg = self.format(record)

        self.scrolled_text.configure(state='normal')
        self.scrolled_text.insert(END, msg + '\n')
        self.scrolled_text.configure(state='disabled')
        # Autoscroll to the bottom
        self.scrolled_text.yview(END)
        # self.scrolled_text.put(record)
