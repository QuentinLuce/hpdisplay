from __future__ import annotations

import operator
import numpy as np

from typing import Any, Callable
from collections.abc import Iterable
from abc import ABC, abstractmethod
from dataclasses import dataclass, field


@dataclass
class Cut(ABC):
    """Abstract base class for event selection criteria.

    A cut represents a condition that an event must satisfy to be considered
    valid. Each cut is callable and returns a boolean indicating whether the
    event passes the criterion.

    Subclasses must implement the :meth:`__call__` and :meth:`description`
    methods.

    Attributes
    ----------
    attribute
        Name of the attribute of the object to evaluate.
    rejected
        Number of events failing this selection criterion.

    Notes
    -----
    The base class does not implement any selection criterion. It only defines
    the common interface expected by :class:`EventSelector`.
    """

    attribute: str
    rejected: int = field(default=0, init=False)

    @property
    @abstractmethod
    def description(self) -> str:
        """Return the description of the selection criterion to apply."""
        ...

    @abstractmethod
    def __call__(self, event: Any) -> bool:
        """Evaluate the cut on an event.

        Parameters
        ----------
        event
            Event to be evaluated. For the display of Haverah Park events,
            event is a ``~hpdisplay.event.Event``.

        Returns
        -------
        bool
            ``True`` if the event passes the cut, ``False`` otherwise.
        """
        ...


@dataclass
class Comparison(Cut):
    """Selection criterion based on a comparison with a threshold.

    Attributes
    ----------
    func
        Comparison operator used to evaluate the value of the provided
        attribute against the threshold.
    threshold
        Value against which the extracted property is compared.

    Examples
    --------
    Select events with a zenith angle below 45 degrees::

        cut = ComparisonCut(
            attribute="theta", func=operator.lt, threshold=45
        )

    Notes
    -----
    The comparison operator can be any callable returning a boolean.
    The :mod:`operator` module provides the standard comparison
    operators:

    - :func:`operator.lt`: less than (``<``)
    - :func:`operator.le`: less than or equal to (``<=``)
    - :func:`operator.gt`: greater than (``>``)
    - :func:`operator.ge`: greater than or equal to (``>=``)
    - :func:`operator.eq`: equal to (``==``)
    - :func:`operator.ne`: not equal to (``!=``)
    """

    func: Callable[[Any, Any], bool]
    threshold: Any

    @property
    def description(self):
        """Return the description of the selection criterion."""
        symbols = {
            operator.lt: "<",
            operator.le: "≤",
            operator.gt: ">",
            operator.ge: "≥",
            operator.eq: "==",
            operator.ne: "!=",
        }
        symbol = symbols.get(self.func, "?")
        return f"{self.attribute} {symbol} {self.threshold}"

    def __call__(self, event):
        """Check whether the event satisfies the chosen criterion."""
        value = getattr(event, self.attribute)
        return self.func(value, self.threshold)


@dataclass
class Between(Cut):
    r"""Selection criterion requiring a value to lie within an interval.

    Attributes
    ----------
    minimum
        Lower boundary of the accepted interval.
    maximum
        Upper boundary of the accepted interval.

    Examples
    --------
    Select events with a core position between -500 and 500 metres::

        cut = BetweenCut(
            attribute="xcore", minimum=-500, maximum=500
        )

    Select events within a given event ID range (i.e. a given time range)::

        cut = BetweenCut(
            attribute="event_id", minimum=date_start_id, maximum=date_stop_id
        )

    Notes
    -----
    Both boundaries are exclusive. To include either boundary, use a different
    implementation or a combination of :class:`Comparison`.
    """

    minimum: Any
    maximum: Any

    def __post_init__(self):
        """Check if minmimum < maximum, else raise :exc:`ValueError`."""
        if self.minimum >= self.maximum:
            raise ValueError(
                "The minimum boundary must be smaller than the maximum."
            )

    @property
    def description(self) -> str:
        """Return the description of the selection criterion."""
        return f"{self.minimum} < {self.attribute} < {self.maximum}"

    def __call__(self, event: Any) -> bool:
        """Check whether the event value lies within the specified bounds."""
        value = getattr(event, self.attribute)
        return self.minimum < value < self.maximum


class EventSelector:
    """Apply a collection of selection criteria to a list of events.

    The selector evaluates a sequence of :class:`Cut` objects and determines
    whether an event satisfies all selection criteria.

    It also maintains statistics about the selection process, including the
    number of accepted and rejected events and the number of failures
    associated with each individual cut.

    Parameters
    ----------
    cuts : Iterable[Cut]
        Collection of selection criteria to be applied. Cuts are evaluated in
        the order in which they are provided.

    Attributes
    ----------
    cuts : list[Cut]
        Selection criteria applied by the selector.
    accepted : int
        Number of events passing all selection criteria.
    rejected : int
        Number of events failing at least one selection criterion.

    Notes
    -----
    All cuts are evaluated for every event, even if an earlier cut has
    already failed.

    Consequently, the rejection count associated with an individual cut
    represents the total number of events failing that criterion. An event may
    therefore contribute to several cut rejection counts.
    """

    def __init__(self, cuts: Iterable[Cut]):
        self.cuts = list(cuts)
        self.accepted = 0
        self.rejected = 0

    def evaluate(self, event: event.Event) -> tuple(bool, list[Cut]):
        """Evaluate all selection criteria on an event.

        Parameters
        ----------
        event : Event
            Event to be evaluated.

        Returns
        -------
        passed : bool
            ``True`` if the event passes all selection criteria,
            ``False`` otherwise.
        failed : list[Cut]
            List of selection criteria that the event failed.
            The list is empty if the event passes all criteria.

        Notes
        -----
        The selector updates its statistics every time this method
        is called. Evaluating the same event multiple times therefore
        increments the counters multiple times.
        """
        failed = []
        for cut in self.cuts:
            if not cut(event):
                cut.rejected += 1
                failed.append(cut.attribute)
                break

        if failed:
            self.rejected += 1
            return False, failed
        else:
            self.accepted += 1
            return True, failed

    def statistics(self) -> None:
        """Display the final statistics about the selection process."""
        text =\
            f"Total events: {self.accepted + self.rejected}\n\n"\
            f"Number of rejected events:\nCut in\n"

        total_events = self.accepted + self.rejected

        for cut in self.cuts:
            if cut.attribute == "event_id":
                text +=\
                    f"- date: {cut.rejected} ("\
                    f"{100*(cut.rejected / (total_events)):.2f}%)\n\n"
            else:
                text +=\
                    f"- {cut.attribute}: {cut.rejected} ("\
                    f"{100*(cut.rejected / (total_events)):.2f}%)\n\n"

        text += f"\nTotal selected events: {self.accepted}"
        return text

    def reset(self) -> None:
        """Reset all selection statistics to zero."""
        self.accepted = 0
        self.rejected = 0

        for cut in self.cuts:
            cut.rejected = 0
