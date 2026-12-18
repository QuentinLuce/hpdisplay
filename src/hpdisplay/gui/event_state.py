from __future__ import annotations
from dataclasses import dataclass, field


@dataclass
class EventState:
    """Lists and dictionaries of Haverah Park events.

    Notes
    -----
    The event lists are organized by year. The first index identifies
    the year, while the second identifies the event within that year.

    In case of running the display in a non-year mode, the events of the file
    are stored as if only one year is provided.
    """

    #: Selected events, grouped by year. Default is ``[]``.
    hpevents_selected: list[list[Event]] = field(default_factory=list)
    #: IDs of selected events, grouped by year. Default is ``[]``.
    hpevents_selected_id: list[list[int]] = field(default_factory=list)
    #: Rejected events, grouped by year. Default is ``[]``.
    hpevents_rejected: list[list[Event]] = field(default_factory=list)
    #: IDs of rejected events, grouped by year.
    hpevents_rejected_id: list[list[int]] = field(default_factory=list)
    #: Events without a default reconstruction, grouped by year.
    #: Default is ``[]``.
    hpevents_failed: list[list[Event]] = field(default_factory=list)
    #: IDs of events without of default reconstruction available.
    #: Default is ``[]``.
    hpevents_failed_id: list[list[int]] = field(default_factory=list)
    #: Mapping between event IDs and their positions (year index, event index).
    id_to_index: dict[int, tuple[int, int]] = field(default_factory=dict)
    #: Mapping between Treeview item identifiers and event positions.
    tree_items: dict[str, tuple[int, int]] = field(default_factory=dict)
    #: Mapping between event positions and Treeview item identifiers.
    position_to_item: dict[tuple[int, int], str] = field(default_factory=dict)
    #: Position of the currently displayed event (year index, event index).
    #: Default position is ``(0, 0)``.
    current_position: tuple[int, int] = (0, 0)

    @property
    def current_event(self) -> Event:
        """Return the event associated to :attr:`current_position`."""
        index_year, index_event = self.current_position
        return self.hpevents_selected[index_year][index_event]

    @property
    def current_id(self) -> int:
        """Return the ID of the current displayed event."""
        return self.current_event.event_id

    def update_position(self, position: tuple[int, int]) -> None:
        """Update the position of the event to display.

        Parameters
        ----------
        position
            New position of the event to display.
        """
        self.current_position = position

    def update_id_to_index(self) -> None:
        """Update the mapping between event IDs and their positions."""
        self.id_to_index.clear()
        for iyear, year in enumerate(self.hpevents_selected_id):
            for ievt, eid in enumerate(year):
                self.id_to_index[eid] = (iyear, ievt)

    def next(self) -> bool:
        """Update :attr:`current_position` with the next position.

        Returns
        -------
        bool
            Next position to display. ``False`` if :attr:`current_position` is
            already the last available position, ``True`` otherwise.

        Notes
        -----
        If :attr:`current_position` is the last available position of a year,
        :func:`next` jumps to the next year if any.
        """
        index_year, index_event = self.current_position
        if index_event < len(self.hpevents_selected[index_year]) - 1:
            index_event += 1
        elif index_year < len(self.hpevents_selected) - 1:
            index_year += 1
            index_event = 0
        else:
            return False

        self.current_position = (index_year, index_event)
        return True

    def previous(self) -> bool:
        """Update :attr:`current_position` with the previous position.

        Returns
        -------
        bool
            Previous position to display. ``False`` if :attr:`current_position`
            is already the first available position, ``True`` otherwise.

        Notes
        -----
        If :attr:`current_position` is the first available position of a year,
        :func:`previous` jumps to the previous year if any.
        """
        index_year, index_event = self.current_position
        if index_event > 0:
            index_event -= 1
        else:
            if index_year > 0:
                index_year -= 1
                index_event = len(self.hpevents_selected[index_year]) - 1
            else:
                return False

        self.current_position = (index_year, index_event)
        return True
