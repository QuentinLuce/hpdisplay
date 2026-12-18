from __future__ import annotations

from iminuit import Minuit
from typing import Callable
from dataclasses import dataclass, replace


@dataclass(slots=True, frozen=True)
class FitParameter:
    """Attributes of the parameters to be fitted."""

    #: Name of the parameter.
    name: str
    #: Value of the parameter.
    value: float
    #: Minimal value of the parameter used during the minimization.
    min_value: float
    #: Maximal value of the parameter used during the minimization.
    max_value: float
    #: Uncertainty on the parameter.
    error: float
    #: Whether or not the parameter is fixed to
    #: :attr:`~hpdiplay.minuit.FitParameter.value` during the minimization.
    is_fixed: bool

    def with_value(self, new_value: float) -> FitParameter:
        """Replace the current value of the parameter by the provided one.

        Parameters
        ----------
        new_value
            New value of the parameter.

        Returns
        -------
        FitParameter
            Parameter with its value updated (previous one is "deleted").
        """
        return replace(self, value=new_value)

    def with_error(self, new_error: float) -> FitParameter:
        """Replace the current error of the parameter by the provided one.

        Parameters
        ----------
        new_error
            New error of the parameter.

        Returns
        -------
        FitParameter
            Parameter with its error updated (previous one is "deleted").
        """
        return replace(self, error=new_error)

    def with_bounds(
        self,
        min_value: float | None = None,
        max_value: float | None = None
    ) -> FitParameter:
        """Replace the current bounds of the parameter by the provided ones.

        Parameters
        ----------
        min_value
            New minimal value of the parameter.
        max_value
            New maximal value of the parameter.

        Returns
        -------
        FitParameter
            Parameter with its bounds updated (previous one is "deleted").
        """
        return replace(
            self,
            min_value=self.min_value if min_value is None else min_value,
            max_value=self.max_value if max_value is None else max_value
        )

    def with_fixed(self, is_fixed: bool) -> FitParameter:
        """Replace the current fixed status with the provided one.

        Parameters
        ----------
        is_fixed
            New fixed status of the parameter.

        Returns
        -------
        FitParameter
            Parameter with its fixed status updated (previous one is
            "deleted").
        """
        return replace(self, is_fixed=is_fixed)


class MyMinuit:
    """Custom Minuit object used for the minimization."""

    def __init__(
        self,
        fcn: Callable,
        parameters: dict[str, FitParameter],
    ):
        #: Function to be minimized.
        self.fcn = fcn
        #: Parameters of the fit (free or fixed).
        self.parameters = parameters

    def create(self) -> Minuit:
        """Create a Minuit object.

        Returns
        -------
        Minuit
        """
        m = Minuit(
            self.fcn,
            **{name: p.value for name, p in self.parameters.items()}
        )

        for name, p in self.parameters.items():
            m.limits[name] = (p.min_value, p.max_value)
            m.fixed[name] = p.is_fixed

        return m

    def minimize(
        self,
        values: dict[str, float] | None = None,
        fixed: dict[str, bool] | None = None,
        minimizer: str = "migrad",
        tolerance: float = 1e-3,
        print_fcn: Callable[[Minuit], None] | None = None
    ) -> Minuit:
        """Configure the Minuit object and do the minimization.

        Parameters
        ----------
        values
            Initial values of the fit parameters. Default = ``None``.
        fixed
            Fixed statuses of the fit parameters. Default = ``None``.
        minimizer
            Name of the minimizer algorithms.
            See `Minuit documentation
            <https://root.cern.ch/download/minuit.pdf>`__
            The supported cases here are: 'migrad', 'minos' or 'simplex'.
            Default is ``'migrad'``.
        tolerance
            Tolerance of the minimizer. Default = ``0.001``.
        print_fcn
            Callable to print the results of the minimization procedure if
            provided. Default = ``None``.

        Returns
        -------
        Minuit
        """
        m = self.create()
        if values:
            for name, value in values.items():
                m.values[name] = value

        if fixed:
            for name, is_fixed in fixed.items():
                m.fixed[name] = is_fixed

        m.errordef = 1
        m.tol = tolerance

        match minimizer:
            case "minos":
                m.minos()
            case "migrad":
                m.migrad()
            case "simplex":
                m.simplex()
            case _:
                raise ValueError(
                    f"Unknown minimizer algorithm {minimizer}!"
                    f"Add it in hpdiplay.minuit.MyMinuit.minimize if needed."
                )

        if print_fcn is not None:
            print_fcn(m)

        return m
