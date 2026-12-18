import logging
import numpy as np
from enum import Enum


class AttenuationModel(Enum):
    """Haverah Park attenuation models.

    References
    ----------
        .. [Edge1973] Edge et al.,
           `J. Phys. A: Math. Nucl. Gen. 6 (1973) 1612
           <https://iopscience.iop.org/article/10.1088/0305-4470/6/10/019>`__
        .. [Ave2003] Ave et al.,
           `Astropart. Phys. 19 (2003) 47-60
           <https://arxiv.org/abs/astro-ph/0112253>`__
    """

    #: Attenuation model from [Edge1973]_.
    Edge = "Edge et al."
    #: Attenuation model from [Ave2003]_.
    Ave = "Ave et al."


class EnergyModel(Enum):
    """Energy calibration models.

    References
    ----------
        .. [Coy1997] R.N. Coy et al.,
           `ApJ 6 (1997) 263-270
           <https://www.sciencedirect.com/science/article/abs/pii/S0927650596000606>`__
    """

    #: Energy model from proton simulations in [Ave2003]_.
    Ave_proton = 0
    #: Energy model from iron simulations in [Ave2003]_.
    Ave_iron = 1
    #: Energy model from simulations in [Coy1997]_.
    Coy = 2


def get_attenuation(theta: float, model: AttenuationModel) -> float:
    r"""Attenuation model function.

    The function for model
    :py:attr:`~hpdisplay.calibration.AttenuationModel.Edge` follows:

    .. math::
        f(\theta) = \exp\left(\frac{1018}{760}(\sec\theta - 1)\right),

    and for model :py:attr:`~hpdisplay.calibration.AttenuationModel.Ave`
    follows:

    .. math::
        f(\theta) = \exp\left(\frac{1016}{540}(\sec\theta - \sec 26)\right),

    where :math:`\theta` is the zenith angle of the shower.

    Parameters
    ----------
    theta
        Zenith angle of arrival direction, in degrees.
    model
        Model of the attenuation.

    Returns
    -------
    float
        Value of the attenuation.
    """
    sec_theta = 1. / np.cos(theta * np.pi / 180.)
    match model:
        case AttenuationModel.Ave:
            lamb = 580  # +/- 50 g/cm^2
            sec_26 = 1. / np.cos(26. * np.pi / 180.)
            return np.exp(1016. / lamb * (sec_theta - sec_26))
        case AttenuationModel.Edge:
            lamb = 760  # +/- 40 g/cm^2
            return np.exp(1018. / lamb * (sec_theta - 1.))
        case _:
            raise ValueError(f"Unknown attenuation model: {model}!")


def get_rho600(
    rho_lambda: float, theta: float, model: AttenuationModel
) -> float:
    r"""Get the shower size from the equivalent shower size.

    Parameters
    ----------
    rho_lambda
        Equivalent shower size for a shower, in particles per square meter.
    theta
        Zenith angle of arrival direction, in degrees.
    model
        Model of the attenuation.

    Returns
    -------
    float
        Shower size, :math:`\rho(600)`, in particles per square meter.
    """
    return rho_lambda / get_attenuation(theta, model)


def get_rho_lambda(
    rho600: float, theta: float, model: AttenuationModel
) -> float:
    r"""Get the equivalent value of the shower size.

    Parameters
    ----------
    rho600
        Shower size, in particles per square meter.
    theta
        Zenith angle of arrival direction, in degrees.
    model
        Model of the attenuation.

    Returns
    -------
    float
        Equivalent vertical shower size, :math:`\rho_\lambda(600)`, in
        particles per square meter.
    """
    return rho600 * get_attenuation(theta, model)


def get_energy(
    rho600: float,
    theta: float,
    attenuation_model: AttenuationModel,
    energy_model: EnergyModel
) -> float:
    r"""Get the energy from the shower size of equivalent vertical direction.

    The calibration curve follows:

    .. math::
        E = A \rho_\lambda(600)^B

    where :math:`A` is expressed in eV. 

    Parameters
    ----------
    rho600
        Shower size, in particles per square meter.
    theta
        Zenith angle of arrival direction, in degrees.
    attenuation_model
        Model of the attenuation.
    energy_model
        Model of the energy calibration.

    Returns
    -------
    float
        For zenith angle < 90\u00b0, returns the energy, else returns ``0.0``.
    """
    if theta >= 90.:
        return 0.0
    else:
        rho_lambda = get_rho_lambda(rho600, theta, attenuation_model)
        match energy_model:
            case EnergyModel.Ave_proton:
                return 6.16e17 * rho_lambda**0.998
            case EnergyModel.Ave_iron:
                return 5.74e17 * rho_lambda**1.011
            case EnergyModel.Coy:
                return 7.04e17 * rho_lambda**1.018
            case _:
                raise ValueError(f"Unknown energy model: {energy_model}!")


###############################################################################
###############################################################################
def main() -> None:
    """Test of the functions."""
    rho600 = 10.  # m^{-2}
    theta = 25.  # in degrees

    logger = logging.getLogger()
    logger.setLevel(logging.DEBUG)
    logging.debug(
        f"Module calibration:"
        f"Test for \u03c1(600) = {rho600} m\u207b\u00b2 and "
        f"\u03b8 = {theta}\u00b0"
    )

    energy_Ave_proton = get_energy(
        rho600, theta, AttenuationModel.Ave, EnergyModel.Ave_proton
    )
    logging.debug(
        f"Energy from attenuation model: Ave "
        f"and energy model: Ave, proton, E = {energy_Ave_proton:.2e} eV.")

    energy_Ave_iron = get_energy(
        rho600, theta, AttenuationModel.Ave, EnergyModel.Ave_iron
    )
    logging.debug(
        f"Energy from attenuation model: Ave "
        f"and energy model: Ave, iron, E = {energy_Ave_iron:.2e} eV.")

    energy_Coy = get_energy(
        rho600, theta, AttenuationModel.Edge, EnergyModel.Coy
    )
    logging.debug(
        f"Energy from attenuation model: Edge "
        f"and energy model: Coy, E = {energy_Coy:.2e} eV.")


if __name__ == "__main__":
    main()
