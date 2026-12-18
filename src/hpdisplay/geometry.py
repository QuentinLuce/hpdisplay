import numpy as np


def get_shower_rotation_matrix(axis: np.ndarray) -> np.ndarray:
    r"""Compute the rotation matrix for projection into the shower plane.

    The rotation matrix :math:`[\hat{e}_x, \hat{e}_y, \hat{e}_z]` is defined
    such that:

    - :math:`\hat{e}_z` is along the shower axis,
    - :math:`\hat{e}_y = \hat{e}_z \times \hat{n}`,
    - :math:`\hat{e}_x = \hat{e}_z \times \hat{e}_y`,

    with :math:`\hat{n}` the unit vector normal to the ground plane.

    Parameters
    ----------
    axis : np.ndarray of shape (3,)
        Unit vector coordinates (u, v, w) of the axis of the shower.

    Returns
    -------
    np.ndarray
    """
    ez = -axis / np.linalg.norm(axis)
    n = np.array([0, 0, 1])
    tmp = np.cross(ez, n)
    if np.linalg.norm(tmp) > 1e-12:
        ey = tmp / np.linalg.norm(tmp)
    else:
        ey = np.array([0, 1, 0])
    ex = np.cross(ez, ey)

    return np.vstack([ex, ey, ez])


def get_shower_plane_coordinates(
    coordinates: np.ndarray,
    reference: np.ndarray,
    rotation_matrix: np.ndarray
) -> np.ndarray:
    """Compute the coordinates of station(s) into the shower plane.

    Parameters
    ----------
    coordinates : np.ndarray of shape (3,)
        Coordinates of the stations on ground.
    reference : np.ndarray of shape (3,)
        Coordinates of the reference point on ground.
    rotation_matrix
        Shower plane rotation matrix.

    Returns
    -------
    numpy.ndarray
    """
    return (coordinates - reference) @ rotation_matrix.T
    # return np.dot(coordinates - reference, rotation_matrix.T)


def get_ground_plane_coordinates(
    coordinates: np.ndarray,
    reference: np.ndarray,
    rotation_matrix: np.ndarray
) -> np.ndarray:
    """Compute the coordinates of shower plane point(s) onto the ground plane.

    Parameters
    ----------
    coordinates : np.ndarray of shape (3,)
        Shower plane coordinates of the point.
    reference : np.ndarray of shape (3,)
        Ground plane coordinates of the point.
    rotation_matrix
        Shower plane rotation matrix.

    Returns
    -------
    numpy.ndarray
    """
    return coordinates @ rotation_matrix + reference


def get_norm(position: np.ndarray) -> np.ndarray:
    """Compute the norm of position vector(s).

    Parameters
    ----------
    position
        Vector coordinates of the point(s).

    Returns
    -------
    numpy.ndarray
        Norm of the vector(s).
    """
    return np.sqrt(np.sum(position**2, axis=-1))


def get_distance(
        axis: np.ndarray,
        position: np.ndarray
    ) -> float:
    """Get the perpendicular distance of a station to the shower axis.

    Parameters
    ----------
    axis : np.ndarray of shape (3,)
        Unit vector coordinates (u, v, w) of the axis of the shower.
    position
        Vector coordinates of a station, in meters.

    Returns
    -------
    float
        Perpendicular distance, in meters.
    """
    scal = np.dot(position, axis)

    return np.sqrt(np.dot(position, position) - np.dot(scal, scal))
