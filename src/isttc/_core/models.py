"""Exponential models shared by optimization and prediction."""

import numpy as np
from numpy.typing import ArrayLike, NDArray


def func_single_exp(x, a, tau, c):
    """Exponential decay plus a scaled constant offset.

    The model is ``a * (exp(-x / tau) + c)``, so its amplitude is ``a``
    and its additive baseline is ``a * c``.

    :param x: 1d array, independent variable
    :param a: float, amplitude parameter
    :param tau: float, time constant parameter
    :param c: float, offset scaled relative to the amplitude
    :return: computed exponential function values
    """
    return a * (np.exp(-x / tau) + c)


def func_multi_exp(x: ArrayLike, *params: float) -> NDArray[np.float64]:
    """Constant baseline plus a sum of exponential decays.

    Parameters are ``(amplitude_1, tau_1, amplitude_2, tau_2, ..., baseline)``. The
    baseline is additive and is not treated as a timescale component.
    """
    if len(params) < 3 or len(params) % 2 == 0:
        raise ValueError(
            "Multi-exponential parameters must be (amplitude, tau) pairs followed by a baseline"
        )

    x = np.asarray(x, dtype=float)
    if x.ndim != 1:
        raise ValueError("Lag times must be one-dimensional")
    amplitudes = np.asarray(params[:-1:2], dtype=float)
    taus = np.asarray(params[1:-1:2], dtype=float)
    baseline = float(params[-1])
    return baseline + np.sum(
        amplitudes[:, np.newaxis] * np.exp(-x[np.newaxis, :] / taus[:, np.newaxis]),
        axis=0,
    )
