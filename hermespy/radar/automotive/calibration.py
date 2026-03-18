# -*- coding: utf-8 -*-
"""
=====================
Radar Calibration
=====================

Placeholder for radar antenna array calibration matrices.
Corrects gain/phase mismatches and mutual coupling between antenna elements.
"""

from __future__ import annotations
from abc import ABC, abstractmethod

import numpy as np


class CalibrationModel(ABC):
    """Abstract base class for radar calibration models.

    A calibration model applies a correction matrix to the received signal
    before angle estimation, compensating for hardware imperfections such as
    per-element gain/phase offsets and mutual coupling.

    The corrected signal is:

    .. math::

        \\mathbf{x}_{\\text{cal}} = \\mathbf{C}^{-1} \\mathbf{x}_{\\text{raw}}

    where :math:`\\mathbf{C}` is the calibration matrix (N_ant x N_ant).
    """

    @abstractmethod
    def calibrate(self, signal: np.ndarray) -> np.ndarray:
        """Apply calibration correction to the received signal.

        Args:
            signal: Raw received signal matrix of shape (N_antennas, N_samples).

        Returns:
            Calibrated signal matrix of the same shape.
        """
        ...

    @abstractmethod
    def num_antennas(self) -> int:
        """Number of antennas this calibration model is configured for."""
        ...


class IdealCalibration(CalibrationModel):
    """Identity calibration — no correction applied.

    Use this as a default when no calibration data is available.
    Equivalent to a perfectly calibrated array.
    """

    def __init__(self) -> None:
        pass

    def calibrate(self, signal: np.ndarray) -> np.ndarray:
        return signal

    def num_antennas(self) -> int:
        return 0  # works with any number of antennas


class MatrixCalibration(CalibrationModel):
    """Calibration using an explicit correction matrix.

    The matrix :math:`\\mathbf{C}` captures per-element gain/phase errors
    and mutual coupling. During calibration, the inverse is applied:

    .. math::

        \\mathbf{x}_{\\text{cal}} = \\mathbf{C}^{-1} \\mathbf{x}_{\\text{raw}}

    The inverse is precomputed at construction time.

    Args:
        matrix: Calibration matrix of shape (N_antennas, N_antennas).
                Can be complex-valued to capture both gain and phase errors.
    """

    __matrix: np.ndarray
    __inverse: np.ndarray

    def __init__(self, matrix: np.ndarray) -> None:
        if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
            raise ValueError("Calibration matrix must be square (N_ant x N_ant).")

        self.__matrix = matrix.copy()
        self.__inverse = np.linalg.inv(matrix)

    @property
    def matrix(self) -> np.ndarray:
        """The calibration matrix C."""
        return self.__matrix.copy()

    @property
    def inverse(self) -> np.ndarray:
        """The precomputed inverse C^{-1}."""
        return self.__inverse.copy()

    def calibrate(self, signal: np.ndarray) -> np.ndarray:
        if signal.shape[0] != self.__matrix.shape[0]:
            raise ValueError(
                f"Signal has {signal.shape[0]} antennas but calibration "
                f"matrix is {self.__matrix.shape[0]}x{self.__matrix.shape[1]}."
            )
        return self.__inverse @ signal

    def num_antennas(self) -> int:
        return self.__matrix.shape[0]


class DiagonalCalibration(CalibrationModel):
    """Calibration using per-element gain/phase corrections only (no coupling).

    Faster than full matrix calibration — O(N) instead of O(N^2) per sample.

    Args:
        gains: Complex gain correction per element, shape (N_antennas,).
               Example: ``np.array([1.0, 0.95*np.exp(1j*0.1), ...])``
    """

    __gains: np.ndarray
    __inverse_gains: np.ndarray

    def __init__(self, gains: np.ndarray) -> None:
        if gains.ndim != 1:
            raise ValueError("Gains must be a 1D array of shape (N_antennas,).")
        if np.any(gains == 0):
            raise ValueError("Gains must be non-zero for inversion.")

        self.__gains = gains.copy()
        self.__inverse_gains = 1.0 / gains

    @property
    def gains(self) -> np.ndarray:
        """Per-element complex gains."""
        return self.__gains.copy()

    def calibrate(self, signal: np.ndarray) -> np.ndarray:
        if signal.shape[0] != len(self.__gains):
            raise ValueError(
                f"Signal has {signal.shape[0]} antennas but calibration "
                f"has {len(self.__gains)} elements."
            )
        return self.__inverse_gains[:, np.newaxis] * signal

    def num_antennas(self) -> int:
        return len(self.__gains)


class MeasuredCalibration(CalibrationModel):
    """Calibration from a measured steering vector set.

    Instead of an explicit correction matrix, this model stores measured
    steering vectors at known angles and uses them to build a corrected
    manifold for angle estimation.

    This is useful when the array response has been characterized in an
    anechoic chamber or via over-the-air calibration.

    Args:
        angles: Array of calibration angles in radians, shape (K,).
        steering_vectors: Measured steering vectors, shape (N_antennas, K).
    """

    __angles: np.ndarray
    __steering_vectors: np.ndarray

    def __init__(self, angles: np.ndarray, steering_vectors: np.ndarray) -> None:
        if angles.ndim != 1:
            raise ValueError("Angles must be 1D.")
        if steering_vectors.ndim != 2:
            raise ValueError("Steering vectors must be 2D (N_antennas x K).")
        if steering_vectors.shape[1] != len(angles):
            raise ValueError("Number of steering vectors must match number of angles.")

        self.__angles = angles.copy()
        self.__steering_vectors = steering_vectors.copy()

    @property
    def angles(self) -> np.ndarray:
        """Calibration angles in radians."""
        return self.__angles.copy()

    @property
    def steering_vectors(self) -> np.ndarray:
        """Measured steering vectors, shape (N_antennas, K)."""
        return self.__steering_vectors.copy()

    def calibrate(self, signal: np.ndarray) -> np.ndarray:
        # For measured calibration, the raw signal is passed through as-is.
        # The correction happens inside angle estimators that use the
        # measured manifold instead of the ideal one.
        return signal

    def num_antennas(self) -> int:
        return self.__steering_vectors.shape[0]
