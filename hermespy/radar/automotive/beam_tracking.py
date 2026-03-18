# -*- coding: utf-8 -*-
"""
===============
Beam Tracking
===============

Beam tracking module that updates the beamformer steering direction
based on predicted target positions from the target tracker.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import List, Optional

import numpy as np

from .target_tracking import TrackState


class BeamTracker(ABC):
    """Abstract base class for beam tracking strategies.

    A beam tracker computes the next beamformer steering weights based on
    the current set of confirmed tracks.
    """

    @abstractmethod
    def compute_steering(
        self,
        tracks: List[TrackState],
        num_antennas: int,
        carrier_frequency: float,
        element_spacing: float,
        dt: float,
    ) -> np.ndarray:
        """Compute beamformer weights for the next frame.

        Args:
            tracks: List of confirmed tracks.
            num_antennas: Number of antenna elements.
            carrier_frequency: Carrier frequency in Hz.
            element_spacing: Inter-element spacing in meters.
            dt: Time until the next frame in seconds (for prediction).

        Returns:
            Complex weight vector of shape (num_antennas,), or
            weight matrix of shape (num_antennas, num_beams) for multi-beam.
        """
        ...


class FixedBeamTracker(BeamTracker):
    """Fixed beam — no adaptation.

    Always steers to a fixed direction, useful as a baseline.

    Args:
        steering_angle: Fixed steering angle in radians. Default is broadside (0).
    """

    def __init__(self, steering_angle: float = 0.0) -> None:
        self.__angle = steering_angle

    @property
    def steering_angle(self) -> float:
        return self.__angle

    @steering_angle.setter
    def steering_angle(self, value: float) -> None:
        self.__angle = value

    def compute_steering(
        self,
        tracks: List[TrackState],
        num_antennas: int,
        carrier_frequency: float,
        element_spacing: float,
        dt: float,
    ) -> np.ndarray:
        from scipy.constants import speed_of_light

        wavelength = speed_of_light / carrier_frequency
        d = element_spacing / wavelength
        w = np.exp(
            -1j * 2 * np.pi * d * np.arange(num_antennas) * np.sin(self.__angle)
        )
        return w / np.linalg.norm(w)


class PredictiveBeamTracker(BeamTracker):
    """Steers the beam toward the predicted position of the strongest/closest track.

    Uses the tracker's predicted state to point the beam ahead of the target.

    Args:
        priority: How to select which track to follow.
                  'closest' selects the nearest target.
                  'strongest' selects based on track hits (proxy for SNR).
    """

    def __init__(self, priority: str = "closest") -> None:
        if priority not in ("closest", "strongest"):
            raise ValueError("priority must be 'closest' or 'strongest'.")
        self.__priority = priority

    @property
    def priority(self) -> str:
        return self.__priority

    def compute_steering(
        self,
        tracks: List[TrackState],
        num_antennas: int,
        carrier_frequency: float,
        element_spacing: float,
        dt: float,
    ) -> np.ndarray:
        from scipy.constants import speed_of_light

        wavelength = speed_of_light / carrier_frequency
        d = element_spacing / wavelength

        if len(tracks) == 0:
            # No tracks — broadside
            return np.ones(num_antennas, dtype=complex) / np.sqrt(num_antennas)

        # Select target
        if self.__priority == "closest":
            target = min(tracks, key=lambda t: np.linalg.norm(t.position))
        else:
            target = max(tracks, key=lambda t: t.hits)

        # Predicted position
        pred_pos = target.position + target.velocity * dt
        angle = np.arctan2(pred_pos[0], pred_pos[1])  # azimuth

        w = np.exp(-1j * 2 * np.pi * d * np.arange(num_antennas) * np.sin(angle))
        return w / np.linalg.norm(w)


class MultiBeamTracker(BeamTracker):
    """Generates one beam per confirmed track.

    Returns a weight matrix of shape (num_antennas, num_tracks) so that
    multiple targets can be tracked simultaneously.

    Args:
        max_beams: Maximum number of simultaneous beams.
    """

    def __init__(self, max_beams: int = 4) -> None:
        self.__max_beams = max_beams

    @property
    def max_beams(self) -> int:
        return self.__max_beams

    def compute_steering(
        self,
        tracks: List[TrackState],
        num_antennas: int,
        carrier_frequency: float,
        element_spacing: float,
        dt: float,
    ) -> np.ndarray:
        from scipy.constants import speed_of_light

        wavelength = speed_of_light / carrier_frequency
        d = element_spacing / wavelength

        if len(tracks) == 0:
            w = np.ones(num_antennas, dtype=complex) / np.sqrt(num_antennas)
            return w[:, np.newaxis]

        selected = tracks[: self.__max_beams]
        W = np.zeros((num_antennas, len(selected)), dtype=complex)

        for i, track in enumerate(selected):
            pred_pos = track.position + track.velocity * dt
            angle = np.arctan2(pred_pos[0], pred_pos[1])
            w = np.exp(-1j * 2 * np.pi * d * np.arange(num_antennas) * np.sin(angle))
            W[:, i] = w / np.linalg.norm(w)

        return W
