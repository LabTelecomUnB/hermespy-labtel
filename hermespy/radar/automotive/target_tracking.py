# -*- coding: utf-8 -*-
"""
================
Target Tracking
================

Modular target tracking framework with pluggable filters and association methods.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .processing import Detection, DetectionList


# ---------------------------------------------------------------------------
# Track data structures
# ---------------------------------------------------------------------------

@dataclass
class TrackState:
    """State of a single tracked target."""

    id: int
    """Unique track identifier."""

    state: np.ndarray
    """State vector [x, y, vx, vy]."""

    covariance: np.ndarray
    """State covariance matrix (4x4)."""

    age: int = 0
    """Number of frames since track creation."""

    hits: int = 0
    """Number of frames with successful measurement association."""

    misses: int = 0
    """Consecutive frames without association."""

    confirmed: bool = False
    """Whether this track has been confirmed (enough hits)."""

    @property
    def position(self) -> np.ndarray:
        """Position [x, y] in meters."""
        return self.state[:2]

    @property
    def velocity(self) -> np.ndarray:
        """Velocity [vx, vy] in m/s."""
        return self.state[2:4]

    @property
    def speed(self) -> float:
        """Scalar speed in m/s."""
        return float(np.linalg.norm(self.velocity))

    @property
    def heading(self) -> float:
        """Heading angle in radians."""
        return float(np.arctan2(self.velocity[1], self.velocity[0]))


# ---------------------------------------------------------------------------
# Track filter interface
# ---------------------------------------------------------------------------

class TrackFilter(ABC):
    """Abstract interface for track state estimation filters.

    Subclass this to implement EKF, UKF, particle filters, etc.
    """

    @abstractmethod
    def predict(self, track: TrackState, dt: float) -> TrackState:
        """Predict the track state forward by dt seconds.

        Args:
            track: Current track state.
            dt: Time step in seconds.

        Returns:
            Predicted track state (modified in place and returned).
        """
        ...

    @abstractmethod
    def update(self, track: TrackState, measurement: np.ndarray) -> TrackState:
        """Update the track state with a new measurement.

        Args:
            track: Predicted track state.
            measurement: Measurement vector [range, azimuth, range_rate].

        Returns:
            Updated track state.
        """
        ...

    @abstractmethod
    def measurement_residual(self, track: TrackState, measurement: np.ndarray) -> float:
        """Compute the Mahalanobis distance between predicted and actual measurement.

        Used for data association (gating).

        Args:
            track: Predicted track state.
            measurement: Measurement vector [range, azimuth, range_rate].

        Returns:
            Mahalanobis distance (scalar).
        """
        ...


class EKFTrackFilter(TrackFilter):
    """Extended Kalman Filter for radar target tracking.

    State: [x, y, vx, vy]  (2D Cartesian)
    Measurement: [range, azimuth, range_rate]

    Args:
        process_noise_std: Standard deviation of the process noise acceleration (m/s^2).
        range_noise_std: Standard deviation of range measurement noise (m).
        azimuth_noise_std: Standard deviation of azimuth measurement noise (rad).
        range_rate_noise_std: Standard deviation of range-rate measurement noise (m/s).
    """

    def __init__(
        self,
        process_noise_std: float = 1.0,
        range_noise_std: float = 0.5,
        azimuth_noise_std: float = 0.05,
        range_rate_noise_std: float = 0.3,
    ) -> None:
        self.__q_std = process_noise_std
        self.__R = np.diag([
            range_noise_std ** 2,
            azimuth_noise_std ** 2,
            range_rate_noise_std ** 2,
        ])

    @property
    def measurement_noise(self) -> np.ndarray:
        """Measurement noise covariance matrix R (3x3)."""
        return self.__R.copy()

    @measurement_noise.setter
    def measurement_noise(self, value: np.ndarray) -> None:
        self.__R = value.copy()

    def _state_transition(self, dt: float) -> np.ndarray:
        """Constant velocity state transition matrix F."""
        return np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])

    def _process_noise(self, dt: float) -> np.ndarray:
        """Process noise covariance Q (constant velocity model)."""
        q = self.__q_std ** 2
        dt2 = dt ** 2
        dt3 = dt ** 3
        dt4 = dt ** 4
        return q * np.array([
            [dt4 / 4, 0, dt3 / 2, 0],
            [0, dt4 / 4, 0, dt3 / 2],
            [dt3 / 2, 0, dt2, 0],
            [0, dt3 / 2, 0, dt2],
        ])

    def _measurement_function(self, state: np.ndarray) -> np.ndarray:
        """Nonlinear measurement function h(x): state -> [range, azimuth, range_rate]."""
        x, y, vx, vy = state
        r = np.sqrt(x ** 2 + y ** 2)
        theta = np.arctan2(x, y)  # azimuth (0 = forward/y-axis)
        if r > 1e-6:
            r_dot = (x * vx + y * vy) / r
        else:
            r_dot = 0.0
        return np.array([r, theta, r_dot])

    def _measurement_jacobian(self, state: np.ndarray) -> np.ndarray:
        """Jacobian H = dh/dx of the measurement function."""
        x, y, vx, vy = state
        r = np.sqrt(x ** 2 + y ** 2)
        r2 = r ** 2

        if r < 1e-6:
            return np.zeros((3, 4))

        H = np.array([
            [x / r, y / r, 0, 0],
            [y / r2, -x / r2, 0, 0],
            [(vx * r2 - x * (x * vx + y * vy)) / r ** 3,
             (vy * r2 - y * (x * vx + y * vy)) / r ** 3,
             x / r, y / r],
        ])
        return H

    def predict(self, track: TrackState, dt: float) -> TrackState:
        F = self._state_transition(dt)
        Q = self._process_noise(dt)
        track.state = F @ track.state
        track.covariance = F @ track.covariance @ F.T + Q
        return track

    def update(self, track: TrackState, measurement: np.ndarray) -> TrackState:
        z_pred = self._measurement_function(track.state)
        H = self._measurement_jacobian(track.state)

        # Innovation
        y = measurement - z_pred
        # Normalize azimuth to [-pi, pi]
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi

        S = H @ track.covariance @ H.T + self.__R
        K = track.covariance @ H.T @ np.linalg.inv(S)

        track.state = track.state + K @ y
        I4 = np.eye(4)
        track.covariance = (I4 - K @ H) @ track.covariance @ (I4 - K @ H).T + K @ self.__R @ K.T

        return track

    def measurement_residual(self, track: TrackState, measurement: np.ndarray) -> float:
        z_pred = self._measurement_function(track.state)
        y = measurement - z_pred
        y[1] = (y[1] + np.pi) % (2 * np.pi) - np.pi

        H = self._measurement_jacobian(track.state)
        S = H @ track.covariance @ H.T + self.__R

        # Mahalanobis distance
        return float(y @ np.linalg.inv(S) @ y)


class UKFTrackFilter(TrackFilter):
    """Unscented Kalman Filter placeholder.

    TODO: Implement sigma-point transform for better nonlinear handling.
    Uses the same state/measurement model as EKF.
    """

    def __init__(self, **kwargs) -> None:
        self._ekf = EKFTrackFilter(**kwargs)

    def predict(self, track: TrackState, dt: float) -> TrackState:
        return self._ekf.predict(track, dt)

    def update(self, track: TrackState, measurement: np.ndarray) -> TrackState:
        return self._ekf.update(track, measurement)

    def measurement_residual(self, track: TrackState, measurement: np.ndarray) -> float:
        return self._ekf.measurement_residual(track, measurement)


# ---------------------------------------------------------------------------
# Data association
# ---------------------------------------------------------------------------

class DataAssociator(ABC):
    """Abstract base for measurement-to-track association."""

    @abstractmethod
    def associate(
        self,
        tracks: List[TrackState],
        measurements: np.ndarray,
        track_filter: TrackFilter,
    ) -> tuple[dict[int, int], List[int], List[int]]:
        """Associate measurements to tracks.

        Args:
            tracks: List of predicted track states.
            measurements: Nx3 array of measurements [range, azimuth, range_rate].
            track_filter: Filter used to compute residuals.

        Returns:
            Tuple of:
                - associations: dict mapping track index -> measurement index
                - unassociated_tracks: list of track indices without a measurement
                - unassociated_measurements: list of measurement indices without a track
        """
        ...


class NearestNeighborAssociator(DataAssociator):
    """Greedy nearest-neighbor data association.

    Args:
        gate_threshold: Maximum Mahalanobis distance for a valid association.
    """

    def __init__(self, gate_threshold: float = 9.21) -> None:
        # 9.21 corresponds to chi2(3) at 99% confidence
        self.__gate_threshold = gate_threshold

    @property
    def gate_threshold(self) -> float:
        return self.__gate_threshold

    @gate_threshold.setter
    def gate_threshold(self, value: float) -> None:
        self.__gate_threshold = value

    def associate(
        self,
        tracks: List[TrackState],
        measurements: np.ndarray,
        track_filter: TrackFilter,
    ) -> tuple[dict[int, int], List[int], List[int]]:
        n_tracks = len(tracks)
        n_meas = measurements.shape[0] if measurements.ndim == 2 else 0

        if n_tracks == 0 or n_meas == 0:
            return {}, list(range(n_tracks)), list(range(n_meas))

        # Cost matrix (Mahalanobis distances)
        cost = np.full((n_tracks, n_meas), np.inf)
        for i, track in enumerate(tracks):
            for j in range(n_meas):
                d = track_filter.measurement_residual(track, measurements[j])
                if d < self.__gate_threshold:
                    cost[i, j] = d

        associations = {}
        used_tracks = set()
        used_meas = set()

        # Greedy: pick smallest cost iteratively
        while True:
            valid = cost < np.inf
            if not np.any(valid):
                break
            idx = np.unravel_index(np.argmin(cost), cost.shape)
            t_idx, m_idx = int(idx[0]), int(idx[1])
            associations[t_idx] = m_idx
            used_tracks.add(t_idx)
            used_meas.add(m_idx)
            cost[t_idx, :] = np.inf
            cost[:, m_idx] = np.inf

        unassoc_tracks = [i for i in range(n_tracks) if i not in used_tracks]
        unassoc_meas = [j for j in range(n_meas) if j not in used_meas]

        return associations, unassoc_tracks, unassoc_meas


class HungarianAssociator(DataAssociator):
    """Optimal assignment using the Hungarian (Munkres) algorithm.

    Args:
        gate_threshold: Maximum Mahalanobis distance for valid association.
    """

    def __init__(self, gate_threshold: float = 9.21) -> None:
        self.__gate_threshold = gate_threshold

    def associate(
        self,
        tracks: List[TrackState],
        measurements: np.ndarray,
        track_filter: TrackFilter,
    ) -> tuple[dict[int, int], List[int], List[int]]:
        from scipy.optimize import linear_sum_assignment

        n_tracks = len(tracks)
        n_meas = measurements.shape[0] if measurements.ndim == 2 else 0

        if n_tracks == 0 or n_meas == 0:
            return {}, list(range(n_tracks)), list(range(n_meas))

        # Cost matrix
        big_cost = 1e6
        cost = np.full((n_tracks, n_meas), big_cost)
        for i, track in enumerate(tracks):
            for j in range(n_meas):
                d = track_filter.measurement_residual(track, measurements[j])
                if d < self.__gate_threshold:
                    cost[i, j] = d

        row_ind, col_ind = linear_sum_assignment(cost)

        associations = {}
        used_tracks = set()
        used_meas = set()

        for r, c in zip(row_ind, col_ind):
            if cost[r, c] < big_cost:
                associations[int(r)] = int(c)
                used_tracks.add(int(r))
                used_meas.add(int(c))

        unassoc_tracks = [i for i in range(n_tracks) if i not in used_tracks]
        unassoc_meas = [j for j in range(n_meas) if j not in used_meas]

        return associations, unassoc_tracks, unassoc_meas


# ---------------------------------------------------------------------------
# Track manager
# ---------------------------------------------------------------------------

class TrackManager:
    """Manages the lifecycle of radar tracks.

    Handles track creation, confirmation, deletion, and the predict-associate-update cycle.

    Args:
        track_filter: Filter to use for state estimation.
        associator: Data association strategy.
        confirm_hits: Number of hits needed to confirm a track.
        delete_misses: Number of consecutive misses before deleting a track.
        initial_covariance: Initial state covariance for new tracks.
    """

    def __init__(
        self,
        track_filter: TrackFilter | None = None,
        associator: DataAssociator | None = None,
        confirm_hits: int = 3,
        delete_misses: int = 5,
        initial_covariance: np.ndarray | None = None,
    ) -> None:
        self.__filter = track_filter or EKFTrackFilter()
        self.__associator = associator or NearestNeighborAssociator()
        self.__confirm_hits = confirm_hits
        self.__delete_misses = delete_misses
        self.__initial_P = initial_covariance if initial_covariance is not None else np.diag(
            [10.0, 10.0, 5.0, 5.0]
        )
        self.__tracks: List[TrackState] = []
        self.__next_id: int = 0

    @property
    def track_filter(self) -> TrackFilter:
        return self.__filter

    @track_filter.setter
    def track_filter(self, value: TrackFilter) -> None:
        self.__filter = value

    @property
    def associator(self) -> DataAssociator:
        return self.__associator

    @associator.setter
    def associator(self, value: DataAssociator) -> None:
        self.__associator = value

    @property
    def tracks(self) -> List[TrackState]:
        """Current list of active tracks."""
        return list(self.__tracks)

    @property
    def confirmed_tracks(self) -> List[TrackState]:
        """Only confirmed tracks."""
        return [t for t in self.__tracks if t.confirmed]

    def reset(self) -> None:
        """Clear all tracks."""
        self.__tracks.clear()
        self.__next_id = 0

    def _detection_to_measurement(self, det: Detection) -> np.ndarray:
        """Convert a Detection to a measurement vector [range, azimuth, range_rate]."""
        return np.array([det.range, det.azimuth, det.velocity])

    def _measurement_to_state(self, measurement: np.ndarray) -> np.ndarray:
        """Initialize a state vector from a measurement [range, azimuth, range_rate]."""
        r, theta, r_dot = measurement
        x = r * np.sin(theta)
        y = r * np.cos(theta)
        vx = r_dot * np.sin(theta)
        vy = r_dot * np.cos(theta)
        return np.array([x, y, vx, vy])

    def step(self, detections: DetectionList, dt: float) -> List[TrackState]:
        """Run one cycle of predict → associate → update → manage.

        Args:
            detections: Detections from the current frame.
            dt: Time step since last frame in seconds.

        Returns:
            List of all active tracks after this step.
        """
        # 1. Predict all tracks
        for track in self.__tracks:
            self.__filter.predict(track, dt)

        # 2. Build measurement array
        measurements = np.array(
            [self._detection_to_measurement(d) for d in detections]
        ) if len(detections) > 0 else np.empty((0, 3))

        # 3. Associate
        associations, unassoc_tracks, unassoc_meas = self.__associator.associate(
            self.__tracks, measurements, self.__filter
        )

        # 4. Update associated tracks
        for t_idx, m_idx in associations.items():
            track = self.__tracks[t_idx]
            self.__filter.update(track, measurements[m_idx])
            track.hits += 1
            track.misses = 0
            track.age += 1
            if track.hits >= self.__confirm_hits:
                track.confirmed = True

        # 5. Increment miss count for unassociated tracks
        for t_idx in unassoc_tracks:
            self.__tracks[t_idx].misses += 1
            self.__tracks[t_idx].age += 1

        # 6. Create new tracks from unassociated measurements
        for m_idx in unassoc_meas:
            state = self._measurement_to_state(measurements[m_idx])
            new_track = TrackState(
                id=self.__next_id,
                state=state,
                covariance=self.__initial_P.copy(),
                age=1,
                hits=1,
                misses=0,
            )
            self.__tracks.append(new_track)
            self.__next_id += 1

        # 7. Delete stale tracks
        self.__tracks = [
            t for t in self.__tracks if t.misses < self.__delete_misses
        ]

        return self.tracks
