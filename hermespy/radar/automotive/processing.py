# -*- coding: utf-8 -*-
"""
=========================
Radar Signal Processing
=========================

Modular estimators for range, Doppler, and angle of arrival.
Each estimator is swappable — implement the base class to add new techniques.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Sequence

import numpy as np
from scipy.constants import speed_of_light

from .calibration import CalibrationModel, IdealCalibration


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single radar detection in measurement space."""

    range: float
    """Estimated range in meters."""

    velocity: float
    """Estimated radial velocity in m/s."""

    azimuth: float
    """Estimated azimuth angle in radians."""

    power: float
    """Detection power (linear)."""

    elevation: float = 0.0
    """Estimated elevation angle in radians (if available)."""


@dataclass
class DetectionList:
    """Container for multiple detections from a single frame."""

    detections: List[Detection] = field(default_factory=list)
    timestamp: float = 0.0

    def __len__(self) -> int:
        return len(self.detections)

    def __iter__(self):
        return iter(self.detections)

    def to_array(self) -> np.ndarray:
        """Convert to Nx4 array [range, velocity, azimuth, power]."""
        if len(self.detections) == 0:
            return np.empty((0, 4))
        return np.array(
            [[d.range, d.velocity, d.azimuth, d.power] for d in self.detections]
        )


# ---------------------------------------------------------------------------
# Range-Doppler estimators
# ---------------------------------------------------------------------------

class RangeDopplerEstimator(ABC):
    """Abstract base class for range-Doppler estimation from a RadarCube.

    Subclass this to implement alternative peak-finding or super-resolution
    techniques on the range-Doppler map.
    """

    @abstractmethod
    def estimate(
        self,
        rd_map: np.ndarray,
        range_bins: np.ndarray,
        doppler_bins: np.ndarray,
        carrier_frequency: float,
    ) -> List[Detection]:
        """Extract detections from a range-Doppler map.

        Args:
            rd_map: 2D array (N_doppler x N_range), power values.
            range_bins: 1D array of range bin centers in meters.
            doppler_bins: 1D array of Doppler bin centers in Hz.
            carrier_frequency: Carrier frequency in Hz.

        Returns:
            List of Detection objects (azimuth will be 0 — set later by angle estimator).
        """
        ...


class PeakRangeDopplerEstimator(RangeDopplerEstimator):
    """Simple peak detection on the range-Doppler map.

    Finds local maxima above a power threshold using morphological filtering.

    Args:
        threshold_db: Detection threshold in dB relative to the map maximum.
        guard_cells: Number of guard cells around peak for local maximum test.
    """

    def __init__(self, threshold_db: float = -20.0, guard_cells: int = 2) -> None:
        self.__threshold_db = threshold_db
        self.__guard_cells = guard_cells

    @property
    def threshold_db(self) -> float:
        return self.__threshold_db

    @threshold_db.setter
    def threshold_db(self, value: float) -> None:
        self.__threshold_db = value

    def estimate(
        self,
        rd_map: np.ndarray,
        range_bins: np.ndarray,
        doppler_bins: np.ndarray,
        carrier_frequency: float,
    ) -> List[Detection]:
        from scipy.ndimage import maximum_filter

        power = np.abs(rd_map)
        if power.max() == 0:
            return []

        power_db = 10.0 * np.log10(power / power.max() + 1e-30)

        # Local maximum filter
        size = 2 * self.__guard_cells + 1
        local_max = maximum_filter(power, size=size)
        peaks = (power == local_max) & (power_db >= self.__threshold_db)

        detections = []
        indices = np.argwhere(peaks)
        wavelength = speed_of_light / carrier_frequency if carrier_frequency > 0 else 1.0

        for doppler_idx, range_idx in indices:
            r = range_bins[range_idx] if range_idx < len(range_bins) else 0.0
            fd = doppler_bins[doppler_idx] if doppler_idx < len(doppler_bins) else 0.0
            v = fd * wavelength / 2.0  # radial velocity from Doppler
            p = float(power[doppler_idx, range_idx])
            detections.append(Detection(range=r, velocity=v, azimuth=0.0, power=p))

        return detections


class CFARRangeDopplerEstimator(RangeDopplerEstimator):
    """CFAR-based detection on the range-Doppler map.

    Implements a 2D Cell-Averaging CFAR detector.

    Args:
        num_guard: Number of guard cells on each side.
        num_training: Number of training cells on each side.
        pfa: Desired probability of false alarm.
    """

    def __init__(
        self, num_guard: int = 2, num_training: int = 4, pfa: float = 1e-4
    ) -> None:
        self.__num_guard = num_guard
        self.__num_training = num_training
        self.__pfa = pfa

    @property
    def pfa(self) -> float:
        return self.__pfa

    @pfa.setter
    def pfa(self, value: float) -> None:
        if not (0 < value < 1):
            raise ValueError("pfa must be in (0, 1).")
        self.__pfa = value

    def estimate(
        self,
        rd_map: np.ndarray,
        range_bins: np.ndarray,
        doppler_bins: np.ndarray,
        carrier_frequency: float,
    ) -> List[Detection]:
        from scipy.signal import convolve2d

        power = np.abs(rd_map) ** 2
        n_doppler, n_range = power.shape

        # Build 2D CFAR kernel
        g = self.__num_guard
        t = self.__num_training
        kernel_size = 2 * (g + t) + 1
        kernel = np.ones((kernel_size, kernel_size))
        # Zero out guard region and CUT
        center = g + t
        kernel[center - g : center + g + 1, center - g : center + g + 1] = 0
        num_training_cells = np.sum(kernel)
        kernel /= num_training_cells

        # Estimate noise floor
        noise_estimate = convolve2d(power, kernel, mode="same", boundary="wrap")

        # CFAR threshold scaling factor (exponential assumption)
        alpha = num_training_cells * (self.__pfa ** (-1.0 / num_training_cells) - 1)
        threshold = alpha * noise_estimate

        detections_mask = power > threshold
        wavelength = speed_of_light / carrier_frequency if carrier_frequency > 0 else 1.0

        detections = []
        for doppler_idx, range_idx in np.argwhere(detections_mask):
            r = range_bins[range_idx] if range_idx < len(range_bins) else 0.0
            fd = doppler_bins[doppler_idx] if doppler_idx < len(doppler_bins) else 0.0
            v = fd * wavelength / 2.0
            p = float(power[doppler_idx, range_idx])
            detections.append(Detection(range=r, velocity=v, azimuth=0.0, power=p))

        return detections


# ---------------------------------------------------------------------------
# Angle of arrival estimators
# ---------------------------------------------------------------------------

class AngleEstimator(ABC):
    """Abstract base class for angle-of-arrival estimation.

    Operates on the antenna-domain signal for each detected (range, Doppler) cell.
    Subclass this to plug in different DoA techniques (beamforming, MUSIC, ESPRIT, etc.).
    """

    @abstractmethod
    def estimate_angles(
        self,
        antenna_signal: np.ndarray,
        carrier_frequency: float,
        element_spacing: float,
        calibration: CalibrationModel | None = None,
    ) -> List[tuple[float, float]]:
        """Estimate angles of arrival from antenna-domain data.

        Args:
            antenna_signal: Complex signal vector, shape (N_antennas,) or (N_antennas, N_snapshots).
            carrier_frequency: Carrier frequency in Hz.
            element_spacing: Inter-element spacing in meters.
            calibration: Optional calibration model to apply before estimation.

        Returns:
            List of (azimuth, power) tuples. Azimuth in radians.
        """
        ...


class BeamformingAngleEstimator(AngleEstimator):
    """Conventional (Bartlett) beamforming angle estimator.

    Scans a grid of angles and picks the peaks of the beamformed power spectrum.

    Args:
        num_beams: Number of beams in the scan grid (angular resolution).
        scan_range: Tuple (min_angle, max_angle) in radians.
    """

    def __init__(
        self,
        num_beams: int = 181,
        scan_range: tuple[float, float] = (-np.pi / 2, np.pi / 2),
    ) -> None:
        self.__num_beams = num_beams
        self.__scan_range = scan_range

    @property
    def num_beams(self) -> int:
        return self.__num_beams

    @property
    def scan_angles(self) -> np.ndarray:
        """Scan grid angles in radians."""
        return np.linspace(self.__scan_range[0], self.__scan_range[1], self.__num_beams)

    def estimate_angles(
        self,
        antenna_signal: np.ndarray,
        carrier_frequency: float,
        element_spacing: float,
        calibration: CalibrationModel | None = None,
    ) -> List[tuple[float, float]]:
        cal = calibration or IdealCalibration()

        # Ensure 2D
        if antenna_signal.ndim == 1:
            x = antenna_signal[:, np.newaxis]
        else:
            x = antenna_signal

        x = cal.calibrate(x)
        n_ant = x.shape[0]
        wavelength = speed_of_light / carrier_frequency

        # Spatial covariance matrix
        R = (x @ x.conj().T) / x.shape[1]

        # Scan
        angles = self.scan_angles
        d = element_spacing / wavelength
        spectrum = np.zeros(len(angles))

        for i, theta in enumerate(angles):
            a = np.exp(-1j * 2 * np.pi * d * np.arange(n_ant) * np.sin(theta))
            spectrum[i] = np.real(a.conj() @ R @ a)

        # Peak detection
        from scipy.signal import find_peaks

        peaks_idx, properties = find_peaks(spectrum, height=0.1 * spectrum.max())
        results = []
        for idx in peaks_idx:
            results.append((angles[idx], float(spectrum[idx])))

        if len(results) == 0 and len(spectrum) > 0:
            # Fallback: return global max
            idx = int(np.argmax(spectrum))
            results.append((angles[idx], float(spectrum[idx])))

        return results


class MUSICAngleEstimator(AngleEstimator):
    """MUSIC (MUltiple SIgnal Classification) angle estimator.

    Subspace-based method offering higher angular resolution than conventional
    beamforming at the cost of requiring an estimate of the number of sources.

    Args:
        num_sources: Expected number of signal sources.
        num_beams: Number of angles in the scan grid.
        scan_range: Tuple (min_angle, max_angle) in radians.
    """

    def __init__(
        self,
        num_sources: int = 1,
        num_beams: int = 361,
        scan_range: tuple[float, float] = (-np.pi / 2, np.pi / 2),
    ) -> None:
        self.__num_sources = num_sources
        self.__num_beams = num_beams
        self.__scan_range = scan_range

    @property
    def num_sources(self) -> int:
        return self.__num_sources

    @num_sources.setter
    def num_sources(self, value: int) -> None:
        if value < 1:
            raise ValueError("Number of sources must be >= 1.")
        self.__num_sources = value

    def estimate_angles(
        self,
        antenna_signal: np.ndarray,
        carrier_frequency: float,
        element_spacing: float,
        calibration: CalibrationModel | None = None,
    ) -> List[tuple[float, float]]:
        cal = calibration or IdealCalibration()

        if antenna_signal.ndim == 1:
            x = antenna_signal[:, np.newaxis]
        else:
            x = antenna_signal

        x = cal.calibrate(x)
        n_ant = x.shape[0]
        wavelength = speed_of_light / carrier_frequency

        # Covariance matrix
        R = (x @ x.conj().T) / x.shape[1]

        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        # Sort descending
        idx = np.argsort(eigenvalues)[::-1]
        eigenvectors = eigenvectors[:, idx]

        # Noise subspace
        En = eigenvectors[:, self.__num_sources :]

        # MUSIC spectrum
        angles = np.linspace(self.__scan_range[0], self.__scan_range[1], self.__num_beams)
        d = element_spacing / wavelength
        spectrum = np.zeros(len(angles))

        for i, theta in enumerate(angles):
            a = np.exp(-1j * 2 * np.pi * d * np.arange(n_ant) * np.sin(theta))
            denom = a.conj() @ En @ En.conj().T @ a
            spectrum[i] = 1.0 / (np.abs(denom) + 1e-30)

        # Peak detection
        from scipy.signal import find_peaks

        peaks_idx, _ = find_peaks(spectrum, height=0.1 * spectrum.max())

        # Return top num_sources peaks
        if len(peaks_idx) > 0:
            peak_powers = spectrum[peaks_idx]
            top_idx = peaks_idx[np.argsort(peak_powers)[::-1][: self.__num_sources]]
            return [(angles[i], float(spectrum[i])) for i in top_idx]

        # Fallback
        idx = int(np.argmax(spectrum))
        return [(angles[idx], float(spectrum[idx]))]


class ESPRITAngleEstimator(AngleEstimator):
    """ESPRIT (Estimation of Signal Parameters via Rotational Invariance) estimator.

    Provides direct angle estimates without spectrum scanning, making it faster
    than MUSIC for known number of sources.

    Args:
        num_sources: Expected number of signal sources.
    """

    def __init__(self, num_sources: int = 1) -> None:
        self.__num_sources = num_sources

    @property
    def num_sources(self) -> int:
        return self.__num_sources

    @num_sources.setter
    def num_sources(self, value: int) -> None:
        if value < 1:
            raise ValueError("Number of sources must be >= 1.")
        self.__num_sources = value

    def estimate_angles(
        self,
        antenna_signal: np.ndarray,
        carrier_frequency: float,
        element_spacing: float,
        calibration: CalibrationModel | None = None,
    ) -> List[tuple[float, float]]:
        cal = calibration or IdealCalibration()

        if antenna_signal.ndim == 1:
            x = antenna_signal[:, np.newaxis]
        else:
            x = antenna_signal

        x = cal.calibrate(x)
        n_ant = x.shape[0]
        wavelength = speed_of_light / carrier_frequency

        if n_ant < 2:
            return [(0.0, float(np.abs(x).max()))]

        # Covariance matrix
        R = (x @ x.conj().T) / x.shape[1]

        # Eigenvalue decomposition
        eigenvalues, eigenvectors = np.linalg.eigh(R)
        idx = np.argsort(eigenvalues)[::-1]
        Es = eigenvectors[:, idx[: self.__num_sources]]

        # Sub-arrays
        E1 = Es[:-1, :]
        E2 = Es[1:, :]

        # Rotation matrix
        Phi = np.linalg.pinv(E1) @ E2

        # Eigenvalues of rotation matrix give the phase shifts
        eig_vals = np.linalg.eigvals(Phi)
        d = element_spacing / wavelength

        results = []
        for ev in eig_vals:
            angle = np.arcsin(np.angle(ev) / (2 * np.pi * d))
            if np.isnan(angle):
                angle = 0.0
            results.append((float(np.clip(angle, -np.pi / 2, np.pi / 2)), 1.0))

        return results


# ---------------------------------------------------------------------------
# Combined radar processor
# ---------------------------------------------------------------------------

class RadarSignalProcessor:
    """Combines range-Doppler and angle estimation into a single pipeline.

    This is the main processing class that takes a RadarCube (or raw data)
    and produces a list of detections with range, velocity, and angle.

    Args:
        range_doppler_estimator: Strategy for range-Doppler detection.
        angle_estimator: Strategy for angle-of-arrival estimation.
        calibration: Calibration model for the antenna array.
    """

    def __init__(
        self,
        range_doppler_estimator: RangeDopplerEstimator | None = None,
        angle_estimator: AngleEstimator | None = None,
        calibration: CalibrationModel | None = None,
    ) -> None:
        self.__rd_estimator = range_doppler_estimator or PeakRangeDopplerEstimator()
        self.__angle_estimator = angle_estimator or BeamformingAngleEstimator()
        self.__calibration = calibration or IdealCalibration()

    @property
    def range_doppler_estimator(self) -> RangeDopplerEstimator:
        return self.__rd_estimator

    @range_doppler_estimator.setter
    def range_doppler_estimator(self, value: RangeDopplerEstimator) -> None:
        self.__rd_estimator = value

    @property
    def angle_estimator(self) -> AngleEstimator:
        return self.__angle_estimator

    @angle_estimator.setter
    def angle_estimator(self, value: AngleEstimator) -> None:
        self.__angle_estimator = value

    @property
    def calibration(self) -> CalibrationModel:
        return self.__calibration

    @calibration.setter
    def calibration(self, value: CalibrationModel) -> None:
        self.__calibration = value

    def process_cube(
        self,
        cube_data: np.ndarray,
        range_bins: np.ndarray,
        doppler_bins: np.ndarray,
        carrier_frequency: float,
        element_spacing: float = 0.0,
        timestamp: float = 0.0,
    ) -> DetectionList:
        """Process a full radar cube to extract detections.

        Args:
            cube_data: 3D array (N_angle x N_doppler x N_range) from RadarCube.
            range_bins: Range bin centers in meters.
            doppler_bins: Doppler bin centers in Hz.
            carrier_frequency: Carrier frequency in Hz.
            element_spacing: Antenna element spacing in meters.
            timestamp: Current simulation time.

        Returns:
            DetectionList with all extracted detections.
        """
        # Step 1: Range-Doppler detection on the summed angle dimension
        rd_map = np.sum(np.abs(cube_data), axis=0)
        rd_detections = self.__rd_estimator.estimate(
            rd_map, range_bins, doppler_bins, carrier_frequency
        )

        # Step 2: For each (range, doppler) detection, estimate angle
        # using the antenna-domain signal at that cell
        if element_spacing > 0 and cube_data.shape[0] > 1:
            final_detections = []
            for det in rd_detections:
                # Find closest bin indices
                r_idx = int(np.argmin(np.abs(range_bins - det.range)))
                d_idx = int(np.argmin(np.abs(doppler_bins - det.velocity)))

                # Antenna signal at this (range, doppler) cell
                antenna_sig = cube_data[:, d_idx, r_idx]

                angles = self.__angle_estimator.estimate_angles(
                    antenna_sig, carrier_frequency, element_spacing, self.__calibration
                )

                for azimuth, angle_power in angles:
                    final_detections.append(
                        Detection(
                            range=det.range,
                            velocity=det.velocity,
                            azimuth=azimuth,
                            power=det.power * angle_power,
                        )
                    )
        else:
            final_detections = rd_detections

        return DetectionList(detections=final_detections, timestamp=timestamp)
