# -*- coding: utf-8 -*-
"""
=========================
Automotive Radar Scenario
=========================

High-level wrapper around HermesPy's simulation framework to set up
automotive radar scenarios with ego vehicle, targets, and processing pipeline.

All sub-modules (processing, tracking, beam tracking, calibration) are optional —
the scenario works with any subset of them enabled.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.constants import speed_of_light

from hermespy.simulation import Simulation, SimulatedDevice, SimulatedUniformArray, SimulatedIdealAntenna
from hermespy.simulation.animation import StaticTrajectory
from hermespy.core import Transformation
from hermespy.channel.radar.multi import (
    MultiTargetRadarChannel,
    VirtualRadarTarget,
    FixedCrossSection,
)
from hermespy.radar import Radar, FMCW, RadarReception
from hermespy.beamforming import ConventionalBeamformer

from .calibration import CalibrationModel, IdealCalibration
from .processing import (
    RadarSignalProcessor,
    DetectionList,
)
from .target_tracking import TrackManager, TrackState
from .beam_tracking import BeamTracker
from .architecture import RadarArchitecture, ULAArchitecture
from .mimo import MIMOScheme, SISO, VirtualArrayFormer, get_default_former


# ---------------------------------------------------------------------------
# Target descriptor
# ---------------------------------------------------------------------------

@dataclass
class TargetDescriptor:
    """Describes a target to be added to the scenario.

    Args:
        position: Initial position [x, y, z] in meters.
        velocity: Velocity [vx, vy, vz] in m/s. Default is stationary.
        rcs: Radar cross section in m^2. Default is 10.
        label: Optional human-readable label.
    """

    position: np.ndarray
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rcs: float = 10.0
    label: str = ""


# ---------------------------------------------------------------------------
# Scenario result per step
# ---------------------------------------------------------------------------

@dataclass
class FrameResult:
    """Result from a single simulation frame/step."""

    timestamp: float
    """Current simulation time in seconds."""

    reception: Optional[RadarReception] = None
    """Raw HermesPy radar reception (contains cube and cloud)."""

    detections: Optional[DetectionList] = None
    """Processed detections (range, velocity, angle)."""

    tracks: Optional[List[TrackState]] = None
    """Active tracks after tracking update."""

    steering_weights: Optional[np.ndarray] = None
    """Beamformer weights for the next frame."""

    ground_truth_positions: Optional[np.ndarray] = None
    """True target positions at this timestamp, shape (N_targets, 3)."""

    ground_truth_velocities: Optional[np.ndarray] = None
    """True target velocities at this timestamp, shape (N_targets, 3)."""


# ---------------------------------------------------------------------------
# Main scenario class
# ---------------------------------------------------------------------------

class AutomotiveRadarScenario:
    """High-level automotive radar simulation scenario.

    Wraps HermesPy's Simulation, Device, FMCW, and Channel into a convenient
    interface for automotive radar applications.

    All sub-modules are optional:
    - **processor**: If None, no detection extraction is performed (raw cube only).
    - **tracker**: If None, no target tracking is performed.
    - **beam_tracker**: If None, no beam steering adaptation.
    - **calibration**: If None, ideal (identity) calibration is assumed.

    Args:
        carrier_frequency: RF carrier frequency in Hz (default 77 GHz).
        bandwidth: Signal bandwidth in Hz (default 1 GHz).
        num_chirps: Number of chirps per FMCW frame.
        chirp_duration: Duration of each chirp in seconds.
        pulse_rep_interval: Pulse repetition interval in seconds.
        num_antennas: Number of antenna elements (ULA).
        ego_position: Position of the ego vehicle [x, y, z] in meters.
        ego_velocity: Velocity of the ego vehicle [vx, vy, vz] in m/s.
        oversampling_factor: ADC oversampling factor.
        processor: Optional radar signal processor.
        tracker: Optional track manager.
        beam_tracker: Optional beam tracker.
        calibration: Optional calibration model.
        seed: Random seed for reproducibility.
    """

    def __init__(
        self,
        carrier_frequency: float = 77e9,
        bandwidth: float = 1e9,
        num_chirps: int = 64,
        chirp_duration: float = 40e-6,
        pulse_rep_interval: float = 50e-6,
        num_antennas: int = 8,
        ego_position: np.ndarray | None = None,
        ego_velocity: np.ndarray | None = None,
        oversampling_factor: int = 2,
        processor: RadarSignalProcessor | None = None,
        tracker: TrackManager | None = None,
        beam_tracker: BeamTracker | None = None,
        calibration: CalibrationModel | None = None,
        architecture: RadarArchitecture | None = None,
        mimo_scheme: MIMOScheme | None = None,
        virtual_array_former: VirtualArrayFormer | None = None,
        seed: int = 42,
    ) -> None:
        self.__carrier_frequency = carrier_frequency
        self.__bandwidth = bandwidth
        self.__num_antennas = num_antennas
        self.__oversampling_factor = oversampling_factor

        # Optional modules — can be None
        self.__processor = processor
        self.__tracker = tracker
        self.__beam_tracker = beam_tracker
        self.__calibration = calibration or IdealCalibration()

        # Architecture and MIMO (optional)
        self.__architecture = architecture
        self.__mimo_scheme = mimo_scheme or SISO()
        self.__virtual_former = virtual_array_former

        # Target descriptors (added before build)
        self.__target_descriptors: List[TargetDescriptor] = []

        # Ego vehicle state
        self.__ego_position = ego_position if ego_position is not None else np.zeros(3)
        self.__ego_velocity = ego_velocity if ego_velocity is not None else np.zeros(3)

        # FMCW parameters
        self.__num_chirps = num_chirps
        self.__chirp_duration = chirp_duration
        self.__pulse_rep_interval = pulse_rep_interval

        # Built objects (populated by build())
        self.__simulation: Optional[Simulation] = None
        self.__device: Optional[SimulatedDevice] = None
        self.__radar: Optional[Radar] = None
        self.__channel: Optional[MultiTargetRadarChannel] = None
        self.__targets: List[VirtualRadarTarget] = []

        # Time tracking
        self.__current_time: float = 0.0
        self.__frame_count: int = 0
        self.__seed = seed

        # Build immediately
        self._build()

    # --- Properties ---

    @property
    def carrier_frequency(self) -> float:
        return self.__carrier_frequency

    @property
    def bandwidth(self) -> float:
        return self.__bandwidth

    @property
    def wavelength(self) -> float:
        return speed_of_light / self.__carrier_frequency

    @property
    def num_antennas(self) -> int:
        return self.__num_antennas

    @property
    def radar(self) -> Optional[Radar]:
        return self.__radar

    @property
    def device(self) -> Optional[SimulatedDevice]:
        return self.__device

    @property
    def channel(self) -> Optional[MultiTargetRadarChannel]:
        return self.__channel

    @property
    def simulation(self) -> Optional[Simulation]:
        return self.__simulation

    @property
    def current_time(self) -> float:
        return self.__current_time

    @property
    def frame_count(self) -> int:
        return self.__frame_count

    @property
    def processor(self) -> Optional[RadarSignalProcessor]:
        return self.__processor

    @processor.setter
    def processor(self, value: Optional[RadarSignalProcessor]) -> None:
        self.__processor = value

    @property
    def tracker(self) -> Optional[TrackManager]:
        return self.__tracker

    @tracker.setter
    def tracker(self, value: Optional[TrackManager]) -> None:
        self.__tracker = value

    @property
    def beam_tracker(self) -> Optional[BeamTracker]:
        return self.__beam_tracker

    @beam_tracker.setter
    def beam_tracker(self, value: Optional[BeamTracker]) -> None:
        self.__beam_tracker = value

    @property
    def calibration(self) -> CalibrationModel:
        return self.__calibration

    @calibration.setter
    def calibration(self, value: CalibrationModel) -> None:
        self.__calibration = value

    @property
    def architecture(self) -> Optional[RadarArchitecture]:
        return self.__architecture

    @architecture.setter
    def architecture(self, value: Optional[RadarArchitecture]) -> None:
        self.__architecture = value

    @property
    def mimo_scheme(self) -> MIMOScheme:
        return self.__mimo_scheme

    @mimo_scheme.setter
    def mimo_scheme(self, value: MIMOScheme) -> None:
        self.__mimo_scheme = value

    @property
    def virtual_array_former(self) -> Optional[VirtualArrayFormer]:
        return self.__virtual_former

    @virtual_array_former.setter
    def virtual_array_former(self, value: Optional[VirtualArrayFormer]) -> None:
        self.__virtual_former = value

    @property
    def element_spacing(self) -> float:
        """Antenna element spacing."""
        if self.__architecture is not None:
            return self.__architecture.virtual_element_spacing()
        return self.wavelength / 2.0

    @property
    def frame_duration(self) -> float:
        """Duration of a single radar frame in seconds."""
        return self.__num_chirps * self.__pulse_rep_interval

    # --- Target management ---

    def add_target(
        self,
        position: np.ndarray | list,
        velocity: np.ndarray | list | None = None,
        rcs: float = 10.0,
        label: str = "",
    ) -> TargetDescriptor:
        """Add a target to the scenario.

        Must be called before build(), or call rebuild() after adding targets.

        Args:
            position: Target position [x, y, z] in meters.
            velocity: Target velocity [vx, vy, vz] in m/s.
            rcs: Radar cross section in m^2.
            label: Human-readable label.

        Returns:
            The created TargetDescriptor.
        """
        pos = np.asarray(position, dtype=float)
        vel = np.asarray(velocity, dtype=float) if velocity is not None else np.zeros(3)

        if pos.shape != (3,):
            raise ValueError("Position must be a 3D vector [x, y, z].")
        if vel.shape != (3,):
            raise ValueError("Velocity must be a 3D vector [vx, vy, vz].")

        desc = TargetDescriptor(position=pos, velocity=vel, rcs=rcs, label=label)
        self.__target_descriptors.append(desc)
        return desc

    @property
    def target_descriptors(self) -> List[TargetDescriptor]:
        return list(self.__target_descriptors)

    # --- Build ---

    def _build(self) -> None:
        """Build the HermesPy simulation objects from the current configuration."""

        # Simulation
        self.__simulation = Simulation(seed=self.__seed)

        # Antenna array — from architecture or default ULA
        if self.__architecture is not None:
            antenna_array = self.__architecture.build_hermespy_array()
            self.__num_antennas = (
                self.__architecture.num_tx + self.__architecture.num_rx
            )
        else:
            antenna_array = SimulatedUniformArray(
                SimulatedIdealAntenna,
                self.wavelength / 2.0,
                [self.__num_antennas, 1, 1],
            )

        # Auto-select virtual array former if not set
        if self.__virtual_former is None:
            self.__virtual_former = get_default_former(self.__mimo_scheme)

        # Ego vehicle device
        self.__device = self.__simulation.new_device(
            carrier_frequency=self.__carrier_frequency,
            antennas=antenna_array,
        )

        # Ego trajectory
        ego_pose = Transformation.From_Translation(self.__ego_position)
        self.__device.trajectory = StaticTrajectory(ego_pose, self.__ego_velocity)

        # FMCW waveform
        fmcw = FMCW(
            num_chirps=self.__num_chirps,
            chirp_duration=self.__chirp_duration,
            pulse_rep_interval=self.__pulse_rep_interval,
        )

        # Beamformers for multi-antenna operation
        num_total_antennas = self.__device.num_transmit_antennas
        if num_total_antennas > 1:
            receive_beamformer = ConventionalBeamformer()
            transmit_beamformer = ConventionalBeamformer()
            self.__device.transmit_coding[0] = transmit_beamformer
        else:
            receive_beamformer = None

        # Radar operator
        self.__radar = Radar(
            waveform=fmcw,
            receive_beamformer=receive_beamformer,
        )
        self.__device.add_dsp(self.__radar)

        # Channel
        self.__channel = MultiTargetRadarChannel(attenuate=True)

        # Add targets
        self.__targets.clear()
        for desc in self.__target_descriptors:
            target_pose = Transformation.From_Translation(desc.position)
            trajectory = StaticTrajectory(target_pose, desc.velocity)
            target = VirtualRadarTarget(
                FixedCrossSection(desc.rcs),
                trajectory=trajectory,
            )
            self.__channel.add_target(target)
            self.__targets.append(target)

        # Set channel (monostatic: device → device)
        self.__simulation.scenario.set_channel(
            self.__device, self.__device, self.__channel
        )

    def rebuild(self) -> None:
        """Rebuild the scenario (e.g., after adding targets)."""
        self.__current_time = 0.0
        self.__frame_count = 0
        self._build()

    # --- Ground truth ---

    def _get_ground_truth(self, timestamp: float) -> tuple[np.ndarray, np.ndarray]:
        """Get true target positions and velocities at a given time."""
        positions = []
        velocities = []
        for desc in self.__target_descriptors:
            pos = desc.position + desc.velocity * timestamp
            positions.append(pos)
            velocities.append(desc.velocity)

        if len(positions) == 0:
            return np.empty((0, 3)), np.empty((0, 3))

        return np.array(positions), np.array(velocities)

    # --- Simulation step ---

    def step(self, dt: float | None = None) -> FrameResult:
        """Run one radar frame: transmit → propagate → receive → process → track.

        Only enabled modules are executed. If processor is None, detections
        are skipped. If tracker is None, tracking is skipped. Etc.

        Args:
            dt: Time step in seconds. If None, uses frame_duration.

        Returns:
            FrameResult with all available outputs.
        """
        if self.__simulation is None or self.__device is None or self.__radar is None:
            raise RuntimeError("Scenario not built. Call rebuild() first.")

        if dt is None:
            dt = self.frame_duration

        # Generate a drop
        drop = self.__simulation.scenario.drop()

        # Get radar reception from the drop
        device_reception = drop.device_receptions[0]
        reception = (
            device_reception.operator_receptions[0]
            if len(device_reception.operator_receptions) > 0
            else None
        )

        result = FrameResult(timestamp=self.__current_time)
        result.reception = reception

        # Ground truth
        gt_pos, gt_vel = self._get_ground_truth(self.__current_time)
        result.ground_truth_positions = gt_pos
        result.ground_truth_velocities = gt_vel

        # Processing (optional)
        if self.__processor is not None and reception is not None and reception.cube is not None:
            cube = reception.cube
            result.detections = self.__processor.process_cube(
                cube_data=cube.data,
                range_bins=cube.range_bins,
                doppler_bins=cube.doppler_bins,
                carrier_frequency=self.__carrier_frequency,
                element_spacing=self.element_spacing,
                timestamp=self.__current_time,
            )

        # Target tracking (optional)
        if self.__tracker is not None and result.detections is not None:
            result.tracks = self.__tracker.step(result.detections, dt)

        # Beam tracking (optional)
        if self.__beam_tracker is not None:
            tracks_for_beam = result.tracks if result.tracks is not None else []
            confirmed = [t for t in tracks_for_beam if t.confirmed]
            result.steering_weights = self.__beam_tracker.compute_steering(
                tracks=confirmed,
                num_antennas=self.__num_antennas,
                carrier_frequency=self.__carrier_frequency,
                element_spacing=self.element_spacing,
                dt=dt,
            )

        # Advance time
        self.__current_time += dt
        self.__frame_count += 1

        return result

    def run(self, duration: float, dt: float | None = None) -> List[FrameResult]:
        """Run the scenario for a given duration.

        Args:
            duration: Total simulation duration in seconds.
            dt: Time step per frame. Defaults to frame_duration.

        Returns:
            List of FrameResult objects, one per frame.
        """
        if dt is None:
            dt = self.frame_duration

        results = []
        elapsed = 0.0
        while elapsed < duration:
            results.append(self.step(dt))
            elapsed += dt

        return results

    def reset(self) -> None:
        """Reset simulation time and tracker state."""
        self.__current_time = 0.0
        self.__frame_count = 0
        if self.__tracker is not None:
            self.__tracker.reset()
