#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Real-time Automotive Radar Demo
================================

Demonstrates the full pipeline: FMCW radar → detection → tracking → beam tracking
with animated visualization.

All modules are optional — comment out any of them and the simulation still runs.
"""

import numpy as np

from hermespy.radar.automotive import (
    # Scenario
    AutomotiveRadarScenario,
    # Processing (optional)
    RadarSignalProcessor,
    PeakRangeDopplerEstimator,
    BeamformingAngleEstimator,
    # Tracking (optional)
    TrackManager,
    EKFTrackFilter,
    NearestNeighborAssociator,
    # Beam tracking (optional)
    PredictiveBeamTracker,
    # Calibration (optional)
    IdealCalibration,
    # Visualization
    RealtimeRadarDisplay,
)


def main():
    # --- Configure processing pipeline (all optional) ---

    # Range-Doppler estimator: swap PeakRangeDopplerEstimator for CFARRangeDopplerEstimator
    rd_estimator = PeakRangeDopplerEstimator(threshold_db=-15.0)

    # Angle estimator: swap for MUSICAngleEstimator or ESPRITAngleEstimator
    angle_estimator = BeamformingAngleEstimator(num_beams=181)

    # Calibration: swap for MatrixCalibration, DiagonalCalibration, etc.
    calibration = IdealCalibration()

    # Combined processor (set to None to disable processing)
    processor = RadarSignalProcessor(
        range_doppler_estimator=rd_estimator,
        angle_estimator=angle_estimator,
        calibration=calibration,
    )

    # Target tracker (set to None to disable tracking)
    tracker = TrackManager(
        track_filter=EKFTrackFilter(
            process_noise_std=1.0,
            range_noise_std=0.5,
            azimuth_noise_std=0.05,
        ),
        associator=NearestNeighborAssociator(gate_threshold=9.21),
        confirm_hits=3,
        delete_misses=5,
    )

    # Beam tracker (set to None to disable beam tracking)
    beam_tracker = PredictiveBeamTracker(priority="closest")

    # --- Build scenario ---
    scenario = AutomotiveRadarScenario(
        carrier_frequency=77e9,
        bandwidth=1e9,
        num_chirps=64,
        chirp_duration=40e-6,
        pulse_rep_interval=50e-6,
        num_antennas=8,
        ego_position=np.array([0.0, 0.0, 0.0]),
        ego_velocity=np.array([0.0, 0.0, 0.0]),
        processor=processor,        # Set to None to disable
        tracker=tracker,            # Set to None to disable
        beam_tracker=beam_tracker,  # Set to None to disable
        calibration=calibration,
    )

    # --- Add targets ---
    # Car ahead, moving away
    scenario.add_target(
        position=[0.0, 50.0, 0.0],
        velocity=[0.0, 5.0, 0.0],
        rcs=10.0,
        label="Car ahead",
    )

    # Car on the side, crossing
    scenario.add_target(
        position=[20.0, 30.0, 0.0],
        velocity=[-3.0, 0.0, 0.0],
        rcs=8.0,
        label="Car crossing",
    )

    # Pedestrian
    scenario.add_target(
        position=[-5.0, 15.0, 0.0],
        velocity=[1.0, 0.5, 0.0],
        rcs=1.0,
        label="Pedestrian",
    )

    # Rebuild after adding targets
    scenario.rebuild()

    # --- Run with real-time visualization ---
    display = RealtimeRadarDisplay(scenario, figsize=(16, 10))
    display.run(duration=5.0)


if __name__ == "__main__":
    main()
