#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Estimator Evaluation (Monte Carlo)
====================================

Compares different angle estimators using Monte Carlo simulation.
Sweeps target range and computes RMSE, bias, and detection probability.
"""

import numpy as np

from hermespy.radar.automotive import (
    AutomotiveRadarScenario,
    RadarSignalProcessor,
    PeakRangeDopplerEstimator,
    CFARRangeDopplerEstimator,
    BeamformingAngleEstimator,
    MUSICAngleEstimator,
    ESPRITAngleEstimator,
    RadarEstimatorEvaluator,
    IdealCalibration,
)


def main():
    # --- Base scenario ---
    scenario = AutomotiveRadarScenario(
        carrier_frequency=77e9,
        bandwidth=1e9,
        num_chirps=64,
        chirp_duration=40e-6,
        pulse_rep_interval=50e-6,
        num_antennas=8,
        processor=RadarSignalProcessor(
            range_doppler_estimator=PeakRangeDopplerEstimator(threshold_db=-15.0),
            angle_estimator=BeamformingAngleEstimator(),
            calibration=IdealCalibration(),
        ),
    )

    # Add a single target
    scenario.add_target(position=[0.0, 50.0, 0.0], rcs=10.0)
    scenario.rebuild()

    # --- Evaluate different angle estimators ---
    estimators = {
        "Beamforming": BeamformingAngleEstimator(num_beams=181),
        "MUSIC (1 src)": MUSICAngleEstimator(num_sources=1, num_beams=361),
        "ESPRIT (1 src)": ESPRITAngleEstimator(num_sources=1),
    }

    evaluator = RadarEstimatorEvaluator(scenario, num_samples=50)

    print("=" * 60)
    print("Angle Estimator Comparison (fixed target at 50m)")
    print("=" * 60)

    for name, angle_est in estimators.items():
        scenario.processor.angle_estimator = angle_est
        metrics = evaluator.evaluate(label=name)
        print(f"\n{name}:")
        print(f"  Range  RMSE: {metrics.range_rmse:.3f} m, Bias: {metrics.range_bias:.3f} m")
        print(f"  Vel    RMSE: {metrics.velocity_rmse:.3f} m/s, Bias: {metrics.velocity_bias:.3f} m/s")
        print(f"  Azim   RMSE: {np.degrees(metrics.azimuth_rmse):.3f} deg, Bias: {np.degrees(metrics.azimuth_bias):.3f} deg")
        print(f"  Pd: {metrics.detection_probability:.2%}, FAR: {metrics.false_alarm_rate:.2f}/frame")

    # --- Range sweep with CFAR ---
    print("\n" + "=" * 60)
    print("Range Sweep with CFAR detector")
    print("=" * 60)

    scenario.processor.range_doppler_estimator = CFARRangeDopplerEstimator(
        num_guard=2, num_training=4, pfa=1e-4
    )
    scenario.processor.angle_estimator = BeamformingAngleEstimator()

    def set_target_range(scen, target_range):
        scen._AutomotiveRadarScenario__target_descriptors.clear()
        scen.add_target(position=[0.0, target_range, 0.0], rcs=10.0)

    ranges = [10, 25, 50, 75, 100, 150, 200]
    result = evaluator.sweep("target_range_m", ranges, set_target_range, label="CFAR")

    for m, r in zip(result.metrics, ranges):
        print(f"  Range={r:>4d}m: RMSE={m.range_rmse:.2f}m, Pd={m.detection_probability:.2%}")

    # Plot results
    try:
        result.plot("range_rmse")
        result.plot("detection_probability")
    except Exception:
        print("  (matplotlib display not available)")


if __name__ == "__main__":
    main()
