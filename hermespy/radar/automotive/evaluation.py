# -*- coding: utf-8 -*-
"""
=========================
Radar Evaluation Module
=========================

Monte Carlo evaluation of radar estimator performance.
Computes RMSE, bias, detection probability, and other metrics
across multiple simulation runs with varying conditions.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Any, Callable, Optional

import numpy as np

from .scenario import AutomotiveRadarScenario, FrameResult, TargetDescriptor
from .processing import DetectionList, Detection


# ---------------------------------------------------------------------------
# Metric results
# ---------------------------------------------------------------------------

@dataclass
class EstimatorMetrics:
    """Metrics for a single estimator configuration."""

    label: str = ""
    """Label identifying this estimator configuration."""

    range_rmse: float = 0.0
    """Root mean square error of range estimation in meters."""

    range_bias: float = 0.0
    """Mean bias of range estimation in meters."""

    velocity_rmse: float = 0.0
    """Root mean square error of velocity estimation in m/s."""

    velocity_bias: float = 0.0
    """Mean bias of velocity estimation in m/s."""

    azimuth_rmse: float = 0.0
    """Root mean square error of azimuth estimation in radians."""

    azimuth_bias: float = 0.0
    """Mean bias of azimuth estimation in radians."""

    detection_probability: float = 0.0
    """Probability of detecting the target (fraction of frames with detection)."""

    false_alarm_rate: float = 0.0
    """Average number of false alarms per frame."""

    num_samples: int = 0
    """Number of Monte Carlo samples used."""


@dataclass
class EvaluationResult:
    """Complete evaluation result across parameter sweeps."""

    metrics: List[EstimatorMetrics] = field(default_factory=list)
    """Metrics for each configuration tested."""

    sweep_parameter: str = ""
    """Name of the swept parameter (e.g., 'snr', 'range', 'num_chirps')."""

    sweep_values: List[float] = field(default_factory=list)
    """Values of the swept parameter."""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a dictionary for easy DataFrame construction."""
        records = []
        for m, val in zip(self.metrics, self.sweep_values):
            records.append({
                "label": m.label,
                self.sweep_parameter: val,
                "range_rmse": m.range_rmse,
                "range_bias": m.range_bias,
                "velocity_rmse": m.velocity_rmse,
                "velocity_bias": m.velocity_bias,
                "azimuth_rmse": m.azimuth_rmse,
                "azimuth_bias": m.azimuth_bias,
                "detection_probability": m.detection_probability,
                "false_alarm_rate": m.false_alarm_rate,
                "num_samples": m.num_samples,
            })
        return records

    def plot(self, metric: str = "range_rmse") -> None:
        """Quick plot of a metric vs sweep parameter.

        Args:
            metric: Which metric to plot (e.g., 'range_rmse', 'detection_probability').
        """
        import matplotlib.pyplot as plt

        values = [getattr(m, metric) for m in self.metrics]
        plt.figure(figsize=(8, 5))
        plt.plot(self.sweep_values, values, "o-", linewidth=2)
        plt.xlabel(self.sweep_parameter)
        plt.ylabel(metric)
        plt.title(f"{metric} vs {self.sweep_parameter}")
        plt.grid(True)
        plt.tight_layout()
        plt.show()


# ---------------------------------------------------------------------------
# Evaluator
# ---------------------------------------------------------------------------

class RadarEstimatorEvaluator:
    """Monte Carlo evaluator for radar estimator performance.

    Runs the scenario multiple times, computes errors between detections
    and ground truth, and aggregates statistics.

    The evaluator is designed so that all sub-modules of the scenario
    are optional. If the processor is disabled, only raw radar reception
    is available. If tracking is disabled, no track metrics are computed.

    Args:
        scenario: The automotive radar scenario to evaluate.
        num_samples: Number of Monte Carlo runs per configuration.
        association_threshold: Maximum range error (m) to associate a detection with ground truth.
    """

    def __init__(
        self,
        scenario: AutomotiveRadarScenario,
        num_samples: int = 100,
        association_threshold: float = 5.0,
    ) -> None:
        self.__scenario = scenario
        self.__num_samples = num_samples
        self.__association_threshold = association_threshold

    @property
    def num_samples(self) -> int:
        return self.__num_samples

    @num_samples.setter
    def num_samples(self, value: int) -> None:
        if value < 1:
            raise ValueError("num_samples must be >= 1.")
        self.__num_samples = value

    def _compute_ground_truth_polar(
        self, gt_positions: np.ndarray, gt_velocities: np.ndarray
    ) -> np.ndarray:
        """Convert ground truth Cartesian to polar [range, azimuth, radial_velocity].

        Args:
            gt_positions: (N, 3) array of positions.
            gt_velocities: (N, 3) array of velocities.

        Returns:
            (N, 3) array of [range, azimuth, radial_velocity].
        """
        results = []
        for pos, vel in zip(gt_positions, gt_velocities):
            r = np.linalg.norm(pos)
            azimuth = np.arctan2(pos[0], pos[1]) if r > 1e-6 else 0.0
            radial_vel = np.dot(pos, vel) / r if r > 1e-6 else 0.0
            results.append([r, azimuth, radial_vel])
        return np.array(results) if results else np.empty((0, 3))

    def _associate_detections(
        self,
        detections: DetectionList,
        gt_polar: np.ndarray,
    ) -> tuple[Dict[int, int], List[int]]:
        """Associate detections to ground truth targets using nearest range.

        Returns:
            - associations: gt_index -> detection_index
            - false_alarms: list of detection indices not associated
        """
        if len(detections) == 0 or len(gt_polar) == 0:
            return {}, list(range(len(detections)))

        det_array = detections.to_array()  # Nx4: [range, velocity, azimuth, power]

        associations = {}
        used_dets = set()

        for gt_idx in range(len(gt_polar)):
            gt_range = gt_polar[gt_idx, 0]
            best_det = -1
            best_dist = self.__association_threshold

            for d_idx in range(len(det_array)):
                if d_idx in used_dets:
                    continue
                dist = abs(det_array[d_idx, 0] - gt_range)
                if dist < best_dist:
                    best_dist = dist
                    best_det = d_idx

            if best_det >= 0:
                associations[gt_idx] = best_det
                used_dets.add(best_det)

        false_alarms = [i for i in range(len(det_array)) if i not in used_dets]
        return associations, false_alarms

    def evaluate(self, label: str = "") -> EstimatorMetrics:
        """Run Monte Carlo evaluation with the current scenario configuration.

        Args:
            label: Label for this configuration.

        Returns:
            EstimatorMetrics with aggregated statistics.
        """
        range_errors = []
        velocity_errors = []
        azimuth_errors = []
        detections_count = 0
        false_alarms_total = 0
        total_targets = 0

        for i in range(self.__num_samples):
            self.__scenario.reset()
            self.__scenario.rebuild()

            result = self.__scenario.step()

            if result.detections is None or result.ground_truth_positions is None:
                continue

            gt_pos = result.ground_truth_positions
            gt_vel = result.ground_truth_velocities if result.ground_truth_velocities is not None else np.zeros_like(gt_pos)
            gt_polar = self._compute_ground_truth_polar(gt_pos, gt_vel)

            total_targets += len(gt_polar)
            associations, false_alarms = self._associate_detections(
                result.detections, gt_polar
            )
            detections_count += len(associations)
            false_alarms_total += len(false_alarms)

            det_array = result.detections.to_array()
            for gt_idx, det_idx in associations.items():
                range_errors.append(det_array[det_idx, 0] - gt_polar[gt_idx, 0])
                velocity_errors.append(det_array[det_idx, 1] - gt_polar[gt_idx, 2])
                azimuth_errors.append(det_array[det_idx, 2] - gt_polar[gt_idx, 1])

        metrics = EstimatorMetrics(label=label, num_samples=self.__num_samples)

        if len(range_errors) > 0:
            re = np.array(range_errors)
            ve = np.array(velocity_errors)
            ae = np.array(azimuth_errors)

            metrics.range_rmse = float(np.sqrt(np.mean(re ** 2)))
            metrics.range_bias = float(np.mean(re))
            metrics.velocity_rmse = float(np.sqrt(np.mean(ve ** 2)))
            metrics.velocity_bias = float(np.mean(ve))
            metrics.azimuth_rmse = float(np.sqrt(np.mean(ae ** 2)))
            metrics.azimuth_bias = float(np.mean(ae))

        if total_targets > 0:
            metrics.detection_probability = detections_count / total_targets

        if self.__num_samples > 0:
            metrics.false_alarm_rate = false_alarms_total / self.__num_samples

        return metrics

    def sweep(
        self,
        parameter: str,
        values: List[float],
        setup_fn: Callable[[AutomotiveRadarScenario, float], None],
        label: str = "",
    ) -> EvaluationResult:
        """Sweep a parameter and evaluate at each value.

        Args:
            parameter: Name of the parameter being swept (for labeling).
            values: List of parameter values to test.
            setup_fn: Function that configures the scenario for each value.
                      Signature: setup_fn(scenario, value) -> None.
            label: Base label for the configurations.

        Returns:
            EvaluationResult with metrics at each sweep point.

        Example::

            def set_range(scenario, target_range):
                scenario._AutomotiveRadarScenario__target_descriptors.clear()
                scenario.add_target(position=[0, target_range, 0], rcs=10.0)

            result = evaluator.sweep("target_range", [10, 50, 100, 200], set_range)
            result.plot("range_rmse")
        """
        eval_result = EvaluationResult(
            sweep_parameter=parameter,
            sweep_values=list(values),
        )

        for val in values:
            setup_fn(self.__scenario, val)
            metrics = self.evaluate(label=f"{label}_{parameter}={val}")
            eval_result.metrics.append(metrics)

        return eval_result
