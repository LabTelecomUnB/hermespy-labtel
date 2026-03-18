# -*- coding: utf-8 -*-
"""
=========================
Automotive Radar Module
=========================

Modular automotive radar simulator built on top of HermesPy.

Provides:
- **scenario**: High-level automotive radar scenario setup
- **calibration**: Antenna calibration models (placeholder and measured)
- **processing**: Range-Doppler and angle-of-arrival estimators
- **target_tracking**: Extended Kalman Filter based target tracking
- **beam_tracking**: Adaptive beam steering based on tracks
- **evaluation**: Monte Carlo performance evaluation
- **visualization**: Real-time animated display

All sub-modules are optional — the simulator works with any subset enabled.
"""

from .calibration import (
    CalibrationModel,
    IdealCalibration,
    MatrixCalibration,
    DiagonalCalibration,
    MeasuredCalibration,
)

from .processing import (
    Detection,
    DetectionList,
    RangeDopplerEstimator,
    PeakRangeDopplerEstimator,
    CFARRangeDopplerEstimator,
    AngleEstimator,
    BeamformingAngleEstimator,
    MUSICAngleEstimator,
    ESPRITAngleEstimator,
    RadarSignalProcessor,
)

from .target_tracking import (
    TrackState,
    TrackFilter,
    EKFTrackFilter,
    UKFTrackFilter,
    DataAssociator,
    NearestNeighborAssociator,
    HungarianAssociator,
    TrackManager,
)

from .beam_tracking import (
    BeamTracker,
    FixedBeamTracker,
    PredictiveBeamTracker,
    MultiBeamTracker,
)

from .scenario import (
    AutomotiveRadarScenario,
    TargetDescriptor,
    FrameResult,
)

from .evaluation import (
    EstimatorMetrics,
    EvaluationResult,
    RadarEstimatorEvaluator,
)

from .architecture import (
    AntennaElement,
    RadarArchitecture,
    SingleChipRadar,
    AWR1642,
    AWR1843,
    CascadeChip,
    CascadeRadar,
    AWR2243Cascade,
    CustomArchitecture,
    ULAArchitecture,
)

from .mimo import (
    TXActivation,
    MIMOScheme,
    SISO,
    TDM_MIMO,
    BPM_MIMO,
    DDM_MIMO,
    VirtualArrayFormer,
    DirectFormer,
    TDMVirtualArrayFormer,
    BPMVirtualArrayFormer,
    DDMVirtualArrayFormer,
    get_default_former,
)

from .visualization import RealtimeRadarDisplay

__all__ = [
    # Calibration
    "CalibrationModel",
    "IdealCalibration",
    "MatrixCalibration",
    "DiagonalCalibration",
    "MeasuredCalibration",
    # Processing
    "Detection",
    "DetectionList",
    "RangeDopplerEstimator",
    "PeakRangeDopplerEstimator",
    "CFARRangeDopplerEstimator",
    "AngleEstimator",
    "BeamformingAngleEstimator",
    "MUSICAngleEstimator",
    "ESPRITAngleEstimator",
    "RadarSignalProcessor",
    # Target Tracking
    "TrackState",
    "TrackFilter",
    "EKFTrackFilter",
    "UKFTrackFilter",
    "DataAssociator",
    "NearestNeighborAssociator",
    "HungarianAssociator",
    "TrackManager",
    # Beam Tracking
    "BeamTracker",
    "FixedBeamTracker",
    "PredictiveBeamTracker",
    "MultiBeamTracker",
    # Scenario
    "AutomotiveRadarScenario",
    "TargetDescriptor",
    "FrameResult",
    # Evaluation
    "EstimatorMetrics",
    "EvaluationResult",
    "RadarEstimatorEvaluator",
    # Architecture
    "AntennaElement",
    "RadarArchitecture",
    "SingleChipRadar",
    "AWR1642",
    "AWR1843",
    "CascadeChip",
    "CascadeRadar",
    "AWR2243Cascade",
    "CustomArchitecture",
    "ULAArchitecture",
    # MIMO
    "TXActivation",
    "MIMOScheme",
    "SISO",
    "TDM_MIMO",
    "BPM_MIMO",
    "DDM_MIMO",
    "VirtualArrayFormer",
    "DirectFormer",
    "TDMVirtualArrayFormer",
    "BPMVirtualArrayFormer",
    "DDMVirtualArrayFormer",
    "get_default_former",
    # Visualization
    "RealtimeRadarDisplay",
]
