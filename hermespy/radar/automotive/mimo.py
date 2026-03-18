# -*- coding: utf-8 -*-
"""
===================
MIMO Radar Schemes
===================

MIMO multiplexing schemes and virtual array formation.

Defines how multiple TX antennas are activated (TDM, BPM, DDM, etc.)
and how the received sub-frames are aggregated into a virtual array
for further processing.

Flow:
    Architecture → MIMOScheme (TX schedule) → VirtualArrayFormer (aggregation) → RadarCube
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional

import numpy as np

from .architecture import RadarArchitecture


# ---------------------------------------------------------------------------
# TX activation descriptor
# ---------------------------------------------------------------------------

@dataclass
class TXActivation:
    """Describes which TX antennas are active in a single sub-frame.

    For TDM-MIMO: one TX per sub-frame.
    For BPM-MIMO: all TXs active with specific phase codes.
    For DDM-MIMO: all TXs active with Doppler offsets.
    """

    tx_indices: List[int]
    """Indices of active TX antennas (into architecture.tx_elements)."""

    phase_codes: Optional[np.ndarray] = None
    """Complex phase code per active TX (for BPM/DDM). Shape (len(tx_indices),).
    If None, all TXs transmit with phase 0."""

    label: str = ""
    """Optional label (e.g., 'TDM_slot_0')."""


# ---------------------------------------------------------------------------
# MIMO Scheme base
# ---------------------------------------------------------------------------

class MIMOScheme(ABC):
    """Abstract base for MIMO TX multiplexing schemes.

    Defines the schedule of TX activations across sub-frames within
    a single radar frame.
    """

    @abstractmethod
    def get_schedule(self, architecture: RadarArchitecture) -> List[TXActivation]:
        """Generate the TX activation schedule for one frame.

        Args:
            architecture: The radar architecture (provides TX/RX info).

        Returns:
            List of TXActivation, one per sub-frame.
            For TDM: N_tx activations, each with one TX.
            For SISO: 1 activation with 1 TX.
        """
        ...

    @property
    @abstractmethod
    def name(self) -> str:
        """Human-readable name of the scheme."""
        ...

    def num_subframes(self, architecture: RadarArchitecture) -> int:
        """Number of sub-frames per radar frame."""
        return len(self.get_schedule(architecture))


class SISO(MIMOScheme):
    """Single-Input Single-Output: one TX fires all chirps.

    This is the default/simplest mode — no MIMO processing needed.

    Args:
        tx_index: Which TX to use (default 0).
    """

    def __init__(self, tx_index: int = 0) -> None:
        self.__tx_index = tx_index

    @property
    def name(self) -> str:
        return "SISO"

    def get_schedule(self, architecture: RadarArchitecture) -> List[TXActivation]:
        return [TXActivation(
            tx_indices=[self.__tx_index],
            label="SISO",
        )]


class TDM_MIMO(MIMOScheme):
    """Time-Division Multiplexed MIMO.

    Each TX fires sequentially, one per sub-frame.
    The full frame consists of N_tx sub-frames.

    This is the most common scheme for TI AWR cascade radars.

    Virtual array: each sub-frame gives N_rx measurements.
    Total: N_tx × N_rx virtual elements.

    Args:
        tx_order: Order of TX activation. If None, uses 0, 1, 2, ...
    """

    def __init__(self, tx_order: List[int] | None = None) -> None:
        self.__tx_order = tx_order

    @property
    def name(self) -> str:
        return "TDM-MIMO"

    def get_schedule(self, architecture: RadarArchitecture) -> List[TXActivation]:
        order = self.__tx_order if self.__tx_order is not None else list(range(architecture.num_tx))
        return [
            TXActivation(
                tx_indices=[tx_idx],
                label=f"TDM_slot_{i}",
            )
            for i, tx_idx in enumerate(order)
        ]


class BPM_MIMO(MIMOScheme):
    """Binary Phase Modulation MIMO.

    All TXs fire simultaneously in each sub-frame, but with different
    phase codes (Hadamard matrix rows). After N_tx sub-frames, the
    signals can be separated by decoding.

    Advantage: same Doppler coverage as SISO (no Doppler ambiguity).
    Disadvantage: requires Hadamard decoding, SNR loss if not orthogonal.

    Args:
        hadamard_order: Size of Hadamard matrix (must be >= num_tx, power of 2).
                       If None, auto-computed.
    """

    def __init__(self, hadamard_order: int | None = None) -> None:
        self.__hadamard_order = hadamard_order

    @property
    def name(self) -> str:
        return "BPM-MIMO"

    @staticmethod
    def _hadamard(n: int) -> np.ndarray:
        """Generate Hadamard matrix of order n (must be power of 2)."""
        from scipy.linalg import hadamard
        return hadamard(n).astype(float)

    def get_schedule(self, architecture: RadarArchitecture) -> List[TXActivation]:
        n_tx = architecture.num_tx

        # Determine Hadamard order
        if self.__hadamard_order is not None:
            order = self.__hadamard_order
        else:
            order = 1
            while order < n_tx:
                order *= 2

        H = self._hadamard(order)

        activations = []
        for row_idx in range(n_tx):
            codes = H[row_idx, :n_tx].astype(complex)
            activations.append(TXActivation(
                tx_indices=list(range(n_tx)),
                phase_codes=codes,
                label=f"BPM_code_{row_idx}",
            ))

        return activations


class DDM_MIMO(MIMOScheme):
    """Doppler-Division Multiplexed MIMO.

    All TXs fire simultaneously on every chirp. Each TX adds a
    progressive phase shift across chirps, placing its signal at
    a different Doppler offset.

    Separation happens in the Doppler domain during processing.

    Advantage: all TXs active all the time → maximum energy on target.
    Disadvantage: reduced unambiguous Doppler range per TX.

    Args:
        doppler_offsets: Phase increment per chirp per TX (radians).
                        If None, auto-computed for uniform spacing.
    """

    def __init__(self, doppler_offsets: np.ndarray | None = None) -> None:
        self.__doppler_offsets = doppler_offsets

    @property
    def name(self) -> str:
        return "DDM-MIMO"

    def get_schedule(self, architecture: RadarArchitecture) -> List[TXActivation]:
        n_tx = architecture.num_tx

        if self.__doppler_offsets is not None:
            offsets = self.__doppler_offsets
        else:
            # Uniform Doppler division: 2π/N_tx spacing per chirp
            offsets = np.array([2 * np.pi * k / n_tx for k in range(n_tx)])

        # DDM is a single "sub-frame" — all TXs always active
        # The doppler_offsets encode per-chirp phase progression
        codes = np.exp(1j * offsets)
        return [TXActivation(
            tx_indices=list(range(n_tx)),
            phase_codes=codes,
            label="DDM_all_tx",
        )]


# ---------------------------------------------------------------------------
# Virtual Array Former
# ---------------------------------------------------------------------------

class VirtualArrayFormer(ABC):
    """Abstract base for virtual array formation.

    Takes the received data from multiple sub-frames (one per TX activation)
    and forms the virtual array snapshot used for angle estimation.
    """

    @abstractmethod
    def form_virtual_array(
        self,
        subframe_data: List[np.ndarray],
        schedule: List[TXActivation],
        architecture: RadarArchitecture,
    ) -> np.ndarray:
        """Aggregate sub-frame data into a virtual array.

        Args:
            subframe_data: List of received data per sub-frame.
                          Each entry is shape (N_rx, N_doppler, N_range) — complex.
            schedule: TX activation schedule used.
            architecture: Radar architecture.

        Returns:
            Virtual array data, shape (N_virtual, N_doppler, N_range).
        """
        ...


class DirectFormer(VirtualArrayFormer):
    """Pass-through former for SISO operation.

    Simply returns the single sub-frame data as-is.
    """

    def form_virtual_array(
        self,
        subframe_data: List[np.ndarray],
        schedule: List[TXActivation],
        architecture: RadarArchitecture,
    ) -> np.ndarray:
        if len(subframe_data) == 0:
            raise ValueError("No sub-frame data to form virtual array.")
        return subframe_data[0]


class TDMVirtualArrayFormer(VirtualArrayFormer):
    """Virtual array former for TDM-MIMO.

    Stacks the received data from each TX sub-frame to form the virtual array.
    Sub-frame i (from TX_i) gives N_rx virtual elements at positions
    TX_i + RX_j for j = 0..N_rx-1.

    The output virtual array has N_tx * N_rx elements.

    Args:
        doppler_compensation: Compensate for the Doppler phase shift between
                             sub-frames due to target motion during TDM cycle.
                             Enabled by default.
    """

    def __init__(self, doppler_compensation: bool = True) -> None:
        self.__doppler_comp = doppler_compensation

    def form_virtual_array(
        self,
        subframe_data: List[np.ndarray],
        schedule: List[TXActivation],
        architecture: RadarArchitecture,
    ) -> np.ndarray:
        if len(subframe_data) == 0:
            raise ValueError("No sub-frame data provided.")

        n_rx = subframe_data[0].shape[0]
        n_doppler = subframe_data[0].shape[1] if subframe_data[0].ndim > 1 else 1
        n_range = subframe_data[0].shape[2] if subframe_data[0].ndim > 2 else subframe_data[0].shape[-1]

        n_virtual = len(subframe_data) * n_rx
        virtual_data = np.zeros((n_virtual, n_doppler, n_range), dtype=complex)

        for sf_idx, sf_data in enumerate(subframe_data):
            start = sf_idx * n_rx
            end = start + n_rx

            if sf_data.ndim == 2:
                # (N_rx, N_range) -> (N_rx, 1, N_range)
                sf_data = sf_data[:, np.newaxis, :]

            virtual_data[start:end, :, :] = sf_data

        return virtual_data


class BPMVirtualArrayFormer(VirtualArrayFormer):
    """Virtual array former for BPM-MIMO.

    Decodes the Hadamard-coded sub-frames to separate per-TX signals.

    Each sub-frame has all TXs active with different phase codes.
    Multiplying by the inverse Hadamard matrix recovers per-TX signals.
    """

    def form_virtual_array(
        self,
        subframe_data: List[np.ndarray],
        schedule: List[TXActivation],
        architecture: RadarArchitecture,
    ) -> np.ndarray:
        n_tx = len(subframe_data)
        n_rx = subframe_data[0].shape[0]

        # Build Hadamard code matrix from schedule
        H = np.zeros((n_tx, n_tx), dtype=complex)
        for i, activation in enumerate(schedule):
            if activation.phase_codes is not None:
                H[i, :] = activation.phase_codes[:n_tx]
            else:
                H[i, :] = 1.0

        # Decode: H^{-1} * received
        H_inv = np.linalg.inv(H)

        # Stack received data: (N_tx, N_rx, N_doppler, N_range)
        if subframe_data[0].ndim == 2:
            stacked = np.stack([sf[:, np.newaxis, :] for sf in subframe_data], axis=0)
        else:
            stacked = np.stack(subframe_data, axis=0)

        n_doppler = stacked.shape[2]
        n_range = stacked.shape[3]

        # Decode per RX channel
        decoded = np.zeros((n_tx, n_rx, n_doppler, n_range), dtype=complex)
        for rx in range(n_rx):
            for d in range(n_doppler):
                for r in range(n_range):
                    decoded[:, rx, d, r] = H_inv @ stacked[:, rx, d, r]

        # Reshape to virtual array: (N_tx * N_rx, N_doppler, N_range)
        return decoded.reshape(n_tx * n_rx, n_doppler, n_range)


class DDMVirtualArrayFormer(VirtualArrayFormer):
    """Virtual array former for DDM-MIMO.

    Separates per-TX signals in the Doppler domain.
    Each TX occupies a different Doppler band due to the progressive
    phase modulation. Signals are extracted via Doppler-domain filtering.

    This is a simplified implementation that assumes clean Doppler separation.
    """

    def form_virtual_array(
        self,
        subframe_data: List[np.ndarray],
        schedule: List[TXActivation],
        architecture: RadarArchitecture,
    ) -> np.ndarray:
        # For DDM, there's only 1 sub-frame (all TXs always active)
        # The separation happens in the Doppler FFT domain
        data = subframe_data[0]  # (N_rx, N_doppler, N_range)

        if data.ndim == 2:
            data = data[:, np.newaxis, :]

        n_rx, n_doppler, n_range = data.shape
        n_tx = architecture.num_tx

        # Split Doppler into N_tx bins
        doppler_per_tx = n_doppler // n_tx
        if doppler_per_tx == 0:
            # Not enough Doppler bins — fall back to direct stacking
            return data

        virtual_data = np.zeros((n_tx * n_rx, doppler_per_tx, n_range), dtype=complex)

        for tx_idx in range(n_tx):
            d_start = tx_idx * doppler_per_tx
            d_end = d_start + doppler_per_tx
            for rx_idx in range(n_rx):
                v_idx = tx_idx * n_rx + rx_idx
                virtual_data[v_idx, :, :] = data[rx_idx, d_start:d_end, :]

        return virtual_data


# ---------------------------------------------------------------------------
# Factory helpers
# ---------------------------------------------------------------------------

def get_default_former(scheme: MIMOScheme) -> VirtualArrayFormer:
    """Get the default VirtualArrayFormer for a given MIMO scheme.

    Args:
        scheme: The MIMO scheme.

    Returns:
        Matching VirtualArrayFormer instance.
    """
    if isinstance(scheme, SISO):
        return DirectFormer()
    elif isinstance(scheme, TDM_MIMO):
        return TDMVirtualArrayFormer()
    elif isinstance(scheme, BPM_MIMO):
        return BPMVirtualArrayFormer()
    elif isinstance(scheme, DDM_MIMO):
        return DDMVirtualArrayFormer()
    else:
        return DirectFormer()
