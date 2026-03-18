# -*- coding: utf-8 -*-
"""
======================
Radar Architectures
======================

Modular radar architecture definitions.
Supports single-chip, cascade (e.g., TI AWR2243 cascade), and custom
antenna layouts. Each architecture defines TX/RX antenna positions
and groupings.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
from scipy.constants import speed_of_light

from hermespy.core import Transformation, AntennaMode
from hermespy.simulation import SimulatedCustomArray, SimulatedIdealAntenna, SimulatedPatchAntenna


# ---------------------------------------------------------------------------
# Antenna element descriptor
# ---------------------------------------------------------------------------

@dataclass
class AntennaElement:
    """Describes a single antenna element in the radar array."""

    position: np.ndarray
    """3D position [x, y, z] in meters, relative to the radar origin."""

    mode: str = "duplex"
    """Antenna mode: 'tx', 'rx', or 'duplex'."""

    chip_id: int = 0
    """Which chip/module this antenna belongs to (for cascade)."""

    channel_id: int = 0
    """Channel index within the chip."""

    label: str = ""
    """Optional label (e.g., 'TX0_Chip1')."""

    @property
    def antenna_mode(self) -> AntennaMode:
        """Convert string mode to HermesPy AntennaMode."""
        modes = {"tx": AntennaMode.TX, "rx": AntennaMode.RX, "duplex": AntennaMode.DUPLEX}
        return modes.get(self.mode.lower(), AntennaMode.DUPLEX)


# ---------------------------------------------------------------------------
# Base architecture
# ---------------------------------------------------------------------------

class RadarArchitecture(ABC):
    """Abstract base class for radar antenna architectures.

    Defines the physical layout of TX and RX antennas, including their
    positions, modes, and chip assignments.

    Subclass this to define new radar hardware configurations.
    """

    @property
    @abstractmethod
    def tx_elements(self) -> List[AntennaElement]:
        """List of transmit antenna elements."""
        ...

    @property
    @abstractmethod
    def rx_elements(self) -> List[AntennaElement]:
        """List of receive antenna elements."""
        ...

    @property
    def num_tx(self) -> int:
        """Number of transmit antennas."""
        return len(self.tx_elements)

    @property
    def num_rx(self) -> int:
        """Number of receive antennas."""
        return len(self.rx_elements)

    @property
    def num_virtual(self) -> int:
        """Number of virtual array elements (TX × RX)."""
        return self.num_tx * self.num_rx

    @property
    @abstractmethod
    def carrier_frequency(self) -> float:
        """Design carrier frequency in Hz."""
        ...

    @property
    def wavelength(self) -> float:
        """Wavelength at carrier frequency."""
        return speed_of_light / self.carrier_frequency

    def tx_positions(self) -> np.ndarray:
        """TX antenna positions as Nx3 array."""
        return np.array([e.position for e in self.tx_elements])

    def rx_positions(self) -> np.ndarray:
        """RX antenna positions as Nx3 array."""
        return np.array([e.position for e in self.rx_elements])

    def virtual_positions(self) -> np.ndarray:
        """Virtual array element positions (TX⊗RX convolution).

        For each TX-RX pair, the virtual element position is:
            pos_virtual = pos_tx + pos_rx

        Returns:
            (num_tx * num_rx, 3) array of virtual element positions.
        """
        tx_pos = self.tx_positions()
        rx_pos = self.rx_positions()
        virtual = []
        for t in tx_pos:
            for r in rx_pos:
                virtual.append(t + r)
        return np.array(virtual)

    def virtual_element_spacing(self) -> float:
        """Estimated inter-element spacing of the virtual array.

        Computed as the minimum non-zero distance between adjacent virtual elements.
        """
        vpos = self.virtual_positions()
        if len(vpos) < 2:
            return self.wavelength / 2.0

        # Sort by x position (assumes primarily 1D array)
        sorted_x = np.sort(vpos[:, 0])
        diffs = np.diff(sorted_x)
        nonzero = diffs[diffs > 1e-10]
        if len(nonzero) == 0:
            return self.wavelength / 2.0
        return float(np.min(nonzero))

    def build_hermespy_array(self) -> SimulatedCustomArray:
        """Build a HermesPy SimulatedCustomArray from this architecture.

        All TX and RX antennas are placed at their defined positions.
        Antenna modes (TX/RX/DUPLEX) are set accordingly.

        Returns:
            Configured SimulatedCustomArray.
        """
        array = SimulatedCustomArray()

        # Add TX antennas
        for elem in self.tx_elements:
            antenna = SimulatedIdealAntenna(
                mode=elem.antenna_mode,
                pose=Transformation.From_Translation(elem.position),
            )
            array.add_antenna(antenna)

        # Add RX antennas
        for elem in self.rx_elements:
            antenna = SimulatedIdealAntenna(
                mode=elem.antenna_mode,
                pose=Transformation.From_Translation(elem.position),
            )
            array.add_antenna(antenna)

        return array

    @property
    def tx_port_indices(self) -> List[int]:
        """Indices of TX antennas in the combined array (TX first, then RX)."""
        return list(range(self.num_tx))

    @property
    def rx_port_indices(self) -> List[int]:
        """Indices of RX antennas in the combined array (TX first, then RX)."""
        return list(range(self.num_tx, self.num_tx + self.num_rx))

    def describe(self) -> str:
        """Human-readable description of the architecture."""
        return (
            f"{self.__class__.__name__}: "
            f"{self.num_tx}TX × {self.num_rx}RX = {self.num_virtual} virtual elements, "
            f"fc={self.carrier_frequency/1e9:.1f} GHz"
        )


# ---------------------------------------------------------------------------
# Single-chip architectures
# ---------------------------------------------------------------------------

class SingleChipRadar(RadarArchitecture):
    """Single-chip radar architecture (e.g., TI AWR1642, AWR1843).

    Configures a simple radar with TX and RX antennas on a single chip.

    Args:
        num_tx: Number of transmit antennas.
        num_rx: Number of receive antennas.
        tx_spacing: TX inter-element spacing in meters.
                    If None, defaults to num_rx * rx_spacing (for non-overlapping virtual array).
        rx_spacing: RX inter-element spacing in meters.
                    If None, defaults to wavelength/2.
        freq: Carrier frequency in Hz.
    """

    def __init__(
        self,
        num_tx: int = 2,
        num_rx: int = 4,
        tx_spacing: float | None = None,
        rx_spacing: float | None = None,
        freq: float = 77e9,
    ) -> None:
        self.__freq = freq
        wl = speed_of_light / freq
        self.__rx_spacing = rx_spacing if rx_spacing is not None else wl / 2.0
        self.__tx_spacing = tx_spacing if tx_spacing is not None else num_rx * self.__rx_spacing
        self.__num_tx = num_tx
        self.__num_rx = num_rx

    @property
    def carrier_frequency(self) -> float:
        return self.__freq

    @property
    def tx_elements(self) -> List[AntennaElement]:
        elements = []
        for i in range(self.__num_tx):
            elements.append(AntennaElement(
                position=np.array([i * self.__tx_spacing, 0.0, 0.0]),
                mode="tx",
                chip_id=0,
                channel_id=i,
                label=f"TX{i}",
            ))
        return elements

    @property
    def rx_elements(self) -> List[AntennaElement]:
        elements = []
        for i in range(self.__num_rx):
            elements.append(AntennaElement(
                position=np.array([i * self.__rx_spacing, 0.0, 0.0]),
                mode="rx",
                chip_id=0,
                channel_id=i,
                label=f"RX{i}",
            ))
        return elements


class AWR1642(SingleChipRadar):
    """TI AWR1642: 2TX, 4RX, 77 GHz."""

    def __init__(self, freq: float = 77e9) -> None:
        super().__init__(num_tx=2, num_rx=4, freq=freq)


class AWR1843(SingleChipRadar):
    """TI AWR1843: 3TX, 4RX, 77 GHz.

    TX layout: TX0 and TX2 horizontal, TX1 vertical (for elevation).
    """

    def __init__(self, freq: float = 77e9) -> None:
        wl = speed_of_light / freq
        self.__freq = freq
        self.__wl = wl

    @property
    def carrier_frequency(self) -> float:
        return self.__freq

    @property
    def tx_elements(self) -> List[AntennaElement]:
        d = self.__wl / 2.0
        return [
            AntennaElement(position=np.array([0.0, 0.0, 0.0]), mode="tx", label="TX0"),
            AntennaElement(position=np.array([0.0, 0.0, d]), mode="tx", label="TX1_elev"),
            AntennaElement(position=np.array([4 * d, 0.0, 0.0]), mode="tx", label="TX2"),
        ]

    @property
    def rx_elements(self) -> List[AntennaElement]:
        d = self.__wl / 2.0
        return [
            AntennaElement(position=np.array([i * d, 0.0, 0.0]), mode="rx", label=f"RX{i}")
            for i in range(4)
        ]


# ---------------------------------------------------------------------------
# Cascade architecture
# ---------------------------------------------------------------------------

@dataclass
class CascadeChip:
    """Describes one chip in a cascade radar configuration.

    Args:
        chip_id: Unique chip identifier.
        tx_positions: Positions of TX antennas relative to chip origin, shape (N_tx, 3).
        rx_positions: Positions of RX antennas relative to chip origin, shape (N_rx, 3).
        chip_offset: Position offset of this chip relative to the cascade origin, shape (3,).
    """

    chip_id: int
    tx_positions: np.ndarray
    rx_positions: np.ndarray
    chip_offset: np.ndarray = field(default_factory=lambda: np.zeros(3))


class CascadeRadar(RadarArchitecture):
    """Multi-chip cascade radar architecture.

    Models radar systems like the TI AWR2243 cascade (4 chips), where multiple
    radar chips are synchronized and their antenna arrays combined.

    Args:
        chips: List of CascadeChip descriptors.
        freq: Carrier frequency in Hz.
    """

    def __init__(self, chips: List[CascadeChip], freq: float = 77e9) -> None:
        self.__chips = chips
        self.__freq = freq

    @property
    def carrier_frequency(self) -> float:
        return self.__freq

    @property
    def chips(self) -> List[CascadeChip]:
        return list(self.__chips)

    @property
    def num_chips(self) -> int:
        return len(self.__chips)

    @property
    def tx_elements(self) -> List[AntennaElement]:
        elements = []
        for chip in self.__chips:
            for ch_idx, tx_pos in enumerate(chip.tx_positions):
                abs_pos = tx_pos + chip.chip_offset
                elements.append(AntennaElement(
                    position=abs_pos,
                    mode="tx",
                    chip_id=chip.chip_id,
                    channel_id=ch_idx,
                    label=f"Chip{chip.chip_id}_TX{ch_idx}",
                ))
        return elements

    @property
    def rx_elements(self) -> List[AntennaElement]:
        elements = []
        for chip in self.__chips:
            for ch_idx, rx_pos in enumerate(chip.rx_positions):
                abs_pos = rx_pos + chip.chip_offset
                elements.append(AntennaElement(
                    position=abs_pos,
                    mode="rx",
                    chip_id=chip.chip_id,
                    channel_id=ch_idx,
                    label=f"Chip{chip.chip_id}_RX{ch_idx}",
                ))
        return elements


class AWR2243Cascade(CascadeRadar):
    """TI AWR2243 4-chip cascade: 12TX, 16RX, 192 virtual elements.

    Standard TIDEP-01012 cascade board layout.
    Each chip has 3TX + 4RX. The chips are arranged so that the combined
    virtual array has ~λ/2 uniform spacing.

    Args:
        freq: Carrier frequency in Hz (default 77 GHz).
    """

    def __init__(self, freq: float = 77e9) -> None:
        wl = speed_of_light / freq
        d = wl / 2.0  # half-wavelength

        # AWR2243 cascade layout (simplified TIDEP-01012 geometry)
        # Each chip: 3TX + 4RX
        # TX antennas are spaced to create non-redundant virtual array
        # RX antennas within each chip are at λ/2 spacing
        chips = []
        for chip_id in range(4):
            # RX: 4 elements at λ/2 spacing, each chip offset by 4*λ/2
            rx_local = np.array([
                [i * d, 0.0, 0.0] for i in range(4)
            ])

            # TX: 3 elements per chip, positions designed for non-redundant virtual array
            # Chip offsets chosen so virtual array is ~uniform
            tx_local = np.array([
                [0.0, 0.0, 0.0],
                [2 * d, 0.0, 0.0],
                [4 * d, 0.0, 0.0],
            ])

            chip_offset = np.array([chip_id * 4 * d, 0.0, 0.0])

            chips.append(CascadeChip(
                chip_id=chip_id,
                tx_positions=tx_local,
                rx_positions=rx_local,
                chip_offset=chip_offset,
            ))

        super().__init__(chips, freq)


# ---------------------------------------------------------------------------
# Custom architecture
# ---------------------------------------------------------------------------

class CustomArchitecture(RadarArchitecture):
    """Fully custom radar architecture with user-defined antenna positions.

    Args:
        tx_positions: TX antenna positions, shape (N_tx, 3).
        rx_positions: RX antenna positions, shape (N_rx, 3).
        freq: Carrier frequency in Hz.
    """

    def __init__(
        self,
        tx_positions: np.ndarray,
        rx_positions: np.ndarray,
        freq: float = 77e9,
    ) -> None:
        self.__tx_pos = np.atleast_2d(tx_positions)
        self.__rx_pos = np.atleast_2d(rx_positions)
        self.__freq = freq

    @property
    def carrier_frequency(self) -> float:
        return self.__freq

    @property
    def tx_elements(self) -> List[AntennaElement]:
        return [
            AntennaElement(position=pos, mode="tx", label=f"TX{i}")
            for i, pos in enumerate(self.__tx_pos)
        ]

    @property
    def rx_elements(self) -> List[AntennaElement]:
        return [
            AntennaElement(position=pos, mode="rx", label=f"RX{i}")
            for i, pos in enumerate(self.__rx_pos)
        ]


class ULAArchitecture(RadarArchitecture):
    """Simple Uniform Linear Array (single TX, multiple RX).

    Backward-compatible with the original scenario default.

    Args:
        num_elements: Number of elements (used as RX).
        freq: Carrier frequency in Hz.
        spacing: Element spacing. Defaults to λ/2.
    """

    def __init__(
        self,
        num_elements: int = 8,
        freq: float = 77e9,
        spacing: float | None = None,
    ) -> None:
        self.__num = num_elements
        self.__freq = freq
        self.__spacing = spacing if spacing is not None else (speed_of_light / freq) / 2.0

    @property
    def carrier_frequency(self) -> float:
        return self.__freq

    @property
    def tx_elements(self) -> List[AntennaElement]:
        # Single TX at origin
        return [AntennaElement(position=np.zeros(3), mode="tx", label="TX0")]

    @property
    def rx_elements(self) -> List[AntennaElement]:
        return [
            AntennaElement(
                position=np.array([i * self.__spacing, 0.0, 0.0]),
                mode="rx",
                label=f"RX{i}",
            )
            for i in range(self.__num)
        ]
