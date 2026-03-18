# -*- coding: utf-8 -*-
"""
========================
Real-time Visualization
========================

Animated real-time display for automotive radar simulation.
Shows bird's-eye view, range-Doppler map, detections, and tracks.
"""

from __future__ import annotations
from typing import List, Optional

import numpy as np


class RealtimeRadarDisplay:
    """Real-time animated display for automotive radar simulation.

    Provides four panels:
    1. Bird's-eye view (top-down): ego vehicle, targets, detections, tracks
    2. Range-Doppler map (heatmap from RadarCube)
    3. Angular spectrum / detections in angle domain
    4. Track history over time

    All panels are optional — if a sub-module is disabled, its panel shows
    a placeholder or is hidden.

    Args:
        scenario: The automotive radar scenario to visualize.
        figsize: Figure size (width, height) in inches.
        update_interval_ms: Animation interval in milliseconds.
    """

    def __init__(
        self,
        scenario,
        figsize: tuple[float, float] = (16, 10),
        update_interval_ms: int = 100,
    ) -> None:
        self.__scenario = scenario
        self.__figsize = figsize
        self.__update_interval_ms = update_interval_ms

        # History buffers
        self.__track_history: dict[int, list[np.ndarray]] = {}
        self.__detection_history: list[np.ndarray] = []
        self.__time_history: list[float] = []
        self.__range_error_history: list[float] = []
        self.__max_history = 200

    def _setup_figure(self):
        """Create the matplotlib figure and axes."""
        import matplotlib.pyplot as plt
        from matplotlib.gridspec import GridSpec

        fig = plt.figure(figsize=self.__figsize)
        gs = GridSpec(2, 2, figure=fig, hspace=0.35, wspace=0.3)

        ax_bev = fig.add_subplot(gs[0, 0])
        ax_bev.set_title("Bird's Eye View")
        ax_bev.set_xlabel("X [m]")
        ax_bev.set_ylabel("Y [m]")
        ax_bev.set_aspect("equal")
        ax_bev.grid(True, alpha=0.3)

        ax_rd = fig.add_subplot(gs[0, 1])
        ax_rd.set_title("Range-Doppler Map")
        ax_rd.set_xlabel("Range [m]")
        ax_rd.set_ylabel("Velocity [m/s]")

        ax_angle = fig.add_subplot(gs[1, 0])
        ax_angle.set_title("Detections (Range vs Azimuth)")
        ax_angle.set_xlabel("Azimuth [deg]")
        ax_angle.set_ylabel("Range [m]")
        ax_angle.grid(True, alpha=0.3)

        ax_tracks = fig.add_subplot(gs[1, 1])
        ax_tracks.set_title("Track History")
        ax_tracks.set_xlabel("Time [s]")
        ax_tracks.set_ylabel("Range [m]")
        ax_tracks.grid(True, alpha=0.3)

        return fig, ax_bev, ax_rd, ax_angle, ax_tracks

    def run(
        self,
        duration: float = 5.0,
        dt: float | None = None,
    ) -> None:
        """Run the real-time animated simulation.

        Args:
            duration: Total simulation duration in seconds.
            dt: Time step per frame. Defaults to scenario's frame_duration.
        """
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from scipy.constants import speed_of_light

        if dt is None:
            dt = self.__scenario.frame_duration

        num_frames = int(duration / dt) + 1
        fig, ax_bev, ax_rd, ax_angle, ax_tracks = self._setup_figure()

        # Initialize plot elements
        rd_mesh = [None]

        def init():
            return []

        def update(frame_idx):
            result = self.__scenario.step(dt)
            t = result.timestamp
            self.__time_history.append(t)

            # --- Panel 1: Bird's Eye View ---
            ax_bev.clear()
            ax_bev.set_title(f"Bird's Eye View (t={t:.3f}s)")
            ax_bev.set_xlabel("X [m]")
            ax_bev.set_ylabel("Y [m]")
            ax_bev.set_aspect("equal")
            ax_bev.grid(True, alpha=0.3)

            # Ego vehicle
            ax_bev.plot(0, 0, "bs", markersize=12, label="Ego", zorder=5)

            # Ground truth
            if result.ground_truth_positions is not None and len(result.ground_truth_positions) > 0:
                gt = result.ground_truth_positions
                ax_bev.plot(gt[:, 0], gt[:, 1], "r^", markersize=10, label="Targets (GT)", zorder=4)

            # Detections
            if result.detections is not None and len(result.detections) > 0:
                for det in result.detections:
                    dx = det.range * np.sin(det.azimuth)
                    dy = det.range * np.cos(det.azimuth)
                    ax_bev.plot(dx, dy, "go", markersize=6, alpha=0.7)
                ax_bev.plot([], [], "go", markersize=6, label="Detections")

            # Tracks
            if result.tracks is not None:
                for track in result.tracks:
                    if not track.confirmed:
                        continue
                    ax_bev.plot(
                        track.position[0], track.position[1],
                        "m+", markersize=12, markeredgewidth=2, zorder=6,
                    )
                    # Track history trail
                    if track.id not in self.__track_history:
                        self.__track_history[track.id] = []
                    self.__track_history[track.id].append(track.position.copy())
                    hist = self.__track_history[track.id]
                    if len(hist) > 1:
                        trail = np.array(hist[-self.__max_history:])
                        ax_bev.plot(trail[:, 0], trail[:, 1], "m-", alpha=0.4, linewidth=1)

                if any(t.confirmed for t in result.tracks):
                    ax_bev.plot([], [], "m+", markersize=10, label="Tracks")

            ax_bev.legend(loc="upper right", fontsize=8)

            # Auto-scale with some padding
            all_y = [0.0]
            if result.ground_truth_positions is not None and len(result.ground_truth_positions) > 0:
                all_y.extend(result.ground_truth_positions[:, 1].tolist())
            max_range = max(abs(y) for y in all_y) * 1.3 + 10
            ax_bev.set_xlim(-max_range, max_range)
            ax_bev.set_ylim(-max_range * 0.1, max_range)

            # --- Panel 2: Range-Doppler Map ---
            ax_rd.clear()
            ax_rd.set_title("Range-Doppler Map")
            ax_rd.set_xlabel("Range [m]")
            ax_rd.set_ylabel("Velocity [m/s]")

            if result.reception is not None and result.reception.cube is not None:
                cube = result.reception.cube
                rd_map = np.sum(np.abs(cube.data), axis=0)
                rd_map_db = 10 * np.log10(rd_map / (rd_map.max() + 1e-30) + 1e-30)

                wavelength = speed_of_light / self.__scenario.carrier_frequency
                vel_bins = cube.doppler_bins * wavelength / 2.0

                ax_rd.pcolormesh(
                    cube.range_bins, vel_bins, rd_map_db,
                    shading="auto", cmap="jet", vmin=-40, vmax=0,
                )

                # Mark detections
                if result.detections is not None:
                    for det in result.detections:
                        ax_rd.plot(det.range, det.velocity, "wo", markersize=4)

            # --- Panel 3: Detections in angle domain ---
            ax_angle.clear()
            ax_angle.set_title("Detections (Range vs Azimuth)")
            ax_angle.set_xlabel("Azimuth [deg]")
            ax_angle.set_ylabel("Range [m]")
            ax_angle.grid(True, alpha=0.3)

            if result.detections is not None and len(result.detections) > 0:
                azimuths = [np.degrees(d.azimuth) for d in result.detections]
                ranges = [d.range for d in result.detections]
                powers = [d.power for d in result.detections]

                max_p = max(powers) if max(powers) > 0 else 1.0
                sizes = [30 + 100 * (p / max_p) for p in powers]

                ax_angle.scatter(azimuths, ranges, s=sizes, c="green", alpha=0.7, edgecolors="k")

            if result.ground_truth_positions is not None and len(result.ground_truth_positions) > 0:
                for gt in result.ground_truth_positions:
                    gt_r = np.linalg.norm(gt)
                    gt_az = np.degrees(np.arctan2(gt[0], gt[1]))
                    ax_angle.plot(gt_az, gt_r, "r^", markersize=10)

            ax_angle.set_xlim(-90, 90)

            # --- Panel 4: Track history ---
            ax_tracks.clear()
            ax_tracks.set_title("Track Range vs Time")
            ax_tracks.set_xlabel("Time [s]")
            ax_tracks.set_ylabel("Range [m]")
            ax_tracks.grid(True, alpha=0.3)

            if result.tracks is not None:
                for track in result.tracks:
                    if not track.confirmed:
                        continue
                    r = np.linalg.norm(track.position)
                    ax_tracks.plot(t, r, "ms", markersize=5)

            # Plot ground truth range vs time
            if result.ground_truth_positions is not None:
                for gt in result.ground_truth_positions:
                    gt_r = np.linalg.norm(gt)
                    ax_tracks.plot(t, gt_r, "r.", markersize=3, alpha=0.5)

            return []

        anim = FuncAnimation(
            fig,
            update,
            frames=num_frames,
            init_func=init,
            interval=self.__update_interval_ms,
            blit=False,
            repeat=False,
        )

        plt.tight_layout()
        plt.show()

    def run_headless(
        self,
        duration: float = 5.0,
        dt: float | None = None,
    ) -> List:
        """Run simulation without display, collecting results.

        Useful for batch evaluation or saving to file.

        Args:
            duration: Total duration in seconds.
            dt: Time step per frame.

        Returns:
            List of FrameResult objects.
        """
        results = self.__scenario.run(duration, dt)
        return results

    def save_animation(
        self,
        filename: str,
        duration: float = 5.0,
        dt: float | None = None,
        fps: int = 10,
        dpi: int = 100,
    ) -> None:
        """Save the animation to a video file.

        Requires ffmpeg or pillow installed.

        Args:
            filename: Output file path (e.g., 'radar_sim.mp4' or 'radar_sim.gif').
            duration: Simulation duration in seconds.
            dt: Time step per frame.
            fps: Frames per second.
            dpi: Resolution.
        """
        import matplotlib.pyplot as plt
        from matplotlib.animation import FuncAnimation
        from scipy.constants import speed_of_light

        if dt is None:
            dt = self.__scenario.frame_duration

        self.__scenario.reset()
        num_frames = int(duration / dt) + 1
        fig, ax_bev, ax_rd, ax_angle, ax_tracks = self._setup_figure()

        def update(frame_idx):
            result = self.__scenario.step(dt)
            t = result.timestamp

            # Simplified update — same logic as run()
            ax_bev.clear()
            ax_bev.set_title(f"Bird's Eye View (t={t:.3f}s)")
            ax_bev.set_xlabel("X [m]")
            ax_bev.set_ylabel("Y [m]")
            ax_bev.set_aspect("equal")
            ax_bev.grid(True, alpha=0.3)
            ax_bev.plot(0, 0, "bs", markersize=12)

            if result.ground_truth_positions is not None and len(result.ground_truth_positions) > 0:
                gt = result.ground_truth_positions
                ax_bev.plot(gt[:, 0], gt[:, 1], "r^", markersize=10)

            if result.detections is not None:
                for det in result.detections:
                    dx = det.range * np.sin(det.azimuth)
                    dy = det.range * np.cos(det.azimuth)
                    ax_bev.plot(dx, dy, "go", markersize=6, alpha=0.7)

            ax_rd.clear()
            ax_rd.set_title("Range-Doppler Map")
            if result.reception is not None and result.reception.cube is not None:
                cube = result.reception.cube
                rd_map = np.sum(np.abs(cube.data), axis=0)
                rd_map_db = 10 * np.log10(rd_map / (rd_map.max() + 1e-30) + 1e-30)
                wavelength = speed_of_light / self.__scenario.carrier_frequency
                vel_bins = cube.doppler_bins * wavelength / 2.0
                ax_rd.pcolormesh(cube.range_bins, vel_bins, rd_map_db, shading="auto", cmap="jet")

            ax_angle.clear()
            ax_angle.set_title("Range vs Azimuth")
            ax_tracks.clear()
            ax_tracks.set_title("Track Range vs Time")

            return []

        anim = FuncAnimation(fig, update, frames=num_frames, interval=1000 // fps, blit=False)
        anim.save(filename, fps=fps, dpi=dpi)
        plt.close(fig)
        print(f"Animation saved to {filename}")
