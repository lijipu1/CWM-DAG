from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


SMOOTH_TRAJECTORY_SCHEMA = (
    "deterministic_quintic_preference_v4_jerk_limited_cubic_tracking"
)


@dataclass(frozen=True)
class SmoothTrajectoryConfig:
    control_interval_seconds: float = 0.2
    maximum_acceleration_mps2: float = 2.6
    maximum_deceleration_mps2: float = 4.5
    maximum_jerk_mps3: float = 5.0
    speed_limit_mps: float = 13.89
    minimum_horizon_seconds: float = 0.4
    sample_count: int = 25

    def __post_init__(self) -> None:
        values = (
            self.control_interval_seconds,
            self.maximum_acceleration_mps2,
            self.maximum_deceleration_mps2,
            self.maximum_jerk_mps3,
            self.speed_limit_mps,
            self.minimum_horizon_seconds,
            self.sample_count,
        )
        if min(values) <= 0.0:
            raise ValueError("Smooth-trajectory limits must be positive.")


@dataclass(frozen=True)
class SmoothTrajectoryCommand:
    target_speed_mps: float
    target_acceleration_mps2: float
    predicted_terminal_position_m: float
    predicted_terminal_speed_mps: float
    maximum_absolute_acceleration_mps2: float
    maximum_absolute_jerk_mps3: float
    feasible_without_clipping: bool
    fallback_used: bool
    terminal_speed_projected: bool = False
    execution_mode: str = "quintic_exact"
    schema_version: str = SMOOTH_TRAJECTORY_SCHEMA


class QuinticLongitudinalPlanner:
    """Jerk-limited receding executor for an assigned entry slot.

    The learning policy chooses the slot and speed residual. This component is
    deterministic and only turns that contract into a bounded next-step speed.
    A feasible quintic is used exactly. Otherwise a cubic position/speed endpoint
    curve supplies the tracking reference and only the next acceleration/jerk
    command is bounded. The executor never rewrites the policy's terminal-speed
    preference, chooses vehicle order, or acts as a second RL agent.
    """

    def __init__(self, config: SmoothTrajectoryConfig | None = None) -> None:
        self.config = config or SmoothTrajectoryConfig()

    def command(
        self,
        *,
        distance_to_entry_m: float,
        current_speed_mps: float,
        current_acceleration_mps2: float,
        remaining_time_seconds: float,
        target_entry_speed_mps: float,
        minimum_horizon_seconds: float | None = None,
    ) -> SmoothTrajectoryCommand:
        values = (
            distance_to_entry_m,
            current_speed_mps,
            current_acceleration_mps2,
            remaining_time_seconds,
            target_entry_speed_mps,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Smooth-trajectory inputs must be finite.")
        if minimum_horizon_seconds is not None and (
            not math.isfinite(float(minimum_horizon_seconds))
            or float(minimum_horizon_seconds) <= 0.0
        ):
            raise ValueError("Smooth-trajectory minimum horizon must be positive.")
        distance = max(0.0, float(distance_to_entry_m))
        speed = max(0.0, float(current_speed_mps))
        acceleration = float(current_acceleration_mps2)
        target_speed = min(
            self.config.speed_limit_mps,
            max(0.0, float(target_entry_speed_mps)),
        )
        horizon = max(
            (
                self.config.minimum_horizon_seconds
                if minimum_horizon_seconds is None
                else float(minimum_horizon_seconds)
            ),
            float(remaining_time_seconds),
        )
        coefficients = self._coefficients(
            distance=distance,
            speed=speed,
            acceleration=acceleration,
            horizon=horizon,
            target_speed=target_speed,
        )
        sample_times = np.linspace(0.0, horizon, self.config.sample_count)
        positions, speeds, accelerations, jerks = self._evaluate(
            coefficients, sample_times
        )
        requested_contract_feasible = self._trajectory_is_feasible(
            speeds=speeds,
            accelerations=accelerations,
            jerks=jerks,
        )
        max_acceleration = float(np.max(np.abs(accelerations)))
        max_jerk = float(np.max(np.abs(jerks)))
        next_time = min(self.config.control_interval_seconds, horizon)
        _, next_speed_values, next_acceleration_values, _ = self._evaluate(
            coefficients, np.asarray([next_time], np.float64)
        )
        desired_acceleration = (
            float(next_acceleration_values[0])
            if requested_contract_feasible
            else self._cubic_tracking_acceleration(
                distance=distance,
                speed=speed,
                horizon=horizon,
                target_speed=target_speed,
                command_time=next_time,
            )
        )
        bounded_acceleration = min(
            self.config.maximum_acceleration_mps2,
            max(-self.config.maximum_deceleration_mps2, desired_acceleration),
        )
        jerk_delta = self.config.maximum_jerk_mps3 * next_time
        bounded_acceleration = min(
            acceleration + jerk_delta,
            max(acceleration - jerk_delta, bounded_acceleration),
        )
        bounded_acceleration = min(
            self.config.maximum_acceleration_mps2,
            max(-self.config.maximum_deceleration_mps2, bounded_acceleration),
        )
        bounded_speed = min(
            self.config.speed_limit_mps,
            max(0.0, speed + bounded_acceleration * next_time),
        )
        if requested_contract_feasible:
            bounded_speed = min(
                self.config.speed_limit_mps,
                max(0.0, float(next_speed_values[0])),
            )
        else:
            max_acceleration = max(abs(acceleration), abs(bounded_acceleration))
            max_jerk = abs(bounded_acceleration - acceleration) / next_time
        return SmoothTrajectoryCommand(
            target_speed_mps=bounded_speed,
            target_acceleration_mps2=bounded_acceleration,
            predicted_terminal_position_m=float(positions[-1]),
            predicted_terminal_speed_mps=float(speeds[-1]),
            maximum_absolute_acceleration_mps2=max_acceleration,
            maximum_absolute_jerk_mps3=max_jerk,
            feasible_without_clipping=requested_contract_feasible,
            fallback_used=not requested_contract_feasible,
            terminal_speed_projected=False,
            execution_mode=(
                "quintic_exact"
                if requested_contract_feasible
                else "jerk_limited_cubic_tracking"
            ),
        )

    def cubic_restart_terminal_speed(
        self,
        *,
        distance_to_entry_m: float,
        current_speed_mps: float,
        current_acceleration_mps2: float,
        remaining_time_seconds: float,
    ) -> float | None:
        """Return the free terminal speed of a feasible constant-jerk restart.

        A stopped vehicle can be only millimetres from SUMO's lane boundary.
        Fixing terminal position, speed, and acceleration then over-constrains a
        quintic even though a monotone cubic launch is physically feasible.  The
        cubic preserves the measured initial acceleration and exact entry
        position while leaving terminal acceleration and speed free.
        """

        values = (
            distance_to_entry_m,
            current_speed_mps,
            current_acceleration_mps2,
            remaining_time_seconds,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Cubic-restart inputs must be finite.")
        horizon = float(remaining_time_seconds)
        if horizon <= 0.0:
            raise ValueError("Cubic-restart horizon must be positive.")
        distance = max(0.0, float(distance_to_entry_m))
        speed = max(0.0, float(current_speed_mps))
        acceleration = float(current_acceleration_mps2)
        cubic = np.zeros(6, np.float64)
        cubic[1] = speed
        cubic[2] = 0.5 * acceleration
        cubic[3] = (
            distance
            - speed * horizon
            - 0.5 * acceleration * horizon * horizon
        ) / (horizon**3)
        sample_times = np.linspace(0.0, horizon, self.config.sample_count)
        positions, speeds, accelerations, jerks = self._evaluate(
            cubic, sample_times
        )
        if not self._trajectory_is_feasible(
            speeds=speeds,
            accelerations=accelerations,
            jerks=jerks,
        ):
            return None
        tolerance = 1.0e-6
        if (
            np.min(positions) < -tolerance
            or np.max(positions) > distance + tolerance
            or abs(float(positions[-1]) - distance) > tolerance
        ):
            return None
        return float(speeds[-1])

    @staticmethod
    def _cubic_tracking_acceleration(
        *,
        distance: float,
        speed: float,
        horizon: float,
        target_speed: float,
        command_time: float,
    ) -> float:
        """Track position and speed while leaving terminal acceleration free.

        A quintic additionally fixes both endpoint accelerations. When that
        over-constrained curve violates physical bounds, using its acceleration
        as a command can brake in the wrong direction. The cubic endpoint curve
        retains the assigned arrival position and speed but leaves terminal
        acceleration free; the caller then applies the actual acceleration and
        jerk bounds to its next command.
        """

        inverse_horizon = 1.0 / horizon
        quadratic = (
            3.0 * distance - (2.0 * speed + target_speed) * horizon
        ) * inverse_horizon**2
        cubic = (
            -2.0 * distance + (speed + target_speed) * horizon
        ) * inverse_horizon**3
        return 2.0 * quadratic + 6.0 * cubic * command_time

    def feasible_terminal_speed_interval(
        self,
        *,
        distance_to_entry_m: float,
        current_speed_mps: float,
        current_acceleration_mps2: float,
        remaining_time_seconds: float,
    ) -> tuple[float, float] | None:
        """Return terminal speeds satisfying all sampled trajectory bounds."""

        values = (
            distance_to_entry_m,
            current_speed_mps,
            current_acceleration_mps2,
            remaining_time_seconds,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Smooth-trajectory inputs must be finite.")
        distance = max(0.0, float(distance_to_entry_m))
        speed = max(0.0, float(current_speed_mps))
        acceleration = float(current_acceleration_mps2)
        horizon = max(
            self.config.minimum_horizon_seconds,
            float(remaining_time_seconds),
        )
        sample_times = np.linspace(0.0, horizon, self.config.sample_count)
        return self._feasible_terminal_speed_interval(
            distance=distance,
            speed=speed,
            acceleration=acceleration,
            horizon=horizon,
            sample_times=sample_times,
        )

    def _trajectory_is_feasible(
        self,
        *,
        speeds: np.ndarray,
        accelerations: np.ndarray,
        jerks: np.ndarray,
    ) -> bool:
        tolerance = 1.0e-6
        return bool(
            np.min(speeds) >= -tolerance
            and np.max(speeds) <= self.config.speed_limit_mps + tolerance
            and np.max(accelerations)
            <= self.config.maximum_acceleration_mps2 + tolerance
            and np.min(accelerations)
            >= -self.config.maximum_deceleration_mps2 - tolerance
            and np.max(np.abs(jerks))
            <= self.config.maximum_jerk_mps3 + tolerance
        )

    def _feasible_terminal_speed_interval(
        self,
        *,
        distance: float,
        speed: float,
        acceleration: float,
        horizon: float,
        sample_times: np.ndarray,
    ) -> tuple[float, float] | None:
        """Intersect sampled dynamic constraints in terminal-speed space.

        With the other boundary conditions fixed, every sampled speed,
        acceleration, and jerk is affine in terminal speed. Their hard bounds
        therefore define one interval. Projecting into that interval preserves
        the assigned arrival time instead of accumulating timing error through
        receding-horizon acceleration clipping.
        """

        zero = self._coefficients(
            distance=distance,
            speed=speed,
            acceleration=acceleration,
            horizon=horizon,
            target_speed=0.0,
        )
        unit = self._coefficients(
            distance=distance,
            speed=speed,
            acceleration=acceleration,
            horizon=horizon,
            target_speed=1.0,
        )
        _, zero_speeds, zero_accelerations, zero_jerks = self._evaluate(
            zero, sample_times
        )
        _, unit_speeds, unit_accelerations, unit_jerks = self._evaluate(
            unit, sample_times
        )
        lower = 0.0
        upper = float(self.config.speed_limit_mps)
        constraints = (
            (
                zero_speeds,
                unit_speeds - zero_speeds,
                0.0,
                self.config.speed_limit_mps,
            ),
            (
                zero_accelerations,
                unit_accelerations - zero_accelerations,
                -self.config.maximum_deceleration_mps2,
                self.config.maximum_acceleration_mps2,
            ),
            (
                zero_jerks,
                unit_jerks - zero_jerks,
                -self.config.maximum_jerk_mps3,
                self.config.maximum_jerk_mps3,
            ),
        )
        tolerance = 1.0e-9
        for offsets, slopes, minimum, maximum in constraints:
            for offset, slope in zip(offsets, slopes, strict=True):
                offset = float(offset)
                slope = float(slope)
                if abs(slope) <= tolerance:
                    if offset < minimum - tolerance or offset > maximum + tolerance:
                        return None
                    continue
                candidate_a = (minimum - offset) / slope
                candidate_b = (maximum - offset) / slope
                lower = max(lower, min(candidate_a, candidate_b))
                upper = min(upper, max(candidate_a, candidate_b))
                if lower > upper + tolerance:
                    return None
        return max(0.0, lower), min(self.config.speed_limit_mps, upper)

    @staticmethod
    def _coefficients(
        *,
        distance: float,
        speed: float,
        acceleration: float,
        horizon: float,
        target_speed: float,
    ) -> np.ndarray:
        coefficients = np.zeros(6, np.float64)
        coefficients[0] = 0.0
        coefficients[1] = speed
        coefficients[2] = 0.5 * acceleration
        matrix = np.asarray(
            (
                (horizon**3, horizon**4, horizon**5),
                (3.0 * horizon**2, 4.0 * horizon**3, 5.0 * horizon**4),
                (6.0 * horizon, 12.0 * horizon**2, 20.0 * horizon**3),
            ),
            np.float64,
        )
        target = np.asarray(
            (
                distance - speed * horizon - 0.5 * acceleration * horizon**2,
                target_speed - speed - acceleration * horizon,
                -acceleration,
            ),
            np.float64,
        )
        coefficients[3:] = np.linalg.solve(matrix, target)
        return coefficients

    @staticmethod
    def _evaluate(
        coefficients: np.ndarray, times: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        t = np.asarray(times, np.float64)
        c0, c1, c2, c3, c4, c5 = coefficients
        positions = c0 + c1 * t + c2 * t**2 + c3 * t**3 + c4 * t**4 + c5 * t**5
        speeds = c1 + 2 * c2 * t + 3 * c3 * t**2 + 4 * c4 * t**3 + 5 * c5 * t**4
        accelerations = 2 * c2 + 6 * c3 * t + 12 * c4 * t**2 + 20 * c5 * t**3
        jerks = 6 * c3 + 24 * c4 * t + 60 * c5 * t**2
        return positions, speeds, accelerations, jerks
