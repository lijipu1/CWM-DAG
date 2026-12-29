from __future__ import annotations

from dataclasses import dataclass
import math


JERK_LIMITED_S_CURVE_SCHEMA = "jerk_limited_arrival_s_curve_v2"
JERK_SETTLED_S_CURVE_SCHEMA = "jerk_settled_arrival_s_curve_v1"
STOP_HOLD_RESTART_SCHEMA = "jerk_limited_stop_hold_restart_v1"


@dataclass(frozen=True)
class JerkLimitedArrivalProfile:
    """A one- or two-transition speed profile with bounded jerk and acceleration."""

    start_time_seconds: float
    initial_speed_mps: float
    target_speed_mps: float
    coast_before_seconds: float
    jerk_ramp_seconds: float
    constant_acceleration_seconds: float
    coast_after_seconds: float
    signed_peak_acceleration_mps2: float
    maximum_jerk_mps3: float
    distance_m: float
    intermediate_speed_mps: float | None = None
    second_jerk_ramp_seconds: float = 0.0
    second_constant_acceleration_seconds: float = 0.0
    second_signed_peak_acceleration_mps2: float = 0.0
    schema_version: str = JERK_LIMITED_S_CURVE_SCHEMA

    def __post_init__(self) -> None:
        finite = (
            self.start_time_seconds,
            self.initial_speed_mps,
            self.target_speed_mps,
            self.coast_before_seconds,
            self.jerk_ramp_seconds,
            self.constant_acceleration_seconds,
            self.coast_after_seconds,
            self.signed_peak_acceleration_mps2,
            self.maximum_jerk_mps3,
            self.distance_m,
            self.second_jerk_ramp_seconds,
            self.second_constant_acceleration_seconds,
            self.second_signed_peak_acceleration_mps2,
        )
        if not all(math.isfinite(value) for value in finite):
            raise ValueError("S-curve profile values must be finite.")
        if self.intermediate_speed_mps is not None and not math.isfinite(
            self.intermediate_speed_mps
        ):
            raise ValueError("S-curve intermediate speed must be finite.")
        if min(
            self.start_time_seconds,
            self.initial_speed_mps,
            self.target_speed_mps,
            self.coast_before_seconds,
            self.jerk_ramp_seconds,
            self.constant_acceleration_seconds,
            self.coast_after_seconds,
            self.maximum_jerk_mps3,
            self.distance_m,
            self.second_jerk_ramp_seconds,
            self.second_constant_acceleration_seconds,
        ) < 0.0:
            raise ValueError("S-curve profile values must be non-negative.")
        if self.intermediate_speed_mps is not None and self.intermediate_speed_mps < 0:
            raise ValueError("S-curve intermediate speed must be non-negative.")
        if self.maximum_jerk_mps3 <= 0.0:
            raise ValueError("S-curve jerk limit must be positive.")
        if self.intermediate_speed_mps is None and (
            self.second_jerk_ramp_seconds > 0.0
            or self.second_constant_acceleration_seconds > 0.0
        ):
            raise ValueError("A second transition requires an intermediate speed.")

    @property
    def transition_seconds(self) -> float:
        return 2.0 * self.jerk_ramp_seconds + self.constant_acceleration_seconds

    @property
    def second_transition_seconds(self) -> float:
        return (
            2.0 * self.second_jerk_ramp_seconds
            + self.second_constant_acceleration_seconds
        )

    @property
    def duration_seconds(self) -> float:
        return (
            self.coast_before_seconds
            + self.transition_seconds
            + self.coast_after_seconds
            + self.second_transition_seconds
        )

    @property
    def arrival_time_seconds(self) -> float:
        return self.start_time_seconds + self.duration_seconds

    @property
    def control_start_time_seconds(self) -> float:
        return self.start_time_seconds + self.coast_before_seconds

    def speed_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        if elapsed <= self.coast_before_seconds:
            return self.initial_speed_mps
        transition_time = elapsed - self.coast_before_seconds
        first_target_speed = (
            self.target_speed_mps
            if self.intermediate_speed_mps is None
            else self.intermediate_speed_mps
        )
        if transition_time <= self.transition_seconds:
            return _transition_speed_at(
                initial_speed_mps=self.initial_speed_mps,
                elapsed_seconds=transition_time,
                jerk_ramp_seconds=self.jerk_ramp_seconds,
                constant_acceleration_seconds=self.constant_acceleration_seconds,
                signed_peak_acceleration_mps2=self.signed_peak_acceleration_mps2,
                maximum_jerk_mps3=self.maximum_jerk_mps3,
            )
        transition_time -= self.transition_seconds
        if transition_time <= self.coast_after_seconds:
            return first_target_speed
        transition_time -= self.coast_after_seconds
        if self.intermediate_speed_mps is None:
            return self.target_speed_mps
        return _transition_speed_at(
            initial_speed_mps=first_target_speed,
            elapsed_seconds=min(transition_time, self.second_transition_seconds),
            jerk_ramp_seconds=self.second_jerk_ramp_seconds,
            constant_acceleration_seconds=self.second_constant_acceleration_seconds,
            signed_peak_acceleration_mps2=self.second_signed_peak_acceleration_mps2,
            maximum_jerk_mps3=self.maximum_jerk_mps3,
        )

    def distance_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        coast_before = min(elapsed, self.coast_before_seconds)
        distance = self.initial_speed_mps * coast_before
        first_transition_time = min(
            self.transition_seconds,
            max(0.0, elapsed - self.coast_before_seconds),
        )
        distance += _transition_distance_at(
            initial_speed_mps=self.initial_speed_mps,
            elapsed_seconds=first_transition_time,
            jerk_ramp_seconds=self.jerk_ramp_seconds,
            constant_acceleration_seconds=self.constant_acceleration_seconds,
            signed_peak_acceleration_mps2=self.signed_peak_acceleration_mps2,
            maximum_jerk_mps3=self.maximum_jerk_mps3,
        )
        first_target_speed = (
            self.target_speed_mps
            if self.intermediate_speed_mps is None
            else self.intermediate_speed_mps
        )
        elapsed_after_first = max(
            0.0,
            elapsed - self.coast_before_seconds - self.transition_seconds,
        )
        middle_coast = min(self.coast_after_seconds, elapsed_after_first)
        distance += first_target_speed * middle_coast
        second_transition_time = min(
            self.second_transition_seconds,
            max(0.0, elapsed_after_first - self.coast_after_seconds),
        )
        if self.intermediate_speed_mps is not None:
            distance += _transition_distance_at(
                initial_speed_mps=first_target_speed,
                elapsed_seconds=second_transition_time,
                jerk_ramp_seconds=self.second_jerk_ramp_seconds,
                constant_acceleration_seconds=(
                    self.second_constant_acceleration_seconds
                ),
                signed_peak_acceleration_mps2=(
                    self.second_signed_peak_acceleration_mps2
                ),
                maximum_jerk_mps3=self.maximum_jerk_mps3,
            )
        return min(self.distance_m, max(0.0, distance))


@dataclass(frozen=True)
class JerkSettledArrivalProfile:
    """Jerk-continuous acceleration settling followed by an exact S-curve."""

    start_time_seconds: float
    initial_speed_mps: float
    initial_acceleration_mps2: float
    settling_jerk_mps3: float
    settling_duration_seconds: float
    settling_distance_m: float
    suffix: JerkLimitedArrivalProfile
    distance_m: float
    schema_version: str = JERK_SETTLED_S_CURVE_SCHEMA

    def __post_init__(self) -> None:
        values = (
            self.start_time_seconds,
            self.initial_speed_mps,
            self.initial_acceleration_mps2,
            self.settling_jerk_mps3,
            self.settling_duration_seconds,
            self.settling_distance_m,
            self.distance_m,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Settled S-curve profile values must be finite.")
        if min(
            self.start_time_seconds,
            self.initial_speed_mps,
            self.settling_duration_seconds,
            self.settling_distance_m,
            self.distance_m,
        ) < 0.0:
            raise ValueError("Settled S-curve profile values must be non-negative.")
        expected_suffix_start = self.start_time_seconds + self.settling_duration_seconds
        if abs(self.suffix.start_time_seconds - expected_suffix_start) > 1.0e-7:
            raise ValueError("Settled S-curve suffix start is inconsistent.")
        if abs(self.suffix.distance_m + self.settling_distance_m - self.distance_m) > 1e-5:
            raise ValueError("Settled S-curve distance is inconsistent.")

    @property
    def target_speed_mps(self) -> float:
        return self.suffix.target_speed_mps

    @property
    def duration_seconds(self) -> float:
        return self.settling_duration_seconds + self.suffix.duration_seconds

    @property
    def arrival_time_seconds(self) -> float:
        return self.start_time_seconds + self.duration_seconds

    @property
    def control_start_time_seconds(self) -> float:
        return self.start_time_seconds

    def speed_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        if elapsed <= self.settling_duration_seconds:
            return max(
                0.0,
                self.initial_speed_mps
                + self.initial_acceleration_mps2 * elapsed
                + 0.5 * self.settling_jerk_mps3 * elapsed**2,
            )
        return self.suffix.speed_at(simulation_time)

    def distance_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        if elapsed <= self.settling_duration_seconds:
            distance = (
                self.initial_speed_mps * elapsed
                + 0.5 * self.initial_acceleration_mps2 * elapsed**2
                + self.settling_jerk_mps3 * elapsed**3 / 6.0
            )
            return min(self.distance_m, max(0.0, distance))
        distance = self.settling_distance_m + self.suffix.distance_at(simulation_time)
        return min(self.distance_m, max(0.0, distance))


@dataclass(frozen=True)
class StopHoldRestartArrivalProfile:
    """Exact jerk-bounded stop followed by a delayed restart trajectory.

    The ordinary two-transition profile deliberately keeps a positive speed.
    A delayed safe slot can instead require a rolling vehicle to finish a
    physically unavoidable stop before it accelerates through the stop line.
    This profile makes that action atomic: the braking prefix, stationary hold,
    and exact restart suffix are one endpoint-checked trajectory.
    """

    start_time_seconds: float
    initial_speed_mps: float
    initial_acceleration_mps2: float
    braking_segment_durations_seconds: tuple[float, ...]
    braking_segment_jerks_mps3: tuple[float, ...]
    braking_distance_m: float
    suffix: JerkLimitedArrivalProfile
    distance_m: float
    schema_version: str = STOP_HOLD_RESTART_SCHEMA

    def __post_init__(self) -> None:
        values = (
            self.start_time_seconds,
            self.initial_speed_mps,
            self.initial_acceleration_mps2,
            self.braking_distance_m,
            self.distance_m,
        )
        if not all(math.isfinite(float(value)) for value in values):
            raise ValueError("Stop/restart profile values must be finite.")
        if min(
            self.start_time_seconds,
            self.initial_speed_mps,
            self.braking_distance_m,
            self.distance_m,
        ) < 0.0:
            raise ValueError("Stop/restart profile values must be non-negative.")
        if (
            not self.braking_segment_durations_seconds
            or len(self.braking_segment_durations_seconds)
            != len(self.braking_segment_jerks_mps3)
        ):
            raise ValueError("Stop/restart braking segments are inconsistent.")
        segment_values = (
            *self.braking_segment_durations_seconds,
            *self.braking_segment_jerks_mps3,
        )
        if not all(math.isfinite(float(value)) for value in segment_values):
            raise ValueError("Stop/restart braking segments must be finite.")
        if min(self.braking_segment_durations_seconds) < 0.0:
            raise ValueError("Stop/restart segment durations must be non-negative.")
        expected_suffix_start = self.start_time_seconds + self.braking_duration_seconds
        if abs(self.suffix.start_time_seconds - expected_suffix_start) > 1.0e-7:
            raise ValueError("Stop/restart suffix start is inconsistent.")
        if abs(self.suffix.initial_speed_mps) > 1.0e-7:
            raise ValueError("Stop/restart suffix must start from rest.")
        if abs(self.suffix.distance_m + self.braking_distance_m - self.distance_m) > 1e-5:
            raise ValueError("Stop/restart distance is inconsistent.")

    @property
    def target_speed_mps(self) -> float:
        return self.suffix.target_speed_mps

    @property
    def braking_duration_seconds(self) -> float:
        return sum(self.braking_segment_durations_seconds)

    @property
    def duration_seconds(self) -> float:
        return self.braking_duration_seconds + self.suffix.duration_seconds

    @property
    def arrival_time_seconds(self) -> float:
        return self.start_time_seconds + self.duration_seconds

    @property
    def control_start_time_seconds(self) -> float:
        return self.start_time_seconds

    def speed_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        if elapsed >= self.braking_duration_seconds:
            return self.suffix.speed_at(simulation_time)
        _, speed, _ = _integrate_constant_jerk_segments(
            elapsed_seconds=elapsed,
            initial_speed_mps=self.initial_speed_mps,
            initial_acceleration_mps2=self.initial_acceleration_mps2,
            durations_seconds=self.braking_segment_durations_seconds,
            jerks_mps3=self.braking_segment_jerks_mps3,
        )
        return max(0.0, speed)

    def distance_at(self, simulation_time: float) -> float:
        elapsed = min(
            self.duration_seconds,
            max(0.0, float(simulation_time) - self.start_time_seconds),
        )
        if elapsed < self.braking_duration_seconds:
            distance, _, _ = _integrate_constant_jerk_segments(
                elapsed_seconds=elapsed,
                initial_speed_mps=self.initial_speed_mps,
                initial_acceleration_mps2=self.initial_acceleration_mps2,
                durations_seconds=self.braking_segment_durations_seconds,
                jerks_mps3=self.braking_segment_jerks_mps3,
            )
        else:
            distance = self.braking_distance_m + self.suffix.distance_at(
                simulation_time
            )
        return min(self.distance_m, max(0.0, distance))


ArrivalProfile = (
    JerkLimitedArrivalProfile
    | JerkSettledArrivalProfile
    | StopHoldRestartArrivalProfile
)


def minimum_jerk_limited_arrival_duration(
    *,
    distance_m: float,
    initial_speed_mps: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> float | None:
    """Return the fastest coast/S-curve arrival duration for a terminal speed."""

    values = (
        distance_m,
        initial_speed_mps,
        target_speed_mps,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("S-curve arrival inputs must be finite.")
    distance = max(0.0, float(distance_m))
    initial_speed = max(0.0, float(initial_speed_mps))
    target_speed = max(0.0, float(target_speed_mps))
    if min(
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
    ) <= 0.0:
        raise ValueError("S-curve dynamic limits must be positive.")
    if distance <= 1.0e-9:
        return 0.0
    if max(initial_speed, target_speed) <= 1.0e-9:
        return None
    transition = _speed_transition(
        initial_speed_mps=initial_speed,
        target_speed_mps=target_speed,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        maximum_deceleration_mps2=maximum_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
    )
    transition_seconds, transition_distance, _, _ = transition
    if transition_distance > distance + 1.0e-6:
        return None
    remaining_distance = max(0.0, distance - transition_distance)
    fastest_coast_speed = max(initial_speed, target_speed)
    return transition_seconds + remaining_distance / fastest_coast_speed


def build_jerk_limited_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    initial_acceleration_tolerance_mps2: float = 0.25,
) -> JerkLimitedArrivalProfile | None:
    """Build an exact non-stopping arrival profile, or return ``None``."""

    values = (
        start_time_seconds,
        duration_seconds,
        distance_m,
        initial_speed_mps,
        initial_acceleration_mps2,
        target_speed_mps,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
        initial_acceleration_tolerance_mps2,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("S-curve profile inputs must be finite.")
    if min(
        duration_seconds,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
        initial_acceleration_tolerance_mps2,
    ) <= 0.0:
        raise ValueError("S-curve profile bounds must be positive.")
    if abs(float(initial_acceleration_mps2)) > initial_acceleration_tolerance_mps2:
        return None
    duration = float(duration_seconds)
    distance = max(0.0, float(distance_m))
    initial_speed = max(0.0, float(initial_speed_mps))
    target_speed = max(0.0, float(target_speed_mps))
    transition_seconds, transition_distance, ramp, constant = _speed_transition(
        initial_speed_mps=initial_speed,
        target_speed_mps=target_speed,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        maximum_deceleration_mps2=maximum_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
    )
    remaining_time = duration - transition_seconds
    remaining_distance = distance - transition_distance
    tolerance = 1.0e-5
    if remaining_time < -tolerance or remaining_distance < -tolerance:
        return None
    remaining_time = max(0.0, remaining_time)
    remaining_distance = max(0.0, remaining_distance)
    speed_delta = initial_speed - target_speed
    if abs(speed_delta) <= 1.0e-9:
        if abs(remaining_distance - initial_speed * remaining_time) > 1.0e-4:
            return _build_two_transition_profile(
                start_time_seconds=start_time_seconds,
                duration_seconds=duration,
                distance_m=distance,
                initial_speed_mps=initial_speed,
                target_speed_mps=target_speed,
                maximum_acceleration_mps2=maximum_acceleration_mps2,
                maximum_deceleration_mps2=maximum_deceleration_mps2,
                maximum_jerk_mps3=maximum_jerk_mps3,
            )
        coast_before = remaining_time
        coast_after = 0.0
    else:
        coast_before = (
            remaining_distance - target_speed * remaining_time
        ) / speed_delta
        coast_after = remaining_time - coast_before
        # A negative coast is not an exact profile.  The former 1e-5 s
        # tolerance admitted values just below zero and then clamped them,
        # changing the constructed duration by the same amount.  Feasible-set
        # boundary searches can hit that point exactly, so only absorb
        # machine-scale noise and otherwise try the two-transition family.
        if coast_before < -1.0e-8 or coast_after < -1.0e-8:
            return _build_two_transition_profile(
                start_time_seconds=start_time_seconds,
                duration_seconds=duration,
                distance_m=distance,
                initial_speed_mps=initial_speed,
                target_speed_mps=target_speed,
                maximum_acceleration_mps2=maximum_acceleration_mps2,
                maximum_deceleration_mps2=maximum_deceleration_mps2,
                maximum_jerk_mps3=maximum_jerk_mps3,
            )
        coast_before = max(0.0, coast_before)
        coast_after = max(0.0, coast_after)
    direction = 0.0
    if target_speed > initial_speed:
        direction = 1.0
    elif target_speed < initial_speed:
        direction = -1.0
    peak = float(maximum_jerk_mps3) * ramp
    profile = JerkLimitedArrivalProfile(
        start_time_seconds=max(0.0, float(start_time_seconds)),
        initial_speed_mps=initial_speed,
        target_speed_mps=target_speed,
        coast_before_seconds=coast_before,
        jerk_ramp_seconds=ramp,
        constant_acceleration_seconds=constant,
        coast_after_seconds=coast_after,
        signed_peak_acceleration_mps2=direction * peak,
        maximum_jerk_mps3=float(maximum_jerk_mps3),
        distance_m=distance,
    )
    if abs(profile.arrival_time_seconds - (start_time_seconds + duration)) > 1.0e-5:
        return None
    return profile


def build_jerk_continuous_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    zero_acceleration_tolerance_mps2: float = 1.0e-6,
    maximum_initial_deceleration_mps2: float | None = None,
) -> ArrivalProfile | None:
    """Build an exact profile from a live non-zero acceleration state.

    The first segment applies the maximum opposing jerk until acceleration is
    exactly zero.  The remaining state is then solved by the same exact
    S-curve family used for initial free-flow plans.  This makes a provisional
    replan atomic without pretending that its measured acceleration vanished
    at the control boundary.
    """

    values = (
        start_time_seconds,
        duration_seconds,
        distance_m,
        initial_speed_mps,
        initial_acceleration_mps2,
        target_speed_mps,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
        zero_acceleration_tolerance_mps2,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Jerk-continuous arrival inputs must be finite.")
    if min(
        duration_seconds,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
        zero_acceleration_tolerance_mps2,
    ) <= 0.0:
        raise ValueError("Jerk-continuous arrival bounds must be positive.")
    recoverable_deceleration = (
        float(maximum_deceleration_mps2)
        if maximum_initial_deceleration_mps2 is None
        else float(maximum_initial_deceleration_mps2)
    )
    if (
        not math.isfinite(recoverable_deceleration)
        or recoverable_deceleration < float(maximum_deceleration_mps2)
    ):
        raise ValueError(
            "Initial deceleration recovery bound must cover the trajectory bound."
        )
    acceleration = float(initial_acceleration_mps2)
    if (
        acceleration > float(maximum_acceleration_mps2) + 1.0e-9
        or acceleration < -recoverable_deceleration - 1.0e-9
    ):
        return None
    if abs(acceleration) <= float(zero_acceleration_tolerance_mps2):
        return build_jerk_limited_arrival_profile(
            start_time_seconds=start_time_seconds,
            duration_seconds=duration_seconds,
            distance_m=distance_m,
            initial_speed_mps=initial_speed_mps,
            initial_acceleration_mps2=0.0,
            target_speed_mps=target_speed_mps,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=maximum_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )

    settling_jerk = -math.copysign(float(maximum_jerk_mps3), acceleration)
    settling_duration = abs(acceleration) / float(maximum_jerk_mps3)
    duration = float(duration_seconds)
    if settling_duration >= duration - 1.0e-9:
        return None
    initial_speed = max(0.0, float(initial_speed_mps))
    settled_speed = (
        initial_speed
        + acceleration * settling_duration
        + 0.5 * settling_jerk * settling_duration**2
    )
    settling_distance = (
        initial_speed * settling_duration
        + 0.5 * acceleration * settling_duration**2
        + settling_jerk * settling_duration**3 / 6.0
    )
    distance = max(0.0, float(distance_m))
    if settled_speed < -1.0e-9 or settling_distance < -1.0e-9:
        return None
    remaining_distance = distance - settling_distance
    if remaining_distance <= 1.0e-9:
        return None
    suffix = build_jerk_limited_arrival_profile(
        start_time_seconds=float(start_time_seconds) + settling_duration,
        duration_seconds=duration - settling_duration,
        distance_m=remaining_distance,
        initial_speed_mps=max(0.0, settled_speed),
        initial_acceleration_mps2=0.0,
        target_speed_mps=target_speed_mps,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        maximum_deceleration_mps2=maximum_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
    )
    if suffix is None:
        return None
    profile = JerkSettledArrivalProfile(
        start_time_seconds=max(0.0, float(start_time_seconds)),
        initial_speed_mps=initial_speed,
        initial_acceleration_mps2=acceleration,
        settling_jerk_mps3=settling_jerk,
        settling_duration_seconds=settling_duration,
        settling_distance_m=max(0.0, settling_distance),
        suffix=suffix,
        distance_m=distance,
    )
    if (
        abs(profile.arrival_time_seconds - (start_time_seconds + duration)) > 1e-6
        or abs(profile.distance_at(profile.arrival_time_seconds) - distance) > 1e-5
    ):
        return None
    return profile


def build_stop_hold_restart_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> StopHoldRestartArrivalProfile | None:
    """Build an exact rolling-stop/restart profile for a delayed safe slot.

    The braking prefix is the minimum-time monotone stop under the supplied
    acceleration and jerk bounds. Its zero-speed endpoint then starts the
    ordinary exact S-curve family; a zero-speed coast in that suffix represents
    the hold. Returning ``None`` means this complete contract cannot fit the
    available distance and time.
    """

    values = (
        start_time_seconds,
        duration_seconds,
        distance_m,
        initial_speed_mps,
        initial_acceleration_mps2,
        target_speed_mps,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
    )
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Stop/restart arrival inputs must be finite.")
    if min(
        duration_seconds,
        maximum_acceleration_mps2,
        maximum_deceleration_mps2,
        maximum_jerk_mps3,
    ) <= 0.0:
        raise ValueError("Stop/restart dynamic bounds must be positive.")
    initial_speed = max(0.0, float(initial_speed_mps))
    initial_acceleration = float(initial_acceleration_mps2)
    maximum_acceleration = float(maximum_acceleration_mps2)
    maximum_deceleration = float(maximum_deceleration_mps2)
    maximum_jerk = float(maximum_jerk_mps3)
    if (
        initial_speed <= 1.0e-6
        or initial_acceleration > maximum_acceleration + 1.0e-9
        or initial_acceleration < -maximum_deceleration - 1.0e-9
    ):
        return None

    # Ramp toward a negative peak acceleration, optionally hold it, and ramp
    # back to zero. Solving the velocity integral gives the triangular peak;
    # when it exceeds the deceleration bound, the remaining velocity is removed
    # by the constant-deceleration middle segment.
    triangular_peak = math.sqrt(
        maximum_jerk * initial_speed + 0.5 * initial_acceleration**2
    )
    peak_deceleration = min(maximum_deceleration, triangular_peak)
    if peak_deceleration <= 1.0e-12:
        return None
    if peak_deceleration + 1.0e-9 < -initial_acceleration:
        # The current deceleration cannot be relaxed to zero before speed does.
        return None
    first_ramp = (initial_acceleration + peak_deceleration) / maximum_jerk
    if first_ramp < -1.0e-9:
        return None
    # At the boundary where the measured deceleration already equals the
    # triangular stopping peak, roundoff can make the zero-length first ramp
    # very slightly negative. Normalize numerical zero before constructing the
    # atomic profile; genuinely negative durations remain infeasible above.
    first_ramp = max(0.0, first_ramp)
    last_ramp = peak_deceleration / maximum_jerk
    ramp_velocity_delta = (
        initial_acceleration**2 - 2.0 * peak_deceleration**2
    ) / (2.0 * maximum_jerk)
    remaining_speed = initial_speed + ramp_velocity_delta
    if remaining_speed < -1.0e-7:
        return None
    constant_deceleration = max(0.0, remaining_speed) / peak_deceleration
    durations = (first_ramp, constant_deceleration, last_ramp)
    jerks = (-maximum_jerk, 0.0, maximum_jerk)
    braking_duration = sum(durations)
    braking_distance, stopped_speed, stopped_acceleration = (
        _integrate_constant_jerk_segments(
            elapsed_seconds=braking_duration,
            initial_speed_mps=initial_speed,
            initial_acceleration_mps2=initial_acceleration,
            durations_seconds=durations,
            jerks_mps3=jerks,
        )
    )
    distance = max(0.0, float(distance_m))
    remaining_distance = distance - braking_distance
    remaining_duration = float(duration_seconds) - braking_duration
    if (
        abs(stopped_speed) > 1.0e-6
        or abs(stopped_acceleration) > 1.0e-6
        or braking_distance < -1.0e-9
        or remaining_distance <= 1.0e-6
        or remaining_duration <= 1.0e-6
    ):
        return None
    suffix = build_jerk_limited_arrival_profile(
        start_time_seconds=float(start_time_seconds) + braking_duration,
        duration_seconds=remaining_duration,
        distance_m=remaining_distance,
        initial_speed_mps=0.0,
        initial_acceleration_mps2=0.0,
        target_speed_mps=target_speed_mps,
        maximum_acceleration_mps2=maximum_acceleration,
        maximum_deceleration_mps2=maximum_deceleration,
        maximum_jerk_mps3=maximum_jerk,
    )
    if suffix is None:
        return None
    profile = StopHoldRestartArrivalProfile(
        start_time_seconds=max(0.0, float(start_time_seconds)),
        initial_speed_mps=initial_speed,
        initial_acceleration_mps2=initial_acceleration,
        braking_segment_durations_seconds=durations,
        braking_segment_jerks_mps3=jerks,
        braking_distance_m=max(0.0, braking_distance),
        suffix=suffix,
        distance_m=distance,
    )
    if (
        abs(profile.arrival_time_seconds - (start_time_seconds + duration_seconds))
        > 1.0e-6
        or abs(profile.distance_at(profile.arrival_time_seconds) - distance) > 1.0e-5
        or abs(profile.speed_at(profile.arrival_time_seconds) - target_speed_mps)
        > 1.0e-5
    ):
        return None
    return profile


def build_jerk_continuous_or_stop_restart_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    maximum_initial_deceleration_mps2: float | None = None,
) -> ArrivalProfile | None:
    """Prefer a non-stopping profile, then admit an exact stop/restart."""

    profile = build_jerk_continuous_arrival_profile(
        start_time_seconds=start_time_seconds,
        duration_seconds=duration_seconds,
        distance_m=distance_m,
        initial_speed_mps=initial_speed_mps,
        initial_acceleration_mps2=initial_acceleration_mps2,
        target_speed_mps=target_speed_mps,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        maximum_deceleration_mps2=maximum_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
        maximum_initial_deceleration_mps2=maximum_initial_deceleration_mps2,
    )
    if profile is not None:
        return profile
    return build_stop_hold_restart_arrival_profile(
        start_time_seconds=start_time_seconds,
        duration_seconds=duration_seconds,
        distance_m=distance_m,
        initial_speed_mps=initial_speed_mps,
        initial_acceleration_mps2=initial_acceleration_mps2,
        target_speed_mps=target_speed_mps,
        maximum_acceleration_mps2=maximum_acceleration_mps2,
        maximum_deceleration_mps2=maximum_deceleration_mps2,
        maximum_jerk_mps3=maximum_jerk_mps3,
    )


def fastest_feasible_jerk_limited_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    maximum_target_speed_mps: float,
    minimum_target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    search_interval_count: int = 32,
    refinement_count: int = 32,
    allow_stop_restart: bool = False,
    maximum_initial_deceleration_mps2: float | None = None,
) -> ArrivalProfile | None:
    """Return the fastest exactly executable terminal-speed profile.

    A delayed reservation can make the free-flow terminal speed unreachable
    even though a lower rolling speed remains feasible.  The EFSS decoder uses
    this search before the learned residual is applied, so zero residual means
    the fastest member of the physical feasible set instead of an infeasible
    target that the live actuator must later clip.
    """

    bounds = (maximum_target_speed_mps, minimum_target_speed_mps)
    if not all(math.isfinite(float(value)) for value in bounds):
        raise ValueError("S-curve terminal-speed bounds must be finite.")
    maximum_target = max(0.0, float(maximum_target_speed_mps))
    minimum_target = max(0.0, float(minimum_target_speed_mps))
    if minimum_target > maximum_target + 1.0e-9:
        raise ValueError("S-curve minimum terminal speed exceeds its maximum.")
    if search_interval_count <= 0 or refinement_count <= 0:
        raise ValueError("S-curve feasible-speed search counts must be positive.")

    def build(target_speed: float) -> ArrivalProfile | None:
        builder = (
            build_jerk_continuous_or_stop_restart_arrival_profile
            if allow_stop_restart
            else build_jerk_continuous_arrival_profile
        )
        return builder(
            start_time_seconds=start_time_seconds,
            duration_seconds=duration_seconds,
            distance_m=distance_m,
            initial_speed_mps=initial_speed_mps,
            initial_acceleration_mps2=initial_acceleration_mps2,
            target_speed_mps=target_speed,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=maximum_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
            maximum_initial_deceleration_mps2=(
                maximum_initial_deceleration_mps2
            ),
        )

    maximum_profile = build(maximum_target)
    if maximum_profile is not None:
        return maximum_profile
    if maximum_target - minimum_target <= 1.0e-9:
        return None

    infeasible_upper = maximum_target
    span = maximum_target - minimum_target
    for index in range(1, search_interval_count + 1):
        candidate_speed = maximum_target - span * index / search_interval_count
        candidate_profile = build(candidate_speed)
        if candidate_profile is None:
            infeasible_upper = candidate_speed
            continue

        feasible_lower = candidate_speed
        best_profile = candidate_profile
        for _ in range(refinement_count):
            midpoint = 0.5 * (feasible_lower + infeasible_upper)
            midpoint_profile = build(midpoint)
            if midpoint_profile is None:
                infeasible_upper = midpoint
            else:
                feasible_lower = midpoint
                best_profile = midpoint_profile
        return best_profile
    return None


def slowest_feasible_jerk_limited_arrival_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    maximum_target_speed_mps: float,
    minimum_target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
    search_interval_count: int = 32,
    refinement_count: int = 32,
    allow_stop_restart: bool = False,
    maximum_initial_deceleration_mps2: float | None = None,
) -> ArrivalProfile | None:
    """Return the slowest exactly executable terminal-speed profile.

    Together with :func:`fastest_feasible_jerk_limited_arrival_profile`, this
    gives the rolling controller a physical terminal-speed interval at one
    arrival time.  A learned residual can then be decoded inside that interval
    instead of proposing an absolute speed that the safety layer must rewrite.
    """

    bounds = (maximum_target_speed_mps, minimum_target_speed_mps)
    if not all(math.isfinite(float(value)) for value in bounds):
        raise ValueError("S-curve terminal-speed bounds must be finite.")
    maximum_target = max(0.0, float(maximum_target_speed_mps))
    minimum_target = max(0.0, float(minimum_target_speed_mps))
    if minimum_target > maximum_target + 1.0e-9:
        raise ValueError("S-curve minimum terminal speed exceeds its maximum.")
    if search_interval_count <= 0 or refinement_count <= 0:
        raise ValueError("S-curve feasible-speed search counts must be positive.")

    def build(target_speed: float) -> ArrivalProfile | None:
        builder = (
            build_jerk_continuous_or_stop_restart_arrival_profile
            if allow_stop_restart
            else build_jerk_continuous_arrival_profile
        )
        return builder(
            start_time_seconds=start_time_seconds,
            duration_seconds=duration_seconds,
            distance_m=distance_m,
            initial_speed_mps=initial_speed_mps,
            initial_acceleration_mps2=initial_acceleration_mps2,
            target_speed_mps=target_speed,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=maximum_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
            maximum_initial_deceleration_mps2=(
                maximum_initial_deceleration_mps2
            ),
        )

    minimum_profile = build(minimum_target)
    if minimum_profile is not None:
        return minimum_profile
    if maximum_target - minimum_target <= 1.0e-9:
        return None

    infeasible_lower = minimum_target
    span = maximum_target - minimum_target
    for index in range(1, search_interval_count + 1):
        candidate_speed = minimum_target + span * index / search_interval_count
        candidate_profile = build(candidate_speed)
        if candidate_profile is None:
            infeasible_lower = candidate_speed
            continue

        feasible_upper = candidate_speed
        best_profile = candidate_profile
        for _ in range(refinement_count):
            midpoint = 0.5 * (infeasible_lower + feasible_upper)
            midpoint_profile = build(midpoint)
            if midpoint_profile is None:
                infeasible_lower = midpoint
            else:
                feasible_upper = midpoint
                best_profile = midpoint_profile
        return best_profile
    return None


def _build_two_transition_profile(
    *,
    start_time_seconds: float,
    duration_seconds: float,
    distance_m: float,
    initial_speed_mps: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> JerkLimitedArrivalProfile | None:
    """Fit an exact decelerate-coast-accelerate profile for a delayed slot."""

    upper_speed = min(initial_speed_mps, target_speed_mps)
    if upper_speed <= 1.0e-6:
        return None

    def candidate(speed: float) -> tuple[float, float, tuple[float, ...], tuple[float, ...]]:
        first = _speed_transition(
            initial_speed_mps=initial_speed_mps,
            target_speed_mps=speed,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=maximum_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        second = _speed_transition(
            initial_speed_mps=speed,
            target_speed_mps=target_speed_mps,
            maximum_acceleration_mps2=maximum_acceleration_mps2,
            maximum_deceleration_mps2=maximum_deceleration_mps2,
            maximum_jerk_mps3=maximum_jerk_mps3,
        )
        transition_time = first[0] + second[0]
        coast_time = duration_seconds - transition_time
        profile_distance = first[1] + second[1] + speed * max(0.0, coast_time)
        return profile_distance, coast_time, first, second

    upper_distance, upper_coast, _, _ = candidate(upper_speed)
    if upper_coast < -1.0e-8 or distance_m >= upper_distance - 1.0e-6:
        return None

    minimum_speed = 1.0e-3
    _, minimum_coast, _, _ = candidate(minimum_speed)
    if minimum_coast < 0.0:
        lower = minimum_speed
        upper = upper_speed
        for _ in range(80):
            midpoint = 0.5 * (lower + upper)
            if candidate(midpoint)[1] >= 0.0:
                upper = midpoint
            else:
                lower = midpoint
        minimum_speed = upper
    lower_distance, lower_coast, _, _ = candidate(minimum_speed)
    if lower_coast < -1.0e-7 or distance_m < lower_distance - 1.0e-5:
        return None

    lower = minimum_speed
    upper = upper_speed
    for _ in range(80):
        midpoint = 0.5 * (lower + upper)
        midpoint_distance = candidate(midpoint)[0]
        if midpoint_distance < distance_m:
            lower = midpoint
        else:
            upper = midpoint
    intermediate_speed = 0.5 * (lower + upper)
    fitted_distance, coast_time, first, second = candidate(intermediate_speed)
    if coast_time < -1.0e-7 or abs(fitted_distance - distance_m) > 1.0e-4:
        return None
    first_ramp, first_constant = first[2], first[3]
    second_ramp, second_constant = second[2], second[3]
    first_direction = -1.0 if intermediate_speed < initial_speed_mps else 1.0
    second_direction = 1.0 if target_speed_mps > intermediate_speed else -1.0
    return JerkLimitedArrivalProfile(
        start_time_seconds=max(0.0, float(start_time_seconds)),
        initial_speed_mps=initial_speed_mps,
        target_speed_mps=target_speed_mps,
        coast_before_seconds=0.0,
        jerk_ramp_seconds=first_ramp,
        constant_acceleration_seconds=first_constant,
        coast_after_seconds=max(0.0, coast_time),
        signed_peak_acceleration_mps2=(
            first_direction * maximum_jerk_mps3 * first_ramp
        ),
        maximum_jerk_mps3=maximum_jerk_mps3,
        distance_m=distance_m,
        intermediate_speed_mps=intermediate_speed,
        second_jerk_ramp_seconds=second_ramp,
        second_constant_acceleration_seconds=second_constant,
        second_signed_peak_acceleration_mps2=(
            second_direction * maximum_jerk_mps3 * second_ramp
        ),
    )


def _integrate_constant_jerk_segments(
    *,
    elapsed_seconds: float,
    initial_speed_mps: float,
    initial_acceleration_mps2: float,
    durations_seconds: tuple[float, ...],
    jerks_mps3: tuple[float, ...],
) -> tuple[float, float, float]:
    """Integrate a bounded piecewise-constant-jerk longitudinal prefix."""

    if len(durations_seconds) != len(jerks_mps3):
        raise ValueError("Constant-jerk segment arrays must have equal length.")
    remaining = max(0.0, float(elapsed_seconds))
    distance = 0.0
    speed = float(initial_speed_mps)
    acceleration = float(initial_acceleration_mps2)
    for duration, jerk in zip(durations_seconds, jerks_mps3, strict=True):
        segment_time = min(remaining, max(0.0, float(duration)))
        jerk = float(jerk)
        distance += (
            speed * segment_time
            + 0.5 * acceleration * segment_time**2
            + jerk * segment_time**3 / 6.0
        )
        speed += acceleration * segment_time + 0.5 * jerk * segment_time**2
        acceleration += jerk * segment_time
        remaining -= segment_time
        if remaining <= 1.0e-12:
            break
    return distance, speed, acceleration


def _transition_speed_at(
    *,
    initial_speed_mps: float,
    elapsed_seconds: float,
    jerk_ramp_seconds: float,
    constant_acceleration_seconds: float,
    signed_peak_acceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> float:
    elapsed = max(0.0, float(elapsed_seconds))
    direction = 1.0 if signed_peak_acceleration_mps2 >= 0.0 else -1.0
    peak = abs(signed_peak_acceleration_mps2)
    ramp = jerk_ramp_seconds
    constant = constant_acceleration_seconds
    if elapsed <= ramp:
        delta_speed = direction * 0.5 * maximum_jerk_mps3 * elapsed**2
        return max(0.0, initial_speed_mps + delta_speed)
    first_ramp_delta = 0.5 * peak * ramp
    if elapsed <= ramp + constant:
        delta_speed = first_ramp_delta + peak * (elapsed - ramp)
        return max(0.0, initial_speed_mps + direction * delta_speed)
    final_ramp_time = min(ramp, elapsed - ramp - constant)
    delta_speed = (
        first_ramp_delta
        + peak * constant
        + peak * final_ramp_time
        - 0.5 * maximum_jerk_mps3 * final_ramp_time**2
    )
    return max(0.0, initial_speed_mps + direction * delta_speed)


def _transition_distance_at(
    *,
    initial_speed_mps: float,
    elapsed_seconds: float,
    jerk_ramp_seconds: float,
    constant_acceleration_seconds: float,
    signed_peak_acceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> float:
    elapsed = max(0.0, float(elapsed_seconds))
    direction = 1.0 if signed_peak_acceleration_mps2 >= 0.0 else -1.0
    peak = abs(signed_peak_acceleration_mps2)
    ramp = jerk_ramp_seconds
    constant = constant_acceleration_seconds
    first_ramp_time = min(elapsed, ramp)
    distance = (
        initial_speed_mps * first_ramp_time
        + direction * maximum_jerk_mps3 * first_ramp_time**3 / 6.0
    )
    first_ramp_speed = initial_speed_mps + (
        direction * 0.5 * maximum_jerk_mps3 * ramp**2
    )
    constant_time = min(constant, max(0.0, elapsed - ramp))
    distance += (
        first_ramp_speed * constant_time
        + direction * 0.5 * peak * constant_time**2
    )
    final_ramp_speed = first_ramp_speed + direction * peak * constant
    final_ramp_time = min(ramp, max(0.0, elapsed - ramp - constant))
    distance += (
        final_ramp_speed * final_ramp_time
        + direction * 0.5 * peak * final_ramp_time**2
        - direction * maximum_jerk_mps3 * final_ramp_time**3 / 6.0
    )
    return distance


def _speed_transition(
    *,
    initial_speed_mps: float,
    target_speed_mps: float,
    maximum_acceleration_mps2: float,
    maximum_deceleration_mps2: float,
    maximum_jerk_mps3: float,
) -> tuple[float, float, float, float]:
    speed_change = abs(float(target_speed_mps) - float(initial_speed_mps))
    if speed_change <= 1.0e-9:
        return 0.0, 0.0, 0.0, 0.0
    acceleration_limit = (
        float(maximum_acceleration_mps2)
        if target_speed_mps > initial_speed_mps
        else float(maximum_deceleration_mps2)
    )
    jerk = float(maximum_jerk_mps3)
    triangular_limit = acceleration_limit**2 / jerk
    if speed_change <= triangular_limit:
        ramp = math.sqrt(speed_change / jerk)
        constant = 0.0
    else:
        ramp = acceleration_limit / jerk
        constant = speed_change / acceleration_limit - ramp
    transition_seconds = 2.0 * ramp + constant
    transition_distance = (
        0.5
        * (float(initial_speed_mps) + float(target_speed_mps))
        * transition_seconds
    )
    return transition_seconds, transition_distance, ramp, constant
