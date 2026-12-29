"""One-step braking certificate for a delayed, controllable upstream vehicle.

This certificate never authorizes junction entry. A new crossing certificate
is still required before the ordinary controller can release the vehicle.
"""
import math


def certified_hold(controller, vehicle, result, now):
    plan = result[0]
    if (vehicle.vehicle_type != 'ICV' or vehicle.inside
            or controller._committed(vehicle) or not plan.feasible):
        return False
    dt = float(controller.timing.vehicle_decision_interval)
    brake = float(controller.gap_config.plan_deceleration_mps2)
    distance = -float(vehicle.s) - 0.5
    speed = float(vehicle.speed)
    requested = float(plan.next_speed)
    if not all(math.isfinite(x) for x in (dt, brake, distance, speed, requested, plan.entry_time)):
        return False
    if dt <= 0 or brake <= 0 or min(speed, requested) < 0 or distance <= 0:
        return False
    if plan.entry_time <= now + dt:
        return False
    # Reserve a full decision step before braking. The second inequality
    # checks the next commanded state, using the larger speed for travel.
    current_stop = speed * dt + speed ** 2 / (2 * brake)
    next_stop = max(speed, requested) * dt + requested * dt + requested ** 2 / (2 * brake)
    return max(current_stop, next_stop) <= distance
