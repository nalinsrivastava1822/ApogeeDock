from __future__ import annotations

import math
import numpy as np


def clamp_thrust(accel_cmd: np.ndarray, max_accel: float) -> tuple[np.ndarray, bool]:
    """Clamp acceleration command per-axis magnitude to thruster limit."""
    saturated = bool(np.any(np.abs(accel_cmd) > max_accel + 1e-12))
    clamped = np.clip(accel_cmd, -max_accel, max_accel)
    return clamped, saturated


def evaluate_safety(
    pos: np.ndarray,
    dock_axis: str = "vbar",
    kos_radius_m: float = 200.0,
    cone_half_angle_deg: float = 15.0,
) -> dict[str, float | bool]:
    """
    Check if chaser is inside the Keep-Out Sphere (KOS) and whether it complies
    with the docking approach corridor cone.
    """
    rng = float(np.linalg.norm(pos))
    inside_kos = rng < kos_radius_m

    if dock_axis == "rbar":
        # Approach along -x (from below target)
        axial = -float(pos[0])
        lateral = math.sqrt(float(pos[1]) ** 2 + float(pos[2]) ** 2)
    else:
        # Approach along -y (V-bar from behind target)
        axial = -float(pos[1])
        lateral = math.sqrt(float(pos[0]) ** 2 + float(pos[2]) ** 2)

    if rng < 2.0:
        # Final capture zone inside 2 m
        in_corridor = True
        off_axis_deg = 0.0
    elif axial <= 0.0:
        in_corridor = False
        off_axis_deg = 90.0
    else:
        off_axis_deg = math.degrees(math.atan2(lateral, axial))
        in_corridor = off_axis_deg <= cone_half_angle_deg

    # Corridor violation only counts once inside the Keep-Out Sphere
    corridor_violation = bool(inside_kos and not in_corridor)
    return {
        "range_m": rng,
        "inside_kos": inside_kos,
        "in_corridor": in_corridor,
        "off_axis_deg": off_axis_deg,
        "corridor_violation": corridor_violation,
    }
