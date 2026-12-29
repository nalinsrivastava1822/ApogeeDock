from __future__ import annotations

import math
from dataclasses import dataclass

MU_EARTH: float = 3.986004418e14  # m^3 / s^2
R_EARTH: float = 6_378_137.0  # m


@dataclass(frozen=True)
class OrbitPreset:
    key: str
    name: str
    altitude_km: float
    description: str

    @property
    def radius_m(self) -> float:
        return R_EARTH + self.altitude_km * 1000.0

    @property
    def mean_motion(self) -> float:
        return math.sqrt(MU_EARTH / (self.radius_m**3))

    @property
    def period_s(self) -> float:
        return 2.0 * math.pi / self.mean_motion


ORBIT_PRESETS: dict[str, OrbitPreset] = {
    "iss_leo": OrbitPreset(
        key="iss_leo",
        name="ISS-Like LEO (408 km)",
        altitude_km=408.0,
        description="Standard low-Earth orbit station rendezvous (period ≈ 92.7 min).",
    ),
    "high_leo": OrbitPreset(
        key="high_leo",
        name="High LEO (650 km)",
        altitude_km=650.0,
        description="Sun-synchronous / servicing satellite orbit (period ≈ 97.7 min).",
    ),
    "meo": OrbitPreset(
        key="meo",
        name="MEO Servicing (2,000 km)",
        altitude_km=2000.0,
        description="Lower orbital mean motion with gentler Coriolis coupling (period ≈ 127.2 min).",
    ),
}


@dataclass(frozen=True)
class ScenarioPreset:
    key: str
    name: str
    orbit_key: str
    initial_state: tuple[float, float, float, float, float, float]  # [x, y, z, vx, vy, vz] m, m/s
    duration_s: float
    dt_s: float
    max_accel: float  # m/s^2 thruster cap per axis
    kos_radius_m: float  # Keep-Out Sphere radius (for corridor monitoring)
    dock_pos_tol_m: float
    dock_vel_tol_ms: float
    description: str


SCENARIO_PRESETS: dict[str, ScenarioPreset] = {
    "vbar_approach": ScenarioPreset(
        key="vbar_approach",
        name="V-bar Final Approach (250 m)",
        orbit_key="iss_leo",
        initial_state=(15.0, -250.0, 8.0, 0.0, 0.25, -0.02),
        duration_s=500.0,
        dt_s=1.0,
        max_accel=0.05,
        kos_radius_m=200.0,
        dock_pos_tol_m=0.5,
        dock_vel_tol_ms=0.05,
        description="Classic station-side along-track approach with slight radial/cross-track offset.",
    ),
    "rbar_flyaround": ScenarioPreset(
        key="rbar_flyaround",
        name="R-bar Radial Approach (180 m)",
        orbit_key="iss_leo",
        initial_state=(-180.0, -45.0, 12.0, 0.15, 0.05, -0.02),
        duration_s=540.0,
        dt_s=1.0,
        max_accel=0.05,
        kos_radius_m=200.0,
        dock_pos_tol_m=0.5,
        dock_vel_tol_ms=0.05,
        description="Approach from below the target along the nadir radial axis (R-bar).",
    ),
    "long_range_phase": ScenarioPreset(
        key="long_range_phase",
        name="Long-Range Rendezvous (1.2 km)",
        orbit_key="high_leo",
        initial_state=(120.0, -1200.0, -60.0, 0.0, 0.6, 0.05),
        duration_s=900.0,
        dt_s=2.0,
        max_accel=0.06,
        kos_radius_m=200.0,
        dock_pos_tol_m=1.0,
        dock_vel_tol_ms=0.08,
        description="Multi-hundred-meter closing transfer showcasing Coriolis coupling and fuel efficiency.",
    ),
}
