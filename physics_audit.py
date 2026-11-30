"""Live Physics Consistency Audit for 64x64 2D Thermo-Fluid FNO Surrogate."""

from typing import Dict, Union
import numpy as np


def compute_physics_audit(
    u: np.ndarray,
    v: np.ndarray,
    u_inlet: float,
    dx: float = 0.05,
    dy: float = 0.05,
    domain_length: float = 3.2,
) -> Dict[str, Union[float, int, np.ndarray]]:
    """Compute continuity residual, wall no-slip RMS, and 64x64 |div(u)| map.

    Grid convention matches app.py and AI-CFDLab.php (y-ascending [0..63],
    x-ascending [0..63]): Inlet at x=0, y=50..57; Outlet at x=63, y=5..12;
    Solid heater block at x=27..36, y=0..9.
    """
    u_arr = np.asarray(u, dtype=np.float64)
    v_arr = np.asarray(v, dtype=np.float64)
    if u_arr.shape != (64, 64) or v_arr.shape != (64, 64):
        raise ValueError(f"Expected (64, 64) fields, got {u_arr.shape} and {v_arr.shape}.")
    if u_inlet <= 0.0:
        raise ValueError("u_inlet must be strictly positive for normalization.")

    h, w = u_arr.shape

    # Solid heater block mask: x in [27, 36], y in [0, 9] (10x10 cells)
    solid = np.zeros((h, w), dtype=bool)
    solid[0:10, 27:37] = True

    # Interior fluid cells excluding solid block and its 4-connected neighbors (3726 cells)
    valid_fluid = np.zeros((h, w), dtype=bool)
    valid_fluid[1:-1, 1:-1] = ~(
        solid[1:-1, 1:-1]
        | solid[1:-1, :-2]
        | solid[1:-1, 2:]
        | solid[:-2, 1:-1]
        | solid[2:, 1:-1]
    )

    # 2nd-order central-difference divergence: du/dx + dv/dy [s^-1]
    dudx = (u_arr[1:-1, 2:] - u_arr[1:-1, :-2]) / (2.0 * dx)
    dvdy = (v_arr[2:, 1:-1] - v_arr[:-2, 1:-1]) / (2.0 * dy)
    div_map = np.zeros((h, w), dtype=np.float64)
    div_map[1:-1, 1:-1] = np.where(valid_fluid[1:-1, 1:-1], np.abs(dudx + dvdy), 0.0)

    div_vals = div_map[valid_fluid]
    continuity_rms = float(np.sqrt(np.mean(div_vals ** 2)))
    continuity_max = float(np.max(div_vals))
    continuity_normalized = float(continuity_rms / (u_inlet / domain_length))

    # Outer no-slip solid wall mask without duplicate corners, excluding inlet/outlet (236 cells)
    wall_mask = np.zeros((h, w), dtype=bool)
    wall_mask[0, :] = wall_mask[-1, :] = wall_mask[:, 0] = wall_mask[:, -1] = True
    wall_mask[50:58, 0] = False   # Inlet:  x = 0,  y = 50..57
    wall_mask[5:13, -1] = False   # Outlet: x = 63, y = 5..12

    wall_speed_sq = u_arr[wall_mask] ** 2 + v_arr[wall_mask] ** 2
    wall_noslip_rms = float(np.sqrt(np.mean(wall_speed_sq)))

    return {
        "continuity_rms": continuity_rms,
        "continuity_normalized": continuity_normalized,
        "continuity_max": continuity_max,
        "fluid_cell_count": int(valid_fluid.sum()),
        "wall_noslip_rms": wall_noslip_rms,
        "wall_cell_count": int(wall_mask.sum()),
        "divergence_map": div_map,
    }