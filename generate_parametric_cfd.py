"""
Parametric 2D Laminar Incompressible Thermo-Fluid CFD Dataset Generator.

Generates steady-state velocity (u, v) and temperature (T) fields on a 64x64 collocated
grid using explicit forward-Euler time stepping, Boussinesq natural convection, and
Chorin's projection method with Rhie-Chow face-velocity filtering. Parametric inlet
conditions are sampled via seeded Latin Hypercube Sampling (LHS) for FNO-2D training.
"""

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
from scipy.stats import qmc


# =============================================================================
# 1. DATA CONTRACTS & CONFIGURATION
# =============================================================================


@dataclass(frozen=True)
class CFDConfig:
    """Immutable spatial, physical, and I/O configuration for the 64x64 CFD domain."""

    # Grid geometry (3.2 m x 3.2 m enclosure)
    nx: int = 64
    ny: int = 64
    dx: float = 0.05
    dy: float = 0.05

    # Fluid properties (Air)
    nu: float = 1.5e-5      # Kinematic viscosity (m^2/s)
    alpha: float = 2.2e-5   # Thermal diffusivity (m^2/s)
    beta: float = 3.4e-3    # Thermal expansion coefficient (1/K)
    g: float = 9.81         # Gravitational acceleration (m/s^2)
    T_ref: float = 293.15   # Reference & isothermal outer-wall temperature (20 C)

    # Internal heat-source boundary temperature
    T_block: float = 310.15  # Constant heat-source block temperature (37 C)

    # Topology index bounds (strictly fixed to match trained surrogate weights)
    inlet_y_range: Tuple[int, int] = (50, 58)
    inlet_x: int = 0
    outlet_y_range: Tuple[int, int] = (5, 13)
    outlet_x: int = -1
    block_x_range: Tuple[int, int] = (27, 37)
    block_y_range: Tuple[int, int] = (0, 10)

    # Dataset generation, reproducibility & serialization defaults
    n_samples: int = 500
    seed: int = 42
    inputs_path: str = "hvac_inputs.npy"
    fields_path: str = "room_fields.npy"


@dataclass
class SimulationState:
    """Container holding 2D spatial field arrays for a single simulation time step."""

    u: np.ndarray  # X-velocity component (ny, nx)
    v: np.ndarray  # Y-velocity component (ny, nx)
    p: np.ndarray  # Kinematic pressure field (ny, nx)
    T: np.ndarray  # Temperature field in Kelvin (ny, nx)


# =============================================================================
# 2. TOPOLOGY GENERATION & PARAMETRIC SAMPLING
# =============================================================================


def m2_generate_topology_and_samples(
    config: CFDConfig, n_samples: Optional[int] = None
) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
    """
    Generates 2D boolean boundary/obstacle masks and performs deterministic Latin
    Hypercube Sampling (LHS) over the inlet boundary parameter space.

    Args:
        config: Frozen CFDConfig defining domain dimensions, indices, and RNG seed.
        n_samples: Optional override for the number of LHS samples; defaults to
            config.n_samples.

    Returns:
        Tuple[Dict[str, np.ndarray], np.ndarray]:
            - Dictionary of boolean masks for 'inlet', 'outlet', and 'block'.
            - Scaled LHS parameter array of shape (sample_count, 2) with columns
              [V_in (m/s), T_in (K)].
    """
    sample_count = config.n_samples if n_samples is None else n_samples

    # 1. Initialize and slice 2D boolean topology masks (axis 0 = y/rows, axis 1 = x/cols)
    topology = {
        "inlet": np.zeros((config.ny, config.nx), dtype=bool),
        "outlet": np.zeros((config.ny, config.nx), dtype=bool),
        "block": np.zeros((config.ny, config.nx), dtype=bool),
    }

    topology["inlet"][config.inlet_y_range[0]:config.inlet_y_range[1], config.inlet_x] = True
    topology["outlet"][config.outlet_y_range[0]:config.outlet_y_range[1], config.outlet_x] = True
    topology["block"][
        config.block_y_range[0]:config.block_y_range[1],
        config.block_x_range[0]:config.block_x_range[1],
    ] = True

    # 2. Seeded 2D Latin Hypercube Sampling over [V_in, T_in] physical bounds
    l_bounds = [0.5, 288.15]
    u_bounds = [3.0, 303.15]

    sampler = qmc.LatinHypercube(d=2, seed=config.seed)
    raw_samples = sampler.random(n=sample_count)
    scaled_samples = qmc.scale(raw_samples, l_bounds, u_bounds)

    return topology, scaled_samples


# =============================================================================
# 3. NUMERICAL SOLVER KERNELS (PREDICTOR, RHIE-CHOW PROJECTION, CFL CONTROL)
# =============================================================================


def m3_predictor_step(
    state: SimulationState,
    config: CFDConfig,
    dt: float,
    masks: Dict[str, np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes the explicit forward-Euler predictor step for momentum (u*, v*) and updates
    the thermal energy field (T_new) using vectorized NumPy array slicing.

    Thermal wall boundary condition note:
        Outer enclosure walls remain fixed at the initialized reference temperature
        (isothermal Dirichlet wall BC at T = config.T_ref) because only interior cells
        [1:-1, 1:-1] are updated here, while inlet and outlet temperatures are enforced
        explicitly in the time-marching loop.

    Args:
        state: Current SimulationState arrays (u, v, p, T).
        config: Frozen CFDConfig with grid spacing and thermophysical constants.
        dt: Stable adaptive time-step size (s).
        masks: Dictionary of boolean masks ('inlet', 'outlet', 'block').

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Intermediate velocities (u_star, v_star)
        and updated temperature field (T_new).
    """
    # Copy current fields to preserve outer boundary values outside interior slices
    u_star = state.u.copy()
    v_star = state.v.copy()
    T_new = state.T.copy()

    dx, dy = config.dx, config.dy
    dx2, dy2 = dx**2, dy**2

    # Interior center nodes (axis 0 = Y/rows, axis 1 = X/cols)
    u_C = state.u[1:-1, 1:-1]
    v_C = state.v[1:-1, 1:-1]
    T_C = state.T[1:-1, 1:-1]

    # X-direction neighbors: Left (j-1) and Right (j+1)
    u_L = state.u[1:-1, :-2];  u_R = state.u[1:-1, 2:]
    v_L = state.v[1:-1, :-2];  v_R = state.v[1:-1, 2:]
    T_L = state.T[1:-1, :-2];  T_R = state.T[1:-1, 2:]

    # Y-direction neighbors: Down/Bottom (i-1) and Up/Top (i+1)
    u_D = state.u[:-2, 1:-1];  u_U = state.u[2:, 1:-1]
    v_D = state.v[:-2, 1:-1];  v_U = state.v[2:, 1:-1]
    T_D = state.T[:-2, 1:-1];  T_U = state.T[2:, 1:-1]

    # 1st-order Upwind differencing for convective terms
    def upwind_x(phi_C, phi_L, phi_R, vel_C):
        return np.where(vel_C > 0, (phi_C - phi_L) / dx, (phi_R - phi_C) / dx)

    def upwind_y(phi_C, phi_D, phi_U, vel_C):
        return np.where(vel_C > 0, (phi_C - phi_D) / dy, (phi_U - phi_C) / dy)

    adv_u = u_C * upwind_x(u_C, u_L, u_R, u_C) + v_C * upwind_y(u_C, u_D, u_U, v_C)
    adv_v = u_C * upwind_x(v_C, v_L, v_R, u_C) + v_C * upwind_y(v_C, v_D, v_U, v_C)
    adv_T = u_C * upwind_x(T_C, T_L, T_R, u_C) + v_C * upwind_y(T_C, T_D, T_U, v_C)

    # 2nd-order Central differencing for diffusive Laplacian terms
    def laplacian(phi_C, phi_L, phi_R, phi_D, phi_U):
        return (phi_L - 2.0 * phi_C + phi_R) / dx2 + (phi_D - 2.0 * phi_C + phi_U) / dy2

    lap_u = laplacian(u_C, u_L, u_R, u_D, u_U)
    lap_v = laplacian(v_C, v_L, v_R, v_D, v_U)
    lap_T = laplacian(T_C, T_L, T_R, T_D, T_U)

    # Boussinesq buoyancy source term applied to vertical (Y) momentum
    buoyancy = config.g * config.beta * (T_C - config.T_ref)

    # Explicit forward-Euler integration over interior nodes
    u_star[1:-1, 1:-1] = u_C + dt * (-adv_u + config.nu * lap_u)
    v_star[1:-1, 1:-1] = v_C + dt * (-adv_v + config.nu * lap_v + buoyancy)
    T_new[1:-1, 1:-1] = T_C + dt * (-adv_T + config.alpha * lap_T)

    # Enforce zero velocity and isothermal temperature on the internal heat-source obstacle
    if "block" in masks:
        block_mask = masks["block"]
        u_star[block_mask] = 0.0
        v_star[block_mask] = 0.0
        T_new[block_mask] = config.T_block

    return u_star, v_star, T_new


def m4_poisson_and_correction(
    u_star: np.ndarray,
    v_star: np.ndarray,
    P_old: np.ndarray,
    config: CFDConfig,
    dt: float,
    masks: Dict[str, np.ndarray],
    n_iters: int = 200,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Performs the pressure-correction step using Chorin's projection method with
    Rhie-Chow collocated-grid interpolation to suppress checkerboard pressure modes.

    Outlet boundary condition note:
        Pressure is pinned to zero (Dirichlet P = 0) across the outlet cells, and a
        zero-gradient Neumann outflow condition (du/dx = 0, dv/dx = 0) is applied
        exclusively to the outlet cells on the right boundary.

    Args:
        u_star: Predicted X-velocity field.
        v_star: Predicted Y-velocity field.
        P_old: Previous-step pressure field used for Rhie-Chow filtering and warm start.
        config: Frozen CFDConfig with grid spacings.
        dt: Adaptive time-step size (s).
        masks: Dictionary of boolean masks ('inlet', 'outlet', 'block').
        n_iters: Number of Jacobi iterations for the Pressure Poisson Equation (PPE).

    Returns:
        Tuple[np.ndarray, np.ndarray, np.ndarray]: Divergence-corrected velocity fields
        (u_new, v_new) and updated pressure field (P).
    """
    dx, dy = config.dx, config.dy

    # -------------------------------------------------------------------------
    # 1. Rhie-Chow Collocated Face-Velocity Divergence
    # -------------------------------------------------------------------------

    # Cell-centered pressure gradients using 2*dx / 2*dy central stencils
    dPdx = np.zeros_like(P_old)
    dPdy = np.zeros_like(P_old)
    dPdx[:, 1:-1] = (P_old[:, 2:] - P_old[:, :-2]) / (2 * dx)
    dPdy[1:-1, :] = (P_old[2:, :] - P_old[:-2, :]) / (2 * dy)

    # Linearly interpolated predicted velocities at East, West, North, and South cell faces
    U_E = 0.5 * (u_star[1:-1, 1:-1] + u_star[1:-1, 2:])
    U_W = 0.5 * (u_star[1:-1, :-2] + u_star[1:-1, 1:-1])
    V_N = 0.5 * (v_star[1:-1, 1:-1] + v_star[2:, 1:-1])
    V_S = 0.5 * (v_star[:-2, 1:-1] + v_star[1:-1, 1:-1])

    # Rhie-Chow momentum interpolation correction on X-faces
    avg_dPdx_E = 0.5 * (dPdx[1:-1, 1:-1] + dPdx[1:-1, 2:])
    avg_dPdx_W = 0.5 * (dPdx[1:-1, :-2] + dPdx[1:-1, 1:-1])
    compact_dPdx_E = (P_old[1:-1, 2:] - P_old[1:-1, 1:-1]) / dx
    compact_dPdx_W = (P_old[1:-1, 1:-1] - P_old[1:-1, :-2]) / dx

    U_E_corr = U_E - dt * (compact_dPdx_E - avg_dPdx_E)
    U_W_corr = U_W - dt * (compact_dPdx_W - avg_dPdx_W)

    # Rhie-Chow momentum interpolation correction on Y-faces
    avg_dPdy_N = 0.5 * (dPdy[1:-1, 1:-1] + dPdy[2:, 1:-1])
    avg_dPdy_S = 0.5 * (dPdy[:-2, 1:-1] + dPdy[1:-1, 1:-1])
    compact_dPdy_N = (P_old[2:, 1:-1] - P_old[1:-1, 1:-1]) / dy
    compact_dPdy_S = (P_old[1:-1, 1:-1] - P_old[:-2, 1:-1]) / dy

    V_N_corr = V_N - dt * (compact_dPdy_N - avg_dPdy_N)
    V_S_corr = V_S - dt * (compact_dPdy_S - avg_dPdy_S)

    # Face-flux divergence for the Pressure Poisson Equation RHS
    div = np.zeros_like(u_star)
    div[1:-1, 1:-1] = (U_E_corr - U_W_corr) / dx + (V_N_corr - V_S_corr) / dy

    if "block" in masks:
        div[masks["block"]] = 0.0

    # -------------------------------------------------------------------------
    # 2. Pressure Poisson Equation (PPE) via Warm-Started Jacobi Iteration
    # -------------------------------------------------------------------------
    P = P_old.copy()

    dx2, dy2 = dx**2, dy**2
    denom = 2 * (dx2 + dy2)

    for _ in range(n_iters):
        pn = P.copy()
        P[1:-1, 1:-1] = (
            (pn[1:-1, 2:] + pn[1:-1, :-2]) * dy2
            + (pn[2:, 1:-1] + pn[:-2, 1:-1]) * dx2
            - (div[1:-1, 1:-1] / dt) * dx2 * dy2
        ) / denom

        # Zero-gradient (Neumann) pressure boundary conditions on outer walls
        P[:, -1] = P[:, -2]
        P[:, 0] = P[:, 1]
        P[-1, :] = P[-2, :]
        P[0, :] = P[1, :]

        # Atmospheric reference pressure (Dirichlet P = 0) at the exhaust outlet
        if "outlet" in masks:
            P[masks["outlet"]] = 0.0

    # -------------------------------------------------------------------------
    # 3. Collocated Velocity Projection
    # -------------------------------------------------------------------------
    u_new = u_star.copy()
    v_new = v_star.copy()

    u_new[1:-1, 1:-1] = u_star[1:-1, 1:-1] - dt * (P[1:-1, 2:] - P[1:-1, :-2]) / (2 * dx)
    v_new[1:-1, 1:-1] = v_star[1:-1, 1:-1] - dt * (P[2:, 1:-1] - P[:-2, 1:-1]) / (2 * dy)

    # -------------------------------------------------------------------------
    # 4. Wall, Obstacle, and Zero-Gradient Outflow Enforcement
    # -------------------------------------------------------------------------
    wall_mask = np.ones_like(u_new, dtype=bool)
    wall_mask[1:-1, 1:-1] = False

    if "inlet" in masks:
        wall_mask[masks["inlet"]] = False
    if "outlet" in masks:
        wall_mask[masks["outlet"]] = False

    u_new[wall_mask] = 0.0
    v_new[wall_mask] = 0.0

    if "block" in masks:
        u_new[masks["block"]] = 0.0
        v_new[masks["block"]] = 0.0

    # Apply zero-gradient (Neumann) outflow condition strictly on outlet cells
    if "outlet" in masks:
        outlet_mask = masks["outlet"]
        y_out = np.where(outlet_mask[:, -1])[0]
        u_new[y_out, -1] = u_new[y_out, -2]
        v_new[y_out, -1] = v_new[y_out, -2]

    return u_new, v_new, P


def m5_calculate_dt(
    state: SimulationState, config: CFDConfig, cfl_max: float = 0.45
) -> float:
    """
    Computes the maximum stable explicit time step (dt) satisfying both the
    advective CFL condition and the diffusive Fourier stability limit (Fo <= 0.25).

    Args:
        state: Current SimulationState matrices (u, v, p, T).
        config: Frozen CFDConfig containing grid spacing and diffusivities.
        cfl_max: Maximum allowable Courant number.

    Returns:
        float: Adaptive stable time-step size (s).
    """
    eps = 1e-6

    u_max = np.max(np.abs(state.u))
    v_max = np.max(np.abs(state.v))

    # Advective CFL stability limit
    dt_x = config.dx / (u_max + eps)
    dt_y = config.dy / (v_max + eps)
    dt_conv = cfl_max * min(dt_x, dt_y)

    # Explicit central-differencing diffusion stability limit (Fourier number <= 0.25)
    dt_diff = 0.25 * min(config.dx**2, config.dy**2) / max(config.nu, config.alpha)

    return float(min(dt_conv, dt_diff))


def save_fno_dataset(
    all_inputs: list,
    all_fields: list,
    inputs_path: str = "hvac_inputs.npy",
    fields_path: str = "room_fields.npy",
) -> None:
    """
    Stacks parametric sample tensors along the batch axis and saves them to disk as
    NumPy binary arrays for Fourier Neural Operator (FNO-2D) training.

    Args:
        all_inputs: List of (2, ny, nx) arrays encoding inlet velocity and temperature.
        all_fields: List of (3, ny, nx) arrays encoding steady-state (Vx, Vy, T) fields.
        inputs_path: Output .npy file path for stacked input tensors.
        fields_path: Output .npy file path for stacked target field tensors.
    """
    inputs_tensor = np.stack(all_inputs, axis=0)
    fields_tensor = np.stack(all_fields, axis=0)

    np.save(inputs_path, inputs_tensor)
    np.save(fields_path, fields_tensor)


# =============================================================================
# 4. SIMULATION ORCHESTRATOR
# =============================================================================


def run_single_simulation(
    v_in: float,
    t_in: float,
    config: CFDConfig,
    masks: Dict[str, np.ndarray],
) -> SimulationState:
    """
    Advances a single parametric CFD case in time until pseudo-steady convergence.

    Boundary conditions enforced throughout time marching:
        - Outer walls: No-slip (u = v = 0) and isothermal reference temperature (T = T_ref).
        - Inlet: Uniform Dirichlet velocity (u = v_in, v = 0) and temperature (T = t_in).
        - Internal obstacle: No-slip and isothermal heat source (T = T_block).
        - Outlet: Zero-gradient outflow for velocity (du/dx = dv/dx = 0) and temperature
          (dT/dx = 0), with fixed reference pressure (P = 0).

    Args:
        v_in: Inlet X-velocity (m/s).
        t_in: Inlet fluid temperature (K).
        config: Frozen CFDConfig instance.
        masks: Dictionary of boolean topology masks.

    Returns:
        SimulationState: Converged steady-state velocity, pressure, and temperature fields.
    """
    state = SimulationState(
        u=np.zeros((config.ny, config.nx)),
        v=np.zeros((config.ny, config.nx)),
        p=np.zeros((config.ny, config.nx)),
        T=np.ones((config.ny, config.nx)) * config.T_ref,
    )

    # Apply initial boundary conditions for this parametric case
    state.u[masks["inlet"]] = v_in
    state.T[masks["inlet"]] = t_in
    state.T[masks["block"]] = config.T_block

    max_iter = 25000
    tolerance = 1e-3

    for step in range(max_iter):
        dt = m5_calculate_dt(state, config)
        u_star, v_star, T_new = m3_predictor_step(state, config, dt, masks)
        u_new, v_new, p_new = m4_poisson_and_correction(
            u_star, v_star, state.p, config, dt, masks
        )

        # Evaluate steady-state velocity residual prior to overwriting the current state
        if step % 500 == 0 and step > 0:
            residual = np.max(np.abs(u_new - state.u)) / dt
            if residual < tolerance:
                print(f"          -> Converged at step {step} (Residual: {residual:.2e})")
                break

        state.u, state.v, state.p, state.T = u_new, v_new, p_new, T_new

        # Re-enforce Dirichlet inlet and obstacle boundary conditions
        state.u[masks["inlet"]] = v_in
        state.v[masks["inlet"]] = 0.0
        state.T[masks["inlet"]] = t_in
        state.T[masks["block"]] = config.T_block

        # Apply zero-gradient (Neumann) thermal outflow condition at exhaust cells
        if "outlet" in masks:
            y_out = np.where(masks["outlet"][:, -1])[0]
            state.T[y_out, -1] = state.T[y_out, -2]

    return state


# =============================================================================
# 5. ENTRY POINT
# =============================================================================


if __name__ == "__main__":
    print(">>> Starting Automated Parametric CFD Dataset Generation for FNO-2D...")

    cfg = CFDConfig()

    print(
        f">>> Generating {cfg.n_samples} Latin Hypercube Samples "
        f"(seed={cfg.seed}) and topology masks..."
    )
    masks, samples = m2_generate_topology_and_samples(cfg, n_samples=cfg.n_samples)

    all_inputs = []
    all_fields = []

    for i, (v_in, t_in) in enumerate(samples):
        print(
            f"Running simulation {i + 1}/{cfg.n_samples}: "
            f"V_in = {v_in:.2f} m/s, T_in = {t_in:.2f} K"
        )

        final_state = run_single_simulation(
            v_in=v_in, t_in=t_in, config=cfg, masks=masks
        )

        # Pack boundary condition input tensor of shape (2, ny, nx): [V_in_mask, T_in_mask]
        input_tensor = np.zeros((2, cfg.ny, cfg.nx))
        input_tensor[0][masks["inlet"]] = v_in
        input_tensor[1][masks["inlet"]] = t_in
        all_inputs.append(input_tensor)

        # Pack steady-state target tensor of shape (3, ny, nx): [Vx, Vy, T]
        field_tensor = np.stack(
            [final_state.u, final_state.v, final_state.T], axis=0
        )
        all_fields.append(field_tensor)

    print(f">>> All {cfg.n_samples} simulations completed. Saving dataset to disk...")
    save_fno_dataset(
        all_inputs,
        all_fields,
        inputs_path=cfg.inputs_path,
        fields_path=cfg.fields_path,
    )

    print(
        f">>> SUCCESS: '{cfg.inputs_path}' and '{cfg.fields_path}' have been generated!"
    )
