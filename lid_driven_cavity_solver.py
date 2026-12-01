"""
2D Incompressible Lid-Driven Cavity Solver (Benchmark: Ghia et al., 1982)
=========================================================================
Method:
    Chorin's Projection (Fractional Step) on a 41x41 nodal grid (40x40 MAC
    staggered cells) over the dimensionless unit square [0, 1] x [0, 1],
    with U_lid = 1.0, rho = 1.0, and nu = 1.0 / Re (Re in [100, 1000]).

Numerical Highlights:
    - Adaptive time-stepping enforcing CFL <= 0.4, viscous diffusion
      dt <= 0.2 * dx^2 / nu, and the combined advection-diffusion bound.
    - Cell-Peclet hybrid central/upwind convection (oscillation-free).
    - Pure-NumPy direct spectral eigenmode Poisson solver (zero SciPy
      dependency, machine-precision discrete incompressibility).
    - Exact streamfunction extraction from the divergence-free velocity field.
"""

from __future__ import annotations

import time
import numpy as np


# === BEGIN CORE SOLVER LOGIC ===
def _build_neumann_1d(n: int, h: float) -> np.ndarray:
    """Build 1D cell-centered Laplacian matrix with homogeneous Neumann BCs."""
    diag = np.full(n, -2.0, dtype=np.float64)
    diag[0] = -1.0
    diag[-1] = -1.0
    off = np.ones(n - 1, dtype=np.float64)
    return (np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)) / (h * h)


def _hybrid_convection(
    vel: np.ndarray,
    phi_c: np.ndarray,
    phi_minus: np.ndarray,
    phi_plus: np.ndarray,
    h: float,
    nu: float,
) -> np.ndarray:
    """Compute Peclet-blended central/upwind convective derivative vel * d(phi)/ds."""
    pe = np.abs(vel) * h / nu
    alpha = np.where(pe > 2.0, 1.0 - 2.0 / np.maximum(pe, 2.0), 0.0)
    upwind = (
        np.maximum(vel, 0.0) * (phi_c - phi_minus) / h
        + np.minimum(vel, 0.0) * (phi_plus - phi_c) / h
    )
    central = vel * (phi_plus - phi_minus) / (2.0 * h)
    return alpha * upwind + (1.0 - alpha) * central


class LidDrivenCavitySolver:
    """Chorin's Projection solver on a 41x41 nodal grid (40x40 MAC cells)."""

    def __init__(
        self,
        reynolds: float = 400.0,
        nx: int = 41,
        ny: int = 41,
        max_steps: int = 1200,
        tol: float = 1e-4,
    ) -> None:
        re = float(reynolds)
        if not (100.0 <= re <= 1000.0):
            raise ValueError("Reynolds number must be within the stable laminar range [100, 1000].")

        self.reynolds = re
        self.nx = int(nx)
        self.ny = int(ny)
        self.ncx = self.nx - 1
        self.ncy = self.ny - 1

        # Dimensionless unit cavity: Lx = Ly = 1.0, U_lid = 1.0, rho = 1.0
        self.lx = 1.0
        self.ly = 1.0
        self.dx = self.lx / self.ncx
        self.dy = self.ly / self.ncy
        self.u_lid = 1.0
        self.rho = 1.0
        self.nu = 1.0 / self.reynolds

        # Stability safety factors (strictly CFL <= 0.4 and diffusion <= 0.2)
        self.cfl_limit = 0.35
        self.diff_limit = 0.18
        self.max_steps = int(max_steps)
        self.tol = float(tol)

        # MAC staggered fields: u on vertical faces, v on horizontal faces, p at cell centers
        self.u = np.zeros((self.ncy, self.ncx + 1), dtype=np.float64)
        self.v = np.zeros((self.ncy + 1, self.ncx), dtype=np.float64)
        self.p = np.zeros((self.ncy, self.ncx), dtype=np.float64)

        # Precompute 1D Neumann eigendecomposition for direct 2D Poisson projection
        lam_y, self.vec_y = np.linalg.eigh(_build_neumann_1d(self.ncy, self.dy))
        lam_x, self.vec_x = np.linalg.eigh(_build_neumann_1d(self.ncx, self.dx))
        denom = lam_y[:, None] + lam_x[None, :]
        self.inv_denom = np.zeros_like(denom)
        nonzero = np.abs(denom) > 1e-12
        self.inv_denom[nonzero] = 1.0 / denom[nonzero]

        self.step_count = 0
        self.sim_time = 0.0
        self.last_dt = self.compute_time_step()
        self.rel_change = 1.0
        self.converged = False

    def compute_time_step(self) -> float:
        """Compute adaptive dt satisfying CFL <= 0.4, diffusion <= 0.2, and combined stability."""
        h = min(self.dx, self.dy)
        u_max = float(np.max(np.abs(self.u)))
        v_max = float(np.max(np.abs(self.v)))
        speed_max = max(u_max, v_max, self.u_lid)
        speed_sum = max(u_max + v_max, self.u_lid)

        dt_cfl = self.cfl_limit * h / speed_max
        dt_diff = self.diff_limit * (h * h) / self.nu
        dt_combined = 0.85 / (speed_sum / h + 4.0 * self.nu / (h * h))
        return float(min(dt_cfl, dt_diff, dt_combined))

    def _solve_pressure_poisson(self, rhs: np.ndarray) -> np.ndarray:
        """Solve discrete Neumann Poisson equation exactly via spectral eigenmodes."""
        rhs_hat = (self.vec_y.T @ rhs) @ self.vec_x
        p_hat = rhs_hat * self.inv_denom
        return (self.vec_y @ p_hat) @ self.vec_x.T

    def step_once(self) -> float:
        """Advance velocity and pressure by one Chorin fractional step."""
        dt = self.compute_time_step()
        dx, dy, nu, rho = self.dx, self.dy, self.nu, self.rho

        u_prev = self.u
        v_prev = self.v

        # --- Step 1: Tentative velocity u* and v* (Convection + Viscous Diffusion) ---
        u_pad = np.empty((self.ncy + 2, self.ncx + 1), dtype=np.float64)
        u_pad[1:-1, :] = u_prev
        u_pad[0, :] = -u_prev[0, :]                    # Bottom wall: u = 0
        u_pad[-1, :] = 2.0 * self.u_lid - u_prev[-1, :]  # Moving lid: u = U_lid

        u_c = u_prev[:, 1:-1]
        u_e = u_prev[:, 2:]
        u_w = u_prev[:, :-2]
        u_n = u_pad[2:, 1:-1]
        u_s = u_pad[:-2, 1:-1]
        v_at_u = 0.25 * (v_prev[:-1, :-1] + v_prev[:-1, 1:] + v_prev[1:, :-1] + v_prev[1:, 1:])

        conv_u = (
            _hybrid_convection(u_c, u_c, u_w, u_e, dx, nu)
            + _hybrid_convection(v_at_u, u_c, u_s, u_n, dy, nu)
        )
        diff_u = nu * ((u_e - 2.0 * u_c + u_w) / (dx * dx) + (u_n - 2.0 * u_c + u_s) / (dy * dy))

        u_star = np.zeros_like(u_prev)
        u_star[:, 1:-1] = u_c + dt * (-conv_u + diff_u)

        v_pad = np.empty((self.ncy + 1, self.ncx + 2), dtype=np.float64)
        v_pad[:, 1:-1] = v_prev
        v_pad[:, 0] = -v_prev[:, 0]    # Left wall: v = 0
        v_pad[:, -1] = -v_prev[:, -1]  # Right wall: v = 0

        v_c = v_prev[1:-1, :]
        v_n = v_prev[2:, :]
        v_s = v_prev[:-2, :]
        v_e = v_pad[1:-1, 2:]
        v_w = v_pad[1:-1, :-2]
        u_at_v = 0.25 * (u_prev[:-1, :-1] + u_prev[:-1, 1:] + u_prev[1:, :-1] + u_prev[1:, 1:])

        conv_v = (
            _hybrid_convection(u_at_v, v_c, v_w, v_e, dx, nu)
            + _hybrid_convection(v_c, v_c, v_s, v_n, dy, nu)
        )
        diff_v = nu * ((v_e - 2.0 * v_c + v_w) / (dx * dx) + (v_n - 2.0 * v_c + v_s) / (dy * dy))

        v_star = np.zeros_like(v_prev)
        v_star[1:-1, :] = v_c + dt * (-conv_v + diff_v)

        # --- Step 2: Pressure Poisson Equation (nabla^2 p = (rho / dt) * div(u*)) ---
        div_star = (u_star[:, 1:] - u_star[:, :-1]) / dx + (v_star[1:, :] - v_star[:-1, :]) / dy
        self.p = self._solve_pressure_poisson((rho / dt) * div_star)

        # --- Step 3: Divergence-Free Velocity Projection ---
        u_new = u_star.copy()
        v_new = v_star.copy()
        u_new[:, 1:-1] -= (dt / rho) * (self.p[:, 1:] - self.p[:, :-1]) / dx
        v_new[1:-1, :] -= (dt / rho) * (self.p[1:, :] - self.p[:-1, :]) / dy

        # Enforce zero normal velocity on all four cavity walls
        u_new[:, 0] = 0.0
        u_new[:, -1] = 0.0
        v_new[0, :] = 0.0
        v_new[-1, :] = 0.0

        # Convergence diagnostic (L2 relative velocity increment)
        du = u_new - u_prev
        dv = v_new - v_prev
        norm_new = np.sqrt(np.sum(u_new * u_new) + np.sum(v_new * v_new))
        self.rel_change = float(np.sqrt(np.sum(du * du) + np.sum(dv * dv)) / max(norm_new, 1e-12))

        self.u = u_new
        self.v = v_new
        self.last_dt = dt
        self.step_count += 1
        self.sim_time += dt

        if self.sim_time >= 4.0 and self.rel_change < self.tol:
            self.converged = True

        return dt

    def step_chunk(self, num_steps: int = 50) -> dict:
        """Advance a chunk of time steps for non-blocking browser execution."""
        for _ in range(int(num_steps)):
            if self.converged or self.step_count >= self.max_steps:
                break
            self.step_once()

        done = self.converged or (self.step_count >= self.max_steps)
        progress = 1.0 if done else min(0.99, self.step_count / float(self.max_steps))
        return {
            "step": self.step_count,
            "max_steps": self.max_steps,
            "sim_time": self.sim_time,
            "dt": self.last_dt,
            "rel_change": self.rel_change,
            "progress": progress,
            "done": done,
            "converged": self.converged,
        }

    def compute_divergence_l2(self) -> float:
        """Compute exact L2 norm of discrete divergence ||div(u)||_2 over the unit domain."""
        div = (self.u[:, 1:] - self.u[:, :-1]) / self.dx + (self.v[1:, :] - self.v[:-1, :]) / self.dy
        return float(np.sqrt(np.sum(div * div) * self.dx * self.dy))

    def get_results(self) -> dict:
        """Interpolate fields to the 41x41 nodal grid and extract streamfunction psi."""
        u_node = np.zeros((self.ny, self.nx), dtype=np.float64)
        u_node[1:-1, :] = 0.5 * (self.u[:-1, :] + self.u[1:, :])
        u_node[-1, 1:-1] = self.u_lid

        v_node = np.zeros((self.ny, self.nx), dtype=np.float64)
        v_node[:, 1:-1] = 0.5 * (self.v[:, :-1] + self.v[:, 1:])

        vel_mag = np.sqrt(u_node * u_node + v_node * v_node)

        # Exact streamfunction integration: d(psi)/dy = u, psi = 0 on all solid walls
        psi = np.zeros((self.ny, self.nx), dtype=np.float64)
        psi[1:, :] = np.cumsum(self.u * self.dy, axis=0)
        psi[-1, :] = 0.0

        div_l2 = self.compute_divergence_l2()
        is_finite = bool(
            np.all(np.isfinite(vel_mag))
            and np.all(np.isfinite(psi))
            and np.isfinite(div_l2)
        )

        return {
            "reynolds": self.reynolds,
            "nx": self.nx,
            "ny": self.ny,
            "vel_mag": vel_mag.tolist(),
            "psi": psi.tolist(),
            "div_l2": div_l2,
            "dt": self.last_dt,
            "steps": self.step_count,
            "sim_time": self.sim_time,
            "rel_change": self.rel_change,
            "converged": self.converged,
            "is_finite": is_finite,
        }
# === END CORE SOLVER LOGIC ===


def solve_lid_driven_cavity(
    reynolds: float = 400.0,
    nx: int = 41,
    ny: int = 41,
    max_steps: int = 1200,
    tol: float = 1e-4,
) -> dict:
    """Run the 2D Lid-Driven Cavity solver to convergence and return fields and diagnostics."""
    solver = LidDrivenCavitySolver(
        reynolds=reynolds,
        nx=nx,
        ny=ny,
        max_steps=max_steps,
        tol=tol,
    )
    t0 = time.perf_counter()
    while not (solver.converged or solver.step_count >= solver.max_steps):
        solver.step_once()
    wall_time = time.perf_counter() - t0

    results = solver.get_results()
    results["wall_time_s"] = wall_time
    return results


if __name__ == "__main__":
    print("2D Lid-Driven Cavity Benchmark (41x41 FDM — Chorin's Projection)")
    print("-" * 78)
    for re_val in (100, 400, 1000):
        res = solve_lid_driven_cavity(reynolds=re_val)
        psi_arr = np.asarray(res["psi"])
        print(
            f"Re = {re_val:4d} | Steps = {res['steps']:4d} | "
            f"dt = {res['dt']:.5f} | ||div(u)||_2 = {res['div_l2']:.3e} | "
            f"psi_min = {psi_arr.min():.5f} | Time = {res['wall_time_s']:.3f} s"
        )