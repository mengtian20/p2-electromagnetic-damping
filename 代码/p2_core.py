"""P2 Electrical damping: reproducible physical and dimensionless models.

Conventions
-----------
x: magnet centre position; the equilibrium is x=0.
X: fixed coil centre position; z=X-x is the coil position relative to the magnet.
The magnetic dipole points along +x. Flux is oriented along +x.
G=dPsi/dx, E=-G*v, I=-G*v/R (neglecting self-inductance), F=G*I.
Thus F=-G^2*v/R and mechanical loss equals Joule heat.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.integrate import solve_ivp

MU0 = 4.0e-7 * np.pi


@lru_cache(maxsize=None)
def cached_leggauss(order):
    return leggauss(order)


def single_loop_flux(x, coil_center, radius, magnetic_moment):
    """Flux through one circular loop, using the point-dipole approximation."""
    x = np.asarray(x, dtype=float)
    z = coil_center - x
    return MU0 * magnetic_moment * radius**2 / (
        2.0 * (radius**2 + z**2) ** 1.5
    )


def single_loop_g(x, coil_center, radius, magnetic_moment):
    """dPhi/dx for one circular loop."""
    x = np.asarray(x, dtype=float)
    z = coil_center - x
    return (
        1.5
        * MU0
        * magnetic_moment
        * radius**2
        * z
        / (radius**2 + z**2) ** 2.5
    )


@dataclass(frozen=True)
class CoilModel:
    radius: float
    turns: int
    length: float
    center: float
    magnetic_moment: float
    quadrature_order: int = 64

    def _axial_nodes(self):
        if self.length == 0:
            return np.array([self.center]), np.array([1.0])
        nodes, weights = cached_leggauss(self.quadrature_order)
        positions = self.center + 0.5 * self.length * nodes
        return positions, weights

    def flux_linkage(self, x):
        positions, weights = self._axial_nodes()
        values = single_loop_flux(
            x, positions[:, None] if np.ndim(x) else positions,
            self.radius, self.magnetic_moment
        )
        if np.ndim(x):
            return self.turns * np.sum(weights[:, None] * values, axis=0)
        return self.turns * np.sum(weights * values)

    def g(self, x):
        positions, weights = self._axial_nodes()
        values = single_loop_g(
            x, positions[:, None] if np.ndim(x) else positions,
            self.radius, self.magnetic_moment
        )
        if np.ndim(x):
            return self.turns * np.sum(weights[:, None] * values, axis=0)
        return self.turns * np.sum(weights * values)


@dataclass(frozen=True)
class PhysicalOscillator:
    mass: float
    spring_constant: float
    background_damping: float
    resistance: float
    coil: CoilModel

    @property
    def omega0(self):
        return np.sqrt(self.spring_constant / self.mass)

    @property
    def g_scale(self):
        return MU0 * self.coil.turns * self.coil.magnetic_moment / self.coil.radius**2

    @property
    def zeta_em(self):
        return self.g_scale**2 / (2.0 * self.mass * self.omega0 * self.resistance)

    def damping(self, x):
        return self.coil.g(x) ** 2 / self.resistance

    def simulate(self, x0, t_max, rtol=1e-10, atol=1e-12, max_step=0.05):
        """State=[x,v,Q0,Qem]; Q0 and Qem are cumulative energy losses."""
        def rhs(t, y):
            x, v, _, _ = y
            c_em = self.damping(x)
            acceleration = -(self.spring_constant * x + self.background_damping * v + c_em * v) / self.mass
            return [v, acceleration, self.background_damping * v**2, c_em * v**2]

        y0 = [x0, 0.0, 0.0, 0.0]
        return solve_ivp(
            rhs, (0.0, t_max), y0, method="DOP853",
            rtol=rtol, atol=atol, max_step=max_step, dense_output=True
        )

    def energy(self, solution):
        x, v, q0, qem = solution.sol.y if hasattr(solution, "sol") else solution.y
        mechanical = 0.5 * self.mass * v**2 + 0.5 * self.spring_constant * x**2
        return mechanical, q0, qem


def g_dimensionless(u, coil_offset):
    """G/G_* for one loop, with G_*=mu0*N*magnetic_moment/a^2."""
    z = coil_offset - np.asarray(u, dtype=float)
    return 1.5 * z / (1.0 + z**2) ** 2.5


def g_eff_squared(amplitude, coil_offset, quadrature_order=256):
    """Cycle-averaged g^2 weighted by v^2 for x=A*cos(theta)."""
    amplitude = np.asarray(amplitude, dtype=float)
    nodes, weights = cached_leggauss(quadrature_order)
    theta = np.pi * (nodes + 1.0)  # [0, 2*pi]
    theta_weights = np.pi * weights
    u = amplitude[..., None] * np.cos(theta)
    integrand = g_dimensionless(u, coil_offset) ** 2 * np.sin(theta) ** 2
    return np.sum(integrand * theta_weights, axis=-1) / np.pi


def simulate_dimensionless(
    u0, zeta_em, coil_offset=0.0, zeta0=0.0, tau_max=100.0,
    rtol=1e-10, atol=1e-12, max_step=0.1
):
    """Solve u''+2*zeta0*u'+2*zeta_em*g(u)^2*u'+u=0 with energy states."""
    def rhs(tau, y):
        u, v, _, _ = y
        em_rate = 2.0 * zeta_em * g_dimensionless(u, coil_offset) ** 2 * v**2
        return [
            v,
            -u - 2.0 * zeta0 * v - 2.0 * zeta_em * g_dimensionless(u, coil_offset) ** 2 * v,
            2.0 * zeta0 * v**2,
            em_rate,
        ]

    return solve_ivp(
        rhs, (0.0, tau_max), [u0, 0.0, 0.0, 0.0], method="DOP853",
        rtol=rtol, atol=atol, max_step=max_step, dense_output=True
    )


def simulate_averaged_amplitude(
    u0, zeta_em, coil_offset=0.0, zeta0=0.0, tau_max=100.0,
    rtol=1e-10, atol=1e-12, max_step=0.5
):
    """Slow-flow approximation dA/dtau=-zeta0*A-zeta_em*g_eff^2(A)*A."""
    def rhs(tau, y):
        amplitude = max(float(y[0]), 0.0)
        rate = zeta0 + zeta_em * float(g_eff_squared(amplitude, coil_offset))
        return [-rate * amplitude]

    return solve_ivp(
        rhs, (0.0, tau_max), [u0], method="DOP853",
        rtol=rtol, atol=atol, max_step=max_step, dense_output=True
    )


def centered_small_amplitude(u0, zeta_em, tau):
    """Leading-order centred-coil result with zeta0=0: A^(-2)=A0^(-2)+9*zeta_em*tau/8."""
    tau = np.asarray(tau, dtype=float)
    return u0 / np.sqrt(1.0 + (9.0 / 8.0) * zeta_em * u0**2 * tau)


def linear_dimensionless_solution(u0, zeta0, tau):
    """Analytical underdamped solution for u''+2*zeta0*u'+u=0, v(0)=0."""
    tau = np.asarray(tau, dtype=float)
    if not 0.0 <= zeta0 < 1.0:
        raise ValueError("This analytical expression requires 0 <= zeta0 < 1.")
    omega_d = np.sqrt(1.0 - zeta0**2)
    return np.exp(-zeta0 * tau) * (
        u0 * np.cos(omega_d * tau)
        + zeta0 * u0 / omega_d * np.sin(omega_d * tau)
    )
