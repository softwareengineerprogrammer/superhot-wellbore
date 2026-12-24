"""
Wellbore March Verification
===========================

Code verification of wellbore_simulate(): does the forward-Euler
march solve Eqs. 4-5 of Scott (2026) correctly? The other test
modules check the march's bookkeeping and its behaviour in specific
regimes; these tests check the solution itself against results that
do not come from the march:

1. Adiabatic, frictionless limit. With no heat loss (U = 0) and a
   flow rate small enough that friction and kinetic energy vanish,
   Eqs. 4-5 reduce to dP = -rho g dz and dh = -g dz, so dh = dP/rho:
   the column is isentropic. Its wellhead state then follows from
   the equation of state alone: h_wh = h_fz - g L, and P_wh is the
   pressure at which the isentrope through the feedzone state has
   that enthalpy.
2. Energy-balance closure. With heat loss, the integrated energy
   equation is m (h_fz - h_wh) = m g L + m (v_wh^2 - v_fz^2)/2 + Q,
   with Q the heat lost to the rock, integrated here by the
   trapezoidal rule over the returned profiles.
3. Step-size convergence. Forward Euler is first order: halving the
   step should halve the change in the wellhead pressure, and the
   Richardson estimate of the error at the default 10 m step should
   be small.
4. Momentum-balance closure with convective acceleration
   (well_params 'convective_acceleration'). The integrated momentum
   equation is P_fz - P_wh = int (rho g + friction) dz
   + G^2 (1/rho_wh - 1/rho_fz), with G the mass flux: the pressure
   drop pays for the weight of the column, the wall friction and
   the gain in momentum flux. The integral is taken here by the
   trapezoidal rule over the returned profiles. Without the term the
   pressure drop balances the first two alone, and the momentum
   flux is unaccounted for.
5. The full momentum equation, integrated independently. The march
   takes the density gradient of the acceleration term from the
   previous step. In single-phase flow the same equations can be
   written as an explicit system, dP/dz and dh/dz from the equation
   of state's (drho/dP)_h and (drho/dh)_P, which divides by
   1 - (v/c)^2. A Runge-Kutta integration of that system is a
   reference that shares only the friction factor with the march.

Each case covers a regime of the paper: superheated vapor (an IDDP-1
-like well), a vapor that condenses into the dome, a liquid that
flashes, and a supercritical feed that crosses P_crit through the
IAPWS97 routing band. Measured values, with the march integrating
exactly the well depth (fix-k3-march-dz), CoolProp 8.0.0 and iapws
1.5.5:

- Isentropic limit, WHP error at 10 m / 2 m steps: superheated
  -0.12 / -0.03 kPa, flashing -10.1 / -2.0 kPa, supercritical
  -0.66 / -0.3 kPa (of 1.0, 6.1 and 3.7 MPa column pressure drops).
  The flashing error is pure discretization: it halves with the step
  (-5.1 kPa at 5 m, -1.0 kPa at 1 m). The supercritical floor of
  about 0.2 kPa is the IAPWS97 (march) versus IAPWS-95 (reference)
  difference. h_wh = h_fz - g L to 0.01 J/kg in every case.
- Energy closure: -0.16% to -0.40% at 10 m, -0.08% to -0.20% at 5 m,
  -0.03% to -0.08% at 2 m: the residual is the first-order
  difference between the march's start-of-step heat loss and the
  trapezoidal rule, and it vanishes with the step.
- Convergence, observed order from 20/10/5 m steps: 0.95-1.03.
  Richardson error at 10 m: +0.02 kPa (superheated, 20 kg/s),
  +3.2 kPa (IDDP-1-like, 48 kg/s), +0.2 kPa (supercritical,
  20 kg/s), -11 kPa (flashing, 90 kg/s; 0.5% of its 2.2 MPa WHP).
- Momentum closure with the acceleration term, residual over the
  pressure drop at 10 / 5 / 2 m: -0.23% / -0.12% / -0.05% (fast
  superheated vapor, 30 kg/s from 6 MPa), +0.14% / +0.07% / +0.03%
  (flashing, 90 kg/s), -0.07% / -0.04% / -0.01% (IDDP-1-like).
  Without the term the residual is the momentum flux and stays:
  -1.4% (49 kPa), -1.3% (108 kPa) and -0.5% (22 kPa). The term
  lowers the wellhead pressure by 74 kPa (3.1%), 153 kPa (7.0%)
  and 25 kPa (0.3%).
- Full momentum equation, march against the Runge-Kutta reference:
  +12.5 kPa at 10 m and +6.3 kPa at 5 m (fast superheated vapor),
  +3.4 and +1.7 kPa (IDDP-1-like); the Richardson estimates agree
  with the reference to 0.1 kPa. Without the term the published
  equations agree with their own reference to the same degree.

Run against the march before that fix (geophires-client at 3be9a9d),
which integrated one step past the wellhead, the three isentropic
tests fail (h_wh falls g * delta_z below h_fz - g L) and so do the
flashing and IDDP-1-like convergence tests.

References
----------
Scott, S.W. (2026). Thermo-hydraulic drivers of superhot geothermal
    well performance. Geothermics 141, 103784.
    https://doi.org/10.1016/j.geothermics.2026.103784
"""

import warnings

import CoolProp.CoolProp as CP
import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from superhot_wellbore.reservoir import rock_temperature_linear
from superhot_wellbore.wellbore_physics import (
    DEFAULT_WELL_PARAMS,
    GRAVITY,
    acceleration_pressure_gradient,
    fluid_properties_Ph,
    friction_factor,
    reynolds_number,
    wellbore_simulate,
)

# ====================================================================
# HELPERS
# ====================================================================


def _h_TP(T_C, P_MPa):
    """Specific enthalpy [J/kg] at (T, P)."""
    return CP.PropsSI('H', 'T', T_C + 273.15, 'P', P_MPa * 1e6, 'Water')


def _march(
    P_bh_MPa,
    h_fz_Jkg,
    mdot,
    depth_m,
    T_bottom_C,
    delta_z_m,
    heat_loss_factor=DEFAULT_WELL_PARAMS['heat_loss_factor'],
    convective_acceleration=False,
):
    """
    March a well with a linear rock profile (10 C at the surface,
    T_bottom_C at depth) and return the profiles as arrays.
    """
    wp = dict(DEFAULT_WELL_PARAMS)
    wp.update(
        {
            'depth_m': depth_m,
            'delta_z_m': delta_z_m,
            'heat_loss_factor': heat_loss_factor,
            'convective_acceleration': convective_acceleration,
        }
    )
    rock = rock_temperature_linear(wp, T_bottom_C)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        profiles = wellbore_simulate(P_bh_MPa, h_fz_Jkg, mdot, rock, wp)
    names = ('T_C', 'P_MPa', 'h_MJkg', 'v_ms', 'x', 'T_rock_C')
    out = {name: np.array([value for _, value in profile]) for name, profile in zip(names, profiles[:6])}
    out['depth_m'] = np.array([d for d, _ in profiles[1]], dtype=float)
    assert out['depth_m'][-1] == 0, 'the march reached the wellhead'
    return out


def _isentropic_wellhead_pressure(P_bh_MPa, h_fz_Jkg, depth_m):
    """
    Wellhead pressure [MPa] of an adiabatic, frictionless column: the
    pressure at which the feedzone isentrope (IAPWS-95, CoolProp)
    reaches h_fz - g L.
    """
    s_fz = CP.PropsSI('S', 'P', P_bh_MPa * 1e6, 'H', h_fz_Jkg, 'Water')
    h_wh = h_fz_Jkg - GRAVITY * depth_m

    def residual(P_MPa):
        return CP.PropsSI('H', 'P', P_MPa * 1e6, 'S', s_fz, 'Water') - h_wh

    return brentq(residual, 0.1, P_bh_MPa, xtol=1e-10)


def _trapezoid(values, depths):
    """Trapezoidal integral over depth, positive upward."""
    return float(np.sum(0.5 * (values[1:] + values[:-1]) * (depths[:-1] - depths[1:])))


def _energy_closure(march, mdot):
    """
    Relative residual of m (h_fz - h_wh) = m g L + m d(v^2/2) + Q.
    """
    U = DEFAULT_WELL_PARAMS['heat_loss_factor']
    h = march['h_MJkg'] * 1e6
    v = march['v_ms']
    L = march['depth_m'][0] - march['depth_m'][-1]
    Q = _trapezoid(U * (march['T_C'] - march['T_rock_C']), march['depth_m'])
    lhs = mdot * (h[0] - h[-1])
    rhs = mdot * GRAVITY * L + mdot * (v[-1] ** 2 - v[0] ** 2) / 2.0 + Q
    return (lhs - rhs) / lhs


# ====================================================================
# CASES
# ====================================================================

# (P_bh [MPa], h_fz [J/kg], depth [m], T_bottom [C])
_ADIABATIC_CASES = {
    'superheated vapor, 16.4 MPa, 530 C, 2100 m': (16.4, _h_TP(530, 16.4), 2100, 530),
    'flashing liquid, 10 MPa, 300 C, 2000 m': (10.0, _h_TP(300, 10.0), 2000, 300),
    'supercritical, 25 MPa, 500 C, 4500 m': (25.0, _h_TP(500, 25.0), 4500, 500),
}

# (P_bh [MPa], h_fz [J/kg], mdot [kg/s], depth [m], T_bottom [C])
_HEATED_CASES = {
    'superheated vapor, 16.4 MPa, 530 C, 20 kg/s': (16.4, _h_TP(530, 16.4), 20.0, 2100, 530),
    'vapor into the dome, 8 MPa, 2.78 MJ/kg, 10 kg/s': (8.0, 2.78e6, 10.0, 2000, 300),
    'flashing liquid, 10 MPa, 300 C, 90 kg/s': (10.0, _h_TP(300, 10.0), 90.0, 2000, 300),
    'supercritical, 25 MPa, 500 C, 20 kg/s': (25.0, _h_TP(500, 25.0), 20.0, 4500, 500),
}

_CONVERGENCE_CASES = dict(_HEATED_CASES)
del _CONVERGENCE_CASES['vapor into the dome, 8 MPa, 2.78 MJ/kg, 10 kg/s']
_CONVERGENCE_CASES['IDDP-1-like, 12 MPa sandface, 48 kg/s'] = (12.0, _h_TP(500, 16.11), 48.0, 2100, 500)

# Small enough that friction (about 0.3 kPa over the superheated
# column at 0.5 kg/s) and kinetic energy are negligible
_ADIABATIC_MDOT_KGS = 0.05


# ====================================================================
# 1. ADIABATIC, FRICTIONLESS LIMIT: AN ISENTROPIC COLUMN
# ====================================================================


@pytest.mark.slow
@pytest.mark.parametrize('case', list(_ADIABATIC_CASES))
def test_adiabatic_column_follows_the_isentrope(case):
    """
    With U = 0 and negligible friction, the wellhead enthalpy is
    h_fz - g L and the wellhead pressure that of the feedzone
    isentrope at that enthalpy, within 0.25% of the column pressure
    drop at the default 10 m step and 0.05% at 2 m.
    """
    P_bh, h_fz, depth, T_bottom = _ADIABATIC_CASES[case]
    P_ref = _isentropic_wellhead_pressure(P_bh, h_fz, depth)
    column = P_bh - P_ref
    for delta_z, tolerance in ((10, 0.0025), (2, 0.0005)):
        march = _march(P_bh, h_fz, _ADIABATIC_MDOT_KGS, depth, T_bottom, delta_z, heat_loss_factor=0.0)
        h_wh = march['h_MJkg'][-1] * 1e6
        assert h_wh == pytest.approx(h_fz - GRAVITY * depth, abs=1.0), f'h_wh at {delta_z} m step'
        error = march['P_MPa'][-1] - P_ref
        assert abs(error) < tolerance * column, (
            f'{delta_z} m step: WHP {march["P_MPa"][-1]:.5f} MPa, '
            f'isentropic {P_ref:.5f} MPa, error {error * 1e3:+.2f} kPa'
        )


# ====================================================================
# 2. ENERGY-BALANCE CLOSURE
# ====================================================================


@pytest.mark.slow
@pytest.mark.parametrize('case', list(_HEATED_CASES))
def test_energy_balance_closes_at_first_order(case):
    """
    The enthalpy drop balances gravity, kinetic energy and the
    integrated heat loss to within 0.5% at the default 10 m step, and
    the residual halves with the step (first-order closure).
    """
    P_bh, h_fz, mdot, depth, T_bottom = _HEATED_CASES[case]
    closure_10 = _energy_closure(_march(P_bh, h_fz, mdot, depth, T_bottom, 10), mdot)
    closure_5 = _energy_closure(_march(P_bh, h_fz, mdot, depth, T_bottom, 5), mdot)
    assert abs(closure_10) < 0.005, f'closure {closure_10:+.4%} at 10 m'
    assert 0.4 < closure_5 / closure_10 < 0.6, f'closure {closure_10:+.4%} at 10 m, {closure_5:+.4%} at 5 m'


# ====================================================================
# 3. STEP-SIZE CONVERGENCE
# ====================================================================


@pytest.mark.slow
@pytest.mark.parametrize('case', list(_CONVERGENCE_CASES))
def test_wellhead_pressure_converges_at_first_order(case):
    """
    Observed order of the WHP from 20, 10 and 5 m steps is about one,
    and the Richardson estimate of the error at the default 10 m step
    is under 15 kPa and 1% of the WHP.
    """
    P_bh, h_fz, mdot, depth, T_bottom = _CONVERGENCE_CASES[case]
    whp = {delta_z: _march(P_bh, h_fz, mdot, depth, T_bottom, delta_z)['P_MPa'][-1] for delta_z in (20, 10, 5)}
    order = np.log2((whp[20] - whp[10]) / (whp[10] - whp[5]))
    assert 0.7 < order < 1.3, f'observed order {order:.2f}'
    # First-order Richardson: whp(0) ~ 2 whp(5) - whp(10)
    error_10 = whp[10] - (2.0 * whp[5] - whp[10])
    assert abs(error_10) < 0.015, f'error at 10 m {error_10 * 1e3:+.2f} kPa'
    assert abs(error_10) < 0.01 * whp[10]


# ====================================================================
# 4. MOMENTUM-BALANCE CLOSURE WITH CONVECTIVE ACCELERATION
# ====================================================================

_AREA_M2 = np.pi * (DEFAULT_WELL_PARAMS['diameter_m'] / 2.0) ** 2

# (P_bh [MPa], h_fz [J/kg], mdot [kg/s], depth [m], T_bottom [C])
_ACCELERATION_CASES = {
    'fast superheated vapor, 6 MPa, 450 C, 30 kg/s': (6.0, _h_TP(450, 6.0), 30.0, 2100, 450),
    'flashing liquid, 10 MPa, 300 C, 90 kg/s': (10.0, _h_TP(300, 10.0), 90.0, 2000, 300),
    'IDDP-1-like, 12 MPa sandface, 48 kg/s': (12.0, _h_TP(500, 16.11), 48.0, 2100, 500),
}

# The single-phase ones, for the reference integration
_FULL_MOMENTUM_CASES = [case for case in _ACCELERATION_CASES if 'flashing' not in case]


def _momentum_terms(march, mdot):
    """
    Pressure drop, gravity plus friction integral and momentum flux
    gain [Pa] of a march, from its profiles.
    """
    diameter = DEFAULT_WELL_PARAMS['diameter_m']
    G = mdot / _AREA_M2
    v = march['v_ms']
    rho = G / v
    mu = np.array([fluid_properties_Ph(P, h * 1e6)['viscosity_Pas'] for P, h in zip(march['P_MPa'], march['h_MJkg'])])
    friction = np.array(
        [
            friction_factor(reynolds_number(v_i, diameter, rho_i, mu_i), diameter, DEFAULT_WELL_PARAMS['roughness_m'])
            * rho_i
            * v_i**2
            / (2.0 * diameter)
            for v_i, rho_i, mu_i in zip(v, rho, mu)
        ]
    )
    drop = (march['P_MPa'][0] - march['P_MPa'][-1]) * 1e6
    static = _trapezoid(rho * GRAVITY + friction, march['depth_m'])
    flux = G**2 * (1.0 / rho[-1] - 1.0 / rho[0])
    return drop, static, flux


def test_acceleration_gradient_is_the_momentum_flux_gradient():
    """
    -(G^2 / rho^2) drho/dz is d(G^2 / rho)/dz: positive for a fluid
    that expands on the way up, zero for a constant density.
    """
    mdot, area = 48.0, _AREA_M2
    G = mdot / area
    rho, drho = 40.0, -0.004
    expected = (G**2 / (rho + drho) - G**2 / rho) / 1.0
    assert acceleration_pressure_gradient(mdot, rho, drho, area) == pytest.approx(expected, rel=1e-3)
    assert acceleration_pressure_gradient(mdot, rho, drho, area) > 0, 'expansion costs pressure'
    assert acceleration_pressure_gradient(mdot, rho, 0.0, area) == 0.0


def test_acceleration_is_off_by_default():
    """The default march is Eq. 4 of Scott (2026), without the term."""
    assert DEFAULT_WELL_PARAMS['convective_acceleration'] is False
    P_bh, h_fz, mdot, depth, T_bottom = _ACCELERATION_CASES['IDDP-1-like, 12 MPa sandface, 48 kg/s']
    wp = {k: v for k, v in DEFAULT_WELL_PARAMS.items() if k != 'convective_acceleration'}
    wp.update({'depth_m': depth, 'delta_z_m': 10})
    rock = rock_temperature_linear(wp, T_bottom)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        default = wellbore_simulate(P_bh, h_fz, mdot, rock, wp)
    explicit = _march(P_bh, h_fz, mdot, depth, T_bottom, 10, convective_acceleration=False)
    assert default[1][-1][1] == explicit['P_MPa'][-1]


@pytest.mark.slow
@pytest.mark.parametrize('case', list(_ACCELERATION_CASES))
def test_momentum_balance_closes_with_acceleration(case):
    """
    With the term, the pressure drop balances gravity, friction and
    the momentum flux gain to within 0.3% at the default 10 m step,
    and the residual halves with the step. Without it the pressure
    drop balances gravity and friction alone, the momentum flux gain
    (0.5% to 1.4% of the drop here) is left over, and the wellhead
    pressure is higher.
    """
    P_bh, h_fz, mdot, depth, T_bottom = _ACCELERATION_CASES[case]

    residual = {}
    for delta_z in (10, 5):
        drop, static, flux = _momentum_terms(
            _march(P_bh, h_fz, mdot, depth, T_bottom, delta_z, convective_acceleration=True), mdot
        )
        residual[delta_z] = (drop - static - flux) / drop
    assert abs(residual[10]) < 0.003, f'closure {residual[10]:+.4%} at 10 m'
    assert 0.4 < residual[5] / residual[10] < 0.6, f'closure {residual[10]:+.4%} at 10 m, {residual[5]:+.4%} at 5 m'

    without = _march(P_bh, h_fz, mdot, depth, T_bottom, 10)
    drop, static, flux = _momentum_terms(without, mdot)
    assert abs(drop - static) / drop < 0.003, 'gravity and friction alone balance the published equation'
    assert flux / drop > 0.004, f'momentum flux gain {flux / drop:.4%} of the drop'
    assert abs(drop - static - flux) > 0.8 * flux, 'and it is unaccounted for'

    with_term = _march(P_bh, h_fz, mdot, depth, T_bottom, 10, convective_acceleration=True)
    assert with_term['P_MPa'][-1] < without['P_MPa'][-1], 'accelerating the fluid costs wellhead pressure'


# ====================================================================
# 5. THE FULL MOMENTUM EQUATION, INTEGRATED INDEPENDENTLY
# ====================================================================


def _reference_wellhead_pressure(P_bh_MPa, h_fz_Jkg, mdot, depth_m, T_bottom_C, convective_acceleration):
    """
    Wellhead pressure [MPa] from a Runge-Kutta integration of the
    momentum and energy equations as an explicit system (single-phase
    states, IAPWS-95). With R = drho/dz = rho_P P' + rho_h h',

        P' = -(rho g + F) + a R          (a = G^2 / rho^2; a R is the
                                          acceleration term)
        h' = -(g + q) + (a / rho) R      (q the heat loss per kg and m)

    which gives R = -[rho_P (rho g + F) + rho_h (g + q)] / (1 - Ma^2),
    since rho_P + rho_h / rho = 1 / c^2. Without the acceleration term
    P' = -(rho g + F) and h' follows from the second line alone.
    """
    diameter = DEFAULT_WELL_PARAMS['diameter_m']
    U = DEFAULT_WELL_PARAMS['heat_loss_factor']
    G = mdot / _AREA_M2
    state = CP.AbstractState('HEOS', 'Water')

    def gradients(distance_up, y):
        P, h = y
        state.update(CP.HmassP_INPUTS, h, P)
        rho, mu, T = state.rhomass(), state.viscosity(), state.T()
        v = G / rho
        f = friction_factor(reynolds_number(v, diameter, rho, mu), diameter, DEFAULT_WELL_PARAMS['roughness_m'])
        static = rho * GRAVITY + f * rho * v**2 / (2.0 * diameter)
        T_rock = 10.0 + (T_bottom_C - 10.0) * (depth_m - distance_up) / depth_m + 273.15
        heat = GRAVITY + (U / mdot) * (T - T_rock)
        rho_P = state.first_partial_deriv(CP.iDmass, CP.iP, CP.iHmass)
        rho_h = state.first_partial_deriv(CP.iDmass, CP.iHmass, CP.iP)
        a = G**2 / rho**2
        if convective_acceleration:
            R = -(rho_P * static + rho_h * heat) / (1.0 - a * (rho_P + rho_h / rho))
            return [-static + a * R, -heat + (a / rho) * R]
        dP = -static
        return [dP, (-heat + (a / rho) * rho_P * dP) / (1.0 - (a / rho) * rho_h)]

    solution = solve_ivp(gradients, (0.0, depth_m), [P_bh_MPa * 1e6, h_fz_Jkg], rtol=1e-10, atol=1e-6)
    assert solution.success, solution.message
    return solution.y[0, -1] / 1e6


@pytest.mark.slow
@pytest.mark.parametrize('convective_acceleration', (True, False))
@pytest.mark.parametrize('case', _FULL_MOMENTUM_CASES)
def test_march_converges_to_the_full_momentum_equation(case, convective_acceleration):
    """
    The march, which takes the density gradient of the acceleration
    term from the previous step, converges at first order to the
    explicit system with its 1 - Ma^2 quotient: within 15 kPa at the
    default 10 m step and, by Richardson extrapolation of the 10 and
    5 m steps, within 0.5 kPa. So does the march without the term to
    the published equations.
    """
    P_bh, h_fz, mdot, depth, T_bottom = _ACCELERATION_CASES[case]
    reference = _reference_wellhead_pressure(P_bh, h_fz, mdot, depth, T_bottom, convective_acceleration)
    whp = {
        delta_z: _march(P_bh, h_fz, mdot, depth, T_bottom, delta_z, convective_acceleration=convective_acceleration)[
            'P_MPa'
        ][-1]
        for delta_z in (10, 5)
    }
    assert abs(whp[10] - reference) < 0.015, f'10 m: {(whp[10] - reference) * 1e3:+.2f} kPa'
    assert abs(whp[5] - reference) < 0.6 * abs(whp[10] - reference), 'the error halves with the step'
    richardson = 2.0 * whp[5] - whp[10]
    assert abs(richardson - reference) < 0.0005, f'Richardson: {(richardson - reference) * 1e3:+.3f} kPa'
