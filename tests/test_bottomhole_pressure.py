# -*- coding: utf-8 -*-
"""
Bottomhole Pressure
===================

Covers :func:`superhot_wellbore.reservoir.bottomhole_pressure`: the
passes between the Darcy drawdown and the feedzone temperature, and
the root solve it turns to when a pass overshoots to a non-positive
bottomhole pressure or the passes do not converge. Passes that
converge must give exactly what they gave before that fallback.

Author: superhot-wellbore GEOPHIRES client
"""

import CoolProp.CoolProp as CP
import pytest

from superhot_wellbore import reservoir as core
from superhot_wellbore.wellbore_physics import fluid_properties_Ph

RESERVOIR = {'transmissivity_md_m': 1000.0, 'drainage_radius_m': 500.0}
WELL = {'diameter_m': 0.217}


def _passes(mdot, P_res, T_res, max_passes=3):
    """
    The iteration without the fallback: (P_bh, T_feedzone, dP) when
    successive feedzone temperatures agree within 1 C, else None.
    """
    h = CP.PropsSI('H', 'T', T_res + 273.15, 'P', P_res * 1e6, 'Water')
    T = T_res
    for _ in range(max_passes):
        dP = core.darcy_pressure_drop(mdot, P_res, T, RESERVOIR, WELL)
        P_bh = P_res - dP
        T_fz = fluid_properties_Ph(P_bh, h)['temperature_K'] - 273.15
        if abs(T_fz - T) < 1.0:
            return P_bh, T_fz, dP
        T = T_fz
    return None


def _residual(mdot, P_res, bh):
    """P_res - dP(T_feedzone) - P_bh, zero at the fixed point."""
    dP = core.darcy_pressure_drop(
        mdot, P_res, bh['T_feedzone_C'], RESERVOIR, WELL)
    return P_res - dP - bh['P_bh_MPa']


@pytest.mark.parametrize('mdot, P_res, T_res', [
    (40.0, 30.0, 300.0),  # liquid: one pass
    (40.0, 25.0, 400.0),  # superhot: three passes
])
def test_converging_passes_are_unchanged(mdot, P_res, T_res):
    expected = _passes(mdot, P_res, T_res)
    assert expected is not None
    bh = core.bottomhole_pressure(mdot, P_res, T_res, RESERVOIR, WELL)
    assert (bh['P_bh_MPa'], bh['T_feedzone_C'],
            bh['dP_reservoir_MPa']) == expected


def test_oscillating_passes_give_the_fixed_point():
    # The passes alternate between about 14 and 5 MPa; the third stops
    # at 5.2 MPa, far from the 9.0 MPa state they oscillate around.
    mdot, P_res, T_res = 37.21, 20.0, 450.0
    assert _passes(mdot, P_res, T_res) is None
    bh = core.bottomhole_pressure(mdot, P_res, T_res, RESERVOIR, WELL)
    assert bh['P_bh_MPa'] == pytest.approx(9.025, abs=0.01)
    assert _residual(mdot, P_res, bh) == pytest.approx(0.0, abs=1e-6)
    assert bh['dP_reservoir_MPa'] == pytest.approx(P_res - bh['P_bh_MPa'])


def test_overshooting_first_pass_gives_the_fixed_point():
    # The drawdown at the uncooled reservoir temperature is larger than
    # the reservoir pressure, so the first pass gives P_bh < 0.
    mdot, P_res, T_res = 42.17, 20.0, 450.0
    assert core.darcy_pressure_drop(
        mdot, P_res, T_res, RESERVOIR, WELL) > P_res
    bh = core.bottomhole_pressure(mdot, P_res, T_res, RESERVOIR, WELL)
    assert bh['P_bh_MPa'] > core.P_BH_MIN_MPA
    assert _residual(mdot, P_res, bh) == pytest.approx(0.0, abs=1e-6)


def test_flow_beyond_the_inflow_capacity_raises():
    with pytest.raises(ValueError, match='beyond the inflow capacity'):
        core.bottomhole_pressure(157.91, 30.0, 450.0, RESERVOIR, WELL)
