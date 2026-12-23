"""
Surface Power Cycle
===================

Covers :mod:`superhot_wellbore.power_cycle`: cycle selection from the
wellhead state, the First and Second Law bounds that any reported
efficiency has to respect, the DiPippo/Baumann turbine expansion, and
the exergy bookkeeping. The module is a chain of thermodynamic state
lookups, so a wrong branch or a dropped term does not raise -- it just
returns a plausible-looking power number. These tests pin the branch
points and the algebra against CoolProp and against the textbook
equations they were taken from.

Ported from the self-test block that used to live at the bottom of
power_cycle.py; the expected values, tolerances and literature
citations are carried over unchanged.

Author: Samuel W. Scott
"""

import warnings

import CoolProp.CoolProp as CP
import numpy as np
import pytest
from scipy.optimize import brentq

from superhot_wellbore.power_cycle import (
    DEFAULT_POWER_PARAMS,
    _baumann_efficiency,
    _dipippo_outlet_enthalpy,
    _dry_stage_end_pressure,
    _flash_cycle,
    _merge_params,
    _two_stage_turbine,
    dry_steam_specific_work,
    is_dense_supercritical,
    power_cycle_analysis,
)

# ====================================================================
# HELPERS
# ====================================================================


def _h_MJkg(T_C, P_MPa):
    """Compute enthalpy [MJ/kg] from (T, P) for test inputs."""
    return CP.PropsSI('H', 'T', T_C + 273.15, 'P', P_MPa * 1e6, 'Water') / 1e6


def _mock_cm(mass_flow, P_whp, h_surface_MJkg, h_feedzone_MJkg=None, P_bh_MPa=None):
    """Build a mock coupled_model output dict for testing."""
    d = {
        'mass_flow_kgs': mass_flow,
        'whp_MPa': P_whp,
        'h_surface_MJkg': h_surface_MJkg,
        'success': True,
    }
    if h_feedzone_MJkg is not None:
        d['h_feedzone_MJkg'] = h_feedzone_MJkg
    if P_bh_MPa is not None:
        d['P_bh_MPa'] = P_bh_MPa
    return d


def _h_saturated_MJkg(P_MPa, quality):
    """Saturated enthalpy [MJ/kg] at a pressure and quality."""
    return CP.PropsSI('H', 'P', P_MPa * 1e6, 'Q', quality, 'Water') / 1e6


def _h_two_phase_MJkg(P_MPa):
    """Enthalpy [MJ/kg] midway between h_f and h_g at a pressure."""
    return 0.5 * (_h_saturated_MJkg(P_MPa, 0) + _h_saturated_MJkg(P_MPa, 1))


def _moisture_warnings(caught):
    """Filter recorded warnings down to the moisture warning."""
    return [x for x in caught if 'quality' in str(x.message).lower() or 'moisture' in str(x.message).lower()]


# ====================================================================
# 1. CYCLE SELECTION LOGIC
# ====================================================================


class TestCycleSelection:
    """
    Superheated/supercritical vapor at the wellhead should route to
    the binary cycle. Two-phase mixture should route to flash.
    The threshold is h_sat_vapor(WHP) + superheat_margin_Jkg.
    """

    def test_superheated_inlet_selects_binary(self):
        """Superheated: 480 C at 10 MPa -> well above saturation."""
        r = power_cycle_analysis(_mock_cm(30.0, 10.0, _h_MJkg(480.0, 10.0)))
        assert r['cycle'] == 'binary', f'got {r["cycle"]}'

    def test_two_phase_inlet_selects_flash(self):
        """Two-phase: h midway between h_f and h_g at 5 MPa."""
        r = power_cycle_analysis(_mock_cm(50.0, 5.0, _h_two_phase_MJkg(5.0)))
        assert r['cycle'] == 'flash', f'got {r["cycle"]}'


class TestSupercriticalWellhead:
    """
    Above the critical pressure (22.064 MPa) there is no saturated
    vapor state to compare against, but the wellhead fluid is
    single-phase and the analysis must still run. A deep superhot
    well (450 C reservoir at 10-12 km) reaches the wellhead as a
    dense, liquid-like supercritical fluid at 24-26 MPa and ~375 C:
    it flashes like the same enthalpy just below P_crit would. A
    vapor-like supercritical fluid routes to the binary cycle.
    """

    P_CRIT = 22.064

    @staticmethod
    def _analyse(cm):
        """Run the analysis, failing the test on any failure warning."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = power_cycle_analysis(cm)
        failures = [x for x in caught if 'failed' in str(x.message)]
        assert not failures, [str(x.message) for x in failures]
        return r

    def test_liquid_like_supercritical_wellhead_flashes(self):
        """375 C at 26 MPa: h ~ 1.83 MJ/kg, rho ~ 520 kg/m3."""
        r = self._analyse(_mock_cm(60.0, 26.0, _h_MJkg(375.0, 26.0)))
        assert r['success'], r
        assert r['cycle'] == 'flash', f'got {r["cycle"]}'
        assert np.isfinite(r['power_MWe']) and r['power_MWe'] > 0
        assert 0 < r['eta_utilization'] < 1
        assert np.isfinite(r['exergy_rate_MW']) and r['exergy_rate_MW'] > 0

    def test_vapor_like_supercritical_wellhead_selects_binary(self):
        """500 C at 25 MPa: h ~ 3.17 MJ/kg, rho ~ 90 kg/m3."""
        r = self._analyse(_mock_cm(30.0, 25.0, _h_MJkg(500.0, 25.0)))
        assert r['success'], r
        assert r['cycle'] == 'binary', f'got {r["cycle"]}'
        assert np.isfinite(r['power_MWe']) and r['power_MWe'] > 0

    @pytest.mark.parametrize(
        'h_MJkg, expected_cycle',
        [
            (1.9, 'flash'),
            (3.0, 'binary'),
        ],
    )
    def test_selection_is_continuous_across_critical_pressure(self, h_MJkg, expected_cycle):
        """
        The same wellhead enthalpy 1% below and 1% above P_crit must
        select the same cycle and give practically the same power.
        """
        below = self._analyse(_mock_cm(60.0, 0.99 * self.P_CRIT, h_MJkg))
        above = self._analyse(_mock_cm(60.0, 1.01 * self.P_CRIT, h_MJkg))
        assert below['success'] and above['success']
        assert below['cycle'] == expected_cycle, below['cycle']
        assert above['cycle'] == expected_cycle, above['cycle']
        assert above['power_MWe'] == pytest.approx(below['power_MWe'], rel=0.02)

    def test_selection_enthalpy_matches_saturation_below_critical(self):
        """Below P_crit the helper is exactly h_g(P): no behaviour change."""
        from superhot_wellbore.power_cycle import _cycle_selection_enthalpy

        for P in (1.0, 10.0, 21.0, 22.0):
            assert _cycle_selection_enthalpy(P) == pytest.approx(_h_saturated_MJkg(P, 1) * 1e6)

    def test_selection_enthalpy_continuous_at_critical_pressure(self):
        """The continuation joins h_g(P) at the critical point."""
        from superhot_wellbore.power_cycle import _cycle_selection_enthalpy

        just_below = _cycle_selection_enthalpy(self.P_CRIT - 1e-4)
        at = _cycle_selection_enthalpy(self.P_CRIT)
        assert at == pytest.approx(just_below, rel=0.005)
        assert _cycle_selection_enthalpy(30.0) == at

    @pytest.mark.parametrize(
        'P_MPa, h_MJkg, expected',
        [
            (25.0, 1.7, True),  # dense, liquid-like: this module flashes it
            (25.0, 2.8, False),  # vapor-like: binary cycle
            (15.0, 1.7, False),  # sub-critical: not supercritical at all
        ],
    )
    def test_is_dense_supercritical(self, P_MPa, h_MJkg, expected):
        """
        The public dense-vs-vapor-like test that GEOPHIRES uses to
        route a supercritical wellhead draws the same line as the
        cycle selection: below the continued boundary enthalpy at or
        above P_crit, and never below P_crit.
        """
        assert is_dense_supercritical(P_MPa, h_MJkg) is expected

    def test_is_dense_supercritical_is_exported_by_the_client(self):
        """GEOPHIRES reaches it through the client facade."""
        from superhot_wellbore import client

        assert client.is_dense_supercritical is is_dense_supercritical
        assert 'is_dense_supercritical' in client.__all__
        assert not is_dense_supercritical(float('nan'), 1.7), 'a non-finite state is not dense'


# ====================================================================
# 2. FIRST LAW CONSISTENCY (BINARY CYCLE)
# ====================================================================


class TestFirstLawConsistency:
    """
    For a binary cycle, the thermal efficiency must satisfy:
      0 < eta_th < 1  (cannot produce more work than heat input)
    Typical geothermal binary plants: eta_th ~ 10-25% (DiPippo,
    2016, Sec. 8.2.5; Mines, 2016, Sec. 13.3.2).
    """

    @pytest.mark.parametrize(
        'T_C, P_MPa',
        [
            (400, 5.0),
            (480, 10.0),
            (550, 15.0),
        ],
        ids=['400C/5MPa', '480C/10MPa', '550C/15MPa'],
    )
    def test_thermal_efficiency_between_zero_and_one(self, T_C, P_MPa):
        """0 < eta_th < 1 for every superheated binary inlet."""
        r = power_cycle_analysis(_mock_cm(30.0, P_MPa, _h_MJkg(T_C, P_MPa)))
        assert r['success'], 'analysis succeeded'
        assert r['cycle'] == 'binary', f'got {r["cycle"]}'
        assert 0 < r['eta_thermal'] < 1.0, f'eta_th = {r["eta_thermal"]:.3f}'

    @pytest.mark.parametrize(
        'T_C, P_MPa',
        [
            (400, 5.0),
            (480, 10.0),
            (550, 15.0),
        ],
        ids=['400C/5MPa', '480C/10MPa', '550C/15MPa'],
    )
    def test_specific_output_equals_power_over_mass_flow(self, T_C, P_MPa):
        """Specific output must equal power / mass flow."""
        r = power_cycle_analysis(_mock_cm(30.0, P_MPa, _h_MJkg(T_C, P_MPa)))
        assert r['success'], 'analysis succeeded'
        assert r['cycle'] == 'binary', f'got {r["cycle"]}'
        w_check = r['power_MWe'] / 30.0
        assert r['specific_output_MJkg'] == pytest.approx(w_check, abs=1e-6), f'w = W/m = {w_check:.4f} MJ/kg'


# ====================================================================
# 3. SECOND LAW BOUNDS (BOTH CYCLES)
# ====================================================================


def _second_law_case(label):
    """Build one of the Second Law operating points by label."""
    if label == 'binary 480C/10MPa':
        return _mock_cm(30.0, 10.0, _h_MJkg(480, 10.0))
    if label == 'flash h=2-phase/5MPa':
        return _mock_cm(50.0, 5.0, _h_two_phase_MJkg(5.0))
    return _mock_cm(20.0, 4.0, _h_MJkg(440, 4.0))


class TestSecondLawBounds:
    """
    Utilization efficiency must satisfy 0 < eta_u < 1 for any
    feasible operating condition. It can never exceed 1 because
    that would violate the Second Law of thermodynamics.
    """

    @pytest.mark.parametrize(
        'label',
        [
            'binary 480C/10MPa',
            'flash h=2-phase/5MPa',
            'binary 440C/4MPa',
        ],
    )
    def test_utilization_efficiency_between_zero_and_one(self, label):
        """0 < eta_u < 1 at every feasible operating point."""
        r = power_cycle_analysis(_second_law_case(label))
        assert r['success'], 'analysis succeeded'
        assert 0 < r['eta_utilization'] < 1.0, f'eta_u = {r["eta_utilization"]:.3f}'

    @pytest.mark.parametrize(
        'label',
        [
            'binary 480C/10MPa',
            'flash h=2-phase/5MPa',
            'binary 440C/4MPa',
        ],
    )
    def test_exergy_rate_is_positive(self, label):
        """The inlet exergy rate must be strictly positive."""
        r = power_cycle_analysis(_second_law_case(label))
        assert r['success'], 'analysis succeeded'
        assert r['exergy_rate_MW'] > 0, f'E = {r["exergy_rate_MW"]:.2f} MW'


# ====================================================================
# 4. DIPIPPO EQUATION: OUTLET ENTHALPY BOUNDS
# ====================================================================


def _dipippo_expansion(P_in_MPa):
    """Expand saturated vapor at P_in and return the state set."""
    P_cond = DEFAULT_POWER_PARAMS['P_condenser_MPa']
    eta_td = DEFAULT_POWER_PARAMS['eta_turbine_dry']
    h_in = CP.PropsSI('H', 'P', P_in_MPa * 1e6, 'Q', 1, 'Water')
    s_in = CP.PropsSI('S', 'P', P_in_MPa * 1e6, 'Q', 1, 'Water')
    h_is = CP.PropsSI('H', 'S', s_in, 'P', P_cond * 1e6, 'Water')
    h_f = CP.PropsSI('H', 'P', P_cond * 1e6, 'Q', 0, 'Water')
    h_g = CP.PropsSI('H', 'P', P_cond * 1e6, 'Q', 1, 'Water')
    h_c = _dipippo_outlet_enthalpy(h_in, h_is, h_f, h_g, eta_td)
    return h_in, h_is, h_f, h_g, h_c


class TestDiPippoOutletEnthalpy:
    """
    The actual turbine outlet enthalpy h_c from the DiPippo
    implicit equation must satisfy h_is < h_c < h_in, where
    h_is is the isentropic outlet enthalpy. This verifies that
    the Baumann correction produces a physically reasonable
    result between the ideal (isentropic) and no-work limits.
    """

    @pytest.mark.parametrize('P_in', [1.0, 5.0, 10.0], ids=['1 MPa sat vapor', '5 MPa sat vapor', '10 MPa sat vapor'])
    def test_outlet_enthalpy_between_isentropic_and_inlet(self, P_in):
        """h_is < h_c < h_in for every inlet pressure."""
        h_in, h_is, h_f, h_g, h_c = _dipippo_expansion(P_in)
        assert h_is < h_c < h_in, f'h_is={h_is / 1e3:.1f}, h_c={h_c / 1e3:.1f}, h_in={h_in / 1e3:.1f}'

    @pytest.mark.parametrize('P_in', [1.0, 5.0, 10.0], ids=['1 MPa sat vapor', '5 MPa sat vapor', '10 MPa sat vapor'])
    def test_exit_quality_between_zero_and_one(self, P_in):
        """Exit quality should be between 0 and 1."""
        h_in, h_is, h_f, h_g, h_c = _dipippo_expansion(P_in)
        x_c = (h_c - h_f) / (h_g - h_f)
        assert 0 < x_c < 1, f'x = {x_c:.3f}'

    @pytest.mark.parametrize('eta_td', [0.85, 0.75], ids=['eta_td=0.85', 'eta_td=0.75'])
    @pytest.mark.parametrize('P_in', [1.0, 5.0, 10.0], ids=['1 MPa sat vapor', '5 MPa sat vapor', '10 MPa sat vapor'])
    def test_outlet_satisfies_the_baumann_rule(self, P_in, eta_td):
        """
        Eq. 5.15 is the solution of the Baumann rule for a saturated
        vapor inlet: the work is eta_td * (1 + x_out) / 2 times the
        isentropic work, with x_out the outlet's own quality.
        """
        h_in, h_is, h_f, h_g, _ = _dipippo_expansion(P_in)
        h_c = _dipippo_outlet_enthalpy(h_in, h_is, h_f, h_g, eta_td)
        x_c = (h_c - h_f) / (h_g - h_f)
        assert h_in - h_c == pytest.approx(eta_td * (1.0 + x_c) / 2.0 * (h_in - h_is), rel=1e-12)

    def test_saturated_steam_from_1_MPa_to_10_kPa(self):
        """
        DiPippo (2012, Eqs. 5.15-5.16) for saturated steam from 1 MPa
        to the 10 kPa condenser: h_in = 2777.1, h_is = 2085.1,
        h_f = 191.8 and h_g = 2583.9 kJ/kg give A = 294.1 kJ/kg,
        h_out = 2232.1 kJ/kg and 545.0 kJ/kg of work (x_out = 0.853,
        eta_tw = 0.787), through the turbine model the flash cycle
        and dry_steam_specific_work use.
        """
        assert dry_steam_specific_work(1.0) * 1e3 == pytest.approx(545.0, abs=0.5), 'kJ/kg'


# ====================================================================
# 5. FLASH CYCLE: MONOTONIC POWER WITH ENTHALPY
# ====================================================================


def test_flash_power_increases_with_enthalpy():
    """
    At fixed WHP and flash pressure, increasing the inlet enthalpy
    increases the separator steam fraction (Eq. 5.7) and therefore
    the turbine mass flow and power output. This tests the entire
    flash path from lever rule through turbine expansion.
    """
    P_flash_test = 5.0  # MPa (WHP for the flash cases)
    P_flash_sep = DEFAULT_POWER_PARAMS['P_flash_MPa']  # 1.0 MPa
    h_f_fl = _h_saturated_MJkg(P_flash_sep, 0)
    h_g_fl = _h_saturated_MJkg(P_flash_sep, 1)

    # Enthalpy values spanning the two-phase dome at 1 MPa flash
    h_vals = np.linspace(h_f_fl + 0.05, h_g_fl - 0.05, 6)
    powers = []
    for h_val in h_vals:
        r = power_cycle_analysis(_mock_cm(50.0, P_flash_test, h_val))
        if r['success']:
            powers.append(r['power_MWe'])
        else:
            powers.append(np.nan)

    valid = [p for p in powers if not np.isnan(p)]
    assert all(valid[i] <= valid[i + 1] for i in range(len(valid) - 1)), f'powers = {[f"{p:.2f}" for p in valid]}'


# ====================================================================
# 6. BINARY CYCLE: HIGHER TEMPERATURE -> MORE POWER
# ====================================================================


def test_binary_power_increases_with_temperature():
    """
    At fixed pressure and mass flow, increasing the wellhead
    temperature (and therefore enthalpy) should increase the
    turbine power output, because more heat is transferred to
    the working fluid in the heat exchanger.
    """
    P_bin = 10.0  # MPa
    m_bin = 30.0  # kg/s
    temps = [380, 420, 460, 500, 540]
    bin_powers = []
    for T in temps:
        r = power_cycle_analysis(_mock_cm(m_bin, P_bin, _h_MJkg(T, P_bin)))
        if r['success'] and r['cycle'] == 'binary':
            bin_powers.append(r['power_MWe'])
        else:
            bin_powers.append(np.nan)

    valid_bp = [p for p in bin_powers if not np.isnan(p)]
    assert len(valid_bp) >= 3, f'{len(valid_bp)} binary points'
    assert all(valid_bp[i] <= valid_bp[i + 1] for i in range(len(valid_bp) - 1)), (
        f'powers = {[f"{p:.2f}" for p in valid_bp]}'
    )


# ====================================================================
# 7. EDGE CASES AND INFEASIBLE CONDITIONS
# ====================================================================


class TestEdgeCases:
    """Infeasible wellhead states must fail instead of guessing."""

    def test_zero_mass_flow_fails(self):
        """Zero mass flow -> should fail."""
        r = power_cycle_analysis(_mock_cm(0.0, 10.0, 3.0))
        assert not r['success']

    def test_wellhead_pressure_below_flash_pressure_fails(self):
        """WHP below flash pressure -> flash should fail."""
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = power_cycle_analysis(_mock_cm(50.0, 0.5, 2.5))
        assert not r['success'], f'got success={r["success"]}, cycle={r["cycle"]}'

    def test_subcooled_liquid_fails(self):
        """Subcooled liquid: h well below h_f at flash pressure."""
        h_f_1MPa = _h_saturated_MJkg(1.0, 0)
        h_sub = h_f_1MPa * 0.5  # clearly subcooled
        r = power_cycle_analysis(_mock_cm(50.0, 5.0, h_sub))
        assert not r['success'], f'h={h_sub:.3f} MJ/kg, h_f(1MPa)={h_f_1MPa:.3f}'

    def test_cold_fluid_fails(self):
        """Very cold fluid (T < 120 C) -> should fail."""
        r = power_cycle_analysis(_mock_cm(50.0, 5.0, _h_MJkg(100.0, 5.0)))
        assert not r['success']

    def test_missing_mass_flow_key_fails(self):
        """Missing required key -> should fail gracefully."""
        r = power_cycle_analysis({'whp_MPa': 10.0, 'h_surface_MJkg': 3.0})
        assert not r['success']

    @pytest.mark.parametrize('P_whp', [0.3, 0.5], ids=['0.3 MPa wellhead', '0.5 MPa wellhead'])
    def test_binary_working_fluid_that_cannot_boil_fails(self, P_whp):
        """
        A wellhead 60 kJ/kg above saturation at 0.3 or 0.5 MPa (161 or
        178 C) selects the binary cycle, but the 1 MPa working fluid,
        heated to 5 K below it, cannot boil (T_sat = 180 C). The cycle
        fails and says why instead of expanding liquid.
        """
        h_MJkg = _h_saturated_MJkg(P_whp, 1) + 0.060
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            r = power_cycle_analysis(_mock_cm(10.0, P_whp, h_MJkg))
        assert r['cycle'] == 'binary' and not r['success'], r
        assert np.isnan(r['power_MWe'])
        assert any('Binary cycle infeasible' in str(w.message) for w in caught), [str(w.message) for w in caught]

    def test_binary_working_fluid_that_boils_still_runs(self):
        """At 0.7 MPa the same superheat (190 C) boils it: the cycle runs."""
        h_MJkg = _h_saturated_MJkg(0.7, 1) + 0.060
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', RuntimeWarning)
            r = power_cycle_analysis(_mock_cm(10.0, 0.7, h_MJkg))
        assert r['cycle'] == 'binary' and r['success'], r
        assert r['power_MWe'] > 0 and r['x_exit'] > 0.85


# ====================================================================
# 8. BAUMANN RULE: WET TURBINE EFFICIENCY
# ====================================================================


class TestBaumannRule:
    """
    The Baumann rule (DiPippo, 2012, Eq. 5.12) gives eta_tw for
    a saturated vapor inlet (x_in = 1) as:
      eta_tw = eta_td * (1 + x_out) / 2
    At x_out = 1: eta_tw = eta_td (no penalty for dry exhaust)
    At x_out = 0.85: eta_tw = 0.85 * 1.85/2 = 0.786
    """

    def test_dry_exhaust_keeps_dry_efficiency(self):
        """x=1.0 -> eta = eta_td."""
        assert _baumann_efficiency(0.85, 1.0) == pytest.approx(0.85, abs=1e-10)

    def test_quality_085_gives_0786(self):
        """x=0.85 -> eta = 0.786."""
        assert _baumann_efficiency(0.85, 0.85) == pytest.approx(0.85 * 1.85 / 2, abs=1e-10)

    def test_saturated_liquid_exhaust_halves_efficiency(self):
        """x=0.0 -> eta = eta_td/2."""
        assert _baumann_efficiency(0.85, 0.0) == pytest.approx(0.425, abs=1e-10)


# ====================================================================
# 9. FEEDZONE EXERGY WITH P_BH
# ====================================================================


class TestFeedzoneExergy:
    """
    When both h_feedzone_MJkg and P_bh_MPa are provided, feedzone
    exergy should use the correct (h_fz, P_bh) state. When only
    h_feedzone is given, it should fall back to P_whp for entropy.
    """

    @staticmethod
    def _states():
        """Wellhead and feedzone enthalpies for the exergy cases."""
        return _h_MJkg(440, 4.0), _h_MJkg(500, 25.0)

    def test_feedzone_exergy_with_bottomhole_pressure(self):
        """With P_bh: full feedzone state."""
        h_wh, h_fz = self._states()
        r_full = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh, h_feedzone_MJkg=h_fz, P_bh_MPa=25.0))
        assert not np.isnan(r_full['eta_utilization_fz']), f'eta_u_fz = {r_full["eta_utilization_fz"]}'

    def test_feedzone_exergy_without_bottomhole_pressure(self):
        """Without P_bh: falls back to P_whp."""
        h_wh, h_fz = self._states()
        r_no_pbh = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh, h_feedzone_MJkg=h_fz))
        assert not np.isnan(r_no_pbh['eta_utilization_fz'])

    def test_bottomhole_pressure_changes_feedzone_exergy(self):
        """The two should differ because entropy depends on pressure."""
        h_wh, h_fz = self._states()
        r_full = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh, h_feedzone_MJkg=h_fz, P_bh_MPa=25.0))
        r_no_pbh = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh, h_feedzone_MJkg=h_fz))
        assert abs(r_full['exergy_rate_fz_MW'] - r_no_pbh['exergy_rate_fz_MW']) > 0.01, (
            f'E_fz(P_bh)={r_full["exergy_rate_fz_MW"]:.2f}, E_fz(P_whp)={r_no_pbh["exergy_rate_fz_MW"]:.2f}'
        )

    def test_both_exergy_rates_positive_and_finite(self):
        """Wellhead and feedzone exergy rates stay in (0, 500) MW."""
        h_wh, h_fz = self._states()
        r_full = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh, h_feedzone_MJkg=h_fz, P_bh_MPa=25.0))
        assert 0 < r_full['exergy_rate_MW'] < 500
        assert 0 < r_full['exergy_rate_fz_MW'] < 500

    def test_without_feedzone_enthalpy_metrics_are_nan(self):
        """Without feedzone enthalpy -> fz metrics are NaN."""
        h_wh, h_fz = self._states()
        r = power_cycle_analysis(_mock_cm(48.0, 4.0, h_wh))
        assert np.isnan(r['eta_utilization_fz'])


# ====================================================================
# 10. THERMAL EFFICIENCY IS NAN FOR FLASH, REAL FOR BINARY
# ====================================================================


class TestThermalEfficiencyDefinition:
    """
    Flash plants are not closed thermodynamic cycles, so thermal
    efficiency is not conventionally defined (DiPippo, 2012,
    Sec. 5.4.7). Binary cycles should have real eta_th.
    """

    def test_binary_thermal_efficiency_is_real(self):
        """Binary: eta_th is real."""
        r_bin = power_cycle_analysis(_mock_cm(30.0, 10.0, _h_MJkg(480, 10.0)))
        assert not np.isnan(r_bin['eta_thermal']), f'eta_th = {r_bin["eta_thermal"]}'

    def test_flash_thermal_efficiency_is_nan(self):
        """Flash: eta_th is NaN."""
        r_fl = power_cycle_analysis(_mock_cm(50.0, 5.0, _h_two_phase_MJkg(5.0)))
        assert np.isnan(r_fl['eta_thermal'])


# ====================================================================
# 12. TURBINE EXIT QUALITY WARNING THRESHOLD
# ====================================================================


def _expand_saturated_vapor(P_in_MPa, pp=None):
    """Run the two-stage turbine on saturated vapor at P_in."""
    h_in = CP.PropsSI('H', 'P', P_in_MPa * 1e6, 'Q', 1, 'Water')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        r = _two_stage_turbine(1.0, h_in, P_in_MPa, pp if pp is not None else DEFAULT_POWER_PARAMS)
    return r, caught


class TestTurbineExitQualityWarning:
    """
    This section does two things:
      (1) reports outlet qualities for several representative cases
      (2) verifies that the moisture warning is triggered when the
          exit quality drops below x_exit_min = 0.85

    The realistic cases below use saturated-vapor turbine inlet
    conditions at several pressures, which correspond to the wet-stage
    test cases already used above. A deliberately degraded case is
    then created by tightening the quality threshold so that the
    warning mechanism itself can be tested deterministically.
    """

    @pytest.mark.parametrize(
        'P_in', [1.0, 5.0, 10.0], ids=['sat. vapor at 1 MPa', 'sat. vapor at 5 MPa', 'sat. vapor at 10 MPa']
    )
    def test_turbine_calculation_succeeded(self, P_in):
        """The two-stage expansion converges at every pressure."""
        r, caught = _expand_saturated_vapor(P_in)
        assert r['success']

    @pytest.mark.parametrize(
        'P_in', [1.0, 5.0, 10.0], ids=['sat. vapor at 1 MPa', 'sat. vapor at 5 MPa', 'sat. vapor at 10 MPa']
    )
    def test_exit_quality_in_range(self, P_in):
        """x_exit stays inside the two-phase dome."""
        r, caught = _expand_saturated_vapor(P_in)
        assert 0.0 < r['x_exit'] < 1.0, f'x_exit = {r["x_exit"]:.3f}'

    def test_no_moisture_warning_at_the_cycle_inlet_pressure(self):
        """
        No moisture warning at the only inlet pressure the cycles
        actually use.

        DEFAULT_POWER_PARAMS sets P_flash_MPa = P_wf_MPa = 1.0, so
        both the flash and the binary path enter the turbine at
        1.0 MPa. Expanding saturated vapor from there to the 0.01 MPa
        condenser leaves x_exit = 0.886, above x_exit_min = 0.85.
        """
        r, caught = _expand_saturated_vapor(1.0)
        moist_warns = _moisture_warnings(caught)
        assert len(moist_warns) == 0, f'warnings = {[str(x.message) for x in moist_warns]}'

    @pytest.mark.parametrize('P_in', [5.0, 10.0], ids=['sat. vapor at 5 MPa', 'sat. vapor at 10 MPa'])
    def test_moisture_warning_at_elevated_inlet_pressure(self, P_in):
        """
        The warning does fire for wetter expansions.

        Saturated vapor at 5 / 10 MPa expands to x_exit = 0.844 /
        0.812, genuinely below x_exit_min = 0.85, so warning about
        blade erosion is the correct behaviour. These inlet states
        are reachable only by driving _two_stage_turbine directly;
        neither cycle can produce them (see the test above).
        """
        r, caught = _expand_saturated_vapor(P_in)
        moist_warns = _moisture_warnings(caught)
        assert len(moist_warns) > 0, f'x_exit = {r["x_exit"]:.3f} but no warning was raised'

    def test_forced_moisture_threshold_warning_triggered(self):
        """
        Deterministic warning test: use the 1 MPa saturated-vapor
        case, but temporarily tighten the threshold above its actual
        x_exit so that the warning must fire.
        """
        r_base, _ = _expand_saturated_vapor(1.0)
        pp_warn = dict(DEFAULT_POWER_PARAMS)
        pp_warn['x_exit_min'] = min(0.999, r_base['x_exit'] + 0.01)

        r_warn, caught = _expand_saturated_vapor(1.0, pp_warn)
        moist_warns = _moisture_warnings(caught)
        assert len(moist_warns) > 0, f'warnings = {[str(x.message) for x in moist_warns]}'

    def test_forced_warning_case_still_returns_success(self):
        """The moisture warning is advisory, not a failure."""
        r_base, _ = _expand_saturated_vapor(1.0)
        pp_warn = dict(DEFAULT_POWER_PARAMS)
        pp_warn['x_exit_min'] = min(0.999, r_base['x_exit'] + 0.01)

        r_warn, caught = _expand_saturated_vapor(1.0, pp_warn)
        assert r_warn['success']


# ====================================================================
# 8. DRY-STEAM SPECIFIC WORK
# ====================================================================


class TestDrySteamSpecificWork:
    """
    dry_steam_specific_work(P) is the gross work of 1 kg of saturated
    steam expanded from P through _two_stage_turbine(). It exists so
    that a caller can price the steam fraction of a two-phase wellhead
    separately from its liquid; it must therefore agree with the flash
    cycle when the flash cycle is fed pure saturated vapour at the
    same pressure, grow with the inlet pressure over the range where
    the extra pressure ratio outweighs the extra exhaust moisture, and
    refuse pressures where saturated vapour does not exist.
    """

    def test_rises_with_pressure_then_peaks(self):
        """
        More inlet pressure, more work, up to a broad maximum.

        Saturated steam expanded to 0.01 MPa gains work with inlet
        pressure until the exhaust moisture penalty (Baumann) takes
        over; with the default 0.85 dry efficiency the maximum sits
        between 5 and 15 MPa (about 0.71 MJ/kg at 7-10 MPa), and the
        work falls off towards the critical pressure.
        """
        pressures = np.array([0.5, 1.0, 2.0, 3.0, 5.0, 7.0])
        work = np.array([dry_steam_specific_work(P) for P in pressures])
        assert np.all(np.isfinite(work)), work
        assert np.all(np.diff(work) > 0), f'not monotone: {work}'
        assert 0.3 < work[0] < 0.5 and 0.5 < work[-1] < 0.8, f'plausible MJ/kg range: {work}'
        peak = max(dry_steam_specific_work(P) for P in (5.0, 7.0, 10.0, 15.0))
        assert dry_steam_specific_work(20.0) < peak, 'falls off above'
        assert dry_steam_specific_work(22.0) < dry_steam_specific_work(20.0)

    def test_nan_at_and_above_the_critical_pressure(self):
        """No saturated vapour at or above P_crit, no work."""
        for P in (22.064, 25.0, 30.0):
            assert np.isnan(dry_steam_specific_work(P)), P

    def test_nan_at_or_below_the_condenser_pressure(self):
        """Nothing to expand at the condenser pressure."""
        pp = _merge_params(None)
        assert np.isnan(dry_steam_specific_work(pp['P_condenser_MPa']))
        assert np.isnan(dry_steam_specific_work(0.0))
        assert np.isnan(dry_steam_specific_work(float('nan')))
        assert np.isnan(dry_steam_specific_work(None))

    def test_equals_the_flash_cycle_on_saturated_vapour_at_1_MPa(self):
        """Saturated vapour at P_flash flashes to itself: same work."""
        pp = _merge_params(None)
        h_g = CP.PropsSI('H', 'P', 1e6, 'Q', 1, 'Water')
        r = _flash_cycle(10.0, h_g, 1.0, pp)
        assert r['success'], r
        assert dry_steam_specific_work(1.0) == pytest.approx(r['power_MWe'] / 10.0, rel=1e-9), (
            'specific work equals the flash cycle output per kg'
        )

    def test_honours_the_turbine_parameters(self):
        """A lower dry efficiency and a higher condenser pressure cut work."""
        base = dry_steam_specific_work(5.0)
        assert dry_steam_specific_work(5.0, {'eta_turbine_dry': 0.7}) < base
        assert dry_steam_specific_work(5.0, {'P_condenser_MPa': 0.05}) < base


# ====================================================================
# 9. TWO-STAGE TURBINE: DRY-STAGE LOSSES CARRIED INTO THE WET STAGE
# ====================================================================


def _superheated_inlet(T_C, P_MPa=1.0):
    """(h, s) of a superheated turbine inlet [J/kg, J/(kg.K)]."""
    return (
        CP.PropsSI('H', 'T', T_C + 273.15, 'P', P_MPa * 1e6, 'Water'),
        CP.PropsSI('S', 'T', T_C + 273.15, 'P', P_MPa * 1e6, 'Water'),
    )


def _isentrope_h(s, P_MPa):
    return CP.PropsSI('H', 'S', s, 'P', P_MPa * 1e6, 'Water')


def _h_g(P_MPa):
    return CP.PropsSI('H', 'P', P_MPa * 1e6, 'Q', 1, 'Water')


class TestDryStageLossesCarriedIntoWetStage:
    """
    A superheated inlet expands dry at eta_td until its actual
    expansion line meets the saturated vapor curve, and the wet stage
    starts from that actual state. Restarting the wet stage from the
    point where the inlet isentrope meets saturation, as before,
    discarded the dry-stage losses (reviewer question R8).
    """

    PP = _merge_params(None)
    ETA = DEFAULT_POWER_PARAMS['eta_turbine_dry']
    P_COND = DEFAULT_POWER_PARAMS['P_condenser_MPa']

    @pytest.mark.parametrize('T_C', [250.0, 386.0, 450.0])
    def test_dry_stage_ends_where_the_actual_line_meets_saturation(self, T_C):
        """h_a(P_sat) = h_g(P_sat), below the isentrope's crossing."""
        h_in, s_in = _superheated_inlet(T_C)
        P_sat = _dry_stage_end_pressure(h_in, s_in, 1.0, self.P_COND, self.ETA)
        h_actual = h_in - self.ETA * (h_in - _isentrope_h(s_in, P_sat))
        assert h_actual == pytest.approx(_h_g(P_sat), abs=1.0)
        # the inlet isentrope is still superheated there
        assert _isentrope_h(s_in, P_sat) < _h_g(P_sat)

    @pytest.mark.parametrize('T_C', [250.0, 386.0, 450.0])
    def test_wet_stage_starts_from_the_actual_dry_stage_exit(self, T_C):
        """Work = dry stage to h_g(P_sat) + Eq. 5.15 from there."""
        h_in, s_in = _superheated_inlet(T_C)
        P_sat = _dry_stage_end_pressure(h_in, s_in, 1.0, self.P_COND, self.ETA)
        h_wet_in = _h_g(P_sat)
        s_wet_in = CP.PropsSI('S', 'P', P_sat * 1e6, 'Q', 1, 'Water')
        h_f_c = CP.PropsSI('H', 'P', self.P_COND * 1e6, 'Q', 0, 'Water')
        h_g_c = _h_g(self.P_COND)
        h_out = _dipippo_outlet_enthalpy(h_wet_in, _isentrope_h(s_wet_in, self.P_COND), h_f_c, h_g_c, self.ETA)
        r = _two_stage_turbine(1.0, h_in, 1.0, self.PP)
        assert r['success']
        assert r['power_MWe'] * 1e6 == pytest.approx(h_in - h_out, rel=1e-9)
        assert r['h_exit_MJkg'] * 1e6 == pytest.approx(h_out, rel=1e-9)

    def test_expansion_that_stays_dry_has_no_wet_stage(self):
        """
        From 500 C at 1 MPa the actual line is still superheated at the
        10 kPa condenser: the whole expansion is dry, at eta_td.
        """
        h_in, s_in = _superheated_inlet(500.0)
        assert _dry_stage_end_pressure(h_in, s_in, 1.0, self.P_COND, self.ETA) is None
        r = _two_stage_turbine(1.0, h_in, 1.0, self.PP)
        assert r['success'] and r['x_exit'] == 1.0
        assert r['power_MWe'] * 1e6 == pytest.approx(self.ETA * (h_in - _isentrope_h(s_in, self.P_COND)), rel=1e-9)

    @pytest.mark.parametrize('T_C', [250.0, 386.0, 450.0])
    def test_carrying_the_losses_never_loses_work(self, T_C):
        """
        Restarting the wet stage from the inlet isentrope (the previous
        model) discards the dry-stage losses, so it gives less work:
        at 386 C, 740.4 kJ/kg against 753.7 kJ/kg.
        """
        h_in, s_in = _superheated_inlet(T_C)
        P_iso = brentq(lambda P: _isentrope_h(s_in, P) - _h_g(P), self.P_COND, 1.0, xtol=1e-9)
        h_f_c = CP.PropsSI('H', 'P', self.P_COND * 1e6, 'Q', 0, 'Water')
        h_g_c = _h_g(self.P_COND)
        h_out_old = _dipippo_outlet_enthalpy(_h_g(P_iso), _isentrope_h(s_in, self.P_COND), h_f_c, h_g_c, self.ETA)
        w_old = self.ETA * (h_in - _h_g(P_iso)) + (_h_g(P_iso) - h_out_old)
        w_new = _two_stage_turbine(1.0, h_in, 1.0, self.PP)['power_MWe'] * 1e6
        assert w_new >= w_old

    @pytest.mark.parametrize('T_C', [200.0, 386.0, 500.0])
    def test_exit_entropy_is_not_below_inlet_entropy(self, T_C):
        """Second law across the whole turbine."""
        h_in, s_in = _superheated_inlet(T_C)
        r = _two_stage_turbine(1.0, h_in, 1.0, self.PP)
        s_out = CP.PropsSI('S', 'H', r['h_exit_MJkg'] * 1e6, 'P', self.P_COND * 1e6, 'Water')
        assert s_out >= s_in


# ====================================================================
# 10. BINARY CYCLE: APPROACH TEMPERATURE INSIDE THE HEAT EXCHANGER
# ====================================================================


def _binary(T_C, P_MPa, mass_flow=30.0, **pp):
    """Run the analysis on a single-phase wellhead at (T, P) and return (result, wellhead enthalpy [J/kg])."""
    h_MJkg = _h_MJkg(T_C, P_MPa)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        r = power_cycle_analysis(_mock_cm(mass_flow, P_MPa, h_MJkg), pp or None)
    assert r['success'] and r['cycle'] == 'binary', r
    return r, h_MJkg * 1e6


def _approach_profile_K(r, h_gf_in, T_C, P_MPa, pp):
    """
    Temperature difference between geofluid and working fluid along the
    heat exchanger, from the reported geofluid outlet temperature alone:
    2001 points, equally spaced in heat transferred, hot end first.
    """
    P_gf, P_wf = P_MPa * 1e6, pp['P_wf_MPa'] * 1e6
    h_wf_in = CP.PropsSI('H', 'T', pp['T_wf_inlet_C'] + 273.15, 'P', P_wf, 'Water')
    h_wf_out = CP.PropsSI('H', 'T', T_C - pp['delta_T_pinch_C'] + 273.15, 'P', P_wf, 'Water')
    h_gf_out = CP.PropsSI('H', 'T', r['T_gf_out_C'] + 273.15, 'P', P_gf, 'Water')
    fraction = np.linspace(0.0, 1.0, 2001)
    T_gf = CP.PropsSI('T', 'H', h_gf_in - fraction * (h_gf_in - h_gf_out), 'P', P_gf, 'Water')
    T_wf = CP.PropsSI('T', 'H', h_wf_out - fraction * (h_wf_out - h_wf_in), 'P', P_wf, 'Water')
    return T_gf - T_wf


class TestBinaryApproachTemperature:
    """
    The working fluid flow follows from the energy balance with the
    geofluid cooled to T_reject, unless that would bring the streams
    closer than delta_T_pinch inside the exchanger. Dense and
    supercritical geofluid does: it reaches the temperature at which
    the working fluid boils (179.9 C at 1 MPa) with too little heat
    left to preheat the flow. The flow is then capped, the geofluid
    leaves warmer than T_reject, and the cycle makes less power than
    the energy balance alone would give.
    """

    # (T [C], P [MPa]) of wellheads the cap applies to: a vapor-like
    # supercritical one and a superheated one just above saturation at
    # high pressure
    LIMITED = [(390.7, 21.5735), (450.0, 25.0), (400.0, 25.0), (380.0, 20.0)]
    # ... and of superheated steam with enough heat above the boiling
    # temperature of the working fluid, which it does not apply to
    NOT_LIMITED = [(400.0, 5.0), (480.0, 10.0), (550.0, 15.0), (300.0, 2.0)]

    @pytest.mark.parametrize('T_C, P_MPa', LIMITED + NOT_LIMITED)
    def test_approach_temperature_is_kept_everywhere(self, T_C, P_MPa):
        pp = _merge_params(None)
        r, h_gf_in = _binary(T_C, P_MPa)
        approach = _approach_profile_K(r, h_gf_in, T_C, P_MPa, pp)
        assert approach[0] == pytest.approx(pp['delta_T_pinch_C'], abs=1e-6), 'hot end'
        assert approach.min() >= pp['delta_T_pinch_C'] - 0.02, f'minimum approach {approach.min():.2f} K'

    @pytest.mark.parametrize('T_C, P_MPa', LIMITED)
    def test_limited_flow_pinches_where_the_working_fluid_boils(self, T_C, P_MPa):
        pp = _merge_params(None)
        r, h_gf_in = _binary(T_C, P_MPa)
        assert r['pinch_limited']
        assert r['T_gf_out_C'] > pp['T_reject_C'] + 1.0
        # Geofluid temperature opposite the working fluid's bubble point
        P_gf, P_wf = P_MPa * 1e6, pp['P_wf_MPa'] * 1e6
        h_wf_in = CP.PropsSI('H', 'T', pp['T_wf_inlet_C'] + 273.15, 'P', P_wf, 'Water')
        h_wf_out = CP.PropsSI('H', 'T', T_C - pp['delta_T_pinch_C'] + 273.15, 'P', P_wf, 'Water')
        h_wf_bubble = CP.PropsSI('H', 'P', P_wf, 'Q', 0, 'Water')
        h_gf_out = CP.PropsSI('H', 'T', r['T_gf_out_C'] + 273.15, 'P', P_gf, 'Water')
        ratio = (h_gf_in - h_gf_out) / (h_wf_out - h_wf_in)
        T_gf = CP.PropsSI('T', 'H', h_gf_in - ratio * (h_wf_out - h_wf_bubble), 'P', P_gf, 'Water')
        T_bubble = CP.PropsSI('T', 'P', P_wf, 'Q', 0, 'Water')
        assert T_gf - T_bubble == pytest.approx(pp['delta_T_pinch_C'], abs=1e-3)

    @pytest.mark.parametrize('T_C, P_MPa', NOT_LIMITED)
    def test_unlimited_flow_cools_the_geofluid_to_the_reject_temperature(self, T_C, P_MPa):
        pp = _merge_params(None)
        r, _ = _binary(T_C, P_MPa)
        assert not r['pinch_limited']
        assert r['T_gf_out_C'] == pytest.approx(pp['T_reject_C'], abs=1e-6)

    def test_newberry_like_supercritical_wellhead(self):
        """
        60 kg/s at 21.57 MPa and 390.7 C, rejected at 50 C: the energy
        balance alone gives 0.798 kg of working fluid per kg of
        geofluid and 36.08 MW, with the geofluid 16.6 K colder than the
        working fluid where it starts to boil. The 5 K approach allows
        0.761 kg/kg: 34.38 MW, with the geofluid leaving at 77.8 C.
        """
        r, _ = _binary(390.7, 21.5735, mass_flow=60.0, T_reject_C=50.0, T_ambient_C=2.0)
        assert r['pinch_limited']
        assert r['power_MWe'] == pytest.approx(34.38, abs=0.05)
        assert r['T_gf_out_C'] == pytest.approx(77.8, abs=0.2)

    def test_power_and_heat_input_scale_with_the_limited_flow(self):
        """
        The cap changes how much working fluid runs, not what a
        kilogram of it does: the power is the turbine work of the
        capped flow, below that of the energy-balance flow, and the
        thermal efficiency is the turbine work over the heat a
        kilogram of working fluid takes up.
        """
        pp = _merge_params(None)
        T_C, P_MPa, mass_flow = 390.7, 21.5735, 30.0
        r, h_gf_in = _binary(T_C, P_MPa, mass_flow=mass_flow)
        P_wf = pp['P_wf_MPa'] * 1e6
        h_wf_in = CP.PropsSI('H', 'T', pp['T_wf_inlet_C'] + 273.15, 'P', P_wf, 'Water')
        h_wf_out = CP.PropsSI('H', 'T', T_C - pp['delta_T_pinch_C'] + 273.15, 'P', P_wf, 'Water')
        work = _two_stage_turbine(1.0, h_wf_out, pp['P_wf_MPa'], pp)['power_MWe'] * 1e6  # J per kg of working fluid

        h_gf_out = CP.PropsSI('H', 'T', r['T_gf_out_C'] + 273.15, 'P', P_MPa * 1e6, 'Water')
        m_wf = mass_flow * (h_gf_in - h_gf_out) / (h_wf_out - h_wf_in)
        assert r['power_MWe'] == pytest.approx(m_wf * work / 1e6, rel=1e-6)
        assert r['eta_thermal'] == pytest.approx(work / (h_wf_out - h_wf_in), rel=1e-6)

        h_gf_reject = CP.PropsSI('H', 'T', pp['T_reject_C'] + 273.15, 'P', P_MPa * 1e6, 'Water')
        m_wf_energy_balance = mass_flow * (h_gf_in - h_gf_reject) / (h_wf_out - h_wf_in)
        assert r['power_MWe'] < 0.97 * m_wf_energy_balance * work / 1e6

    def test_wider_approach_gives_less_power(self):
        powers = [_binary(390.7, 21.5735, delta_T_pinch_C=dT)[0]['power_MWe'] for dT in (2.0, 5.0, 10.0, 20.0)]
        assert all(a > b for a, b in zip(powers, powers[1:])), powers

    @pytest.mark.parametrize('T_C, P_MPa', NOT_LIMITED)
    def test_cold_end_keeps_the_approach_too(self, T_C, P_MPa):
        """
        A reject temperature 1 K above the working fluid inlet would
        leave a 1 K approach at the cold end. The geofluid leaves at
        least delta_T_pinch above the working fluid inlet instead.
        """
        pp = _merge_params({'T_reject_C': 41.0})
        r, h_gf_in = _binary(T_C, P_MPa, T_reject_C=41.0)
        assert r['pinch_limited']
        assert r['T_gf_out_C'] >= pp['T_wf_inlet_C'] + pp['delta_T_pinch_C'] - 1e-6
        assert _approach_profile_K(r, h_gf_in, T_C, P_MPa, pp).min() >= pp['delta_T_pinch_C'] - 0.02

    def test_steam_that_condenses_below_the_working_fluid_boiling_point(self):
        """
        Superheated steam at 0.8 MPa and 230 C condenses at 170.4 C,
        below the 179.9 C at which the working fluid boils, so only its
        superheat above 184.9 C can evaporate working fluid. The cycle
        runs on that alone and the steam leaves uncondensed.
        """
        r, h_gf_in = _binary(230.0, 0.8)
        assert r['pinch_limited']
        T_sat = CP.PropsSI('T', 'P', 0.8e6, 'Q', 1, 'Water') - 273.15
        assert r['T_gf_out_C'] > T_sat
        heat_used = h_gf_in - CP.PropsSI('H', 'T', r['T_gf_out_C'] + 273.15, 'P', 0.8e6, 'Water')
        assert heat_used < 0.06 * (h_gf_in - CP.PropsSI('H', 'T', 60.0 + 273.15, 'P', 0.8e6, 'Water'))
        assert 0 < r['specific_output_MJkg'] < 0.05
