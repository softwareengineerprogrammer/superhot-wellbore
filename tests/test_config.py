"""
Request Configuration
=====================

Covers the request objects that describe a run: the JSON round trip
that lets a study be re-run from its own output, the validation that
turns a mistyped key into a loud error instead of a silently ignored
setting, the integer depth grid the wellbore march requires, the
decline laws that stand in for a reservoir simulation and the time
vector that has to line up with the GEOPHIRES discretisation.

Author: superhot-wellbore GEOPHIRES client
"""

import json

import numpy as np
import pytest

from superhot_wellbore.client.config import (
    CoupledWellboreRequest,
    DeclineConfig,
    PumpConfig,
    ReservoirConfig,
    TimeConfig,
    WellConfig,
)

# ====================================================================
# CONFIGURATION
# ====================================================================


def test_json_round_trip():
    """A request survives serialisation and reconstruction."""
    request = CoupledWellboreRequest.from_dict(
        {
            'name': 'roundtrip',
            'reservoir': {'T_reservoir_C': 500.0},
            'operating': {'control': 'flow', 'mass_flow_kgs': 40.0},
        }
    )
    restored = CoupledWellboreRequest.from_dict(json.loads(json.dumps(request.to_dict())))
    assert restored == request, 'JSON round trip'
    assert restored.reservoir.T_reservoir_C == pytest.approx(500.0, abs=1e-9), 'nested value survives'


def test_power_cycle_section_round_trip():
    """Power cycle parameters travel with the request and reach params."""
    request = CoupledWellboreRequest.from_dict(
        {
            'power_cycle': {'T_ambient_C': 10.0, 'P_flash_MPa': 0.8},
        }
    )
    params = request.validate().power_cycle.to_params()
    assert params['T_ambient_C'] == pytest.approx(10.0, abs=1e-9), 'ambient temperature passed through'
    assert params['P_flash_MPa'] == pytest.approx(0.8, abs=1e-9), 'flash pressure passed through'
    assert params['eta_turbine_dry'] == pytest.approx(0.85, abs=1e-9), 'defaults fill the rest'
    restored = CoupledWellboreRequest.from_dict(json.loads(json.dumps(request.to_dict())))
    assert restored == request, 'JSON round trip with power cycle'


def test_invalid_power_cycle_rejected():
    """A rejection temperature below the working fluid inlet is caught."""
    request = CoupledWellboreRequest.from_dict({'power_cycle': {'T_reject_C': 30.0, 'T_wf_inlet_C': 40.0}})
    with pytest.raises(ValueError):
        request.validate()


def test_pump_section_round_trip():
    """Pump parameters travel with the request and validate."""
    request = CoupledWellboreRequest.from_dict(
        {
            'pump': {
                'mode': 'always',
                'efficiency': 0.75,
                'max_depth_m': 1200.0,
                'envelope': 'enforce',
                'target_whp_MPa': 2.0,
            },
        }
    )
    pump = request.validate().pump
    assert pump.mode == 'always' and pump.envelope == 'enforce', 'values passed through'
    assert pump.efficiency == pytest.approx(0.75, abs=1e-9), 'efficiency'
    assert pump.npsh_margin_MPa == pytest.approx(0.3447, abs=1e-9), 'defaults fill the rest'
    assert CoupledWellboreRequest().pump == PumpConfig(), 'a request without a pump section gets the default pump'
    restored = CoupledWellboreRequest.from_dict(json.loads(json.dumps(request.to_dict())))
    assert restored == request, 'JSON round trip with pump'
    assert 'pump' in request.to_dict(), 'the section is serialised'


def test_unknown_pump_key_rejected():
    """A misspelled pump key is an error."""
    with pytest.raises(ValueError):
        CoupledWellboreRequest.from_dict({'pump': {'max_depth': 1500}})


@pytest.mark.parametrize(
    'bad',
    [
        {'mode': 'sometimes'},
        {'envelope': 'ignore'},
        {'efficiency': 0.0},
        {'efficiency': 1.5},
        {'npsh_margin_MPa': -0.1},
        {'max_depth_m': 0.0},
        {'max_intake_temperature_C': -1.0},
        {'tolerance_MPa': 0.0},
        {'max_dP_MPa': 0.0},
        {'target_whp_MPa': 0.0},
    ],
)
def test_invalid_pump_section_rejected(bad):
    """Unknown modes and non-positive limits are caught by validate()."""
    request = CoupledWellboreRequest.from_dict({'pump': bad})
    with pytest.raises(ValueError):
        request.validate()


def test_prescribed_inflow_needs_flow_control():
    """Prescribed inflow with a WHP solve is contradictory."""
    request = CoupledWellboreRequest.from_dict(
        {
            'reservoir': {'inflow': 'prescribed'},
            'operating': {'control': 'whp', 'target_whp_MPa': 5.0},
            'decline': {'feedzone_profile': [[0.0, 20.0, 0.9]]},
        }
    )
    with pytest.raises(ValueError, match="requires operating.control 'flow'"):
        request.validate()


def test_prescribed_inflow_needs_a_feedzone_profile():
    """Prescribed inflow without a table has no feedzone state."""
    request = CoupledWellboreRequest.from_dict(
        {
            'reservoir': {'inflow': 'prescribed'},
            'operating': {'control': 'flow', 'mass_flow_kgs': 60.0},
        }
    )
    with pytest.raises(ValueError, match='feedzone_profile'):
        request.validate()


def test_prescribed_inflow_makes_transmissivity_optional():
    """Without the Darcy model no transmissivity is needed."""
    prescribed = ReservoirConfig(inflow='prescribed', transmissivity_md_m=None)
    prescribed.validate()
    darcy = ReservoirConfig(inflow='darcy', transmissivity_md_m=None)
    with pytest.raises(ValueError):
        darcy.validate()
    with pytest.raises(ValueError):
        ReservoirConfig(inflow='table').validate()


def test_mass_flow_profile_needs_flow_control():
    """A tabulated flow rate cannot be combined with a WHP solve."""
    request = CoupledWellboreRequest.from_dict(
        {
            'operating': {'control': 'whp'},
            'decline': {'mass_flow_profile': [[0.0, 60.0], [10.0, 50.0]]},
        }
    )
    with pytest.raises(ValueError, match='mass_flow_profile'):
        request.validate()


def test_unknown_section_rejected():
    """A misspelled section is an error, not a no-op."""
    with pytest.raises(ValueError):
        CoupledWellboreRequest.from_dict({'reservior': {}})


def test_unknown_key_rejected():
    """A misspelled key is an error, not a silently ignored value."""
    with pytest.raises(ValueError):
        CoupledWellboreRequest.from_dict({'reservoir': {'T_res': 500}})


def test_control_flow_needs_a_flow_rate():
    """Flow control without a flow rate is caught by validate()."""
    request = CoupledWellboreRequest.from_dict({'operating': {'control': 'flow'}})
    with pytest.raises(ValueError):
        request.validate()


def test_unknown_rock_temperature_mode_rejected():
    """An unknown rock temperature mode is caught by validate()."""
    request = CoupledWellboreRequest.from_dict({'rock_temperature': {'mode': 'bpd'}})
    with pytest.raises(ValueError):
        request.validate()


# ====================================================================
# INTEGER DEPTH GRID
# ====================================================================


def test_well_params_use_an_integer_grid():
    """Depth and step reach the wellbore model as ints."""
    # wellbore_physics.wellbore_simulate() marches the well with
    # range(0, depth + delta_z, delta_z), so both must be ints.
    parameters = WellConfig(depth_m=2100.0, delta_z_m=10.0).to_well_params()
    assert isinstance(parameters['depth_m'], int), 'depth is an int, got ' + str(type(parameters['depth_m']))
    assert isinstance(parameters['delta_z_m'], int), 'step is an int, got ' + str(type(parameters['delta_z_m']))
    assert isinstance(parameters['diameter_m'], float), 'diameter stays a float'


def test_convective_acceleration_reaches_the_march_parameters():
    """The switch is off by default and is passed on as a bool."""
    assert WellConfig(depth_m=2100.0).to_well_params()['convective_acceleration'] is False
    assert WellConfig(depth_m=2100.0, convective_acceleration=True).to_well_params()['convective_acceleration'] is True


@pytest.mark.parametrize('value', ['False', 'false', 'no', 0, 1, None])
def test_convective_acceleration_must_be_a_bool(value):
    """A string such as 'False' is truthy and would switch the term on."""
    with pytest.raises(ValueError, match='convective_acceleration'):
        WellConfig(convective_acceleration=value).validate()
    WellConfig(convective_acceleration=False).validate()
    WellConfig(convective_acceleration=True).validate()


def test_non_integral_step_rejected():
    """A fractional integration step cannot index the march."""
    config = WellConfig(delta_z_m=2.5)
    with pytest.raises(ValueError):
        config.validate()


def test_non_integral_depth_rejected():
    """A fractional depth cannot index the march."""
    config = WellConfig(depth_m=2100.5)
    with pytest.raises(ValueError):
        config.validate()


# ====================================================================
# DECLINE LAWS
# ====================================================================

TIMES = np.array([0.0, 10.0, 20.0])


def test_steady_state_is_flat():
    """The default decline leaves the reservoir untouched."""
    steady = DeclineConfig()
    assert np.allclose(steady.temperatures_C(TIMES, 450.0), 450.0), 'steady state is flat'
    assert steady.is_steady(), 'is_steady'


def test_linear_percent_decline():
    """1 %/yr for 10 yr takes 450 C down to 405 C."""
    percent = DeclineConfig(temperature_mode='linear_percent', temperature_rate_per_year=1.0)
    assert percent.temperatures_C(TIMES, 450.0)[1] == pytest.approx(405.0, abs=1e-9), '1 %/yr after 10 yr'


def test_linear_absolute_decline():
    """2 C/yr for 20 yr takes 450 C down to 410 C."""
    absolute = DeclineConfig(temperature_mode='linear_absolute', temperature_rate_per_year=2.0)
    assert absolute.temperatures_C(TIMES, 450.0)[2] == pytest.approx(410.0, abs=1e-9), '2 C/yr after 20 yr'


def test_exponential_decline():
    """The pressure decline is a true exponential, not a linear one."""
    exponential = DeclineConfig(pressure_mode='exponential', pressure_rate_per_year=0.01)
    assert exponential.pressures_MPa(TIMES, 30.0)[1] == pytest.approx(30.0 * np.exp(-0.1), abs=1e-6), (
        'exponential after 10 yr'
    )


def test_explicit_table_interpolates():
    """A tabulated profile is interpolated between its rows."""
    explicit = DeclineConfig(temperature_mode='explicit', temperature_profile=[[0.0, 450.0], [20.0, 350.0]])
    assert explicit.temperatures_C(TIMES, 450.0)[1] == pytest.approx(400.0, abs=1e-9), 'explicit table interpolates'


def test_minimum_temperature_floor_applied():
    """A steep decline is clamped at the minimum temperature."""
    floored = DeclineConfig(
        temperature_mode='linear_absolute', temperature_rate_per_year=100.0, min_temperature_C=300.0
    )
    assert floored.temperatures_C(TIMES, 450.0)[2] == pytest.approx(300.0, abs=1e-9), 'floor applied'


def test_unknown_decline_mode_rejected():
    """An unknown decline mode is caught by validate()."""
    config = DeclineConfig(temperature_mode='guess')
    with pytest.raises(ValueError):
        config.validate()


def test_feedzone_profile_interpolates_and_holds_the_ends():
    """The prescribed feedzone state is interpolated in time."""
    config = DeclineConfig(feedzone_profile=[[10.0, 18.0, 0.80], [0.0, 20.0, 0.90]])
    config.validate()
    P, h = config.feedzone_states([0.0, 5.0, 10.0, 20.0])
    assert np.allclose(P, [20.0, 19.0, 18.0, 18.0]), 'pressure, sorted'
    assert np.allclose(h, [0.90, 0.85, 0.80, 0.80]), 'enthalpy, held'
    assert DeclineConfig().feedzone_states([0.0]) is None, 'no table, no states'
    assert not config.is_steady(), 'a varying table is not steady'
    assert DeclineConfig(feedzone_profile=[[0.0, 20.0, 0.9], [5.0, 20.0, 0.9]]).is_steady(), (
        'a constant table is steady'
    )


def test_mass_flow_profile_interpolates():
    """The tabulated flow rate is interpolated per timestep."""
    config = DeclineConfig(mass_flow_profile=[[0.0, 60.0], [20.0, 40.0]])
    config.validate()
    assert np.allclose(config.mass_flows_kgs(TIMES), [60.0, 50.0, 40.0]), 'interpolated'
    assert np.allclose(DeclineConfig().mass_flows_kgs(TIMES, 55.0), 55.0), 'constant default without a table'
    assert DeclineConfig().mass_flows_kgs(TIMES) is None, 'no table, no default, no flows'
    assert not config.is_steady(), 'a varying flow is not steady'


@pytest.mark.parametrize(
    'table, key',
    [
        ([[0.0, 20.0]], 'feedzone_profile'),
        ([[0.0, -1.0, 0.9]], 'feedzone_profile'),
        ([[0.0, float('nan'), 0.9]], 'feedzone_profile'),
        ([], 'feedzone_profile'),
        ([[0.0, 60.0, 1.0]], 'mass_flow_profile'),
        ([[0.0, 0.0]], 'mass_flow_profile'),
    ],
)
def test_malformed_profile_tables_rejected(table, key):
    """Wrong widths, non-positive and non-finite entries are errors."""
    with pytest.raises(ValueError):
        DeclineConfig(**{key: table}).validate()


# ====================================================================
# TIME VECTOR
# ====================================================================


def test_time_vector_matches_geophires():
    """The time vector reproduces the GEOPHIRES discretisation."""
    # Must match Reservoir.timevector of GEOPHIRES, which is
    # linspace(0, lifetime, timesteps_per_year * lifetime).
    config = TimeConfig(plant_lifetime_yr=30, timesteps_per_year=4)
    times = config.time_vector_yr()
    reference = np.linspace(0, 30, 4 * 30)
    assert np.allclose(times, reference), 'matches the GEOPHIRES discretisation'
    assert len(times) == 120, 'timestep count'
    assert times[0] == pytest.approx(0.0, abs=1e-9), 'first time'
    assert times[-1] == pytest.approx(30.0, abs=1e-9), 'last time'


def test_zero_lifetime_rejected():
    """A plant that never runs is caught by validate()."""
    config = TimeConfig(plant_lifetime_yr=0)
    with pytest.raises(ValueError):
        config.validate()
