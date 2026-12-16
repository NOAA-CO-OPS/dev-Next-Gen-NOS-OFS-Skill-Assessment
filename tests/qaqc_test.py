"""Unit tests for opt-in ioos_qc QARTOD observation filtering and reporting."""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd

from ofs_skill.model_processing.model_properties import ModelProperties
from ofs_skill.obs_retrieval.qaqc import (
    AUDIT_COLUMNS,
    SUMMARY_COLUMNS,
    QartodReportCollector,
    add_qaqc_cli_args,
    apply_qaqc_cli_args,
    apply_qartod_qc,
    get_qaqc_config,
    qaqc_signature_extra,
    resolve_qaqc_config,
    strip_fill_sentinels,
    strip_fill_sentinels_with_audit,
)


def _make_time_index(n: int = 20, freq: str = '6min') -> pd.DatetimeIndex:
    return pd.date_range('2026-06-01T00:00:00', periods=n, freq=freq)


def _enabled_cfg(**overrides):
    return {**get_qaqc_config(), 'qaqc_enabled': True, **overrides}


def test_qaqc_disabled_by_default():
    prop = ModelProperties()
    cfg = resolve_qaqc_config(prop)
    assert cfg['qaqc_enabled'] is False
    assert cfg['qaqc_write_summary'] is True
    assert cfg['qaqc_write_audit'] is False
    assert qaqc_signature_extra(prop) == {}

    df = pd.DataFrame({'DateTime': _make_time_index(5), 'OBS': [0.5, 99.0, 0.6, -50.0, 0.5]})
    out = apply_qartod_qc(df, 'water_level')
    assert len(out) == 5


def test_cli_flags_override_defaults():
    parser = argparse.ArgumentParser()
    add_qaqc_cli_args(parser)

    prop = ModelProperties()
    apply_qaqc_cli_args(prop, parser.parse_args([]))
    assert resolve_qaqc_config(prop)['qaqc_enabled'] is False

    apply_qaqc_cli_args(
        prop,
        parser.parse_args(['-qc', '--qaqc-reject-suspect', '--qaqc-audit-csv', '--no-qaqc-summary']),
    )
    resolved = resolve_qaqc_config(prop)
    assert resolved['qaqc_enabled'] is True
    assert resolved['qaqc_reject_suspect'] is True
    assert resolved['qaqc_write_audit'] is True
    assert resolved['qaqc_write_summary'] is False
    sig_extra = qaqc_signature_extra(prop)
    assert sig_extra['qaqc_enabled'] == 'true'
    assert sig_extra['qaqc_reject_suspect'] == 'true'

    apply_qaqc_cli_args(
        prop,
        parser.parse_args(['--no-qaqc', '--qaqc-config', 'conf/qartod_qc.yml']),
    )
    assert resolve_qaqc_config(prop)['qaqc_enabled'] is False
    assert qaqc_signature_extra(prop) == {}


def test_strip_fill_sentinels_before_datum_shift():
    df = pd.DataFrame({'DateTime': _make_time_index(3), 'OBS': [-999.0, 1.25, 9999.0]})
    cleaned = strip_fill_sentinels(df, 'water_level')
    assert len(cleaned) == 1
    assert np.isclose(cleaned['OBS'].iloc[0], 1.25)

    cleaned2, sentinel_df = strip_fill_sentinels_with_audit(df, 'water_level')
    assert len(cleaned2) == 1
    assert len(sentinel_df) == 2


def test_water_level_spike_removed_and_reported(tmp_path):
    times = _make_time_index(20)
    vals = np.sin(np.linspace(0, np.pi, 20)) * 0.8
    vals[10] = 4.5
    df = pd.DataFrame({'DateTime': times, 'OBS': vals})

    collector = QartodReportCollector(
        ofs='cbofs',
        run_start='2026-06-01T00:00:00Z',
        run_end='2026-06-01T02:00:00Z',
        write_summary=True,
        write_audit=True,
    )
    cleaned = apply_qartod_qc(
        df,
        'water_level',
        station_id='8571892',
        source='CO-OPS',
        ofs='cbofs',
        station_metadata=[38.5, -76.1, 0.0, 2.0],
        qaqc_cfg=_enabled_cfg(qaqc_write_audit=True),
        report_collector=collector,
    )
    assert len(cleaned) == 19
    assert times[10] not in set(cleaned['DateTime'])
    assert times[9] in set(cleaned['DateTime'])
    assert times[11] in set(cleaned['DateTime'])

    summary_path, audit_path = collector.flush(tmp_path)
    assert summary_path is not None and audit_path is not None

    summary_df = pd.read_csv(summary_path)
    assert list(summary_df.columns) == list(SUMMARY_COLUMNS)
    assert len(summary_df) == 1
    row = summary_df.iloc[0]
    assert str(row['station_id']) == '8571892'
    assert int(row['total_evaluated']) == 20
    assert int(row['n_rejected']) == 1
    assert int(row['n_retained']) == 19
    assert int(row['fail_spike']) == 1

    audit_df = pd.read_csv(audit_path)
    assert list(audit_df.columns) == list(AUDIT_COLUMNS)
    assert len(audit_df) == 1
    assert audit_df.iloc[0]['timestamp'] == times[10].strftime('%Y-%m-%d %H:%M:%S')
    assert 'spike_test' in str(audit_df.iloc[0]['failed_tests'])
    assert int(audit_df.iloc[0]['rollup_flag']) == 4


def test_report_collector_merges_across_variables_and_updates_station(tmp_path):
    # First run: water_level station 8571892 has 1 rejected point
    c1 = QartodReportCollector('cbofs', '2026-06-01T00:00:00Z', '2026-06-02T00:00:00Z', write_audit=True)
    c1.record_station(
        variable='water_level',
        station_id='8571892',
        source='CO-OPS',
        sentinel_dropped=0,
        total_evaluated=10,
        n_good=9,
        n_suspect=0,
        n_fail=1,
        n_rejected=1,
        reject_suspect=False,
        failed_action='drop',
        test_fail_counts={'spike_test': 1},
        audit_rows=[{
            'ofs': 'cbofs', 'variable': 'water_level', 'station_id': '8571892',
            'source': 'CO-OPS', 'timestamp': '2026-06-01 01:00:00',
            'obs_value': 9.9, 'dir_value': np.nan, 'u_value': np.nan, 'v_value': np.nan,
            'rollup_flag': 4, 'rollup_label': 'FAIL', 'failed_tests': 'spike_test',
            'suspect_tests': '', 'action': 'drop',
        }],
    )
    c1.flush(tmp_path)

    # Second run: adds salinity station + updates water_level 8571892 to 0 rejected
    c2 = QartodReportCollector('cbofs', '2026-06-01T00:00:00Z', '2026-06-02T00:00:00Z', write_audit=True)
    c2.record_station(
        variable='water_level',
        station_id='8571892',
        source='CO-OPS',
        sentinel_dropped=0,
        total_evaluated=10,
        n_good=10,
        n_suspect=0,
        n_fail=0,
        n_rejected=0,
        reject_suspect=False,
        failed_action='drop',
    )
    c2.record_station(
        variable='salinity',
        station_id='8571421',
        source='CO-OPS',
        sentinel_dropped=1,
        total_evaluated=10,
        n_good=10,
        n_suspect=0,
        n_fail=0,
        n_rejected=0,
        reject_suspect=False,
        failed_action='drop',
    )
    summary_path, audit_path = c2.flush(tmp_path)

    summary_df = pd.read_csv(summary_path)
    assert len(summary_df) == 2
    wl_row = summary_df[summary_df['variable'] == 'water_level'].iloc[0]
    assert int(wl_row['n_rejected']) == 0

    # Prior rejected audit row for 8571892 should be cleared after re-evaluation
    audit_df = pd.read_csv(audit_path)
    assert len(audit_df) == 0


def test_great_lakes_and_freshwater_exemptions_when_enabled():
    times = _make_time_index(12)
    wl_df = pd.DataFrame({'DateTime': times, 'OBS': np.full(12, 174.12)})
    assert len(apply_qartod_qc(wl_df, 'water_level', ofs='cbofs', qaqc_cfg=_enabled_cfg())) < 12
    assert len(apply_qartod_qc(wl_df, 'water_level', ofs='leofs', qaqc_cfg=_enabled_cfg())) == 12

    salt_df = pd.DataFrame({'DateTime': times, 'OBS': np.zeros(12)})
    assert len(apply_qartod_qc(salt_df, 'salinity', ofs='cbofs', qaqc_cfg=_enabled_cfg())) == 12


def test_currents_uv_spike_and_usgs_signed_velocity_when_enabled():
    times = _make_time_index(15)
    spd = np.full(15, 0.4)
    ang = np.linspace(350.0, 370.0, 15) % 360.0
    spd[7] = 3.2
    ang[3] = 415.0
    df = pd.DataFrame({'DateTime': times, 'OBS': spd, 'DIR': ang})

    cleaned = apply_qartod_qc(
        df, 'currents', source='CO-OPS', ofs='cbofs', qaqc_cfg=_enabled_cfg()
    )
    assert len(cleaned) == 13
    assert times[3] not in set(cleaned['DateTime'])
    assert times[7] not in set(cleaned['DateTime'])

    usgs_df = pd.DataFrame({
        'DateTime': times,
        'OBS': np.linspace(-0.8, 0.8, 15),
        'DIR': np.zeros(15),
    })
    usgs_cleaned = apply_qartod_qc(
        usgs_df, 'currents', source='USGS', ofs='dbofs', qaqc_cfg=_enabled_cfg()
    )
    assert len(usgs_cleaned) == 15
