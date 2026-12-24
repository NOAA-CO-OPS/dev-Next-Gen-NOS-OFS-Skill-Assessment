"""
IOOS QARTOD quality control integration via ``ioos_qc``.

Disabled by default; enabled via ``-qc`` / ``--qaqc`` (or ``--qaqc-config``)
on the CLI or ``qaqc_enabled=True`` in the ``[qaqc]`` section of
``ofs_dps.conf``.

When enabled, optionally writes:
- ``control_files/qartod_summary_{ofs}.csv``: per-station, per-variable
  summary of evaluated, retained, suspect, and rejected observations with
  per-test failure counts (on by default when QA/QC is active).
- ``control_files/qartod_rejected_{ofs}.csv``: per-timestamp audit table of
  every rejected observation, its value(s), QARTOD flag, and failed test(s)
  (opt-in via ``qaqc_write_audit=True`` or ``--qaqc-audit-csv``).
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import logging
import os
import tempfile
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ofs_skill.obs_retrieval import utils

# Variable -> ioos_qc stream column names in conf/qartod_qc.yml
_VARIABLE_STREAMS: dict[str, tuple[str, ...]] = {
    'water_level': ('water_level',),
    'water_temperature': ('water_temperature',),
    'salinity': ('salinity',),
    'currents': ('current_speed', 'current_direction', 'current_u', 'current_v'),
}

_STAGE1_TESTS = frozenset({'location_test', 'gross_range_test', 'climatology_test'})
_STAGE2A_TESTS = frozenset({'spike_test'})
_STAGE2B_TESTS = frozenset({'rate_of_change_test', 'flat_line_test', 'attenuated_signal_test'})

_FRESHWATER_SALINITY_PSU = 0.5
_SLACK_CURRENT_MPS = 0.001

ALL_QAQC_PROVIDERS: tuple[str, ...] = ('co-ops', 'ndbc', 'usgs', 'chs')

_PROVIDER_ALIASES: dict[str, str] = {
    'co-ops': 'co-ops',
    'coops': 'co-ops',
    'co_ops': 'co-ops',
    'tc': 'co-ops',
    'tac': 'co-ops',
    't&c': 'co-ops',
    'tandc': 'co-ops',
    'ndbc': 'ndbc',
    'usgs': 'usgs',
    'chs': 'chs',
}


def normalize_qaqc_providers(
    raw_value: str | list[str] | tuple[str, ...] | set[str] | None,
) -> tuple[str, ...]:
    """Normalize a comma/semicolon-separated or iterable provider spec into a canonical tuple."""
    if raw_value is None:
        return ALL_QAQC_PROVIDERS
    if isinstance(raw_value, list | tuple | set):
        tokens = [
            tok.strip().lower()
            for part in raw_value
            for tok in str(part).replace(';', ',').split(',')
        ]
    else:
        tokens = [
            tok.strip().lower()
            for tok in str(raw_value).replace(';', ',').split(',')
        ]
    tokens = [t for t in tokens if t]
    if not tokens or 'all' in tokens or '*' in tokens:
        return ALL_QAQC_PROVIDERS
    if tokens == ['none']:
        return ()

    canonical: set[str] = set()
    for tok in tokens:
        mapped = _PROVIDER_ALIASES.get(tok)
        if mapped is None:
            valid = ', '.join((*ALL_QAQC_PROVIDERS, 'all'))
            raise ValueError(
                f"Unknown QA/QC station provider '{tok}'. Valid options: {valid}"
            )
        canonical.add(mapped)
    return tuple(p for p in ALL_QAQC_PROVIDERS if p in canonical)


def is_provider_qaqc_enabled(
    source: str | None,
    qaqc_cfg: dict[str, Any] | None,
) -> bool:
    """Return True when QA/QC is enabled globally and for ``source``'s provider."""
    if not qaqc_cfg or not qaqc_cfg.get('qaqc_enabled', False):
        return False
    allowed = normalize_qaqc_providers(qaqc_cfg.get('qaqc_providers'))
    if not allowed:
        return False
    if set(allowed) == set(ALL_QAQC_PROVIDERS):
        return True
    if not source:
        return False
    raw_src = str(source).strip().lower()
    canon_source = _PROVIDER_ALIASES.get(raw_src, raw_src)
    return canon_source in allowed

_FLAG_LABELS: dict[int, str] = {
    1: 'GOOD',
    2: 'UNKNOWN',
    3: 'SUSPECT',
    4: 'FAIL',
    9: 'MISSING',
}

SUMMARY_COLUMNS: tuple[str, ...] = (
    'ofs',
    'variable',
    'station_id',
    'source',
    'run_start',
    'run_end',
    'sentinel_dropped',
    'total_evaluated',
    'n_good',
    'n_suspect',
    'n_fail',
    'n_rejected',
    'n_retained',
    'pct_rejected',
    'reject_suspect',
    'failed_action',
    'fail_location',
    'fail_gross_range',
    'fail_climatology',
    'fail_spike',
    'fail_rate_of_change',
    'fail_flat_line',
    'fail_attenuated_signal',
    'suspect_tests',
    'config_file',
    'recorded_utc',
)

AUDIT_COLUMNS: tuple[str, ...] = (
    'ofs',
    'variable',
    'station_id',
    'source',
    'timestamp',
    'obs_value',
    'dir_value',
    'u_value',
    'v_value',
    'rollup_flag',
    'rollup_label',
    'failed_tests',
    'suspect_tests',
    'action',
)

# Mtime-keyed cache for parsed qartod_qc.yml dictionaries across worker threads.
_YAML_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Any]]] = {}
_YAML_CACHE_LOCK = threading.Lock()


def _csv_safe(value: Any) -> Any:
    """Neutralize spreadsheet formula injection in exported CSV text cells."""
    if isinstance(value, str) and value[:1] in ('=', '+', '-', '@'):
        return "'" + value
    return value


def _write_csv_atomic(df: pd.DataFrame, csv_path: Path) -> None:
    """Atomically write ``df`` to ``csv_path`` via a same-directory temp file."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(csv_path.parent),
        prefix='.' + csv_path.name + '.',
        suffix='.tmp',
    )
    os.close(fd)
    try:
        df.to_csv(tmp_name, index=False)
        os.replace(tmp_name, csv_path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp_name)
        raise


class QartodReportCollector:
    """Thread-safe accumulator for per-run QARTOD summary and audit CSVs.

    Mirrors the ``StationLedger`` pattern in ``get_skill.py``: worker threads
    record station metrics and rejected-point audit rows in memory under a
    lock, and the orchestrator flushes ``control_files/qartod_summary_{ofs}.csv``
    (and optionally ``control_files/qartod_rejected_{ofs}.csv``) once at the
    end of ``get_station_observations()`` with merge-on-key support.
    """

    def __init__(
        self,
        ofs: str,
        run_start: str = '',
        run_end: str = '',
        *,
        write_summary: bool = True,
        write_audit: bool = False,
    ) -> None:
        self.ofs = str(ofs).lower()
        self.run_start = str(run_start)
        self.run_end = str(run_end)
        self.write_summary = bool(write_summary)
        self.write_audit = bool(write_audit)
        self._lock = threading.Lock()
        self._summary_rows: list[dict[str, Any]] = []
        self._audit_rows: list[dict[str, Any]] = []
        self._evaluated_keys: set[tuple[str, str, str]] = set()

    def record_station(
        self,
        *,
        variable: str,
        station_id: str,
        source: str,
        sentinel_dropped: int,
        total_evaluated: int,
        n_good: int,
        n_suspect: int,
        n_fail: int,
        n_rejected: int,
        reject_suspect: bool,
        failed_action: str,
        test_fail_counts: dict[str, int] | None = None,
        test_suspect_counts: dict[str, int] | None = None,
        config_file: str = '',
        audit_rows: list[dict[str, Any]] | None = None,
    ) -> None:
        """Record QA/QC results for one station/variable evaluation."""
        fail_counts = test_fail_counts or {}
        sus_counts = test_suspect_counts or {}
        n_retained = max(0, int(total_evaluated) - int(n_rejected))
        pct_rejected = (
            round(100.0 * float(n_rejected) / float(total_evaluated), 3)
            if total_evaluated > 0
            else 0.0
        )
        suspect_summary = (
            ';'.join(f'{k}={v}' for k, v in sorted(sus_counts.items()) if v > 0) or 'none'
        )
        summary_row = {
            'ofs': _csv_safe(self.ofs),
            'variable': _csv_safe(variable),
            'station_id': _csv_safe(str(station_id)),
            'source': _csv_safe(str(source)),
            'run_start': _csv_safe(self.run_start),
            'run_end': _csv_safe(self.run_end),
            'sentinel_dropped': int(sentinel_dropped),
            'total_evaluated': int(total_evaluated),
            'n_good': int(n_good),
            'n_suspect': int(n_suspect),
            'n_fail': int(n_fail),
            'n_rejected': int(n_rejected),
            'n_retained': int(n_retained),
            'pct_rejected': pct_rejected,
            'reject_suspect': bool(reject_suspect),
            'failed_action': _csv_safe(str(failed_action)),
            'fail_location': int(fail_counts.get('location_test', 0)),
            'fail_gross_range': int(fail_counts.get('gross_range_test', 0)),
            'fail_climatology': int(fail_counts.get('climatology_test', 0)),
            'fail_spike': int(fail_counts.get('spike_test', 0)),
            'fail_rate_of_change': int(fail_counts.get('rate_of_change_test', 0)),
            'fail_flat_line': int(fail_counts.get('flat_line_test', 0)),
            'fail_attenuated_signal': int(fail_counts.get('attenuated_signal_test', 0)),
            'suspect_tests': _csv_safe(suspect_summary),
            'config_file': _csv_safe(os.path.basename(config_file) if config_file else ''),
            'recorded_utc': datetime.now(UTC).strftime('%Y-%m-%dT%H:%M:%SZ'),
        }

        key = (self.ofs, str(variable), str(station_id))
        with self._lock:
            self._evaluated_keys.add(key)
            if self.write_summary:
                self._summary_rows.append(summary_row)
            if self.write_audit and audit_rows:
                self._audit_rows.extend(audit_rows)

    def has_records(self) -> bool:
        """Return True if at least one station was evaluated."""
        with self._lock:
            return bool(self._evaluated_keys)

    def log_summary(self, logger: logging.Logger | None) -> None:
        """Emit a one-line aggregate QARTOD tally to ``logger``."""
        if logger is None:
            return
        with self._lock:
            rows = list(self._summary_rows)
            n_eval_stations = len(self._evaluated_keys)
        if not rows:
            if n_eval_stations == 0:
                return
            logger.info('QARTOD run summary (%s): %d station(s) evaluated.', self.ofs, n_eval_stations)
            return
        tot_eval = sum(r['total_evaluated'] for r in rows)
        tot_rej = sum(r['n_rejected'] for r in rows)
        tot_sus = sum(r['n_suspect'] for r in rows)
        tot_sent = sum(r['sentinel_dropped'] for r in rows)
        pct = (100.0 * tot_rej / tot_eval) if tot_eval > 0 else 0.0
        logger.info(
            'QARTOD run summary (%s): %d station-variable(s) evaluated, '
            '%d obs evaluated, %d rejected (%.2f%%), %d suspect, %d sentinel(s) stripped.',
            self.ofs,
            len(rows),
            tot_eval,
            tot_rej,
            pct,
            tot_sus,
            tot_sent,
        )

    def write_summary_csv(
        self,
        control_files_path: str | Path,
        logger: logging.Logger | None = None,
        *,
        merge_existing: bool = True,
    ) -> str | None:
        """Write ``qartod_summary_{ofs}.csv`` into ``control_files_path``."""
        if not self.write_summary:
            return None
        with self._lock:
            new_rows = list(self._summary_rows)
            eval_keys = set(self._evaluated_keys)
        if not new_rows:
            return None

        csv_path = Path(control_files_path) / f'qartod_summary_{self.ofs}.csv'
        new_df = pd.DataFrame(new_rows, columns=list(SUMMARY_COLUMNS))

        if merge_existing and csv_path.is_file():
            try:
                existing = pd.read_csv(csv_path, dtype={'ofs': str, 'variable': str, 'station_id': str})
                if not existing.empty and {'ofs', 'variable', 'station_id'}.issubset(existing.columns):
                    keep_mask = [
                        (str(o), str(v), str(s)) not in eval_keys
                        for o, v, s in zip(existing['ofs'], existing['variable'], existing['station_id'])
                    ]
                    existing = existing.loc[keep_mask]
                    new_df = pd.concat([existing, new_df], ignore_index=True)
            except (OSError, ValueError, pd.errors.EmptyDataError) as exc:
                if logger is not None:
                    logger.warning('Could not merge existing %s (%s); rewriting.', csv_path, exc)

        # Ensure column order and deterministic sort
        for col in SUMMARY_COLUMNS:
            if col not in new_df.columns:
                new_df[col] = ''
        new_df = new_df[list(SUMMARY_COLUMNS)]
        new_df = new_df.drop_duplicates(
            subset=['ofs', 'variable', 'station_id'], keep='last'
        ).sort_values(['variable', 'station_id'], kind='mergesort').reset_index(drop=True)

        _write_csv_atomic(new_df, csv_path)
        if logger is not None:
            logger.info('QARTOD summary CSV written to %s (%d row(s))', csv_path, len(new_df))
        return str(csv_path)

    def write_audit_csv(
        self,
        control_files_path: str | Path,
        logger: logging.Logger | None = None,
        *,
        merge_existing: bool = True,
    ) -> str | None:
        """Write per-timestamp ``qartod_rejected_{ofs}.csv`` into ``control_files_path``."""
        if not self.write_audit:
            return None
        with self._lock:
            new_rows = list(self._audit_rows)
            eval_keys = set(self._evaluated_keys)
        if not eval_keys:
            return None

        csv_path = Path(control_files_path) / f'qartod_rejected_{self.ofs}.csv'
        new_df = pd.DataFrame(new_rows, columns=list(AUDIT_COLUMNS))

        if merge_existing and csv_path.is_file():
            try:
                existing = pd.read_csv(
                    csv_path, dtype={'ofs': str, 'variable': str, 'station_id': str}
                )
                if not existing.empty and {'ofs', 'variable', 'station_id'}.issubset(existing.columns):
                    keep_mask = [
                        (str(o), str(v), str(s)) not in eval_keys
                        for o, v, s in zip(existing['ofs'], existing['variable'], existing['station_id'])
                    ]
                    existing = existing.loc[keep_mask]
                    new_df = pd.concat([existing, new_df], ignore_index=True)
            except (OSError, ValueError, pd.errors.EmptyDataError) as exc:
                if logger is not None:
                    logger.warning('Could not merge existing %s (%s); rewriting.', csv_path, exc)

        for col in AUDIT_COLUMNS:
            if col not in new_df.columns:
                new_df[col] = ''
        new_df = new_df[list(AUDIT_COLUMNS)]
        if not new_df.empty:
            new_df = new_df.sort_values(
                ['variable', 'station_id', 'timestamp'], kind='mergesort'
            ).reset_index(drop=True)

        _write_csv_atomic(new_df, csv_path)
        if logger is not None:
            logger.info(
                'QARTOD rejected-points audit CSV written to %s (%d rejected obs)',
                csv_path,
                len(new_df),
            )
        return str(csv_path)

    def flush(
        self,
        control_files_path: str | Path,
        logger: logging.Logger | None = None,
        *,
        merge_existing: bool = True,
    ) -> tuple[str | None, str | None]:
        """Log run summary and write enabled CSV reports."""
        self.log_summary(logger)
        summary_path = self.write_summary_csv(
            control_files_path, logger, merge_existing=merge_existing
        )
        audit_path = self.write_audit_csv(
            control_files_path, logger, merge_existing=merge_existing
        )
        return summary_path, audit_path


def add_qaqc_cli_args(parser: argparse.ArgumentParser) -> None:
    """Register opt-in QARTOD QA/QC CLI flags on an ``ArgumentParser``."""
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        '-qc',
        '--qaqc',
        dest='qaqc',
        action='store_true',
        default=False,
        help=(
            'Enable IOOS QARTOD observation QA/QC filtering via ioos_qc '
            '(default: disabled unless qaqc_enabled=True in ofs_dps.conf).'
        ),
    )
    group.add_argument(
        '--no-qaqc',
        dest='no_qaqc',
        action='store_true',
        default=False,
        help=(
            'Disable observation QA/QC filtering for this run, overriding '
            'qaqc_enabled=True in ofs_dps.conf.'
        ),
    )
    parser.add_argument(
        '--qaqc-config',
        dest='qaqc_config',
        required=False,
        default=None,
        help=(
            'Path to an ioos_qc QARTOD YAML/JSON config file '
            '(default: conf/qartod_qc.yml). Implies --qaqc unless --no-qaqc is set.'
        ),
    )
    parser.add_argument(
        '--qaqc-providers',
        dest='qaqc_providers',
        required=False,
        default=None,
        help=(
            'Comma-separated station providers to apply QARTOD QA/QC to '
            "(options: co-ops, ndbc, usgs, chs, or all; e.g. '--qaqc-providers ndbc'). "
            'Stations from non-selected providers are retrieved without QARTOD filtering.'
        ),
    )
    parser.add_argument(
        '--qaqc-reject-suspect',
        dest='qaqc_reject_suspect',
        action='store_true',
        default=False,
        help=(
            'Reject observations flagged SUSPECT (QARTOD flag=3) in addition '
            'to FAIL (flag=4) when QA/QC is enabled.'
        ),
    )
    parser.add_argument(
        '--qaqc-audit-csv',
        dest='qaqc_audit_csv',
        action='store_true',
        default=False,
        help=(
            'Write a per-timestamp rejected-points audit CSV '
            '(control_files/qartod_rejected_{ofs}.csv) when QA/QC is enabled.'
        ),
    )
    parser.add_argument(
        '--no-qaqc-summary',
        dest='no_qaqc_summary',
        action='store_true',
        default=False,
        help=(
            'Suppress writing the per-run QARTOD summary CSV '
            '(control_files/qartod_summary_{ofs}.csv).'
        ),
    )


def apply_qaqc_cli_args(prop: Any, run_args: Any) -> None:
    """Copy parsed QA/QC CLI arguments onto ``ModelProperties`` (GUI-safe)."""
    if getattr(run_args, 'no_qaqc', False):
        prop.qaqc = False
    elif getattr(run_args, 'qaqc', False):
        prop.qaqc = True
    else:
        prop.qaqc = None

    prop.qaqc_config = getattr(run_args, 'qaqc_config', None)
    raw_providers = getattr(run_args, 'qaqc_providers', None)
    prop.qaqc_providers = (
        ','.join(normalize_qaqc_providers(raw_providers))
        if raw_providers is not None
        else None
    )
    prop.qaqc_reject_suspect = (
        True if getattr(run_args, 'qaqc_reject_suspect', False) else None
    )
    prop.qaqc_write_audit = (
        True if getattr(run_args, 'qaqc_audit_csv', False) else None
    )
    prop.qaqc_write_summary = (
        False if getattr(run_args, 'no_qaqc_summary', False) else None
    )


def _resolve_qaqc_yaml_path(
    raw_path: str,
    base_path: str | Path | None = None,
) -> Path:
    """Resolve ``qaqc_config_file`` against ``base_path`` or the package root."""
    candidate = Path(os.path.expanduser(raw_path.strip()))
    if candidate.is_absolute():
        return candidate
    resolved = utils.resolve_asset_path(base_path, *candidate.parts)
    return Path(resolved)


def get_qaqc_config(
    logger: logging.Logger | None = None,
    config_file: str | Path | None = None,
    base_path: str | Path | None = None,
) -> dict[str, Any]:
    """Read ``[qaqc]`` settings from ``ofs_dps.conf`` (defaults to disabled)."""
    defaults: dict[str, Any] = {
        'qaqc_enabled': False,
        'qaqc_config_file': str(_resolve_qaqc_yaml_path('conf/qartod_qc.yml', base_path)),
        'qaqc_providers': ','.join(ALL_QAQC_PROVIDERS),
        'qaqc_reject_suspect': False,
        'qaqc_failed_action': 'drop',
        'qaqc_max_gap_sec': 3600.0,
        'qaqc_write_summary': True,
        'qaqc_write_audit': False,
    }
    if logger is None:
        logger = logging.getLogger(__name__)

    u = utils.Utils(config_file=config_file)
    try:
        parser = utils._read_config_cached(u.get_config_file())
    except OSError:
        return defaults

    if not parser.has_section('qaqc'):
        return defaults

    raw = u.read_config_section('qaqc', logger)
    result = dict(defaults)

    enabled_str = raw.get('qaqc_enabled', 'false').strip().lower()
    result['qaqc_enabled'] = enabled_str in ('true', '1', 'yes', 't')

    reject_str = raw.get('qaqc_reject_suspect', 'false').strip().lower()
    result['qaqc_reject_suspect'] = reject_str in ('true', '1', 'yes', 't')

    summary_str = raw.get('qaqc_write_summary', 'true').strip().lower()
    result['qaqc_write_summary'] = summary_str in ('true', '1', 'yes', 't')

    audit_str = raw.get('qaqc_write_audit', 'false').strip().lower()
    result['qaqc_write_audit'] = audit_str in ('true', '1', 'yes', 't')

    action = raw.get('qaqc_failed_action', 'drop').strip().lower()
    result['qaqc_failed_action'] = action if action in ('drop', 'nan') else 'drop'

    gap_str = raw.get('qaqc_max_gap_sec', '').strip()
    if gap_str:
        try:
            val = float(gap_str)
            if val > 0:
                result['qaqc_max_gap_sec'] = val
        except ValueError:
            pass

    yaml_raw = raw.get('qaqc_config_file', 'conf/qartod_qc.yml').strip()
    if yaml_raw:
        result['qaqc_config_file'] = str(_resolve_qaqc_yaml_path(yaml_raw, base_path))

    providers_raw = raw.get('qaqc_providers')
    if providers_raw is not None and providers_raw.strip():
        result['qaqc_providers'] = ','.join(normalize_qaqc_providers(providers_raw))

    return result


def resolve_qaqc_config(
    prop: Any = None,
    logger: logging.Logger | None = None,
    *,
    config_file: str | Path | None = None,
    base_path: str | Path | None = None,
) -> dict[str, Any]:
    """Merge ``ofs_dps.conf`` ``[qaqc]`` settings with CLI overrides on ``prop``."""
    effective_conf = (
        config_file if config_file is not None else getattr(prop, 'config_file', None)
    )
    effective_base = base_path if base_path is not None else getattr(prop, 'path', None)
    cfg = get_qaqc_config(logger=logger, config_file=effective_conf, base_path=effective_base)

    if prop is None:
        return cfg

    cli_qaqc = getattr(prop, 'qaqc', None)
    cli_qaqc_config = getattr(prop, 'qaqc_config', None)
    cli_qaqc_providers = getattr(prop, 'qaqc_providers', None)
    cli_reject_suspect = getattr(prop, 'qaqc_reject_suspect', None)
    cli_write_audit = getattr(prop, 'qaqc_write_audit', None)
    cli_write_summary = getattr(prop, 'qaqc_write_summary', None)

    if cli_qaqc_config:
        cfg['qaqc_config_file'] = str(
            _resolve_qaqc_yaml_path(str(cli_qaqc_config), effective_base)
        )
        if cli_qaqc is None:
            cfg['qaqc_enabled'] = True

    if cli_qaqc_providers is not None:
        cfg['qaqc_providers'] = ','.join(normalize_qaqc_providers(cli_qaqc_providers))
    else:
        cfg['qaqc_providers'] = ','.join(
            normalize_qaqc_providers(cfg.get('qaqc_providers'))
        )

    if cli_qaqc is not None:
        cfg['qaqc_enabled'] = bool(cli_qaqc)

    if cli_qaqc_providers is not None and not cfg['qaqc_enabled'] and logger is not None:
        logger.warning(
            '--qaqc-providers was set, but QA/QC is disabled; '
            'pass -qc/--qaqc to enable observation QA/QC.'
        )

    if cli_reject_suspect is not None:
        cfg['qaqc_reject_suspect'] = bool(cli_reject_suspect)
        if cli_reject_suspect and not cfg['qaqc_enabled'] and logger is not None:
            logger.warning(
                '--qaqc-reject-suspect was set, but QA/QC is disabled; '
                'pass -qc/--qaqc to enable observation QA/QC.'
            )

    if cli_write_audit is not None:
        cfg['qaqc_write_audit'] = bool(cli_write_audit)
        if cli_write_audit and not cfg['qaqc_enabled'] and logger is not None:
            logger.warning(
                '--qaqc-audit-csv was set, but QA/QC is disabled; '
                'pass -qc/--qaqc to enable observation QA/QC.'
            )

    if cli_write_summary is not None:
        cfg['qaqc_write_summary'] = bool(cli_write_summary)

    return cfg


def qaqc_signature_extra(
    prop: Any,
    *,
    source: str | None = None,
) -> dict[str, Any]:
    """Return ``extra`` keys for ``cache_manifest.run_signature`` on ``.obs``/``.int``.

    Returns ``{}`` when QA/QC is disabled globally or when ``source`` is
    provided and excluded by ``qaqc_providers`` (so non-QA/QC providers keep
    their standard unfiltered cache signature and avoid unnecessary re-fetches).
    """
    cfg = resolve_qaqc_config(prop)
    if not cfg['qaqc_enabled']:
        return {}
    if source is not None and not is_provider_qaqc_enabled(source, cfg):
        return {}
    providers = normalize_qaqc_providers(cfg.get('qaqc_providers'))
    if not providers:
        return {}
    sig: dict[str, Any] = {
        'qaqc_enabled': 'true',
        'qaqc_reject_suspect': str(cfg['qaqc_reject_suspect']).lower(),
        'qaqc_failed_action': cfg['qaqc_failed_action'],
        'qaqc_max_gap_sec': str(cfg['qaqc_max_gap_sec']),
        'qaqc_config_file': cfg['qaqc_config_file'],
    }
    if source is None and set(providers) != set(ALL_QAQC_PROVIDERS):
        sig['qaqc_providers'] = ','.join(providers)
    return sig


def _load_yaml_cached(yaml_path: Path, loader_fn: Any) -> dict[str, Any]:
    """Load and cache an ``ioos_qc`` YAML/JSON config dict by ``(mtime_ns, size)``."""
    stat = os.stat(yaml_path)
    key = (stat.st_mtime_ns, stat.st_size)
    with _YAML_CACHE_LOCK:
        cached = _YAML_CACHE.get(yaml_path)
        if cached is not None and cached[0] == key:
            return cached[1]
    parsed = loader_fn(str(yaml_path))
    with _YAML_CACHE_LOCK:
        _YAML_CACHE[yaml_path] = (key, parsed)
    return parsed


def strip_fill_sentinels_with_audit(
    timeseries: pd.DataFrame | None,
    variable: str,
) -> tuple[pd.DataFrame | None, pd.DataFrame]:
    """Remove raw ``<= -999`` / ``>= 999`` fill sentinels prior to datum shifts.

    Returns ``(cleaned_df, sentinel_rows_df)`` where ``sentinel_rows_df`` holds
    only rows removed due to sentinel values (not pre-existing ``NaN``s) so
    the QARTOD summary and audit CSVs can report pre-shift sentinel drops.
    """
    if timeseries is None or timeseries.empty:
        return timeseries, pd.DataFrame()
    df = timeseries.copy()
    obs_num = pd.to_numeric(df['OBS'], errors='coerce')
    obs_sentinel = obs_num.notna() & ((obs_num <= -999.0) | (obs_num >= 999.0))
    df['OBS'] = obs_num.mask(obs_sentinel, np.nan)

    if variable == 'currents' and 'DIR' in df.columns:
        dir_num = pd.to_numeric(df['DIR'], errors='coerce')
        dir_sentinel = dir_num.notna() & ((dir_num <= -999.0) | (dir_num >= 999.0))
        df['DIR'] = dir_num.mask(dir_sentinel, np.nan)
        sentinel_mask = obs_sentinel | dir_sentinel
        sentinel_df = timeseries.loc[sentinel_mask].copy()
        cleaned = df[df['OBS'].notna() & df['DIR'].notna()]
    else:
        sentinel_df = timeseries.loc[obs_sentinel].copy()
        cleaned = df[df['OBS'].notna()]

    return cleaned, sentinel_df


def strip_fill_sentinels(timeseries: pd.DataFrame | None, variable: str) -> pd.DataFrame | None:
    """Remove raw ``<= -999`` / ``>= 999`` fill sentinels prior to datum shifts."""
    cleaned, _ = strip_fill_sentinels_with_audit(timeseries, variable)
    return cleaned


def _sentinel_audit_rows(
    sentinel_df: pd.DataFrame | None,
    *,
    ofs: str,
    variable: str,
    station_id: str,
    source: str,
    action: str,
) -> list[dict[str, Any]]:
    """Convert pre-shift sentinel drops into audit CSV row dicts."""
    if sentinel_df is None or sentinel_df.empty:
        return []
    rows: list[dict[str, Any]] = []
    dt_col = pd.to_datetime(sentinel_df['DateTime'], errors='coerce')
    obs_col = pd.to_numeric(sentinel_df['OBS'], errors='coerce')
    dir_col = (
        pd.to_numeric(sentinel_df['DIR'], errors='coerce')
        if variable == 'currents' and 'DIR' in sentinel_df.columns
        else pd.Series(np.nan, index=sentinel_df.index)
    )
    for dt_val, obs_val, dir_val in zip(dt_col, obs_col, dir_col):
        ts_str = dt_val.strftime('%Y-%m-%d %H:%M:%S') if pd.notna(dt_val) else ''
        rows.append({
            'ofs': _csv_safe(ofs.lower()),
            'variable': _csv_safe(variable),
            'station_id': _csv_safe(str(station_id)),
            'source': _csv_safe(str(source)),
            'timestamp': ts_str,
            'obs_value': float(obs_val) if pd.notna(obs_val) else np.nan,
            'dir_value': float(dir_val) if pd.notna(dir_val) else np.nan,
            'u_value': np.nan,
            'v_value': np.nan,
            'rollup_flag': 9,
            'rollup_label': 'SENTINEL',
            'failed_tests': 'fill_sentinel',
            'suspect_tests': '',
            'action': _csv_safe(action),
        })
    return rows


def _parse_station_coords(
    station_metadata: list[Any] | tuple[Any, ...] | None,
) -> tuple[float, float, float]:
    """Extract ``(lat, lon, depth_m)`` from a ``station_ctl_file_extract`` metadata row."""
    lat, lon, depth = np.nan, np.nan, 0.0
    if not station_metadata:
        return lat, lon, depth
    try:
        lat = float(station_metadata[0])
        lon = float(station_metadata[1])
    except (IndexError, TypeError, ValueError):
        lat, lon = np.nan, np.nan
    if len(station_metadata) > 3:
        try:
            depth = float(station_metadata[3])
        except (TypeError, ValueError):
            depth = 0.0
    return lat, lon, depth


def _insert_gap_breakers(df: pd.DataFrame, max_gap_sec: float) -> tuple[pd.DataFrame, float]:
    """Insert temporary ``NaN`` rows across telemetry outages."""
    dt_sec = df['time'].diff().dt.total_seconds()
    pos_dt = dt_sec[dt_sec > 0]
    median_dt = float(pos_dt.median()) if not pos_dt.empty else 360.0
    gap_limit = max(3.0 * median_dt, max_gap_sec)

    df = df.copy()
    df['_orig_idx'] = np.arange(len(df), dtype=int)
    df['_is_gap'] = False

    gap_positions = np.flatnonzero((dt_sec > gap_limit).to_numpy())
    if len(gap_positions) == 0:
        return df, median_dt

    breakers = []
    for pos in gap_positions:
        prev_time = df['time'].iloc[pos - 1]
        breakers.append({
            'time': prev_time + pd.Timedelta(seconds=1),
            'z': df['z'].iloc[pos - 1],
            'lat': df['lat'].iloc[pos - 1],
            'lon': df['lon'].iloc[pos - 1],
            '_orig_idx': -1,
            '_is_gap': True,
        })
    breaker_df = pd.DataFrame(breakers)
    combined = pd.concat([df, breaker_df], ignore_index=True)
    combined = combined.sort_values('time', kind='mergesort').reset_index(drop=True)
    return combined, median_dt


def _build_stage_config(
    config_cls: Any,
    raw_cfg: dict[str, Any],
    allowed_streams: tuple[str, ...],
    allowed_tests: frozenset[str],
    *,
    has_coords: bool,
    is_lake_wl: bool,
    is_usgs_currents: bool,
    median_dt: float,
) -> Any:
    """Slice ``raw_cfg`` down to one execution stage and adapt runtime bounds."""
    contexts_in = raw_cfg.get('contexts')
    if contexts_in is None:
        contexts_in = [{'region': None, 'window': None, 'streams': raw_cfg.get('streams', {})}]

    contexts_out: list[dict[str, Any]] = []
    stream_set = set(allowed_streams)

    for ctx in contexts_in:
        streams_in = ctx.get('streams') or {}
        streams_out: dict[str, Any] = {}
        for stream_id, stream_body in streams_in.items():
            if stream_id not in stream_set:
                continue
            qartod_in = (stream_body or {}).get('qartod') or {}
            qartod_out: dict[str, Any] = {}

            for test_name, test_params in qartod_in.items():
                if test_name not in allowed_tests:
                    continue
                if test_name == 'location_test' and not has_coords:
                    continue
                if is_lake_wl and test_name in ('flat_line_test', 'attenuated_signal_test'):
                    continue

                params = copy.deepcopy(test_params) if test_params is not None else {}

                if (
                    is_usgs_currents
                    and stream_id == 'current_speed'
                    and test_name == 'gross_range_test'
                ):
                    fspan = params.get('fail_span')
                    if isinstance(fspan, list | tuple) and len(fspan) == 2:
                        hi = float(fspan[1])
                        params['fail_span'] = [-hi, hi]
                    sspan = params.get('suspect_span')
                    if isinstance(sspan, list | tuple) and len(sspan) == 2:
                        shi = float(sspan[1])
                        params['suspect_span'] = [-shi, shi]

                if test_name == 'flat_line_test' and median_dt > 0:
                    sus_sec = float(params.get('suspect_threshold', 0))
                    fail_sec = float(params.get('fail_threshold', 0))
                    params['suspect_threshold'] = int(max(sus_sec, 3.0 * median_dt))
                    params['fail_threshold'] = int(max(fail_sec, 5.0 * median_dt))

                if (
                    test_name == 'rate_of_change_test'
                    and stream_id in ('current_u', 'current_v')
                    and median_dt > 360.0
                ):
                    scale = 360.0 / median_dt
                    if 'threshold' in params and params['threshold'] is not None:
                        params['threshold'] = float(params['threshold']) * scale
                    if 'fail_threshold' in params and params['fail_threshold'] is not None:
                        params['fail_threshold'] = float(params['fail_threshold']) * scale

                qartod_out[test_name] = params

            if qartod_out:
                streams_out[stream_id] = {'qartod': qartod_out}

        if streams_out:
            new_ctx: dict[str, Any] = {'streams': streams_out}
            if ctx.get('region') is not None and has_coords:
                new_ctx['region'] = copy.deepcopy(ctx['region'])
            if ctx.get('window') is not None:
                new_ctx['window'] = copy.deepcopy(ctx['window'])
            contexts_out.append(new_ctx)

    if not contexts_out:
        return None
    return config_cls({'contexts': contexts_out})


def apply_qartod_qc(
    timeseries: pd.DataFrame | None,
    variable: str,
    *,
    station_id: str = '',
    source: str = '',
    ofs: str = '',
    station_metadata: list[Any] | tuple[Any, ...] | None = None,
    logger: logging.Logger | None = None,
    qaqc_cfg: dict[str, Any] | None = None,
    config_file: str | Path | None = None,
    base_path: str | Path | None = None,
    report_collector: QartodReportCollector | None = None,
    sentinel_dropped_df: pd.DataFrame | None = None,
) -> pd.DataFrame | None:
    """Filter ``timeseries`` through ``ioos_qc`` QARTOD checks when enabled."""
    if timeseries is None or timeseries.empty:
        return timeseries
    if variable not in _VARIABLE_STREAMS:
        return timeseries
    if logger is None:
        logger = logging.getLogger(__name__)

    if qaqc_cfg is None:
        qaqc_cfg = get_qaqc_config(logger=logger, config_file=config_file, base_path=base_path)
    if not is_provider_qaqc_enabled(source or None, qaqc_cfg):
        return timeseries

    try:
        from ioos_qc import qartod
        from ioos_qc.config import Config
        from ioos_qc.qartod import QartodFlags
        from ioos_qc.results import collect_results
        from ioos_qc.streams import PandasStream
        from ioos_qc.utils import load_config_as_dict
    except ImportError as exc:
        raise ImportError(
            "QA/QC is enabled, but 'ioos_qc' is not installed. "
            "Install it via 'conda install -c conda-forge ioos-qc' or 'pip install ioos-qc'."
        ) from exc

    yaml_path = Path(qaqc_cfg['qaqc_config_file'])
    if not yaml_path.is_file():
        raise FileNotFoundError(f'QARTOD YAML configuration file not found: {yaml_path}')

    raw_yaml = _load_yaml_cached(yaml_path, load_config_as_dict)

    def _run_stage(work_frame: pd.DataFrame, stage_cfg: Any) -> list[tuple[str, str, np.ndarray]]:
        if stage_cfg is None:
            return []
        stream = PandasStream(work_frame, time='time', z='z', lat='lat', lon='lon')
        collected = list(collect_results(stream.run(stage_cfg), how='list'))
        out: list[tuple[str, str, np.ndarray]] = []
        for res in collected:
            arr = np.ma.filled(res.results, QartodFlags.UNKNOWN).astype(np.uint8)
            out.append((str(res.stream_id), str(res.test), arr))
        return out

    df = timeseries.copy()
    df['DateTime'] = pd.to_datetime(df['DateTime'])
    df['OBS'] = pd.to_numeric(df['OBS'], errors='coerce')
    if variable == 'currents':
        df['DIR'] = pd.to_numeric(df['DIR'], errors='coerce')

    df = (
        df.sort_values('DateTime', kind='mergesort')
        .drop_duplicates(subset=['DateTime'], keep='first')
        .reset_index(drop=True)
    )
    if df.empty:
        return df

    lat, lon, meta_depth = _parse_station_coords(station_metadata)
    has_coords = bool(np.isfinite(lat) and np.isfinite(lon))
    is_lake_wl = variable == 'water_level' and ofs.strip().lower().startswith('l')
    is_usgs_currents = variable == 'currents' and source.strip().upper() == 'USGS'

    z_vals = (
        pd.to_numeric(df['DEP01'], errors='coerce').fillna(meta_depth).to_numpy()
        if 'DEP01' in df.columns
        else np.full(len(df), meta_depth, dtype=float)
    )

    base_work = pd.DataFrame({
        'time': df['DateTime'],
        'z': z_vals,
        'lat': np.full(len(df), lat, dtype=float),
        'lon': np.full(len(df), lon, dtype=float),
    })

    stream_names = _VARIABLE_STREAMS[variable]
    u_orig: np.ndarray | None = None
    v_orig: np.ndarray | None = None
    if variable != 'currents':
        base_work[variable] = df['OBS'].to_numpy(dtype=float)
    else:
        spd = df['OBS'].to_numpy(dtype=float)
        ang = df['DIR'].to_numpy(dtype=float)
        rad = np.deg2rad(ang)
        u_orig = spd * np.sin(rad)
        v_orig = spd * np.cos(rad)
        base_work['current_speed'] = spd
        base_work['current_direction'] = ang
        base_work['current_u'] = u_orig
        base_work['current_v'] = v_orig

    work_df, median_dt = _insert_gap_breakers(
        base_work, float(qaqc_cfg.get('qaqc_max_gap_sec', 3600.0))
    )
    real_mask = ~work_df['_is_gap'].to_numpy(dtype=bool)
    raw_stream_snapshot = {col: work_df[col].to_numpy(dtype=float).copy() for col in stream_names}

    stage_kwargs: dict[str, Any] = {
        'has_coords': has_coords,
        'is_lake_wl': is_lake_wl,
        'is_usgs_currents': is_usgs_currents,
        'median_dt': median_dt,
    }

    n_rows = len(df)
    collected_vectors: list[np.ndarray] = []
    # Track unique-timestamp masks per test_name for summary counts, and
    # stream-qualified test labels per timestamp for optional audit CSV.
    test_fail_masks: dict[str, np.ndarray] = {}
    test_suspect_masks: dict[str, np.ndarray] = {}
    labeled_results: list[tuple[str, np.ndarray]] = []

    def _record_result(stream_id: str, test_name: str, real_arr: np.ndarray) -> None:
        collected_vectors.append(real_arr)
        label = f'{stream_id}:{test_name}' if variable == 'currents' else test_name
        labeled_results.append((label, real_arr))

        fail_m = np.isin(real_arr, (QartodFlags.FAIL, QartodFlags.MISSING))
        if fail_m.any():
            if test_name not in test_fail_masks:
                test_fail_masks[test_name] = np.zeros(n_rows, dtype=bool)
            test_fail_masks[test_name] |= fail_m

        sus_m = real_arr == QartodFlags.SUSPECT
        if sus_m.any():
            if test_name not in test_suspect_masks:
                test_suspect_masks[test_name] = np.zeros(n_rows, dtype=bool)
            test_suspect_masks[test_name] |= sus_m

    # Stage 1: Location, Gross Range, Climatology
    s1_cfg = _build_stage_config(Config, raw_yaml, stream_names, _STAGE1_TESTS, **stage_kwargs)
    s1_results = _run_stage(work_df, s1_cfg)
    already_failed = np.zeros(len(work_df), dtype=bool)
    for stream_id, test_name, arr in s1_results:
        fail_here = real_mask & np.isin(arr, (QartodFlags.FAIL, QartodFlags.MISSING))
        already_failed |= fail_here
        _record_result(stream_id, test_name, arr[real_mask])

    if already_failed.any():
        for col in stream_names:
            work_df.loc[already_failed, col] = np.nan

    # Stage 2a: Spike Test
    s2a_cfg = _build_stage_config(Config, raw_yaml, stream_names, _STAGE2A_TESTS, **stage_kwargs)
    s2a_results = _run_stage(work_df, s2a_cfg)
    spike_failed = np.zeros(len(work_df), dtype=bool)
    for stream_id, test_name, arr in s2a_results:
        arr = arr.copy()
        arr[already_failed] = QartodFlags.UNKNOWN
        fail_here = real_mask & (arr == QartodFlags.FAIL)
        spike_failed |= fail_here
        _record_result(stream_id, test_name, arr[real_mask])

    already_failed |= spike_failed
    if spike_failed.any():
        for col in stream_names:
            work_df.loc[spike_failed, col] = np.nan

    # Stage 2b: Rate of Change, Flat Line, Attenuated Signal
    s2b_cfg = _build_stage_config(Config, raw_yaml, stream_names, _STAGE2B_TESTS, **stage_kwargs)
    s2b_results = _run_stage(work_df, s2b_cfg)
    for stream_id, test_name, arr in s2b_results:
        arr = arr.copy()
        arr[already_failed] = QartodFlags.UNKNOWN

        if test_name == 'flat_line_test':
            if stream_id == 'salinity':
                fresh = np.abs(raw_stream_snapshot['salinity']) < _FRESHWATER_SALINITY_PSU
                arr[fresh & real_mask] = QartodFlags.GOOD
            elif stream_id == 'current_speed':
                slack = np.abs(raw_stream_snapshot['current_speed']) <= _SLACK_CURRENT_MPS
                arr[slack & real_mask] = QartodFlags.GOOD

        _record_result(stream_id, test_name, arr[real_mask])

    test_fail_counts = {k: int(m.sum()) for k, m in test_fail_masks.items()}
    test_suspect_counts = {k: int(m.sum()) for k, m in test_suspect_masks.items()}
    reject_suspect = bool(qaqc_cfg.get('qaqc_reject_suspect', False))
    failed_action = str(qaqc_cfg.get('qaqc_failed_action', 'drop'))
    n_sentinel = 0 if sentinel_dropped_df is None else len(sentinel_dropped_df)

    if not collected_vectors:
        if report_collector is not None:
            report_collector.record_station(
                variable=variable,
                station_id=station_id,
                source=source,
                sentinel_dropped=n_sentinel,
                total_evaluated=n_rows,
                n_good=n_rows,
                n_suspect=0,
                n_fail=0,
                n_rejected=0,
                reject_suspect=reject_suspect,
                failed_action=failed_action,
                config_file=str(yaml_path),
                audit_rows=(
                    _sentinel_audit_rows(
                        sentinel_dropped_df,
                        ofs=ofs,
                        variable=variable,
                        station_id=station_id,
                        source=source,
                        action=failed_action,
                    )
                    if report_collector.write_audit
                    else None
                ),
            )
        return df

    rollup = np.asarray(qartod.qartod_compare(collected_vectors), dtype=np.uint8)

    reject_flags: tuple[int, ...] = (
        (QartodFlags.FAIL, QartodFlags.MISSING, QartodFlags.SUSPECT)
        if reject_suspect
        else (QartodFlags.FAIL, QartodFlags.MISSING)
    )
    reject_mask = np.isin(rollup, reject_flags)
    n_good = int((rollup == QartodFlags.GOOD).sum())
    n_suspect = int((rollup == QartodFlags.SUSPECT).sum())
    n_fail = int(np.isin(rollup, (QartodFlags.FAIL, QartodFlags.MISSING)).sum())
    n_rejected = int(reject_mask.sum())

    if n_rejected > 0 or n_suspect > 0:
        breakdown = ', '.join(f'{k}={v}' for k, v in sorted(test_fail_counts.items())) or 'none'
        logger.info(
            'QARTOD ioos_qc [%s | station=%s | source=%s]: total=%d, rejected=%d, '
            'suspect=%d (fail_breakdown: %s)',
            variable,
            station_id,
            source,
            n_rows,
            n_rejected,
            n_suspect,
            breakdown,
        )

    if report_collector is not None:
        audit_rows: list[dict[str, Any]] | None = None
        if report_collector.write_audit:
            audit_rows = _sentinel_audit_rows(
                sentinel_dropped_df,
                ofs=ofs,
                variable=variable,
                station_id=station_id,
                source=source,
                action=failed_action,
            )
            rejected_indices = np.flatnonzero(reject_mask)
            dt_values = df['DateTime'].dt.strftime('%Y-%m-%d %H:%M:%S').to_numpy()
            obs_values = df['OBS'].to_numpy(dtype=float)
            dir_values = (
                df['DIR'].to_numpy(dtype=float)
                if variable == 'currents' and 'DIR' in df.columns
                else None
            )
            for idx in rejected_indices:
                failed_here = [
                    lbl for lbl, arr in labeled_results
                    if arr[idx] in (QartodFlags.FAIL, QartodFlags.MISSING)
                ]
                suspect_here = [
                    lbl for lbl, arr in labeled_results
                    if arr[idx] == QartodFlags.SUSPECT
                ]
                flag_int = int(rollup[idx])
                audit_rows.append({
                    'ofs': _csv_safe(ofs.lower()),
                    'variable': _csv_safe(variable),
                    'station_id': _csv_safe(str(station_id)),
                    'source': _csv_safe(str(source)),
                    'timestamp': str(dt_values[idx]),
                    'obs_value': float(obs_values[idx]) if np.isfinite(obs_values[idx]) else np.nan,
                    'dir_value': (
                        float(dir_values[idx])
                        if dir_values is not None and np.isfinite(dir_values[idx])
                        else np.nan
                    ),
                    'u_value': (
                        float(u_orig[idx])
                        if u_orig is not None and np.isfinite(u_orig[idx])
                        else np.nan
                    ),
                    'v_value': (
                        float(v_orig[idx])
                        if v_orig is not None and np.isfinite(v_orig[idx])
                        else np.nan
                    ),
                    'rollup_flag': flag_int,
                    'rollup_label': _FLAG_LABELS.get(flag_int, str(flag_int)),
                    'failed_tests': ';'.join(failed_here),
                    'suspect_tests': ';'.join(suspect_here),
                    'action': _csv_safe(failed_action),
                })

        report_collector.record_station(
            variable=variable,
            station_id=station_id,
            source=source,
            sentinel_dropped=n_sentinel,
            total_evaluated=n_rows,
            n_good=n_good,
            n_suspect=n_suspect,
            n_fail=n_fail,
            n_rejected=n_rejected,
            reject_suspect=reject_suspect,
            failed_action=failed_action,
            test_fail_counts=test_fail_counts,
            test_suspect_counts=test_suspect_counts,
            config_file=str(yaml_path),
            audit_rows=audit_rows,
        )

    if failed_action == 'nan':
        df.loc[reject_mask, 'OBS'] = np.nan
        if variable == 'currents':
            df.loc[reject_mask, 'DIR'] = np.nan
        if not df['OBS'].notna().any():
            return df.iloc[0:0].reset_index(drop=True)
        return df

    return df.loc[~reject_mask].reset_index(drop=True)
