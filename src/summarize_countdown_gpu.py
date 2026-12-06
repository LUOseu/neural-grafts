#!/usr/bin/env python3
"""Summarize live Countdown artifacts and integrate optional device telemetry."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import sys


def telemetry(path, timezone, start, end):
    areas = []
    last = None
    for line in path.read_text().splitlines():
        try:
            stamp, _, percent, mib = (field.strip() for field in line.split(','))
            wall = datetime.strptime(stamp + timezone, '%Y/%m/%d %H:%M:%S.%f%z').timestamp()
            util, memory = float(percent) / 100, float(mib)
        except ValueError:
            continue
        if last is not None:
            overlap = min(wall, end) - max(last, start)
            if 0 < overlap and wall - last <= 3:
                areas.append((util * overlap, overlap, memory))
        last = wall
    return {'device_busy_s_1hz_estimate': sum(a[0] for a in areas) if areas else None,
            'telemetry_covered_s': sum(a[1] for a in areas),
            'peak_sampled_vram_mib': max((a[2] for a in areas), default=None)}


def summarize(run):
    def load(name):
        return json.loads((run / f'{name}.json').read_text())

    nvml_path = run.with_suffix('.telemetry.csv')
    offset_path = run.with_suffix('.telemetry_timezone.txt')

    def measured(record, keys):
        result = {key: record[key] for key in keys}
        if nvml_path.exists() and offset_path.exists() and 'start_unix_s' in record:
            result.update(telemetry(nvml_path, offset_path.read_text().strip(),
                                    record['start_unix_s'], record['end_unix_s']))
        return result

    offline = load('offline')
    summary = {'manifest': load('manifest'),
               'startup_s': offline['startup_s'], 'warmup_s': offline['warmup_s'],
               'snapshot_s': offline['snapshot_s'], 'base_temperature': offline['base_temperature'],
               'base_calibration_s': offline['base_calibration_s'],
               'base_dev_by_temperature': {},
               'discovery': measured(offline['expert_discovery'], ['wall_s', 'allocated_one_gpu_s',
                                                                   'candidate_question_pairs', 'generated_tokens',
                                                                   'prompt_tokens'])}
    for temperature, record in offline['base_calibration'].items():
        summary['base_dev_by_temperature'][temperature] = measured(record, ['accuracy_pct', 'wall_s',
                                                                            'generated_tokens', 'prompt_tokens'])
    for arm in ('base_tt_mv', 'screened_experts'):
        record = load(arm)
        rows = record['decoded_rows']
        identity = record['vote_identity']
        assert sum(row['tokens'] for row in rows) == record['generated_tokens']
        assert sum(row['prompt_tokens'] for row in rows) == record['prompt_tokens']
        assert sum(row['calls'] for row in record['questions']) == len(rows)
        assert identity['checked'] and identity['flips'] == 0
        summary[arm] = measured(record, ['accuracy_pct', 'wall_s', 'allocated_one_gpu_s', 'generated_tokens',
                                         'prompt_tokens', 'mean_calls', 'latency_p50_s', 'latency_p95_s'])
        summary[arm].update({key: identity[key] for key in ('flips', 'skipped_calls_filled', 'audit_seconds',
                                                          'audit_generated_tokens')})
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    content = json.dumps(summarize(args.run), indent=2) + '\n'
    if args.out:
        args.out.write_text(content)
    else:
        sys.stdout.write(content)
