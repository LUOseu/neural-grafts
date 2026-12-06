#!/usr/bin/env python3
"""Freeze disjoint, non-choice MATH L3–5 panels using the category Parquets."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
import random
import re

from formal_discovery import atomic_json, digest, read_json
from math_pilot_data import PROMPT, boxed_answer, problem_key

LEVELS = (3, 4, 5)
PANELS = {'support': 120, 'dev': 64, 'test': 256}
FORMAL_SEED = 260418


def counts_for_panel(n, subjects):
    """Assign the panel evenly by level and rotate remainder seats over subjects."""
    size, extra_levels = divmod(n, len(LEVELS))
    cursor, quotas = 0, {}
    for index, level in enumerate(LEVELS):
        row_size = size + (index < extra_levels)
        per_subject, extra = divmod(row_size, len(subjects))
        extend = {(cursor + i) % len(subjects) for i in range(extra)}
        for j, subject in enumerate(subjects):
            quotas[level, subject] = per_subject + (j in extend)
        cursor = (cursor + extra) % len(subjects)
    return quotas


def pick_panels(train, test, pilot, subjects, seed, sizes=PANELS):
    from math_pilot_data import has_embedded_choices

    rng = random.Random(seed)
    subjects = list(sorted(subjects))
    rng.shuffle(subjects)
    source = {'train': train, 'test': test}
    source_counts = {name: Counter(problem_key(row['problem']) for row in rows)
                     for name, rows in source.items()}
    overlap = set(source_counts['train']) & set(source_counts['test'])
    pilot_keys = {problem_key(row['problem']) for row in pilot}
    pools, exclusions, availability, choice_ids = {}, {}, {}, {}
    for partition, rows in source.items():
        pools[partition] = defaultdict(list)
        excludes = Counter()
        choice_ids[partition] = []
        for row in rows:
            if row['level'] not in LEVELS:
                excludes['other_or_unknown_level'] += 1
                continue
            key = problem_key(row['problem'])
            if key in overlap:
                excludes['cross_source_duplicate'] += 1
                continue
            if key in pilot_keys:
                excludes['prior_pilot'] += 1
                continue
            if source_counts[partition][key] > 1:
                excludes['same_source_duplicate'] += 1
                continue
            if has_embedded_choices(row['problem']):
                excludes['embedded_choices'] += 1
                choice_ids[partition].append(row['source_row_id'])
                continue
            answer = boxed_answer(row['solution'])
            if not answer:
                excludes['missing_reference_box'] += 1
                continue
            pools[partition][row['level'], row['subject']].append(row | {'ground_truth': answer})
        for pool in pools[partition].values():
            pool.sort(key=lambda row: row['source_row_id'])
            rng.shuffle(pool)
        exclusions[partition] = dict(excludes)
        availability[partition] = {f'{level}/{subject}': len(pools[partition][level, subject])
                                   for level in LEVELS for subject in sorted(subjects)}

    output, counts = {}, {}
    for panel, n in sizes.items():
        partition = 'test' if panel == 'test' else 'train'
        chosen = []
        for stratum, count in counts_for_panel(n, subjects).items():
            pool = pools[partition][stratum]
            if len(pool) < count:
                raise ValueError(f'{panel} stratum {stratum} requires {count}, only {len(pool)} available')
            for _ in range(count):
                row = pool.pop()
                chosen.append({name: row[name] for name in ('problem', 'subject', 'level', 'source_row_id', 'ground_truth')} |
                              {'messages': [{'role': 'user', 'content': row['problem'] + '\n\n' + PROMPT}]})
        rng.shuffle(chosen)
        output[panel] = chosen
        counts[panel] = {'levels': dict(Counter(row['level'] for row in chosen)),
                         'subjects': dict(Counter(row['subject'] for row in chosen)),
                         'asymptote_in_prompt': sum('[asy]' in row['problem'] for row in chosen),
                         'strata': {f'{level}/{subject}': quota for (level, subject), quota in
                                    counts_for_panel(n, subjects).items()}}
    keys = [problem_key(row['problem']) for rows in output.values() for row in rows]
    if len(keys) != len(set(keys)) or (set(keys) & pilot_keys):
        raise ValueError('Selected panels are not disjoint or include a prior pilot problem')
    return output, {
        'panel_counts': counts,
        'eligible_before_panel_draw': availability,
        'excluded_source_rows': exclusions,
        'excluded_embedded_choice_source_ids': choice_ids,
        'cross_source_duplicate_keys': len(overlap),
        'prior_pilot_questions': len(pilot_keys),
        'prior_pilot_embedded_choice_source_ids': [row.get('source_row_id') for row in pilot
                                                  if has_embedded_choices(row['problem'])],
    }


def freeze(dataset, pilot_manifest, output, seed):
    from pyarrow import parquet

    pilot = read_json(pilot_manifest)
    if len(pilot['dev']) != 64:
        raise ValueError('Expected the earlier frozen 64-question pilot manifest')
    input_sha = pilot['provenance']['source_sha256']
    expected_paths = tuple(sorted(input_sha))
    if len(expected_paths) != 14:
        raise ValueError('Expected seven MATH subject Parquets for both original partitions')
    source, subjects = {}, sorted({Path(path).parts[0] for path in expected_paths})
    for partition, expected in (('train', 7500), ('test', 5000)):
        rows = []
        for subject in subjects:
            source_name = f'{subject}/{partition}-00000-of-00001.parquet'
            path = dataset/source_name
            if digest(path) != input_sha[source_name]:
                raise ValueError(f'Source hash differs from the audited pilot archive: {source_name}')
            columns = parquet.read_table(path, columns=['problem', 'level', 'solution'])
            for position, row in enumerate(columns.to_pylist()):
                match = re.fullmatch(r'Level ([1-5])', row['level'])
                if not match and row['level'] != 'Level ?':
                    raise ValueError(f'Unknown MATH level {row["level"]!r}')
                rows.append(row | {'level': int(match[1]) if match else None, 'subject': subject,
                                   'source_row_id': f'{subject}/{partition}:{position}'})
        if len(rows) != expected:
            raise ValueError(f'MATH {partition} size {len(rows)} != {expected}')
        source[partition] = rows
    panels, stats = pick_panels(source['train'], source['test'], pilot['dev'], subjects, seed)
    data = panels | {'provenance': {
        'schema_version': 1,
        'dataset': 'Hendrycks MATH, audited official category train/test Parquets',
        'seed': seed,
        'source_sha256': input_sha,
        'source_counts': {name: len(rows) for name, rows in source.items()},
        'pilot_manifest_sha256': digest(pilot_manifest),
        'sampler_sha256': digest(__file__),
        'choice_filter_module_sha256': digest(Path(__file__).with_name('math_pilot_data.py')),
        'filter': 'L3–5, nonempty boxed reference, exclude embedded choices, deduplicate normalized exact question '
                  'keys within/across sources and from all prior pilot rows',
        'prompt_suffix': PROMPT,
        **stats,
    }}
    if output.is_file() and read_json(output) != data:
        raise ValueError(f'Refusing to replace an existing formal split at {output}')
    atomic_json(output, data)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--pilot', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=FORMAL_SEED)
    args = parser.parse_args()
    freeze(args.dataset, args.pilot, args.out, args.seed)
