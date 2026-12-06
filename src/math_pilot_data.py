#!/usr/bin/env python3
"""Freeze a stratified MATH development panel and judge closed boxed answers."""

from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from fractions import Fraction
import importlib.util
from functools import lru_cache
from pathlib import Path
import random
import re
import signal
import unicodedata

from formal_discovery import atomic_json, digest

PROMPT = r"Solve the problem step by step. Put only your final answer in \boxed{...}."
LEVELS = {3: 22, 4: 21, 5: 21}
SEED = 260417
ATOM = re.compile(r"[0-9]+|[a-zA-Z]+|[.()+\-*/]")
THOUSANDS = re.compile(r"[+-]?[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]*)?")
SCALAR = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)")
BOX = re.compile(r"\\(?:boxed|fbox)\s*\{")
IGNORABLE_LATEX = re.compile(r"(?<!\\)\\(?:(?:left|right)(?![a-zA-Z])|[,!;: ])")
DEGREE_SUFFIX = re.compile(r"(?:\^\{?\s*\\circ\s*\}?|°)\s*$")
PERCENT_SUFFIX = re.compile(r"(?:\\?%|\s+percent)\s*$", re.I)
MATRIX = re.compile(r"\\begin\{([pb]?matrix)\}(.*)\\end\{\1\}", re.S)
LISTED_CHOICES = re.compile(r"(?m)(?:^|\\qquad|\\quad|\$)\s*\(?([A-E])(?:\)|[.:])")
PARENTHESIZED_CHOICES = re.compile(r"\(([A-E])\)")
LIST_WRAPPERS = re.compile(r"\\(?:textbf|mathbf|text|mathrm|bf)\{\s*\(([A-E])\)\s*\}")

HERE = Path(__file__).resolve().parent
LEGACY = (HERE.parents[1] / 'handoff_pkg/thrift-anchor-handoff/third_party/NeuralThickets'
          / 'utils/reward_score/math.py')
REMOTE_LEGACY = HERE / 'math_pilot_legacy_judge.py'


def strip_presentational(text):
    text = unicodedata.normalize('NFC', text).strip()
    text = IGNORABLE_LATEX.sub('', text)
    return text.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac').replace('−', '-')


def braced(text, start):
    if start >= len(text) or text[start] != '{':
        raise ValueError('Expected a braced TeX expression')
    depth = 1
    for index in range(start + 1, len(text)):
        if text[index] not in '{}' or text[index - 1] == '\\':
            continue
        depth += 1 if text[index] == '{' else -1
        if depth == 0:
            return text[start + 1:index], index + 1
    raise ValueError('Unclosed TeX brace')


def boxed_answer(text):
    for match in reversed(list(BOX.finditer(text))):
        try:
            answer, _ = braced(text, match.end() - 1)
        except ValueError:
            continue
        if answer.strip():
            return answer.strip()
    return ''


def top_level_parts(text):
    parts, start, depth = [], 0, 0
    for i, char in enumerate(text):
        if char in '({[':
            depth += 1
        elif char in ')}]':
            depth -= 1
        elif char == ',' and depth == 0:
            parts.append(text[start:i])
            start = i + 1
    return parts + [text[start:]]


def tex_arg(text, start):
    if start >= len(text):
        raise ValueError('Missing TeX command argument')
    if text[start] == '{':
        return braced(text, start)
    if text[start].isalnum():
        return text[start], start + 1
    raise ValueError('Unsupported unbraced TeX argument')


def arithmetic_text(text):
    output, i = [], 0
    while i < len(text):
        if text.startswith(r'\frac', i):
            left, j = tex_arg(text, i + 5)
            right, i = tex_arg(text, j)
            output.append(f'(({arithmetic_text(left)})/({arithmetic_text(right)}))')
        elif text.startswith(r'\sqrt', i):
            value, i = tex_arg(text, i + 5)
            output.append(f'sqrt({arithmetic_text(value)})')
        else:
            output.append(text[i])
            i += 1
    result = ''.join(output)
    result = (result.replace(r'\pi', 'pi').replace(r'\cdot', '*').replace(r'\times', '*')
              .replace('{', '(').replace('}', ')'))
    if re.search(r'[^0-9A-Za-z().+*/^\-]', result):
        raise ValueError('Unsupported symbolic grammar')
    # Multiplication of simple implicit factors. The supported names are
    # interpreted only by the safe, direct AST evaluator below.
    result = re.sub(r'(\d|\))(?=[a-zA-Z])', r'\1*', result)
    result = re.sub(r'(\d|\))(?=\()', r'\1*', result)
    return result.replace('^', '**')


@lru_cache(maxsize=1)
def symbolic_module():
    # Keep exact Decimal/rational support available without SymPy in local audit
    # environments. The GPU writer requires and hashes the symbolic runtime.
    import sympy
    return sympy


def arithmetic_value(node, source):
    if isinstance(node, ast.Constant) and type(node.value) in (float, int):
        literal = ast.get_source_segment(source, node)
        if not literal or len(literal) > 30 or not SCALAR.fullmatch(literal):
            raise ValueError('Unsupported arithmetic literal')
        return Fraction(literal)
    if isinstance(node, ast.Name):
        if node.id == 'pi':
            return symbolic_module().pi
        if len(node.id) == 1 and node.id.isalpha():
            return symbolic_module().Symbol(node.id, real=True)
        raise ValueError('Unsupported symbol')
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id != 'sqrt' or len(node.args) != 1 or node.keywords:
            raise ValueError('Unsupported function')
        value = arithmetic_value(node.args[0], source)
        if getattr(value, 'free_symbols', None):
            raise ValueError('Variable radicands have domain constraints')
        return symbolic_module().sqrt(value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        child = arithmetic_value(node.operand, source)
        return -child if isinstance(node.op, ast.USub) else child
    if isinstance(node, ast.BinOp):
        left, right = (arithmetic_value(n, source) for n in (node.left, node.right))
        if isinstance(node.op, ast.Div) and getattr(right, 'free_symbols', None):
            raise ValueError('A variable denominator has domain constraints')
        if isinstance(node.op, ast.Pow):
            # Prevent huge/nested integer expansions. Cases involving
            # symbolic exponents are deliberately left to lexical fallback.
            if (not isinstance(right, Fraction) or not -8 <= right <= 8
                    or right.denominator > 8):
                raise ValueError('Out-of-budget power')
            if getattr(left, 'free_symbols', None) and (right < 0 or right.denominator != 1):
                raise ValueError('A reciprocal or root has domain constraints')
            if right.denominator == 1:
                if isinstance(left, Fraction) and max(left.numerator.bit_length(), left.denominator.bit_length()) > 512:
                    raise ValueError('Out-of-budget power base')
                return left ** int(right)
            return symbolic_module().Pow(left, right)
        operators = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b,
                     ast.Mult: lambda a, b: a * b, ast.Div: lambda a, b: a / b}
        operation = operators.get(type(node.op))
        if operation is not None:
            return operation(left, right)
    raise ValueError('Unsupported arithmetic expression')


def deadline(signum, frame):
    raise TimeoutError('Symbolic answer exceeded its CPU wall budget')


def symbolic_key(text):
    if THOUSANDS.fullmatch(text):
        text = text.replace(',', '')
    if SCALAR.fullmatch(text) and len(text) <= 100:
        return f'value:{Fraction(text)}'
    if len(text) > 160 or signal.getitimer(signal.ITIMER_REAL)[0]:
        raise ValueError('Use the conservative string key for large or nested work')
    source = arithmetic_text(text)
    if len(source) > 320 or len(ATOM.findall(source)) > 60:
        raise ValueError('Out-of-budget expression')
    node = ast.parse(source, mode='eval').body
    if sum(1 for _ in ast.walk(node)) > 70:
        raise ValueError('Out-of-budget expression tree')
    # Import lazily before the per-expression deadline. Otherwise the first
    # symbolic answer can time out during a cold import and group differently.
    try:
        symbolic_module()
    except ImportError:
        pass
    preceding = signal.signal(signal.SIGALRM, deadline)
    try:
        signal.setitimer(signal.ITIMER_REAL, .25)
        value = arithmetic_value(node, source)
        if isinstance(value, Fraction):
            return f'value:{value}'
        math = symbolic_module()
        value = math.cancel(math.expand(value))
        if value.is_finite is False:
            raise ValueError('Nonfinite answer')
        if value.is_Rational:
            return f'value:{value}'
        return f'symbolic:{math.srepr(value)}'
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, preceding)


def matrix_key(text):
    contents = MATRIX.fullmatch(text)
    if not contents:
        return None
    rows = [row.split('&') for row in re.split(r'\\\\(?:\[[^\]]*\])?', contents[2])]
    if len(rows) * max(map(len, rows)) > 32 or any(len(row) != len(rows[0]) for row in rows):
        return None
    if any(not cell for row in rows for cell in row):
        return None
    cells = [tuple(canonical_answer(cell) for cell in row) for row in rows]
    key = tuple(tuple(value for value, _ in row) for row in cells)
    return key, structured_kind(kind for row in cells for _, kind in row)


def interval_union_key(text):
    intervals = text.split(r'\cup')
    if len(intervals) > 8 or len(intervals) < 2:
        return None
    result, kinds = set(), []
    for interval in intervals:
        if not interval or interval[0] not in '([' or interval[-1] not in ')]':
            return None
        bounds = top_level_parts(interval[1:-1])
        if len(bounds) != 2 or not all(bounds):
            return None
        canonical = [((bound.removeprefix('+'), 'value') if bound in {r'-\infty', r'\infty', r'+\infty'}
                      else canonical_answer(bound)) for bound in bounds]
        kinds.extend(kind for _, kind in canonical)
        result.add((interval[0], *(value for value, _ in canonical), interval[-1]))
    return tuple(sorted(result)), structured_kind(kinds)


def structured_kind(parts):
    return 'structured' if all(p in {'value', 'symbolic', 'structured'} for p in parts) else 'lexical_fallback'


def inferred_unit(problem):
    # Grouping is part of answer selection, so unit inference reads the public question.
    request = re.split(r'[!?]\s+|\.\s+(?=[A-Z])', problem.strip())[-1]
    if re.search(r'\b(?:in percent|(?:by )?what percent|what percentage|percent error)\b', request, re.I):
        return 'percentage'
    if re.search(r'\b(?:in degrees|degree measure)\b', request, re.I):
        return 'degrees'
    # An angle denoted by a geometric name in the request is interpreted in degrees
    # unless the prompt specifies radians. Unitless angle expressions stay distinct.
    if not re.search(r'\bradians?\b', problem, re.I) and re.search(
            r'\b(?:find|what is)\s+(?:the measure of\s+)?\$?\s*\\angle\b', request, re.I):
        return 'degrees'
    return None


def has_embedded_choices(problem):
    wrapped = LIST_WRAPPERS.findall(problem)
    listed = LISTED_CHOICES.findall(problem)
    plain = PARENTHESIZED_CHOICES.findall(problem)
    return any(set('ABCD') <= set(labels) for labels in (wrapped, listed, plain))


def canonical_answer(answer):
    """Return a symmetric key and parser category without consulting references."""
    text = re.sub(r'\s+', '', strip_presentational(answer))
    if not text:
        return '', 'abstention'
    if len(text) <= 240:
        matrix = matrix_key(text)
        if matrix:
            return f'matrix:{matrix[0]!r}', matrix[1]
        intervals = interval_union_key(text)
        if intervals:
            return f'interval_union:{intervals[0]!r}', intervals[1]
        if r'\cup' in text:
            return 'lexical:' + text, 'lexical_fallback'
    if len(text) <= 240 and text[:1] in '([' and text[-1:] in ')]':
        inner = top_level_parts(text[1:-1])
        if len(inner) > 1 and all(inner):
            members, kinds = zip(*(canonical_answer(p) for p in inner))
            return f'sequence:{text[0]}{list(members)!r}{text[-1]}', structured_kind(kinds)
    if len(text) <= 240 and text.startswith(r'\{') and text.endswith(r'\}'):
        parsed = [canonical_answer(p) for p in top_level_parts(text[2:-2]) if p]
        members = sorted({value for value, _ in parsed})
        return f'set:{members!r}', structured_kind(kind for _, kind in parsed)
    try:
        key = symbolic_key(text)
        return key, key.split(':', 1)[0]
    except (ArithmeticError, ImportError, RuntimeError, SyntaxError, TimeoutError, ValueError, TypeError):
        return 'lexical:' + text, 'lexical_fallback'


def canonical_groups(answers):
    return [_answer_key(answer)[0] for answer in answers]


@lru_cache(maxsize=1)
def legacy_scorer():
    path = LEGACY if LEGACY.is_file() else REMOTE_LEGACY
    spec = importlib.util.spec_from_file_location('frozen_math_judge', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@lru_cache(maxsize=8192)
def _answer_key(answer):
    return canonical_answer(answer)


def normalized_grade(answer, item):
    gold = item['ground_truth']
    unit = inferred_unit(item.get('problem', ''))
    suffix = {'degrees': DEGREE_SUFFIX, 'percentage': PERCENT_SUFFIX}.get(unit)
    value, target = (suffix.sub('', x).strip() if suffix else x for x in (answer, gold))
    key, kind = _answer_key(value)
    target_key, target_kind = _answer_key(target)
    return {'normalized_answer': answer, 'normalized_correct': bool(key and key == target_key),
            'normalized_key': key, 'normalized_kind': kind, 'gold_kind': target_kind}


def grade(text, item):
    judge = legacy_scorer()
    gold = item['ground_truth']
    strict = judge.extract_solution(text, method='strict') or ''
    return {'strict_answer': strict, 'strict_correct': bool(strict and judge.compute_score(text, gold, method='strict'))} | (
        normalized_grade(boxed_answer(text), item))


def problem_key(text):
    return ''.join(unicodedata.normalize('NFKC', text).split())


def pick_questions(train, test, subjects, seed):
    forbidden = {problem_key(row['problem']) for row in test}
    pools = defaultdict(list)
    for row in train:
        if row['level'] in LEVELS and problem_key(row['problem']) not in forbidden:
            gold = boxed_answer(row['solution'])
            if gold:
                pools[row['level'], row['subject']].append(row | {'ground_truth': gold})
    rng = random.Random(seed)
    chosen, seen = [], set()
    for level, quota in LEVELS.items():
        order = list(subjects)
        rng.shuffle(order)
        for subject in order:
            rng.shuffle(pools[level, subject])
        for i in range(quota):
            subject = order[i % len(order)]
            pool = pools[level, subject]
            while pool and problem_key(pool[-1]['problem']) in seen:
                pool.pop()
            if not pool:
                raise ValueError(f'Insufficient deduplicated Level {level}/{subject} candidates')
            row = pool.pop()
            seen.add(problem_key(row['problem']))
            chosen.append({name: row[name] for name in ('problem', 'level', 'subject', 'source_row_id', 'ground_truth')} |
                          {'messages': [{'role': 'user', 'content': row['problem'] + '\n\n' + PROMPT}]})
    rng.shuffle(chosen)
    return chosen


def freeze(dataset, output, seed):
    from pyarrow import parquet

    data, files = {}, {}
    subjects = sorted(path.name for path in dataset.iterdir()
                      if (path / 'train-00000-of-00001.parquet').is_file()
                      and (path / 'test-00000-of-00001.parquet').is_file())
    if len(subjects) != 7:
        raise ValueError(f'Expected the category-split MATH archive, found {subjects}')
    for partition, expected in (('train', 7500), ('test', 5000)):
        rows = []
        for subject in subjects:
            path = dataset / subject / f'{partition}-00000-of-00001.parquet'
            files[str(path.relative_to(dataset))] = digest(path)
            for i, row in enumerate(parquet.read_table(path, columns=['problem','level','solution']).to_pylist()):
                match = re.fullmatch(r'Level ([1-5])', row['level'])
                if not match and row['level'] != 'Level ?':
                    raise ValueError(f'Unknown MATH level {row["level"]!r}')
                rows.append(row | {'level': int(match[1]) if match else None, 'subject': subject,
                                   'source_row_id': f'{subject}/{partition}:{i}'})
        if len(rows) != expected:
            raise ValueError(f'MATH {partition} size {len(rows)} != {expected}')
        data[partition] = rows
    dev = pick_questions(data['train'], data['test'], subjects, seed)
    atomic_json(output, {'dev': dev, 'provenance': {'dataset': 'Hendrycks MATH, full category train Parquets',
        'seed': seed, 'source_counts': {p: len(rows) for p, rows in data.items()}, 'source_sha256': files,
        'unknown_level_counts': {p: sum(row['level'] is None for row in rows) for p, rows in data.items()},
        'levels': dict(Counter(row['level'] for row in dev)), 'subjects': dict(Counter(row['subject'] for row in dev)),
        'prompt_suffix': PROMPT, 'filter': 'Nonempty reference box; drop exact NFKC/no-whitespace overlap with official test'}})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=SEED)
    args = parser.parse_args()
    freeze(args.dataset, args.out, args.seed)
