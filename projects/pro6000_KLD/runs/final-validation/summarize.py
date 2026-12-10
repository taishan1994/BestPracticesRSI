"""Validate and aggregate the five cache-controlled benchmark rounds."""
import argparse
import json
from pathlib import Path
import re
from statistics import geometric_mean, mean, stdev


CONTEXTS = (2048, 8192, 16384)
PARENTS = ('r184', 'r223', 'r223', 'r184', 'r184', 'r223', 'r223', 'r184', 'r184', 'r223')
SHAPE = re.compile(
    r'^shape ctx=(\d+): solution ([\d.]+) ms/tok \((\d+) tok/s\) '
    r'\| baseline ([\d.]+) ms/tok \| speedup ([\d.]+)x$', re.MULTILINE
)
SWEEP = re.compile(
    r'^\[(solution|baseline)\] L2 sweep bytes=(\d+) reported_l2_bytes=(\d+) '
    r'context=(\d+) trials=(\d+)$', re.MULTILINE
)


def read_run(directory, parent, round_number):
    log = (directory / 'benchmark.log').read_text(encoding='utf-8')
    runtime = dict(line.split('=', 1) for line in (directory / 'runtime.txt').read_text().splitlines())
    if runtime['parent'] != parent or int(runtime['round']) != round_number:
        raise ValueError(f'{directory}: unexpected parent or round')
    scores = re.findall(r'^peak_fraction: ([\d.]+)$', log, re.MULTILINE)
    if not log.rstrip().endswith('RESULT: OK') or len(scores) != 1:
        raise ValueError(f'{directory}: missing successful result')
    sweeps = {(name, int(context)): (int(size), int(l2), int(trials))
              for name, size, l2, context, trials in SWEEP.findall(log)}
    expected_sweeps = {(name, context) for name in ('solution', 'baseline') for context in CONTEXTS}
    if sweeps.keys() != expected_sweeps or len(set(sweeps.values())) != 1:
        raise ValueError(f'{directory}: cache control differs across shapes or implementations')
    size, l2, trials = next(iter(sweeps.values()))
    if l2 <= 0 or size < 4 * l2 or trials != 3:
        raise ValueError(f'{directory}: cache control does not meet the planned size or trial count')
    shapes = [dict(context=int(context), solution_ms=float(solution), solution_tok_s=int(rate),
                   baseline_ms=float(baseline), speedup=float(speedup))
              for context, solution, rate, baseline, speedup in SHAPE.findall(log)]
    if tuple(row['context'] for row in shapes) != CONTEXTS:
        raise ValueError(f'{directory}: unexpected measurement shapes')
    return dict(run=directory.name, parent=parent, round=round_number, score=float(scores[0]),
                cache_sweep_bytes=size, l2_bytes=l2, trials_per_shape=trials, shapes=shapes)


def aggregate(rows):
    scores = [row['score'] for row in rows]
    by_shape = []
    for index, context in enumerate(CONTEXTS):
        by_shape.append(dict(context=context, **{
            key: mean(row['shapes'][index][key] for row in rows)
            for key in ('solution_ms', 'baseline_ms', 'speedup')
        }))
    return dict(scores=scores, mean_speedup=mean(scores), min_speedup=min(scores),
                max_speedup=max(scores), sample_std_speedup=stdev(scores), mean_shapes=by_shape,
                mean_solution_tok_s=mean(geometric_mean(item['solution_tok_s'] for item in row['shapes'])
                                         for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_root', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = [read_run(args.run_root / f'r{239 + index}', parent, 1 + index // 2)
            for index, parent in enumerate(PARENTS)]
    candidates = {parent: aggregate([row for row in rows if row['parent'] == parent])
                  for parent in sorted(set(PARENTS))}
    args.output.write_text(json.dumps(dict(rounds=rows, candidates=candidates), indent=2) + '\n',
                           encoding='utf-8')


if __name__ == '__main__':
    main()
