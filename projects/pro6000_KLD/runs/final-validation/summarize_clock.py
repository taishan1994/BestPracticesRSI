"""Summarize process-local boost probes and match GPU samples to KLD trials."""
from bisect import bisect_left, bisect_right
from calendar import timegm
from collections import Counter
import csv
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median


def timestamp_ns(value):
    timestamp = datetime.strptime(value, '%Y/%m/%d %H:%M:%S.%f')
    return timegm(timestamp.timetuple()) * 10**9 + timestamp.microsecond * 1000


def read_rows(path):
    with path.open(encoding='utf-8', newline='') as handle:
        reader = csv.reader(handle, skipinitialspace=True)
        next(reader)
        return [row for row in reader if row]


def frequencies(values):
    if not values:
        return {'samples': 0}
    return dict(samples=len(values), min_mhz=min(values), median_mhz=median(values),
                max_mhz=max(values), counts=dict(sorted(Counter(values).items())))


def main():
    root = Path(__file__).resolve().parent
    probe = {}
    for name in ('default', '0', '1'):
        values = []
        for path in sorted((root / 'process-boost.atUf4y').glob(f'*-{name}/telemetry.csv')):
            values.extend(int(row[3]) for row in read_rows(path) if int(row[2]) >= 20)
        probe[name] = frequencies(values)

    samples = [(timestamp_ns(row[0]), int(row[1]))
               for row in read_rows(root.parent / 'r250/clock-samples.csv') if row[1].isdigit()]
    times = [time for time, _ in samples]
    log = (root.parent / 'r250/benchmark.log').read_text(encoding='utf-8')
    windows = re.findall(r'^\[(solution|baseline)\] KLD_INTERVAL \1 (\d+) (\d+) (\d+) ([\d.]+)$',
                         log, re.MULTILINE)
    if len(windows) != 18 or not log.rstrip().endswith('RESULT: OK'):
        raise ValueError('Expected all 18 timing windows and a successful benchmark')
    by_side = {}
    for side in ('solution', 'baseline'):
        values = []
        trials = []
        for _, context, start, end, elapsed in (window for window in windows if window[0] == side):
            left, right = bisect_left(times, int(start)), bisect_right(times, int(end))
            observed = [clock for _, clock in samples[left:right]]
            trials.append(dict(context=int(context), elapsed_ms=float(elapsed) * 1000,
                               **frequencies(observed)))
            values.extend(observed)
        by_side[side] = dict(total=frequencies(values), trials=trials)

    summary = dict(probe=probe, sample_period_median_ms=median(
        (right-left) / 10**6 for left, right in zip(times, times[1:])), replay=by_side)
    (root / 'process-clock-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
