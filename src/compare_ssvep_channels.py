"""Replay 7/8/9 Hz predictions on the same windows for each channel combination."""
import argparse
import csv
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from ssvep_frequency_probe import Decoder


def compare(path):
    meta = json.loads((path / 'metadata.json').read_text(encoding='utf-8'))
    channels = meta['eeg_channels']
    decoder = Decoder(meta['sampling_rate_hz'], (7, 8, 9), meta['mains_notch_hz'] or 0)
    with (path / 'samples.csv').open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    times = np.array([float(r['elapsed_s']) for r in rows])
    eeg = np.array([[float(r[f'eeg_ch{ch}_uv']) for r in rows] for ch in channels])
    ends = {t: i + 1 for i, t in enumerate(times)}
    windows = []
    with (path / 'windows.csv').open(newline='') as stream:
        for row in csv.DictReader(stream):
            target = int(row['stimulus_hz'])
            if target in decoder.frequencies:
                end = ends[float(row['end_s'])]
                if end < decoder.samples or times[end - decoder.samples] != float(row['start_s']):
                    raise ValueError(f'{path}: recorded analysis window does not match samples')
                windows.append((end, target))
    # Nonoverlapping idle windows provide a separate check for false commands.
    consecutive = 0
    for i, row in enumerate(rows):
        if i and not 0 < times[i] - times[i-1] <= 1.5 / decoder.fs:
            consecutive = 0
        consecutive = consecutive + 1 if row['label'] == 'rest' else 0
        if consecutive == decoder.samples:
            windows.append((i+1, None))
            consecutive = 0
    totals = {}
    for size in range(1, len(channels)+1):
        for subset in combinations(range(len(channels)), size):
            counts = Counter()
            for end, target in windows:
                result = decoder.analyze(eeg[list(subset), end-decoder.samples:end])
                if target is None:
                    counts['idle'] += 1
                    counts['idle_false'] += int(result.frequency is not None)
                else:
                    counts['windows'] += 1
                    counts['candidate_hit'] += int(result.candidate_frequency == target)
                    counts['hit'] += int(result.frequency == target)
                    counts['wrong'] += int(result.frequency not in (None, target))
            totals[tuple(channels[i] for i in subset)] = counts
    return totals


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sessions', type=Path, nargs='+')
    pooled = defaultdict(Counter)
    for path in parser.parse_args().sessions:
        for subset, counts in compare(path).items():
            pooled[subset].update(counts)
    for subset, counts in pooled.items():
        print(subset, dict(counts))
