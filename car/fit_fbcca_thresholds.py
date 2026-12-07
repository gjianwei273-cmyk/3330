"""Fit the adaptive FBCCA background gate from a complete three-target session."""
import argparse
import json
from pathlib import Path

from car.compare_candidates import AdaptiveDecoder, fit, load, run


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.out.exists():
        parser.error('Choose a new output path')
    data = load(args.session)
    if data[0]['sampling_rate_hz'] != 200:
        parser.error('Expected a 200 Hz recording')
    _, training = run(data, AdaptiveDecoder(200), collect=True)
    thresholds, details = fit(training)
    if not thresholds:
        parser.error('No channel combinations could be calibrated')
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump({'kind': 'adaptive-fbcca-thresholds', 'adaptive_fit': details},
                  stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    main()
