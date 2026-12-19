"""Run independent daily trajectories, with results and logs kept per target."""
import argparse
import sys
import traceback
from pathlib import Path

from run import run
from session import METHODS


import json
import os

GROUPS = json.loads(os.environ.get("HGRI_PILOT_GROUPS", "[]"))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('group', type=int, choices=range(len(GROUPS)))
    parser.add_argument('--only', nargs='+')
    parser.add_argument('--output', type=Path, default=Path('results'))
    args = parser.parse_args()
    errors = []
    references = {}
    for scenario, date in GROUPS[args.group]:
        subject = scenario[:3]
        day = subject + '.' + date
        if args.only and day not in args.only:
            continue
        try:
            run(argparse.Namespace(subject=subject, scenario=scenario, day=day, seed=42, methods=METHODS,
                                   steps=3, lr=.003, b2_lr=.0001, skip_resume_test=True,
                                   output=args.output/day), references)
        except Exception:
            traceback.print_exc()
            errors.append(day)
    print('Failures', errors, flush=True)
    sys.exit(int(bool(errors)))
