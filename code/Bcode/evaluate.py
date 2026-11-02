"""Real-environment M2 evaluation: python -B -m Bcode.evaluate --lots 100."""

import argparse
import json
import time

from .expert import evaluate_expert, save_expert_report
from .integration import default_dependencies
from .vehicle import build_vehicle
from .common import observation_metadata


def main():
    # Parse the workload and seed so evaluation runs can be reproduced from the command line.
    parser = argparse.ArgumentParser(description='Expert parking evaluation in real generated lots')
    parser.add_argument('--lots', type=int, default=100)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output')
    args = parser.parse_args()
    dependencies = default_dependencies()
    start = time.perf_counter()
    # Aggregate expert outcomes by vehicle size and attach run metadata for the report.
    report = evaluate_expert(args.lots, build_lot=dependencies.build_lot, build_vehicle=build_vehicle,
                             deps=dependencies.expert, seed0=args.seed,
                             progress=lambda done, total: print(f'Expert evaluation {done}/{total}', flush=True))
    result = {'seed0': args.seed, 'n_lots': args.lots,
              'arrival_rule': 'full_body_stopped_no_heading',
              'observation': observation_metadata(),
              'elapsed_s': time.perf_counter() - start, 'by_size': report}
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    # Optionally save the printed report to a JSON file for later comparison.
    if args.output:
        save_expert_report(result, args.output)


if __name__ == '__main__':
    main()
