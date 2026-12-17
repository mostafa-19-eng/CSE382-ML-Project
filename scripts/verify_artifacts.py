"""Verify one or all local task directories. Never fit models."""
import argparse
import sys
from demo.artifact_builders import manifest as meta
from demo.artifact_builders.checks import verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=meta.NAMES)
    args = parser.parse_args()
    failures = 0
    for task in [args.task] if args.task else meta.NAMES:
        try:
            verify(task, meta.ROOT / task)
        except Exception as exc:
            failures += 1
            print(f"FAIL {task}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
