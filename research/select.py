"""Select one LR from replicated validation result JSON files."""
import argparse
import json
from pathlib import Path

from .engine.protocol import select_validation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", nargs="+", type=Path)
    parser.add_argument("--mechanism", choices=("plrvo", "gaussian"), required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(path.read_text()) for path in args.results]
    rows = [row for row in rows if row.get("mechanism") == args.mechanism]
    selected = select_validation(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError("Selection path already exists")
    args.out.write_text(json.dumps(selected, indent=2, allow_nan=False) + "\n")
    print(json.dumps(selected, indent=2))


if __name__ == "__main__":
    main()
