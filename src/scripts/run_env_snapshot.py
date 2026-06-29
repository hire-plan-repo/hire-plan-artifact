from __future__ import annotations

import argparse
from pathlib import Path

from src.common.env_snapshot import collect_env_snapshot
from src.common.io_utils import write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    write_json(Path(args.out) / "snapshot.json", collect_env_snapshot())


if __name__ == "__main__":
    main()

