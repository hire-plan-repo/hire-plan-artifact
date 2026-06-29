from __future__ import annotations

import argparse
import csv
from pathlib import Path

from src.models.gain_model import GainModel
from src.models.interaction_model import InteractionModel


def load_csv_rows(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--single-summary", required=True)
    parser.add_argument("--pair-summary", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    single_rows = load_csv_rows(args.single_summary)
    priors = {}
    for row in single_rows:
        workload_id = row["workload_id"]
        priors.setdefault(workload_id, {})
        priors[workload_id][row["action"]] = float(row["median_decode_tps"])
    gain_model = GainModel(priors=priors)
    gain_model.save(str(Path(args.out_dir) / "gain_model.pkl"))

    pair_rows = load_csv_rows(args.pair_summary)
    pair_synergy = {}
    single_map = {(row["workload_id"], row["action"]): float(row["median_decode_tps"]) for row in single_rows}
    for row in pair_rows:
        workload_id = row["workload_id"]
        a = row["action_a"]
        b = row["action_b"]
        pair = float(row["median_decode_tps"])
        single_a = single_map.get((workload_id, a), pair)
        single_b = single_map.get((workload_id, b), pair)
        synergy = pair - max(single_a, single_b)
        pair_synergy.setdefault(workload_id, {})
        pair_synergy[tuple(sorted((a, b)))] = synergy
    interaction = InteractionModel(pair_synergy=pair_synergy)
    interaction.save(str(Path(args.out_dir) / "interaction_model.pkl"))


if __name__ == "__main__":
    main()
