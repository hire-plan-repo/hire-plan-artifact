from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path("/path/to/transferable_llm_seq_opt")


WORKLOADS = [
    "configs/vision_workloads/jetson_resnet50_cls_bs1_risky.json",
    "configs/vision_workloads/jetson_resnet101_cls_bs1_risky.json",
    "configs/vision_workloads/jetson_mobilenetv2_cls_bs1_risky.json",
    "configs/vision_workloads/jetson_deit_tiny_cls_bs1_risky.json",
    "configs/vision_workloads/jetson_mobilevit_small_cls_bs1_risky.json",
    "configs/vision_workloads/jetson_yolov3_det_bs1_risky.json",
    "configs/vision_workloads/jetson_fcn_resnet101_seg_bs1_risky.json",
    "configs/vision_workloads/jetson_lraspp_mobilenet_seg_bs1_risky.json",
    "configs/vision_workloads/jetson_segformer_b0_seg_bs1_risky.json",
]


def main() -> None:
    results = []
    for rel in WORKLOADS:
        workload_path = ROOT / rel
        try:
            workload = json.loads(workload_path.read_text(encoding="utf-8"))
            outdir = ROOT / "outputs" / "smoke_verify" / workload["workload_id"]
            cmd = [
                sys.executable,
                "-m",
                "src.bench_vision.jetson_single_model_benchmark",
                "--workload",
                str(workload_path),
                "--action-catalog",
                str(ROOT / "configs/vision_actions/jetson_action_catalog_risky.json"),
                "--hardware-profile",
                str(ROOT / "configs/hardware/hardware_profiles.jsonl"),
                "--output-dir",
                str(outdir),
                "--budget",
                "1",
                "--pair-repeat",
                "1",
                "--direct-planner-mode",
                "mock_direct",
                "--augmented-planner-mode",
                "mock_augmented",
                "--llm-model",
                "gpt-5",
            ]
            proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=1800)
            results.append(
                {
                    "workload_id": workload["workload_id"],
                    "returncode": proc.returncode,
                    "ok": proc.returncode == 0,
                    "stdout_tail": proc.stdout[-500:],
                    "stderr_tail": proc.stderr[-500:],
                }
            )
        except Exception as exc:  # noqa: BLE001
            results.append(
                {
                    "workload_id": rel,
                    "returncode": -1,
                    "ok": False,
                    "stderr_tail": f"{exc.__class__.__name__}: {exc}",
                }
            )
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
