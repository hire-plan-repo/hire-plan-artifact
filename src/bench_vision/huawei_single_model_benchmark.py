from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from src.bench_vision import rk3588_single_model_benchmark as rk3588

ActionSpec = rk3588.ActionSpec
ExecutionState = rk3588.ExecutionState
LLMPlanner = rk3588.LLMPlanner
append_jsonl = rk3588.append_jsonl
build_input_feed = rk3588.build_input_feed
clip_sequence_to_budget = rk3588.clip_sequence_to_budget
collect_images = rk3588.collect_images
evaluate_sequence = rk3588.evaluate_sequence
evaluate_sequence_cached = rk3588.evaluate_sequence_cached
finalize_sequence_for_workload = rk3588.finalize_sequence_for_workload
is_detection_task = rk3588.is_detection_task
legal_actions_for_workload = rk3588.legal_actions_for_workload
legal_sequence = rk3588.legal_sequence
load_action_specs = rk3588.load_action_specs
load_json = rk3588.load_json
primary_metric_name = rk3588.primary_metric_name
summarize_rows = rk3588.summarize_rows
write_csv = rk3588.write_csv
write_json = rk3588.write_json
ORIGINAL_START_RESOURCE_MONITOR = rk3588.start_resource_monitor
ORIGINAL_PARSE_RESOURCE_MONITOR = rk3588.parse_resource_monitor


def has_module(module_name: str) -> bool:
    try:
        return importlib.util.find_spec(module_name) is not None
    except ModuleNotFoundError:
        return False


def detect_ascend_root() -> Path | None:
    candidates = [
        os.environ.get("ASCEND_TOOLKIT_HOME", "").strip(),
        os.environ.get("ASCEND_HOME_PATH", "").strip(),
        "/usr/local/Ascend/ascend-toolkit/latest",
        "/usr/local/Ascend/ascend-toolkit/7.0.RC1",
        "/usr/local/Ascend/cann",
        "/usr/local/Ascend/cann-9.0.0",
    ]
    for raw in candidates:
        if not raw:
            continue
        path = Path(raw)
        if path.exists():
            return path.resolve()
    return None


def detect_platform_dir(ascend_root: Path) -> Path | None:
    for name in ("aarch64-linux", "arm64-linux", "x86_64-linux"):
        candidate = ascend_root / name
        if candidate.exists():
            return candidate.resolve()
    return None


def build_ascend_runtime_env() -> dict[str, str]:
    env = os.environ.copy()
    ascend_root = detect_ascend_root()
    if ascend_root is None:
        return env

    platform_dir = detect_platform_dir(ascend_root)
    toolkit_root = ascend_root
    toolkit_parent = ascend_root.parent
    path_entries = [str((ascend_root / "bin").resolve())]
    lib_entries = [
        str((ascend_root / "lib64").resolve()),
        str((ascend_root / "lib64" / "plugin" / "opskernel").resolve()),
        str((ascend_root / "lib64" / "plugin" / "nnengine").resolve()),
        str((ascend_root / "runtime" / "lib64").resolve()),
        str((ascend_root / "compiler" / "lib64").resolve()),
        str((ascend_root / "opp" / "built-in" / "op_impl" / "ai_core" / "tbe" / "op_tiling").resolve()),
        "/var/davinci/driver/lib64",
        "/var/davinci/driver/lib64/common",
        "/var/davinci/driver/lib64/driver",
    ]
    python_entries = [
        str((ascend_root / "python" / "site-packages").resolve()),
        str((ascend_root / "compiler" / "python" / "site-packages").resolve()),
        str((ascend_root / "opp" / "built-in" / "op_impl" / "ai_core" / "tbe").resolve()),
    ]
    if platform_dir is not None:
        path_entries.insert(0, str((platform_dir / "bin").resolve()))
        lib_entries.extend(
            [
                str((platform_dir / "lib64").resolve()),
                str((platform_dir / "devlib").resolve()),
                str((platform_dir / "devlib" / "x86_64").resolve()),
                str((platform_dir / "devlib" / "aarch64").resolve()),
            ]
        )

    def join_env(new_entries: list[str], current: str) -> str:
        merged = [entry for entry in new_entries if Path(entry).exists()]
        if current:
            merged.append(current)
        return ":".join(merged)

    env["PATH"] = join_env(path_entries, env.get("PATH", ""))
    env["LD_LIBRARY_PATH"] = join_env(lib_entries, env.get("LD_LIBRARY_PATH", ""))
    env["PYTHONPATH"] = join_env(python_entries, env.get("PYTHONPATH", ""))
    env["ASCEND_TOOLKIT_HOME"] = str(toolkit_root)
    env["ASCEND_HOME_PATH"] = str(toolkit_root)
    env["ASCEND_AICPU_PATH"] = str(toolkit_root)
    env["ASCEND_OPP_PATH"] = str((toolkit_root / "opp").resolve())
    env["TOOLCHAIN_HOME"] = str((toolkit_parent / "toolkit").resolve()) if (toolkit_parent / "toolkit").exists() else str((toolkit_root / "toolkit").resolve())
    return env


class AscendOMSession:
    def __init__(self, workload: dict):
        self.workload = workload
        self.model_path = str(workload["model_path"])
        self.device_id = int(workload.get("device_id", os.environ.get("ASCEND_DEVICE_ID", "0")))
        self.runtime_backend = str(workload.get("huawei_runtime_backend") or workload.get("runtime_backend", "ascend_acl")).lower()
        self.session = None
        self.driver = ""

        if has_module("aclruntime"):
            self.driver = "aclruntime"
            module = importlib.import_module("aclruntime")
            ctor_errors = []
            for ctor in (
                lambda: module.InferenceSession(self.model_path, self.device_id),
                lambda: module.InferenceSession(self.model_path),
                lambda: module.InferenceSession(model_path=self.model_path, device_id=self.device_id),
            ):
                try:
                    self.session = ctor()
                    break
                except Exception as exc:
                    ctor_errors.append(str(exc))
            if self.session is None:
                raise RuntimeError(
                    "failed to initialize aclruntime InferenceSession; tried common constructor variants: "
                    + " | ".join(ctor_errors[:3])
                )
            return

        if has_module("ais_bench.infer.interface"):
            self.driver = "ais_bench"
            module = importlib.import_module("ais_bench.infer.interface")
            self.session = module.InferSession(self.device_id, self.model_path)
            return

        raise RuntimeError(
            "missing Huawei Ascend runtime dependency for .om inference; install `aclruntime` or `ais_bench` on the board"
        )

    def run(self, output_names: list[str], data):
        del output_names
        ordered_inputs = self._ordered_inputs(data)

        if self.driver == "ais_bench":
            if hasattr(self.session, "infer"):
                return self.session.infer(ordered_inputs)
            raise RuntimeError("ais_bench InferSession missing `infer` method")

        if hasattr(self.session, "run"):
            for candidate in (
                lambda: self.session.run(ordered_inputs),
                lambda: self.session.run(None, ordered_inputs),
                lambda: self.session.run([], ordered_inputs),
            ):
                try:
                    return candidate()
                except TypeError:
                    continue
        if hasattr(self.session, "infer"):
            return self.session.infer(ordered_inputs)
        if callable(self.session):
            return self.session(ordered_inputs)
        raise RuntimeError(f"unsupported aclruntime session interface for model={self.model_path}")

    def _ordered_inputs(self, data):
        if isinstance(data, (list, tuple)):
            return list(data)
        if not isinstance(data, dict):
            raise RuntimeError(f"Ascend OM session expects dict/list/tuple inputs, got {type(data).__name__}")

        input_names: list[str] = []
        primary_input = self.workload.get("input_name")
        if primary_input:
            input_names.append(primary_input)
        for aux in self.workload.get("aux_inputs", []):
            aux_name = aux.get("name")
            if aux_name:
                input_names.append(aux_name)
        if not input_names:
            input_names = list(data.keys())
        missing = [name for name in input_names if name not in data]
        if missing:
            raise RuntimeError(f"Ascend OM input feed missing required inputs: missing={missing} available={list(data.keys())}")
        return [data[name] for name in input_names]

    def release(self) -> None:
        if self.session is None:
            return
        for method_name in ("free_resource", "release", "destroy"):
            method = getattr(self.session, method_name, None)
            if callable(method):
                try:
                    method()
                except Exception:
                    pass
                return


class MsameOMSession:
    def __init__(self, workload: dict):
        self.workload = workload
        self.model_path = str(workload["model_path"])
        self.device_id = int(workload.get("device_id", os.environ.get("ASCEND_DEVICE_ID", "0")))
        self.output_names = workload["output_name"] if isinstance(workload["output_name"], list) else [workload["output_name"]]
        base_tmp = Path(os.environ.get("HUAWEI_MSAME_TMPDIR", str(Path.home() / ".cache" / "huawei_msame")))
        base_tmp.mkdir(parents=True, exist_ok=True)
        self.tmp_root = Path(tempfile.mkdtemp(prefix="run_", dir=str(base_tmp)))
        self.runtime_env = build_ascend_runtime_env()

    def run(self, output_names: list[str], data):
        if not isinstance(data, dict):
            raise RuntimeError(f"msame OM session expects dict inputs, got {type(data).__name__}")
        requested_names = output_names or self.output_names
        input_paths = self._write_inputs(data)
        output_dir = self.tmp_root / f"run_{int(time.time() * 1000)}"
        output_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            "msame",
            "--model",
            self.model_path,
            "--input",
            ",".join(str(path) for path in input_paths),
            "--output",
            str(output_dir),
            "--outfmt",
            "BIN",
            "--loop",
            "1",
            "--device",
            str(self.device_id),
        ]
        proc = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=self.runtime_env,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                "msame failed "
                f"returncode={proc.returncode} "
                f"stdout={proc.stdout.strip()[:2000]!r} "
                f"stderr={proc.stderr.strip()[:2000]!r}"
            )
        outputs = self._read_outputs(output_dir, requested_names)
        return outputs

    def _ordered_input_names(self, data: dict) -> list[str]:
        input_names: list[str] = []
        primary_input = self.workload.get("input_name")
        if primary_input:
            input_names.append(primary_input)
        for aux in self.workload.get("aux_inputs", []):
            aux_name = aux.get("name")
            if aux_name:
                input_names.append(aux_name)
        if not input_names:
            input_names = list(data.keys())
        missing = [name for name in input_names if name not in data]
        if missing:
            raise RuntimeError(f"msame input feed missing required inputs: missing={missing} available={list(data.keys())}")
        return input_names

    def _write_inputs(self, data: dict) -> list[Path]:
        import numpy as np

        input_names = self._ordered_input_names(data)
        input_dir = self.tmp_root / "inputs"
        input_dir.mkdir(parents=True, exist_ok=True)
        input_paths: list[Path] = []
        for idx, name in enumerate(input_names):
            value = data[name]
            array = np.asarray(value)
            path = input_dir / f"{idx:02d}_{self._safe_name(name)}.bin"
            array.tofile(path)
            input_paths.append(path)
        return input_paths

    def _read_outputs(self, output_dir: Path, requested_names: list[str]):
        import numpy as np

        bins = sorted(output_dir.glob("*.bin"))
        if not bins:
            nested = sorted(output_dir.rglob("*.bin"))
            bins = nested
        if not bins:
            raise RuntimeError(f"msame produced no BIN outputs under {output_dir}")

        dtype_name = str(self.workload.get("output_dtype", "float32")).lower()
        dtype = {
            "float16": np.float16,
            "float32": np.float32,
            "int64": np.int64,
            "int32": np.int32,
            "uint8": np.uint8,
        }.get(dtype_name, np.float32)

        outputs = []
        for idx, name in enumerate(requested_names):
            if idx >= len(bins):
                raise RuntimeError(
                    f"msame output count mismatch: expected at least {len(requested_names)}, got {len(bins)}"
                )
            raw = np.fromfile(bins[idx], dtype=dtype)
            expected_shape = self._expected_output_shape(name, idx)
            if expected_shape:
                size = 1
                for dim in expected_shape:
                    size *= int(dim)
                if size <= 0 or raw.size != size:
                    expected_shape = self._infer_output_shape_from_size(raw.size, name, idx)
            else:
                expected_shape = self._infer_output_shape_from_size(raw.size, name, idx)
            if expected_shape:
                size = 1
                for dim in expected_shape:
                    size *= int(dim)
                if size > 0 and raw.size == size:
                    raw = raw.reshape(expected_shape)
            outputs.append(raw)
        return outputs

    def _expected_output_shape(self, output_name: str, output_idx: int):
        import math

        shapes = self.workload.get("output_shapes")
        if isinstance(shapes, list) and shapes:
            if output_idx < len(shapes):
                return shapes[output_idx]
        shape = self.workload.get("output_shape")
        if isinstance(shape, list) and shape and isinstance(shape[0], int):
            return shape

        model_name = str(self.workload.get("model_name", "")).lower()
        task_type = str(self.workload.get("task_type", "")).lower()
        task_family = str(self.workload.get("task_family", task_type)).lower()
        batch = int(self.workload.get("runtime_batch_size") or self.workload.get("batch_size", 1) or 1)
        if any(
            key in model_name
            for key in (
                "resnet50",
                "resnet101",
                "mobilenet",
                "convnext",
                "deit",
                "mobilevit",
            )
        ):
            return [batch, 1000]
        if any(key in model_name for key in ("lraspp", "fcn", "deeplab", "segformer")) or "segmentation" in task_family or "parsing" in task_type:
            num_classes = int(self.workload.get("num_classes", 21))
            height = int(self.workload["input_shape"][2])
            width = int(self.workload["input_shape"][3])
            return [batch, num_classes, height, width]
        if any(key in model_name for key in ("detr", "yolos")) and "detection" in task_type:
            if output_name == "logits":
                num_classes = int(self.workload.get("num_classes", 91))
                rows = max(1, int(self.workload.get("detection_num_queries", 100)))
                return [batch, rows, num_classes + 1]
            if output_name == "pred_boxes":
                rows = max(1, int(self.workload.get("detection_num_queries", 100)))
                return [batch, rows, 4]
        if "yolov3" in model_name and ("detection" in task_type or "detection" in task_family):
            if str(self.workload.get("detection_decoder", "")).lower() == "huawei_yolov3_raw_heads":
                return ([batch, 255, 13, 13], [batch, 255, 26, 26], [batch, 255, 52, 52])[output_idx]
            max_det = int(self.workload.get("max_detections_per_image", 100))
            num_classes = int(self.workload.get("num_classes", 80))
            if output_idx == 0:
                return [max_det, 4]
            if output_idx == 1:
                return [num_classes, max_det]
            if output_idx == 2:
                return [max_det, 3]
        return None

    def _infer_output_shape_from_size(self, raw_size: int, output_name: str, output_idx: int):
        task_type = str(self.workload.get("task_type", "")).lower()
        task_family = str(self.workload.get("task_family", task_type)).lower()
        if "segmentation" not in task_family and "segmentation" not in task_type and "parsing" not in task_type:
            return None

        batch = int(self.workload.get("runtime_batch_size") or self.workload.get("batch_size", 1) or 1)
        num_classes = int(self.workload.get("num_classes", 21))
        if batch <= 0 or num_classes <= 0:
            return None
        denom = batch * num_classes
        if raw_size % denom != 0:
            return None

        spatial = raw_size // denom
        input_shape = self.workload.get("input_shape", [])
        candidates: list[tuple[int, int]] = []
        if isinstance(input_shape, list) and len(input_shape) >= 4:
            height = int(input_shape[2])
            width = int(input_shape[3])
            candidates.append((height, width))
            for stride in (2, 4, 8, 16, 32):
                if height % stride == 0 and width % stride == 0:
                    candidates.append((height // stride, width // stride))

        side = int(spatial ** 0.5)
        if side * side == spatial:
            candidates.append((side, side))

        for height, width in candidates:
            if height > 0 and width > 0 and height * width == spatial:
                return [batch, num_classes, height, width]
        return None

    def _safe_name(self, name: str) -> str:
        return "".join(ch if ch.isalnum() else "_" for ch in name)[:64]

    def release(self) -> None:
        shutil.rmtree(self.tmp_root, ignore_errors=True)


def _normalize_huawei_workload(path: Path) -> dict:
    workload = rk3588.load_json(path)
    workload.setdefault("hardware_id", "huawei_devboard")
    workload.setdefault("platform_name", "huawei_ascend_devboard")
    runtime_backend = str(workload.get("runtime_backend", "ascend_acl")).lower()
    model_path = str(workload.get("model_path", ""))

    if runtime_backend in {"acl", "ascend_acl", "om_runtime", "ais_bench"}:
        workload["runtime_backend"] = "onnxruntime" if model_path.lower().endswith(".onnx") else "ascend_acl"
        workload.setdefault("huawei_runtime_backend", runtime_backend)
    else:
        workload.setdefault("huawei_runtime_backend", runtime_backend)

    return workload


def platform_supports_ascend_runtime(workload: dict) -> bool:
    runtime_backend = str(workload.get("huawei_runtime_backend") or workload.get("runtime_backend", "")).lower()
    model_path = str(workload.get("model_path", "")).lower()
    return runtime_backend in {"acl", "ascend_acl", "om_runtime", "ais_bench"} or model_path.endswith(".om")


def platform_supports_onnx_runtime(workload: dict) -> bool:
    runtime_backend = str(workload.get("runtime_backend", "onnxruntime")).lower()
    model_path = str(workload.get("model_path", "")).lower()
    return runtime_backend in {"onnxruntime", "ort"} or model_path.endswith(".onnx")


def resolve_execution_state(workload: dict, sequence: list[str]) -> ExecutionState:
    state = ExecutionState()
    for action_id in sequence:
        rk3588.apply_action_to_state(state, action_id, workload)
    if platform_supports_ascend_runtime(workload):
        if state.provider_mode.startswith("ort_cpu"):
            state.provider_mode = "ascend_acl" + state.provider_mode[len("ort_cpu") :]
        elif state.provider_mode == "cuda":
            state.provider_mode = "ascend_acl"
    return state


def ensure_runtime_ready(workload: dict) -> None:
    model_path = Path(str(workload.get("model_path", "")))
    runtime_backend = str(workload.get("huawei_runtime_backend") or workload.get("runtime_backend", "")).lower()
    if not model_path.exists():
        raise FileNotFoundError(f"model file not found: {model_path}")

    if platform_supports_ascend_runtime(workload):
        if not has_module("aclruntime") and not has_module("ais_bench.infer.interface"):
            if shutil.which("ais_bench") is None and shutil.which("msame") is None:
                raise RuntimeError(
                    "missing Huawei Ascend runtime dependency; install `aclruntime`, `ais_bench`, or `msame` before running OM workloads"
                )
        return

    if platform_supports_onnx_runtime(workload):
        if not has_module("onnxruntime"):
            raise RuntimeError("missing onnxruntime Python package on board; install onnxruntime before running ONNX workloads")
        return

    if runtime_backend:
        raise RuntimeError(f"unsupported runtime_backend for Huawei workload: {runtime_backend}")
    raise RuntimeError("workload does not declare a supported runtime backend")


def create_session(workload: dict, exec_state: ExecutionState):
    ensure_runtime_ready(workload)
    if platform_supports_ascend_runtime(workload):
        if not has_module("aclruntime") and not has_module("ais_bench.infer.interface"):
            return MsameOMSession(workload)
        return AscendOMSession(workload)
    if platform_supports_onnx_runtime(workload):
        import onnxruntime as ort

        providers = rk3588.build_providers(
            exec_state,
            workload["calibration_image_dir"],
            workload["workload_id"],
            workload["model_name"],
        )
        options = rk3588.build_session_options(exec_state)
        return ort.InferenceSession(workload["model_path"], sess_options=options, providers=providers)
    raise RuntimeError(f"unsupported runtime_backend for Huawei workload: {workload.get('runtime_backend', '')}")


def _normalize_hardware_profile(args) -> None:
    hardware_profile = args.hardware_profile
    if not hardware_profile.endswith(".jsonl"):
        return
    rows = []
    with open(hardware_profile, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    matched = [r for r in rows if r.get("hardware_id") == "huawei_devboard"]
    if not matched:
        raise RuntimeError("could not find huawei_devboard in hardware profile jsonl")
    tmp_path = Path(args.output_dir) / "hardware_profile_expanded.json"
    rk3588.write_json(tmp_path, matched[0])
    args.hardware_profile = str(tmp_path)


rk3588.ensure_runtime_ready = ensure_runtime_ready
rk3588.create_session = create_session
rk3588.resolve_execution_state = resolve_execution_state
rk3588.platform_supports_onnx_runtime = platform_supports_onnx_runtime


def start_resource_monitor(log_path: Path):
    rk3588.ensure_parent(log_path)
    if shutil.which("npu-smi"):
        cmd = [
            "bash",
            "-lc",
            (
                "while true; do "
                "echo \"TS=$(date +%s)\"; "
                "free -m | awk 'NR==2{printf \"MEM_MB=%s\\n\", $3}'; "
                "awk -F' ' '/cpu /{total=$2+$3+$4+$5+$6+$7+$8; idle=$5; if (total>0) printf \"CPU_IDLE=%s CPU_TOTAL=%s\\n\", idle, total;}' /proc/stat; "
                "npu-smi info 2>/dev/null | awk "
                "'/310B/ {printf \"NPU_POWER_W=%s NPU_TEMP_C=%s\\n\", $7, $8} "
                "/^[|][[:space:]]*0[[:space:]]+0[[:space:]]+[|]/ {printf \"NPU_AICORE_PCT=%s NPU_MEM_MB=%s\\n\", $7, $8}'; "
                "sleep 0.2; "
                "done"
            ),
        ]
        with open(log_path, "w", encoding="utf-8") as f:
            return subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
    return ORIGINAL_START_RESOURCE_MONITOR(log_path)


def parse_resource_monitor(log_path: Path) -> dict:
    metrics = ORIGINAL_PARSE_RESOURCE_MONITOR(log_path)
    if not log_path.exists():
        return metrics

    power_vals = []
    temp_vals = []
    accel_vals = []
    mem_vals = []
    for line in log_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if line.startswith("NPU_POWER_W="):
            match = re.search(r"NPU_POWER_W=([0-9.]+)\s+NPU_TEMP_C=([0-9.]+)", line)
            if match:
                power_vals.append(float(match.group(1)))
                temp_vals.append(float(match.group(2)))
        elif line.startswith("NPU_AICORE_PCT="):
            match = re.search(r"NPU_AICORE_PCT=([0-9.]+)\s+NPU_MEM_MB=([0-9.]+)", line)
            if match:
                accel_vals.append(float(match.group(1)))
                mem_vals.append(float(match.group(2)))

    if power_vals:
        metrics["power_w"] = round(max(power_vals), 4)
    if temp_vals:
        metrics["temperature_c"] = round(max(temp_vals), 4)
    if accel_vals:
        metrics["accelerator_util_pct"] = round(sum(accel_vals) / len(accel_vals), 4)
    if mem_vals:
        metrics["memory_mb"] = round(max(metrics.get("memory_mb", 0.0), max(mem_vals)), 4)
    return metrics


rk3588.start_resource_monitor = start_resource_monitor
rk3588.parse_resource_monitor = parse_resource_monitor


def _sigmoid_array(values):
    import numpy as np

    arr = np.asarray(values, dtype="float32")
    return 1.0 / (1.0 + np.exp(-arr))


def _extract_huawei_yolov3_raw_head_predictions(
    outputs: dict,
    score_threshold: float,
    img_w: int,
    img_h: int,
    workload: dict,
    max_detections: int | None = None,
) -> list[dict]:
    import numpy as np

    anchors = workload.get(
        "yolov3_anchors",
        [(116, 90), (156, 198), (373, 326), (30, 61), (62, 45), (59, 119), (10, 13), (16, 30), (33, 23)],
    )
    anchor_masks = workload.get("yolov3_anchor_masks", [[0, 1, 2], [3, 4, 5], [6, 7, 8]])
    input_shape = workload.get("input_shape", [1, 3, 416, 416])
    input_h = int(input_shape[2])
    input_w = int(input_shape[3])
    num_classes = int(workload.get("num_classes", 80))
    nms_iou = float(workload.get("nms_iou_threshold", 0.45))

    tensors = [value for value in outputs.values() if isinstance(value, np.ndarray)]
    tensors.sort(key=lambda arr: int(arr.shape[-1]) if arr.ndim == 4 else 0)
    tensors = list(reversed(tensors))

    predictions = []
    for head_idx, tensor in enumerate(tensors):
        if tensor.ndim != 4:
            continue
        if tensor.shape[1] != 255 and tensor.shape[-1] == 255:
            tensor = tensor.transpose(0, 3, 1, 2)
        if tensor.shape[1] != 3 * (num_classes + 5):
            continue
        _, _, grid_h, grid_w = tensor.shape
        tensor = tensor.reshape(1, 3, num_classes + 5, grid_h, grid_w)[0].transpose(0, 2, 3, 1)
        mask = anchor_masks[min(head_idx, len(anchor_masks) - 1)]
        for anchor_slot, anchor_idx in enumerate(mask):
            anchor_w, anchor_h = anchors[int(anchor_idx)]
            tx = tensor[anchor_slot, :, :, 0]
            ty = tensor[anchor_slot, :, :, 1]
            tw = tensor[anchor_slot, :, :, 2]
            th = tensor[anchor_slot, :, :, 3]
            objectness = _sigmoid_array(tensor[anchor_slot, :, :, 4])
            class_probs = _sigmoid_array(tensor[anchor_slot, :, :, 5:])
            class_ids = class_probs.argmax(axis=-1)
            class_scores = class_probs.max(axis=-1) * objectness
            ys, xs = np.where(class_scores >= score_threshold)
            for y, x in zip(ys.tolist(), xs.tolist()):
                score = float(class_scores[y, x])
                cx = (float(_sigmoid_array(tx[y, x])) + x) / grid_w * input_w
                cy = (float(_sigmoid_array(ty[y, x])) + y) / grid_h * input_h
                bw = float(np.exp(np.clip(tw[y, x], -10.0, 10.0))) * float(anchor_w)
                bh = float(np.exp(np.clip(th[y, x], -10.0, 10.0))) * float(anchor_h)
                x1 = (cx - bw / 2.0) * img_w / input_w
                y1 = (cy - bh / 2.0) * img_h / input_h
                x2 = (cx + bw / 2.0) * img_w / input_w
                y2 = (cy + bh / 2.0) * img_h / input_h
                predictions.append(
                    {
                        "class_id": int(class_ids[y, x]),
                        "score": score,
                        "bbox": [max(0.0, x1), max(0.0, y1), min(float(img_w), x2), min(float(img_h), y2)],
                    }
                )

    by_class: dict[int, list[dict]] = {}
    for pred in predictions:
        by_class.setdefault(pred["class_id"], []).append(pred)

    kept = []
    for class_predictions in by_class.values():
        boxes = [item["bbox"] for item in class_predictions]
        scores = [item["score"] for item in class_predictions]
        for idx in rk3588._nms_xyxy(boxes, scores, iou_threshold=nms_iou):
            kept.append(class_predictions[idx])
    kept.sort(key=lambda item: item["score"], reverse=True)
    if max_detections and max_detections > 0:
        kept = kept[:max_detections]
    return kept


def detection_map50(session, image_paths: list[Path], workload: dict) -> float:
    if str(workload.get("detection_decoder", "")).lower() != "huawei_yolov3_raw_heads":
        return rk3588.detection_map50(session, image_paths, workload)

    output_names = workload["output_name"] if isinstance(workload["output_name"], list) else [workload["output_name"]]
    score_threshold = float(workload.get("score_threshold", 0.25))
    num_classes = int(workload.get("num_classes", 80))
    max_detections = int(workload.get("max_detections_per_image", 100))
    annotation_format = workload.get("annotation_format", "yolo_txt")
    label_dir = Path(workload["label_dir"]) if workload.get("label_dir") else None
    annotation_path = Path(workload["annotation_path"]) if workload.get("annotation_path") else None

    from PIL import Image

    gt_by_class = {cls: [] for cls in range(num_classes)}
    pred_by_class = {cls: [] for cls in range(num_classes)}
    gt_counter = {cls: 0 for cls in range(num_classes)}

    coco_images = {}
    coco_anns_by_image: dict[int, list[dict]] = {}
    coco_name_to_id: dict[str, int] = {}
    if annotation_format == "coco_json":
        if not annotation_path or not annotation_path.exists():
            raise RuntimeError(f"missing annotation_path for COCO detection workload: {annotation_path}")
        coco_images, coco_anns_by_image = rk3588._load_coco_annotations(annotation_path)
        coco_name_to_id = {info["file_name"]: image_id for image_id, info in coco_images.items()}

    for image_path in image_paths:
        image = Image.open(image_path).convert("RGB")
        img_w, img_h = image.size
        if annotation_format == "coco_json":
            image_id = coco_name_to_id.get(image_path.name)
            gt_items = []
            if image_id is not None:
                for ann in coco_anns_by_image.get(image_id, []):
                    class_id = rk3588._coco_category_to_model_index(int(ann["category_id"]), workload)
                    if class_id < 0 or class_id >= num_classes:
                        continue
                    gt_items.append({"class_id": class_id, "bbox": rk3588._coco_bbox_xywh_to_xyxy(ann["bbox_xywh"])})
        else:
            if label_dir is None:
                raise RuntimeError("label_dir is required for yolo_txt detection workload")
            gt_items = rk3588._load_yolo_txt_gt(label_dir / f"{image_path.stem}.txt", img_w, img_h)

        for gt_idx, gt in enumerate(gt_items):
            gt_counter[gt["class_id"]] += 1
            gt_by_class[gt["class_id"]].append({"image_id": image_path.stem, "bbox": gt["bbox"], "matched": False, "gt_idx": gt_idx})

        raw_outputs = rk3588.run_session_outputs(session, output_names, rk3588.build_input_feed(image_path, workload))
        output_map = {name: value for name, value in zip(output_names, raw_outputs)}
        predictions = _extract_huawei_yolov3_raw_head_predictions(
            output_map,
            score_threshold,
            img_w=img_w,
            img_h=img_h,
            workload=workload,
            max_detections=max_detections,
        )
        for pred in predictions:
            pred_by_class[pred["class_id"]].append({"image_id": image_path.stem, "score": pred["score"], "bbox": pred["bbox"]})

    ap_values = []
    for class_id in range(num_classes):
        if gt_counter[class_id] == 0:
            continue
        preds = sorted(pred_by_class[class_id], key=lambda item: item["score"], reverse=True)
        gts = [dict(item) for item in gt_by_class[class_id]]
        tp = []
        fp = []
        for pred in preds:
            candidates = [gt for gt in gts if gt["image_id"] == pred["image_id"] and not gt["matched"]]
            best_iou = 0.0
            best_gt = None
            for gt in candidates:
                iou = rk3588._iou_xyxy(pred["bbox"], gt["bbox"])
                if iou > best_iou:
                    best_iou = iou
                    best_gt = gt
            if best_iou >= 0.5 and best_gt is not None:
                best_gt["matched"] = True
                tp.append(1.0)
                fp.append(0.0)
            else:
                tp.append(0.0)
                fp.append(1.0)
        if not tp:
            ap_values.append(0.0)
            continue
        running_tp = 0.0
        running_fp = 0.0
        recalls = []
        precisions = []
        for tp_i, fp_i in zip(tp, fp):
            running_tp += tp_i
            running_fp += fp_i
            recalls.append(running_tp / gt_counter[class_id])
            precisions.append(running_tp / max(running_tp + running_fp, 1e-9))
        ap = 0.0
        for threshold in [i / 10.0 for i in range(11)]:
            ap += max((precisions[i] for i, r in enumerate(recalls) if r >= threshold), default=0.0) / 11.0
        ap_values.append(ap)
    return float(sum(ap_values) / len(ap_values)) if ap_values else 0.0


rk3588.detection_map50 = detection_map50


def segmentation_miou(session, image_paths: list[Path], workload: dict) -> float:
    import numpy as np
    from PIL import Image

    output_name = workload["output_name"][0] if isinstance(workload["output_name"], list) else workload["output_name"]
    mask_dir = Path(workload["mask_dir"])
    num_classes = int(workload.get("num_classes", 21))
    ignore_index = int(workload.get("ignore_index", 255))
    confusion = np.zeros((num_classes, num_classes), dtype=np.int64)

    for image_path in image_paths:
        mask_path = mask_dir / f"{image_path.stem}.png"
        if not mask_path.exists():
            continue
        pred = rk3588.run_session_outputs(session, [output_name], rk3588.build_input_feed(image_path, workload))[0]
        if pred.ndim == 4:
            pred_mask = pred.argmax(axis=1)[0]
        elif pred.ndim == 3:
            pred_mask = pred[0] if pred.shape[0] == 1 else pred.argmax(axis=0)
        elif pred.ndim == 2:
            pred_mask = pred
        else:
            raise RuntimeError(f"unexpected segmentation output shape: {pred.shape}")

        gt_mask = np.asarray(Image.open(mask_path), dtype=np.int64)
        if gt_mask.ndim == 3:
            # ADE-style RGB masks in the Huawei asset bundle encode class ids in the
            # first channel for this benchmark subset; keep a 2-D class map.
            gt_mask = gt_mask[..., 0]
        gt_resized = np.asarray(
            Image.fromarray(gt_mask.astype("uint8")).resize((pred_mask.shape[1], pred_mask.shape[0]), Image.NEAREST),
            dtype=np.int64,
        )
        valid = (gt_resized != ignore_index) & (gt_resized >= 0) & (gt_resized < num_classes)
        if not np.any(valid):
            continue
        gt_flat = gt_resized[valid].astype(np.int64)
        pred_flat = pred_mask[valid].astype(np.int64)
        pred_flat = np.clip(pred_flat, 0, num_classes - 1)
        bins = num_classes * gt_flat + pred_flat
        confusion += np.bincount(bins, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

    ious = []
    for cls in range(num_classes):
        tp = confusion[cls, cls]
        fp = confusion[:, cls].sum() - tp
        fn = confusion[cls, :].sum() - tp
        denom = tp + fp + fn
        if denom > 0:
            ious.append(tp / denom)
    return float(sum(ious) / len(ious)) if ious else 0.0


rk3588.segmentation_miou = segmentation_miou


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a single-model full benchmark pipeline on Huawei Ascend devboard.")
    parser.add_argument("--workload", required=True, help="Path to the Huawei single-model workload JSON.")
    parser.add_argument("--action-catalog", required=True, help="Path to the action catalog JSON.")
    parser.add_argument(
        "--hardware-profile",
        default="configs/hardware/hardware_profiles.jsonl",
        help="Reserved for metadata only; pass a single-board JSON if desired.",
    )
    parser.add_argument("--output-dir", default="outputs/huawei_single_model", help="Output directory for raw and summary results.")
    parser.add_argument("--budget", type=int, default=3, help="Sequence budget K. Use 0 or a negative value for unbounded planner length.")
    parser.add_argument("--pair-repeat", type=int, default=3, help="Repeat count for pair-action evaluation.")
    parser.add_argument("--direct-planner-mode", default="mock_direct", choices=["mock_direct", "openai_direct"], help="Planner mode for LLM-Direct.")
    parser.add_argument("--augmented-planner-mode", default="mock_augmented", choices=["mock_augmented", "openai_augmented"], help="Planner mode for LLM-Augmented.")
    parser.add_argument("--hire-planner-mode", default="mock_augmented", choices=["mock_augmented", "openai_hire_plan"], help="Planner mode for HiRE-Plan.")
    parser.add_argument("--llm-model", default="gpt-5", help="OpenAI model name for planner calls.")
    parser.add_argument("--openai-api-base", default="https://api.openai.com/v1/responses", help="OpenAI Responses API endpoint.")
    parser.add_argument("--openai-api-key", default="", help="Optional API key override. If omitted, use OPENAI_API_KEY.")
    parser.add_argument("--planner-timeout-s", type=int, default=300, help="Curl timeout for planner API requests in seconds.")
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30, help="Curl connect timeout for planner API requests in seconds.")
    parser.add_argument("--planner-max-retries", type=int, default=4, help="Maximum planner API retries before using fallback.")
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0, help="Linear backoff base in seconds between planner retries.")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    normalized_workload = _normalize_huawei_workload(Path(args.workload))
    normalized_workload_path = output_dir / "_normalized_huawei_workload.json"
    rk3588.write_json(normalized_workload_path, normalized_workload)
    args.workload = str(normalized_workload_path)

    _normalize_hardware_profile(args)
    rk3588.run_full_pipeline(args)


if __name__ == "__main__":
    main()
