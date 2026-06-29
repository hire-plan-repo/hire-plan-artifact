from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
from pathlib import Path


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def detect_ascend_root() -> Path:
    candidates: list[Path] = []
    for env_name in ("ASCEND_TOOLKIT_HOME", "ASCEND_HOME_PATH"):
        value = os.environ.get(env_name, "").strip()
        if value:
            candidates.append(Path(value))
    candidates.extend(
        [
            Path("/usr/local/Ascend/ascend-toolkit/latest"),
            Path("/usr/local/Ascend/ascend-toolkit/7.0.RC1"),
            Path("/usr/local/Ascend/cann"),
            Path("/usr/local/Ascend/cann-9.0.0"),
        ]
    )
    for candidate in candidates:
        if str(candidate) and candidate.exists():
            return candidate.resolve()
    raise SystemExit("Ascend toolkit root not found under /usr/local/Ascend/ascend-toolkit")


def detect_platform_dir(ascend_root: Path) -> Path:
    machine = platform.machine().lower()
    preferred = ["x86_64-linux", "aarch64-linux", "arm64-linux"]
    if "aarch64" in machine or "arm64" in machine:
        preferred = ["aarch64-linux", "arm64-linux", "x86_64-linux"]
    for name in preferred:
        candidate = ascend_root / name
        if candidate.exists():
            return candidate.resolve()
    raise SystemExit(f"platform toolkit dir not found under {ascend_root}")


def build_ascend_env(ascend_root: Path, platform_dir: Path) -> dict[str, str]:
    env = os.environ.copy()
    lib_candidates = [
        platform_dir / "lib64",
        ascend_root / "lib64",
        ascend_root / "runtime" / "lib64",
        ascend_root / "compiler" / "lib64",
        platform_dir / "devlib",
        platform_dir / "devlib" / "linux" / "x86_64",
        platform_dir / "devlib" / "linux" / "aarch64",
    ]
    python_candidates = [
        platform_dir / "python" / "site-packages",
        ascend_root / "python" / "site-packages",
        ascend_root / "compiler" / "python" / "site-packages",
    ]
    path_candidates = [
        platform_dir / "bin",
        ascend_root / "bin",
    ]
    lib_paths = [str(path.resolve()) for path in lib_candidates if path.exists()]
    python_paths = [str(path.resolve()) for path in python_candidates if path.exists()]
    path_entries = [str(path.resolve()) for path in path_candidates if path.exists()]
    env["LD_LIBRARY_PATH"] = ":".join(part for part in lib_paths if part)
    if env.get("LD_LIBRARY_PATH"):
        env["LD_LIBRARY_PATH"] += ":" + os.environ.get("LD_LIBRARY_PATH", "")
    env["PYTHONPATH"] = ":".join(part for part in python_paths if part)
    if os.environ.get("PYTHONPATH"):
        env["PYTHONPATH"] += ":" + os.environ["PYTHONPATH"]
    if path_entries:
        env["PATH"] = ":".join(path_entries + [env.get("PATH", "")])
    env.setdefault("ASCEND_OPP_PATH", str((ascend_root / "opp").resolve()))
    env.setdefault("ASCEND_AICPU_PATH", str(ascend_root))
    env.setdefault("TOOLCHAIN_HOME", str((ascend_root / "toolkit").resolve()))
    env.setdefault("ASCEND_TOOLKIT_HOME", str(ascend_root))
    env.setdefault("ASCEND_HOME_PATH", str(ascend_root))
    return env


def ensure_cann_compat_link(ascend_root: Path, platform_dir: Path) -> None:
    ccec_path = platform_dir / "ccec_compiler" / "bin" / "ccec"
    if not ccec_path.exists():
        return
    ccec_py = ascend_root / "python" / "site-packages" / "tbe" / "tvm" / "contrib" / "ccec.py"
    if not ccec_py.exists():
        return
    if "CANN-1.84" not in ccec_py.read_text(encoding="utf-8", errors="ignore"):
        return
    compat_root = Path("/usr/local/Ascend/CANN-1.84")
    if compat_root.exists():
        return
    try:
        compat_root.symlink_to(ascend_root)
    except PermissionError as exc:
        raise SystemExit(
            "Missing /usr/local/Ascend/CANN-1.84 compatibility link for ATC. "
            "Please create it as root: ln -s "
            f"{ascend_root} /usr/local/Ascend/CANN-1.84"
        ) from exc


def build_atc_cmd(
    *,
    atc_bin: str,
    model_path: Path,
    output_prefix: Path,
    framework: int,
    soc_version: str,
    input_shape: str,
    input_format: str,
    precision_mode: str,
    extra_args: list[str],
) -> list[str]:
    cmd = [
        atc_bin,
        f"--model={model_path}",
        f"--framework={framework}",
        f"--output={output_prefix}",
        f"--soc_version={soc_version}",
        f"--input_format={input_format}",
        f"--precision_mode={precision_mode}",
    ]
    if input_shape:
        cmd.append(f"--input_shape={input_shape}")
    cmd.extend(extra_args)
    return cmd


def infer_input_shape_string(workload: dict) -> str:
    input_name = str(workload.get("input_name", "input"))
    input_shape = workload.get("input_shape", [])
    runtime_batch_size = int(workload.get("runtime_batch_size", 0) or 0)
    if runtime_batch_size > 0 and input_shape and len(input_shape) >= 1:
        input_shape = list(input_shape)
        input_shape[0] = runtime_batch_size
    if not input_shape:
        return ""
    primary = f"{input_name}:{','.join(str(int(x)) for x in input_shape)}"
    aux_parts = []
    for aux in workload.get("aux_inputs", []):
        name = aux.get("name")
        shape = aux.get("shape")
        if name and shape:
            aux_parts.append(f"{name}:{','.join(str(int(x)) for x in shape)}")
    return ";".join([primary] + aux_parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert one Huawei workload ONNX model into Ascend OM model via ATC.")
    parser.add_argument("--workload", required=True, help="Huawei workload JSON with ONNX model_path or explicit --onnx.")
    parser.add_argument("--onnx", default="", help="Optional ONNX path override.")
    parser.add_argument("--output", default="", help="Optional OM path override.")
    parser.add_argument("--soc-version", default=os.environ.get("ASCEND_SOC_VERSION", "Ascend310B4"))
    parser.add_argument("--framework", type=int, default=5, help="ATC framework id. 5 means ONNX.")
    parser.add_argument("--input-format", default="NCHW")
    parser.add_argument("--precision-mode", default="allow_fp32_to_fp16")
    parser.add_argument("--atc-extra-arg", action="append", default=[], help="Extra raw ATC argument, repeated.")
    args = parser.parse_args()

    workload = load_json(Path(args.workload))
    onnx_path = Path(args.onnx) if args.onnx else Path(str(workload["model_path"]))
    if onnx_path.suffix.lower() != ".onnx":
        raise SystemExit(f"expected ONNX source model, got: {onnx_path}")
    if not onnx_path.exists():
        raise SystemExit(f"ONNX file not found: {onnx_path}")

    om_path = Path(args.output) if args.output else onnx_path.with_suffix(".om")
    ensure_parent(om_path)
    output_prefix = om_path.with_suffix("")
    input_shape = infer_input_shape_string(workload)
    ascend_root = detect_ascend_root()
    platform_dir = detect_platform_dir(ascend_root)
    ensure_cann_compat_link(ascend_root, platform_dir)
    env = build_ascend_env(ascend_root, platform_dir)
    atc_bin = str((platform_dir / "bin" / "atc.bin").resolve())
    if not Path(atc_bin).exists():
        atc_fallback = shutil.which("atc")
        if not atc_fallback:
            raise SystemExit("ATC tool not found in Ascend toolkit or PATH")
        atc_bin = atc_fallback

    cmd = build_atc_cmd(
        atc_bin=atc_bin,
        model_path=onnx_path,
        output_prefix=output_prefix,
        framework=args.framework,
        soc_version=args.soc_version,
        input_shape=input_shape,
        input_format=args.input_format,
        precision_mode=args.precision_mode,
        extra_args=args.atc_extra_arg,
    )
    print(json.dumps({"atc_cmd": cmd}, ensure_ascii=False, indent=2))
    subprocess.run(cmd, check=True, env=env)

    generated_om = output_prefix.with_suffix(".om")
    if generated_om != om_path and generated_om.exists():
        ensure_parent(om_path)
        generated_om.replace(om_path)

    manifest = {
        "workload": args.workload,
        "onnx_path": str(onnx_path),
        "om_path": str(om_path),
        "ascend_root": str(ascend_root),
        "platform_dir": str(platform_dir),
        "atc_bin": atc_bin,
        "soc_version": args.soc_version,
        "input_shape": input_shape,
        "input_format": args.input_format,
        "precision_mode": args.precision_mode,
        "atc_extra_args": args.atc_extra_arg,
    }
    ensure_parent(om_path.with_suffix(".conversion.json"))
    om_path.with_suffix(".conversion.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
