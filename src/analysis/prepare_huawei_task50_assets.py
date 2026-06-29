from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def required_onnx_names_from_registry(registry_path: Path) -> list[str]:
    registry = load_json(registry_path)
    names = set()
    for item in registry["workloads"]:
        workload = load_json(ROOT_DIR / item["workload_file"])
        names.add(Path(str(workload["model_path"])).name.replace(".om", ".onnx"))
    return sorted(names)


def find_missing(local_dir: Path, model_names: list[str]) -> list[str]:
    missing = []
    for name in model_names:
        if not (local_dir / name).exists():
            missing.append(name)
    return missing


def build_asset_rows(local_dir: Path, model_names: list[str]) -> list[dict]:
    rows = []
    for name in model_names:
        onnx_path = local_dir / name
        om_path = onnx_path.with_suffix(".om")
        rows.append(
            {
                "model_name": name,
                "onnx_exists": onnx_path.exists(),
                "onnx_size_bytes": onnx_path.stat().st_size if onnx_path.exists() else 0,
                "om_exists": om_path.exists(),
                "om_size_bytes": om_path.stat().st_size if om_path.exists() else 0,
            }
        )
    return rows


def build_sshpass_prefix(password_env: str) -> list[str]:
    password = os.environ.get(password_env, "")
    if password:
        return ["sshpass", "-p", password]
    return []


def run_local_sync(
    local_dir: Path,
    remote_user: str,
    remote_host: str,
    remote_dir: str,
    *,
    remote_port: int,
    password_env: str,
) -> None:
    cmd = build_sshpass_prefix(password_env) + [
        "rsync",
        "-az",
        "-e",
        f"ssh -p {remote_port} -o StrictHostKeyChecking=no",
        f"{local_dir}/",
        f"{remote_user}@{remote_host}:{remote_dir}/",
    ]
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def run_remote_cmd(
    remote_user: str,
    remote_host: str,
    cmd: str,
    *,
    remote_port: int,
    password_env: str,
) -> subprocess.CompletedProcess[str]:
    ssh_cmd = build_sshpass_prefix(password_env) + [
        "ssh",
        "-p",
        str(remote_port),
        "-o",
        "StrictHostKeyChecking=no",
        f"{remote_user}@{remote_host}",
        cmd,
    ]
    return subprocess.run(ssh_cmd, cwd=ROOT_DIR, text=True, capture_output=True, check=True)


def scp_remote_to_local(
    remote_user: str,
    remote_host: str,
    remote_path: str,
    local_path: Path,
    *,
    remote_port: int,
    password_env: str,
) -> None:
    local_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = build_sshpass_prefix(password_env) + [
        "scp",
        "-P",
        str(remote_port),
        "-o",
        "StrictHostKeyChecking=no",
        f"{remote_user}@{remote_host}:{remote_path}",
        str(local_path),
    ]
    subprocess.run(cmd, cwd=ROOT_DIR, check=True)


def convert_remote_models(
    registry_path: Path,
    remote_user: str,
    remote_host: str,
    remote_root: str,
    remote_model_dir: str,
    remote_port: int,
    remote_password_env: str,
    convert_ascend_root: str,
    local_log_path: Path,
    limit_workloads: list[str] | None,
) -> list[dict]:
    registry = load_json(registry_path)
    seen = set()
    converted: list[dict] = []
    for item in registry["workloads"]:
        workload_file = item["workload_file"]
        workload = load_json(ROOT_DIR / workload_file)
        workload_id = workload["workload_id"]
        if limit_workloads and workload_id not in limit_workloads:
            continue
        remote_workload_path = f"{remote_root}/{workload_file}"
        board_om_path = str(workload["model_path"])
        model_name = Path(board_om_path).name
        remote_om_path = f"{remote_model_dir}/{model_name}"
        remote_onnx_path = str(Path(remote_om_path).with_suffix(".onnx"))
        if remote_om_path in seen:
            continue
        seen.add(remote_om_path)
        env_prefix = ""
        if convert_ascend_root:
            env_prefix = (
                f"export ASCEND_TOOLKIT_HOME='{convert_ascend_root}' && "
                f"export ASCEND_HOME_PATH='{convert_ascend_root}' && "
                f"export ASCEND_AICPU_PATH='{convert_ascend_root}' && "
                f"export ASCEND_OPP_PATH='{convert_ascend_root}/opp' && "
                f"export TOOLCHAIN_HOME='{convert_ascend_root}/toolkit' && "
                "export PATH=\"$ASCEND_TOOLKIT_HOME/bin:$ASCEND_TOOLKIT_HOME/x86_64-linux/bin:$ASCEND_TOOLKIT_HOME/aarch64-linux/bin:$PATH\" && "
            )
        remote_cmd = (
            f"cd '{remote_root}' && "
            + env_prefix
            + "export PATH=/usr/local/Ascend/ascend-toolkit/latest/bin:/usr/local/Ascend/cann-9.0.0/bin:/usr/local/bin:$PATH && "
            + "python3 -m src.analysis.convert_huawei_onnx_to_om "
            + f"--workload '{remote_workload_path}' "
            + f"--onnx '{remote_onnx_path}' "
            + f"--output '{remote_om_path}'"
        )
        result = run_remote_cmd(
            remote_user,
            remote_host,
            remote_cmd,
            remote_port=remote_port,
            password_env=remote_password_env,
        )
        append_jsonl(
            local_log_path,
            {
                "workload_id": workload_id,
                "workload_file": workload_file,
                "remote_onnx_path": remote_onnx_path,
                "remote_om_path": remote_om_path,
                "stdout": result.stdout,
                "stderr": result.stderr,
            },
        )
        converted.append(
            {
                "workload_id": workload_id,
                "workload_file": workload_file,
                "remote_onnx_path": remote_onnx_path,
                "remote_om_path": remote_om_path,
                "board_om_path": board_om_path,
                "model_name": model_name,
            }
        )
    return converted


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Huawei task50 assets: check local ONNX completeness, sync to board, and optionally convert OM remotely.")
    parser.add_argument("--registry", default="configs/vision_workloads/huawei_workload_registry_task50_20260604.json")
    parser.add_argument("--local-model-dir", default="benchmark_assets_local/models")
    parser.add_argument("--remote-user", default="HwHiAiUser")
    parser.add_argument("--remote-host", default="192.168.137.105")
    parser.add_argument("--remote-port", type=int, default=22)
    parser.add_argument("--remote-password-env", default="HUAWEI_PASSWORD")
    parser.add_argument("--remote-model-dir", default="/home/HwHiAiUser/benchmark_assets/models")
    parser.add_argument("--remote-root", default="/home/HwHiAiUser/transferable_llm_seq_opt")
    parser.add_argument("--convert-remote-user", default="")
    parser.add_argument("--convert-remote-host", default="")
    parser.add_argument("--convert-remote-port", type=int, default=0)
    parser.add_argument("--convert-remote-password-env", default="")
    parser.add_argument("--convert-remote-model-dir", default="")
    parser.add_argument("--convert-remote-root", default="")
    parser.add_argument("--convert-ascend-root", default="")
    parser.add_argument("--sync", action="store_true")
    parser.add_argument("--convert-remote", action="store_true")
    parser.add_argument("--pull-converted-om-back", action="store_true")
    parser.add_argument("--tmp-pull-dir", default="outputs/_tmp_huawei_remote_om_pull")
    parser.add_argument("--limit-workload", action="append", default=[])
    parser.add_argument("--report-json", default="outputs/huawei_task50_asset_report_20260604.json")
    parser.add_argument("--convert-log-jsonl", default="outputs/huawei_task50_asset_convert_log_20260604.jsonl")
    args = parser.parse_args()

    registry_path = ROOT_DIR / args.registry
    local_dir = ROOT_DIR / args.local_model_dir
    report_path = ROOT_DIR / args.report_json
    convert_log_path = ROOT_DIR / args.convert_log_jsonl

    required = required_onnx_names_from_registry(registry_path)
    rows = build_asset_rows(local_dir, required)
    missing = find_missing(local_dir, required)

    payload = {
        "registry": str(registry_path),
        "local_model_dir": str(local_dir),
        "required_onnx_count": len(required),
        "missing_onnx_count": len(missing),
        "missing_onnx": missing,
        "rows": rows,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.sync:
        run_local_sync(
            local_dir,
            args.remote_user,
            args.remote_host,
            args.remote_model_dir,
            remote_port=args.remote_port,
            password_env=args.remote_password_env,
        )

    if args.convert_remote:
        convert_remote_user = args.convert_remote_user or args.remote_user
        convert_remote_host = args.convert_remote_host or args.remote_host
        convert_remote_port = args.convert_remote_port or args.remote_port
        convert_remote_password_env = args.convert_remote_password_env or args.remote_password_env
        convert_remote_model_dir = args.convert_remote_model_dir or args.remote_model_dir
        convert_remote_root = args.convert_remote_root or args.remote_root
        converted = convert_remote_models(
            registry_path=registry_path,
            remote_user=convert_remote_user,
            remote_host=convert_remote_host,
            remote_root=convert_remote_root,
            remote_model_dir=convert_remote_model_dir,
            remote_port=convert_remote_port,
            remote_password_env=convert_remote_password_env,
            convert_ascend_root=args.convert_ascend_root,
            local_log_path=convert_log_path,
            limit_workloads=args.limit_workload or None,
        )
        if args.pull_converted_om_back:
            pull_dir = ROOT_DIR / args.tmp_pull_dir
            pull_dir.mkdir(parents=True, exist_ok=True)
            for item in converted:
                local_om = pull_dir / item["model_name"]
                scp_remote_to_local(
                    convert_remote_user,
                    convert_remote_host,
                    item["remote_om_path"],
                    local_om,
                    remote_port=convert_remote_port,
                    password_env=convert_remote_password_env,
                )
            run_local_sync(
                pull_dir,
                args.remote_user,
                args.remote_host,
                args.remote_model_dir,
                remote_port=args.remote_port,
                password_env=args.remote_password_env,
            )


if __name__ == "__main__":
    main()
