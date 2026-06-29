from __future__ import annotations

import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.bench_vision.rk3588_single_model_benchmark import load_json


def shquote(value: str) -> str:
    return "'" + value.replace("'", "'\"'\"'") + "'"


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


PROGRAM_FINDINGS = {
    "planner_error_fallback_detected",
}

PROGRAM_WARNINGS = {
    "missing_baseline_summary",
    "missing_single_action_summary",
    "missing_pair_action_summary",
    "missing_sequence_results_summary",
    "missing_llm_direct_plan_json",
    "missing_llm_augmented_plan_json",
    "missing_hire_plan_plan_json",
}

REAL_FINDINGS = {
    "single_action_has_execution_success_rate_le_0",
    "single_action_has_quality_pass_rate_le_0",
    "single_action_has_metric_le_0",
    "pair_action_has_execution_success_rate_le_0",
    "pair_action_has_quality_pass_rate_le_0",
    "pair_action_has_metric_le_0",
    "sequence_results_has_execution_success_rate_le_0",
    "sequence_results_has_quality_pass_rate_le_0",
    "sequence_results_has_metric_le_0",
}

FATAL_PROGRAM_REASON_MARKERS = {
    "planner_error_fallback",
    "relay_or_tunnel_unhealthy",
    "planner_error_blocking",
}


def extract_json_block(text: str, opener: str, closer: str) -> str:
    start = text.find(opener)
    if start == -1:
        raise RuntimeError(f"missing JSON opener {opener!r} in output: {text.strip()}")
    depth = 0
    for idx in range(start, len(text)):
        ch = text[idx]
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    raise RuntimeError(f"unterminated JSON block {opener!r}{closer!r} in output: {text.strip()}")


def extract_last_json_value(text: str) -> str:
    decoder = json.JSONDecoder()
    candidates: list[str] = []
    for idx, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            _, end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        candidates.append(text[idx : idx + end])
    if not candidates:
        raise RuntimeError(f"missing terminal JSON value in output: {text.strip()}")
    return candidates[-1]


def extract_last_matching_json_value(text: str, predicate) -> str:
    decoder = json.JSONDecoder()
    matches: list[str] = []
    for idx, ch in enumerate(text):
        if ch not in "[{":
            continue
        try:
            value, end = decoder.raw_decode(text[idx:])
        except json.JSONDecodeError:
            continue
        if predicate(value):
            matches.append(text[idx : idx + end])
    if matches:
        return matches[-1]
    return extract_last_json_value(text)


class GuardedRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.registry = load_json(Path(args.registry))
        self.log_dir = Path(args.log_dir).resolve()
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.status_path = self.log_dir / "status.json"
        self.run_log = self.log_dir / "run_log.jsonl"
        self.anomaly_log = self.log_dir / "anomalies.jsonl"
        self.relay_proc: subprocess.Popen[str] | None = None
        self.tunnel_proc: subprocess.Popen[str] | None = None
        self.using_external_relay = False
        self.remote_password = args.remote_password or os.environ.get("RK3588_PASSWORD", "firefly")
        self.require_managed_tunnel = True

    def classify_report(
        self,
        report: dict[str, Any],
        extra: dict[str, Any],
        error_text: str | None = None,
    ) -> dict[str, Any]:
        findings = set(report.get("findings", []))
        warnings = set(report.get("warnings", []))
        text = (error_text or "").lower()

        program_reasons: list[str] = []
        real_reasons: list[str] = []

        for finding in sorted(findings & PROGRAM_FINDINGS):
            program_reasons.append(f"finding:{finding}")
        for warning in sorted(warnings & PROGRAM_WARNINGS):
            program_reasons.append(f"warning:{warning}")
        for finding in sorted(findings & REAL_FINDINGS):
            real_reasons.append(f"finding:{finding}")

        if extra.get("planner_error_fallback", 0) > 0:
            program_reasons.append("extra:planner_error_fallback_gt_0")
        if extra.get("sequence_rows", 0) <= 0:
            program_reasons.append("extra:sequence_rows_le_0")
        if extra.get("execution_success_zero", 0) > 0 and not program_reasons:
            real_reasons.append("extra:execution_success_zero_gt_0")
        if extra.get("all_numeric_metrics_zero_rows", 0) > 0 and not program_reasons:
            real_reasons.append("extra:all_numeric_metrics_zero_rows_gt_0")

        if "program_remote_command_failed" in text or "remote benchmark exited with code" in text:
            program_reasons.append("error:remote_command_failed")
        if "connection refused" in text or "failed to establish reverse tunnel" in text:
            program_reasons.append("error:relay_or_tunnel_unhealthy")
        if "planner_error_blocking" in text:
            program_reasons.append("error:planner_error_blocking")
        if "missing helper" in text or "program_setup_missing_helper" in text:
            program_reasons.append("error:missing_helper")
        if "program_auth_failed" in text:
            program_reasons.append("error:auth_failed")

        if program_reasons:
            return {
                "category": "program",
                "reasons": sorted(set(program_reasons)),
            }
        if real_reasons:
            return {
                "category": "real",
                "reasons": sorted(set(real_reasons)),
            }
        if report.get("ok") and not warnings:
            return {"category": "clean", "reasons": []}
        return {
            "category": "program",
            "reasons": ["fallback:unknown_incomplete_output"],
        }

    def decide_fix_actions(self, classification: dict[str, Any]) -> list[str]:
        reasons = set(classification.get("reasons", []))
        actions: list[str] = []
        if self._is_fatal_program_classification(classification):
            return actions
        if any("relay" in reason or "planner_error_fallback" in reason for reason in reasons):
            actions.extend(["restart_relay", "restart_tunnel"])
        if any("missing_" in reason or "remote_command_failed" in reason for reason in reasons):
            actions.append("rerun_workload")
        if any("sequence_rows_le_0" in reason for reason in reasons):
            actions.append("rerun_workload")
        if not actions:
            actions.append("rerun_workload")
        return actions

    def apply_fix_actions(self, item: dict[str, Any], actions: list[str], attempt: int) -> None:
        for action in actions:
            append_jsonl(
                self.run_log,
                {
                    "event": "auto_fix_action",
                    "workload_id": item["workload_id"],
                    "attempt": attempt,
                    "fix_action": action,
                },
            )
            if action == "restart_relay":
                self.ensure_relay(force_restart=True)
            elif action == "restart_tunnel":
                self.ensure_reverse_tunnel(force_restart=True)
            elif action == "rerun_workload":
                continue

    def _helper_missing_message(self, script_path: str) -> str:
        return f"program_setup_missing_helper:{script_path}"

    def _program_blocker_from_text(self, text: str) -> str | None:
        lowered = text.lower()
        if "permission denied (publickey,password)" in lowered or "permission denied, please try again" in lowered:
            return "program_auth_failed:rk3588_ssh_credentials_invalid"
        if "no such file or directory" in lowered and "/tmp/rk3588_" in lowered:
            return "program_setup_missing_helper:/tmp/rk3588_expect_or_scp_script"
        return None

    def _raise_if_program_blocker(self, text: str) -> None:
        blocker = self._program_blocker_from_text(text)
        if blocker:
            raise RuntimeError(blocker)

    def _is_fatal_program_blocker(self, exc: Exception) -> bool:
        text = str(exc)
        return (
            text.startswith("program_setup_missing_helper:")
            or text.startswith("program_auth_failed:")
        )

    def _is_fatal_program_classification(self, classification: dict[str, Any]) -> bool:
        reasons = classification.get("reasons", []) or []
        for reason in reasons:
            if any(marker in str(reason) for marker in FATAL_PROGRAM_REASON_MARKERS):
                return True
        return False

    def validate_local_helpers(self) -> None:
        for helper in (self.args.expect_script, self.args.scp_script):
            path = Path(helper)
            if not path.exists():
                raise RuntimeError(self._helper_missing_message(helper))
            if not path.is_file():
                raise RuntimeError(self._helper_missing_message(helper))

    def remote_auth_preflight(self) -> None:
        result = self._remote_expect("echo __AUTH_OK__", timeout=30, check=False)
        text = (result.stdout or "") + (result.stderr or "")
        self._raise_if_program_blocker(text)
        if result.returncode != 0 or "__AUTH_OK__" not in text:
            raise RuntimeError(f"program_auth_failed:rk3588_ssh_preflight_unhealthy:{text.strip()}")

    def _run(
        self,
        cmd: list[str],
        *,
        timeout: int | None = None,
        capture: bool = True,
        env: dict[str, str] | None = None,
        log_path: Path | None = None,
    ) -> subprocess.CompletedProcess[str] | subprocess.Popen[str]:
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_file = log_path.open("a", encoding="utf-8")
            return subprocess.Popen(
                cmd,
                cwd=ROOT_DIR,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                env=env,
                start_new_session=True,
            )
        return subprocess.run(
            cmd,
            cwd=ROOT_DIR,
            text=True,
            capture_output=capture,
            timeout=timeout,
            env=env,
        )

    def _write_status(self, **fields: Any) -> None:
        payload = {
            "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
            **fields,
        }
        self.status_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def _relay_healthy(self) -> bool:
        url = f"http://{self.args.relay_host}:{self.args.relay_port}/v1/chat/completions"
        req = urllib.request.Request(url, method="HEAD")
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                return 200 <= getattr(resp, "status", 0) < 500
        except urllib.error.HTTPError as exc:
            return 200 <= exc.code < 500
        except PermissionError:
            # In sandboxed local runs, direct socket probes may be denied even when
            # an externally managed relay is already listening on the port.
            result = subprocess.run(
                ["lsof", "-nP", f"-iTCP:{self.args.relay_port}"],
                cwd=ROOT_DIR,
                text=True,
                capture_output=True,
            )
            return result.returncode == 0
        except Exception:
            return False

    def ensure_relay(self, *, force_restart: bool = False) -> None:
        if force_restart and self.relay_proc is not None and self.relay_proc.poll() is None:
            self.relay_proc.terminate()
            try:
                self.relay_proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.relay_proc.kill()
            self.relay_proc = None
            self.using_external_relay = False
        if self._relay_healthy():
            self.using_external_relay = self.relay_proc is None or self.relay_proc.poll() is not None
            return
        if self.relay_proc is not None and self.relay_proc.poll() is None:
            for _ in range(5):
                if self._relay_healthy():
                    self.using_external_relay = False
                    return
                time.sleep(1)
        relay_log = self.log_dir / "relay.log"
        cmd = [
            "python3",
            "-m",
            "src.analysis.openai_chat_relay",
            "--listen-host",
            self.args.relay_host,
            "--listen-port",
            str(self.args.relay_port),
            "--upstream-url",
            self.args.upstream_url,
            "--api-key",
            self.args.upstream_api_key,
            "--upstream-timeout-s",
            str(self.args.upstream_timeout_s),
        ]
        proc = self._run(cmd, log_path=relay_log)
        assert isinstance(proc, subprocess.Popen)
        self.relay_proc = proc
        self.using_external_relay = False
        for _ in range(20):
            if self._relay_healthy():
                return
            if proc.poll() is not None:
                break
            time.sleep(1)
        if self._relay_healthy():
            return
        raise RuntimeError("failed to start local relay on 127.0.0.1:18083")

    def _remote_expect(
        self, remote_cmd: str, timeout: int | None = None, *, check: bool = True
    ) -> subprocess.CompletedProcess[str]:
        try:
            result = subprocess.run(
                [self.args.expect_script, "ssh", f"{self.args.remote_user}@{self.args.remote_host}", remote_cmd],
                cwd=ROOT_DIR,
                text=True,
                capture_output=True,
                timeout=timeout,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(self._helper_missing_message(self.args.expect_script)) from exc
        text = (result.stdout or "") + (result.stderr or "")
        self._raise_if_program_blocker(text)
        if check and result.returncode != 0:
            raise RuntimeError(
                f"program_remote_command_failed:returncode={result.returncode}:output={text.strip()}"
            )
        return result

    def _remote_expect_tunnel(self) -> subprocess.Popen[str]:
        tunnel_log = self.log_dir / "reverse_tunnel.log"
        tunnel_log.parent.mkdir(parents=True, exist_ok=True)
        log_file = tunnel_log.open("a", encoding="utf-8")
        ssh_cmd = [
            "ssh",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "ServerAliveInterval=15",
            "-o",
            "ServerAliveCountMax=3",
            "-o",
            "TCPKeepAlive=yes",
            "-o",
            "ExitOnForwardFailure=yes",
            "-N",
            "-R",
            f"{self.args.remote_relay_port}:{self.args.relay_host}:{self.args.relay_port}",
            f"{self.args.remote_user}@{self.args.remote_host}",
        ]
        sshpass_path = shutil.which("sshpass")
        if sshpass_path:
            cmd = [sshpass_path, "-p", self.remote_password, *ssh_cmd]
        else:
            cmd = [self.args.expect_script, *ssh_cmd]
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        return proc

    def _remote_probe_relay(self) -> bool:
        probe = f"""python3 - <<'PY'
import socket
import urllib.error
import urllib.request

host = "127.0.0.1"
port = {self.args.remote_relay_port}
url = "http://127.0.0.1:{self.args.remote_relay_port}/v1/chat/completions"

try:
    sock = socket.create_connection((host, port), timeout=3)
    sock.close()
    print("SOCKET_OK")
except Exception as exc:
    print("SOCKET_FAIL", repr(exc))
    raise SystemExit(0)

req = urllib.request.Request(url, data=b"{{}}", headers={{"Content-Type": "application/json"}})
try:
    urllib.request.urlopen(req, timeout=10)
    print("PROBE_OK_HTTP_2XX")
except urllib.error.HTTPError as exc:
    print("PROBE_HTTP_ERROR", exc.code)
except Exception as exc:
    print("PROBE_FAIL", repr(exc))
PY"""
        result = self._remote_expect(probe, timeout=30)
        output = (result.stdout or "") + (result.stderr or "")
        if "PROBE_OK_HTTP_2XX" in output:
            return True
        if "SOCKET_OK" in output and "PROBE_HTTP_ERROR 400" in output:
            return True
        return False

    def _managed_tunnel_alive(self) -> bool:
        return self.tunnel_proc is not None and self.tunnel_proc.poll() is None

    def _stop_managed_tunnel(self) -> None:
        if not self._managed_tunnel_alive():
            self.tunnel_proc = None
            return
        assert self.tunnel_proc is not None
        self.tunnel_proc.terminate()
        try:
            self.tunnel_proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            self.tunnel_proc.kill()
        self.tunnel_proc = None

    def ensure_reverse_tunnel(self, *, force_restart: bool = False) -> None:
        self.ensure_relay(force_restart=force_restart)
        if force_restart:
            self._stop_managed_tunnel()
        if self._managed_tunnel_alive() and self._remote_probe_relay():
            return
        self._stop_managed_tunnel()
        self.tunnel_proc = self._remote_expect_tunnel()
        for _ in range(25):
            if self._remote_probe_relay():
                return
            if not self._managed_tunnel_alive():
                break
            time.sleep(1)
        raise RuntimeError(f"failed to establish reverse tunnel to remote relay port {self.args.remote_relay_port}")

    def sync_workload_file(self, workload_file: str) -> None:
        local_path = ROOT_DIR / workload_file
        remote_path = f"{self.args.remote_user}@{self.args.remote_host}:{self.args.remote_root}/{workload_file}"
        try:
            result = subprocess.run(
                [
                    self.args.scp_script,
                    "scp",
                    "-o",
                    "StrictHostKeyChecking=no",
                    str(local_path),
                    remote_path,
                ],
                cwd=ROOT_DIR,
                text=True,
                capture_output=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(self._helper_missing_message(self.args.scp_script)) from exc
        text = (result.stdout or "") + (result.stderr or "")
        self._raise_if_program_blocker(text)
        if result.returncode != 0:
            raise RuntimeError(f"failed to sync workload file {workload_file}: {text.strip()}")

    def sync_project_file(self, relative_path: str) -> None:
        local_path = ROOT_DIR / relative_path
        remote_path = f"{self.args.remote_user}@{self.args.remote_host}:{self.args.remote_root}/{relative_path}"
        try:
            result = subprocess.run(
                [
                    self.args.scp_script,
                    "scp",
                    "-o",
                    "StrictHostKeyChecking=no",
                    str(local_path),
                    remote_path,
                ],
                cwd=ROOT_DIR,
                text=True,
                capture_output=True,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(self._helper_missing_message(self.args.scp_script)) from exc
        text = (result.stdout or "") + (result.stderr or "")
        self._raise_if_program_blocker(text)
        if result.returncode != 0:
            raise RuntimeError(f"failed to sync project file {relative_path}: {text.strip()}")

    def sync_runtime_sources(self) -> None:
        for relative_path in (
            "src/bench_vision/rk3588_single_model_benchmark.py",
            "src/analysis/check_rk3588_outputs.py",
        ):
            self.sync_project_file(relative_path)

    def remote_check_output(self, output_dir: str) -> dict[str, Any]:
        remote_cmd = (
            f"cd {shquote(self.args.remote_root)} && "
            f"python3 -m src.analysis.check_rk3588_outputs --output {shquote(output_dir)}"
        )
        result = self._remote_expect(remote_cmd, timeout=120)
        text = (result.stdout or "") + (result.stderr or "")
        reports = json.loads(
            extract_last_matching_json_value(
                text,
                lambda value: isinstance(value, list)
                and bool(value)
                and isinstance(value[0], dict)
                and "output_dir" in value[0],
            )
        )
        return reports[0]

    def remote_extra_check(self, output_dir: str) -> dict[str, Any]:
        py = f"""
import csv, json
from pathlib import Path
base = Path({output_dir!r})
summary = base / "summary/sequence_results.csv"
rows = list(csv.DictReader(summary.open())) if summary.exists() else []
zeros = [r for r in rows if str(r.get("execution_success", "")).strip() in {{"0", "0.0", "False", "false"}}]
raw = base / "raw/sequence_results.jsonl"
fallback = 0
all_zero = 0
if raw.exists():
    for line in raw.open():
        obj = json.loads(line)
        if obj.get("planner_error_fallback") or "planner_error_fallback" in str(obj.get("notes", "")):
            fallback += 1
        metric = obj.get("metrics") or {{}}
        vals = [float(v) for v in metric.values() if isinstance(v, (int, float))]
        if vals and all(v == 0.0 for v in vals):
            all_zero += 1
        print(json.dumps({{"sequence_rows": len(rows), "execution_success_zero": len(zeros), "planner_error_fallback": fallback, "all_numeric_metrics_zero_rows": all_zero}}, ensure_ascii=False))
"""
        remote_cmd = f"cd {shquote(self.args.remote_root)} && python3 - <<'PY'\n{py}\nPY"
        result = self._remote_expect(remote_cmd, timeout=120)
        text = (result.stdout or "") + (result.stderr or "")
        parsed = json.loads(
            extract_last_matching_json_value(
                text,
                lambda value: isinstance(value, dict) and "sequence_rows" in value,
            )
        )
        return {
            "sequence_rows": int(parsed.get("sequence_rows", 0)),
            "execution_success_zero": int(parsed.get("execution_success_zero", 0)),
            "planner_error_fallback": int(parsed.get("planner_error_fallback", 0)),
            "all_numeric_metrics_zero_rows": int(parsed.get("all_numeric_metrics_zero_rows", 0)),
        }

    def workload_verified(self, item: dict[str, Any]) -> tuple[bool, dict[str, Any] | None]:
        try:
            report = self.remote_check_output(item["output_dir"])
        except Exception:
            return False, None
        if not report.get("ok") or report.get("warnings"):
            return False, report
        extra = self.remote_extra_check(item["output_dir"])
        if (
            extra["sequence_rows"] <= 0
            or extra["execution_success_zero"]
            or extra["planner_error_fallback"]
            or extra["all_numeric_metrics_zero_rows"]
        ):
            return False, {"report": report, "extra": extra}
        return True, {"report": report, "extra": extra}

    def remote_process_pattern(self, workload_file: str) -> str:
        # Use a bracketed leading character so pkill/pgrep do not match
        # the shell command that is currently invoking pkill/pgrep itself.
        return f"[r]k3588_single_model_benchmark.*{workload_file}"

    def remote_workload_running(self, item: dict[str, Any]) -> bool:
        pattern = self.remote_process_pattern(item["workload_file"])
        remote_cmd = f"pgrep -af {shquote(pattern)} || true"
        result = self._remote_expect(remote_cmd, timeout=30)
        text = (result.stdout or "") + (result.stderr or "")
        return "python3 -B -u -m src.bench_vision.rk3588_single_model_benchmark" in text

    def wait_existing_run(self, item: dict[str, Any]) -> None:
        self._write_status(state="running", workload_id=item["workload_id"], action="wait_existing")
        waited_s = 0
        while self.remote_workload_running(item):
            time.sleep(10)
            waited_s += 10
            self._write_status(
                state="running",
                workload_id=item["workload_id"],
                action="wait_existing",
                waited_s=waited_s,
            )

    def kill_remote_workload_processes(self, item: dict[str, Any]) -> None:
        pattern = self.remote_process_pattern(item["workload_file"])
        remote_cmd = (
            f"pkill -f {shquote(pattern)} || true; "
            f"sleep 2; "
            f"pgrep -af {shquote(pattern)} || true"
        )
        result = self._remote_expect(remote_cmd, timeout=60)
        text = ((result.stdout or "") + (result.stderr or "")).strip()
        if "python3 -B -u -m src.bench_vision.rk3588_single_model_benchmark" in text:
            raise RuntimeError(f"failed to kill remote workload processes for {item['workload_id']}: {text}")

    def build_remote_run_cmd(self, item: dict[str, Any]) -> str:
        cmd = [
            "cd",
            shquote(self.args.remote_root),
            "&&",
            "rm",
            "-rf",
            shquote(item["output_dir"]),
            "&&",
            "mkdir",
            "-p",
            shquote(str(Path(item["output_dir"]).parent)),
            "&&",
            "rm",
            "-f",
            "src/bench_vision/__pycache__/rk3588_single_model_benchmark*.pyc",
            "&&",
            "python3",
            "-B",
            "-u",
            "-m",
            "src.bench_vision.rk3588_single_model_benchmark",
            "--workload",
            shquote(item["workload_file"]),
            "--action-catalog",
            shquote(self.args.action_catalog),
            "--hardware-profile",
            shquote(self.args.hardware_profile),
            "--output-dir",
            shquote(item["output_dir"]),
            "--budget",
            str(self.args.budget),
            "--pair-repeat",
            str(self.args.pair_repeat),
            "--direct-planner-mode",
            "openai_direct",
            "--augmented-planner-mode",
            "openai_augmented",
            "--hire-planner-mode",
            self.args.hire_planner_mode,
            "--llm-model",
            shquote(self.args.llm_model),
            "--openai-api-base",
            shquote(f"http://127.0.0.1:{self.args.remote_relay_port}/v1/chat/completions"),
            "--openai-api-key",
            "dummy",
            "--planner-timeout-s",
            str(self.args.planner_timeout_s),
            "--planner-connect-timeout-s",
            str(self.args.planner_connect_timeout_s),
            "--planner-max-retries",
            str(self.args.planner_max_retries),
            "--planner-retry-backoff-s",
            str(self.args.planner_retry_backoff_s),
            "--planner-error-policy",
            "raise",
        ]
        return " ".join(cmd)

    def run_workload(self, item: dict[str, Any], attempt: int) -> None:
        self.ensure_reverse_tunnel(force_restart=attempt > 1)
        self.kill_remote_workload_processes(item)
        self.sync_runtime_sources()
        self.sync_workload_file(item["workload_file"])
        log_path = self.log_dir / f"{item['workload_id']}.attempt{attempt}.log"
        remote_cmd = self.build_remote_run_cmd(item)
        proc = self._run(
            [self.args.expect_script, "ssh", f"{self.args.remote_user}@{self.args.remote_host}", remote_cmd],
            log_path=log_path,
        )
        assert isinstance(proc, subprocess.Popen)
        relay_watchdog_interval_s = max(int(self.args.relay_watchdog_interval_s), 5)
        last_watchdog_check = 0.0
        while True:
            rc = proc.poll()
            if rc is not None:
                break
            now = time.monotonic()
            if now - last_watchdog_check >= relay_watchdog_interval_s:
                last_watchdog_check = now
                if not self._remote_probe_relay():
                    append_jsonl(
                        self.run_log,
                        {
                            "event": "relay_watchdog_recover",
                            "workload_id": item["workload_id"],
                            "attempt": attempt,
                            "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                        },
                    )
                    self.ensure_reverse_tunnel(force_restart=True)
            time.sleep(2)
        if rc != 0:
            try:
                text = log_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                text = ""
            self._raise_if_program_blocker(text)
            tail = "\n".join(text.splitlines()[-80:]).strip()
            detail = f"\nlog_tail:\n{tail}" if tail else ""
            raise RuntimeError(f"remote benchmark exited with code {rc} for {item['workload_id']}{detail}")

    def handle_workload(self, item: dict[str, Any]) -> None:
        verified, detail = self.workload_verified(item)
        if verified:
            self._write_status(state="running", workload_id=item["workload_id"], action="skip_verified")
            append_jsonl(self.run_log, {"event": "skip_verified", "workload_id": item["workload_id"], "detail": detail})
            return

        if self.remote_workload_running(item):
            if not self._remote_probe_relay():
                append_jsonl(
                    self.run_log,
                    {
                        "event": "kill_stale_existing_run",
                        "workload_id": item["workload_id"],
                        "reason": "existing_run_with_unhealthy_relay",
                    },
                )
                self.kill_remote_workload_processes(item)
            else:
                append_jsonl(self.run_log, {"event": "wait_existing", "workload_id": item["workload_id"]})
                self.wait_existing_run(item)
                verified, detail = self.workload_verified(item)
                if verified:
                    self._write_status(state="running", workload_id=item["workload_id"], action="existing_run_passed")
                    append_jsonl(self.run_log, {"event": "existing_run_passed", "workload_id": item["workload_id"], "detail": detail})
                    return

        max_attempts = self.args.max_attempts
        for attempt in range(1, max_attempts + 1):
            self._write_status(
                state="running",
                workload_id=item["workload_id"],
                attempt=attempt,
                action="run",
                attempt_state="running",
            )
            append_jsonl(self.run_log, {"event": "run_start", "workload_id": item["workload_id"], "attempt": attempt})
            try:
                self.run_workload(item, attempt)
                report = self.remote_check_output(item["output_dir"])
                extra = self.remote_extra_check(item["output_dir"])
            except Exception as exc:
                classification = self.classify_report({}, {}, str(exc))
                append_jsonl(
                    self.run_log,
                    {
                        "event": "run_exception",
                        "workload_id": item["workload_id"],
                        "attempt": attempt,
                        "error": str(exc),
                        "classification": classification,
                    },
                )
                if classification["category"] == "program" and self._is_fatal_program_classification(classification):
                    self._write_status(
                        state="blocked",
                        workload_id=item["workload_id"],
                        attempt=attempt,
                        attempt_state="blocked_program",
                        action="stop_on_program_issue",
                        last_error=str(exc),
                        classification=classification,
                    )
                    raise
                if classification["category"] == "program" and attempt < max_attempts:
                    self._write_status(
                        state="running",
                        workload_id=item["workload_id"],
                        attempt=attempt,
                        attempt_state="retrying",
                        action="auto_fix_after_exception",
                        last_error=str(exc),
                        classification=classification,
                    )
                    self.apply_fix_actions(item, self.decide_fix_actions(classification), attempt)
                    continue
                raise
            append_jsonl(
                self.run_log,
                {"event": "run_finish", "workload_id": item["workload_id"], "attempt": attempt, "report": report, "extra": extra},
            )
            classification = self.classify_report(report, extra)
            clean = (
                report.get("ok")
                and not report.get("warnings")
                and extra["sequence_rows"] > 0
                and extra["execution_success_zero"] == 0
                and extra["planner_error_fallback"] == 0
                and extra["all_numeric_metrics_zero_rows"] == 0
            )
            if clean:
                self._write_status(
                    state="running",
                    workload_id=item["workload_id"],
                    attempt=attempt,
                    attempt_state="passed",
                    action="passed",
                    classification=classification,
                )
                return
            if classification["category"] == "program" and self._is_fatal_program_classification(classification):
                self._write_status(
                    state="blocked",
                    workload_id=item["workload_id"],
                    attempt=attempt,
                    attempt_state="blocked_program",
                    action="stop_on_program_issue",
                    classification=classification,
                )
                raise RuntimeError(
                    f"fatal program issue on workload {item['workload_id']}: classification={json.dumps(classification, ensure_ascii=False)} report={json.dumps(report, ensure_ascii=False)} extra={json.dumps(extra, ensure_ascii=False)}"
                )
            if classification["category"] == "program" and attempt < max_attempts:
                self._write_status(
                    state="running",
                    workload_id=item["workload_id"],
                    attempt=attempt,
                    attempt_state="retrying",
                    action="auto_fix_and_retry",
                    classification=classification,
                )
                self.apply_fix_actions(item, self.decide_fix_actions(classification), attempt)
                continue
            if classification["category"] == "real":
                self._write_status(
                    state="running",
                    workload_id=item["workload_id"],
                    attempt=attempt,
                    attempt_state="failed_real",
                    action="record_real_failure_and_continue",
                    classification=classification,
                )
                append_jsonl(
                    self.anomaly_log,
                    {
                        "event": "workload_real_anomaly",
                        "workload_id": item["workload_id"],
                        "workload_file": item["workload_file"],
                        "output_dir": item["output_dir"],
                        "classification": classification,
                        "report": report,
                        "extra": extra,
                        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                    },
                )
                return
            raise RuntimeError(
                f"workload {item['workload_id']} failed verification: classification={json.dumps(classification, ensure_ascii=False)} report={json.dumps(report, ensure_ascii=False)} extra={json.dumps(extra, ensure_ascii=False)}"
            )

    def run_all(self) -> None:
        self._write_status(state="starting")
        try:
            self.validate_local_helpers()
            self.remote_auth_preflight()
        except Exception as exc:
            append_jsonl(
                self.anomaly_log,
                {
                    "event": "fatal_setup_error",
                    "error": str(exc),
                    "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                },
            )
            self._write_status(state="blocked", action="fatal_setup_error", error=str(exc))
            return
        for item in self.registry["workloads"]:
            try:
                self.handle_workload(item)
            except Exception as exc:
                append_jsonl(
                    self.anomaly_log,
                    {
                        "event": "workload_failed",
                        "workload_id": item["workload_id"],
                        "workload_file": item["workload_file"],
                        "output_dir": item["output_dir"],
                        "error": str(exc),
                        "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                    },
                )
                if self._is_fatal_program_blocker(exc):
                    self._write_status(
                        state="blocked",
                        workload_id=item["workload_id"],
                        action="fatal_setup_error",
                        error=str(exc),
                    )
                    break
                self._write_status(
                    state="running",
                    workload_id=item["workload_id"],
                    action="record_failure_and_continue",
                    error=str(exc),
                )
                continue
        self._write_status(state="completed")

    def shutdown(self) -> None:
        if self.args.keep_relay_tunnel_on_exit:
            append_jsonl(
                self.run_log,
                {
                    "event": "keep_relay_tunnel_on_exit",
                    "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
                },
            )
            return
        for proc in (self.tunnel_proc, self.relay_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run RK3588 30 workloads serially with relay/tunnel health checks and per-workload verification.")
    parser.add_argument("--registry", default=str(ROOT_DIR / "configs/vision_workloads/rk3588_workload_registry_risky_v2_30workloads_main15_20260514.json"))
    parser.add_argument("--action-catalog", default="configs/vision_actions/rk3588_action_catalog_risky.json")
    parser.add_argument("--hardware-profile", default="configs/hardware/hardware_profiles.jsonl")
    parser.add_argument("--remote-root", default="/path/to/transferable_llm_seq_opt")
    parser.add_argument("--remote-user", default="firefly")
    parser.add_argument("--remote-host", default="114.212.244.234")
    parser.add_argument("--relay-host", default="127.0.0.1")
    parser.add_argument("--relay-port", type=int, default=18083)
    parser.add_argument("--remote-relay-port", type=int, default=18094)
    parser.add_argument("--upstream-url", default="https://your-api-base.example/v1/chat/completions")
    parser.add_argument("--upstream-api-key", default="YOUR_API_KEY")
    parser.add_argument("--upstream-timeout-s", type=int, default=180)
    parser.add_argument("--llm-model", default="claude-haiku-4-5-20251001")
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument("--pair-repeat", type=int, default=3)
    parser.add_argument("--hire-planner-mode", default="openai_hire_plan")
    parser.add_argument("--planner-timeout-s", type=int, default=300)
    parser.add_argument("--planner-connect-timeout-s", type=int, default=30)
    parser.add_argument("--planner-max-retries", type=int, default=4)
    parser.add_argument("--planner-retry-backoff-s", type=float, default=15.0)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--expect-script", default="/tmp/rk3588_expect.exp")
    parser.add_argument("--scp-script", default="/tmp/rk3588_scp_sync.expect")
    parser.add_argument("--log-dir", default=str(ROOT_DIR / "outputs/rk3588_remote_serial_guarded"))
    parser.add_argument("--remote-password", default="")
    parser.add_argument("--relay-watchdog-interval-s", type=int, default=15)
    parser.add_argument(
        "--keep-relay-tunnel-on-exit",
        action="store_true",
        help="Leave managed local relay and reverse tunnel alive when the guard exits.",
    )
    args = parser.parse_args()

    runner = GuardedRunner(args)
    try:
        runner.run_all()
    finally:
        runner.shutdown()


if __name__ == "__main__":
    main()
