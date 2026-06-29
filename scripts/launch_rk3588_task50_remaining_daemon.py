from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT_DIR = Path(__file__).resolve().parents[1]


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def port_open(host: str, port: int, timeout_s: float = 2.0) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def relay_healthy(host: str, port: int) -> bool:
    url = f"http://{host}:{port}/v1/chat/completions"
    req = urllib.request.Request(url, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return 200 <= getattr(resp, "status", 0) < 500
    except urllib.error.HTTPError as exc:
        return 200 <= exc.code < 500
    except Exception:
        return port_open(host, port)


def read_pid(path: Path) -> int | None:
    try:
        return int(path.read_text(encoding="utf-8").strip())
    except Exception:
        return None


def process_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def find_existing_pid(markers: list[str]) -> int | None:
    result = subprocess.run(
        ["ps", "-eo", "pid,command"],
        text=True,
        capture_output=True,
        timeout=10,
    )
    if result.returncode != 0:
        return None
    self_pid = os.getpid()
    for line in result.stdout.splitlines():
        stripped = line.strip()
        if not stripped or not stripped[0].isdigit():
            continue
        pid_text, _, command = stripped.partition(" ")
        try:
            pid = int(pid_text)
        except ValueError:
            continue
        if pid == self_pid:
            continue
        if all(marker in command for marker in markers):
            return pid
    return None


def start_background(cmd: list[str], log_path: Path, pid_path: Path, env: dict[str, str]) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log_file:
        proc = subprocess.Popen(
            cmd,
            cwd=ROOT_DIR,
            stdin=subprocess.DEVNULL,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    pid_path.write_text(str(proc.pid), encoding="utf-8")
    return proc.pid


def ensure_relay(args: argparse.Namespace, env: dict[str, str], state_log: Path) -> int | None:
    pid_path = args.state_dir / "relay.pid"
    old_pid = read_pid(pid_path)
    if relay_healthy(args.relay_host, args.relay_port):
        append_jsonl(state_log, {"event": "relay_ready", "mode": "existing", "pid": old_pid})
        return old_pid
    if process_alive(old_pid):
        append_jsonl(state_log, {"event": "relay_pid_alive_but_unhealthy", "pid": old_pid})
    cmd = [
        sys.executable,
        "-m",
        "src.analysis.openai_chat_relay",
        "--listen-host",
        args.relay_host,
        "--listen-port",
        str(args.relay_port),
        "--upstream-url",
        args.upstream_url,
        "--api-key",
        args.upstream_api_key,
        "--upstream-timeout-s",
        str(args.upstream_timeout_s),
    ]
    pid = start_background(cmd, args.state_dir / "relay.daemon.log", pid_path, env)
    for _ in range(30):
        if relay_healthy(args.relay_host, args.relay_port):
            append_jsonl(state_log, {"event": "relay_ready", "mode": "started", "pid": pid})
            return pid
        time.sleep(1)
    raise RuntimeError(f"local relay failed to become healthy on {args.relay_host}:{args.relay_port}")


def remote_probe(args: argparse.Namespace, env: dict[str, str]) -> bool:
    probe = f"""python3 - <<'PY'
import socket
import urllib.error
import urllib.request

try:
    sock = socket.create_connection(("127.0.0.1", {args.remote_relay_port}), timeout=3)
    sock.close()
    print("SOCKET_OK")
except Exception as exc:
    print("SOCKET_FAIL", repr(exc))
    raise SystemExit(0)

req = urllib.request.Request(
    "http://127.0.0.1:{args.remote_relay_port}/v1/chat/completions",
    data=b"{{}}",
    headers={{"Content-Type": "application/json"}},
)
try:
    urllib.request.urlopen(req, timeout=10)
    print("HTTP_OK")
except urllib.error.HTTPError as exc:
    print("HTTP_ERR", exc.code)
except Exception as exc:
    print("HTTP_FAIL", repr(exc))
PY"""
    result = subprocess.run(
        [args.expect_script, "ssh", f"{args.remote_user}@{args.remote_host}", probe],
        cwd=ROOT_DIR,
        text=True,
        capture_output=True,
        timeout=45,
        env=env,
    )
    text = (result.stdout or "") + (result.stderr or "")
    return "SOCKET_OK" in text and ("HTTP_OK" in text or "HTTP_ERR 400" in text)


def ensure_tunnel(args: argparse.Namespace, env: dict[str, str], state_log: Path) -> int | None:
    pid_path = args.state_dir / "reverse_tunnel.pid"
    old_pid = read_pid(pid_path)
    if remote_probe(args, env):
        append_jsonl(state_log, {"event": "remote_relay_ready", "mode": "existing", "pid": old_pid})
        return old_pid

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
        f"{args.remote_relay_port}:{args.relay_host}:{args.relay_port}",
        f"{args.remote_user}@{args.remote_host}",
    ]
    sshpass = shutil_which("sshpass")
    cmd = [sshpass, "-p", args.remote_password, *ssh_cmd] if sshpass else [args.expect_script, *ssh_cmd]
    pid = start_background(cmd, args.state_dir / "reverse_tunnel.daemon.log", pid_path, env)
    for _ in range(30):
        if remote_probe(args, env):
            append_jsonl(state_log, {"event": "remote_relay_ready", "mode": "started", "pid": pid})
            return pid
        if not process_alive(pid):
            break
        time.sleep(1)
    raise RuntimeError(f"reverse tunnel failed to expose remote port {args.remote_relay_port}")


def shutil_which(name: str) -> str | None:
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / name
        if candidate.exists() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def ensure_guard(args: argparse.Namespace, env: dict[str, str], state_log: Path) -> int:
    pid_path = args.state_dir / "guard.pid"
    old_pid = read_pid(pid_path)
    if process_alive(old_pid):
        append_jsonl(state_log, {"event": "guard_ready", "mode": "existing", "pid": old_pid})
        return int(old_pid)
    discovered_pid = find_existing_pid(["src.analysis.run_rk3588_remote_serial_guarded", args.registry])
    if process_alive(discovered_pid):
        pid_path.write_text(str(discovered_pid), encoding="utf-8")
        append_jsonl(state_log, {"event": "guard_ready", "mode": "discovered", "pid": discovered_pid})
        return int(discovered_pid)
    cmd = [
        sys.executable,
        "-m",
        "src.analysis.run_rk3588_remote_serial_guarded",
        "--registry",
        args.registry,
        "--action-catalog",
        args.action_catalog,
        "--remote-root",
        args.remote_root,
        "--remote-user",
        args.remote_user,
        "--remote-host",
        args.remote_host,
        "--relay-host",
        args.relay_host,
        "--relay-port",
        str(args.relay_port),
        "--remote-relay-port",
        str(args.remote_relay_port),
        "--llm-model",
        args.llm_model,
        "--hire-planner-mode",
        args.hire_planner_mode,
        "--max-attempts",
        str(args.max_attempts),
        "--remote-password",
        args.remote_password,
        "--relay-watchdog-interval-s",
        str(args.relay_watchdog_interval_s),
        "--expect-script",
        args.expect_script,
        "--scp-script",
        args.scp_script,
        "--log-dir",
        str(args.guard_log_dir),
        "--keep-relay-tunnel-on-exit",
    ]
    pid = start_background(cmd, args.state_dir / "guard.daemon.log", pid_path, env)
    append_jsonl(state_log, {"event": "guard_ready", "mode": "started", "pid": pid})
    return pid


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch persistent RK3588 task50 remaining-workload daemon.")
    parser.add_argument("--registry", default="configs/vision_workloads/rk3588_workload_registry_task50_remaining20_retry_yolos_tiny_from3_20260608.json")
    parser.add_argument("--action-catalog", default="configs/vision_actions/rk3588_action_catalog_risky.json")
    parser.add_argument("--remote-root", default="/path/to/transferable_llm_seq_opt")
    parser.add_argument("--remote-user", default="firefly")
    parser.add_argument("--remote-host", default="114.212.244.234")
    parser.add_argument("--remote-password", default=os.environ.get("RK3588_PASSWORD", "firefly"))
    parser.add_argument("--relay-host", default="127.0.0.1")
    parser.add_argument("--relay-port", type=int, default=18083)
    parser.add_argument("--remote-relay-port", type=int, default=18094)
    parser.add_argument("--upstream-url", default="https://your-api-base.example/v1/chat/completions")
    parser.add_argument("--upstream-api-key", default=os.environ.get("OPENAI_API_KEY", "YOUR_API_KEY"))
    parser.add_argument("--upstream-timeout-s", type=int, default=180)
    parser.add_argument("--llm-model", default="claude-haiku-4-5-20251001")
    parser.add_argument("--hire-planner-mode", default="openai_hire_plan")
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument("--relay-watchdog-interval-s", type=int, default=15)
    parser.add_argument("--expect-script", default="/tmp/rk3588_expect.exp")
    parser.add_argument("--scp-script", default="/tmp/rk3588_scp_sync.expect")
    parser.add_argument("--state-dir", type=Path, default=ROOT_DIR / "outputs/rk3588_task50_remaining_daemon_state")
    parser.add_argument("--guard-log-dir", type=Path, default=ROOT_DIR / "outputs/rk3588_task50_remaining20_daemon_guarded_20260609")
    args = parser.parse_args()

    args.state_dir = args.state_dir.resolve()
    args.guard_log_dir = args.guard_log_dir.resolve()
    args.state_dir.mkdir(parents=True, exist_ok=True)
    state_log = args.state_dir / "daemon_events.jsonl"
    env = os.environ.copy()
    env["RK3588_PASSWORD"] = args.remote_password

    append_jsonl(state_log, {"event": "daemon_launcher_start", "recorded_at": time.strftime("%Y-%m-%d %H:%M:%S %z")})
    ensure_relay(args, env, state_log)
    ensure_tunnel(args, env, state_log)
    guard_pid = ensure_guard(args, env, state_log)
    status = {
        "updated_at": time.strftime("%Y-%m-%d %H:%M:%S %z"),
        "guard_pid": guard_pid,
        "state_dir": str(args.state_dir),
        "guard_log_dir": str(args.guard_log_dir),
        "registry": args.registry,
        "remote_relay": f"127.0.0.1:{args.remote_relay_port}",
    }
    (args.state_dir / "launcher_status.json").write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(status, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
