from __future__ import annotations

import subprocess

from src.common.schema import HardwareProfile


def run_remote_command(hardware: HardwareProfile, remote_cmd: str) -> tuple[int, str, str]:
    if not hardware.ssh_host or not hardware.ssh_user:
        raise ValueError("ssh_host or ssh_user is not configured")
    target = f"{hardware.ssh_user}@{hardware.ssh_host}"
    cmd = ["ssh", "-p", str(hardware.ssh_port), target, remote_cmd]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return proc.returncode, proc.stdout, proc.stderr

