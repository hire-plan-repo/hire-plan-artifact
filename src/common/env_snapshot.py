from __future__ import annotations

import platform
import subprocess


def safe_run(cmd: list[str]) -> str:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, check=False)
        return (out.stdout or out.stderr).strip()
    except Exception as exc:  # noqa: BLE001
        return f"unavailable: {exc}"


def collect_env_snapshot() -> dict:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "nvidia_smi": safe_run(["nvidia-smi"]),
        "torch_env": safe_run(
            [
                "python3",
                "-c",
                "import torch; print(getattr(torch,'__version__','na')); print(getattr(torch.version,'cuda','na')); print(torch.cuda.is_available() if hasattr(torch,'cuda') else 'na')",
            ]
        ),
        "transformers_env": safe_run(
            ["python3", "-c", "import transformers; print(transformers.__version__)"]
        ),
    }

