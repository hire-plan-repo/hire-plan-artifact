from __future__ import annotations

import importlib
import json
import sys


def main() -> None:
    modules = sys.argv[1:] or ["torch", "torchvision", "onnx", "onnxruntime"]
    result = []
    for name in modules:
        try:
            mod = importlib.import_module(name)
            result.append(
                {
                    "module": name,
                    "ok": True,
                    "version": getattr(mod, "__version__", ""),
                }
            )
        except Exception as exc:  # noqa: BLE001
            result.append(
                {
                    "module": name,
                    "ok": False,
                    "error": f"{exc.__class__.__name__}: {exc}",
                }
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
