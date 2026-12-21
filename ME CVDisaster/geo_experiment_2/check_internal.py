import json
from pathlib import Path
import sys


def main(path):
    result = json.loads(path.read_text(encoding="utf-8"))
    if not result["internal"] or not result["checkpoint_reload_verified"] or result["training_epochs"] != 10:
        raise ValueError("内部验证未完成")
    approved = result["metrics"]["R@1"] > result["base_best_r1"]
    status = "approved" if approved else "stopped"
    (path.parent / status).write_text(status, encoding="utf-8")
    print("内部验证结束", status, result["metrics"]["R@1"], result["base_best_r1"], flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
