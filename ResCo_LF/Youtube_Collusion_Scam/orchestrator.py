"""Youtube_Collusion_Scam 任务的 ResCo-LF 命令行入口（与 benchmark/Youtube_Collusion_Scam/orchestrator.py 同口径）。"""

from pathlib import Path
import sys

sys.dont_write_bytecode = True

RESCO_ROOT = Path(__file__).resolve().parents[1]
if str(RESCO_ROOT) not in sys.path:
    sys.path.insert(0, str(RESCO_ROOT))

from run import run_cli


if __name__ == "__main__":
    try:
        run_cli(default_dataset="Youtube_Collusion_Scam")
    except (EOFError, KeyboardInterrupt):
        print("\n已停止。", file=sys.stderr)
        raise SystemExit(1)
    except Exception as error:
        print(f"\n停止：{error}", file=sys.stderr)
        raise SystemExit(1)
