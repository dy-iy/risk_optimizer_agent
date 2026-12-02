"""命令行入口：运行 Single-Agent 消融变体 LangGraph LF 迭代工作流。"""

import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True

if __package__:
    from .workflow import WorkflowConfig, run_iterations as run_workflow
else:
    from workflow import WorkflowConfig, run_iterations as run_workflow


# 常用参数集中在这里，与 benchmark/ 保持严格一致的控制变量口径。
MAX_LF_CHANGES = 5
MAX_EXAMPLES_PER_GROUP = 30
FEEDBACK_SEED = 42
LOW_COVERAGE_THRESHOLD = 0.8
DEFAULT_ACCEPTANCE_EPSILON = WorkflowConfig.acceptance_epsilon
DEFAULT_MAX_REPAIRS = WorkflowConfig.max_repair_attempts


def run_iterations(folder, current_version, rounds, *,
                   acceptance_epsilon=DEFAULT_ACCEPTANCE_EPSILON,
                   max_repair_attempts=DEFAULT_MAX_REPAIRS):
    return run_workflow(folder, current_version, rounds, config=WorkflowConfig(
        max_lf_changes=MAX_LF_CHANGES,
        max_examples_per_group=MAX_EXAMPLES_PER_GROUP,
        feedback_seed=FEEDBACK_SEED,
        low_coverage_threshold=LOW_COVERAGE_THRESHOLD,
        acceptance_epsilon=acceptance_epsilon,
        max_repair_attempts=max_repair_attempts,
    ))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--version", help="起始版本；不填写时交互询问")
    parser.add_argument("--iterations", type=int, help="追加轮数；0 表示只评价；不填写时交互询问")
    parser.add_argument("--acceptance-epsilon", type=float, default=DEFAULT_ACCEPTANCE_EPSILON,
                        help="验收要求简单投票在验证集上的 ΔQ 严格大于此值（默认 %(default)s）")
    parser.add_argument("--max-repairs", type=int, default=DEFAULT_MAX_REPAIRS,
                        help="每轮校验/执行失败后的最大修复次数（默认 %(default)s）")
    args = parser.parse_args()
    try:
        current_version = args.version if args.version is not None else input("当前版本（例如 v1）：").strip()
        rounds = args.iterations if args.iterations is not None else int(input("本次追加迭代轮数（0 表示只评价）：").strip())
        run_iterations(Path(__file__).resolve().parent, current_version, rounds,
                       acceptance_epsilon=args.acceptance_epsilon,
                       max_repair_attempts=args.max_repairs)
    except (EOFError, KeyboardInterrupt):
        print("\n已停止。", file=sys.stderr)
        raise SystemExit(1)
    except Exception as error:
        print(f"\n停止：{error}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
