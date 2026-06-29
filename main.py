from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


EXPERIMENT_MODULES = {
    "ppo": "experiments.main_ppo",
    "sac": "experiments.main_sac",
    "smc": "experiments.main_smc",
    "td3": "experiments.main_td3",
}


def _usage() -> str:
    choices = "|".join(sorted(EXPERIMENT_MODULES))
    return (
        "Usage:\n"
        f"  python main.py --experiment {{{choices}}} [experiment args]\n\n"
        "Examples:\n"
        "  python main.py --experiment smc --config_path experiments/configs/smc/default.yaml\n"
        "  python main.py --experiment sac --config_path experiments/configs/sac/stage2.yaml\n"
        "  python main.py --experiment td3 --config_path experiments/configs/td3/residual_stage2.yaml\n"
    )


def _exit_with_error(message: str) -> None:
    print(f"Error: {message}", file=sys.stderr)
    print(file=sys.stderr)
    print(_usage(), file=sys.stderr)
    raise SystemExit(2)


def _set_experiment(current: str | None, selected: str) -> str:
    if current is not None:
        _exit_with_error("--experiment can only be provided once.")
    if selected not in EXPERIMENT_MODULES:
        expected = ", ".join(sorted(EXPERIMENT_MODULES))
        _exit_with_error(f"unknown experiment '{selected}'. Expected one of: {expected}.")
    return selected


def _extract_experiment_args(argv: Sequence[str]) -> tuple[str, list[str]]:
    if not argv or list(argv) in (["--help"], ["-h"]):
        print(_usage())
        raise SystemExit(0)

    experiment: str | None = None
    forwarded_args: list[str] = []
    index = 0
    args = list(argv)

    while index < len(args):
        arg = args[index]
        if arg in {"--experiment", "-e"}:
            if index + 1 >= len(args):
                _exit_with_error(f"{arg} requires an experiment name.")
            experiment = _set_experiment(experiment, args[index + 1])
            index += 2
            continue
        if arg.startswith("--experiment="):
            experiment = _set_experiment(experiment, arg.split("=", 1)[1])
            index += 1
            continue
        if arg.startswith("-e="):
            experiment = _set_experiment(experiment, arg.split("=", 1)[1])
            index += 1
            continue
        forwarded_args.append(arg)
        index += 1

    if experiment is None:
        _exit_with_error("--experiment is required.")
    return experiment, forwarded_args


def _run_experiment(experiment: str, forwarded_args: Sequence[str]) -> None:
    module = importlib.import_module(EXPERIMENT_MODULES[experiment])
    original_argv = sys.argv[:]
    sys.argv = [original_argv[0], *forwarded_args]
    try:
        module.main()
    finally:
        sys.argv = original_argv


def main(argv: Sequence[str] | None = None) -> None:
    experiment, forwarded_args = _extract_experiment_args(sys.argv[1:] if argv is None else argv)
    _run_experiment(experiment, forwarded_args)


if __name__ == "__main__":
    main()
