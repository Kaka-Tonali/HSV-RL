from __future__ import annotations

import importlib
import sys
from collections.abc import Sequence
from pathlib import Path


EXPERIMENT_MODULES = {
    "ppo": "experiments.main_ppo",
    "sac": "experiments.main_sac",
    "smc": "experiments.main_smc",
    "td3": "experiments.main_td3",
}


def _candidate_project_roots() -> list[Path]:
    roots = [Path.cwd()]
    source_root = Path(__file__).resolve().parents[3]
    if source_root not in roots:
        roots.append(source_root)
    return roots


def _prepend_sys_path(path: Path) -> None:
    path_text = str(path)
    if path_text not in sys.path:
        sys.path.insert(0, path_text)


def _ensure_project_paths() -> None:
    for root in _candidate_project_roots():
        if (root / "experiments").is_dir():
            _prepend_sys_path(root)
        src_root = root / "src"
        if src_root.is_dir():
            _prepend_sys_path(src_root)


def _usage(program_name: str) -> str:
    choices = "|".join(sorted(EXPERIMENT_MODULES))
    return (
        "Usage:\n"
        f"  {program_name} {{{choices}}} --config CONFIG [experiment args]\n"
        f"  {program_name} {{{choices}}} --config_path CONFIG [experiment args]\n"
        f"  {program_name} --experiment {{{choices}}} [experiment args]\n\n"
        "Examples:\n"
        f"  {program_name} smc --config experiments/configs/smc/default.yaml\n"
        f"  {program_name} sac --config experiments/configs/sac/stage2.yaml\n"
        f"  {program_name} td3 --config experiments/configs/td3/residual_stage2.yaml\n"
    )


def _exit_with_error(message: str, program_name: str) -> None:
    print(f"Error: {message}", file=sys.stderr)
    print(file=sys.stderr)
    print(_usage(program_name), file=sys.stderr)
    raise SystemExit(2)


def _set_experiment(current: str | None, selected: str, program_name: str) -> str:
    if current is not None:
        _exit_with_error("experiment can only be provided once.", program_name)
    if selected not in EXPERIMENT_MODULES:
        expected = ", ".join(sorted(EXPERIMENT_MODULES))
        _exit_with_error(f"unknown experiment '{selected}'. Expected one of: {expected}.", program_name)
    return selected


def _normalize_config_alias(args: Sequence[str]) -> list[str]:
    normalized: list[str] = []
    for arg in args:
        if arg == "--config":
            normalized.append("--config_path")
        elif arg.startswith("--config="):
            normalized.append(f"--config_path={arg.split('=', 1)[1]}")
        else:
            normalized.append(arg)
    return normalized


def _extract_legacy_experiment_args(args: Sequence[str], program_name: str) -> tuple[str, list[str]]:
    experiment: str | None = None
    forwarded_args: list[str] = []
    index = 0
    parsed_args = list(args)

    while index < len(parsed_args):
        arg = parsed_args[index]
        if arg in {"--experiment", "-e"}:
            if index + 1 >= len(parsed_args):
                _exit_with_error(f"{arg} requires an experiment name.", program_name)
            experiment = _set_experiment(experiment, parsed_args[index + 1], program_name)
            index += 2
            continue
        if arg.startswith("--experiment="):
            experiment = _set_experiment(experiment, arg.split("=", 1)[1], program_name)
            index += 1
            continue
        if arg.startswith("-e="):
            experiment = _set_experiment(experiment, arg.split("=", 1)[1], program_name)
            index += 1
            continue
        forwarded_args.append(arg)
        index += 1

    if experiment is None:
        _exit_with_error("experiment is required.", program_name)
    return experiment, _normalize_config_alias(forwarded_args)


def _extract_experiment_args(args: Sequence[str], program_name: str) -> tuple[str, list[str]]:
    if not args or list(args) in (["--help"], ["-h"]):
        print(_usage(program_name))
        raise SystemExit(0)

    command = args[0]
    if command in EXPERIMENT_MODULES:
        forwarded_args = args[1:]
        if any(
            arg in {"--experiment", "-e"} or arg.startswith("--experiment=") or arg.startswith("-e=")
            for arg in forwarded_args
        ):
            _exit_with_error("do not combine positional experiment with --experiment.", program_name)
        return command, _normalize_config_alias(forwarded_args)
    if command.startswith("-"):
        return _extract_legacy_experiment_args(args, program_name)

    expected = ", ".join(sorted(EXPERIMENT_MODULES))
    _exit_with_error(f"unknown command '{command}'. Expected one of: {expected}.", program_name)


def _run_experiment(experiment: str, forwarded_args: Sequence[str], program_name: str) -> None:
    _ensure_project_paths()
    module = importlib.import_module(EXPERIMENT_MODULES[experiment])
    original_argv = sys.argv[:]
    sys.argv = [f"{program_name} {experiment}", *forwarded_args]
    try:
        module.main()
    finally:
        sys.argv = original_argv


def main(argv: Sequence[str] | None = None, program_name: str | None = None) -> None:
    display_name = program_name or Path(sys.argv[0]).name or "hsv_rl"
    experiment, forwarded_args = _extract_experiment_args(sys.argv[1:] if argv is None else argv, display_name)
    _run_experiment(experiment, forwarded_args, display_name)
