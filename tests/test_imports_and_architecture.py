from __future__ import annotations

from pathlib import Path


def test_import_entrypoints_and_configs():
    import hsv_rl
    from experiments.main_ppo import MainConfig
    from experiments.main_sac import MainConfig as SACMainConfig
    from experiments.main_smc import SMCExperimentConfig

    assert hsv_rl.__all__
    assert SMCExperimentConfig().time.control_dt == 0.005
    assert MainConfig().training.state_dim == 20
    assert MainConfig().training.action_dim == 5
    assert SACMainConfig().training.action_dim == 3


def test_runtime_code_does_not_import_old_root_packages():
    src_root = Path(__file__).resolve().parents[1] / "src" / "hsv_rl"
    offenders = []
    for path in src_root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        if "from HSV" in text or "import HSV" in text or "PPO_SMC_CA" in text:
            offenders.append(path.relative_to(src_root))
    assert offenders == []


def test_runtime_code_uses_new_rl_package_names():
    repo_root = Path(__file__).resolve().parents[1]
    offenders = []
    banned = [
        "hsv_rl.rl.trainer",
        "hsv_rl.rl.evaluator",
        "hsv_rl.rl.agent",
        "hsv_rl.rl.env",
        "hsv_rl.rl.direct_env",
        "hsv_rl.rl.sac_trainer",
        "hsv_rl.rl.sac_evaluator",
        "hsv_rl.rl.sac_agent",
        "ppo_allocation",
        "sac_direct_actor",
    ]
    for path in (repo_root / "src").rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in banned:
            if token in text:
                offenders.append(f"{path.relative_to(repo_root)}: {token}")
    assert offenders == []
