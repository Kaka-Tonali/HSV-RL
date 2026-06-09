from __future__ import annotations

from pathlib import Path


def test_import_entrypoints_and_configs():
    import hsv_rl
    from experiments.main_allocation_sim import AllocationExperimentConfig
    from experiments.main_ppo_allocation import MainConfig
    from experiments.main_sac_direct import MainConfig as SACMainConfig

    assert hsv_rl.__all__
    assert AllocationExperimentConfig().time.control_dt == 0.005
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
