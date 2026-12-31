"""DK2 작업 두 개를 gym 에 등록합니다. train_dk2.py 가 불러옵니다.

DK2-AMP-Direct    걷기처럼 반복되는 동작. 스타일을 모방(AMP)
DK2-Track-Direct  문 차기, 투척 같은 1회 동작. 시간에 맞춰 그대로 추적(DeepMimic 방식 PPO)
"""

import importlib.util
import os
from pathlib import Path

import gymnasium as gym
import yaml


def _tasks_dir() -> Path:
    # isaaclab_tasks 를 import 하면 시뮬레이터보다 먼저 로드되어 2.x 에서 오류가 나므로 경로만 찾음
    spec = importlib.util.find_spec("isaaclab_tasks")
    if spec is None:
        raise RuntimeError("isaaclab_tasks 를 찾을 수 없습니다. Isaac Lab 의 파이썬으로 실행하세요.")
    return Path(list(spec.submodule_search_locations)[0])


IS_V3 = (_tasks_dir() / "contrib" / "humanoid_amp").is_dir()  # 3.x: contrib, 2.x: direct
_AMP_YAML = _tasks_dir() / ("contrib" if IS_V3 else "direct") / "humanoid_amp" / "agents" / "skrl_walk_amp_cfg.yaml"
# skrl 2.x 는 관측 정규화 항목 이름이 다름. 설치된 Isaac Lab 의 기본 설정을 보고 판단
IS_SKRL2 = "\n  observation_preprocessor:" in _AMP_YAML.read_text(encoding="utf-8")


def _log_name() -> str:
    return os.environ.get("DK2_LOG_NAME", "dk2")


def amp_agent_cfg() -> dict:
    """Isaac Lab 기본 AMP 설정을 읽어 로그 폴더 이름만 바꿉니다."""
    cfg = yaml.safe_load(_AMP_YAML.read_text(encoding="utf-8"))
    cfg["agent"]["experiment"]["directory"] = _log_name()
    return cfg


def track_agent_cfg() -> dict:
    """모션 추적용 PPO 설정."""

    def net():
        return [{"name": "net", "input": "OBSERVATIONS", "layers": [1024, 512], "activations": "relu"}]

    agent = {
        "class": "PPO",
        "rollouts": 16,
        "learning_epochs": 5,
        "mini_batches": 4,
        "discount_factor": 0.97,
        "lambda": 0.95,
        "learning_rate": 1.0e-4,
        "learning_rate_scheduler": "KLAdaptiveLR",
        "learning_rate_scheduler_kwargs": {"kl_threshold": 0.01},
        "value_preprocessor": "RunningStandardScaler",
        "value_preprocessor_kwargs": None,
        "grad_norm_clip": 1.0,
        "ratio_clip": 0.2,
        "value_clip": 0.2,
        "clip_predicted_values": True,
        "entropy_loss_scale": 0.0,
        "value_loss_scale": 1.0,
        "kl_threshold": 0.0,
        # 모션 끝에서 끊기는 것은 실패가 아니므로 남은 가치를 이어서 계산
        "time_limit_bootstrap": True,
        "experiment": {
            "directory": _log_name(),
            "experiment_name": "",
            "write_interval": "auto",
            "checkpoint_interval": "auto",
        },
    }
    # 관측 정규화 항목 이름이 skrl 버전마다 다름
    agent["observation_preprocessor" if IS_SKRL2 else "state_preprocessor"] = "RunningStandardScaler"
    agent["observation_preprocessor_kwargs" if IS_SKRL2 else "state_preprocessor_kwargs"] = None
    if IS_SKRL2:
        agent["state_preprocessor"] = None
        agent["state_preprocessor_kwargs"] = None
    return {
        "seed": 42,
        "models": {
            "separate": True,
            "policy": {
                "class": "GaussianMixin",
                "clip_actions": False,
                "clip_log_std": True,
                "min_log_std": -20.0,
                "max_log_std": 2.0,
                "initial_log_std": -2.0,
                "fixed_log_std": True,
                "network": net(),
                "output": "ACTIONS",
            },
            "value": {
                "class": "DeterministicMixin",
                "clip_actions": False,
                "network": net(),
                "output": "ONE",
            },
        },
        "memory": {"class": "RandomMemory", "memory_size": -1},
        "agent": agent,
        "trainer": {"class": "SequentialTrainer", "timesteps": 80000, "environment_info": "log"},
    }


gym.register(
    id="DK2-AMP-Direct",
    entry_point="dk2_env:DK2AmpEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "dk2_env_cfg:DK2AmpEnvCfg",
        "skrl_cfg_entry_point": "dk2_tasks:amp_agent_cfg",
        "skrl_amp_cfg_entry_point": "dk2_tasks:amp_agent_cfg",
    },
)
gym.register(
    id="DK2-Track-Direct",
    entry_point="dk2_env:DK2TrackEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "dk2_env_cfg:DK2TrackEnvCfg",
        "skrl_cfg_entry_point": "dk2_tasks:track_agent_cfg",
    },
)
