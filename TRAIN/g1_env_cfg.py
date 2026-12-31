"""G1 + DK2 모션 추적 환경의 설정. 보상과 실패 기준은 여기서 고칩니다.

시뮬레이터가 켜지기 전에 읽히므로 환경 코드(g1_env.py)와 파일을 나눠 두었습니다.
"""

from __future__ import annotations

import os

from isaaclab_physx.physics import PhysxCfg

from isaaclab.assets import ArticulationCfg
from isaaclab.envs import DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils.configclass import configclass

from isaaclab_assets import G1_MINIMAL_CFG

NUM_JOINTS = 23


@configclass
class G1DK2EnvCfg(DirectRLEnvCfg):
    # 물리 200 Hz, 정책 50 Hz
    decimation = 4
    episode_length_s = 30.0  # 실제로는 모션이 끝나면 끝남
    action_space = NUM_JOINTS
    observation_space = 9 + 5 * NUM_JOINTS + 10
    state_space = 0
    sim: SimulationCfg = SimulationCfg(
        dt=0.005, render_interval=4, physics=PhysxCfg(gpu_max_rigid_patch_count=10 * 2**15)
    )
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=2048, env_spacing=4.0, replicate_physics=True)
    robot: ArticulationCfg = G1_MINIMAL_CFG.replace(prim_path="/World/envs/env_.*/Robot")

    motion_file: str = os.environ.get("DK2_MOTION_FILE", "")
    start_from_zero: bool = False  # True 면 항상 동작 처음부터 (재생용)
    action_scale: float = 0.5  # 정책 출력 1 이 몇 rad 인지

    # ---------------- 보상: 여기를 고치면 됨 ----------------
    # 추적 보상 = 가중치 x exp(-오차^2 / 폭^2). 폭이 작을수록 엄격함
    rew_joint_pos: float = 1.0
    rew_root_pos: float = 0.5
    rew_root_rot: float = 0.5
    rew_body_pos: float = 1.5
    rew_body_rot: float = 0.5
    rew_body_lin_vel: float = 0.5
    rew_body_ang_vel: float = 0.25
    std_joint_pos: float = 0.35  # rad (관절 평균)
    std_root_pos: float = 0.25  # m
    std_root_rot: float = 0.4  # rad
    std_body_pos: float = 0.15  # m
    std_body_rot: float = 0.5  # rad
    std_body_lin_vel: float = 1.0  # m/s
    std_body_ang_vel: float = 3.14  # rad/s
    # 벌점
    rew_action_rate: float = -0.02  # 떨림
    rew_joint_limit: float = -2.0  # 관절 한계 근접
    rew_termination: float = -5.0  # 넘어짐 또는 이탈

    # ---------------- 실패 판정 ----------------
    max_root_pos_error: float = 0.5  # m
    max_root_rot_error: float = 1.0  # rad
    max_body_pos_error: float = 0.5  # m, 추적 링크 중 최대
