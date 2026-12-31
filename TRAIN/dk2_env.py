"""DK2 모션용 환경. Isaac Lab 기본 HumanoidAmpEnv 를 물려받습니다 (2.3.x / 3.0 베타 / 3.1 공용)."""

import torch
from dk2_env_cfg import DK2AmpEnvCfg, DK2TrackEnvCfg
from dk2_tasks import IS_V3

from isaaclab.utils.math import quat_error_magnitude

if IS_V3:
    from isaaclab_tasks.contrib.humanoid_amp.humanoid_amp_env import HumanoidAmpEnv
else:
    from isaaclab_tasks.direct.humanoid_amp.humanoid_amp_env import HumanoidAmpEnv


def _t(x):
    """3.x 의 데이터 배열은 .torch 로, 2.x 는 텐서 그대로 꺼냅니다."""
    return x if isinstance(x, torch.Tensor) else x.torch


# ------------------------------------------------------------------ AMP: 걷기, 달리기


class DK2AmpEnv(HumanoidAmpEnv):
    cfg: DK2AmpEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if not IS_V3 and not isinstance(self.robot.data.joint_pos, torch.Tensor):
            # 3.0 베타의 기본 로더는 회전값을 파일 순서(wxyz) 그대로 넘기지만 시뮬레이터는 xyzw 를 씀
            self._motion_loader.body_rotations = self._motion_loader.body_rotations[..., [1, 2, 3, 0]]
        # 앉아 걷기는 몸통이 낮으므로 넘어짐 판정 높이를 모션에 맞춰 낮춤
        lowest = self._motion_loader.body_positions[:, self.motion_ref_body_index, 2].min().item()
        self.cfg.termination_height = min(self.cfg.termination_height, 0.7 * lowest)

    def _reset_strategy_random(self, env_ids, start=False):
        root_state, dof_pos, dof_vel = super()._reset_strategy_random(env_ids, start)
        root_state[:, 2] -= 0.13  # 기본 코드는 15 cm 띄움. 변환 때 발을 바닥에 맞췄으므로 2 cm 만 남김
        return root_state, dof_pos, dof_vel


# ------------------------------------------------------------------ 추적: 문 차기, 투척, 근접


class DK2TrackEnv(DK2AmpEnv):
    cfg: DK2TrackEnvCfg

    def __init__(self, cfg, render_mode=None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self._start_time = torch.zeros(self.num_envs, device=self.device)
        self._ref = None

    # -- 기준 동작

    def _motion_time(self):
        return self._start_time + self.episode_length_buf * self.step_dt

    def _update_reference(self):
        """각 환경의 현재 시각에 해당하는 기준 자세를 가져옵니다."""
        times = self._motion_time().cpu().numpy()
        dof_pos, dof_vel, pos, quat, _, _ = self._motion_loader.sample(num_samples=self.num_envs, times=times)
        origins = self.scene.env_origins
        self._ref = {
            "dof_pos": dof_pos[:, self.motion_dof_indexes],
            "dof_vel": dof_vel[:, self.motion_dof_indexes],
            "root_pos": pos[:, self.motion_ref_body_index] + origins,
            "root_quat": quat[:, self.motion_ref_body_index],
            "key_pos": pos[:, self.motion_key_body_indexes] + origins[:, None],
        }

    # -- 행동

    def _pre_physics_step(self, actions):
        limits = _t(self.robot.data.soft_joint_pos_limits)
        target = self._ref["dof_pos"] + self.cfg.action_scale_rad * actions
        target = torch.clamp(target, limits[..., 0], limits[..., 1])
        # 부모 클래스는 target = offset + scale x action 으로 계산하므로 그 형식으로 되돌려 넘김
        super()._pre_physics_step((target - self.action_offset) / self.action_scale)

    # -- 관측 / 보상 / 종료

    def _get_observations(self):
        obs = super()._get_observations()["policy"]
        self._update_reference()  # 방금 초기화된 환경까지 반영
        root_pos = _t(self.robot.data.body_pos_w)[:, self.ref_body_index]
        phase = (self._motion_time() / self._motion_loader.duration).clamp(0.0, 1.0)
        return {"policy": torch.cat([obs, self._ref["root_pos"] - root_pos, phase[:, None]], dim=-1)}

    def _get_dones(self):
        self._update_reference()
        body_pos = _t(self.robot.data.body_pos_w)
        root_err = (body_pos[:, self.ref_body_index] - self._ref["root_pos"]).norm(dim=-1)
        key_err = (body_pos[:, self.key_body_indexes] - self._ref["key_pos"]).norm(dim=-1).amax(dim=-1)
        finished = self._motion_time() >= self._motion_loader.duration - 1e-4
        failed = (root_err > self.cfg.max_root_error) | (key_err > self.cfg.max_key_body_error)
        if not self.cfg.early_termination:
            failed = torch.zeros_like(finished)
        return failed, finished & ~failed

    def _get_rewards(self):
        data, ref = self.robot.data, self._ref
        body_pos = _t(data.body_pos_w)
        root_quat = _t(data.body_quat_w)[:, self.ref_body_index]
        pose = (_t(data.joint_pos) - ref["dof_pos"]).square().sum(-1)
        vel = (_t(data.joint_vel) - ref["dof_vel"]).square().sum(-1)
        key = (body_pos[:, self.key_body_indexes] - ref["key_pos"]).square().sum(-1).sum(-1)
        root = (body_pos[:, self.ref_body_index] - ref["root_pos"]).square().sum(-1)
        ang = quat_error_magnitude(root_quat, ref["root_quat"]).square()
        return (
            0.45 * torch.exp(-0.25 * pose)
            + 0.05 * torch.exp(-0.01 * vel)
            + 0.25 * torch.exp(-10.0 * key)
            + 0.15 * torch.exp(-10.0 * root)
            + 0.10 * torch.exp(-5.0 * ang)
        )

    # -- 초기화: 모션의 임의 시점에서 시작 (reset_strategy="random-start" 면 항상 처음부터)

    def _reset_strategy_random(self, env_ids, start=False):
        loader = self._motion_loader
        n = len(env_ids)
        latest = max(loader.duration - 0.3, 0.0)
        times = loader.sample_times(n, latest)
        if start:
            times[:] = 0.0
        self._start_time[env_ids] = torch.as_tensor(times, dtype=torch.float32, device=self.device)

        dof_pos, dof_vel, pos, quat, lin_vel, ang_vel = loader.sample(num_samples=n, times=times)
        i = self.motion_ref_body_index
        root_pos = pos[:, i] + self.scene.env_origins[env_ids]
        root_pos[:, 2] += 0.02
        root_state = torch.cat([root_pos, quat[:, i], lin_vel[:, i], ang_vel[:, i]], dim=-1)
        return root_state, dof_pos[:, self.motion_dof_indexes], dof_vel[:, self.motion_dof_indexes]
