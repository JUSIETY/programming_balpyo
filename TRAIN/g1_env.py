"""G1 이 DK2 모션을 따라 하게 하는 환경 (Isaac Lab 3.0 베타 / PhysX).

정책은 50 Hz 로 관절 목표를 냅니다. 관절 목표 = 기준 모션의 관절각 + 정책의 보정값.
보상(값은 g1_env_cfg.py)은 기준 모션과 가까울수록 크고, 크게 벗어나면 에피소드가 끝납니다.
"""

from __future__ import annotations

import os

import numpy as np
import torch
from g1_env_cfg import NUM_JOINTS, G1DK2EnvCfg

import isaaclab.sim as sim_utils
from isaaclab.assets import Articulation
from isaaclab.envs import DirectRLEnv
from isaaclab.sim.spawners.from_files import GroundPlaneCfg, spawn_ground_plane
from isaaclab.utils.math import (
    matrix_from_quat,
    quat_apply_inverse,
    quat_conjugate,
    quat_error_magnitude,
    quat_mul,
)


class G1DK2Env(DirectRLEnv):
    cfg: G1DK2EnvCfg

    def __init__(self, cfg: G1DK2EnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        if not os.path.isfile(cfg.motion_file):
            raise FileNotFoundError(f"모션 파일이 없습니다: '{cfg.motion_file}'. train_g1_dk2.py 로 실행하세요.")
        z = np.load(cfg.motion_file, allow_pickle=False)
        if abs(int(z["fps"]) * self.step_dt - 1.0) > 1e-4:
            raise ValueError("모션 fps 와 제어 주기가 다릅니다. sim.dt x decimation 이 0.02초여야 합니다.")

        def load(key):
            return torch.tensor(z[key], dtype=torch.float32, device=self.device)

        self.m_joint_pos, self.m_joint_vel = load("joint_pos"), load("joint_vel")
        self.m_body_pos, self.m_body_quat = load("body_pos_w"), load("body_quat_w_xyzw")
        self.m_body_lin, self.m_body_ang = load("body_lin_vel_w"), load("body_ang_vel_w")
        self.last_frame = len(self.m_joint_pos) - 1

        joint_names = [str(s) for s in z["joint_names"]]
        body_names = [str(s) for s in z["body_names"]]  # 첫 번째는 pelvis(루트)
        self.joint_ids, _ = self.robot.find_joints(joint_names, preserve_order=True)
        self.body_ids, _ = self.robot.find_bodies(body_names, preserve_order=True)
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.joint_ids]
        self.lower, self.upper = limits[:, 0], limits[:, 1]

        # 에피소드 안에서 지금 따라갈 모션 프레임
        self.frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.actions = torch.zeros(self.num_envs, NUM_JOINTS, device=self.device)
        self.prev_actions = torch.zeros_like(self.actions)
        self.targets = torch.zeros_like(self.actions)
        self._checked = False
        print(f"[DK2] 모션 {os.path.basename(cfg.motion_file)}: {self.last_frame * self.step_dt:.2f}초")

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        spawn_ground_plane(
            prim_path="/World/ground",
            cfg=GroundPlaneCfg(
                physics_material=sim_utils.RigidBodyMaterialCfg(
                    static_friction=1.0, dynamic_friction=1.0, restitution=0.0
                )
            ),
        )
        self.scene.clone_environments(copy_from_source=False)
        if self.device == "cpu":
            self.scene.filter_collisions(global_prim_paths=["/World/ground"])
        self.scene.articulations["robot"] = self.robot
        light = sim_utils.DomeLightCfg(intensity=2000.0, color=(0.75, 0.75, 0.75))
        light.func("/World/Light", light)

    # ------------------------------------------------------------------ 상태 읽기

    def _robot_state(self):
        d = self.robot.data
        b, j = self.body_ids, self.joint_ids
        return {
            "joint_pos": d.joint_pos.torch[:, j],
            "joint_vel": d.joint_vel.torch[:, j],
            "body_pos": d.body_link_pos_w.torch[:, b] - self.scene.env_origins[:, None],
            "body_quat": d.body_link_quat_w.torch[:, b],
            "body_lin": d.body_link_lin_vel_w.torch[:, b],
            "body_ang": d.body_link_ang_vel_w.torch[:, b],
        }

    # ------------------------------------------------------------------ 행동

    def _pre_physics_step(self, actions: torch.Tensor):
        self.prev_actions[:] = self.actions
        self.actions[:] = actions
        self.frame.add_(1).clamp_(max=self.last_frame)
        target = self.m_joint_pos[self.frame] + self.cfg.action_scale * self.actions
        self.targets = torch.clamp(target, self.lower, self.upper)

    def _apply_action(self):
        # 손가락은 목표를 주지 않으므로 기본 자세를 유지
        self.robot.set_joint_position_target_index(target=self.targets, joint_ids=self.joint_ids)

    # ------------------------------------------------------------------ 관측 / 보상 / 종료

    def _get_observations(self) -> dict:
        s = self._robot_state()
        if not self._checked:
            self._check_kinematics(s)
        root_pos, root_quat = s["body_pos"][:, 0], s["body_quat"][:, 0]
        goal = (self.frame + 1).clamp(max=self.last_frame)
        gravity = torch.zeros_like(root_pos)
        gravity[:, 2] = -1.0
        goal_rot = matrix_from_quat(quat_mul(quat_conjugate(root_quat), self.m_body_quat[goal, 0]))
        obs = torch.cat(
            [
                quat_apply_inverse(root_quat, gravity),
                quat_apply_inverse(root_quat, s["body_lin"][:, 0]),
                quat_apply_inverse(root_quat, s["body_ang"][:, 0]) * 0.25,
                s["joint_pos"] - self.m_joint_pos[goal],
                s["joint_vel"] * 0.05,
                self.actions,
                self.m_joint_pos[goal],
                self.m_joint_vel[goal] * 0.05,
                quat_apply_inverse(root_quat, self.m_body_pos[goal, 0] - root_pos),
                goal_rot[..., :2].reshape(self.num_envs, 6),
                (goal / self.last_frame).unsqueeze(-1),
            ],
            dim=-1,
        )
        return {"policy": obs}

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        s, f, c = self._robot_state(), self.frame, self.cfg
        root_err = (s["body_pos"][:, 0] - self.m_body_pos[f, 0]).norm(dim=-1)
        rot_err = quat_error_magnitude(s["body_quat"][:, 0], self.m_body_quat[f, 0])
        body_err = (s["body_pos"] - self.m_body_pos[f]).norm(dim=-1)
        failed = (
            (root_err > c.max_root_pos_error)
            | (rot_err > c.max_root_rot_error)
            | (body_err.amax(-1) > c.max_body_pos_error)
        )
        finished = (f >= self.last_frame) | (self.episode_length_buf >= self.max_episode_length - 1)
        self._failed = failed
        self.extras["log"] = {
            "DK2/root_error_m": root_err.mean(),
            "DK2/body_error_m": body_err.mean(),
            "DK2/joint_error_rad": (s["joint_pos"] - self.m_joint_pos[f]).abs().mean(),
        }
        return failed, finished & ~failed

    def _get_rewards(self) -> torch.Tensor:
        s, f, c = self._robot_state(), self.frame, self.cfg

        def track(error_sq, std):
            return torch.exp(-error_sq / std**2)

        ref_pos, ref_quat = self.m_body_pos[f], self.m_body_quat[f]
        joint = (s["joint_pos"] - self.m_joint_pos[f]).square().mean(-1)
        root = (s["body_pos"][:, 0] - ref_pos[:, 0]).square().sum(-1)
        root_rot = quat_error_magnitude(s["body_quat"][:, 0], ref_quat[:, 0]).square()
        # 팔다리 위치는 골반 기준으로 비교 (골반 위치 오차와 겹치지 않게)
        rel = s["body_pos"][:, 1:] - s["body_pos"][:, :1]
        ref_rel = ref_pos[:, 1:] - ref_pos[:, :1]
        body = (rel - ref_rel).square().sum(-1).mean(-1)
        n, b = ref_quat.shape[:2]
        rot = quat_error_magnitude(s["body_quat"].reshape(-1, 4), ref_quat.reshape(-1, 4)).view(n, b)
        lin = (s["body_lin"] - self.m_body_lin[f]).square().sum(-1).mean(-1)
        ang = (s["body_ang"] - self.m_body_ang[f]).square().sum(-1).mean(-1)
        reward = (
            c.rew_joint_pos * track(joint, c.std_joint_pos)
            + c.rew_root_pos * track(root, c.std_root_pos)
            + c.rew_root_rot * track(root_rot, c.std_root_rot)
            + c.rew_body_pos * track(body, c.std_body_pos)
            + c.rew_body_rot * track(rot.square().mean(-1), c.std_body_rot)
            + c.rew_body_lin_vel * track(lin, c.std_body_lin_vel)
            + c.rew_body_ang_vel * track(ang, c.std_body_ang_vel)
        )
        over = (self.lower - s["joint_pos"]).clamp(min=0) + (s["joint_pos"] - self.upper).clamp(min=0)
        reward = reward + c.rew_action_rate * (self.actions - self.prev_actions).square().sum(-1)
        reward = reward + c.rew_joint_limit * over.sum(-1)
        # 초당 보상으로 맞춤. 실패 벌점은 한 번만
        return reward * self.step_dt + c.rew_termination * self._failed.float() * self.step_dt * 10

    # ------------------------------------------------------------------ 초기화

    def _reset_idx(self, env_ids: torch.Tensor):
        self.robot.reset(env_ids)
        super()._reset_idx(env_ids)
        ids = torch.as_tensor(env_ids, device=self.device).long()
        n = len(ids)
        # 모션 중간의 아무 프레임에서나 시작해야 어려운 뒷부분도 고르게 배움
        if self.cfg.start_from_zero:
            f = torch.zeros(n, dtype=torch.long, device=self.device)
        else:
            f = torch.randint(0, max(self.last_frame - 10, 1), (n,), device=self.device)
        self.frame[ids] = f
        self.actions[ids] = 0.0
        self.prev_actions[ids] = 0.0

        pos = self.m_body_pos[f, 0] + self.scene.env_origins[ids]
        pos[:, 2] += 0.01
        joint_pos = self.robot.data.default_joint_pos.torch[ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.joint_ids] = self.m_joint_pos[f].clamp(self.lower, self.upper)
        joint_vel[:, self.joint_ids] = self.m_joint_vel[f]
        pose = torch.cat([pos, self.m_body_quat[f, 0]], dim=-1)
        vel = torch.cat([self.m_body_lin[f, 0], self.m_body_ang[f, 0]], dim=-1)
        self.robot.write_root_link_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=env_ids)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=env_ids)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=env_ids)

    def _check_kinematics(self, s):
        """변환기가 쓴 G1 치수와 시뮬레이터의 G1 이 같은지 시작할 때 한 번 확인합니다."""
        self._checked = True
        err = (s["body_pos"] - self.m_body_pos[self.frame]).norm(dim=-1).mean(0).max().item()
        if err > 0.04:
            print(f"[DK2] 경고: 로봇 링크 위치가 모션과 {err * 100:.1f} cm 다릅니다. G1 모델이 다를 수 있습니다.")
        else:
            print(f"[DK2] 로봇 구조 확인: 일치 (최대 {err * 100:.1f} cm)")
