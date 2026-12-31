"""G1 이 걷고, 멈추고, 돌고, 문을 차고, 여는 것을 한 모델로 배우는 환경.

걷기는 g1_move_env.py 와 같습니다. 행동은 make_g1_actions.py 가 만든 모션을 그대로 따라 합니다.
모든 행동이 '서 있기' 자세에서 시작하고 끝나서, 멈춘 뒤에 이어서 할 수 있습니다.
self.clip 이 -1 이면 걷기/서기, 0 이상이면 그 번호의 행동을 하는 중입니다.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from g1_move_env import G1MoveEnv
from g1_path_env import rotate
from g1_skill_env_cfg import G1SkillEnvCfg

from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_mul, wrap_to_pi

PULL = 1.5  # 기준이 로봇 쪽으로 끌려오는 빠르기(1/s)
APART = 0.30  # 기준과 로봇이 이만큼 벌어지면 기준을 로봇 쪽으로 옮김(m)


class G1SkillEnv(G1MoveEnv):
    cfg: G1SkillEnvCfg

    def _split_motion(self):
        super()._split_motion()
        z = np.load(self.cfg.action_file, allow_pickle=False)
        self.action_names = [str(n) for n in z["actions"]]
        size = [len(z[f"{n}_joint_pos"]) for n in self.action_names]

        def load(key):  # 길이가 다른 행동을 한 텐서로 (짧은 것은 마지막 자세를 반복)
            out = []
            for name in self.action_names:
                x = z[f"{name}_{key}"]
                out.append(np.concatenate([x, np.repeat(x[-1:], max(size) - len(x), 0)]))
            return torch.tensor(np.stack(out), dtype=torch.float32, device=self.device)

        self.a_joint, self.a_joint_d = load("joint_pos"), load("joint_vel")
        self.a_pos, self.a_quat = load("body_pos"), load("body_quat")
        self.a_lin, self.a_ang = load("body_lin"), load("body_ang")
        n, dev = self.num_envs, self.device
        self.a_last = torch.tensor([s - 1 for s in size], device=dev)
        self.a_contact = torch.tensor([int(z[f"{n}_contact"][0]) for n in self.action_names], device=dev)
        # 서 있는 기준 자세에서 두 발의 가운데와 골반의 방향
        still = int(self.turns.abs().argmin())
        names = [str(b) for b in np.load(self.cfg.move_file, allow_pickle=False)["body_names"]]
        self.feet = [names.index("left_ankle_roll_link"), names.index("right_ankle_roll_link")]
        self.stand_feet = self.t_pos[0, still, 0, self.feet].mean(0).view(1, 1, 3) * torch.tensor([1.0, 1.0, 0.0], device=dev)
        q = self.t_quat[0, still, 0, 0]
        self.stand_yaw = 2 * torch.atan2(q[2], q[3])
        self.clip = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.clip_f = torch.zeros(n, dtype=torch.long, device=dev)
        self.want = torch.full((n,), -1, dtype=torch.long, device=dev)  # 멈추는 대로 시작할 행동
        self.settle = torch.zeros(n, device=dev)
        self.down = torch.zeros(n, dtype=torch.bool, device=dev)  # 쓰러져 누워 있는지 (실행할 때만 씀)
        self.fresh = torch.zeros(n, dtype=torch.bool, device=dev)  # 방금 새 일을 시작했는지
        # 허리를 돌려 총을 겨누는 각도(왼쪽 +). 다리는 가던 방향 그대로
        self.twist, self.twist_speed, self.twist_goal = (torch.zeros(n, device=dev) for _ in range(3))
        self.twist_left = torch.zeros(n, device=dev)
        joints = [str(j) for j in np.load(self.cfg.move_file, allow_pickle=False)["joint_names"]]
        self.waist = joints.index("torso_joint")
        # [행동 번호 + 1][관절]: 총을 들고 있는 팔인지. 0 번은 걷기와 서기
        self.gun_arm = torch.zeros(len(self.action_names) + 1, len(joints), dtype=torch.bool, device=dev)
        free = {"open": "left", "curtain": "left", "throw": "right"}  # 총에서 손을 떼는 쪽
        for row, name in enumerate(["", *self.action_names]):
            for i, joint in enumerate(joints):
                side = joint.split("_")[0]
                self.gun_arm[row, i] = ("shoulder" in joint or "elbow" in joint) and side != free.get(name)
        self.above = [i for i, b in enumerate(names) if b == "torso_link" or "elbow" in b]
        self.push_left = torch.full((n,), self.cfg.push_time_s[1], device=dev)
        print("[DK2] 행동:", ", ".join(f"{a} {s * self.step_dt:.1f}초" for a, s in zip(self.action_names, size, strict=True)))

    # ------------------------------------------------------------------ 기준 자세

    def _reference(self, phase, pos, yaw, turn, vel) -> dict:
        ref = super()._reference(phase, pos, yaw, turn, vel)
        on = self.clip >= 0
        c, f = self.clip.clamp(min=0), self.clip_f
        q = torch.zeros(len(yaw), self.a_quat.shape[2], 4, device=self.device)
        q[..., 2], q[..., 3] = torch.sin(yaw / 2)[:, None], torch.cos(yaw / 2)[:, None]
        act = {
            "joint_pos": self.a_joint[c, f],
            "joint_vel": self.a_joint_d[c, f],
            "body_pos": pos[:, None] + rotate(yaw, self.a_pos[c, f]),
            "body_quat": quat_mul(q, self.a_quat[c, f]),
            "body_lin": rotate(yaw, self.a_lin[c, f]),
            "body_ang": rotate(yaw, self.a_ang[c, f]),
            # 걷기는 0 근처를 쓰므로 행동마다 다른 구간을 줌
            "phase": 0.2 + 0.25 * c + 0.2 * f / self.a_last[c],
        }
        ref = {k: torch.where(on.view((-1,) + (1,) * (v.dim() - 1)), act[k], v) for k, v in ref.items()}
        return self._twist_waist(ref)

    def _twist_waist(self, ref):
        """기준 자세의 허리 위쪽을 골반의 수직축으로 돌립니다."""
        if not bool((self.twist != 0).any() | (self.twist_speed != 0).any()):
            return ref
        ref = {k: v.clone() for k, v in ref.items()}
        ref["joint_pos"][:, self.waist] += self.twist
        ref["joint_vel"][:, self.waist] += self.twist_speed
        n, m = len(self.twist), len(self.above)
        base = ref["body_quat"][:, :1].expand(n, m, 4)
        up = torch.zeros(n, m, 3, device=self.device)
        up[..., 2] = 1.0
        axis = quat_apply(base, up)
        half = self.twist[:, None, None] / 2
        spin = torch.cat([axis * torch.sin(half), torch.cos(half).expand(n, m, 1)], -1)
        root = ref["body_pos"][:, :1]
        arm = quat_apply(spin, ref["body_pos"][:, self.above] - root)
        rate = axis * self.twist_speed[:, None, None]
        base_lin = ref["body_lin"][:, :1]
        ref["body_pos"][:, self.above] = root + arm
        ref["body_quat"][:, self.above] = quat_mul(spin, ref["body_quat"][:, self.above])
        moved = quat_apply(spin, ref["body_lin"][:, self.above] - base_lin)
        ref["body_lin"][:, self.above] = base_lin + moved + torch.cross(rate, arm, dim=-1)
        ref["body_ang"][:, self.above] = quat_apply(spin, ref["body_ang"][:, self.above]) + rate
        return ref

    def _advance(self):
        super()._advance()
        # 허리는 부드럽게 빨라졌다가 부드럽게 멈춤. 행동을 하기 전에는 정면으로 되돌림
        goal = torch.where((self.clip >= 0) | (self.want >= 0), 0.0, self.twist_goal)
        want = (5.0 * (goal - self.twist)).clamp(-1.6, 1.6)
        step = 9.0 * self.step_dt
        self.twist_speed = self.twist_speed + (want - self.twist_speed).clamp(-step, step)
        self.twist = self.twist + self.twist_speed * self.step_dt
        rest = (goal == 0) & (self.twist.abs() < 2e-3) & (self.twist_speed.abs() < 0.03)
        self.twist, self.twist_speed = torch.where(rest, 0.0, self.twist), torch.where(rest, 0.0, self.twist_speed)

    # ------------------------------------------------------------------ 명령

    def _anchor(self, move, turn):
        """기준이 서 있는 자리를 로봇의 두 발이 실제로 놓인 자리로 옮깁니다.

        서 있는 동안은 발을 못 옮기므로, 어긋난 채로 두면 기준이 로봇을 끌어당겨 넘어뜨립니다.
        """
        body, quat = self._robot_state()["body_pos"], self._robot_state()["body_quat"][:, 0]
        yaw = torch.atan2(
            2 * (quat[:, 3] * quat[:, 2] + quat[:, 0] * quat[:, 1]), 1 - 2 * (quat[:, 1] ** 2 + quat[:, 2] ** 2)
        )
        self.yaw = torch.where(turn, wrap_to_pi(yaw - self.stand_yaw), self.yaw)
        middle = body[:, self.feet, :2].mean(1)
        offset = rotate(self.yaw, self.stand_feet.expand(len(yaw), 1, 3))[:, 0, :2]
        pos = torch.cat([middle - offset, self.pos[:, 2:]], -1)
        self.pos = torch.where(move[:, None], pos, self.pos)

    def _stay_close(self):
        """가구에 걸리거나 해서 기준에서 벌어지면, 로봇을 옮기지 않고 기준을 로봇이 선 자리로 옮김."""
        body, q = self._robot_state()["body_pos"][:, 0], self._robot_state()["body_quat"][:, 0]
        gap = (body - self.ref["body_pos"][:, 0])[:, :2]
        far, free = gap.norm(dim=-1), (self.clip < 0) & ~self.down
        real = 2 * torch.atan2(q[:, 2], q[:, 3]) - self.stand_yaw
        off = wrap_to_pi(real - self.yaw)
        # 움직이는 동안에는 조금씩 끌어와서, 한꺼번에 옮길 일이 없게 함
        moving = free & ((self.vel > 0.05) | (self.turn.abs() > 0.1))
        pull = PULL * self.step_dt
        shift = gap * ((far - 0.06).clamp(min=0) / far.clamp(min=1e-6))[:, None] * pull
        self.pos[:, :2] = self.pos[:, :2] + torch.where(moving[:, None], shift, 0.0)
        lag = off.sign() * (off.abs() - torch.where(self.vel > 0.05, 0.08, 0.15)).clamp(min=0) * pull
        self.yaw = torch.where(moving, wrap_to_pi(self.yaw + lag), self.yaw)
        # 서 있다가 새 일을 시작할 때는 실제로 선 자리와 방향에서 출발. 서 있는데 방향이 많이 어긋났을 때도 맞춰서,
        # 덜 돌거나 더 돈 채로 다 돌았다고 여기지 않게 함 (적을 겨눌 때 총구가 영영 안 맞게 됨)
        start = free & ~moving & ((self.fresh & ((far > 0.08) | (off.abs() > 0.08))) | (off.abs() > 0.15))
        apart = (far > APART) & free | start
        if bool(apart.any()):
            self._anchor(apart, apart)

    def _run_actions(self):
        """기다리는 행동이 있으면 멈춘 뒤 시작하고, 하는 중이면 한 프레임 진행합니다. 방금 끝난 환경을 돌려줍니다."""
        busy = self.clip >= 0
        ended = busy & (self.clip_f >= self.a_last[self.clip.clamp(min=0)])
        self.clip_f = torch.where(busy & ~ended, self.clip_f + 1, self.clip_f)
        self.clip = torch.where(ended, -1, self.clip)
        still = (self.vel < 0.01) & (self.turn.abs() < 0.02) & (self.twist.abs() < 0.03)
        ready = (self.want >= 0) & ~busy & still
        self.settle = torch.where(ready, self.settle - self.step_dt, self.settle)
        go = ready & (self.settle <= 0)
        self.clip = torch.where(go, self.want, self.clip)
        self.clip_f = torch.where(go, 0, self.clip_f)
        self.want = torch.where(go, -1, self.want)
        if bool((go | ended).any()):
            # 돌고 난 뒤에는 로봇이 기준보다 덜 돌아 있을 수 있음. 방향까지 맞추지 않으면 행동이 몸을 비틀어 넘어뜨림
            self._anchor(go | ended, go | ended)
        hold = (self.clip >= 0) | (self.want >= 0) | ended
        self.vel_goal = torch.where(hold, 0.0, self.vel_goal)
        self.turn_goal = torch.where(hold, 0.0, self.turn_goal)
        return ended

    def _random_turn(self):
        c = self.cfg
        self._stay_close()
        acting = (self.clip >= 0) | (self.want >= 0)
        # 행동이 끝날 때까지는 새 명령을 뽑지 않음
        self.turn_left = torch.where(acting, 1.0, self.turn_left)
        new = self.turn_left - self.step_dt <= 0
        self.fresh = new
        super()._random_turn()
        r = torch.rand(3, self.num_envs, device=self.device)
        pick = new & (r[0] < c.action_ratio)
        self.want = torch.where(pick, (r[1] * len(self.action_names)).long(), self.want)
        self.settle = torch.where(pick, c.settle_s[0] + (c.settle_s[1] - c.settle_s[0]) * r[2], self.settle)
        if c.twist_deg > 0:
            self.twist_left = self.twist_left - self.step_dt
            t = torch.rand(3, self.num_envs, device=self.device)
            again = self.twist_left <= 0
            aim = torch.where(t[0] < 0.4, 0.0, (2 * t[1] - 1) * math.radians(c.twist_deg))
            self.twist_goal = torch.where(again, aim, self.twist_goal)
            self.twist_left = torch.where(again, 0.6 + 2.4 * t[2], self.twist_left)
        ended = self._run_actions()
        self.turn_left = torch.where(ended, 0.6 * r[2], self.turn_left)

    def _keep_hands(self, actions):
        """총을 든 팔의 행동을 0 으로. 한 손을 쓰는 동작에서는 총을 든 쪽만 막음."""
        if not self.cfg.hold_gun:
            return actions
        return actions * (~self.gun_arm[self.clip + 1])

    def _pre_physics_step(self, actions: torch.Tensor):
        actions = self._keep_hands(actions)
        super()._pre_physics_step(actions)
        if self.path is None and self.cfg.push_speed > 0:
            self._push()

    def _push(self):
        c = self.cfg
        self.push_left = self.push_left - self.step_dt
        ids = (self.push_left <= 0).nonzero().squeeze(-1)
        if len(ids) == 0:
            return
        d = self.robot.data
        vel = torch.cat([d.body_link_lin_vel_w.torch[ids, self.body_ids[0]], d.body_link_ang_vel_w.torch[ids, self.body_ids[0]]], -1)
        vel[:, :2] += (2 * torch.rand(len(ids), 2, device=self.device) - 1) * c.push_speed
        vel[:, 3:] += (2 * torch.rand(len(ids), 3, device=self.device) - 1) * c.push_spin
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=vel, env_ids=ids.int())
        wait = c.push_time_s[0] + (c.push_time_s[1] - c.push_time_s[0]) * torch.rand(self.num_envs, device=self.device)
        self.push_left = torch.where(self.push_left <= 0, wait, self.push_left)

    def _get_rewards(self) -> torch.Tensor:
        """원래 보상에, 걷거나 서 있을 때 상체가 흔들리지 않으면 주는 보상을 더합니다."""
        s, r, c = self._robot_state(), self.ref, self.cfg
        spin = (s["body_ang"][:, 1] - r["body_ang"][:, 1]).square().sum(-1)
        down = torch.zeros_like(s["body_pos"][:, 1])
        down[:, 2] = -1.0
        lean = quat_apply_inverse(s["body_quat"][:, 1], down) - quat_apply_inverse(r["body_quat"][:, 1], down)
        # 옆과 위아래 속도만 (앞으로 가는 속도는 기준을 따라가려면 바뀌어야 함)
        gap = s["body_lin"][:, 1] - r["body_lin"][:, 1]
        side = -torch.sin(self.yaw) * gap[:, 0] + torch.cos(self.yaw) * gap[:, 1]
        bounce = side.square() + gap[:, 2].square()
        steady = (
            c.rew_steady_turn * torch.exp(-spin / c.std_steady_turn**2)
            + c.rew_steady_tilt * torch.exp(-lean.square().sum(-1) / c.std_steady_tilt**2)
            + c.rew_steady_bounce * torch.exp(-bounce / c.std_steady_bounce**2)
        )
        most = c.rew_steady_turn + c.rew_steady_tilt + c.rew_steady_bounce
        return super()._get_rewards() + torch.where(self.clip >= 0, most, steady) * self.step_dt

    # ------------------------------------------------------------------ 초기화

    def _reset_idx(self, env_ids: torch.Tensor):
        super()._reset_idx(env_ids)
        if self.path is not None:
            return
        ids = torch.as_tensor(env_ids, device=self.device).long()
        if self.cfg.gain_noise > 0:
            self._vary_strength(ids)
        if self.cfg.start_bank > 0:
            ids = self._start_from_bank(ids)
        if self.cfg.start_shaken <= 0:
            return
        ids = ids[(torch.rand(len(ids), device=self.device) < self.cfg.start_shaken) & (self.clip[ids] < 0)]
        if len(ids) == 0:
            return

        def noise(size, *shape):
            return (2 * torch.rand(len(ids), *shape, device=self.device) - 1) * size

        root = self.ref["body_pos"][ids, 0] + self.scene.env_origins[ids]
        root[:, :2] += noise(0.08, 2)
        root[:, 2] += 0.01
        tilt = torch.cat([noise(0.06, 2), noise(0.12, 1), torch.ones(len(ids), 1, device=self.device)], -1)
        quat = quat_mul(tilt / tilt.norm(dim=-1, keepdim=True), self.ref["body_quat"][ids, 0])
        speed = torch.cat([self.ref["body_lin"][ids, 0] + noise(0.35, 3), self.ref["body_ang"][ids, 0] + noise(0.6, 3)], -1)
        joint_pos = self.robot.data.default_joint_pos.torch[ids].clone()
        joint_vel = torch.zeros_like(joint_pos)
        joint_pos[:, self.joint_ids] = (self.ref["joint_pos"][ids] + noise(0.12, len(self.joint_ids))).clamp(
            self.lower, self.upper
        )
        joint_vel[:, self.joint_ids] = self.ref["joint_vel"][ids] + noise(0.8, len(self.joint_ids))
        index = ids.int()
        self.robot.write_root_link_pose_to_sim_index(root_pose=torch.cat([root, quat], -1), env_ids=index)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=speed, env_ids=index)
        self.robot.write_joint_position_to_sim_index(position=joint_pos, env_ids=index)
        self.robot.write_joint_velocity_to_sim_index(velocity=joint_vel, env_ids=index)

    def _vary_strength(self, ids):
        """로봇마다 관절의 힘을 조금씩 다르게 함."""
        d = self.robot.data
        if getattr(self, "strength", None) is None:
            self.strength = d.joint_stiffness.torch.clone(), d.joint_damping.torch.clone()
        for base, write, key in zip(
            self.strength, (self.robot.write_joint_stiffness_to_sim_index, self.robot.write_joint_damping_to_sim_index),
            ("stiffness", "damping"), strict=True,
        ):  # fmt: skip
            whole = 1 + (2 * torch.rand(len(ids), 1, device=self.device) - 1) * self.cfg.gain_noise
            each = 1 + (2 * torch.rand(len(ids), base.shape[1], device=self.device) - 1) * self.cfg.gain_noise * 0.5
            write(**{key: base[ids] * whole * each}, env_ids=ids.int())

    def _start_from_bank(self, ids):
        """일부를 모아 둔 상태에서 시작하게 하고, 나머지의 번호를 돌려줌."""
        if getattr(self, "bank", None) is None:
            self.bank = {k: v.to(self.device) for k, v in torch.load(self.cfg.bank_file, weights_only=True).items()}
        use = torch.rand(len(ids), device=self.device) < self.cfg.start_bank
        rest, ids = ids[~use], ids[use]
        if len(ids) == 0:
            return rest
        pick = torch.randint(len(self.bank["pos"]), (len(ids),), device=self.device)
        s = {k: v[pick].clone() for k, v in self.bank.items()}
        move = s["pos"][:, :2].clone()
        s["pos"][:, :2] -= move
        s["root"][:, :2] -= move
        for key in ("pos", "yaw", "vel", "turn", "vel_goal", "turn_goal", "phase", "clip", "clip_f", "want", "settle",
                    "twist", "twist_speed", "twist_goal", "actions", "prev_actions"):  # fmt: skip
            value = getattr(self, key).clone()
            value[ids] = s[key].to(value.dtype)
            setattr(self, key, value)
        left = self.turn_left.clone()
        left[ids] = 0.8 * torch.rand(len(ids), device=self.device)
        self.turn_left = left
        ref = self._reference(self.phase, self.pos, self.yaw, self.turn, self.vel)
        for key in ref:
            for table in (self.ref, self.goal):
                value = table[key].clone()
                value[ids] = ref[key][ids]
                table[key] = value
        s["root"][:, :3] += self.scene.env_origins[ids]
        index = ids.int()
        self.robot.write_root_link_pose_to_sim_index(root_pose=s["root"], env_ids=index)
        self.robot.write_root_link_velocity_to_sim_index(root_velocity=s["rvel"], env_ids=index)
        self.robot.write_joint_position_to_sim_index(position=s["jp"], env_ids=index)
        self.robot.write_joint_velocity_to_sim_index(velocity=s["jv"], env_ids=index)
        return rest

    def _start_command(self, mask, vel, turn):
        r = torch.rand(3, self.num_envs, device=self.device)
        acting = (r[0] < self.cfg.start_in_action) & (self.path is None)
        clip = (r[1] * len(self.action_names)).long()
        frame = (r[2] * (self.a_last[clip] - 10)).long()
        self.clip = torch.where(mask, torch.where(acting, clip, -1), self.clip)
        self.clip_f = torch.where(mask, torch.where(acting, frame, 0), self.clip_f)
        self.want = torch.where(mask, -1, self.want)
        for name in ("twist", "twist_speed", "twist_goal", "twist_left"):
            setattr(self, name, torch.where(mask, 0.0, getattr(self, name)))
        self.settle = torch.where(mask, 0.0, self.settle)
        return torch.where(acting, 0.0, vel), torch.where(acting, 0.0, turn)
