"""DK2 계획의 할 일 목록을 변환된 맵에서 순서대로 실행하는 환경 (재생 전용).

걷기, 멈춤, 돌기, 문 차기, 문 열기는 모두 g1_skill_env.py 에서 배운 한 모델이 합니다.
여기서는 모델에게 줄 명령(속도, 회전, 행동)을 정하고, 발이나 손이 문에 닿는 순간 맵의 문을 엽니다.
적은 게임의 AI 규칙표대로 반응하고(enemy_brain.py), 맵에 심어진 트리거와 폭탄도 게임처럼 작동합니다.
"""

from __future__ import annotations

import collections
import json
import math
import os
import random
import sys
import time
import traceback
from pathlib import Path

import effects
import gameview
import numpy as np
import torch
from dk2_game import GAME, Rules, data_folder
from enemy_brain import EnemyBrains, aim_when_alert
from unit_motion import Actors
from enemy_watch import Sight, Watcher
from g1_plan_env_cfg import G1PlanEnvCfg
from g1_skill_env import G1SkillEnv
from grenades import Thrown, load_kinds
from gunfight import Arsenal, Gunfight
from map_doors import opened
from props import UNIT, Grip, along, default_weapon, matrix, quat
from plan_steps import ITEM_NAMES, describe

from isaaclab.utils.math import wrap_to_pi

WALK, TURN, HOLD, ACTION, END = range(5)
OPEN_ENOUGH = math.radians(40)  # 이만큼 열려 있으면 다시 차거나 열지 않고 지나감
TAKE_OUT = 25  # 던지기 모션에서 오른손이 허리에 닿아 수류탄을 꺼내는 프레임
GUN_HAND = {"throw": "left"}  # 한 손을 뗄 때 총을 들고 있는 손. 나머지 동작은 오른손
FINGERS = {"one": 1.0, "two": 1.0, "three": 1.1, "four": 1.1, "five": 1.1, "six": 1.1}  # 손가락을 오므리는 각도(rad)
# 문 열기는 53도, 차기는 59도까지 일부러 몸을 기울이므로 각도는 그보다 훨씬 커야 함.
# 작으면 멀쩡한 동작을 넘어진 것으로 봄
FALLEN_HEIGHT, FALLEN_TILT = 0.42, math.radians(80)  # 골반이 이보다 낮거나 몸이 이보다 기울면 넘어진 것
OFF_TURN = 0.12  # 다 돈 뒤 실제 방향이 이만큼 틀어져 있으면 더 돎(rad)
MOST_FAILS = 2  # 같은 일에서 이만큼 넘어지면 동작 없이 다음으로 넘어감
NEAR_DOOR = 1.3  # 로봇이 이 안에 있으면 적이 그 문을 열지 못함(m)
EVENTS = {
    "SEE_ENEMY": "로봇을 봄", "SEE_DOOR_OPEN": "문이 열리는 것을 봄", "HEAR_SUSPICIOUS": "소리를 들음",
    "SEE_FRIENDLY_COMBAT": "동료의 전투를 봄", "IN_BLAST_RADIUS": "폭발에 휘말림",
}  # fmt: skip
ACTIVITIES = {
    "INVESTIGATE": "살펴보러 감", "LOOK": "그쪽을 돌아봄", "ENGAGE_ENEMY": "로봇을 겨눔", "FLEE": "도망", "FLEE_VIP": "도망",
    "AVOID_RADIUS": "물러남", "EXECUTE_HOSTAGE": "로봇을 겨눔",
}  # fmt: skip
MAP_EVENTS = {
    "explosion": "폭발", "glass_broken": "유리가 깨짐", "unit_spawned": "증원 등장", "unit_armed": "적이 무기를 집음",
    "trigger": "트리거 작동", "power": "전원이 바뀜", "bomb_defused": "폭탄 해체",
}  # fmt: skip


class Expert:
    """한 동작만 배운 모델. 관측 -> 행동."""

    def __init__(self, file, device):
        d = torch.load(file, weights_only=False, map_location=device)["actor_state_dict"]
        self.mean, self.std = d["obs_normalizer._mean"], d["obs_normalizer._std"]
        self.layers = [(d[k], d[k.replace("weight", "bias")]) for k in d if k.startswith("mlp") and k.endswith("weight")]

    def __call__(self, obs):
        x = (obs - self.mean) / (self.std + 1e-2)
        for i, (weight, bias) in enumerate(self.layers):
            x = x @ weight.T + bias
            if i < len(self.layers) - 1:
                x = torch.nn.functional.elu(x)
        return x


def keep_log(file):
    """화면에 나오는 글을 파일에도 남김. (Isaac Sim 이 켜지면서 출력을 바꾸므로 켜진 뒤에 다시 연결해야 함)"""
    import builtins

    if getattr(builtins.print, "kept", False):
        return
    old, out = builtins.print, open(file, "a", encoding="utf-8", errors="replace")

    def both(*args, **kwargs):
        old(*args, **kwargs)
        if kwargs.get("file") in (None, sys.stdout, sys.stderr):
            old(*args, sep=kwargs.get("sep"), end=kwargs.get("end"), file=out, flush=True)

    def failed(kind, error, trace):
        traceback.print_exception(kind, error, trace, file=out)
        out.flush()
        sys.__excepthook__(kind, error, trace)

    both.kept = True
    builtins.print, sys.excepthook = both, failed


MUZZLE = np.array([0.73, 0.0, 0.055])  # 총의 원점에서 본 총구의 자리(m)


class G1PlanEnv(G1SkillEnv):
    cfg: G1PlanEnvCfg

    def __init__(self, cfg: G1PlanEnvCfg, render_mode: str | None = None, **kwargs):
        self.steps = json.loads(Path(cfg.steps_file).read_text(encoding="utf-8"))
        self.world = None
        self.film, self.effects, self._depth = None, None, None
        self.happened, self._feet = [], None  # 영상의 효과와 소리에 쓸 일들
        if cfg.record_folder:
            render_mode = "rgb_array"  # 녹화용 카메라를 만들게 함
            Path(cfg.record_folder).mkdir(parents=True, exist_ok=True)
            keep_log(Path(cfg.record_folder) / "last_run.txt")
        self._add_map(cfg)
        if cfg.record_folder:
            height, self.follow = gameview.camera(self.manifest["size"])
            cfg.viewer.eye, cfg.viewer.lookat, cfg.viewer.origin_type = (0.0, -0.02, height), (0.0, 0.0, 0.0), "world"
            if cfg.video_recorder is not None:
                cfg.video_recorder.window_width, cfg.video_recorder.window_height = gameview.SIZE
        super().__init__(cfg, render_mode, **kwargs)
        self._load_steps()
        self._make_world()
        sight = Sight(self.manifest)
        self.watchers = [Watcher(sight, cfg.fov_deg) for _ in range(self.num_envs)]
        self.brains, self.fights, units = [], [], getattr(self.world, "units", None)
        self.enemy_rate, self._shots = 1.0, None
        self.dead = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)  # 총에 맞아 쓰러진 환경
        if units is not None and cfg.game_folder:
            rules = Rules(cfg.game_folder)
            self._slow_down(units, rules)
            self._guard_doors(units)
            aim_when_alert(units)
            self.brains = [EnemyBrains(self.world, env, sight, rules, through_walls=cfg.hear_through_walls) for env in range(self.num_envs)]
        if units is not None and cfg.fight:
            data = data_folder(cfg.game_folder or GAME)
            arsenal, weapon = Arsenal(data), cfg.weapon or default_weapon(data)
            for env in range(self.num_envs):
                brain = self.brains[env] if self.brains else None
                self.fights.append(Gunfight(arsenal, units, brain, env, self.watchers[env], weapon, UNIT))
            print(f"[DK2] 교전: {self.fights[0].robot.gun.name}, 게임의 총 규칙대로 쏘고 맞음")
        self.actors = None  # 게임 애니메이션으로 움직이는 적들의 모습
        if units is not None and self.manifest.get("motion"):
            wall = lambda a, b: bool(sight.walls_block(np.array([*a, 0.6]), np.array([[*b, 0.6]]))[0])  # noqa: E731
            self.actors = Actors(self.manifest, units, 0, self.brains[0] if self.brains else None, self.fights[0] if self.fights else None, wall)
            if os.environ.get("DK2_SIMPLE_ENEMIES"):
                self._old_look()
        self.kinds = load_kinds(data_folder(cfg.game_folder or GAME)) if any(s.get("item") for s in self.steps) else {}
        self.thrown = [[] for _ in range(self.num_envs)]  # 날아가는 중인 투척물
        self._balls = None
        self._gun = None
        self._ready_hands()
        folder = Path(cfg.expert_folder) if cfg.expert_folder else None
        self.experts = {f.stem: Expert(f, self.device) for f in sorted(folder.glob("*.pt"))} if folder else {}
        if self.experts:
            print("[DK2] 전문가 모델을 쓰는 동작:", ", ".join(self.experts))
        self.seen = None  # 마지막 관측
        self.frames, self.after = 0, 0
        self.recent = collections.deque(maxlen=100)
        if cfg.record_folder:
            from record import Recorder

            self.film, self.clock = Recorder(cfg.record_folder, minutes=cfg.record_minutes), time.time()
            self.overlay = gameview.Overlay(sight, self.manifest["size"], cfg.viewer.eye[2], cfg.fov_deg)
            print(f"[DK2] 녹화 중: {self.film.file}")
            try:
                self.effects = effects.Effects(data_folder(cfg.game_folder or GAME), wall=effects.wall_finder(sight))
                print("[DK2] 총구 화염, 궤적, 피, 폭발, 소리는 게임의 것을 씀")
            except Exception as e:  # 효과만 없을 뿐이므로 계속함
                print(f"[DK2] 게임의 효과를 읽지 못해 효과 없이 찍습니다: {type(e).__name__}: {e}")
        self.known = set(cfg.known_actions.split(","))
        self.look = torch.full((self.num_envs,), float("nan"), device=self.device)  # 응시할 방향. nan 이면 없음

    # ------------------------------------------------------------------ 맵

    def _add_map(self, cfg):
        """장면이 만들어지기 전에 맵과 로봇을 장면 설정에 넣습니다."""
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "DK2_IsaacLab_interactive"))
        import isaaclab.utils
        from dk2.runtime import add_map_to_scene_cfg, load_manifest

        # isaaclab.utils.configclass 는 불러온 순서에 따라 함수가 아니라 파일(모듈)일 수 있음. 맵 코드는 함수를 기대함
        isaaclab.utils.configclass = getattr(isaaclab.utils.configclass, "configclass", isaaclab.utils.configclass)
        self.manifest = load_manifest(cfg.map_file)
        self.doors = {i["id"]: i for i in self.manifest["items"] if i["kind"] == "door"}
        cfg.scene.env_spacing = max(self.manifest["size"]) + 12.0
        add_map_to_scene_cfg(cfg.scene, self.manifest)
        cfg.scene.robot = cfg.robot
        # 맵 바닥에는 마찰 설정이 없으므로 학습 때와 같은 값을 기본값으로
        cfg.sim.physics_material.static_friction = 1.0
        cfg.sim.physics_material.dynamic_friction = 1.0

    def _setup_scene(self):
        import isaaclab.sim as sim_utils

        self.robot = self.scene["robot"]
        light = sim_utils.DomeLightCfg(intensity=900.0, color=(0.86, 0.93, 1.0))
        light.func("/World/Light", light)
        sun = sim_utils.DistantLightCfg(intensity=1500.0, angle=1.0, color=(1.0, 0.95, 0.86))
        sun.func("/World/Sun", sun)
        self._robot_colliders()

    def _robot_colliders(self):
        """로봇의 충돌 부품을 출력하고, 설정에 따라 팔의 충돌을 끕니다."""
        from pxr import Usd, UsdPhysics

        arm = ("shoulder", "elbow", "wrist", "hand", "zero", "one", "two", "three", "four", "five", "six")
        root = self.scene.stage.GetPrimAtPath("/World/envs/env_0/Robot")
        names, off = set(), set()
        for link in root.GetChildren():
            parts = Usd.PrimRange(link, Usd.TraverseInstanceProxies())
            if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in parts):
                continue
            names.add(link.GetName())
            if self.cfg.arm_collision or not any(a in link.GetName() for a in arm):
                continue
            off.add(link.GetName())
            # 여러 로봇이 나눠 쓰는 부품(인스턴스)은 고칠 수 없으므로 먼저 풀어 줌
            while shared := [p for p in Usd.PrimRange(link) if p.IsInstance()]:
                for p in shared:
                    p.SetInstanceable(False)
            for p in list(Usd.PrimRange(link)):
                if p.HasAPI(UsdPhysics.CollisionAPI):
                    UsdPhysics.CollisionAPI(p).CreateCollisionEnabledAttr().Set(False)
        print("[DK2] 로봇 충돌 부품:", ", ".join(sorted(names)) or "없음")
        if off:
            print("[DK2] 팔 충돌 끔:", ", ".join(sorted(off)))

    def _make_world(self):
        from dk2.runtime import DK2World

        self.world = DK2World(self.scene, self.manifest)
        self.world.scripted = self.cfg.map_events

    def _touch_door(self, env, door, name):
        """발이나 손이 문에 닿은 순간. 로봇 반대쪽으로 열림."""
        body = self.robot.data.body_link_pos_w.torch[env, self.body_ids[0]]
        item = self.doors[door]
        local = (body - self.scene.env_origins[env]).tolist()
        side = sum((a - b) * n for a, b, n in zip(local, item["pos"], item["normal"], strict=True))
        _, deg = opened(item, side)
        amount = math.radians(deg) / abs(item["joints"][0]["open"])
        if name.startswith("kick"):
            self.world.breach(door, [env], agent_pos=body)
            self.world._drive(door, amount, [env], agent_pos=body)
        elif not self.world.open(door, amount, [env], agent_pos=body):
            print(f"[DK2] {door}번 문은 잠겨 있어서 열지 못했습니다")
            return
        if self.brains:
            screens = self.watchers[env].sight.screens(self._door_state(env))
            self.brains[env].door_opened(tuple(item["pos"][:2]), name.startswith("kick"), screens)

    def _slow_down(self, units, rules):
        """적이 움직이는 시간을 늦춤. 로봇과 물리는 그대로."""
        self.enemy_rate = self.cfg.enemy_speed or min(self.cfg.walk_speed / rules.agent_speed, 1.0)
        step = units.step
        units.step = lambda dt: step(dt * self.enemy_rate)
        print(f"[DK2] 적의 시간: 게임의 {self.enemy_rate:.2f}배 (로봇 {self.cfg.walk_speed}, 게임 요원 {rules.agent_speed} m/s)")

    def _guard_doors(self, units):
        """적은 실제로 지나갈 닫힌 문만 엶. 로봇이 바로 앞에 있는 문은 열지 못하고 기다림.

        (맵 변환기의 원래 코드는 옆을 지나가기만 해도 문을 열고, 이미 열린 문을 반대쪽으로 다시 젖혔음)
        """

        def doors(env, s, way):
            here, goal = np.array(s["pos"][:2]), np.array(s["legs"][0][:2])
            for it in units.doors:
                center, normal = np.array(it["pos"][:2]), np.array(it["normal"][:2])
                a, b = (here - center) @ normal, (goal - center) @ normal
                if a * b >= 0 or abs(a) > 0.9:
                    continue  # 문을 지나지 않거나 아직 멂
                cross = here + (goal - here) * a / (a - b) - center
                if np.linalg.norm(cross) > it["width"] / 2 + 0.1:
                    continue  # 문이 아니라 옆을 지남
                if abs(self._door_state(env)(it["id"])) > OPEN_ENOUGH or self.world.is_locked(it["id"], env):
                    continue
                robot = self._robot_state()["body_pos"][env, 0, :2].cpu().numpy()
                if np.linalg.norm(robot - center) < NEAR_DOOR:
                    s["wait"] = 0.3
                    return
                at = torch.tensor([*here, 1.0], dtype=torch.float32, device=self.device) + self.scene.env_origins[env]
                self.world.open(it["id"], 1.0, [env], agent_pos=at)

        units._doors = doors

    def _is_open(self, env, number):
        """문이나 커튼이 이미 지나갈 만큼 열려 있는지."""
        value = abs(self._door_state(env)(number))
        return value > (OPEN_ENOUGH if number in self.doors else 0.6)

    def _swing_wide(self, env, number):
        """반쯤 열린 문을 열린 쪽으로 끝까지 밀어 둠."""
        item, value = self.doors[number], self._door_state(env)(number)
        away, deg = opened(item, -1 if value > 0 else 1)
        spot = [a - away * n for a, n in zip(item["pos"], item["normal"], strict=True)]
        at = torch.tensor(spot, dtype=torch.float32, device=self.device) + self.scene.env_origins[env]
        self.world._drive(number, math.radians(deg) / abs(item["joints"][0]["open"]), [env], agent_pos=at)

    def _skip_open_doors(self):
        """문 앞에 섰는데 문이 이미 열려 있으면(적이 열고 나왔거나 전에 연 문) 차거나 열지 않고 다음 일로 갑니다."""
        for env in self.fresh.nonzero().squeeze(-1).tolist():
            k = int(self.now[env])
            while k < len(self.steps) and "if_shut" in self.steps[k] and self._is_open(env, self.steps[k]["if_shut"]):
                number = self.steps[k]["if_shut"]
                if self.steps[k]["do"] == "action":
                    if number in self.doors:
                        self._swing_wide(env, number)
                    if env == 0:
                        print(f"[DK2] {number}번은 이미 열려 있어서 건너뜀")
                k += 1
            while k < len(self.steps) and self.steps[k]["do"] == "action" and self.steps[k]["name"] not in self.known:
                if env == 0:
                    print(f"[DK2] {describe(self.steps[k])}: 모델이 아직 안 배운 동작이라 결과만 처리함")
                self._do_effect(env, self.steps[k])
                k += 1
            self.now[env] = k

    def _do_effect(self, env, step):
        """행동의 결과: 던진 것이 날아가거나, 커튼이나 문이 열림."""
        if step["name"] == "throw":
            self._throw(env, step)
            self._sound(env, "grenade_use")
        elif step["name"] == "curtain":
            self._sound(env, "curtain_break", 0.5)
            self.world.open(step["door"], 1.0, [env])
        else:
            self._sound(env, "door_kick" if step["name"].startswith("kick") else "door_open")
            self._touch_door(env, step["door"], step["name"])

    def _sound(self, env, name, volume=0.8):
        if env == 0:
            self.happened.append(dict(kind="sound", name=name, volume=volume))

    def _footsteps(self):
        """발을 디딜 때마다 발소리."""
        high = self._robot_state()["body_pos"][0, self.feet, 2]
        up = self._feet if self._feet is not None else torch.zeros(2, dtype=torch.bool, device=self.device)
        down = up & (high < 0.055)
        if bool(down.any()):
            self._sound(0, "step_interior_short", 0.35)
        self._feet = (up | (high > 0.075)) & ~down

    def _give_up(self, env):
        """같은 일에서 계속 넘어지면(아직 못 배운 동작이거나 자리가 나쁠 때) 결과만 처리하고 다음 일로."""
        k = int(self.now[env])
        if k >= len(self.steps):
            return
        step = self.steps[k]
        if step["do"] == "action":
            self._do_effect(env, step)
        self.now[env], self.fresh[env], self.fails[env] = k + 1, True, 0
        if env == 0:
            what = describe(step) if step["do"] == "action" else "이 일"
            print(f"[DK2] {k + 1}번째 일을 {MOST_FAILS}번 실패해서 동작 없이 넘어감: {what}")

    # ------------------------------------------------------------------ 투척

    def _throw(self, env, step):
        """손에서 놓는 순간. 오른손 끝에서 날아가기 시작합니다."""
        hand = Grip.palm("right", self._hands(env)[0])
        self.thrown[env].append(Thrown(step["item"], self.kinds[step["item"]], hand, step["through"], step["land"]))
        if env == 0:
            print(f"[DK2] {ITEM_NAMES[step['item']]} 던짐")

    def _fly(self):
        """던진 것들을 움직이고, 터지면 효과를 줍니다."""
        for env, flying in enumerate(self.thrown):
            for t in flying:
                if not t.step(self.step_dt):
                    continue
                at = t.points[-1]
                if env == 0:
                    self.happened.append(dict(kind="boom", item=t.item, pos=np.array(at)))
                if t.item == "frag":  # 근처의 유리를 깸
                    for item in self.manifest["items"]:
                        if item.get("breakable") and math.dist(item["pos"][:2], at[:2]) < t.kind.rings[1][0]:
                            self.world.break_glass(item["id"], [env])
                hit = self.brains[env].blast(t) if self.brains else []
                if env == 0:
                    names = [f"{self.world.units.units[k]['template']}({k}번) {what}" for k, what in hit]
                    print(f"[DK2] {ITEM_NAMES[t.item]} 터짐: {', '.join(names) or '맞은 적 없음'}")
            self.thrown[env] = [t for t in flying if not t.gone]

    # ------------------------------------------------------------------ 손에 든 소품

    def _ready_hands(self):
        """게임 소품을 준비하고, 손가락을 오므려 쥐게 합니다."""
        file = Path(self.cfg.props_file) if self.cfg.props_file else None
        self.props = json.loads(file.read_text(encoding="utf-8")) if file and file.is_file() else {}
        names = [str(b) for b in np.load(self.cfg.move_file, allow_pickle=False)["body_names"]]
        self.arms = [names.index("right_elbow_roll_link"), names.index("left_elbow_roll_link")]
        still = int(self.turns.abs().argmin())
        pos, rot = self.t_pos[0, still, 0].cpu().numpy(), self.t_quat[0, still, 0].cpu().numpy()
        self.grip = Grip(*((pos[i], matrix(rot[i])) for i in self.arms), np.array([1.0, 0.0, 0.0]))
        wanted = [f"{side}_{finger}_joint" for side in ("right", "left") for finger in FINGERS]
        have = [n for n in wanted if n in self.robot.joint_names] if self.props else []
        self.finger_ids = self.robot.find_joints(have, preserve_order=True)[0] if have else []
        if not have:
            return
        limits = self.robot.data.soft_joint_pos_limits.torch[0, self.finger_ids]
        bend = torch.tensor([FINGERS[n.split("_")[1]] for n in have], device=self.device)
        bend = torch.where(limits[:, 1].abs() >= limits[:, 0].abs(), bend, -bend)  # 왼손과 오른손은 굽는 방향이 반대
        self.finger_closed = bend.clamp(limits[:, 0], limits[:, 1])
        self.finger_right = torch.tensor([n.startswith("right") for n in have], device=self.device)

    def _apply_action(self):
        super()._apply_action()
        if not self.finger_ids:
            return
        # 던지는 순간에만 오른손을 폄
        c = self.clip.clamp(min=0)
        throwing = self.clip == self.action_names.index("throw")
        after = self.clip_f - self.a_contact[c]
        let_go = throwing & (after >= 0) & (after < 25)
        target = torch.where(let_go[:, None] & self.finger_right, 0.0, self.finger_closed)
        self.robot.set_joint_position_target_index(target=target, joint_ids=self.finger_ids)

    def _hands(self, env):
        """[오른팔, 왼팔] 끝 링크의 (위치, 회전 행렬)."""
        s = self._robot_state()
        return [(s["body_pos"][env, i].cpu().numpy(), matrix(s["body_quat"][env, i].cpu().numpy())) for i in self.arms]

    def _held(self, env):
        """지금 오른손에 쥐고 있는 투척물의 이름. 없으면 None."""
        c, k = int(self.clip[env]), int(self.now[env])
        if c < 0 or self.action_names[c] != "throw" or k >= len(self.steps):
            return None
        ready = TAKE_OUT <= int(self.clip_f[env]) < int(self.a_contact[c])
        return self.steps[k].get("item") if ready and int(self.touched[env]) != k else None

    def _draw_gun(self):
        if "gun" not in self.props:
            return
        if self._gun is None:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            gun = {"gun": sim_utils.UsdFileCfg(usd_path=self.props["gun"])}
            self._gun = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/World/Visuals/gun", markers=gun))
        spots, turns = [], []
        for env in range(self.num_envs):
            c = int(self.clip[env])
            keep = GUN_HAND.get(self.action_names[c], "right") if c >= 0 else "right"
            spot, turn = self.grip.place(*self._hands(env), keep)
            spots.append(spot + self.scene.env_origins[env].cpu().numpy())
            turns.append(quat(turn))
        self._gun.visualize(
            translations=torch.tensor(np.array(spots), dtype=torch.float32, device=self.device),
            orientations=torch.tensor(np.array(turns), dtype=torch.float32, device=self.device),
        )

    def _draw(self, goal):
        if not self.cfg.record_folder:  # 영상에는 길과 기준 위치의 점을 넣지 않음
            super()._draw(goal)
        if getattr(self, "grip", None) is None:
            return  # 아직 만드는 중
        self._draw_gun()
        self._draw_shots()
        if not any(s.get("item") for s in self.steps):
            return
        if getattr(self, "_balls", None) is None:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            def shape(item, color):
                if item in self.props:
                    return sim_utils.UsdFileCfg(usd_path=self.props[item])
                return ball(0.05, color)

            def ball(radius, color, opacity=1.0):
                look = sim_utils.PreviewSurfaceCfg(diffuse_color=color, emissive_color=color, opacity=opacity)
                return sim_utils.SphereCfg(radius=radius, visual_material=look)

            self._balls = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/World/Visuals/thrown", markers={
                "frag": shape("frag", (0.15, 0.3, 0.1)), "flash": shape("flash", (0.7, 0.7, 0.7)),
                "frag_boom": ball(1.0, (1.0, 0.45, 0.1), 0.5), "flash_boom": ball(1.0, (1.0, 1.0, 0.9), 0.6),
            }))  # fmt: skip
        places, index, sizes, turns = [], [], [], []
        for env, flying in enumerate(getattr(self, "thrown", [])):
            origin = self.scene.env_origins[env].cpu().numpy()
            item = self._held(env) if "frag" in self.props else None
            if item:
                right = self._hands(env)[0]
                places.append(Grip.palm("right", right) + origin)
                index.append(0 if item == "frag" else 1)
                sizes.append(1.0)
                turns.append(quat(right[1]))
            for t in flying:
                a = 0.0 if t.done or t.time > t.at[-1] else 6.0 * t.time  # 빙글빙글 돌며 날아감
                turns.append(np.array([math.sin(a), 0.0, 0.0, math.cos(a)]))
                places.append(t.where() + origin)
                index.append((0 if t.item == "frag" else 1) + (2 if t.done else 0))
                sizes.append(t.kind.rings[1][0] if t.done else 1.0)
        if not places:  # 그릴 것이 없으면 땅속에 하나 숨겨 둠
            places, index, sizes, turns = [np.array([0.0, 0.0, -50.0])], [0], [1.0], [np.array([0.0, 0.0, 0.0, 1.0])]
        self._balls.visualize(
            translations=torch.tensor(np.array(places), dtype=torch.float32, device=self.device),
            orientations=torch.tensor(np.array(turns), dtype=torch.float32, device=self.device),
            scales=torch.tensor([[s] * 3 for s in sizes], dtype=torch.float32, device=self.device),
            marker_indices=index,
        )

    # ------------------------------------------------------------------ 적 응시

    def _door_state(self, env):
        """문은 열린 각도(rad), 커튼은 열린 정도(0~1)를 돌려주는 함수."""
        w = self.world

        def of(number):
            item = w.items[number]
            if item["kind"] == "door" and len(w._idx[number]) == 1:
                return float(w.arts[item["articulation"]].data.joint_pos.torch[env, w._idx[number][0]])
            return float(w.openness(number)[env])

        return of

    def _combat(self):
        """적을 보면 게임의 규칙대로 겨누고 쏩니다. 겨눌 방향을 정하고, 몸을 돌려야 할 때만 하던 일을 멈춥니다."""
        units = getattr(self.world, "units", None)
        if units is None:
            return
        if self.cfg.enemies_move:
            self._wander(units)
        self._think()
        if not self.fights:
            return
        state = self._robot_state()
        body, quat = state["body_pos"][:, 0, :2].cpu().numpy(), state["body_quat"][:, 0].cpu().numpy()
        yaw = 2 * np.arctan2(quat[:, 2], quat[:, 3]) - float(self.stand_yaw) + self.twist.cpu().numpy()
        for env in range(self.num_envs):  # 두 손으로 들고 있으면 실제 총구가 향하는 방향
            if int(self.clip[env]) < 0:
                barrel = self.grip.place(*self._hands(env), "right")[1][:, 0]
                yaw[env] = math.atan2(barrel[1], barrel[0])
        busy = ((self.clip >= 0) | (self.want >= 0) | (self.rest > 0)).tolist()
        walking = (self.s_kind[self.now] == WALK).tolist()
        most, look, twist = math.radians(self.cfg.aim_deg), [], []
        for env, fight in enumerate(self.fights):
            aim = fight.step(self.step_dt, self.enemy_rate, body[env], float(yaw[env]), busy[env], lambda e=env: self._screens(e))
            side = None if aim is None else (aim - float(self.yaw[env]) + math.pi) % (2 * math.pi) - math.pi
            # 경계에서 멈췄다 걸었다 하지 않게, 멈춰서 돌기 시작했으면 넉넉히 들어올 때까지 돌고, 걷는 중이면 조금 넘어도 계속 걸음
            stopped = not math.isnan(float(self.look[env]))
            limit = most * (0.6 if stopped else 1.15)
            on_the_move = side is not None and walking[env] and abs(side) <= limit
            look.append(float("nan") if aim is None or on_the_move else aim)
            twist.append(0.0 if side is None else max(-most, min(most, side)))  # 몸을 돌릴 때도 상체가 먼저 향함
            log, fight.log = fight.log, []
            shots, fight.happened = fight.happened, []
            if env == 0:
                for e in shots:
                    if e.get("who") == "robot":  # 실제로 그려지는 총의 총구에서 나가게
                        spot, turn = self.grip.place(*self._hands(0), "right")
                        e["muzzle"], e["yaw"] = spot + turn @ MUZZLE, math.atan2(turn[1, 0], turn[0, 0])
                    elif "who" in e and self.actors is not None and (spot := self.actors.muzzle(e["who"])):
                        e["muzzle"], e["yaw"] = spot
                self.happened += shots
                for line in log:
                    print("[DK2]", line)
            if fight.robot.health <= 0 and self.cfg.can_die:
                self.dead[env] = True
        self.look = torch.tensor(look, dtype=torch.float32, device=self.device)
        self.twist_goal = torch.tensor(twist, dtype=torch.float32, device=self.device)

    def _draw_shots(self):
        """날아가는 탄을 짧은 선으로 그립니다."""
        if not self.fights or self.effects is not None:  # 게임의 효과를 쓰면 영상에 덧그림
            return
        if self._shots is None:
            import isaaclab.sim as sim_utils
            from isaaclab.markers import VisualizationMarkers, VisualizationMarkersCfg

            glow = sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.8, 0.3), emissive_color=(1.0, 0.7, 0.2))
            line = sim_utils.CuboidCfg(size=(1.0, 0.012, 0.012), visual_material=glow)
            self._shots = VisualizationMarkers(VisualizationMarkersCfg(prim_path="/World/Visuals/shots", markers={"line": line}))
        places, turns, sizes = [], [], []
        for env, fight in enumerate(self.fights):
            origin = self.scene.env_origins[env].cpu().numpy()
            for a, b, _ in fight.lines:
                places.append((a + b) / 2 + origin)
                turns.append(quat(along(b - a, np.array([0.0, 0, 1]))))
                sizes.append([float(np.linalg.norm(b - a)), 1.0, 1.0])
        if not places:
            places, turns, sizes = [np.array([0.0, 0.0, -50.0])], [np.array([0.0, 0.0, 0.0, 1.0])], [[0.01, 1.0, 1.0]]
        self._shots.visualize(
            translations=torch.tensor(np.array(places), dtype=torch.float32, device=self.device),
            orientations=torch.tensor(np.array(turns), dtype=torch.float32, device=self.device),
            scales=torch.tensor(sizes, dtype=torch.float32, device=self.device),
        )

    def _think(self):
        """적들이 로봇을 보거나 소리를 듣고 게임의 규칙대로 움직입니다."""
        if not self.brains:
            return
        here = self._robot_state()["body_pos"][:, 0, :2].cpu().numpy()
        for env, brain in enumerate(self.brains):
            sight = self.watchers[env].sight
            if brain.step(self.step_dt * self.enemy_rate, here[env], lambda s=sight, e=env: s.screens(self._door_state(e))):
                self.world.notify("ON_COMBAT_START", env)  # 맨손인 적은 무기를 집으러 가고, 증원이 옴
            log, brain.log = brain.log, []
            if env == 0:
                for k, event, activity, _ in log:
                    what = EVENTS.get(event)
                    if what:
                        name = self.world.units.units[k]["template"]
                        print(f"[DK2] 적 {name}({k}번): {what} -> {ACTIVITIES.get(activity, activity)}")

    def _screens(self, env):
        """지금 문짝과 커튼이 막고 있는 자리."""
        return self.watchers[env].sight.screens(self._door_state(env))

    def _map_events(self, events):
        """맵에서 일어난 일을 적에게 알리고 화면에 적습니다."""
        for env, happened in enumerate(events or []):
            for e in happened:
                if e["event"] == "explosion" and self.brains:
                    self.brains[env].exploded(e["pos"][:2], e["radius"], self._screens(env))
                if e["event"] == "glass_broken" and self.brains:
                    self.brains[env].hear(self.world.items[e["id"]]["pos"][:2], "windowBreak", self._screens(env))
                if env == 0 and e["event"] == "glass_broken":
                    self._sound(0, "glass_break", 0.6)
                if env == 0 and e["event"] in MAP_EVENTS:
                    print(f"[DK2] 맵: {MAP_EVENTS[e['event']]} ({e['id']}번)")

    def _wander(self, units):
        """멈춰 있는 적을 원래 자리에서 2 m 안의 아무 곳으로 걸어가게 합니다."""
        for env in range(self.num_envs):
            for k in units.alive(env):
                s = units.st[env][k]
                if self.brains and self.brains[env]._mind(k)["do"] != "IDLE":
                    continue
                if not s.get("legs") and random.random() < 0.4 * self.step_dt:
                    a, r = random.uniform(-math.pi, math.pi), random.uniform(0.7, 2.0)
                    goal = (s["home"][0] + r * math.cos(a), s["home"][1] + r * math.sin(a))
                    if units.nav.clear(s["pos"], goal):
                        units.go(k, goal, env)

    # ------------------------------------------------------------------ 할 일 목록

    def _load_steps(self):
        dev, points, rows = self.device, [], []
        for s in self.steps:
            begin = len(points)
            yaw, seconds, clip, door = 0.0, 0.0, -1, -1
            if s["do"] == "walk":
                kind = WALK
                points += super()._load_path(" ".join(f"{x},{y}" for x, y in s["path"])).tolist()
            elif s["do"] == "turn":
                kind, yaw = TURN, math.radians(s["yaw"])
            elif s["do"] == "hold":
                kind, seconds = HOLD, s["seconds"]
            else:
                kind, clip, door = ACTION, self.action_names.index(s["name"]), s["door"]
            rows.append((kind, begin, max(len(points) - 1, 0), yaw, seconds, clip, door))
        rows.append((END, len(points) - 1, len(points) - 1, 0.0, 0.0, -1, -1))
        self.path = torch.tensor(points, device=dev)
        self.s_kind, self.s_begin, self.s_end, self.s_clip, self.s_door = (
            torch.tensor([r[i] for r in rows], device=dev) for i in (0, 1, 2, 5, 6)
        )
        self.s_yaw, self.s_time = (torch.tensor([r[i] for r in rows], device=dev) for i in (3, 4))
        n = self.num_envs
        self.now = torch.zeros(n, dtype=torch.long, device=dev)  # 지금 하는 일의 번호
        self.fresh = torch.ones(n, dtype=torch.bool, device=dev)  # 방금 시작한 일인지
        self.finished = torch.zeros(n, dtype=torch.bool, device=dev)
        self.fell = torch.zeros(n, dtype=torch.bool, device=dev)  # 방금 넘어져서 다시 세울 환경
        self.falls = torch.zeros(n, dtype=torch.long, device=dev)
        self.fails = torch.zeros(n, dtype=torch.long, device=dev)  # 같은 일에서 연달아 넘어진 횟수
        self.failed_at = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.down = torch.zeros(n, dtype=torch.bool, device=dev)  # 넘어져서 누워 있는 환경
        self.big_turn = torch.zeros(n, dtype=torch.bool, device=dev)  # 많이 도는 중인지
        self.quiet = torch.zeros(n, device=dev)  # 다 돌고 서 있은 시간
        self.again = torch.zeros(n, dtype=torch.long, device=dev)  # 덜 돌아서 마저 돈 횟수
        self.calm = torch.zeros(n, device=dev)  # 적을 보고 난 뒤 멈춰 있을 남은 시간
        self.rest = torch.zeros(n, device=dev)  # 동작 뒤에 서서 쉴 남은 시간
        self.touched = torch.full((n,), -1, dtype=torch.long, device=dev)  # 마지막으로 문을 연 일의 번호

    def _path_turn(self):
        """지금 할 일에 맞는 속도와 회전 명령을 정합니다. (부모의 _advance 가 매 스텝 부름)"""
        self._stay_close()
        if bool(self.down.all()):  # 쓰러진 뒤에는 아무것도 하지 않음
            self.vel_goal, self.turn_goal = torch.zeros_like(self.vel_goal), torch.zeros_like(self.turn_goal)
            self.twist_goal, self.want = torch.zeros_like(self.twist_goal), torch.full_like(self.want, -1)
            self._think()
            self._fly()
            return
        self._combat()
        self._fly()
        self._skip_open_doors()
        looking = ~torch.isnan(self.look)  # 적을 응시하는 동안에는 할 일을 잠시 멈춤
        c, k = self.cfg, self.now
        kind, last = self.s_kind[k], self.s_end[k]
        self.path_s = torch.where(self.fresh, self.s_begin[k] * 0.05 + 1e-4, self.path_s)
        self.wait = torch.where(self.fresh, self.s_time[k], self.wait)
        act = self.fresh & (kind == ACTION) & ~looking
        self.want = torch.where(act, self.s_clip[k], self.want)
        self.settle = torch.where(act, 0.12, self.settle)

        # 걷기: 바로 앞 60 cm 안에서 가장 가까운 점을 찾고, 조금 앞을 보고 감
        idx = torch.minimum((self.path_s / 0.05).long()[:, None] + torch.arange(12, device=self.device), last[:, None])
        here = self.pos[:, :2]
        near = idx.gather(1, (self.path[idx] - here[:, None]).norm(dim=-1).argmin(-1)[:, None]).squeeze(1)
        self.path_s = torch.where(kind == WALK, near * 0.05 + 1e-4, self.path_s)
        ahead = torch.minimum(near + max(int(c.look_ahead / 0.05), 1), last)
        # 길 끝에서는 끝점이 너무 가까워 방향이 마구 바뀌므로, 끝점 너머로 길을 늘려서 봄
        end = self.path[last]
        way = end - self.path[torch.minimum(torch.maximum(last - 4, self.s_begin[k]), last)]  # 걷기 뒤의 마지막 일은 자기 길이 없음
        way = way / way.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        past = (ahead >= last) * (c.look_ahead - (end - here).norm(dim=-1)).clamp(min=0)
        to = self.path[ahead] + way * past[:, None] - here
        error = wrap_to_pi(torch.atan2(to[:, 1], to[:, 0]) - self.yaw)
        left = (self.path[last] - here).norm(dim=-1) + (last - near) * 0.025
        speed = c.walk_speed * torch.cos(error).clamp(min=0) ** 4
        # 서 있을 때는 방향부터 맞추고 출발함. 비스듬히 걸어 나가면 벽에 부딪힘
        spin = error.abs() > torch.where(self.vel < 0.1, 0.3, 0.6)
        speed = torch.where(spin, 0.0, speed)
        # 길이 꺾이는 곳에서는 미리 속도를 줄임. 모퉁이를 지나쳐 문틀에 부딪히지 않게
        mid, far = torch.minimum(near + 6, last), torch.minimum(near + 13, last)
        before, after = self.path[mid] - self.path[near], self.path[far] - self.path[mid]
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        bend = torch.atan2(cross, (before * after).sum(-1)).abs()
        speed = torch.minimum(speed, c.walk_speed * (1 - 0.6 * (bend / 1.2).clamp(max=1)))
        speed = torch.minimum(speed, (0.8 * c.accel * left).sqrt() * 0.7 + 0.08)
        walked = (near >= last - 1) & (((end - here) * way).sum(-1) < 0.03)

        turn = wrap_to_pi(self.s_yaw[k] - self.yaw)
        turned = (turn.abs() < 0.03) & (self.turn.abs() < 0.15)
        turned = self._really_turned(turned & (kind == TURN), looking)
        self.wait = torch.where((kind == HOLD) & ~looking, self.wait - self.step_dt, self.wait)

        self.vel_goal = torch.where(kind == WALK, speed, 0.0)
        aim = torch.where(kind == WALK, error, torch.where(kind == TURN, turn, 0.0))
        self.vel_goal = torch.where(looking, 0.0, self.vel_goal)
        aim = torch.where(looking, wrap_to_pi(torch.nan_to_num(self.look) - self.yaw), aim)
        # 많이 돌아야 하는 일은 천천히 돎. 빨리 돌면 돌수록 몸이 밀려나 넘어지기 쉬움
        far = (kind == TURN) & (turn.abs() > math.radians(c.big_turn_deg))
        self.big_turn = torch.where(self.fresh, far, self.big_turn | far) & (kind == TURN)
        top = torch.where(self.big_turn, min(math.radians(c.big_turn_speed), self.max_turn), min(math.radians(c.turn_deg), self.max_turn))
        top = torch.where(looking, min(math.radians(c.aim_turn_deg), self.max_turn), top)  # 적을 향해서는 더 빨리 돎
        # 걸을 때는 방향을 천천히 고침. 왼쪽과 오른쪽을 급하게 오가면 휘청거려 넘어짐
        strolling = (kind == WALK) & ~looking & ~spin
        most = torch.where(strolling, 0.6, top)
        self.turn_goal = torch.minimum(torch.maximum(torch.where(strolling, 2.2, 4.0) * aim, -most), most)
        # 적을 보려고 돌다가 바로 반대로 돌면 넘어지므로, 다 본 뒤에는 잠깐 멈췄다가 하던 일을 이어서 함
        self.calm = torch.where(looking & (self.turn.abs() > 0.3), c.calm_s, (self.calm - self.step_dt).clamp(min=0))
        calming = (self.calm > 0) & ~looking
        self.vel_goal = torch.where(calming, 0.0, self.vel_goal)
        self.turn_goal = torch.where(calming, 0.0, self.turn_goal)
        # 차거나 연 뒤에는 잠깐 서서 자세를 잡고, 실제로 선 자리에서 다시 시작
        resting = self.rest > 0
        self.rest = (self.rest - self.step_dt).clamp(min=0)
        self.vel_goal = torch.where(resting, 0.0, self.vel_goal)
        self.turn_goal = torch.where(resting, 0.0, self.turn_goal)
        up = resting & (self.rest <= 0)
        if bool(up.any()):
            self._anchor(up, up)
        ended = self._run_actions()
        self.rest = torch.where(ended, c.rest_s, self.rest)

        # 발이나 손이 닿는 순간 문을 엶
        # (다리를 뻗는 데 걸리는 0.1초쯤 먼저. 로봇이 조금 앞에 서 있어도 발이 문에 걸리지 않게)
        throwing = self.clip == self.action_names.index("throw")  # 수류탄은 손을 놓는 바로 그때
        moment = self.a_contact[self.clip.clamp(min=0)] - torch.where(throwing, 0, 5)
        hit = (self.clip >= 0) & (self.clip_f == moment) & (kind == ACTION)
        for env in hit.nonzero().squeeze(-1).tolist():
            self.touched[env] = k[env]
            self._do_effect(env, self.steps[int(k[env])])

        done = (
            ((kind == WALK) & walked)
            | ((kind == TURN) & turned)
            | ((kind == HOLD) & (self.wait <= 0))
            | ((kind == ACTION) & ended)
        )
        done &= ~looking
        self.now = self.now + done.long()
        self.fresh = done | (self.fresh & looking)
        self.finished = self.s_kind[self.now] == END
        if done[0]:
            self._tell(int(self.now[0]))

    def _really_turned(self, turned, looking):
        """기준은 다 돌았어도 로봇이 덜 돌았으면, 실제 방향에서 다시 재서 마저 돕니다. (두 번까지)"""
        self.quiet = torch.where(turned & ~looking, self.quiet + self.step_dt, 0.0)
        self.again = torch.where(self.fresh, 0, self.again)
        rested = self.quiet >= 0.12
        q = self._robot_state()["body_quat"][:, 0]
        real = 2 * torch.atan2(q[:, 2], q[:, 3]) - self.stand_yaw
        more = rested & (wrap_to_pi(self.s_yaw[self.now] - real).abs() > OFF_TURN) & (self.again < 2)
        if bool(more.any()):
            self._anchor(more, more)
        self.again = self.again + more.long()
        self.quiet = torch.where(more, 0.0, self.quiet)
        return rested & ~more

    def _remember(self):
        """넘어졌을 때 왜 그랬는지 볼 수 있게 마지막 2초의 움직임을 기억함."""
        s = self._robot_state()
        p, q = s["body_pos"][0, 0], s["body_quat"][0, 0]
        gap = (p - self.ref["body_pos"][0, 0])[:2].tolist()
        lean = math.degrees(math.acos(max(-1.0, min(1.0, 1 - 2 * float(q[0] ** 2 + q[1] ** 2)))))
        off = float(wrap_to_pi(2 * torch.atan2(q[2], q[3]) - self.stand_yaw - self.yaw[0]))
        torque = getattr(self.robot.data, "applied_torque", None)
        push = float(torque.torch[0].abs().max()) if torque is not None else 0.0
        self.recent.append((int(self.now[0]) + 1, int(self.clip[0]), int(self.clip_f[0]), float(self.vel[0]), float(self.turn[0]),
                            float(self.twist[0]), *gap, off, lean, float(p[2]), push))  # fmt: skip

    def _explain(self):
        print("[DK2] 넘어지기 전 2초 (일, 동작, 프레임, 속도, 회전, 허리, 벌어짐x, y, 방향 오차, 기운 각도, 골반 높이, 최대 토크)")
        for row in list(self.recent)[::5]:
            print("     ", " ".join(f"{v:6.2f}" if isinstance(v, float) else f"{v:4d}" for v in row))

    def _collapse(self, who):
        """관절의 힘을 빼서 자연스럽게 쓰러지게 함."""
        ids = who.nonzero().squeeze(-1).int()
        if len(ids) == 0:
            return
        self.down = self.down | who
        soft = torch.zeros(len(ids), len(self.robot.joint_names), device=self.device)
        self.robot.write_joint_stiffness_to_sim_index(stiffness=soft, env_ids=ids)
        self.robot.write_joint_damping_to_sim_index(damping=soft + 3.0, env_ids=ids)

    def _tell(self, k):
        if k >= len(self.steps):
            print(f"[DK2] 계획 완료 (넘어진 횟수 {int(self.falls[0])})")
            return
        s = self.steps[k]
        text = {"walk": "걷기", "turn": f"{s.get('yaw', 0):.0f}도 보기", "hold": f"{s.get('seconds', 0):.0f}초 멈춤"}
        what = text.get(s["do"]) or describe(s)
        print(f"[DK2] {k + 1}/{len(self.steps)} {what}")

    def step(self, action):
        out = super().step(action)
        self._remember()
        self._footsteps()
        self._act()
        if self.effects is None:
            self.happened.clear()
        if self.film is not None:
            self._film()
        return out

    def _act(self):
        """적들의 자세를 게임 애니메이션대로 바꿈."""
        if self.actors is None:
            return
        self.actors.step(self.step_dt)
        self.act_count = getattr(self, "act_count", 0) + 1
        if self.act_count % 2 == 0:
            prim = self.scene.stage.GetPrimAtPath("/World/envs/env_0/Map/Motion")
            if prim.IsValid():
                self.actors.draw(prim)

    def _check_actors(self):
        """움직이는 적들이 화면에 나오는지 확인함. 치웠을 때와 그림이 같으면 안 나오는 것이므로 원래 모습으로 되돌림."""
        prim = self.scene.stage.GetPrimAtPath("/World/envs/env_0/Map/Motion")
        if self.actors is None or not prim.IsValid() or not self.actors.show:
            return
        show = self.actors.show

        def look():
            self.actors.draw(prim)
            for _ in range(10):
                self._shoot()
            return np.asarray(self._shoot(), float)

        there, self.actors.show = look(), {}
        gone, self.actors.show = look(), show
        look()
        change = []
        for x, y in self.overlay.pixels([[*v[2][:2], 1.0] for v in show.values()]).astype(int):
            box = slice(max(y - 12, 0), y + 12), slice(max(x - 12, 0), x + 12)
            if there[box].size and there.shape == gone.shape:
                change.append(float(np.abs(there[box] - gone[box]).mean()))
        middle = float(np.median(change)) if change else 0.0
        good = middle > 4.0
        print(f"[DK2] 게임 애니메이션 표시 확인: 차이 {middle:.1f} -> " + ("정상" if good else "안 보여서 정해진 자세로 그림"), flush=True)
        if not good:
            self._old_look()

    def _old_look(self):
        """적을 충돌체에 붙어 있는, 정해진 자세의 몸으로 그림."""
        from pxr import Usd, UsdGeom

        self.actors, stage = None, self.scene.stage
        UsdGeom.Imageable(stage.GetPrimAtPath("/World/envs/env_0/Map/Motion")).MakeInvisible()
        for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Map/Units")):
            if p.GetName().startswith("vis_"):
                UsdGeom.Imageable(p).MakeVisible()

    def _far(self):
        """카메라에서 잰 거리(m) 그림. 핏자국 등이 몸 위에 그려지지 않게 하는 데 씀. 못 구하면 None."""
        if self._depth is False:
            return None
        try:
            if self._depth is None:
                import omni.replicator.core as rep

                self._depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane", device="cpu")
                self._depth.attach([self.video_recorder._capture._render_product])
                return None  # 다음 장부터 나옴
            far = self._depth.get_data()
            far = np.asarray(far.get("data") if isinstance(far, dict) else far, np.float32).squeeze()
            return np.nan_to_num(far, posinf=1e3) if far.shape == gameview.SIZE[::-1] else None
        except Exception as e:
            print(f"[DK2] 거리 그림을 쓸 수 없어 바닥의 핏자국 없이 찍습니다: {type(e).__name__}: {e}", flush=True)
            self._depth = False
            return None

    def _shoot(self):
        """지금 장면을 렌더링합니다. 창이 없으므로 화면에 쓸 위치들을 직접 갱신해야 함."""
        self.sim.physics_manager.forward()
        # 아이작의 녹화 함수는 그림을 그리면서 물리까지 진행시킴. 로봇이 조종 없이 움직여 넘어지므로 그동안 물리를 멈춤
        self.sim.set_setting("/app/player/playSimulations", False)
        try:
            return self.video_recorder.render_rgb_array()
        finally:
            self.sim.set_setting("/app/player/playSimulations", True)

    def _where(self):
        """물리 엔진에서 바로 읽은 골반의 위치."""
        import warp as wp

        if not hasattr(self.robot.root_view, "get_root_transforms"):
            return self._robot_state()["body_pos"][0, 0].clone()
        at = self.robot.root_view.get_root_transforms()
        return (at if isinstance(at, torch.Tensor) else wp.to_torch(at)).view(-1, 7)[0, :3].clone()

    def _aim_camera(self):
        """멀리서 좁게 찍는 카메라로 바꿉니다."""
        try:
            from isaaclab_physx.renderers.kit_viewport_utils import set_kit_renderer_camera_view
            from pxr import Usd, UsdGeom
        except ImportError:
            return
        stage = self.scene.stage
        lens = UsdGeom.Camera(stage.GetPrimAtPath("/OmniverseKit_Persp"))
        if lens:
            # 이 카메라의 값은 세션 레이어에 있어서, 거기에 써야 바뀜
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                lens.GetFocalLengthAttr().Set(gameview.FOCAL)
                lens.GetHorizontalApertureAttr().Set(gameview.APERTURE)
                lens.GetVerticalApertureAttr().Set(gameview.APERTURE * gameview.SIZE[1] / gameview.SIZE[0])
            # 그래도 안 바뀌었으면 실제 렌즈에 맞춰 카메라 높이와 덧그림을 맞춤
            self.overlay.fit(self.manifest["size"], lens.GetFocalLengthAttr().Get() / lens.GetHorizontalApertureAttr().Get())
        eye, target = self.overlay.eye
        origin = self.scene.env_origins[0].tolist()
        eye, target = ([a + b for a, b in zip(v, origin, strict=True)] for v in (eye, target))
        set_kit_renderer_camera_view(eye=eye, target=target)

    def _picture(self):
        """게임 화면처럼 꾸민 그림 한 장."""
        s = self._robot_state()
        at, q = s["body_pos"][0, 0, :2].cpu().numpy(), s["body_quat"][0, 0].tolist()
        if self.follow:  # 큰 맵에서는 부드럽게 따라다님
            self.overlay.center = at if self.film.count == 0 else self.overlay.center + 0.05 * (at - self.overlay.center)
        if self.film.count == 0:  # 텍스처가 다 올라올 때까지 기다림
            before = self._where()
            for _ in range(30):
                self._shoot()
                self._aim_camera()
            moved = float((self._where() - before).norm()) * 1000
            print(f"[DK2] 찍는 동안 로봇이 움직인 거리 {moved:.2f} mm" + (" <- 물리가 멈추지 않았음" if moved > 1.0 else ""))
            self._check_actors()
            print(f"[DK2] 카메라 높이 {self.overlay.height:.1f} m, 렌즈 {self.overlay.focal / gameview.SIZE[0]:.3f}", flush=True)
        elif self.follow:
            self._aim_camera()
        frame = self._shoot()
        if frame is None or frame.shape != (gameview.SIZE[1], gameview.SIZE[0], 3):
            return frame
        shine = None
        if self.effects is not None:
            try:
                frame, shine = self._add_effects(frame)
            except Exception as e:
                print(f"[DK2] 효과를 그리지 못해 효과 없이 찍습니다: {type(e).__name__}: {e}", flush=True)
                self.effects = None
        yaw = 2 * math.atan2(q[2], q[3]) - float(self.stand_yaw) + float(self.twist[0])
        k = int(self.now[0])
        begin = int(self.path_s[0] / 0.05) if int(self.s_kind[k]) == WALK else int(self.s_begin[k])
        text = ""
        if self.fights:
            r = self.fights[0].robot
            text = f"HP {r.health:.0f}   {r.gun.name}  " + ("RELOAD" if r.phase == "reload" else f"{r.left}/{r.gun.rounds}")
        return self.overlay.paint(frame, at, yaw, self._screens(0), self.path[begin:].cpu().numpy(), text, shine)

    def _add_effects(self, frame):
        """그동안 일어난 일의 효과를 그림. 스스로 빛나는 것은 화면을 어둡게 한 뒤에 덧그리도록 함수로 돌려줌."""
        fx, happened, self.happened = self.effects, self.happened, []
        for e in happened:
            fx.happen(e)
        camera, far = effects.Camera(*self.overlay.eye, self.overlay.focal, gameview.SIZE), self._far()
        frame = fx.draw(frame, camera, far, "dull")

        def shine(picture):
            picture = fx.draw(picture, camera, far, "bright")
            fx.step(1 / 25)
            return picture

        return frame, shine

    def _film(self):
        """두 스텝에 한 장(25 fps) 찍음. 계획이 끝나고 3초 뒤나 정한 길이가 되면 저장하고 프로그램을 닫음."""
        self.frames += 1
        if self.frames % 2 == 0 and self.video_recorder is not None:
            self.film.add(self._picture())
            if self.film.count and self.film.count % 250 == 0:
                now = f"{int(self.now[0]) + 1}/{len(self.steps)}"
                print(f"[DK2] 영상 {self.film.count // 25}초 저장 (걸린 시간 {time.time() - self.clock:.0f}초, 할 일 {now})", flush=True)
        self.after = self.after + 1 if bool(self.finished[0] | self.down[0]) else 0
        if self.after < 150 and not self.film.full:
            return
        seconds, file, self.film = self.film.count / 25, self.film.close(), None
        if file and self.effects is not None:
            try:
                print("[DK2] 게임 소리를 넣는 중", flush=True)
                self.effects.add_sound(file, seconds)
            except Exception as e:  # 소리 없는 영상은 이미 저장되어 있음
                print(f"[DK2] 소리를 넣지 못했습니다: {type(e).__name__}: {e}", flush=True)
        print(f"[DK2] 영상을 저장했습니다: {file}" if file else "[DK2] 화면을 찍지 못해 영상을 저장하지 못했습니다.", flush=True)
        os._exit(0)  # Isaac Sim 이 닫히다가 멈추는 일이 없게 바로 끝냄

    def _get_observations(self) -> dict:
        out = super()._get_observations()
        self.seen = out["policy"]
        return out

    def _use_experts(self, actions):
        """전문가가 있는 동작을 하는 로봇의 행동만 전문가의 것으로 바꿉니다."""
        if not self.experts or self.seen is None:
            return actions
        actions = actions.clone()
        for name, expert in self.experts.items():
            if name in self.action_names:
                c = self.action_names.index(name)
                on = self.clip == c
            elif name == "walk":  # 기본 모델이 이미 걷기 모델
                continue
            elif name == "turn":  # 제자리에서 돌거나 서 있기
                c, on = 0, (self.clip < 0) & (self.vel < 0.01) & (self.vel_goal < 0.01)
            else:
                continue
            i = on.nonzero().squeeze(-1)
            if len(i):
                obs = self.seen[i].clone()
                obs[:, -1] -= 0.25 * c  # 전문가는 자기 동작 하나만 배워서 동작 번호가 0 임
                actions[i] = expert(obs)
        return actions

    def _pre_physics_step(self, actions: torch.Tensor):
        super()._pre_physics_step(self._use_experts(actions))
        if self.world is not None:
            robot = self.robot.data.body_link_pos_w.torch[:, self.body_ids[0]]
            self._map_events(self.world.step(self.step_dt, robot))

    # ------------------------------------------------------------------ 종료 / 초기화

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        # 배울 때는 기준에서 조금만 벗어나도 다시 시작했지만, 실행할 때는 정말 넘어졌을 때만 다시 세움
        super()._get_dones()
        s = self._robot_state()
        q, body = s["body_quat"][:, 0], s["body_pos"][:, 0]
        upright = 1 - 2 * (q[:, 0] ** 2 + q[:, 1] ** 2)
        failed = (body[:, 2] < FALLEN_HEIGHT) | (upright < math.cos(FALLEN_TILT))
        if not self.cfg.get_up:
            if bool(failed[0] & ~self.down[0]):
                print(f"[DK2] {int(self.now[0]) + 1}번째 일에서 넘어졌습니다. 세우지 않고 여기서 끝냅니다.")
                self._explain()
            self.falls = self.falls + (failed & ~self.down).long()
            self._collapse(failed & ~self.down)
            failed = torch.zeros_like(failed)
        if not self.cfg.restart:  # 총에 맞으면 다시 시작하지 않고 그 자리에 쓰러짐
            if bool(self.dead[0] & ~self.down[0]):
                print("[DK2] 로봇이 총에 맞아 쓰러졌습니다. 임무 실패.")
            self._collapse(self.dead & ~self.down)
            self.dead = torch.zeros_like(self.dead)
        failed |= self.dead
        self._failed = failed
        self.fell = failed & self.cfg.get_up & ~self.dead
        self.falls = self.falls + (failed & ~self.dead).long()
        if self.dead[0]:
            print("[DK2] 로봇이 총에 맞아 쓰러졌습니다. 게임처럼 임무를 처음부터 다시 합니다.")
        elif failed[0]:
            again = "그 자리에 세워 이어서 합니다"
            print(f"[DK2] {int(self.now[0]) + 1}번째 일에서 넘어졌습니다. {again}. ({int(self.falls[0])}번째)")
        return failed, torch.zeros_like(failed)  # 다 끝나면 그 자리에 서 있음

    def _start_pose(self):
        pos, yaw = super()._start_pose()
        pos = pos.clone()
        for env in self.fell.nonzero().squeeze(-1).tolist():
            pos[env], yaw[env] = self._place(env)
        return pos, yaw

    def _place(self, env):
        """넘어진 로봇을 다시 세울 자리와 방향: 걷는 중이면 길 위의 그 지점, 아니면 하던 일을 시작한 자리."""
        k, dev = int(self.now[env]), self.device
        kind = int(self.s_kind[k])
        if kind == WALK:
            i = int(self.path_s[env] / 0.05)
            begin, end = int(self.s_begin[k]), int(self.s_end[k])
            i = min(max(i, begin), end)
            a, b = (i, i + 1) if i < end else (max(i - 1, begin), i)
            d = self.path[b] - self.path[a]
            return self.path[i], torch.atan2(d[1], d[0])
        yaw = None
        for j in range(k - 1, -1, -1):
            if int(self.s_kind[j]) == TURN and yaw is None:
                yaw = self.s_yaw[j]
            if int(self.s_kind[j]) == WALK:
                end = int(self.s_end[j])
                d = self.path[end] - self.path[max(end - 2, int(self.s_begin[j]))]
                return self.path[end], torch.atan2(d[1], d[0]) if yaw is None else yaw
        return self.path[0], torch.zeros((), device=dev) if yaw is None else yaw

    def _reset_idx(self, env_ids: torch.Tensor):
        ids = torch.as_tensor(env_ids, device=self.device).long()
        mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        mask[ids] = True
        self.fell = self.fell & mask  # 다시 세울 환경. 나머지는 처음부터
        # 이미 문을 연 뒤에 넘어졌으면 다음 일부터
        opened_it = self.fell & (self.s_kind[self.now] == ACTION) & (self.touched == self.now)
        self.now = self.now + opened_it.long()
        self.fresh = self.fresh | opened_it
        again = self.fell & (self.now == self.failed_at)
        self.fails = torch.where(again, self.fails + 1, torch.where(self.fell, 1, self.fails))
        self.failed_at = torch.where(self.fell, self.now, self.failed_at)
        for env in (self.fell & (self.fails >= MOST_FAILS)).nonzero().squeeze(-1).tolist():
            self._give_up(env)
        path_s, walking = self.path_s.clone(), self.fell & (self.s_kind[self.now] == WALK) & ~self.fresh
        super()._reset_idx(env_ids)
        new = mask & ~self.fell
        self.now = torch.where(new, 0, self.now)
        self.path_s = torch.where(walking, path_s, self.path_s)
        self.fresh = (self.fresh | mask) & ~walking
        self.touched = torch.where(new, -1, self.touched)
        self.rest = torch.where(mask, 0.0, self.rest)
        self.finished = self.finished & ~mask
        again = new.nonzero().squeeze(-1)
        self.fell = torch.zeros_like(self.fell)
        self.falls = torch.where(new & self.dead, 0, self.falls)
        self.dead = self.dead & ~mask
        if self.world is not None and len(again):
            self.world.reset(again)
            for env in again.tolist():
                self.thrown[env] = []
                self.watchers[env].reset()
                if self.brains:
                    self.brains[env].reset()
                if self.fights:
                    self.fights[env].reset()
