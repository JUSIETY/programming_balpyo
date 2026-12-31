"""적의 두뇌. 게임의 규칙표(data/ai/ai_all_humans.xml)를 그대로 읽어, 사건이 생기면 정해진 활동을 합니다.

게임의 실행 파일 안에 있는 코드는 읽을 수 없어서, 규칙표의 활동(INVESTIGATE 등)이 하는 일은 이 파일에서 새로 만들었습니다.
시야각, 소리 거리, 도망 거리, 조사할 확률과 거리는 게임 데이터의 값입니다.

    IDLE_*            맵에 정해진 순찰이나 앉기를 계속함
    INVESTIGATE       소리나 열린 문 쪽으로 가서 살펴보고 제자리로 돌아감
    SWITCH_TO_COMBAT  전투용 규칙표로 바꾸고 같은 사건을 다시 처리함
    ENGAGE_ENEMY      멈춰서 로봇을 겨눔. 로봇이 안 보이면 마지막으로 본 곳을 겨눔 (사격은 만들지 않음)
    FLEE, FLEE_VIP    로봇에게서 도망감
    AVOID_RADIUS      폭발한 곳에서 물러남
"""

import math
import random

import numpy as np

EYE_HEIGHT = 1.6
THINK_S = 0.1  # 적이 주위를 살피는 간격
LOOK_AROUND_S = 3.0  # 조사하러 간 곳에서 살피는 시간
FORGET_S = 8.0  # 로봇이 이만큼 안 보이면 겨누기를 멈춤
TURN_SPEED = 6.0  # rad/s. 맵 변환기의 적이 도는 속도와 같음
RUN_AWAY = {"FLEE", "FLEE_VIP", "AICMD_EVACUATE"}
AIMING = {"ENGAGE_ENEMY", "EXECUTE_HOSTAGE"}


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def inside(point, polygon):
    x, y = point
    hit = False
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1], strict=True):
        if (y0 > y) != (y1 > y) and x < (x1 - x0) * (y - y0) / (y1 - y0) + x0:
            hit = not hit
    return hit


class EnemyBrains:
    """환경 하나의 모든 적."""

    def __init__(self, world, env, sight, rules, seed=None, through_walls=False):
        self.through_walls = through_walls  # True 면 게임처럼 벽 너머 소리도 들음
        self.world, self.units, self.env, self.sight, self.rules = world, world.units, env, sight, rules
        self.rng = random.Random(seed)
        self.reset()

    def reset(self):
        self.mind, self.time, self.fighting, self.log = {}, 0.0, False, []

    def _mind(self, k):
        if k not in self.mind:
            brain = self.rules.brain(self.units.units[k]["template"])
            self.mind[k] = {
                "brain": brain, "rules": brain["start"], "do": "IDLE", "prio": -1, "left": 0.0,
                "at": None, "saw": 0.0, "aware": False, "stun": 0.0,
            }  # fmt: skip
        return self.mind[k]

    # ---------------------------------------------------------------- 사건

    def tell(self, k, event, at):
        """적 k 에게 사건을 알림. at 은 그 일이 일어난 곳 (x, y)."""
        m, s = self._mind(k), self.units.st[self.env][k]
        bind = self.rules.behaviors.get(m["rules"], {}).get(event)
        if bind is None or not s["alive"] or m["stun"] > 0:
            return
        prio, activity, alerted = bind
        if activity in ("SWITCH_TO_COMBAT", "SWITCH_TO_DEFAULT"):
            new = m["brain"]["combat" if activity == "SWITCH_TO_COMBAT" else "default"]
            s["alert"] = True
            if new != m["rules"]:
                m["rules"], m["prio"] = new, -1
                self.tell(k, event, at)
            return
        if prio < m["prio"] or (activity == m["do"] == "INVESTIGATE" and prio == m["prio"]):
            return
        if activity == "INVESTIGATE":
            traits = self.units.units[k]["traits"]
            if alerted or m["rules"] == m["brain"]["combat"]:
                s["alert"] = True
            if self.rng.random() > float(traits.get("chanceToInvestigate", 1.0)):
                m["look"] = tuple(at)  # 가지는 않고 그쪽을 돌아봄
                m["do"], m["prio"], m["left"] = "LOOK", prio, LOOK_AROUND_S
                self._stop(s)
            else:
                m["do"], m["prio"], m["left"], m["look"] = activity, prio, LOOK_AROUND_S, tuple(at)
                self._go(k, self._within(k, at, float(traits.get("investigateMaxDistanceMeters", 10.0))))
        elif activity in AIMING:
            s["alert"] = True
            m["do"], m["prio"], m["at"], m["left"] = activity, prio, tuple(at), FORGET_S
            self._stop(s)
        elif activity in RUN_AWAY or activity.startswith("AVOID"):
            if m["do"] == activity and s.get("legs"):
                return
            h = self.rules.human
            far = h.get("hvtRunAwayDistanceMeters", 5.0) if "VIP" in activity else h.get("runAwayDistanceMeters", 10.0)
            m["do"], m["prio"], m["left"] = activity, prio, 1.0
            self._run_from(k, at, 3.0 if activity.startswith("AVOID") else far)
        else:
            return
        self._change(k, event)

    def _change(self, k, event):
        self.log.append((k, event, self.mind[k]["do"], self.mind[k]["rules"]))

    def _hears(self, k, at, reach, screens, opening=False):
        foot = np.array(self.units.st[self.env][k]["pos"][:2])
        if np.linalg.norm(foot - np.asarray(at, float)) > reach:
            return False
        return self.through_walls or self.sight.carries(at, foot, screens, opening)

    def hear(self, at, sound, screens):
        """at 에서 난 소리. sound 는 게임 sound_ranges.xml 의 이름 (doorKick 7 m, doorOpen 2.5 m 등)."""
        reach = self.rules.sound.get(sound, 0.0)
        for k in self.units.alive(self.env):
            if self._hears(k, at, reach, screens, True):
                self.tell(k, "HEAR_SUSPICIOUS", at)

    def door_opened(self, at, kicked, screens):
        """로봇이 문을 엶. 소리를 듣거나, 문이 보이는 적이 반응함."""
        self.hear(at, "doorKick" if kicked else "doorOpen", screens)
        for k in self.units.alive(self.env):
            foot = np.array(self.units.st[self.env][k]["pos"][:2])
            if self._sees(k, np.asarray(at, float), screens, 0.0) and self.sight.carries(at, foot, screens, True):
                self.tell(k, "SEE_DOOR_OPEN", at)

    def exploded(self, at, radius, screens):
        for k in self.units.alive(self.env):
            if self._hears(k, at, radius, screens):
                self.tell(k, "IN_BLAST_RADIUS", at)

    def blast(self, thrown):
        """수류탄이나 섬광탄이 터짐. 가려지지 않은 적에게 게임의 효과를 주고, 소리는 멀리까지 들림."""
        at, kind = thrown.points[-1], thrown.kind
        hit = []
        for k in self.units.alive(self.env):
            foot = np.array(self.units.st[self.env][k]["pos"][:2])
            effect = kind.effect(float(np.linalg.norm(foot - at[:2])))
            if effect and self.sight.sees(np.array([at[0], at[1], 0.9]), foot, self.screens()):
                damage, chance, stun = effect
                if damage >= self.units.units[k]["health"] and self.rng.random() < chance:
                    self.units.st[self.env][k]["hit"] = tuple(at[:2])
                    self.units.kill(k, [self.env])
                    hit.append((k, "사망"))
                    continue
                self.stun(k, stun)
                hit.append((k, f"{stun:.1f}초 기절"))
        for k in self.units.alive(self.env):
            if self._hears(k, at[:2], kind.sound, self.screens()):
                self.tell(k, "HEAR_COMBAT", tuple(at[:2]))
        return hit

    def stun(self, k, seconds):
        """기절한 동안에는 보지도, 듣지도, 움직이지도 못함."""
        m, s = self._mind(k), self.units.st[self.env][k]
        m.update(do="IDLE", prio=-1, stun=max(m["stun"], seconds), aware=False)
        s["alert"] = False
        self._stop(s)

    # ---------------------------------------------------------------- 보기

    def _sees(self, k, point, screens, skip=None):
        """유닛의 FOV(각도, 거리, 가까이 알아채는 거리) 안이고 가리는 것이 없는지."""
        s, fov = self.units.st[self.env][k], self.units.units[k]["fov"]
        d = point - np.array(s["pos"][:2])
        far = float(np.linalg.norm(d))
        half = math.radians(float(fov.get("degrees", 90.0))) / 2
        close = far <= float(fov.get("eyeRadiusMeters", 1.0))
        facing = s["yaw"] + math.pi / 2  # 유닛의 정면은 로컬 +Y
        if not close and (far > float(fov.get("distanceMeters", 999)) or abs(wrap(math.atan2(d[1], d[0]) - facing)) > half):
            return False
        eye = np.array([*s["pos"][:2], EYE_HEIGHT])
        if skip is not None:  # 문처럼 그 자리에 가리개가 있는 것은 바로 앞까지만 확인
            point = point - d / max(far, 1e-6) * min(0.7, far * 0.5)
        return self.sight.sees(eye, point, screens)

    # ---------------------------------------------------------------- 움직이기

    @staticmethod
    def _stop(s):
        s.update(legs=None, way=None, moving=False, sitting=False, seat=False)

    def _go(self, k, goal, run=False):
        self.units.go(k, goal, self.env, run)

    def _within(self, k, at, most):
        """at 쪽으로 최대 most 미터. 맵에 정해진 활동 구역이 있으면 그 밖으로는 안 나감."""
        s, limit = self.units.st[self.env][k], self.units.units[k].get("limit")
        here = np.array(s["pos"][:2])
        path = [here, *(np.array(p) for p in self.units.nav.path(s["pos"], at) or [])]
        spot, left = here, most
        for a, b in zip(path, path[1:], strict=False):
            length = float(np.linalg.norm(b - a))
            for t in np.arange(0.25, length + 0.25, 0.25):
                p = a + (b - a) * min(t / max(length, 1e-6), 1.0)
                if t > left or (limit and not inside(p, limit)):
                    return tuple(spot)
                spot = p
            left -= length
        return tuple(spot)

    def _run_from(self, k, at, far):
        """걸어갈 수 있는 곳 가운데 at 에서 가장 멀어지는 곳으로 뜀."""
        s, nav = self.units.st[self.env][k], self.units.nav
        here, best = np.array(s["pos"][:2]), None
        for a in np.linspace(-math.pi, math.pi, 16, endpoint=False):
            goal = here + far * np.array([math.cos(a), math.sin(a)])
            cell = nav.near(nav.cell(goal), 3)
            path = nav.path(here, nav.world(cell)) if cell else None
            if not path:
                continue
            first = np.array(path[0]) - here
            away = here - np.asarray(at)
            ahead = first @ away / max(np.linalg.norm(first) * np.linalg.norm(away), 1e-6)
            score = math.dist(path[-1], at) + 2.0 * ahead
            if best is None or score > best[0]:
                best = (score, path[-1])
        if best:
            self._go(k, best[1], True)

    def _face(self, s, at, dt):
        """at 을 향해 돎. 움직였으면 True."""
        want = math.atan2(at[1] - s["pos"][1], at[0] - s["pos"][0]) - math.pi / 2
        error = wrap(want - s["yaw"])
        s["yaw"] += max(-TURN_SPEED * dt, min(TURN_SPEED * dt, error))
        return abs(error) > 1e-3

    # ---------------------------------------------------------------- 매 스텝

    def step(self, dt, robot, screens):
        """robot: 로봇의 (x, y). screens: 문짝과 커튼의 위치를 계산하는 함수. 전투가 막 시작됐으면 True."""
        self.time += dt
        self.screens = screens
        everyone = self.units.alive(self.env)
        alive = []
        for k in everyone:
            m = self._mind(k)
            if m["stun"] > 0:
                m["stun"] -= dt
                if m["stun"] <= 0:  # 깨어나면 전투 태세
                    self.tell(k, "HEAR_ALARM", tuple(self.units.st[self.env][k]["pos"][:2]))
            else:
                alive.append(k)
        state, robot, turned = self.units.st[self.env], np.asarray(robot, float), []
        before = {k: bool(state[k].get("alert")) for k in alive}
        if self.time >= THINK_S:
            self.time = 0.0
            now = screens()
            seen = [k for k in alive if self._sees(k, robot, now)]
            for k in alive:
                m = self._mind(k)
                if k in seen:
                    m["saw"] = 0.0
                    if not m["aware"]:
                        m["aware"] = True
                        self.log.append((k, "SPOTTED", m["do"], m["rules"]))
                    if m["do"] in AIMING:
                        m["at"], m["left"] = tuple(robot), FORGET_S
                    else:
                        self.tell(k, "SEE_ENEMY", tuple(robot))
                else:
                    m["saw"] += THINK_S
                    m["aware"] = m["aware"] and m["saw"] < FORGET_S
            # 동료가 전투에 들어가는 것을 본 적도 반응
            for f in [k for k in alive if self.mind[k]["do"] in AIMING and not self.mind[k].get("told")]:
                self.mind[f]["told"] = True
                at = np.array(state[f]["pos"][:2])
                for k in alive:
                    if k != f and self.mind[k]["do"] not in AIMING and self._sees(k, at, now):
                        self.tell(k, "SEE_FRIENDLY_COMBAT", tuple(at))
        for k in alive:
            m, s = self._mind(k), state[k]
            if m["do"] in AIMING:
                m["left"] -= dt
                if self._face(s, m["at"], dt) or bool(s.get("alert")) != before[k]:
                    turned.append(k)
            elif m["do"] in ("INVESTIGATE", "LOOK"):
                if s.get("legs"):
                    continue
                m["left"] -= dt
                if self._face(s, m["look"], dt):
                    turned.append(k)
            elif m["do"] != "IDLE" and not s.get("legs"):
                m["left"] -= dt
            if m["do"] != "IDLE" and m["left"] <= 0:
                self._resume(k)
            if bool(s.get("alert")) != before[k] and k not in turned:
                turned.append(k)
        if turned:
            import torch

            self.units._push(torch.tensor([self.env], device=self.world.device), {self.env: turned})
        started = not self.fighting and any(self.mind[k]["do"] in AIMING for k in alive)
        self.fighting |= started
        return started

    def _resume(self, k):
        """하던 일이 끝남. 순찰하던 적은 순찰로, 아니면 원래 자리로."""
        m, s, u = self.mind[k], self.units.st[self.env][k], self.units.units[k]
        m.update(do="IDLE", prio=-1, told=False)
        if u["path"] is not None and s.get("spawn") is None:
            self.units._route(s, u["path"], True, self.units.speed(k))
        elif not s.get("legs") and math.dist(s["pos"][:2], s["home"][:2]) > 0.3 and m["rules"] != m["brain"]["combat"]:
            self._go(k, s["home"])


def aim_when_alert(units):
    """맵 변환기는 전투가 시작되면 모든 적이 총을 겨눕니다. 알아챈 적만 겨누게 바꿉니다."""
    shape = units._shape

    def per_unit(i, k, s):
        everyone = units.combat_on[i]
        units.combat_on[i] = bool(s.get("alert"))
        try:
            return shape(i, k, s)
        finally:
            units.combat_on[i] = everyone

    units._shape = per_unit
