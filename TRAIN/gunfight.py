"""총격전: 게임의 규칙 파일(data/equipment, data/gameplay_settings)에 적힌 값으로 쏘고 맞습니다. (numpy 만 사용)

게임의 순서를 그대로 따릅니다.
    적을 봄 -> 총을 듦(readyTime) -> 조준(AttackType 의 min/maxAimTime, 거리에 따라) -> 정해진 발수만큼 사격
    -> 쉼(resetTime) -> 다시 조준. 탄창이 비면 재장전(reloadEmptyTime).
명중률은 게임 설명서(!help_equipment.txt)의 정의대로입니다.
    accuracy 100 = 탄이 퍼지는 범위가 적의 몸과 같음(모두 맞음), 50 = 두 배(절반이 맞음)
    거리로 보간한 총의 값 + 공격 방식의 accuracyAdd + 이어 쏠 때마다 followupShotAccuracyAdd
맞으면 거리로 보간한 피해를 주고, CriticalChancePercent 의 확률로 바로 쓰러집니다. 방탄복은 ProtectionArc 대로 막습니다.
게임의 실행 파일 안에만 있는 계산(엄폐물에 숨기, 소리 지르기 등)은 들어 있지 않습니다.
"""

import math
import random
import re

import numpy as np

FACING = math.radians(8)  # 총구가 이만큼 안으로 들어와야 쏨
PICKED_UP = "Type 56 Noob"  # 맨손이던 적이 주운 총


def clean(file):
    return re.sub(r"<!--.*?-->", "", file.read_text(encoding="utf-8", errors="replace"), flags=re.S)


def numbers(text):
    out = {}
    for key, value in re.findall(r'(\w+)\s*=\s*"([^"]*)"', text or ""):
        try:
            out[key] = float(value)
        except ValueError:
            pass
    return out


def between(near, far, start, end, d):
    """거리 d 에서의 값. near~far 사이를 직선으로 이음."""
    if far <= near:
        return end if d > near else start
    return start + (end - start) * min(max((d - near) / (far - near), 0.0), 1.0)


class Curve:
    """<Damage start="30" end="20" startDist="0" endDist="100"/> 같은 줄."""

    def __init__(self, text, tag):
        v = numbers((re.search(rf"<{tag}\b([^>]*)>", text) or [None, ""])[1])
        self.v = v.get("startDist", 0.0), v.get("endDist", 0.0), v.get("start", 0.0), v.get("end", v.get("start", 0.0))

    def at(self, d):
        return between(*self.v, d)


class Gun:
    def __init__(self, name, body, ammo, attacks):
        self.name = name
        v = numbers((re.search(r"<ModifiableParams\b([^>]*)>", body) or [None, ""])[1])
        self.rounds = int(v.get("roundsPerMagazine", 30))
        self.pellets = int(v.get("numPellets", 1))
        self.ready, self.reload, self.reload_empty = (
            v.get(k, d) / 1000 for k, d in (("readyTime", 400), ("reloadTime", 2500), ("reloadEmptyTime", 3000))
        )
        self.accuracy = v.get("accuracyStartDist", 0), v.get("accuracyEndDist", 100), v.get("accuracyStart", 60), v.get("accuracyEnd", 20)
        p = numbers((re.search(r"<Params\b([^>]*)>", body) or [None, ""])[1])
        self.reach = p.get("ai_rangeMax", 25.0)
        a = numbers((re.search(r"<Params\b([^>]*)>", ammo) or [None, ""])[1])
        self.rate, self.loud = a.get("roundsPerSecond", 8.0), a.get("audibleSoundRadius", 40.0)
        self.pellets = int(a.get("numPellets", self.pellets))
        self.ammo_multiply, self.ammo_add = a.get("accuracyMultiplier", 100.0) / 100, a.get("accuracyAdd", 0.0)
        self.damage, self.critical, self.pierce = (Curve(ammo, t) for t in ("Damage", "CriticalChancePercent", "ArmorPenetration"))
        block = (re.search(r"<AttackTypes>(.*?)</AttackTypes>", body, re.S) or [None, ""])[1]
        self.attacks, near = [], 0.0  # (가까운 끝, 먼 끝, 값들)
        for line in re.findall(r"<AttackType\b([^>]*)>", block):
            if 'disabled="true"' in line:
                continue
            kind = attacks.get(re.search(r'name="([^"]+)"', line)[1])
            far = float(re.search(r'rangeMeters="([\d.]+)"', line)[1])
            if kind:
                self.attacks.append((near, far, kind))
                near = far
        if not self.attacks:
            self.attacks = [(0.0, 9999.0, {"minAimTime": 500, "maxAimTime": 800, "minShots": 1, "maxShots": 3, "resetTime": 400})]

    def attack(self, d):
        return next((a for a in self.attacks if d <= a[1]), self.attacks[-1])


class Arsenal:
    """게임의 총, 탄약, 공격 방식, 방탄복."""

    def __init__(self, data):
        self.text = "\n".join(clean(f) for f in sorted((data / "equipment").glob("*.xml")))
        self.attacks = {
            n: numbers(re.search(r"<ModifiableParams\b([^>]*)>", b)[1])
            for n, b in re.findall(r'<AttackType name="([^"]+)">(.*?)</AttackType>', self.text, re.S)
            if "<ModifiableParams" in b
        }
        self.ammo = dict(re.findall(r'<Ammo\s+name="([^"]+)"(.*?)</Ammo>', self.text, re.S))
        self.human = numbers(clean(data / "gameplay_settings" / "human_params.xml"))
        self.people = "\n".join(clean(f) for f in sorted((data / "entities").glob("humans_*.xml")))
        self.guns = {}

    def gun(self, name):
        if name not in self.guns:
            body = re.search(rf'<Firearm name="{re.escape(name)}"(.*?)</Firearm>', self.text, re.S)
            bound = re.findall(rf'<Bind eqp="{re.escape(name)}">(.*?)</Bind>', self.text, re.S)
            names = [n for b in bound for n in re.findall(r'<to name="([^"]+)"', b)]
            ammo = next((self.ammo[n] for n in names if n in self.ammo), "")
            self.guns[name] = Gun(name, body[1], ammo, self.attacks) if body and ammo else None
        return self.guns[name]

    def person(self, template):
        """유닛의 장비 이름들과, 제압에서 회복하는 속도."""
        body = (re.search(rf'<Entity\s+name="{re.escape(template)}"(.*?)</Entity>', self.people, re.S) or [None, ""])[1]
        recover = re.search(r'suppressionRecovery="([\d.]+)"', body)
        return re.findall(r'<Item name="([^"]+)"', body), float(recover[1]) if recover else 10.0

    def is_vip(self, template):
        body = re.search(rf'<Entity\s+name="{re.escape(template)}"(.*?)</Entity>', self.people, re.S)
        return bool(body and 'isVIP="true"' in body[1])

    def armor(self, items):
        """[(정면에서 이 각도까지, 막을 확률, 방탄 등급)] 의 목록. 방탄복과 헬멧마다 하나."""
        out = []
        for item in items:
            body = re.search(rf'<(?:Armor|Helmet|Shield)\s+name="{re.escape(item)}"(.*?)</(?:Armor|Helmet|Shield)>', self.text, re.S)
            arcs = [numbers(a) for a in re.findall(r"<ProtectionArc\b([^>]*)>", body[1])] if body else []
            if arcs:
                out.append([(a["degrees"] / 2, a.get("coveragePercent", 0) / 100, a.get("piercingProtectionLevel", 0)) for a in arcs])
        return out


class Fighter:
    """총을 든 한 명의 상태."""

    def __init__(self, gun, armor, health, recover, rng):
        self.gun, self.armor, self.health, self.recover, self.rng = gun, armor, health, recover, rng
        self.left, self.fear, self.pinned, self.suppressed = gun.rounds if gun else 0, 0.0, False, False
        self.put_down()

    def put_down(self):
        self.phase, self.time, self.shots, self.shot = "down", 0.0, 0, 0

    def calm(self, dt, human):
        """제압 수치가 줄어듦."""
        self.fear = max(self.fear - self.recover * dt, 0.0)
        self.suppressed = self.fear > human.get("suppressedThresholdStop" if self.suppressed else "suppressedThresholdStart", 20)
        self.pinned = self.fear > human.get("pinnedThresholdStop" if self.pinned else "pinnedThresholdStart", 50)

    def step(self, dt, far, facing, human):
        """dt 초를 보냄. far: 표적까지의 거리(없으면 None), facing: 총구가 표적을 향하는지. 이번에 쏜 탄들의 명중률 목록."""
        if self.gun is None or self.health <= 0:
            return []
        self.calm(dt, human)
        gun, fired = self.gun, []
        self.time -= dt
        if self.phase == "reload":
            if self.time <= 0:
                self.left, self.phase = gun.rounds, "down"
            return fired
        if self.left <= 0:
            self.phase, self.time = "reload", gun.reload_empty
            return fired
        if far is None:
            if self.phase != "down":
                self.put_down()
            elif self.left < gun.rounds / 3:
                self.phase, self.time = "reload", gun.reload
            return fired
        if self.phase == "down":
            self.phase, self.time = "raise", gun.ready
        near, end, kind = gun.attack(far)
        if self.phase in ("raise", "reset") and self.time <= 0:
            aim = between(near, end, kind.get("minAimTime", 500), kind.get("maxAimTime", 500), far) / 1000
            if self.suppressed:
                aim *= 1 + human.get("suppressedAimTimePercent", 0) / 100
            self.phase, self.time = "aim", aim
        if self.phase == "aim":
            if not facing:
                self.time = max(self.time, 0.05)  # 표적을 향한 뒤에야 쏨
            elif self.time <= 0:
                low, high = int(kind.get("minShots", 1)), int(kind.get("maxShots", 1))
                self.shots = 10**6 if high < 0 else self.rng.randint(low, max(low, high))
                self.phase, self.shot, self.time = "fire", 0, 0.0
        while self.phase == "fire" and self.time <= 0 and facing and self.left > 0:
            base = between(*gun.accuracy, far) * gun.ammo_multiply + gun.ammo_add
            base += kind.get("accuracyAdd", 0) + self.shot * kind.get("followupShotAccuracyAdd", 0)
            if self.suppressed:
                base += human.get("suppressedAccuracyPercent", 0)
            fired.append((max(base, 5.0) / 100, gun.critical.at(far) + kind.get("critChanceAdd", 0)))
            self.left, self.shot, self.shots = self.left - 1, self.shot + 1, self.shots - 1
            self.time += 1 / (kind.get("roundsPerSecondOverride") or gun.rate)
            if self.shots <= 0:
                self.phase, self.time = "reset", kind.get("resetTime", 300) / 1000
        self.time = max(self.time, 0.0) if self.phase == "fire" else self.time
        return fired

    def take(self, gun, shot, far, side, covered, human):
        """탄 하나를 맞거나 피함. side: 정면에서 본 탄이 온 각도(도). covered: 낮은 엄폐물 뒤인지. 일어난 일을 돌려줌."""
        accuracy, critical = shot
        hit = self.rng.random() < min(accuracy, 1.0)
        if hit and covered:
            hit = self.rng.random() >= human.get("coverBlockPercent", 50) / 100
        if not hit:
            self.fear = min(self.fear + human.get("suppressionNearMiss", 2), human.get("suppressionMax", 65))
            return "빗나감"
        self.fear = min(self.fear + human.get("suppressionHitMe", 8), human.get("suppressionMax", 65))
        for arcs in self.armor:
            half, chance, level = next((a for a in arcs if side <= a[0]), arcs[-1])
            if self.rng.random() < chance and level >= gun.pierce.at(far):
                return "방탄복에 막힘"
        if self.rng.random() * 100 < critical:
            self.health = 0.0
            return "치명타"
        self.health = max(self.health - gun.damage.at(far), 0.0)
        return "명중"


class Gunfight:
    """환경 하나의 총격전: 로봇 하나와 모든 적."""

    def __init__(self, arsenal, units, brain, env, watcher, weapon, unit, seed=None):
        self.arsenal, self.units, self.brain, self.env, self.watcher = arsenal, units, brain, env, watcher
        self.weapon, self.unit, self.rng = weapon, unit, random.Random(seed)
        self.reset()

    def reset(self):
        items, recover = self.arsenal.person(self.unit)
        gun = self.arsenal.gun(self.weapon) or self.arsenal.gun("M16A4")
        self.robot = Fighter(gun, self.arsenal.armor(items), 100.0, recover, self.rng)
        self.foes, self.target, self.look, self.log, self.lines, self.wait = {}, None, 0.0, [], [], 0.0
        self.happened = []  # 영상의 효과와 소리에 쓸 일들

    def foe(self, k):
        u = self.units.units[k]
        armed = u["weapon"] or (PICKED_UP if self.units.st[self.env][k].get("armed") else None)
        if k not in self.foes:
            items, recover = self.arsenal.person(u["template"])
            self.foes[k] = Fighter(None, self.arsenal.armor(items), float(u.get("health", 100)), recover, self.rng)
        f = self.foes[k]
        if armed and f.gun is None:
            f.gun = self.arsenal.gun(armed)
            f.left = f.gun.rounds if f.gun else 0
        return f

    def wanted(self, k):
        """쏠 적인지. 게임에서 isVIP 인 적(HVT)은 생포 대상이라 쏘지 않음."""
        return not self.arsenal.is_vip(self.units.units[k]["template"])

    def _covered(self, eye, foot, screens):
        """몸은 보이는데 허리 아래가 바로 앞의 낮은 물건에 가려졌는지."""
        low = np.array([[*foot, 0.5]])
        if not self.watcher.sight.walls_block(np.array([*eye, 1.3]), low)[0]:
            return False
        d = np.asarray(eye, float) - foot
        near = foot + d / max(np.linalg.norm(d), 1e-6) * 1.5
        return bool(self.watcher.sight.walls_block(np.array([*near, 0.5]), low)[0])

    def step(self, dt, slow, pos, aim, busy, screens):
        """pos: 로봇 (x, y). aim: 총구 방향(rad). busy: 두 손이 바쁨(차기, 던지기 등). slow: 적의 시간 배율.

        로봇이 겨눠야 할 방향을 돌려줌(표적이 없으면 None).
        """
        self.busy = busy
        now, human, st = screens(), self.arsenal.human, self.units.st[self.env]
        alive = {k: np.array(st[k]["pos"][:2]) for k in self.units.alive(self.env)}
        self.lines = [(a, b, t - dt) for a, b, t in self.lines if t > dt]
        # ---- 로봇
        sees = {}
        if not busy:
            self.look -= dt
            if self.look <= 0 or self.target not in alive:
                self.look = 0.1
                sees = self.watcher.visible(pos, aim, {k: p for k, p in alive.items() if self.wanted(k)}, now)
                self.seen = sees
            sees = {k: v for k, v in getattr(self, "seen", {}).items() if k in alive}
        eye = np.array([*pos, 1.2])
        if self.target is not None:  # 겨누던 적은 시야각 밖으로 나가도 가리지 않으면 계속 쫓음
            gone = self.target not in alive or busy
            hidden = not gone and not self.watcher.sight.sees(eye, alive[self.target], now)
            self.wait = self.wait + dt if hidden else 0.0
            if gone or self.wait > 0.4:
                self.target = None
        if self.target is None and sees:
            self.target, self.wait = min(sees, key=sees.get), 0.0
            self.log.append(f"적 {self._name(self.target)} 발견 ({sees[self.target]:.1f} m)")
        want, far, facing = None, None, False
        if self.target is not None:
            d = alive[self.target] - pos
            want, distance = math.atan2(d[1], d[0]), float(np.linalg.norm(d))
            far = distance if self.wait == 0 else None
            body = max(FACING, math.atan2(0.2, distance))  # 가까우면 몸이 크게 보임
            facing = abs((want - aim + math.pi) % (2 * math.pi) - math.pi) < body
        before = self.robot.phase
        shots = self.robot.step(dt, far, facing, human)
        if self.robot.phase == "reload" != before:
            self.log.append("로봇 재장전")
            self.happened.append(dict(kind="sound", name="rifle_reld" if self.robot.left else "rifle_reldempt"))
        if shots:
            k, foe = self.target, self.foe(self.target)
            covered = self._covered(pos, alive[k], now)
            facing_of = st[k]["yaw"] + math.pi / 2
            side = abs((math.atan2(-d[1], -d[0]) - facing_of + math.pi) % (2 * math.pi) - math.pi)
            for shot in shots:
                if foe.health <= 0:
                    break
                what = foe.take(self.robot.gun, shot, far, math.degrees(side), covered, human)
                self.lines.append((np.array([*pos, 1.0]), np.array([*alive[k], 1.2]), 0.06))
                self._shot("robot", self.robot.gun, np.array([*pos, 1.0]), np.array([*alive[k], 1.2]), what, foe.health <= 0)
                if what != "빗나감":
                    st[k]["hit"] = tuple(pos)  # 맞은 동작에 쓸, 탄이 온 곳
                if foe.health <= 0:
                    self.units.kill(k, [self.env])
                    self.log.append(f"적 {self._name(k)} 사살 ({what}, {far:.1f} m)")
                    self._saw_death(k, alive, now)
                elif what != "빗나감" and self.brain:
                    self.brain.tell(k, "SELF_TOOK_DAMAGE", tuple(pos))
            self._heard(pos, self.robot.gun.loud, now)
        # ---- 적
        if self.brain:
            for k in list(alive):
                if st[k]["alive"]:
                    self._enemy(k, dt * slow, pos, aim, alive[k], now, human)
        return want

    def _enemy(self, k, dt, pos, aim, at, now, human):
        m, foe = self.brain._mind(k), self.foe(k)
        d = pos - at
        far = float(np.linalg.norm(d))
        engaged = m["do"] == "ENGAGE_ENEMY" and m["stun"] <= 0 and foe.gun is not None and not foe.pinned
        sight = engaged and far <= foe.gun.reach and m["saw"] == 0 and self.watcher.sight.sees(np.array([*at, 1.5]), pos, now)
        facing = False
        if sight:
            error = math.atan2(d[1], d[0]) - (self.units.st[self.env][k]["yaw"] + math.pi / 2)
            facing = abs((error + math.pi) % (2 * math.pi) - math.pi) < FACING
        shots = foe.step(dt, far if sight else None, facing, human)
        if not shots:
            return
        self.units.st[self.env][k]["fired"] = True  # 쏘는 동작에 씀
        side = abs((math.atan2(-d[1], -d[0]) - aim + math.pi) % (2 * math.pi) - math.pi)
        covered = self._covered(at, pos, now)
        for shot in shots:
            if self.robot.health <= 0:
                break
            what = self.robot.take(foe.gun, shot, far, math.degrees(side), covered, human)
            self.lines.append((np.array([*at, 1.3]), np.array([*pos, 0.9]), 0.06))
            way = d / max(far, 1e-6)
            self._shot(k, foe.gun, np.array([*(at + way * 0.6), 1.3]), np.array([*pos, 0.9]), what, False)
            if what != "빗나감":
                if self.target is None and not self.busy and self.wanted(k):
                    self.target, self.wait = k, 0.0  # 시야 밖에서 맞았으면 쏜 적을 향해 돎
                self.log.append(f"로봇이 {self._name(k)}의 총에 맞음: {what} (체력 {self.robot.health:.0f})")
        self._heard(at, foe.gun.loud, now, but=k)

    def _shot(self, who, gun, muzzle, body, what, dead):
        self.happened.append(dict(kind="shot", who=who, gun=gun.name, muzzle=muzzle, body=body, what=what, dead=dead))

    def _heard(self, at, reach, now, but=None):
        if not self.brain:
            return
        for k in self.units.alive(self.env):
            if k != but and self.brain._mind(k)["do"] != "ENGAGE_ENEMY" and self.brain._hears(k, at, reach, now):
                self.brain.tell(k, "HEAR_COMBAT", tuple(at))

    def _saw_death(self, dead, alive, now):
        if not self.brain:
            return
        for k in self.units.alive(self.env):
            if k != dead and self.brain._sees(k, alive[dead], now):
                self.brain.tell(k, "SEE_DEAD_FRIENDLY", tuple(alive[dead]))

    def _name(self, k):
        return f"{self.units.units[k]['template']}({k}번)"
