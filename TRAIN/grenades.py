"""던진 수류탄과 섬광탄: 날아가는 궤적, 터지는 시각, 적에게 미치는 효과. (numpy 만 사용)

터지기까지의 시간, 반경, 기절 시간, 소리가 들리는 거리는 게임의 equipment/various.xml 값입니다.
게임 계획에는 지나가는 점(문이나 창문)과 떨어질 곳이 들어 있어서, 손 -> 지나가는 점 -> 떨어질 곳으로 날립니다.
"""

import math
import re

import numpy as np

SPEED = 7.0  # 날아가는 속도(m/s)
ARC = 0.35  # 포물선의 높이(m)
SHOW_S = 0.5  # 폭발을 그리는 시간
GAME_NAME = {"frag": "Frag Grenade", "flash": "Flashbang"}


class Kind:
    def __init__(self, text, name):
        body = re.search(rf'<Grenade name="{re.escape(name)}"(.*?)</Grenade>', text, re.S)[1]
        self.fuse = float(re.search(r'triggerTimeAfterTargetHitMsec="([\d.]+)"', body)[1]) / 1000
        self.sound = float(re.search(r'audibleDetonationSoundRadius="([\d.]+)"', body)[1])
        self.rings = []  # (반경, 피해, 피해 확률, 안쪽 기절 초, 바깥쪽 기절 초)
        for radius, ring in re.findall(r'<EffectRange radiusMeters="([\d.]+)">(.*?)</EffectRange>', body, re.S):
            hurt = re.search(r'<DamageEffect chancePercent="([\d.]+)" damage="([\d.]+)"', ring)
            stun = re.search(r'innerRangeTimeMSec="([\d.]+)" outerRangeTimeMSec="([\d.]+)"', ring)
            self.rings.append((
                float(radius), float(hurt[2]) if hurt else 0.0, float(hurt[1]) / 100 if hurt else 0.0,
                *((float(stun[1]) / 1000, float(stun[2]) / 1000) if stun else (0.0, 0.0)),
            ))  # fmt: skip
        self.rings.sort()

    def effect(self, far):
        """터진 곳에서 far 미터 떨어진 사람이 받는 (피해, 피해 확률, 기절 초). 밖이면 None."""
        inner = 0.0
        for radius, damage, chance, near_s, far_s in self.rings:
            if far <= radius:
                t = (far - inner) / max(radius - inner, 1e-6)
                return damage, chance, near_s + (far_s - near_s) * t
            inner = radius
        return None


def load_kinds(data_folder):
    text = (data_folder / "equipment" / "various.xml").read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    return {key: Kind(text, name) for key, name in GAME_NAME.items()}


class Thrown:
    """던진 것 하나."""

    def __init__(self, item, kind, hand, through, land):
        self.item, self.kind, self.time, self.done = item, kind, 0.0, False
        self.points = [np.asarray(hand, float), np.array([*through, 1.0]), np.array([*land, 0.05])]
        if np.linalg.norm(self.points[1][:2] - self.points[0][:2]) < 0.2:
            self.points.pop(1)
        gaps = [max(float(np.linalg.norm(b - a)) / SPEED, 0.05) for a, b in zip(self.points, self.points[1:], strict=False)]
        self.at = np.concatenate([[0.0], np.cumsum(gaps)])
        self.boom = float(self.at[-1]) + kind.fuse

    def where(self):
        i = int(np.searchsorted(self.at, self.time, side="right")) - 1
        if i >= len(self.points) - 1:
            return self.points[-1]
        t = (self.time - self.at[i]) / (self.at[i + 1] - self.at[i])
        p = self.points[i] + (self.points[i + 1] - self.points[i]) * t
        return p + np.array([0.0, 0.0, ARC * math.sin(math.pi * t)])

    def step(self, dt):
        """시간을 보냄. 방금 터졌으면 True."""
        self.time += dt
        if self.done or self.time < self.boom:
            return False
        self.done = True
        return True

    @property
    def gone(self):
        return self.time > self.boom + SHOW_S
