"""게임의 규칙으로 적을 알아보고, 한 명씩 차례로 응시합니다. (numpy 만 사용)

게임 데이터(유닛의 FOV 항목)에 있는 플레이어 요원의 값:
    degrees 90, distanceMeters 999, eyeRadiusMeters 0.6
즉 앞쪽 90도 안이면 거리와 상관없이 보이고, 0.6 m 안은 방향과 상관없이 알아챕니다.
벽, 키 큰 가구, 닫힌 문과 커튼은 시야를 막고 유리창은 막지 않습니다.
"""

import math

import numpy as np

FOV_DEG = 90.0
NEAR_M = 0.6
EYE = 1.2  # G1 의 눈높이(m)
BODY_POINTS = [(0.0, 1.6), (0.0, 1.1), (0.18, 1.3), (-0.18, 1.3)]  # 적의 몸에서 볼 곳: (옆, 높이)
LOOK_S = 1.0  # 응시하는 시간
FRONT_DEG = 10.0  # 정면으로 치는 각도
CHECK_S = 0.1  # 새 적을 찾는 간격
SHUT = math.radians(12)  # 이보다 덜 열린 문은 닫힌 것으로 침
LOST_S = 0.5  # 이만큼 안 보이면 응시를 그만둠 (나중에 다시 보이면 처음부터)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


class Sight:
    """맵에서 두 점 사이가 가리는지 판단합니다."""

    def __init__(self, manifest):
        s = np.array(manifest["g1_sight"], float)  # [가운데 x, y, 방향, 반 가로, 반 세로, 아래 z, 위 z]
        self.center, self.half = s[:, :2], s[:, 3:5]
        self.cos, self.sin, self.low, self.high = np.cos(s[:, 2]), np.sin(s[:, 2]), s[:, 5], s[:, 6]
        self.doors = [i for i in manifest["items"] if i["kind"] == "door"]
        self.openings = [i for i in manifest["items"] if i.get("normal") and i["kind"] in ("door", "window", "glass")]
        self.curtains = [i for i in manifest["items"] if i["kind"] == "curtain"]

    def walls_block(self, eye, points, but=None):
        """eye (3,) 에서 points (n, 3) 를 볼 때 고정물에 가리는지 (n,). but: 빼고 볼 고정물."""
        d = points - eye
        o = eye[:2] - self.center
        near = np.zeros((len(points), len(o)))
        far = np.ones_like(near)
        for axis in (0, 1):
            c, n = (self.cos, self.sin) if axis == 0 else (-self.sin, self.cos)
            start = o[:, 0] * c + o[:, 1] * n
            step = d[:, :1] * c + d[:, 1:2] * n
            self._clip(near, far, start, step, -self.half[:, axis], self.half[:, axis])
        self._clip(near, far, np.full(len(o), eye[2]), np.repeat(d[:, 2:3], len(o), 1), self.low, self.high)
        hit = near < far
        if but is not None:
            hit &= ~but
        return hit.any(1)

    @staticmethod
    def _clip(near, far, start, step, low, high):
        step = np.where(np.abs(step) < 1e-9, 1e-9, step)
        a, b = (low - start) / step, (high - start) / step
        np.maximum(near, np.minimum(a, b), out=near)
        np.minimum(far, np.maximum(a, b), out=far)

    def screens(self, angle_of):
        """문짝과 커튼을 위에서 본 선분들. angle_of(번호): 문은 열린 각도(rad), 커튼은 열린 정도(0~1)."""
        out = []
        for door in self.doors:
            n = np.array(door["normal"][:2])
            latch = np.array([n[1], -n[0]])
            hinge = np.array(door["pos"][:2]) - latch * (door["width"] / 2 - 0.05)
            a = angle_of(door["id"])
            if abs(a) < SHUT:  # 닫힌 문은 문틀까지 꽉 막음 (문짝 양옆의 틈으로 보이지 않게)
                center, half = np.array(door["pos"][:2]), latch * (door["width"] / 2 + 0.15)
                out.append((center - half, center + half))
                continue
            out.append((hinge, hinge + (door["width"] - 0.1) * (math.cos(a) * latch + math.sin(a) * n)))
        for c in self.curtains:
            if angle_of(c["id"]) < 0.5:
                n = np.array(c["normal"][:2])
                side = np.array([n[1], -n[0]]) * 0.65
                out.append((np.array(c["pos"][:2]) - side, np.array(c["pos"][:2]) + side))
        return np.array([s[0] for s in out]), np.array([s[1] for s in out])

    def sees(self, eye, foot, screens):
        """eye (3,) 에서 발이 foot (2,) 에 있는 사람의 몸이 조금이라도 보이는지."""
        flat = foot - eye[:2]
        side = np.array([-flat[1], flat[0]]) / max(np.linalg.norm(flat), 1e-6)
        points = np.array([[*(foot + side * s), z] for s, z in BODY_POINTS])
        hidden = self.walls_block(eye, points) | crosses(eye[:2], points[:, :2], *screens)
        # 벽이나 문에 붙어 선 사람의 어깨가 반대편으로 삐져나와 보이지 않게, 몸 가운데와 이어진 곳만 봄
        middle = np.array([*foot, 1.3])
        hidden |= self.walls_block(middle, points) | crosses(foot, points[:, :2], *screens)
        return bool((~hidden).any())

    def carries(self, source, foot, screens, opening=False):
        """source (2,) 에서 난 소리가 벽과 닫힌 문을 지나지 않고 곧장 foot (2,) 까지 가는지.

        opening: 소리가 문이나 창문 자리에서 난 경우. 그 문이 막지 않도록 듣는 사람 쪽으로 조금 나온 곳에서 잼.
        """
        source, foot = np.asarray(source, float), np.asarray(foot, float)
        far = np.linalg.norm(foot - source)
        if far < 0.05:
            return True
        starts = [source]
        if opening:
            item = min(self.openings, key=lambda i: math.dist(i["pos"][:2], source))
            center, normal = np.array(item["pos"][:2]), np.array(item["normal"][:2])
            side = 1.0 if (foot - center) @ normal > 0 else -1.0
            along = np.array([-normal[1], normal[0]])
            starts = [center + side * 0.3 * normal + s * along for s in (0.0, 0.35, -0.35)]
        o = source - self.center  # 터진 드럼통처럼 소리가 난 물건 자신은 소리를 막지 않음
        own = (np.abs(o[:, 0] * self.cos + o[:, 1] * self.sin) <= self.half[:, 0]) & (
            np.abs(o[:, 1] * self.cos - o[:, 0] * self.sin) <= self.half[:, 1]
        )
        ear = np.array([[*foot, 1.5]])
        for start in starts:
            eye = np.array([*start, 1.2])
            if not (self.walls_block(eye, ear, own) | crosses(eye[:2], ear[:, :2], *screens))[0]:
                return True
        return False


def crosses(p, q, a, b):
    """선분 p-q[i] 가 선분 a[j]-b[j] 중 하나라도 만나는지 (i 마다)."""
    q, a, b = q[:, None], a[None], b[None]

    def side(u, v, w):
        return (v[..., 0] - u[..., 0]) * (w[..., 1] - u[..., 1]) - (v[..., 1] - u[..., 1]) * (w[..., 0] - u[..., 0])

    return ((side(p, q, a) * side(p, q, b) < 0) & (side(a, b, p) * side(a, b, q) < 0)).any(1)


class Watcher:
    """로봇 하나의 응시 상태. 적은 한 번씩만 응시합니다."""

    def __init__(self, sight, fov=FOV_DEG):
        self.sight, self.fov = sight, fov
        self.reset()

    def reset(self):
        self.done, self.now, self.time, self.lost, self.until = set(), None, 0.0, 0.0, 0.0

    def visible(self, pos, yaw, enemies, screens):
        """지금 보이는 적 {번호: 거리}. pos 는 로봇의 (x, y), enemies 는 {번호: (x, y)}."""
        eye, out = np.array([pos[0], pos[1], EYE]), {}
        for k, e in enemies.items():
            d = np.asarray(e, float) - pos
            far = float(np.linalg.norm(d))
            inside = abs(wrap(math.atan2(d[1], d[0]) - yaw)) <= math.radians(self.fov / 2)
            if (far <= NEAR_M or inside) and self.sight.sees(eye, np.asarray(e, float), screens):
                out[k] = far
        return out

    def step(self, dt, pos, yaw, enemies, screens):
        """바라볼 방향(rad)을 돌려줍니다. 볼 적이 없으면 None. 두 번째 값은 이번에 생긴 일.

        screens 는 문짝과 커튼의 위치를 계산하는 함수입니다. 필요할 때만 부릅니다.
        """
        event = None
        if self.now is not None and self.now not in enemies:
            self.now = None
        if self.now is None:
            self.until -= dt
            if self.until > 0:
                return None, None
            self.until = CHECK_S
            rest = {k: e for k, e in enemies.items() if k not in self.done}
            fresh = self.visible(pos, yaw, rest, screens()) if rest else {}
            if not fresh:
                return None, None
            self.now, self.time, self.lost = min(fresh, key=fresh.get), 0.0, 0.0
            event = ("found", self.now, fresh[self.now])
        d = np.asarray(enemies[self.now], float) - pos
        aim = math.atan2(d[1], d[0])
        eye = np.array([pos[0], pos[1], EYE])
        # 돌아보는 중에는 시야각 밖일 수 있으므로, 가렸는지만 확인
        self.lost = 0.0 if self.sight.sees(eye, np.asarray(enemies[self.now], float), screens()) else self.lost + dt
        if self.lost == 0 and abs(wrap(aim - yaw)) < math.radians(FRONT_DEG):
            self.time += dt
        if self.time >= LOOK_S:
            event = ("done", self.now, float(np.linalg.norm(d)))
            self.done.add(self.now)
            self.now, self.until = None, 0.0
        elif self.lost > LOST_S:
            event = ("lost", self.now, float(np.linalg.norm(d)))
            self.now = None
        return aim, event
