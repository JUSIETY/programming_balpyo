"""DK2 계획(read_dk2_plan.py 의 결과)을 G1 이 순서대로 할 일 목록으로 바꿉니다.

    python plan_steps.py wooddoorsareeasy        # 할 일 목록 출력

할 일은 다섯 가지입니다.
    walk    path 를 따라 걷기
    turn    yaw(도) 를 보게 제자리에서 돌기
    hold    seconds 초 서 있기
    action  name(kick_left, kick_right, open) 동작을 하고 door 번호의 문을 염
            name 이 throw 면 item 을 through 를 지나 land 에 던지고, curtain 이면 door 번호의 커튼을 걷음
            문을 여는 일과 그 앞의 turn 에는 if_shut 이 있어서, 그때 문이 이미 열려 있으면 둘 다 건너뜀

게임은 문 근처에서 명령만 내려도 요원이 알아서 자리를 잡지만, 로봇은 자리를 정해 줘야 합니다.
그래서 문 옆 벽 뒤(계획에서 명령이 찍힌 쪽)에 숨어서 문을 차거나 열게 하고, 열린 뒤에 문 가운데로 들어가게 합니다.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from map_doors import open_wider, opened, room

ACTION_FILE = Path(__file__).resolve().parent / "motions_g1" / "moves" / "rifle_actions.npz"
COVER = 0.66  # 문 가운데에서 옆으로 최소 이만큼(m) 떨어져, 문틀(0.5 m) 바깥의 벽 뒤에 섬
FROM_WALL = 0.34  # 벽 가운데 선에서 최소 이만큼 떨어짐(m)
BODY = {"open": 0.38}  # 설 자리에서 벽과 가구까지 필요한 거리(m). 차기는 아래 값
BODY_KICK = 0.39  # 돌 때 엉덩이가 벽이나 가구에 닿으면 넘어짐 (0.32 에서는 2/3 가 넘어졌음)
AIM = 0.30  # 문 가운데에서 이만큼 옆(서 있는 쪽)의 문짝을 차거나 밂(m)
IN_FRONT = 0.45  # 문이 열린 뒤, 문 앞 이만큼에서 문 가운데로 들어섬(m)
BEYOND = 0.55  # 문을 지나 이만큼은 똑바로 감(m)
CLEAR_LEAF = 0.32  # 열린 문짝과 길 사이의 거리(m)
LEAD_IN = 0.35  # 설 자리로 똑바로 들어가는 거리(m)
LURCH = 0.12  # 돌기 시작할 때 몸이 앞으로 쏠리는 거리(m)
SWEEP_ROOM = 0.36  # 쏠렸을 때도 벽과 가구까지 남아야 하는 거리(m)
HOLD_S = 2.0  # hold 점에서 서 있는 시간. 게임 계획에는 시간이 없음
DOOR_ACTION = {"kick": "kick", "open": "open", "throw_through_door": "open"}
SPIN_ROOM = 0.40  # 투척하거나 커튼을 걷으려고 돌 자리에 필요한 거리(m)
FROM_CURTAIN = 0.42  # 커튼에서 이만큼 떨어져 섬(m)


NAMES = {
    "kick_left": "문 옆에서 왼발로 차기", "kick_right": "문 옆에서 오른발로 차기", "open": "문 옆에서 문 열기",
    "throw": "던지기", "curtain": "커튼 걷기",
}  # fmt: skip
ITEM_NAMES = {"frag": "수류탄", "flash": "섬광탄"}


def polyline(points):
    """거의 겹치는 점을 뺀 점 목록."""
    out = [np.asarray(points[0], float)]
    for p in points[1:]:
        if np.linalg.norm(np.asarray(p, float) - out[-1]) > 0.02:
            out.append(np.asarray(p, float))
    return out


class Planner:
    def __init__(self, unit, doors, solids, curtains=None):
        self.curtains = curtains or {}
        self.path = np.array(unit["path"], float)
        self.points = sorted((p for p in unit["points"] if p["action"] != "off_path"), key=lambda p: p["index"])
        self.doors, self.solids = doors, solids
        self.steps, self.notes = [], []
        z = np.load(ACTION_FILE, allow_pickle=False)
        self.contact = {str(n): z[f"{n}_contact"][1:3].astype(float) for n in z["actions"]}
        self.straighten()
        self.add_missing_doors()
        self.avoid_leaves()
        self.here = self.path[0]
        self.at = 0  # 경로에서 어디까지 처리했는지

    def walk(self, points):
        pts = polyline([self.here, *points])
        if len(pts) < 2:
            return
        if self.steps and self.steps[-1]["do"] == "walk":  # 이어지는 걷기는 하나로
            self.steps[-1]["path"] += [p.round(3).tolist() for p in pts[1:]]
        else:
            self.steps.append({"do": "walk", "path": [p.round(3).tolist() for p in pts]})
        self.here = pts[-1]

    def pause(self):
        self.steps.append({"do": "hold", "seconds": HOLD_S})

    @staticmethod
    def frame(door):
        """문의 가운데, 문에 수직인 방향, 문과 나란한 방향."""
        normal = np.array(door["normal"][:2], float)
        return np.array(door["pos"][:2], float), normal, np.array([-normal[1], normal[0]])

    def straighten(self):
        """문 근처(앞뒤 0.7 m)의 길을 문 가운데 선으로 모읍니다. 문짝을 빼면 통로가 85 cm 라서 비켜 갈 틈이 없음."""
        for door in self.doors.values():
            center, normal, along = self.frame(door)
            i = self.crossing(center, normal, along, door["width"], 0)
            while i is not None:
                d, side = (self.path - center) @ normal, (self.path - center) @ along
                lo, hi = i, i + 1
                while lo > 0 and abs(d[lo - 1]) < 0.7 and abs(side[lo - 1]) < 0.8:
                    lo -= 1
                while hi < len(d) - 1 and abs(d[hi + 1]) < 0.7 and abs(side[hi + 1]) < 0.8:
                    hi += 1
                k = slice(lo, hi + 1)
                w = np.clip((np.abs(d[k]) - 0.35) / 0.35, 0, 1)
                w = w * w * (3 - 2 * w)
                self.path[k] -= ((1 - w) * side[k])[:, None] * along
                i = self.crossing(center, normal, along, door["width"], i + 1)

    def avoid_leaves(self):
        """열린 문짝이 길 옆에 서 있으므로, 문을 지난 뒤의 길을 문짝에서 떨어뜨립니다."""
        for p in self.points:
            if p["action"] not in DOOR_ACTION or p["target"] not in self.doors:
                continue
            door = self.doors[p["target"]]
            center, normal, _ = self.frame(door)
            i = self.crossing(center, normal, np.array([-normal[1], normal[0]]), door["width"], p["index"])
            if i is None:
                continue
            latch = np.array([normal[1], -normal[0]])  # 경첩에서 손잡이 쪽
            away, deg = opened(door, (self.path[i] - center) @ normal)
            normal = normal * away  # 문짝이 열려 있는 쪽 (로봇이 온 쪽의 반대)
            hinge = center - latch * (door["width"] / 2 - 0.05)
            length, a = door["width"] - 0.1, math.radians(deg)
            leaf = math.cos(a) * latch + math.sin(a) * normal  # 열린 문짝이 뻗은 방향
            clear = math.sin(a) * latch - math.cos(a) * normal  # 문짝에서 통로 쪽
            along, off = (self.path - hinge) @ leaf, (self.path - hinge) @ clear
            deep = (self.path - center) @ normal
            least = CLEAR_LEAF - np.clip(along - length, 0, 0.3) * (CLEAR_LEAF + 0.3) / 0.3
            near = (deep > 0) & (along > 0) & (along < length + 0.3) & (off > -0.7)
            move = np.where(near & (off < least), least - off, 0.0)
            move[: i + 1] = 0
            # 문짝을 돌아가는 길이 각지지 않게 앞뒤로 조금 퍼뜨림
            wide = np.array([move[max(k - 4, 0) : k + 5].max() for k in range(len(move))])
            smooth = np.convolve(np.pad(wide, 4, mode="edge"), np.ones(9) / 9, mode="valid")
            smooth[: i + 1] = 0
            self.path += np.maximum(smooth, move)[:, None] * clear

    def add_missing_doors(self):
        """명령 없이 지나가는 문은 게임에서도 요원이 알아서 엽니다. 여는 동작을 넣어 줌."""
        told = {p.get("target") for p in self.points if p["action"] in DOOR_ACTION}
        for door in self.doors.values():
            i = None if door["id"] in told else self.crossing(*self.frame(door), door["width"], 0)
            if i is not None:
                self.points.append({"index": max(i - 1, 0), "action": "open", "target": door["id"]})
                self.notes.append(f"{door['id']}번 문: 계획에 명령이 없지만 길이 지나가서 여는 동작을 넣음")
        self.points.sort(key=lambda p: p["index"])

    def crossing(self, center, normal, along, width, start):
        """경로가 문을 지나는 자리(바로 앞 점의 번호). 없으면 None."""
        d = (self.path - center) @ normal
        side = (self.path - center) @ along
        for i in range(start, len(d) - 1):
            if (d[i] > 0) != (d[i + 1] > 0) and min(abs(side[i]), abs(side[i + 1])) < width / 2:
                return i
        return None

    def beside(self, center, normal, along, point, name):
        """문 옆 벽 뒤에 설 자리와 방향. normal 은 로봇이 있는 쪽, point 는 계획에서 명령이 찍힌 점.

        행동마다 발이나 손이 닿는 곳(contact)이 정해져 있어서, 그곳이 문짝에 오도록 자리와 방향을 정합니다.
        """
        side = 1.0 if (point - center) @ along >= 0 else -1.0  # 계획의 점이 있는 쪽 벽
        along = along * side
        right = np.array([-normal[1], normal[0]])  # 로봇이 문을 볼 때 오른쪽
        if name == "kick":
            name = "kick_right" if along @ right > 0 else "kick_left"
        contact = self.contact[name]
        reach = float(np.linalg.norm(contact))
        target = np.array([AIM, 0.03])  # (옆, 벽에서 떨어진 거리)
        want = np.array([(point - center) @ along, (point - center) @ normal]) - target
        angle = math.atan2(max(want[0], 0.0), max(want[1], 1e-3))  # 벽에 수직인 방향에서 옆으로 튼 각도
        low = math.asin(min((COVER - AIM) / reach, 1.0))
        high = math.acos(min((FROM_WALL - target[1]) / reach, 1.0))
        angle = min(max(angle, low), max(high, low))

        def put(a):
            spot = target + reach * np.array([math.sin(a), math.cos(a)])
            return center + along * spot[0] + normal * spot[1]

        # 가구에 몸이 닿으면 빈 자리가 나올 때까지 조금씩 옮겨 봄. 되도록 벽 뒤(low 이상)에서 찾음
        tries = sorted(np.linspace(0, max(high, low), 40), key=lambda a: abs(a - angle) + 2.0 * max(low - a, 0))
        need = BODY.get(name, BODY_KICK)
        behind = [a for a in [angle, *tries] if a >= low - 1e-6]
        # 1) 벽 뒤에서 넉넉한 자리  2) 벽 뒤가 좁으면 문 쪽으로 조금 나와서라도 돌 수 있는 자리  3) 그것도 없으면 가장 넓은 자리
        angle = next((a for a in behind if room(self.solids, put(a)) > need), None) or next(
            (a for a in tries if room(self.solids, put(a)) > need), None
        ) or max(tries, key=lambda a: room(self.solids, put(a)))
        place = put(angle)
        to = center + along * target[0] + normal * target[1] - place
        yaw = math.atan2(to[1], to[0]) - math.atan2(contact[1], contact[0])
        return name, place, math.degrees(math.atan2(math.sin(yaw), math.cos(yaw)))

    def approach(self, points, spot, yaw):
        """설 자리까지 가는 길. 돌 때 몸이 앞으로 쏠리므로, 도는 내내 벽과 가구를 향하지 않는 방향으로 도착하게 합니다.

        자리 근처의 길을 잘라 내고, 자리 앞 LEAD_IN 미터에서 어느 쪽으로 들어갈지 골라 봅니다.
        """
        points = [np.asarray(q, float) for q in points]
        keep = [self.here]
        for q in points:
            if np.linalg.norm(q - spot) < 2 * LEAD_IN and self.free(keep[-1], spot, 0.3):
                break
            keep.append(q)
        yaw = math.radians(yaw)
        best = None
        for h in np.linspace(-math.pi, math.pi, 24, endpoint=False):
            enter = spot - LEAD_IN * np.array([math.cos(h), math.sin(h)])
            if not (self.free(enter, spot, 0.3) and self.free(keep[-1], enter, 0.3)):
                continue
            turn = (yaw - h + math.pi) % (2 * math.pi) - math.pi
            sweep = h + turn * np.linspace(0, 1, 9)
            tight = min(room(self.solids, spot + LURCH * np.array([math.cos(a), math.sin(a)])) for a in sweep)
            leg = enter - keep[-1]
            bend = abs((h - math.atan2(leg[1], leg[0]) + math.pi) % (2 * math.pi) - math.pi)
            cost = 6 * max(SWEEP_ROOM - tight, 0) + np.linalg.norm(leg) + 0.25 * bend + 0.1 * abs(turn)
            if best is None or cost < best[0]:
                best = (cost, enter)
        return [*points, spot] if best is None else [*keep[1:], best[1], spot]

    def free(self, a, b, need):
        """a 에서 b 까지 똑바로 갈 때 벽과 가구에서 need 미터 이상 떨어지는지."""
        n = max(int(np.linalg.norm(np.asarray(b) - a) / 0.05), 1)
        return all(room(self.solids, a + (np.asarray(b) - a) * t) > need for t in np.linspace(0, 1, n + 1))

    def door(self, p, door, name):
        center, normal, along = self.frame(door)
        cmd = max(p["index"], self.at)
        cross = self.crossing(center, normal, along, door["width"], cmd)
        before = self.path[cmd] if cross is None else self.path[max(cross - 1, 0)]
        if (before - center) @ normal < 0:
            normal = -normal  # normal 은 로봇이 있는 쪽을 가리킴
        gap = (self.path - center) @ normal
        latch = np.array([door["normal"][1], -door["normal"][0]])  # 경첩에서 손잡이 쪽
        point = np.array(p["pos"]) if "pos" in p else center + latch * COVER + normal * 0.5
        name, spot, yaw = self.beside(center, normal, latch, point, name)
        self.walk(self.approach(self.path[self.at : cmd + 1], spot, yaw))
        self.steps.append({"do": "turn", "yaw": round(yaw, 1), "if_shut": p["target"]})
        self.steps.append({"do": "action", "name": name, "door": p["target"], "if_shut": p["target"]})
        if p["action"] == "throw_through_door" and "land" in p:
            self.throw(p)
        if cross is None:
            self.at = cmd
            return
        turn_off, stand = cmd, IN_FRONT
        self.walk([center + normal * IN_FRONT])
        # 문 가운데로 똑바로 통과. 경로가 그 전에 꺾이면 거기까지만
        ahead = range(cross + 1, len(self.path))
        depth, rejoin = 0.0, len(self.path) - 1
        for i in ahead:
            depth = max(depth, -gap[i])
            if -gap[i] >= BEYOND or -gap[i] < depth - 0.05:
                rejoin = i
                break
        leave = center - normal * min(max(depth, 0.25), BEYOND)
        # 문을 지나는 동안 걸린 멈춤 점은 가운데 선 위로 옮겨서 함
        for q in self.points:
            if turn_off < q["index"] <= rejoin and q["action"] == "hold":
                t = np.clip((np.array(q["pos"]) - center) @ normal, -min(max(depth, 0.25), BEYOND), stand)
                self.walk([center + normal * t])
                self.pause()
                q["done"] = True
        self.walk([leave])
        self.at = rejoin

    def spot_near(self, point, most=0.6):
        """point 근처에서 돌 자리가 있는 가장 가까운 곳."""
        point = np.asarray(point, float)
        if room(self.solids, point) > SPIN_ROOM:
            return point
        best = (1e9, point)
        for r in np.arange(0.05, most + 0.01, 0.05):
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                q = point + r * np.array([math.cos(a), math.sin(a)])
                if r < best[0] and room(self.solids, q) > SPIN_ROOM and self.free(point, q, 0.2):
                    best = (r, q)
        return best[1]

    def throw(self, p):
        """지금 선 자리에서 계획의 방향으로 던짐."""
        # 문으로 던질 때는 문을 보고, 그 밖에는 떨어질 곳을 봄
        to = np.array(p["through"] if p["action"] == "throw_through_door" else p["land"]) - self.here
        self.steps.append({"do": "turn", "yaw": round(math.degrees(math.atan2(to[1], to[0])), 1)})
        item = p.get("item", "flash")
        if item not in ITEM_NAMES:
            self.notes.append(f"{p['index']}번째 점: 무엇을 던지는지 몰라서 섬광탄으로 함")
            item = "flash"
        self.steps.append({
            "do": "action", "name": "throw", "door": -1, "item": item, "through": p["through"], "land": p["land"],
        })  # fmt: skip

    def curtain(self, p):
        """커튼 앞에 서서 커튼을 걷음."""
        center, normal, along = self.frame(self.curtains[p["target"]])
        at = np.array(p["pos"], float)
        if (at - center) @ normal < 0:
            normal = -normal
        side = float(np.clip((at - center) @ along, -0.4, 0.4))
        spot = self.spot_near(center + normal * FROM_CURTAIN + along * side)
        i = max(p["index"], self.at)
        yaw = math.degrees(math.atan2(-normal[1], -normal[0]))
        self.walk(self.approach(self.path[self.at : i + 1], spot, yaw))
        self.at = i
        self.steps.append({"do": "turn", "yaw": round(yaw, 1), "if_shut": p["target"]})
        self.steps.append({"do": "action", "name": "curtain", "door": p["target"], "if_shut": p["target"]})

    def build(self):
        for p in self.points:
            if p.get("done"):
                continue
            name = DOOR_ACTION.get(p["action"])
            if name:
                if p["target"] not in self.doors:
                    self.notes.append(f"{p['index']}번째 점: 맵에 {p['target']}번 문이 없어서 건너뜀")
                    continue
                self.door(p, self.doors[p["target"]], name)
            elif p["action"] == "throw":
                i = max(p["index"], self.at)
                self.walk([*self.path[self.at : i + 1], self.spot_near(self.path[i])])
                self.at = i
                self.throw(p)
            elif p["action"] == "curtain" and p["target"] in self.curtains:
                self.curtain(p)
            elif p["action"] == "hold":
                i = max(p["index"], self.at)
                self.walk(self.path[self.at : i + 1])
                self.at = i
                self.pause()
            else:
                self.notes.append(f"{p['index']}번째 점: '{p['action']}' 은 아직 못 해서 건너뜀")
        self.walk(self.path[self.at :])
        return self.steps, self.notes


def make_steps(unit, manifest):
    """unit: read_plan 의 요원 하나. manifest: map_doors.open_wider 를 거친 맵 정보."""
    unit = json.loads(json.dumps(unit))  # 원본을 바꾸지 않게 복사
    doors, curtains = ({i["id"]: i for i in manifest["items"] if i["kind"] == k} for k in ("door", "curtain"))
    return Planner(unit, doors, manifest["g1_solids"], curtains).build()


def describe(s):
    """행동 하나를 글로."""
    if s["name"] == "throw":
        return f"{ITEM_NAMES[s['item']]} {NAMES['throw']} -> {s['land']}"
    return f"{NAMES[s['name']]} ({s['door']}번)"


def show(steps, notes):
    for n, s in enumerate(steps, 1):
        if s["do"] == "walk":
            length = np.linalg.norm(np.diff(np.array(s["path"]), axis=0), axis=1).sum()
            print(f"  {n:3d}. 걷기 {length:.1f} m -> {s['path'][-1]}")
        elif s["do"] == "turn":
            print(f"  {n:3d}. {s['yaw']:.0f}도 보기")
        elif s["do"] == "hold":
            print(f"  {n:3d}. {s['seconds']:.0f}초 멈춤")
        else:
            print(f"  {n:3d}. {describe(s)}")
    for note in notes:
        print("  참고:", note)


def main():
    from read_dk2_plan import MAPS, PLANS, newest_plan, read_plan

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map")
    ap.add_argument("--plans", type=Path, default=PLANS)
    ap.add_argument("--maps", type=Path, default=MAPS)
    ap.add_argument("--manifest", type=Path, help="맵 변환 결과 json (기본: maps_g1/<맵>.json)")
    a = ap.parse_args()
    manifest = a.manifest or Path(__file__).resolve().parent / "maps_g1" / f"{a.map}.json"
    man = open_wider(manifest)
    plan = read_plan(newest_plan(a.plans, a.map), a.maps / f"{a.map}.xml")
    for k, unit in enumerate(plan["units"], 1):
        print(f"요원 {k}")
        show(*make_steps(unit, man))


if __name__ == "__main__":
    main()
