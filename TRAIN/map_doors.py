"""변환한 맵의 여닫이문을 게임처럼 벽이나 가구에 닿을 때까지 열리게 고칩니다.

변환기는 모든 문을 88도까지만 열지만, 게임의 문은 막는 것이 없으면 벽에 붙을 때까지 젖혀집니다.
88도로 서 있는 문짝은 로봇의 길을 막습니다. run_dk2_plan.py 가 maps_g1 폴더의 맵에만 적용합니다.
"""

import json
import math
from pathlib import Path

import numpy as np

MOST = 165.0  # 가장 많이 열리는 각도


def solid_boxes(stage):
    """문짝을 막을 수 있는 고정 충돌체: (맵 좌표 -> 상자 좌표 회전, 가운데, 반 크기)."""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache, out = UsdGeom.XformCache(), []
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        path = str(prim.GetPath())
        if not prim.HasAPI(UsdPhysics.CollisionAPI) or path.startswith("/Prototypes") or "/Dynamic/" in path:
            continue
        if "/Interactive/" in path or "/Units/" in path or "Floor" in path:
            continue
        m = np.array(cache.GetLocalToWorldTransform(prim)).T
        size = np.linalg.norm(m[:3, :3], axis=0)
        if prim.IsA(UsdGeom.Cube):
            half = size * UsdGeom.Cube(prim).GetSizeAttr().Get() / 2
        elif prim.IsA(UsdGeom.Cylinder):
            c = UsdGeom.Cylinder(prim)
            r, h = c.GetRadiusAttr().Get(), c.GetHeightAttr().Get() / 2
            half = size * np.array([h if c.GetAxisAttr().Get() == a else r for a in "XYZ"])
        else:
            continue
        out.append((m[:3, :3] / size, m[:3, 3], half))
    return out


def reach(door, sign, boxes):
    """문이 sign 쪽으로 몇 도까지 열리는지."""
    normal = np.array(door["normal"][:2]) * sign
    latch = np.array([door["normal"][1], -door["normal"][0]])
    hinge = np.array(door["pos"][:2]) - latch * (door["width"] / 2 - 0.05)
    length = door["width"] - 0.1
    r, z = np.meshgrid(np.linspace(0.35, length, 12), np.linspace(0.3, 1.6, 8))

    def blocked(deg):
        a = math.radians(deg)
        way = math.cos(a) * latch + math.sin(a) * normal
        p = np.concatenate([hinge + r.reshape(-1, 1) * way, z.reshape(-1, 1)], 1)
        return {i for i, (rot, c, half) in enumerate(boxes) if (np.abs((p - c) @ rot) < half + 0.025).all(1).any()}

    always = blocked(0)
    for deg in range(3, int(MOST) + 1, 3):
        if blocked(deg) - always:
            return float(max(deg - 5, 60))
    return MOST


def footprints(boxes, low, high):
    """low~high 높이에 걸리는 고정물: [가운데 x, y, 방향(rad), 반 가로, 반 세로, 아래 z, 위 z]."""
    out = []
    for rot, c, half in boxes:
        tall = np.abs(rot[2]) @ half
        if c[2] - tall > high or c[2] + tall < low:
            continue
        if abs(rot[2, 2]) > 0.9:
            shape = [math.atan2(rot[1, 0], rot[0, 0]), half[0], half[1]]
        else:  # 누워 있는 상자는 축에 맞춘 바깥 상자로
            shape = [0.0, np.abs(rot[0]) @ half, np.abs(rot[1]) @ half]
        out.append([round(float(v), 4) for v in (c[0], c[1], *shape, c[2] - tall, c[2] + tall)])
    return out


def room(solids, point):
    """point 에서 가장 가까운 고정물까지의 거리(m)."""
    s = np.array(solids)
    d = np.asarray(point) - s[:, :2]
    c, n = np.cos(s[:, 2]), np.sin(s[:, 2])
    local = np.abs(np.stack([c * d[:, 0] + n * d[:, 1], -n * d[:, 0] + c * d[:, 1]], 1)) - s[:, 3:5]
    return float(np.linalg.norm(np.maximum(local, 0), axis=1).min())


def open_wider(manifest_file):
    """USD 의 문 관절 한계를 넓히고, manifest 에 문이 열리는 각도(reach)와 고정물의 모양(g1_solids, g1_sight)을 적습니다."""
    file = Path(manifest_file)
    man = json.loads(file.read_text(encoding="utf-8"))
    if man.get("g1_doors") == 3:
        return man
    from pxr import Usd, UsdPhysics

    stage = Usd.Stage.Open(str(file.parent / man["usd"]))
    boxes = solid_boxes(stage)
    joints = {p.GetName(): p for p in stage.Traverse() if p.IsA(UsdPhysics.RevoluteJoint)}
    for item in man["items"]:
        if item["kind"] != "door" or item.get("swing") != "both":
            continue
        item["reach"] = [reach(item, 1, boxes), reach(item, -1, boxes)]  # [normal 쪽, 반대쪽]
        for j in item["joints"]:
            joint = UsdPhysics.RevoluteJoint(joints[j["name"]])
            joint.GetLowerLimitAttr().Set(-MOST - 1)
            joint.GetUpperLimitAttr().Set(MOST + 1)
    man["g1_solids"] = footprints(boxes, 0.25, 1.3)  # 몸이 닿는 것
    man["g1_sight"] = footprints(boxes, 0.9, 1.7)  # 시야를 막는 것
    # 적은 길을 비켜 주지 않으므로, 로봇이 부딪혀 넘어지지 않게 충돌을 끔
    units = stage.GetPrimAtPath(f"{stage.GetDefaultPrim().GetPath()}/Units")
    for prim in list(Usd.PrimRange(units)) if units else []:
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr().Set(False)
    man["g1_doors"] = 3
    stage.GetRootLayer().Save()
    file.write_text(json.dumps(man, ensure_ascii=False), encoding="utf-8")
    return man


def opened(door, side):
    """로봇이 normal 의 어느 쪽(side: +1/-1)에 서 있을 때, 문이 열리는 쪽과 각도(도)."""
    away = -1 if side > 0 else 1
    return away, door.get("reach", [88.0, 88.0])[0 if away > 0 else 1]
