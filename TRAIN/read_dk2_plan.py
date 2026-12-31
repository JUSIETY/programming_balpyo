"""Door Kickers 2 계획 파일(plans/*.bin)을 읽어 요원별 경로와 점을 꺼냅니다.

    python read_dk2_plan.py wooddoorsareeasy              # 화면에 출력
    python read_dk2_plan.py wooddoorsareeasy --json a.json # 파일로 저장

좌표는 아이작 맵 기준(m): 게임의 (x, z) -> (x, -z). numpy 만 있으면 됩니다.
게임 파일은 읽기만 합니다.
"""

import argparse
import json
import math
import os
import struct
import sys
import xml.etree.ElementTree as ET
import zlib
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PLANS = Path(os.environ.get("LOCALAPPDATA", "")) / "KillHouseGames" / "DoorKickers2" / "plans"
MAPS = HERE.parent / "data_store"
UNIT = 65535 / 196  # 1 m 당 저장 단위(334.36). 여러 맵의 점들로 확인함
AIM_HEIGHT = 0.9  # 투척이 지나가는 점(문, 창문)의 높이
ITEMS = {0x508D: "frag", 0x108D: "flash"}  # 투척물의 번호. 게임 화면의 아이콘과 대조함
HEIGHT = struct.pack("<f", 0.11)  # 모든 점의 높이가 0.11 m 라서 점을 찾는 표시로 씀


def bits_of(data):
    return np.unpackbits(np.frombuffer(data, np.uint8), bitorder="little")


def decode_path(raw, count, start, size, known=(), beam=3000):
    """경로 점 (count, 2), 저장 단위.

    x, z 의 아래 8비트가 번갈아 저장되고, 위 자리가 바뀔 때만 약 10비트가 끼어듭니다.
    끼어드는 자리를 모르므로, 선이 가장 매끄럽게 이어지는 해석을 찾습니다(빔 탐색).
    known: 위치를 이미 아는 점 {몇 번째: (x, z)}. 해석이 엇나가지 않게 이정표로 씁니다.
    """
    bits = bits_of(raw).astype(np.int64)
    n = len(bits)
    pad = np.concatenate([bits, np.zeros(8, np.int64)])
    val = (np.lib.stride_tricks.sliding_window_view(pad, 8) * (1 << np.arange(8))).sum(1)

    def near(value, guess):
        return guess + (value - guess + 128) % 256 - 128

    bx, bz = (start[0] + size[0] / 2) * UNIT, (start[1] + size[1] / 2) * UNIT
    known = {i: ((x + size[0] / 2) * UNIT, (z + size[1] / 2) * UNIT) for i, (x, z) in dict(known).items()}
    first = []
    for h in range(min(max(n - 16 * count, 0), 48) + 1):
        for gap in range(25):
            if h + 16 + gap > n:
                break
            x, z = near(val[h], bx), near(val[h + 8 + gap], bz)
            first.append((h + 16 + gap, x, z, 0, 0, 0.3 * math.hypot(x - bx, z - bz) + (3 + 0.1 * gap if gap else 0), -1))
    a = np.array(first, float)
    a = a[np.argsort(a[:, 5])][:beam]
    history = [a]
    gaps = np.array(
        [(0, 0)] + [(g, 0) for g in range(1, 25)] + [(0, g) for g in range(1, 25)]
        + [(g, h) for g in range(1, 13) for h in range(1, 13)]
    )
    gap_cost = np.where(gaps > 0, 3.5 + 0.03 * gaps, 0).sum(1)
    for i in range(1, count):
        o = a[:, 0].astype(int)
        ox = o[:, None] + gaps[None, :, 0]
        oz = ox + 8 + gaps[None, :, 1]
        end = oz + 8
        px, pz, dx, dz = (a[:, k : k + 1] for k in (1, 2, 3, 4))
        nx = near(val[np.minimum(ox, n - 1)], px + dx) - px
        nz = near(val[np.minimum(oz, n - 1)], pz + dz) - pz
        length, bend = np.hypot(nx, nz), np.hypot(nx - dx, nz - dz)
        still = length < 0.5
        cost = np.minimum((bend / 7) ** 2 * 0.5, 14) * (1 if i > 1 else 0.1)
        cost += np.maximum(0, length - 30) * 0.25 + np.abs(np.minimum(length, 24) - 23) * 0.02
        cost = np.where(still, 0.02, cost + 3.0 * ((np.hypot(dx, dz) < 0.5) & (i > 2)))
        total = a[:, 5:6] + cost + gap_cost[None]
        if i in known:  # 이정표에서 멀수록 벌점. 투척 목표처럼 선 밖의 점도 있어서 상한을 둠
            away = np.hypot(px + nx - known[i][0], pz + nz - known[i][1])
            total += np.minimum(away * 0.1, 25)
        total[end + 16 * (count - i - 1) > n] = 1e9
        flat = total.ravel()
        k = np.argpartition(flat, min(beam * 3, flat.size - 1))[: beam * 3]
        k = k[flat[k] < 1e8]
        if not len(k):
            raise ValueError("경로를 해독하지 못했습니다")
        k = k[np.argsort(flat[k])]
        r, g = np.divmod(k, len(gaps))
        new = np.stack([end[r, g], px[r, 0] + nx[r, g], pz[r, 0] + nz[r, g], nx[r, g], nz[r, g], flat[k], r], 1)
        _, keep = np.unique(new[:, :5], axis=0, return_index=True)
        a = new[np.sort(keep)][:beam]
        history.append(a)
    j, out = int(np.argmin(a[:, 5])), []
    for h in reversed(history):
        out.append(h[j, 1:3])
        j = int(h[j, 6])
    return np.array(out[::-1])


def read_points(data):
    """점마다 (x, z), 경로에서 몇 번째 점인지, 바라보는 방향."""
    bits, mark = bits_of(data), bits_of(HEIGHT)

    def f(at):
        return struct.unpack("<f", np.packbits(bits[at : at + 32], bitorder="little").tobytes())[0]

    found = []
    hits = np.flatnonzero((np.lib.stride_tricks.sliding_window_view(bits, 32) == mark).all(1)) if len(bits) > 32 else []
    for i in hits:
        if i < 64 or i + 192 > len(bits):
            continue
        x, z = f(i - 32), f(i + 32)
        if not (abs(x) < 200 and abs(z) < 200):
            continue
        index = int((bits[i + 64 : i + 78].astype(int) * (1 << np.arange(14))).sum())
        look = (f(i + 78), f(i + 142)) if i + 174 <= len(bits) else (0, 0)
        ok = all(math.isfinite(v) for v in look) and abs(math.hypot(*look) - 1) < 0.01

        def number(back, width, at=i - 32):  # 점 좌표 앞쪽 back 비트 지점의 정수
            return int((bits[at - back : at - back + width].astype(int) * (1 << np.arange(width))).sum())

        throw = None
        if i + 304 <= len(bits) and abs(f(i + 110) - AIM_HEIGHT) < 1e-5:
            code = int((bits[i + 288 : i + 304].astype(int) * (1 << np.arange(16))).sum())
            throw = {
                "through": (f(i + 78), f(i + 142)), "land": (f(i + 174), f(i + 238)),
                "item": ITEMS.get(code, "unknown"), "code": code,
            }  # fmt: skip
        found.append({
            "x": x, "z": z, "index": index, "look": look if ok else None, "throw": throw,
            "kind": number(27, 2),
            "target": number(21, 16) if number(23, 1) else None,  # 문 같은 대상의 번호
        })
    return found


def find_units(data):
    """요원 기록을 찾습니다. 병과마다 번호가 달라서, 압축 크기 정보가 앞뒤로 맞는 자리를 봅니다."""
    found, o = [], 21
    while o < len(data) - 24:
        size, packed = struct.unpack_from("<II", data, o)
        if 8 < packed < size < len(data):
            for wide in (0, 1):  # 크기가 크면 1바이트가 더 붙음
                length = int.from_bytes(data[o + 10 + wide : o + 14 + wide], "little")
                body = o + 14 + wide
                if packed - length != 6 + wide or body + length > len(data):
                    continue
                try:
                    z = zlib.decompressobj(-15)
                    raw = z.decompress(data[body : body + length])
                except zlib.error:
                    continue
                if z.eof and not z.unused_data:
                    found.append({
                        "start": struct.unpack_from("<3f", data, o - 21),
                        "class_id": data[o - 9 : o - 1].hex(),
                        "count": (struct.unpack_from("<H", data, o + 8)[0] - 1) // 4,
                        "raw": raw,
                        "rest": data[body + length : o + size + 4],
                    })
                    o += size
                    break
        o += 1
    return found


def action_of(p, name):
    """게임 화면의 아이콘과 짝지어 확인한 규칙. 확인하지 못한 것은 unknown."""
    if p["index"] == 0:
        return "off_path"  # 투척 목표처럼 선 밖의 점
    if "door" in name or "gate" in name:
        if p["kind"] == 0:
            return "kick"
        if p["kind"] == 1:
            return "open"
        return "throw_through_door" if p["throw"] else "unknown"
    if p["throw"]:
        return "throw"
    if p["target"] is None and p["look"]:
        if p["kind"] == 3:
            return "hold"  # 엄지 표시가 붙는 점
        up = abs(p["look"][0]) < 1e-3 and p["look"][1] < -0.999
        return "unknown" if up else "look"  # 기본 방향 (0, -1) 은 바라보기가 아닌 행동(커튼 등)
    return "unknown"


def read_plan(path, map_xml):
    root = ET.parse(map_xml).getroot()
    terrain = root.find("Terrain")
    size = float(terrain.get("widthMeters")), float(terrain.get("heightMeters"))
    names = {int(e.get("id")): e.get("template", "") for e in root.iter("Entity")}
    curtains = {}
    for e in root.iter("Entity"):
        if e.get("template", "").lower().startswith("curtain"):
            at = [float(v) for v in e.get("pos").split()]
            curtains[int(e.get("id"))] = (at[0], at[2])

    units = []
    for unit in find_units(Path(path).read_bytes()):
        start, count, raw = unit["start"], unit["count"], unit["raw"]
        points = read_points(unit["rest"] + bytes(32))
        marks = {p["index"]: (p["x"], p["z"]) for p in points if 0 < p["index"] < count}
        track = decode_path(raw, count, (start[0], start[2]), size, marks, 3000 if count < 300 else 1200)
        track = track / UNIT - np.array(size) / 2
        away = [math.hypot(*(track[i] - xz)) for i, xz in marks.items()]
        error = float(max(away)) if away else None
        good = sum(d < 0.15 for d in away)
        out = []
        for p in sorted(points, key=lambda p: p["index"]):
            name = names.get(p["target"], "") if p["target"] else ""
            item = {
                "index": p["index"],
                "pos": [round(p["x"], 3), round(-p["z"], 3)],
                "action": action_of(p, name),
                "kind": p["kind"],
            }
            if p["throw"]:
                item["item"] = p["throw"]["item"]
                for key in ("through", "land"):
                    x, z = p["throw"][key]
                    item[key] = [round(x, 3), round(-z, 3)]
            if item["action"] == "unknown" and p["kind"] == 0 and curtains:
                # 창가에서 하는 행동. 가장 가까운 커튼을 걷는 것으로 봄
                near = min(curtains, key=lambda c: math.dist(curtains[c], (p["x"], p["z"])))
                if math.dist(curtains[near], (p["x"], p["z"])) < 1.6:
                    item["action"], name = "curtain", names[near]
                    p["target"] = near
            if name:
                item["target"], item["target_name"] = p["target"], name
            if item["action"] == "look":
                item["look_deg"] = round(math.degrees(math.atan2(-p["look"][1], p["look"][0])), 1)
            out.append(item)
        units.append({
            "class_id": unit["class_id"],
            "start": [round(start[0], 3), round(-start[2], 3)],
            "path": [[round(float(x), 3), round(float(-z), 3)] for x, z in track],
            "points": out,
            "check_error_m": error,
            "check": [good, len(away)],
        })
    return {"map": Path(map_xml).stem, "size": size, "units": units}


def newest_plan(plans, name):
    files = sorted(Path(plans).glob(f"*_{name}.bin"), key=lambda p: p.stat().st_mtime)
    if not files:
        sys.exit(f"계획 파일이 없습니다: {plans}\\*_{name}.bin")
    return files[-1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("map", help="맵 이름. 예: wooddoorsareeasy")
    ap.add_argument("--plans", type=Path, default=PLANS)
    ap.add_argument("--maps", type=Path, default=MAPS)
    ap.add_argument("--json", type=Path, help="결과를 저장할 파일")
    a = ap.parse_args()
    plan = read_plan(newest_plan(a.plans, a.map), a.maps / f"{a.map}.xml")
    for i, u in enumerate(plan["units"], 1):
        length = float(np.linalg.norm(np.diff(np.array(u["path"]), axis=0), axis=1).sum())
        print(f"요원 {i}: 시작 {u['start']}, 경로 점 {len(u['path'])}개, 길이 {length:.2f} m, 끝 {u['path'][-1]}")
        for p in u["points"]:
            what = p["action"]
            if "target" in p:
                what += f"  (대상 {p['target']} {p['target_name']})"
            if "look_deg" in p:
                what += f"  ({p['look_deg']}도)"
            print(f"   {p['index']:4d}번째 점 {p['pos']}  {what}")
        if u["check_error_m"] is not None:
            good, total = u["check"]
            print(f"   확인: 점 {total}개 중 {good}개가 선 위에 있음, 최대 차이 {u['check_error_m'] * 100:.0f} cm")
    if a.json:
        a.json.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding="utf-8")
        print("저장:", a.json)


if __name__ == "__main__":
    main()
