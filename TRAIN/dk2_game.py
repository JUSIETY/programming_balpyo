"""설치된 Door Kickers 2 에서 맵과 규칙을 실행할 때마다 바로 불러옵니다.

미리 변환해 둔 맵을 쓰지 않습니다. 게임의 맵 파일을 임시 폴더에서 변환해 쓰고, 다음 실행 때 지우고 새로 만듭니다.
게임 폴더는 읽기만 합니다. 게임이 다른 곳에 있으면 환경변수 DK2_GAME 으로 알려 주세요.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUILDER = HERE.parent / "DK2_IsaacLab_interactive"
GAME = Path(os.environ.get("DK2_GAME", r"C:\Program Files (x86)\Steam\steamapps\common\DoorKickers2"))
WORK = Path(tempfile.gettempdir()) / "dk2_isaac_world"


def data_folder(game=GAME):
    data = Path(game) / "data"
    if not (data / "ai" / "ai_all_humans.xml").is_file():
        sys.exit(f"Door Kickers 2 를 찾을 수 없습니다: {game}\n설치한 폴더를 --game 으로 알려 주세요.")
    return data


def load_map(name, enemies=True, game=GAME, work=WORK, weapon=""):
    """게임의 맵을 Isaac 용으로 바꿉니다. (맵 설명 json, 맵 XML) 을 돌려줍니다.

    변환은 USD 라이브러리(pxr)를 씁니다. 이 프로세스에서 pxr 를 먼저 불러오면 나중에 켜지는 Isaac Sim 의
    USD 와 섞여 충돌하므로, 변환만 따로 띄운 파이썬에서 합니다.
    """
    data_folder(game)
    work = Path(work)
    command = [sys.executable, str(Path(__file__).resolve()), name, str(game), str(work), "enemies" if enemies else "none", weapon]
    if subprocess.run(command, check=False).returncode:
        sys.exit("[DK2] 맵을 불러오지 못했습니다. 위의 오류를 확인하세요.")
    result = json.loads((work / "result.json").read_text(encoding="utf-8"))
    return Path(result["map"]), Path(result["xml"])


def convert(name, game, work, units, weapon=""):
    """load_map 이 따로 띄운 파이썬에서 하는 일."""
    sys.path.insert(0, str(BUILDER))
    from dk2.builder import Builder
    from dk2.parser import DataStore
    from map_doors import open_wider
    from props import export

    data = data_folder(game)
    source = data / "maps" / "data_store.zip"
    store = DataStore(source if source.is_file() else data / "maps")
    full = store.resolve(name)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    out = work / (re.sub(r"[^\w]+", "_", full) + ".usd")
    print(f"[DK2] 게임에서 맵을 불러옵니다: {full}  ({source})", flush=True)
    Builder(store.load(full), out, units=units).build()
    open_wider(out.with_suffix(".json"))
    if units != "none" and not os.environ.get("DK2_SIMPLE_ENEMIES"):
        try:
            from unit_motion import bake

            bake(data, out.with_suffix(".json"))
        except Exception as e:  # 움직이는 모습만 없을 뿐이므로 계속함
            print(f"[DK2] 게임 애니메이션을 넣지 못해 정해진 자세만 씁니다: {type(e).__name__}: {e}", flush=True)
    xml = work / f"{full.split('/')[-1]}.xml"
    xml.write_bytes(store.read(full + ".xml"))
    props = export(data, work / "props", weapon)
    (work / "props.json").write_text(json.dumps(props), encoding="utf-8")
    result = {"map": str(out.with_suffix(".json")), "xml": str(xml)}
    (work / "result.json").write_text(json.dumps(result), encoding="utf-8")


def numbers(file):
    """속성만 있는 게임 설정 파일 -> {이름: 숫자}. (파일에 'a = "1"' 처럼 띄어 쓴 곳도 있음)"""
    text = re.sub(r"<!--.*?-->", "", file.read_text(encoding="utf-8", errors="replace"), flags=re.S)
    return {k: float(v) for k, v in re.findall(r'(\w+)\s*=\s*"(-?[\d.]+)"', text)}


class Rules:
    """게임의 AI 규칙표, 소리가 들리는 거리, 유닛별 두뇌."""

    def __init__(self, game=GAME):
        data = data_folder(game)
        self.sound = numbers(data / "gameplay_settings" / "sound_ranges.xml")
        self.human = numbers(data / "gameplay_settings" / "human_params.xml")
        raw = {b.get("name"): b for b in ET.parse(data / "ai" / "ai_all_humans.xml").getroot().iter("Behavior")}
        self.behaviors = {name: self._binds(raw, name) for name in raw}
        goods = (data / "entities" / "humans_goodguys.xml").read_text(encoding="utf-8", errors="replace")
        ranger = re.search(r'<Entity\b[^>]*name="Ranger Assaulter".*?defaultMetersPerSec="([\d.]+)"', goods, re.S)
        self.agent_speed = float(ranger[1]) if ranger else 2.28  # 게임에서 요원이 걷는 속도(m/s)
        self.brains = {}
        for file in sorted((data / "entities").glob("humans_*.xml")):
            text = re.sub(r"<!--.*?-->", "", file.read_text(encoding="utf-8", errors="replace"), flags=re.S)
            for name, body in re.findall(r'<Entity\s+name="([^"]+)"(.*?)</Entity>', text, re.S):
                brain = re.search(r"<Brain\b([^>]*)>", body)
                if brain:
                    self.brains[name] = dict(re.findall(r'(\w+)="([^"]*)"', brain[1]))

    def _binds(self, raw, name):
        """{사건: (중요도, 활동, 경계 여부)}. inherit 한 규칙 위에 자기 규칙을 덮어씀."""
        node = raw[name]
        out = self._binds(raw, node.get("inherit")) if node.get("inherit") in raw else {}
        for b in node.findall("Bind"):
            if b.get("activity"):
                out[b.get("evt")] = (int(b.get("prio", 0)), b.get("activity"), b.get("becomeAlerted") == "1")
        return out

    def brain(self, template):
        b = self.brains.get(template, {})
        first = b.get("startingBehavior", "Normal Guy")
        normal = b.get("defaultBehavior", first)
        return {"start": first, "default": normal, "combat": b.get("combatBehavior", normal)}


if __name__ == "__main__":
    convert(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), *sys.argv[4:6])
