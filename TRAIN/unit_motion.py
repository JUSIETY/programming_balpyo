"""적 캐릭터를 Door Kickers 2 의 애니메이션으로 움직입니다.

맵을 변환할 때(bake) 게임의 애니메이션(data/animations)을 읽어, 캐릭터마다 클립의 모든 자세를 메시로 만들어 맵 USD 에 넣습니다.
실행 중에는(Actors) 적의 상태(걷기, 조준, 사격, 재장전, 피격, 기절, 사망)에 맞는 자세 하나만 적의 자리에 보여 줍니다.
충돌체와 총격 규칙은 원래의 몸을 그대로 쓰고, 보이는 모습만 바뀝니다.
"""

import json
import math
import zipfile
from pathlib import Path

import numpy as np

# 이름: (게임의 동작 이름, 몇 프레임마다 자세 하나, 반복)
CLIPS = {
    "low": ("idle_low", 3, True),
    "aim": ("idle", 3, True),
    "walk": ("walk_low", 1, True),
    "walk_aim": ("walk", 1, True),
    "run": ("sprint", 1, True),
    "raise": ("raiseweapon", 1, False),
    "fire": ("fire", 1, False),
    "reload": ("reload", 2, False),
    "stunned": ("stunned", 3, True),
    "sit": ("sit_idle", 4, True),
    **{f"hurt_{d}": (f"hurt_{n}", 2, False) for d, n in (("f", "forward"), ("b", "back"), ("l", "left"), ("r", "right"))},
    **{f"die_{d}": (f"die_{d}", 1, False) for d in "fblr"},
}
GUN_ONLY = ("raise", "fire", "reload", "walk_aim", "aim", "hurt_f", "hurt_b", "hurt_l", "hurt_r")
FPS = 30.0
AWAY = -300.0  # 지금 안 쓰는 자세를 치워 두는 높이(m)


def _xml(file):
    from effects import read_xml

    return read_xml(file)


class Animations:
    """게임의 애니메이션 목록(animation_sets.xml, animations*.xml)과 파일."""

    def __init__(self, data):
        folder = Path(data) / "animations"
        self.clips, self.sets = {}, {}
        for f in sorted(folder.glob("animations*.xml")):
            for a in _xml(f).iter("Animation"):
                self.clips.setdefault(a.get("name"), a)
        for s in _xml(folder / "animation_sets.xml").iter("AnimationSet"):
            own = {a.get("handle"): a.get("name") for a in s.iter("Animation")}
            self.sets[s.get("name")] = {**self.sets.get(s.get("inherit"), {}), **own}
        store = folder / "khm" / "data_store.zip"
        self.zip, self.folder = zipfile.ZipFile(store) if store.is_file() else None, folder.parent.parent

    def clip(self, kind, handle):
        """게임의 동작 이름 -> 파일, 프레임 범위, 빠르기."""
        a = self.clips[self.sets.get(kind, self.sets["default"])[handle]]
        number = lambda key, default: float(str(a.get(key, default)).rstrip("f"))  # noqa: E731
        return dict(
            f=a.find("File").get("name"), start=int(number("startFrame", 0)), end=int(number("endFrame", -1)),
            speed=number("speed", 1), sync=number("speedSyncWithUnit", 0), ik=a.find("IK") is not None,
        )  # fmt: skip

    def read(self, file):
        inside = file.split("animations/khm/", 1)[1]
        if self.zip is not None and inside in self.zip.namelist():
            return self.zip.read(inside)
        return (self.folder / file).read_bytes()


def bake(data, manifest):
    """변환된 맵(json, usd)에 적들의 모든 자세를 넣음. dk2 (맵 변환기) 가 불려 있어야 함."""
    from dk2 import khm
    from dk2.game_units import ZIP, GameUnits
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    if not ZIP.exists():
        return
    book, manifest = Animations(data), Path(manifest)

    class Live(GameUnits):
        """자세를 게임 폴더의 애니메이션에서 읽는 GameUnits."""

        def clip(self, template, handle, armed=True):
            return book.clip(self.animset(self.units[template], armed), handle)

        def frames(self, c, every):
            anim = khm.load(book.read(c["f"]))["anim"]
            last = anim["q"].shape[1] - 1
            end = last if c["end"] < 0 else min(c["end"], last)
            loop, step = every < 0, abs(every)
            frames = list(range(c["start"], end if loop else end + 1, step))
            if not loop and frames[-1] != end:
                frames.append(end)
            return anim, frames

    man = json.loads(manifest.read_text(encoding="utf-8"))
    game, usd = Live(), manifest.parent / man["usd"]
    stage = Usd.Stage.Open(str(usd))
    root = str(stage.GetDefaultPrim().GetPath())
    # 원래 몸은 충돌체로만 씀
    for prim in [p for p in stage.GetPrimAtPath("/Prototypes").GetChildren() if p.GetName().startswith("g")]:
        for child in prim.GetChildren():
            if child.GetName().startswith("vis_"):
                UsdGeom.Imageable(child).MakeInvisible()
    looks, points = f"{root}/MotionLooks", UsdGeom.PointInstancer.Define(stage, f"{root}/Motion")
    UsdGeom.Scope.Define(stage, looks)
    materials, poses, targets, table = {}, 0, [], {}

    def material(texture):
        if texture in materials:
            return materials[texture]
        m = UsdShade.Material.Define(stage, f"{looks}/m{len(materials)}")
        s = UsdShade.Shader.Define(stage, f"{m.GetPath()}/Surface")
        s.CreateIdAttr("UsdPreviewSurface")
        s.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        png = game.texture(texture)
        if png:
            reader = UsdShade.Shader.Define(stage, f"{m.GetPath()}/st")
            reader.CreateIdAttr("UsdPrimvarReader_float2")
            reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
            image = UsdShade.Shader.Define(stage, f"{m.GetPath()}/Tex")
            image.CreateIdAttr("UsdUVTexture")
            image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./unit_tex/" + png.split("/")[-1])
            image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
            image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
            s.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
            f = manifest.parent / "unit_tex" / png.split("/")[-1]
            f.parent.mkdir(exist_ok=True)
            if not f.exists():
                f.write_bytes(game.z.read(png))
        m.CreateSurfaceOutput().ConnectToSource(s.ConnectableAPI(), "surface")
        materials[texture] = m
        return m

    for u in man["units"]:
        t = u["template"]
        if t in table or not u.get("game_model"):
            continue
        table[t] = {}
        for name, (handle, every, loop) in CLIPS.items():
            if (name in GUN_ONLY and not u["weapon"]) or (name == "sit" and not any(v["template"] == t and v.get("spot") for v in man["units"])):
                continue
            clip = game.clip(t, handle)
            meshes = game.bake(t, handle, -every if loop else every)
            begin = poses
            for mesh in meshes:
                path = f"{root}/Motion/p{poses:05d}"
                UsdGeom.Xform.Define(stage, path)
                for i, (texture, (p, normal, uv, tri)) in enumerate(mesh.items()):
                    me = UsdGeom.Mesh.Define(stage, f"{path}/body_{i}")
                    me.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(p.astype("f4")))
                    me.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(normal.astype("f4")))
                    me.SetNormalsInterpolation("vertex")
                    me.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(tri)))
                    me.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(tri.astype("i4").ravel()))
                    me.CreateSubdivisionSchemeAttr("none")
                    me.CreateDoubleSidedAttr(True)
                    me.CreateExtentAttr([Gf.Vec3f(*map(float, p.min(0))), Gf.Vec3f(*map(float, p.max(0)))])
                    st = UsdGeom.PrimvarsAPI(me).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex")
                    st.Set(Vt.Vec2fArray.FromNumpy(uv.astype("f4")))
                    UsdShade.MaterialBindingAPI.Apply(me.GetPrim()).Bind(material(texture))
                targets.append(path)
                poses += 1
            speed = abs(clip["speed"]) or 1.0
            ends = np.concatenate([v[0] for v in meshes[-1].values()])
            tip = 2 * ends.mean(0)  # 쓰러진 몸의 머리나 발 끝쯤
            every_point = np.concatenate([v[0] for v in meshes[0].values()])
            table[t][name] = dict(
                muzzle=[round(float(v), 3) for v in every_point[np.argmax(every_point[:, 1])]] if name == "aim" else None,
                first=begin, count=len(meshes), fps=FPS / every * speed, loop=loop, back=clip["speed"] < 0,
                sync=clip["sync"], seconds=len(meshes) * every / FPS / speed,
                head=[round(float(v), 2) for v in tip[:2]] if name.startswith("die") else None,
            )  # fmt: skip
    # 적마다 자기 자세들을 모두 하나씩 가지고 있고, 지금 쓰는 하나만 맵 위에 둠 (그리는 쪽에서 다시 만들 것이 없어 빠름)
    index, owner = [], {}
    for u in man["units"]:
        if u["template"] in table and table[u["template"]]:
            clips = table[u["template"]].values()
            first, last = min(c["first"] for c in clips), max(c["first"] + c["count"] for c in clips)
            owner[str(u["id"])] = [len(index), first]
            index += range(first, last)
    points.CreatePrototypesRel().SetTargets(targets)
    points.CreateProtoIndicesAttr(Vt.IntArray(index))
    points.CreatePositionsAttr(Vt.Vec3fArray([Gf.Vec3f(*away(i)) for i in range(len(index))]))
    points.CreateOrientationsAttr(Vt.QuathArray([Gf.Quath(1)] * len(index)))
    stage.GetRootLayer().Save()
    man["motion"] = dict(clips=table, owner=owner, count=len(index))
    manifest.write_text(json.dumps(man, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[DK2] 게임 애니메이션: 캐릭터 {len(table)}종, 자세 {poses}개", flush=True)


def away(i):
    return 3.0 * (i % 64) - 96, 3.0 * (i // 64) - 96, AWAY


class Actors:
    """환경 하나의 적들이 지금 보여 줄 자세."""

    def __init__(self, manifest, units, env, brain=None, fight=None, blocked=None):
        self.motion, self.units, self.env = manifest["motion"], units, env
        self.brain, self.fight, self.blocked = brain, fight, blocked
        self.reset()

    def reset(self):
        self.of = {}  # 적마다 동작의 진행
        self.show = {}  # 적: (자세 번호, 클립 이름, (x, y, z), yaw)

    def _pose(self, clips, name, seconds):
        c = clips[name]
        i = int(seconds * c["fps"])
        i = i % c["count"] if c["loop"] else min(i, c["count"] - 1)
        return c["first"] + (c["count"] - 1 - i if c["back"] else i), name

    def _side(self, s, source):
        """맞은 방향: 앞 f, 뒤 b, 왼쪽 l, 오른쪽 r."""
        d = np.asarray(source[:2], float) - np.array(s["pos"][:2])
        a = (math.atan2(d[1], d[0]) - s["yaw"] - math.pi / 2 + math.pi) % (2 * math.pi) - math.pi
        return "f" if abs(a) < math.pi / 4 else "b" if abs(a) > 3 * math.pi / 4 else "l" if a > 0 else "r"

    def _fall(self, clips, s, source):
        """맞은 쪽에 맞는 쓰러지는 동작. 벽에 박히면 다른 쪽으로 쓰러짐."""
        first = {"f": "b", "b": "f", "l": "r", "r": "l"}[self._side(s, source)] if source is not None else "b"
        here, c, n = np.array(s["pos"][:2]), math.cos(s["yaw"]), math.sin(s["yaw"])
        for way in first + "bflr":
            x, y = clips[f"die_{way}"]["head"]
            end = here + np.array([c * x - n * y, n * x + c * y])
            if self.blocked is None or not self.blocked(here, end):
                return f"die_{way}"
        return f"die_{first}"

    def step(self, dt):
        for k, s in self.units.st[self.env].items():
            where = self.motion["owner"].get(str(k))
            if where is None or not s["active"]:
                self.show.pop(k, None)
                continue
            clips = self.motion["clips"][self.units.units[k]["template"]]
            me = self.of.get(k)
            if me is None or me["of"] is not s:  # 처음이거나 맵이 다시 시작됨
                me = self.of[k] = dict(of=s, time=0.37 * (k % 11), up=0.0, hurt=None, fire=9.0, dead=None)
            me["time"] += dt
            me["fire"] = 0.0 if s.pop("fired", False) else me["fire"] + dt
            hit = s.pop("hit", None)
            if not s["alive"]:
                if me["dead"] is None:
                    me["dead"] = [self._fall(clips, s, hit), 0.0]
                pose = self._pose(clips, *me["dead"])
                me["dead"][1] += dt
            else:
                me["dead"] = None
                pose = self._alive(k, s, me, clips, hit, dt)
            self.show[k] = (*pose, tuple(float(v) for v in s["pos"]), float(s["yaw"]))

    def _alive(self, k, s, me, clips, hit, dt):
        mind = self.brain._mind(k) if self.brain else {"stun": 0.0}
        foe = self.fight.foes.get(k) if self.fight else None
        gun = "aim" in clips and s["armed"]
        ready = gun and bool(s.get("alert")) and mind["stun"] <= 0
        length = clips["raise"]["seconds"] if gun else 1.0
        me["up"] = min(max(me["up"] + (dt if ready else -dt) / length, 0.0), 1.0)  # 총을 올리고 내림
        if hit is not None and gun:
            me["hurt"] = ["hurt_" + self._side(s, hit), 0.0]
        if mind["stun"] > 0:
            me["hurt"] = None
            return self._pose(clips, "stunned", me["time"])
        if me["hurt"]:
            name, t = me["hurt"]
            me["hurt"] = [name, t + dt] if t + dt < clips[name]["seconds"] else None
            return self._pose(clips, name, t)
        if s.get("moving"):
            name = "run" if s["speed"] > 2.9 else "walk_aim" if ready else "walk"
            c = clips[name]
            around = s.get("dist", 0.0) / ((c["sync"] or 2.4) * c["seconds"])  # 움직인 거리만큼 걸음이 나아감
            return c["first"] + int(around * c["count"]) % c["count"], name
        if s.get("sitting") and "sit" in clips:
            return self._pose(clips, "sit", me["time"])
        if 0 < me["up"] < 1:
            return self._pose(clips, "raise", me["up"] * length)
        if not ready:
            return self._pose(clips, "low", me["time"])
        if foe is not None and foe.gun is not None and foe.phase == "reload":
            whole = max(foe.gun.reload_empty if foe.left <= 0 else foe.gun.reload, 0.1)
            return self._pose(clips, "reload", (1 - max(foe.time, 0.0) / whole) * clips["reload"]["seconds"])
        if me["fire"] < clips["fire"]["seconds"]:
            return self._pose(clips, "fire", me["fire"])
        return self._pose(clips, "aim", me["time"])

    def muzzle(self, k):
        """겨눈 자세에서 총구의 자리 (맵 좌표)와 방향."""
        s = self.units.st[self.env][k]
        spot = self.motion["clips"].get(self.units.units[k]["template"], {}).get("aim", {}).get("muzzle")
        if spot is None:
            return None
        c, n = math.cos(s["yaw"]), math.sin(s["yaw"])
        x, y, z = spot
        return np.array([s["pos"][0] + c * x - n * y, s["pos"][1] + n * x + c * y, s["pos"][2] + z]), s["yaw"] + math.pi / 2

    def draw(self, prim):
        """맵 안의 PointInstancer 에 지금 자세를 씀."""
        from pxr import UsdGeom, Vt

        count = self.motion["count"]
        places, turns = np.array([away(i) for i in range(count)], np.float32), np.zeros((count, 4), np.float16)
        turns[:, 3] = 1
        for k, (pose, _, pos, yaw) in self.show.items():
            begin, first = self.motion["owner"][str(k)]
            i = begin + pose - first
            places[i], turns[i] = pos, (0, 0, math.sin(yaw / 2), math.cos(yaw / 2))
        points = UsdGeom.PointInstancer(prim)
        points.GetPositionsAttr().Set(Vt.Vec3fArray.FromNumpy(places))
        points.GetOrientationsAttr().Set(Vt.QuathArray.FromNumpy(turns))
