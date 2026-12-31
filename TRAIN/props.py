"""G1 이 손에 드는 게임 소품: 총, 수류탄, 섬광탄.

모양과 텍스처는 실행할 때마다 설치된 게임에서 불러옵니다(dk2_game.py 가 따로 띄운 파이썬에서 export 를 부름).
화면에만 보이는 소품이라 무게와 충돌이 없습니다. 학습된 모델은 빈손으로 배웠으므로 움직임은 그대로입니다.

팔 자세(rifle_hold.py)가 총을 어깨에 견착하고 두 손이 총의 제자리에 오게 되어 있습니다.
"""

import re
from pathlib import Path

import numpy as np

UNIT = "Ranger Assaulter"  # 총을 따로 고르지 않으면 이 요원의 기본 총
THROWN = {"frag": "Frag Grenade", "flash": "Flashbang"}
# 게임 소품의 축(x 총구, y 위, z 오른쪽) -> (x 총구, y 왼쪽, z 위)
AXES = np.array([[1.0, 0, 0], [0, 0, -1], [0, 1, 0]])
GRIP = np.array([0.0, -0.035, 0.0])  # 게임 좌표에서 총 손잡이의 가운데
PALM = {"right": np.array([0.215, 0.030, 0.0]), "left": np.array([0.215, -0.030, 0.0])}  # 팔꿈치 링크에서 본 손바닥
TOGETHER = (0.06, 0.16)  # 두 손의 간격이 처음과 이만큼 달라지는 동안 오른팔 -> 왼팔로 넘김(m)


# ---------------------------------------------------------------- 게임에서 불러오기 (Isaac Sim 과 다른 파이썬)


def clean(file):
    return re.sub(r"<!--.*?-->", "", file.read_text(encoding="utf-8", errors="replace"), flags=re.S)


def model_of(data, name):
    """장비 이름 -> (모델 파일, 텍스처 파일). 총이나 투척물이 아니면 None."""
    for file in sorted((data / "equipment").glob("*.xml")):
        found = re.search(rf'<(?:Firearm|Grenade)\s+name="{re.escape(name)}"(.*?)</(?:Firearm|Grenade)>', clean(file), re.S)
        look = found and re.search(r"<RenderObject3D\b([^>]*)>", found[1])
        if look:
            part = dict(re.findall(r'(\w+)="([^"]*)"', look[1]))
            return part["model"], part.get("diffuseTex")
    return None


def default_weapon(data):
    text = clean(data / "entities" / "humans_goodguys.xml")
    body = re.search(rf'<Entity\s+name="{re.escape(UNIT)}"(.*?)</Entity>', text, re.S)
    names = re.findall(r'<Item name="([^"]+)"', body[1]) if body else []
    return next((n for n in names if model_of(data, n)), "M16A4")


def export(data, out, weapon=""):
    """소품들을 usd 로 저장하고 {이름: 파일} 을 돌려줌. 못 읽은 소품은 빼고 알려 줌."""
    from dk2 import khm

    game, made = Path(data).parent, {}
    out.mkdir(parents=True, exist_ok=True)
    weapon = weapon or default_weapon(data)
    for key, name in {"gun": weapon, **THROWN}.items():
        try:
            model, texture = model_of(data, name)
            mesh = khm.load((game / model).read_bytes())["mesh"]
            write_usd(out / f"{key}.usd", mesh, game / texture if texture else None)
            made[key] = (out / f"{key}.usd").as_posix()
        except (TypeError, KeyError, OSError, ValueError) as e:
            print(f"[DK2] 소품 '{name}' 을 불러오지 못해 손에 쥐지 않습니다: {e}")
    print(f"[DK2] 게임에서 소품을 불러옵니다: {weapon}, {', '.join(THROWN.values())}", flush=True)
    return made


def write_usd(file, mesh, texture):
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, Vt

    stage = Usd.Stage.CreateNew(str(file))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/Prop")
    stage.SetDefaultPrim(root.GetPrim())
    shape = UsdGeom.Mesh.Define(stage, "/Prop/mesh")
    points = (mesh["v"] @ AXES.T).astype("f4")
    shape.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(points))
    shape.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy((mesh["n"] @ AXES.T).astype("f4")))
    shape.SetNormalsInterpolation("vertex")
    shape.CreateFaceVertexCountsAttr(Vt.IntArray([3] * len(mesh["i"])))
    shape.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(mesh["i"].astype("i4").ravel()))
    shape.CreateSubdivisionSchemeAttr("none")
    shape.CreateDoubleSidedAttr(True)
    shape.CreateExtentAttr([Gf.Vec3f(*map(float, points.min(0))), Gf.Vec3f(*map(float, points.max(0)))])
    material = UsdShade.Material.Define(stage, "/Prop/look")
    surface = UsdShade.Shader.Define(stage, "/Prop/look/surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
    color = surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f)
    color.Set(Gf.Vec3f(0.12, 0.12, 0.12))
    if texture is not None and mesh["uv"] is not None:
        from PIL import Image

        png = file.with_suffix(".png")
        Image.open(texture).convert("RGB").transpose(Image.Transpose.FLIP_TOP_BOTTOM).save(png)  # 게임 텍스처는 뒤집혀 있음
        uv = mesh["uv"].astype("f4")
        UsdGeom.PrimvarsAPI(shape).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "vertex").Set(Vt.Vec2fArray.FromNumpy(uv))
        reader = UsdShade.Shader.Define(stage, "/Prop/look/st")
        reader.CreateIdAttr("UsdPrimvarReader_float2")
        reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("st")
        image = UsdShade.Shader.Define(stage, "/Prop/look/image")
        image.CreateIdAttr("UsdUVTexture")
        image.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./" + png.name)
        image.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
        image.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.CreateOutput("result", Sdf.ValueTypeNames.Float2))
        color.ConnectToSource(image.CreateOutput("rgb", Sdf.ValueTypeNames.Float3))
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(shape.GetPrim()).Bind(material)
    stage.GetRootLayer().Save()


# ---------------------------------------------------------------- 손에 쥐기 (numpy 만 사용)


def matrix(q):
    """(4,) xyzw -> (3, 3)."""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def quat(m):
    """(3, 3) -> (4,) xyzw."""
    k = np.array([
        [m[0, 0] - m[1, 1] - m[2, 2], 0, 0, 0],
        [m[0, 1] + m[1, 0], m[1, 1] - m[0, 0] - m[2, 2], 0, 0],
        [m[0, 2] + m[2, 0], m[1, 2] + m[2, 1], m[2, 2] - m[0, 0] - m[1, 1], 0],
        [m[2, 1] - m[1, 2], m[0, 2] - m[2, 0], m[1, 0] - m[0, 1], m[0, 0] + m[1, 1] + m[2, 2]],
    ])  # fmt: skip
    return np.linalg.eigh(k)[1][:, -1]


def between(a, b, t):
    """회전 a 에서 b 로 t 만큼."""
    p, q = quat(a), quat(b)
    return matrix((1 - t) * p + t * (q if p @ q >= 0 else -q))


def along(direction, up):
    """x 축이 direction, z 축이 되도록 up 을 보는 회전."""
    x = direction / np.linalg.norm(direction)
    y = np.cross(up, x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], 1)


class Grip:
    """총은 어깨에 견착한 오른팔에 붙어 있고, 오른손을 떼는 동작(던지기)에서만 왼팔로 넘어갑니다."""

    def __init__(self, right, left, forward):
        """right, left: 조준 자세의 (팔꿈치 링크 위치, 회전 행렬). forward: 그때 총구가 향할 방향."""
        a, b = self.palm("right", right), self.palm("left", left)
        gun = along(forward, np.array([0.0, 0, 1]))
        self.apart = np.linalg.norm(b - a)
        at = a - gun @ AXES @ GRIP
        self.held = {side: (h[1].T @ (at - h[0]), h[1].T @ gun) for side, h in (("right", right), ("left", left))}

    @staticmethod
    def palm(side, hand):
        return hand[0] + hand[1] @ PALM[side]

    def place(self, right, left, keep):
        """총의 (위치, 회전 행렬). keep: 지금 동작에서 총을 들고 있을 손."""
        at, turn = (right[0] + right[1] @ self.held["right"][0], right[1] @ self.held["right"][1])
        if keep == "right":
            return at, turn
        off = abs(np.linalg.norm(self.palm("left", left) - self.palm("right", right)) - self.apart)
        t = np.clip((off - TOGETHER[0]) / (TOGETHER[1] - TOGETHER[0]), 0, 1)
        t = t * t * (3 - 2 * t)
        spot, other = left[0] + left[1] @ self.held["left"][0], left[1] @ self.held["left"][1]
        return (1 - t) * at + t * spot, between(turn, other, t)
