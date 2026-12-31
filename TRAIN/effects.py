"""게임의 효과(총구 화염, 탄 궤적, 벽 파편, 피, 탄피, 폭발, 섬광)와 소리를 영상에 넣습니다.

모양, 색, 빠르기, 수명은 게임의 data/effects/*.xml 을 읽어 그대로 재생하고, 그림과 소리도 설치된 게임에서 바로 읽습니다.
렌더링한 그림 위에 덧그리며, 깊이 그림이 있으면 벽이나 사람 뒤에 있는 효과를 가립니다. (numpy, pillow, opencv 사용)
"""

import math
import random
import re
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image

G = 9.8
FIRE = {"M16A4": "m16_fire", "Type 56": "type56_fire", "TT33": "tt33_fire", "PM63": "type56_fire"}  # 무기 정의에 없을 때
BLOOD = [f"blood_splatter_0{i}.tga" for i in range(1, 9)]
STREAK = [f"blood_directional_0{i}.tga" for i in range(1, 5)]


def number(tag, key, default=0.0):
    return float(tag.get(key, default)) if tag is not None else default


def color(text):
    text = (text or "FFFFFFFF").ljust(8, "F")
    return np.array([int(text[i : i + 2], 16) for i in (0, 2, 4, 6)], np.float32) / 255


def read_xml(file):
    text = re.sub(r"<!--.*?-->", "", file.read_text(encoding="utf-8", errors="replace"), flags=re.S)
    return ET.fromstring(text)


class Library:
    """게임 폴더에서 효과의 정의, 그림, 소리를 읽음."""

    def __init__(self, data):
        self.data, self.pictures = Path(data), {}
        self.systems = {}
        for name in ("particles.xml", "muzzle_flashes.xml"):
            for s in read_xml(self.data / "effects" / name).iter("ParticleSystem"):
                self.systems[s.get("name")] = list(s.iter("Emitter"))
        atlas = read_xml(self.data / "textures" / "fx" / "decals.xml")
        self.sprites = {s.get("n"): [int(s.get(k)) for k in "xywh"] for s in atlas.iter("sprite")}
        self.sounds = {}
        for s in read_xml(self.data / "sounds" / "sounds_library.xml").iter("Sound"):
            paths = [p.get("name") for p in s.iter("Path")] or [s.get("Path")]
            self.sounds[s.get("ID")] = [p for p in paths if p]
        self.guns = {}
        for f in sorted((self.data / "equipment").glob("firearms*.xml")):
            for gun in read_xml(f).iter("Firearm"):
                flash, fire = gun.find("MuzzleFlash"), gun.find("Sounds/Fire")
                if flash is not None:
                    self.guns[gun.get("name")] = dict(
                        flares=[x.get("particles") for x in flash.iter("Flare")], tracer=flash.get("tracerTemplate"),
                        fire=fire.get("name") if fire is not None else None,
                    )  # fmt: skip

    def picture(self, path):
        """data/... 그림을 (높이, 너비, 4) 0~1 로. 없으면 None."""
        if path not in self.pictures:
            file = self.data.parent / path
            self.pictures[path] = np.asarray(Image.open(file).convert("RGBA"), np.float32) / 255 if file.is_file() else None
        return self.pictures[path]

    def gun(self, name):
        found = self.guns.get(name)
        if found:
            return found
        near = next((g for n, g in self.guns.items() if n.startswith(name.split()[0])), None)
        return near or dict(flares=["FX_MUZZLE_FLASH_RIFLE_01"], tracer="Tracer_Rifle", fire=FIRE.get(name, "type56_fire"))


class Particle:
    """날아가는 그림 한 장. 게임처럼 바닥과 나란히 누운 판."""

    def __init__(self, lib, emitter, pos, yaw, rng, line=None):
        life, first, move, look = (emitter.find(k) for k in ("Particle", "Initial", "Movement", "Material"))

        def pick(tag, key, default=0.0):
            low = number(tag, key, default)
            return rng.uniform(low, number(tag, key + "Max", low))

        self.wait, self.age, self.life = 0.0, 0.0, max(pick(life, "lifetime", 1.0), 0.04)
        self.picture = lib.picture(look.get("mainTex"))
        self.color, self.blend = color(look.get("colorize")), look.get("blendMode", "normal")
        self.fade = number(look, "fadeIn"), number(look, "fadeOut", 1.0)
        self.tested, self.soft = look.get("depthTested", "1") != "0", number(look, "softThickness")
        size = pick(first, "scale", 1.0)
        self.size = np.array([size * number(first, "sizeX", 1.0), size * number(first, "sizeZ", 1.0)])
        self.grow = number(move, "scaleStart", 1.0), number(move, "scaleEnd", 1.0)
        self.turn, self.spin = math.radians(pick(first, "orient")), math.radians(number(move, "rotationPerSec"))
        self.front, self.yaw = yaw, yaw
        # 게임의 축: X 오른쪽, Y 위, Z 앞
        going = yaw - self.turn if move is not None and move.get("direction") == "orient" else yaw
        right, up, ahead = (pick(move, "speed" + k) for k in "XYZ")
        ahead_, right_ = np.array([math.cos(going), math.sin(going)]), np.array([math.sin(going), -math.cos(going)])
        self.speed = np.array([*(ahead_ * ahead + right_ * right), up])
        self.drag = 10.0 * number(move, "friction")
        self.falls, self.bounce = move is not None and move.get("gravity") == "true", number(move, "bounce")
        self.pos, self.line = np.array(pos, float), line
        # 스스로 빛나는 것은 어두운 곳에서도 밝게 보임
        self.glows = self.blend != "normal" or any(k in look.get("mainTex") for k in ("muzzleflash", "explosion_"))
        anim = look.find("TextureAnimation")
        self.frame = None
        if anim is not None and self.picture is not None:
            w, h = int(anim.get("frameWidth")), int(anim.get("frameHeight"))
            across, down = self.picture.shape[1] // w, self.picture.shape[0] // h
            begin, end = int(anim.get("startFrame", 0)), int(anim.get("endFrame", across * down))
            if begin < 0:
                begin, end = 0, across * down
            self.frame = w, h, across, begin, max(end, begin + 1), number(anim, "animSpeed", 1.0)
            self.still = rng.randrange(begin, end) if look.get("randomAnimFrame") == "1" else None
        # 게임의 기본 판은 그림의 위쪽이 뒤를, 잘게 나눈 판은 앞을 향함
        self.flip = "tessellated" in (life.get("mesh") or "")

    def step(self, dt):
        if self.wait > 0:
            self.wait -= dt
            return True
        self.age += dt
        self.pos += self.speed * dt
        self.speed *= math.exp(-self.drag * dt)
        self.turn += self.spin * dt
        if self.falls:
            self.speed[2] -= G * dt
            if self.pos[2] < 0.03:
                self.pos[2] = 0.03
                self.speed = self.speed * [0.4, 0.4, -0.3] if self.bounce else np.zeros(3)
        return self.age < self.life

    def image(self):
        t = min(self.age / self.life, 0.9999)
        if self.frame is None:
            return self.picture
        w, h, across, begin, end, speed = self.frame
        k = self.still if self.still is not None else begin + int((t * speed % 1.0) * (end - begin))
        x, y = k % across * w, k // across * h
        return self.picture[y : y + h, x : x + w]

    def alpha(self):
        t, (fade_in, fade_out) = self.age / self.life, self.fade
        a = min(t / fade_in, 1.0) if fade_in > 0 else 1.0
        return a * (1.0 if t <= fade_out or fade_out >= 1 else max((1 - t) / (1 - fade_out), 0.0))

    def corners(self):
        """그림의 왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래가 놓일 자리."""
        t = self.age / self.life
        grow = self.grow[0] + (self.grow[1] - self.grow[0]) * t
        if self.line is not None:  # 탄 궤적: 그림의 가로가 날아가는 방향
            a, b = self.line
            way = (b - a) / max(np.linalg.norm(b - a), 1e-6)
            side = np.array([way[1], -way[0], 0.0]) * self.size[0] * grow / 2
            return np.array([a - side, b - side, b + side, a + side])
        c, s = math.cos(self.turn), math.sin(self.turn)
        f, r = np.array([math.cos(self.yaw), math.sin(self.yaw), 0]), np.array([math.sin(self.yaw), -math.cos(self.yaw), 0])
        u, v = (c * r - s * f) * self.size[0] * grow / 2, (c * f + s * r) * self.size[1] * grow / 2
        v = v if self.flip else -v
        return self.pos + np.array([-u + v, u + v, u - v, -u - v])


class Camera:
    """맵의 점을 화면의 점과 깊이로 바꿈."""

    def __init__(self, eye, target, focal, size):
        self.eye = np.asarray(eye, float)
        front = np.asarray(target, float) - self.eye
        self.front = front / np.linalg.norm(front)
        right = np.cross(self.front, [0.0, 0.0, 1.0])
        self.right = right / np.linalg.norm(right)
        self.up, self.focal, self.size = np.cross(self.right, self.front), focal, size

    def __call__(self, points):
        d = np.asarray(points, float) - self.eye
        far = d @ self.front
        near = np.maximum(far, 0.05)
        x, y = d @ self.right / near * self.focal, d @ self.up / near * self.focal
        return np.stack([self.size[0] / 2 + x, self.size[1] / 2 - y], 1), far


class Plain:
    """OpenCV 가 없을 때 대신 쓰는, 여기서 필요한 네 함수. 느리지만 결과는 같음."""

    INTER_AREA = INTER_LINEAR = LINE_AA = None

    @staticmethod
    def getPerspectiveTransform(source, goal):
        rows, right = [], []
        for (x, y), (u, v) in zip(np.asarray(source, float), np.asarray(goal, float), strict=True):
            rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
            right += [u, v]
        return np.append(np.linalg.lstsq(np.array(rows), np.array(right), rcond=None)[0], 1.0).reshape(3, 3)

    @staticmethod
    def _pick(picture, x, y):
        """그림의 (x, y) 를 네 점 사이로 이어서 읽음. 바깥은 0."""
        h, w = picture.shape[:2]
        x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
        out = np.zeros((*x.shape, *picture.shape[2:]), np.float32)
        for i in (0, 1):
            for j in (0, 1):
                u, v = x0 + i, y0 + j
                part = (1 - np.abs(x - u)) * (1 - np.abs(y - v)) * ((u >= 0) & (u < w) & (v >= 0) & (v < h))
                part = part.astype(np.float32)
                value = picture[np.clip(v, 0, h - 1), np.clip(u, 0, w - 1)]
                out += value * (part[..., None] if picture.ndim == 3 else part)
        return out

    @classmethod
    def warpPerspective(cls, picture, m, size, flags=None):
        x, y = np.meshgrid(np.arange(size[0], dtype=float), np.arange(size[1], dtype=float))
        a, b, c = np.linalg.pinv(m) @ np.stack([x.ravel(), y.ravel(), np.ones(x.size)])
        c = np.where(np.abs(c) < 1e-9, 1e-9, c)
        return cls._pick(picture, (a / c).reshape(x.shape), (b / c).reshape(x.shape))

    @staticmethod
    def resize(picture, size, interpolation=None):
        """칸마다 평균을 내서 줄임."""
        for axis, n in ((0, size[1]), (1, size[0])):
            edge = np.linspace(0, picture.shape[axis], n + 1).astype(int)
            count = np.maximum(np.diff(edge), 1).reshape([-1 if k == axis else 1 for k in range(picture.ndim)])
            picture = np.add.reduceat(picture, np.minimum(edge[:-1], picture.shape[axis] - 1), axis=axis) / count
        return picture.astype(np.float32)

    @staticmethod
    def line(out, a, b, color, thick, kind=None):
        n = int(max(abs(b[0] - a[0]), abs(b[1] - a[1]))) + 1
        for x, y in zip(np.linspace(a[0], b[0], n).astype(int), np.linspace(a[1], b[1], n).astype(int), strict=True):
            if 0 <= x < out.shape[1] and 0 <= y < out.shape[0]:
                out[y : y + thick, x : x + thick] = color


class Effects:
    def __init__(self, data, seed=0, wall=None):
        """wall(a, b): a 에서 b 방향으로 날아간 탄이 벽에 맞는 곳과 벽이 있는지."""
        try:
            import cv2
        except ImportError:
            cv2 = Plain

        self.cv2, self.lib, self.rng = cv2, Library(data), random.Random(seed)
        self.wall, self.time = wall, 0.0
        self.flying, self.lights, self.marks, self.shells, self.sounds = [], [], [], [], []
        y, x = np.mgrid[-1:1:64j, -1:1:64j]
        self.round = np.clip(1 - np.hypot(x, y), 0, 1).astype(np.float32) ** 1.5
        shell = self.lib.picture("data/textures/fx/bullet_shell_02.dds")
        self.brass = shell[..., :3].mean((0, 1)) * 1.6 if shell is not None else np.array([0.8, 0.6, 0.25])

    # ------------------------------------------------------------------ 일어난 일

    def sound(self, name, volume=1.0, after=0.0):
        if self.lib.sounds.get(name):
            self.sounds.append((self.time + after, self.rng.choice(self.lib.sounds[name]), volume))

    def spawn(self, name, pos, yaw, line=None):
        for e in self.lib.systems.get(name, []):
            look = e.find("Material")
            if look.get("distortPostProcess") == "1" or self.lib.picture(look.get("mainTex")) is None:
                continue
            every, lasts = max(number(e, "emitDelay", 0.1), 0.001), number(e, "duration")
            times = min(max(int(math.ceil(lasts / every - 1e-6)), 1), 40)
            box = [number(e, "spawnBoxSize" + k) for k in "XYZ"]
            for k in range(times):
                for _ in range(int(number(e, "emitCount", 1))):
                    right, up, ahead = (
                        number(e, "spawnOffset" + a) + self.rng.uniform(-0.5, 0.5) * b for a, b in zip("XYZ", box, strict=True)
                    )
                    c, s = math.cos(yaw), math.sin(yaw)
                    at = np.asarray(pos, float) + [c * ahead + s * right, s * ahead - c * right, up]
                    p = Particle(self.lib, e, at, yaw, self.rng, line if e.get("shape") != "end" else None)
                    p.wait = number(e, "startDelay") + k * every
                    self.flying.append(p)

    def light(self, pos, radius, more, lasts, strength):
        self.lights.append([np.asarray(pos, float), radius, more, lasts, 0.0, strength])

    def mark(self, sprite, pos, yaw, size, grows=None):
        """바닥에 남는 자국."""
        self.marks.append(dict(sprite=sprite, pos=np.array([*pos[:2], 0.012]), yaw=yaw, size=size, age=0.0, grows=grows))
        if len(self.marks) > 150:
            self.marks.pop(0)

    def shot(self, gun, muzzle, body, what, dead, near=1.0, yaw=None, metal=False):
        """gun: 무기 이름, muzzle: 총구, body: 표적의 몸, what: 맞은 결과."""
        gun, muzzle, body = self.lib.gun(gun), np.asarray(muzzle, float), np.asarray(body, float)
        if yaw is None:
            yaw = math.atan2(body[1] - muzzle[1], body[0] - muzzle[0])
        self.spawn(self.rng.choice(gun["flares"]), muzzle - 0.2 * np.array([math.cos(yaw), math.sin(yaw), 0]), yaw)
        self.light(muzzle, 0.75, 1.5, 0.1, 6 * 0.2)
        self.sound(gun["fire"], 0.9 * near)
        self.sound("rifle_shell_drop", 0.25 * near, 0.35)
        right = np.array([math.sin(yaw), -math.cos(yaw)]) * self.rng.uniform(1.2, 2.2)
        back = np.array([math.cos(yaw), math.sin(yaw)])
        self.shells.append(dict(pos=muzzle - [*(back * 0.55), 0.0], speed=np.array([*(right - back * 0.3), 1.4]), yaw=self.rng.uniform(0, 6.3)))
        end = body
        if what == "빗나감":  # 표적 옆을 지나 벽에 맞음
            off = yaw + self.rng.choice((-1, 1)) * (math.atan2(0.35, np.linalg.norm(body - muzzle)) + self.rng.uniform(0, 0.05))
            way = np.array([math.cos(off), math.sin(off)])
            far = self.wall(muzzle, off) if self.wall else None
            end = np.array([*(muzzle[:2] + way * (far or 12.0)), muzzle[2]])
            if far:
                self.spawn("Hit_Wall", end - [*(way * 0.03), 0], off + math.pi)
        elif metal:  # 로봇이 맞으면 피 대신 불꽃
            self.spawn("Hit_Metal", body, yaw + math.pi)
        elif what == "방탄복에 막힘":
            self.spawn("Hit_Padding", body, yaw + math.pi)
        else:
            self.spawn("BloodSplatter01", body, yaw)
            for _ in range(2):
                self.mark(self.rng.choice(BLOOD), body[:2] + [self.rng.gauss(0, 0.25), self.rng.gauss(0, 0.25)], self.rng.uniform(0, 6.3), 0.5 * self.rng.uniform(0.5, 1))
            self.mark(self.rng.choice(STREAK), body[:2] + back * self.rng.uniform(0.5, 0.9), yaw - math.pi / 2, self.rng.uniform(0.7, 1.0))
        if dead:
            self.mark("pool", body[:2] + back * 0.35, self.rng.uniform(0, 6.3), self.rng.uniform(1.0, 1.4), 3.0)
        if (end - muzzle)[:2] @ back > 0.6:  # 총구 바로 앞의 표적에는 궤적이 없음
            self.spawn(gun["tracer"], muzzle, yaw, (muzzle, end))

    def happen(self, e):
        """환경이 적어 둔 일 하나."""
        kind = e["kind"]
        if kind == "shot":
            self.shot(e["gun"], e["muzzle"], e["body"], e["what"], e["dead"], 1.0 if e["who"] == "robot" else 0.75, e.get("yaw"), e["who"] != "robot")
        elif kind == "boom":
            name, sound = ("FragGrenade", "frag_expl") if e["item"] == "frag" else ("Flashbang", "flash_expl")
            self.spawn(name, [*e["pos"][:2], 0.05], self.rng.uniform(0, 6.3))
            self.light([*e["pos"][:2], 1.0], 1.0, 4.5, 0.25, 5 * 0.25)
            self.mark("scorch", e["pos"], self.rng.uniform(0, 6.3), self.rng.uniform(0.9, 1.3))
            self.sound(sound, 1.0)
        elif kind == "sound":
            self.sound(e["name"], e.get("volume", 0.8))

    def step(self, dt):
        self.time += dt
        self.flying = [p for p in self.flying if p.step(dt)]
        for v in self.lights:
            v[4] += dt
        self.lights = [v for v in self.lights if v[4] < v[3]]
        for m in self.marks:
            m["age"] += dt
        for s in self.shells:
            if s["speed"] is not None:
                s["speed"][2] -= G * dt
                s["pos"] = s["pos"] + s["speed"] * dt
                s["yaw"] += 14 * dt
                if s["pos"][2] < 0.01:
                    s["pos"][2] = 0.01
                    s["speed"] = s["speed"] * [0.45, 0.45, -0.3] if abs(s["speed"][2]) > 0.8 else None
        self.shells = self.shells[-200:]

    # ------------------------------------------------------------------ 그리기

    def _warp(self, picture, corners, camera):
        """그림을 화면의 네 점에 맞춤. (그릴 곳, 맞춘 그림, 깊이) 나 None."""
        spots, far = camera(corners)
        if far.min() < 0.1:
            return None
        w, h = camera.size
        x0, y0 = np.maximum(np.floor(spots.min(0)).astype(int), 0)
        x1, y1 = np.minimum(np.ceil(spots.max(0)).astype(int) + 1, (w, h))
        if x1 - x0 < 1 or y1 - y0 < 1:
            return None
        ph, pw = picture.shape[:2]
        big = max(np.linalg.norm(spots[1] - spots[0]), np.linalg.norm(spots[3] - spots[0]), 1.0)
        if max(pw, ph) > 2 * big:  # 크게 줄일 때 자글거리지 않게 미리 줄임
            k = big / max(pw, ph)
            picture = self.cv2.resize(picture, (max(int(pw * k), 2), max(int(ph * k), 2)), interpolation=self.cv2.INTER_AREA)
            ph, pw = picture.shape[:2]
        source = np.float32([[0, 0], [pw, 0], [pw, ph], [0, ph]])
        m = self.cv2.getPerspectiveTransform(source, np.float32(spots - [x0, y0]))
        out = self.cv2.warpPerspective(picture, m, (int(x1 - x0), int(y1 - y0)), flags=self.cv2.INTER_LINEAR)
        return (slice(y0, y1), slice(x0, x1)), out, float(far.mean())

    def draw(self, frame, camera, depth=None, part="all"):
        """frame: (높이, 너비, 3) uint8. depth: 같은 크기의 깊이(m) 나 None.

        part: "dull" 은 빛을 받는 것(자국, 탄피, 연기, 피), "bright" 는 스스로 빛나는 것(화염, 폭발, 궤적)만.
        """
        dull, bright = part != "bright", part != "dull"
        flying = [p for p in self.flying if p.wait <= 0 and (bright if p.glows else dull)]
        if not (flying or (bright and self.lights) or (dull and (self.marks or self.shells))):
            return frame
        out = np.asarray(frame, np.float32) / 255
        if dull and depth is not None:
            self._draw_marks(out, camera, depth)
        if dull:
            self._draw_shells(out, camera, depth)
        for pos, radius, more, lasts, age, strength in self.lights if bright else ():
            pulse = math.sin(math.pi * min(age / lasts + 0.35, 1.0))
            r = radius + more * pulse
            flat = np.array([[-r, r, 0], [r, r, 0], [r, -r, 0], [-r, -r, 0]]) + [*pos[:2], 0.05]
            if got := self._warp(self.round, flat, camera):
                at, glow, _ = got
                tint = np.array([0xBF, 0x7E, 0x13], np.float32) / 255 * strength * pulse
                out[at] *= 1 + glow[..., None] * tint
        for p in flying:
            got = self._warp(p.image(), p.corners(), camera)
            if got is None:
                continue
            at, picture, far = got
            a = picture[..., 3:] * p.color[3] * p.alpha()
            if depth is not None and p.tested:
                a = a * np.clip((depth[at] - far) / max(p.soft * 0.3, 0.03) + 1.0, 0, 1)[..., None]
            rgb = picture[..., :3] * p.color[:3]
            if p.blend in ("add", "add_masked"):
                out[at] += rgb * a
            elif p.blend == "screen":
                out[at] = 1 - (1 - np.clip(out[at], 0, 1)) * (1 - rgb * a)
            else:
                out[at] = out[at] * (1 - a) + rgb * a
        return (np.clip(out, 0, 1) * 255).astype(np.uint8)

    def _draw_marks(self, out, camera, depth):
        fx = "data/textures/fx/"
        for m in self.marks:
            size = m["size"]
            if m["sprite"] == "pool":
                k = min(int(m["age"] / m["grows"] * 24), 23)
                sheet = self.lib.picture(fx + "blood_pool.dds")
                # 그림 파일의 아래 줄이 작은 웅덩이라서 거꾸로 셈
                picture = sheet[k // 8 * 128 :, k % 8 * 128 :][:128, :128] if sheet is not None else None
            elif m["sprite"] == "scorch":
                picture = self.lib.picture(fx + "explosion_mark.dds")
            else:
                x, y, w, h = self.lib.sprites[m["sprite"]]
                sheet = self.lib.picture(fx + "decals.dds")
                picture = sheet[y : y + h, x : x + w] if sheet is not None else None
            if picture is None:
                continue
            c, s = math.cos(m["yaw"]), math.sin(m["yaw"])
            wide = size * picture.shape[1] / max(picture.shape[:2])
            tall = size * picture.shape[0] / max(picture.shape[:2])
            u, v = np.array([c, s, 0]) * wide / 2, np.array([-s, c, 0]) * tall / 2
            got = self._warp(picture, m["pos"] + np.array([-u + v, u + v, u - v, -u - v]), camera)
            if got is None:
                continue
            at, picture, far = got
            floor = (np.abs(depth[at] - self._floor(camera)[at]) < 0.06)[..., None]  # 바닥에만
            if m["sprite"] == "scorch":  # overlay: 회색(0.5)은 그대로, 어두운 곳은 어둡게
                under, over = out[at], picture[..., :3]
                mixed = np.where(under < 0.5, 2 * under * over, 1 - 2 * (1 - under) * (1 - over))
                out[at] = np.where(floor & (picture[..., 3:] > 0.5), mixed, under)
            else:
                a = picture[..., 3:] * floor * 0.9
                out[at] = out[at] * (1 - a) + picture[..., :3] * 0.75 * a

    def _floor(self, camera):
        """바닥만 있을 때의 깊이."""
        key = (*camera.eye.round(4), *camera.front.round(5))
        if getattr(self, "_key", None) != key:
            w, h = camera.size
            x = (np.arange(w) + 0.5 - w / 2) / camera.focal
            y = (h / 2 - np.arange(h) - 0.5) / camera.focal
            down = camera.front[2] + x[None] * camera.right[2] + y[:, None] * camera.up[2]
            self._key, self._plain = key, np.where(down < -1e-6, -camera.eye[2] / np.minimum(down, -1e-6), 1e6).astype(np.float32)
        return self._plain

    def _draw_shells(self, out, camera, depth):
        for s in self.shells:
            way = np.array([math.cos(s["yaw"]), math.sin(s["yaw"]), 0]) * 0.028
            spots, far = camera(np.array([s["pos"] - way, s["pos"] + way]))
            x, y = spots.mean(0).astype(int)
            if far.min() < 0.1 or not (0 <= x < camera.size[0] and 0 <= y < camera.size[1]):
                continue
            if depth is not None and depth[y, x] < far.mean() - 0.05:
                continue
            thick = max(int(round(0.012 * camera.focal / far.mean())), 1)
            a, b = (tuple(int(v) for v in p) for p in spots)
            self.cv2.line(out, a, b, tuple(float(v) for v in self.brass), thick, self.cv2.LINE_AA)

    # ------------------------------------------------------------------ 소리

    def add_sound(self, video, seconds):
        """모아 둔 소리를 섞어서 영상에 넣음. 성공하면 True."""
        ffmpeg, rate = find_ffmpeg(), 44100
        if ffmpeg is None or not self.sounds:
            return False
        track, cache = np.zeros(int((seconds + 0.5) * rate), np.float32), {}
        for when, path, volume in self.sounds:
            if path not in cache:
                file = self.lib.data.parent / path
                raw = subprocess.run(
                    [ffmpeg, "-v", "error", "-i", str(file), "-f", "f32le", "-ac", "1", "-ar", str(rate), "-"], capture_output=True
                ).stdout if file.is_file() else b""  # fmt: skip
                cache[path] = np.frombuffer(raw, np.float32)
            begin = int(when * rate)
            part = cache[path][: max(len(track) - begin, 0)]
            track[begin : begin + len(part)] += part * volume
        track = np.tanh(track * 0.8)  # 겹쳐도 찢어지지 않게
        video = Path(video)
        with tempfile.TemporaryDirectory() as folder:
            sound, done = Path(folder) / "s.f32", Path(folder) / "out.mp4"
            sound.write_bytes(track.astype(np.float32).tobytes())
            ok = subprocess.run([
                ffmpeg, "-y", "-v", "error", "-i", str(video), "-f", "f32le", "-ac", "1", "-ar", str(rate), "-i", str(sound),
                "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(done),
            ], capture_output=True)  # fmt: skip
            if ok.returncode or not done.is_file():
                return False
            video.write_bytes(done.read_bytes())
        return True


def find_ffmpeg():
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        import shutil

        return shutil.which("ffmpeg")


def wall_finder(sight, height=1.2):
    """탄이 벽까지 가는 거리를 구하는 함수. sight: enemy_watch.Sight."""
    use = (sight.low < height) & (sight.high > height)
    center, half, cos, sin = sight.center[use], sight.half[use], sight.cos[use], sight.sin[use]

    def far(start, yaw):
        way, o = np.array([math.cos(yaw), math.sin(yaw)]), start[:2] - center
        near, away = np.zeros(len(o)), np.full(len(o), 30.0)
        for axis, (a, b) in enumerate(((cos, sin), (-sin, cos))):
            begin, step = o[:, 0] * a + o[:, 1] * b, way[0] * a + way[1] * b
            step = np.where(np.abs(step) < 1e-9, 1e-9, step)
            p, q = (-half[:, axis] - begin) / step, (half[:, axis] - begin) / step
            near, away = np.maximum(near, np.minimum(p, q)), np.minimum(away, np.maximum(p, q))
        hits = near[(near < away) & (near > 0.05)]
        return float(hits.min()) if len(hits) else None

    return far
