"""영상을 게임 화면처럼 꾸밉니다: 맵 전체를 위에서 고정해서 보고, 로봇이 못 보는 곳은 어둡게.

카메라의 자리를 정하고(camera), 렌더링한 그림 위에 시야, 갈 길, 체력을 덧그립니다(Overlay). (numpy 와 pillow 만 사용)
"""

import math
import os

import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

SIZE = (1600, 900)
APERTURE = 20.955  # 카메라 센서의 너비(mm)
FOCAL = 40.0  # 멀리서 좁게 찍어서 벽에 가리는 곳을 줄임(mm)
EDGE = 1.0  # 맵 바깥으로 남길 여백(m)
BIGGEST = 24.0  # 맵이 이보다 넓으면 로봇을 따라다님(m)
NEAR, FAR = 0.9, 40.0  # 방향과 상관없이 보이는 거리
DIM, OUTSIDE = 105, 26  # 안 보이는 곳과 맵 바깥의 밝기 (255 가 원래 밝기)
CLOSE = bool(os.environ.get("DK2_CLOSE"))  # 로봇을 크게 잡고 따라다니는 시점 (run_dk2_plan.py --close)
CLOSE_WIDE, CLOSE_BACK = 6.5, 5.0  # 화면에 담을 너비(m), 카메라를 뒤로 물리는 거리(m). 많이 물리면 벽에 가림
if CLOSE:
    DIM = 200


def camera(size, zoom=FOCAL / APERTURE):
    """맵 크기 (가로, 세로) -> (카메라 높이, 로봇을 따라다닐지)."""
    if CLOSE:
        return CLOSE_WIDE * zoom + 1.0, True
    follow = max(size) > BIGGEST
    wide, tall = (18.0, 10.0) if follow else (size[0] + EDGE, size[1] + EDGE)
    wide = max(wide, tall * SIZE[0] / SIZE[1])
    return wide * zoom + 1.0, follow


class Overlay:
    def __init__(self, sight, size, height, fov):
        self.sight, self.height, self.fov = sight, height, fov
        self.center = np.zeros(2)
        self.focal = FOCAL / APERTURE * SIZE[0]  # 픽셀 단위
        half = np.array(size) / 2 + 0.15
        self.border = np.array([[x, y, 2.0] for x, y in ((-half[0], -half[1]), (half[0], -half[1]), half, (-half[0], half[1]))])
        tall = (sight.low < 1.0) & (sight.high > 1.4)
        self.boxes = [v[tall] for v in (sight.center, sight.half, sight.cos, sight.sin)]
        try:
            self.font = ImageFont.load_default(size=22)
        except TypeError:  # 옛 pillow
            self.font = ImageFont.load_default()

    def fit(self, size, zoom):
        """실제 렌즈(초점 거리 / 센서 너비)에 맞춤."""
        self.height, self.focal = camera(size, zoom)[0], zoom * SIZE[0]

    @property
    def eye(self):
        """카메라의 자리와 보는 곳. 똑바로 아래를 보면 위쪽이 어디인지 정할 수 없어서 아주 조금 기울임."""
        x, y = self.center
        if CLOSE:  # 비스듬히 봐서 팔다리의 움직임이 보이게
            return (float(x), float(y) - CLOSE_BACK, self.height), (float(x), float(y), 0.6)
        return (float(x), float(y) - 0.02, self.height), (float(x), float(y), 0.0)

    def pixels(self, points):
        """맵의 점 (n, 3) -> 그림의 점 (n, 2)."""
        eye, target = (np.array(v) for v in self.eye)
        front = (target - eye) / np.linalg.norm(target - eye)
        right = np.cross(front, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, front)
        d = np.asarray(points, float) - eye
        depth = d @ front
        return np.stack([SIZE[0] / 2 + d @ right / depth * self.focal, SIZE[1] / 2 - d @ up / depth * self.focal], 1)

    def visible(self, at, yaw, screens):
        """로봇이 보는 범위의 테두리 (n, 2)."""
        half = math.radians(self.fov / 2)
        front = yaw + np.linspace(-half, half, 181)
        around = yaw + np.linspace(half, 2 * math.pi - half, 60)
        angles = np.concatenate([front, around])
        most = np.concatenate([np.full(len(front), FAR), np.full(len(around), NEAR)])
        ray = np.stack([np.cos(angles), np.sin(angles)], 1)
        center, size, c, s = self.boxes
        o = at - center
        near, far = np.zeros((len(ray), len(o))), np.full((len(ray), len(o)), FAR)
        for axis, (a, b) in enumerate(((c, s), (-s, c))):
            start = o[:, 0] * a + o[:, 1] * b
            step = ray[:, :1] * a + ray[:, 1:] * b
            step = np.where(np.abs(step) < 1e-9, 1e-9, step)
            p, q = (-size[:, axis] - start) / step, (size[:, axis] - start) / step
            near, far = np.maximum(near, np.minimum(p, q)), np.minimum(far, np.maximum(p, q))
        hit = np.where((near < far) & (near > 1e-6), near + 0.12, FAR).min(1)  # 벽은 조금 보이게
        a, b = screens
        if len(a):  # 닫힌 문과 커튼
            e, w = b - a, a - at
            cross = ray[:, :1] * e[:, 1] - ray[:, 1:] * e[:, 0]
            cross = np.where(np.abs(cross) < 1e-9, 1e-9, cross)
            t = (w[:, 0] * e[:, 1] - w[:, 1] * e[:, 0]) / cross
            u = (w[:, 0] * ray[:, 1:] - w[:, 1] * ray[:, :1]) / cross
            hit = np.minimum(hit, np.where((t > 0) & (u >= 0) & (u <= 1), t + 0.06, FAR).min(1))
        return at + ray * np.minimum(hit, most)[:, None]

    def paint(self, frame, at, yaw, screens, path=None, text="", shine=None):
        """frame: (900, 1600, 3) uint8 -> 같은 크기의 꾸민 그림. shine: 어둡게 한 뒤에 빛나는 효과를 덧그리는 함수."""
        small = (SIZE[0] // 4, SIZE[1] // 4)
        light = Image.new("L", small, OUTSIDE)
        draw = ImageDraw.Draw(light)

        def quarter(points):
            return [tuple(p) for p in (self.pixels(points) / 4).tolist()]

        draw.polygon(quarter(self.border), fill=DIM)
        seen = self.visible(np.asarray(at, float), yaw, screens)
        draw.polygon(quarter(np.column_stack([seen, np.full(len(seen), 0.6)])), fill=255)
        light = light.filter(ImageFilter.GaussianBlur(1.2)).resize(SIZE, Image.BILINEAR)
        picture = ImageChops.multiply(Image.fromarray(frame), Image.merge("RGB", (light, light, light)))
        if shine is not None:
            picture = Image.fromarray(shine(np.asarray(picture)))
        draw = ImageDraw.Draw(picture)
        if path is not None and len(path) > 1:
            line = self.pixels(np.column_stack([path, np.full(len(path), 0.02)]))
            draw.line([tuple(p) for p in line.tolist()], fill=(90, 200, 255), width=2)
        x, y = self.pixels(np.array([[*at, 0.0]]))[0]
        r = 0.42 / self.height * self.focal
        draw.ellipse((x - r, y - r, x + r, y + r), outline=(90, 200, 255), width=2)
        if text:
            draw.rectangle((16, SIZE[1] - 52, 32 + draw.textlength(text, font=self.font), SIZE[1] - 16), fill=(18, 22, 28))
            draw.text((24, SIZE[1] - 47), text, fill=(225, 235, 240), font=self.font)
        return np.asarray(picture)
