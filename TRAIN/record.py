"""시뮬레이션 화면을 mp4 로 저장합니다.

프레임을 메모리에 모으지 않고 찍는 대로 파일에 씁니다. 중간에 창을 닫아도 그때까지의 영상은 볼 수 있습니다.
"""

import datetime
from pathlib import Path

FPS = 25


class Fallback:
    """ffmpeg 이 없을 때 OpenCV 로 저장."""

    def __init__(self, file, width, height):
        import cv2

        self.cv2, self.out = cv2, cv2.VideoWriter(str(file), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (width, height))

    def send(self, frame):
        self.out.write(self.cv2.cvtColor(frame, self.cv2.COLOR_RGB2BGR))

    def close(self):
        self.out.release()


class Recorder:
    def __init__(self, folder, name="plan", minutes=10.0):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.file = Path(folder) / f"{name}_{datetime.datetime.now():%Y%m%d_%H%M%S}.mp4"
        self.most, self.count, self.writer = int(minutes * 60 * FPS), 0, None

    @property
    def full(self):
        return self.count >= self.most

    def _open(self, width, height):
        try:
            import imageio_ffmpeg
        except ImportError:
            return Fallback(self.file, width, height)
        writer = imageio_ffmpeg.write_frames(
            str(self.file), (width, height), fps=FPS, codec="libx264", quality=None, bitrate=None, macro_block_size=2,
            output_params=["-crf", "20", "-preset", "veryfast", "-movflags", "+frag_keyframe+empty_moov+default_base_moof"],
        )  # fmt: skip
        writer.send(None)
        return writer

    def add(self, frame):
        """frame: (높이, 너비, 3) uint8. 화면이 준비되기 전의 검은 프레임은 건너뜀."""
        if frame is None or self.full or (self.count == 0 and int(frame.max()) == 0):
            return
        if self.writer is None:
            self.writer = self._open(*frame.shape[1::-1])
        self.writer.send(frame.copy(order="C"))
        self.count += 1

    def close(self):
        """영상을 마무리하고 파일을 돌려줌. 찍은 것이 없으면 None."""
        if self.writer is None:
            return None
        self.writer.close()
        self.writer = None
        return self.file
