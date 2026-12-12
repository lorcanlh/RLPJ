"""Make road-only replay videos, keeping each original decision frame at 5 Hz."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
from scipy.ndimage import find_objects, label
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
ANIMS = ROOT / "report" / "figs" / "anim"
OUT = ROOT / "slides" / "replay"
STEPS = 40
FRAMES_PER_STEP = 6
PANEL_WIDTH = 600
PANEL_GAP = 16


@dataclass
class Car:
    kind: str
    x: float
    y: float
    sprite: Image.Image


def separate(panel: Image.Image) -> tuple[np.ndarray, list[Car]]:
    """Split the simulator renderer's colored car rectangles from the road."""
    pixels = np.asarray(panel, dtype=np.int16)
    r, g, b = np.moveaxis(pixels, -1, 0)
    masks = {
        "traffic": (b - r > 55) & (g - r > 35),
        "ego": (g - r > 60) & (g - b > 55),
        "crash": (r - g > 55) & (r - b > 45),
    }
    road = pixels.copy()
    cars = []
    for kind, mask in masks.items():
        for ys, xs in find_objects(label(mask)[0]):
            if xs.stop - xs.start < 3 or ys.stop - ys.start < 4:
                continue
            x0, x1 = max(0, xs.start - 2), min(panel.width, xs.stop + 2)
            y0, y1 = max(0, ys.start - 2), min(panel.height, ys.stop + 2)
            cars.append(Car(kind, (x0 + x1) / 2, (y0 + y1) / 2, panel.crop((x0, y0, x1, y1))))
            road[y0:y1, x0:x1] = np.median(pixels[y0:y1], axis=1)[:, None, :]
    return road.astype(np.uint8), cars


def camera_shift(road_a: np.ndarray, road_b: np.ndarray) -> int:
    """Estimate vertical travel from the light lane markings."""
    rows_a = (road_a.min(axis=2) > 150).sum(axis=1).astype(float)
    rows_b = (road_b.min(axis=2) > 150).sum(axis=1).astype(float)
    height = len(rows_a)
    offsets = range(-44, 45)
    return max(offsets, key=lambda dy: np.dot(
        rows_a[max(0, -dy):min(height, height - dy)],
        rows_b[max(0, dy):min(height, height + dy)],
    ) - 800 * abs(dy))


def match(cars_a: list[Car], cars_b: list[Car], dy: int) -> list[tuple[int, int]]:
    if not cars_a or not cars_b:
        return []
    cost = np.full((len(cars_a), len(cars_b)), 1e5)
    for i, a in enumerate(cars_a):
        for j, b in enumerate(cars_b):
            if a.kind == b.kind == "traffic":
                dx = b.x - a.x
                lane_change = b.y - a.y - dy
                if abs(dx) <= 115 and abs(lane_change) <= 26:
                    cost[i, j] = abs(dx + 22) + 3 * abs(lane_change)
            elif a.kind == b.kind and abs(b.x - a.x) < 130 and abs(b.y - a.y) < 40:
                cost[i, j] = abs(b.x - a.x) + abs(b.y - a.y)
    rows, cols = linear_sum_assignment(cost)
    return [(i, j) for i, j in zip(rows, cols) if cost[i, j] < 125]


def paste(frame: Image.Image, car: Car, x: float, y: float, opacity: float = 1.0) -> None:
    sprite = car.sprite
    origin = (round(x - sprite.width / 2), round(y - sprite.height / 2))
    mask = None if opacity == 1 else Image.new("L", sprite.size, round(255 * opacity))
    frame.paste(sprite, origin, mask)


def interpolate(a, b) -> list[Image.Image]:
    road_a, start = a
    road_b, end = b
    dy = camera_shift(road_a, road_b)
    pairs = match(start, end, dy)
    paired_a = {i for i, _ in pairs}
    paired_b = {j for _, j in pairs}
    rows = np.arange(road_a.shape[0])
    frames = []
    for i in range(1, FRAMES_PER_STEP):
        t = i / FRAMES_PER_STEP
        # Use one backdrop with the camera between the two decision positions.
        backdrop = road_a if t < 0.5 else road_b
        offset = round(-t * dy if t < 0.5 else (1 - t) * dy)
        frame = Image.fromarray(backdrop[np.clip(rows + offset, 0, len(rows) - 1)])
        for j, car in enumerate(start):
            if j not in paired_a:
                paste(frame, car, car.x - 22 * t, car.y + t * dy, 1 - t)
        for j, car in enumerate(end):
            if j not in paired_b:
                paste(frame, car, car.x + 22 * (1 - t), car.y - (1 - t) * dy, t)
        for j, k in pairs:
            car, other = start[j], end[k]
            paste(frame, car if t < 0.5 else other, car.x + (other.x - car.x) * t, car.y + (other.y - car.y) * t)
        frames.append(frame)
    return frames


def encode(sequence: Path) -> None:
    frames = [Image.open(sequence / f"road_{i:02d}.jpg").convert("RGB") for i in range(STEPS)]
    width, height = frames[0].size
    positions = range(0, width, PANEL_WIDTH + PANEL_GAP)
    panels = [[separate(frame.crop((x, 0, x + PANEL_WIDTH, height))) for x in positions] for frame in frames]
    target = OUT / f"{sequence.name}.mp4"
    command = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
        f"{width}x{height}", "-r", "30", "-i", "-", "-an", "-c:v", "libx264",
        "-crf", "21", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        for i, frame in enumerate(frames):
            encoder.stdin.write(frame.tobytes())
            if i + 1 == STEPS:
                for _ in range(FRAMES_PER_STEP - 1):
                    encoder.stdin.write(frame.tobytes())
                continue
            between = [interpolate(a, b) for a, b in zip(panels[i], panels[i + 1])]
            for j in range(FRAMES_PER_STEP - 1):
                composite = frame.copy()
                for x, pictures in zip(positions, between):
                    composite.paste(pictures[j], (x, 0))
                encoder.stdin.write(composite.tobytes())
        encoder.stdin.close()
        if encoder.wait():
            raise subprocess.CalledProcessError(encoder.returncode, command)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for slug in ("ddqniqn", "alphacontrol", "shield"):
        encode(ANIMS / slug)


if __name__ == "__main__":
    main()
