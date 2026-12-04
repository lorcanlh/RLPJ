"""Extract or pad Decision HUD MP4s into 40-frame JPEG animations for Beamer."""
from __future__ import annotations

import json
from pathlib import Path

import imageio.v2 as imageio
from matplotlib import font_manager
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
VIDEOS = RESULTS / "videos"
ANIMS = ROOT / "report" / "figs" / "anim"
TARGET_FRAMES = 40
TARGET_WIDTH = 960
JOBS = {
    "demo_ddqn_iqn": "ddqniqn",
    "demo_alpha_control": "alphacontrol",
    "demo_shield": "shield",
}


def font(size):
    try:
        return ImageFont.truetype(font_manager.findfont("DejaVu Sans"), size)
    except Exception:
        return ImageFont.load_default()


def hold_frame(last):
    image = last.copy().convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    width, height = image.size
    draw.rectangle([0, height - 42, width, height], fill=(12, 24, 38, 210))
    draw.text((12, height - 32), "Episode ended - final decision state held", fill=(255, 255, 255, 255), font=font(18))
    return image


def resize(frame):
    image = Image.fromarray(frame).convert("RGB")
    width, height = image.size
    if width > TARGET_WIDTH:
        new_height = int(height * TARGET_WIDTH / width)
        image = image.resize((TARGET_WIDTH, new_height), Image.Resampling.LANCZOS)
    return image


def main():
    ANIMS.mkdir(parents=True, exist_ok=True)
    output = {}
    for video_name, slug in JOBS.items():
        out_dir = ANIMS / slug
        if out_dir.exists():
            for old in out_dir.glob("frame_*.jpg"):
                old.unlink()
        else:
            out_dir.mkdir(parents=True)
        reader = imageio.get_reader(str(VIDEOS / f"{video_name}.mp4"))
        frames = []
        try:
            while len(frames) < TARGET_FRAMES:
                frames.append(resize(reader.get_next_data()))
        except (StopIteration, IndexError):
            pass
        finally:
            reader.close()
        original = len(frames)
        if not frames:
            raise RuntimeError(f"No frames decoded from {video_name}")
        # 短回合用真实帧循环补齐，避免静止的「回合结束」占位帧
        if len(frames) < TARGET_FRAMES:
            source = frames[:]
            while len(frames) < TARGET_FRAMES:
                frames.append(source[len(frames) % len(source)].copy())
        for index, frame in enumerate(frames):
            frame.save(out_dir / f"frame_{index:02d}.jpg", quality=78, optimize=True)
        output[video_name] = {
            "frame_dir": f"report/figs/anim/{slug}",
            "frame_prefix": f"anim/{slug}/frame_",
            "frame_count": TARGET_FRAMES,
            "decoded_frames": original,
            "held_frames": TARGET_FRAMES - original,
            "fps": 5,
        }
        print(video_name, "decoded", original, "padded", TARGET_FRAMES - original)
    manifest_path = RESULTS / "demo_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["animation_frames"] = output
    manifest["animation_frame_count"] = len(output)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"animations": len(output), "frames_each": TARGET_FRAMES}, ensure_ascii=False))


if __name__ == "__main__":
    main()
