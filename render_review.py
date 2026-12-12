"""Render exported post-step poses without running physics a second time. CPU llvmpipe."""

import argparse
from functools import lru_cache
from pathlib import Path
import json
import subprocess
import time

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont

CLIPS = {
    "original": ("原始步行", 127, 2.45),
    "test_02": ("侧移与俯身", 106, 2.95),
    "holdout_01": ("快速换向", 49, 3.35),
    "holdout_05": ("斜向步行", 123, 2.68),
    "dev_00": ("后退步行", 126, 2.82),
}
STEPS = (600, 700, 1300, 1600)
COLORS = ("#71dfca", "#91bdff", "#c2adff", "#ffbc70", "#e69bb8")
BG = "#0e1926"
PANEL = "#1a293b"
WHITE = "#f0f4fc"
MUTED = "#aabed3"
DANGER = "#ff887f"
W, H = 360, 520
FONTDIR = Path("/usr/share/fonts/opentype/noto")


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        str(FONTDIR / ("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc")), size, index=2
    )


def label(d, x, y, text, size, color=WHITE, bold=False, right=False):
    d.text((x, y), str(text), fill=color, font=font(size, bold), anchor="rm" if right else "lm")


def configure(root):
    xml = root / "data/g1_walk_pilot/unitree_ros/robots/g1_description/g1_29dof.xml"
    m = mj.MjModel.from_xml_path(str(xml))
    m.vis.quality.offsamples = 0
    m.vis.quality.shadowsize = 1024
    m.vis.global_.offwidth = W
    m.vis.global_.offheight = H
    m.vis.global_.fovy = 42
    m.mat_reflectance[:] = 0
    m.vis.headlight.ambient[:] = [0.43, 0.44, 0.48]
    m.vis.headlight.diffuse[:] = [0.50, 0.49, 0.46]
    m.vis.headlight.specular[:] = [0.35, 0.33, 0.32]
    for i in range(m.ntex):
        if m.tex_nchannel[i] != 3:
            continue
        size = int(m.tex_height[i] * m.tex_width[i] * 3)
        adr = int(m.tex_adr[i])
        rgb = m.tex_data[adr : adr + size].reshape(-1, 3)
        if m.tex_type[i] == int(mj.mjtTexture.mjTEXTURE_SKYBOX):
            rgb[:] = [205, 219, 232]
        elif m.tex_type[i] == int(mj.mjtTexture.mjTEXTURE_2D):
            gray = rgb[:, 0].copy()
            rgb[:] = [189, 204, 217]
            rgb[gray > 39] = [201, 215, 227]
            rgb[gray > 105] = [151, 171, 187]
    return m


def prepare(folder, name):
    records = []
    for i in STEPS:
        with np.load(folder / f"{name}_{i}.npz") as f:
            records.append(
                {k: f[k] for k in ("qpos", "ref_q", "forces", "dz_cm", "xy_cm", "idx", "tilt", "ref_xyz")}
            )
    ref = records[0]["ref_q"]
    path = [np.vstack([ref[0], ref[1:], ref[-1]])] + [np.vstack([ref[0], f["qpos"]]) for f in records]
    coords = np.concatenate([x[:, :2] for x in path])
    center = (coords.min(0) + coords.max(0)) / 2
    scale = min(302 / max(np.ptp(coords[:, 0]), 0.6), 136 / max(np.ptp(coords[:, 1]), 0.6))
    maps = [np.rint((p[:, :2] - center) * [scale, -scale] + [W / 2, 90]).astype(int) for p in path]
    # Shared low-pass camera centre. All active panes use identical camera transforms.
    centers = []
    for j in range(202):
        xy = np.stack([q[j, :2] for q in path if j < len(q)])
        centers.append((xy.max(0) + xy.min(0)) / 2)
    centers = np.array(centers)
    centers = np.array([centers[max(0, j - 5) : j + 6].mean(0) for j in range(len(centers))])
    return records, path, maps, centers, scale


def panel(d, x, j, k, coords, scale, record, done, limit, final):
    color = COLORS[k]
    d.rounded_rectangle((x, 122, x + W - 1, 1002), 12, PANEL)
    d.rounded_rectangle((x + 16, 144, x + 25, 172), 3, color)
    label(d, x + 40, 156, "参考动作" if not k else f"{STEPS[k - 1]} 轮", 29, WHITE, True)
    if done:
        tag = f"终止 · {limit} 步"
    elif not k:
        tag = "G1  /  29 DOF"
    elif final:
        tag = "达标" if record["pass"] else "走完 · 未达标"
    else:
        tag = "已选模型" if k == 3 else "策略"
    label(d, x + W - 15, 158, tag, 20, DANGER if done else color, right=True)
    q = min(j, limit)
    if k == 0:
        label(d, x + 15, 739, "平面偏差", 20, MUTED)
        label(d, x + W - 16, 739, "骨盆 XY", 23, WHITE, True, True)
        label(d, x + 15, 777, "高度偏差", 20, MUTED)
        label(d, x + W - 16, 777, "躯干 Z", 23, WHITE, True, True)
    else:
        h = record["dz_cm"][q - 1] if q else 0
        e = record["xy_cm"][q - 1] if q else 0
        label(d, x + 15, 739, "平面偏差", 20, MUTED)
        label(d, x + W - 16, 739, f"{e:.1f} cm", 24, color, True, True)
        label(d, x + 15, 777, "高度偏差", 20, MUTED)
        label(d, x + W - 16, 777, f"{h:+.1f} cm", 24, DANGER if abs(h) > 25 else WHITE, True, True)
    corner = [x, 805]
    d.rounded_rectangle((x + 9, 805, x + W - 10, 989), 8, fill=BG)

    def line(i, upto=None):
        return [tuple(t) for t in (coords[i][:upto] + corner).tolist()]

    d.line(line(0), fill="#54697c", width=3, joint="curve")
    d.line(line(0, q + 1), fill=COLORS[0], width=3, joint="curve")
    if k and q:
        d.line(line(k, q + 1), fill=color, width=4, joint="curve")
    a, b = coords[0][q] + corner
    u, v = coords[k][q] + corner
    d.ellipse((a - 7, b - 7, a + 7, b + 7), outline=COLORS[0], width=2)
    d.ellipse((u - 5, v - 5, u + 5, v + 5), fill=DANGER if done else color)
    if not k:
        d.line((x + 21, 971, x + 21 + scale * 0.5, 971), fill=WHITE, width=2)
        label(d, x + 21, 951, "0.5 m", 15, WHITE)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    p.add_argument("scenes", nargs="+", choices=CLIPS)
    p.add_argument("--preview", action="store_true")
    p.add_argument("--stride", type=int, choices=[1, 2], default=1)
    args = p.parse_args()
    work = args.work
    source = work / "frames"
    out = work / "replay"
    out.mkdir(exist_ok=True)
    meta = json.loads((source / "diagnostics.json").read_text())["policies"]
    m = configure(args.root)
    print("model triangles", m.nmesh, m.nmeshface, flush=True)
    d = mj.MjData(m)
    cam = mj.MjvCamera()
    mj.mjv_defaultCamera(cam)
    cam.elevation = -13.5
    opt = mj.MjvOption()
    opt.geomgroup[:] = 0
    opt.geomgroup[0:2] = 1
    with mj.Renderer(m, height=H, width=W) as view:
        for name in args.scenes:
            start = time.monotonic()
            title, cam.azimuth, cam.distance = CLIPS[name]
            records, path, coords, centers, scale = prepare(source, name)
            for k, record in enumerate(records):
                record["pass"] = meta[str(STEPS[k])]["results"][name]["pass"]
            proc = None
            if not args.preview:
                cmd = [
                    "ffmpeg",
                    "-loglevel",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1920x1080",
                    "-framerate",
                    "25",
                    "-i",
                    "pipe:0",
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-crf",
                    "17",
                    "-threads",
                    "2",
                    "-preset",
                    "veryfast",
                    "-movflags",
                    "+faststart",
                    str(out / (name + ".mp4")),
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            frames = [0, 94, 160, 201] if args.preview else [*range(0, 201, args.stride), 201]
            cache = {}
            for j in frames:
                img = Image.new("RGB", (1920, 1080), BG)
                draw = ImageDraw.Draw(img)
                label(
                    draw,
                    34,
                    38,
                    "G1    /    29 DOF     •     MUJOCO    /    " + name.upper(),
                    20,
                    COLORS[0],
                    True,
                )
                label(draw, 33, 83, title + "   ·   同一起点步行对照", 36, WHITE, True)
                label(draw, 1090, 78, "0.5× 慢放" if args.stride == 1 else "1× 回放", 23, MUTED)
                label(draw, 1310, 78, f"步数    {j:03d}  /  201", 24, WHITE, True)
                label(draw, 1887, 78, f"{j / 50:.2f}  /  4.02 s", 30, COLORS[0], True, True)
                for k, poses in enumerate(path):
                    x = 32 + k * 374
                    end = len(poses) - 1
                    q = min(j, end)
                    stopped = j >= end and end < 201
                    panel(draw, x, j, k, coords, scale, records[k - 1] if k else None, stopped, end, j == 201)
                    if k not in cache or q != cache[k][0]:
                        cam.lookat[:] = np.r_[centers[q], 0.64]
                        d.qpos[:] = poses[q]
                        d.qvel[:] = 0
                        mj.mj_forward(m, d)
                        view.update_scene(d, camera=cam, scene_option=opt)
                        view.scene.flags[mj.mjtRndFlag.mjRND_REFLECTION] = 0
                        frame = Image.fromarray(view.render())
                        cache[k] = (q, frame)
                    img.paste(cache[k][1], (x, 191))
                    if stopped:
                        draw.rectangle((x, 191, x + W - 1, 710), outline=DANGER, width=4)
                        draw.rounded_rectangle((x + 12, 202, x + 184, 242), 6, fill="#762f35")
                        label(draw, x + 24, 221, "已停在终止帧", 21, WHITE, True)
                label(draw, 32, 1039, "俯视轨迹", 21, WHITE, True)
                label(draw, 157, 1039, "青色为参考，其他颜色为各策略。提前终止时保留最后一帧。", 21, MUTED)
                label(draw, 1886, 1039, "固定起点    /    无扰动    /    50 Hz", 21, MUTED, right=True)
                draw.rectangle((0, 1073, int(1919 * j / 201), 1079), fill=COLORS[0])
                if args.preview or j in (94, 160, 201):
                    img.save(out / f"{name}_{j:03d}.jpg", quality=93)
                if proc:
                    block = img.tobytes()
                    proc.stdin.write(block)
                    if j == 201:
                        for _ in range(19):
                            proc.stdin.write(block)
                if j % 40 == 0:
                    print(name, j, round(time.monotonic() - start, 1), "s", flush=True)
            if proc:
                proc.stdin.close()
                assert proc.wait() == 0
            print("finished", name, round(time.monotonic() - start, 2), flush=True)


if __name__ == "__main__":
    main()
