#!/usr/bin/env python3
"""frames + beat audio -> video/out/wsp_tiny_walkthrough.mp4 (1080p30), .srt captions."""
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)
F = json.loads((HERE / "frames.json").read_text())
T = json.loads((HERE / "beats_timing.json").read_text())
beats = {b["id"]: b["text"] for b in json.loads((HERE / "beats.json").read_text())}
BGM = Path.home() / "git/discriminant-analysis-video/public/audio/bgm_full.mp3"

ts = F["frame_ts"]
zero = ts[0]                         # video time 0 = first captured frame
shift = F["t0_epoch"] - zero         # beat times are relative to t0
total = ts[-1] - zero + 0.5

# 1) video: variable-rate frames -> constant 30 fps
lines = []
for i, t in enumerate(ts):
    d = (ts[i + 1] - t) if i + 1 < len(ts) else 0.5
    lines.append(f"file 'frames/{i:05d}.jpg'\nduration {max(d, 0.001):.4f}")
lines.append(f"file 'frames/{len(ts) - 1:05d}.jpg'")
(HERE / "frames.txt").write_text("\n".join(lines) + "\n")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(HERE / "frames.txt"), "-vf", "fps=30,format=yuv420p",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-tune", "stillimage", str(OUT / "video_only.mp4")], check=True, cwd=HERE)

# 2) audio: each beat at its recorded start, music ducked under the voice
cmd = ["ffmpeg", "-y", "-loglevel", "error", "-stream_loop", "-1", "-i", str(BGM)]
parts, labels = [], []
for k, b in enumerate(T, 1):
    cmd += ["-i", str(HERE / "audio" / f"{b['id']}.wav")]
    ms = round((b["start"] + shift) * 1000)
    parts.append(f"[{k}:a]aformat=sample_rates=48000:channel_layouts=stereo,adelay={ms}:all=1[v{k}]")
    labels.append(f"[v{k}]")
parts.append(f"{''.join(labels)}amix=inputs={len(labels)}:normalize=0:dropout_transition=0,apad=whole_dur={total:.2f},asplit=2[voice][key]")
parts.append(f"[0:a]atrim=0:{total:.2f},aformat=sample_rates=48000:channel_layouts=stereo,volume=0.22,afade=t=in:st=0:d=1.5,afade=t=out:st={total - 3:.2f}:d=3[bg]")
parts.append("[bg][key]sidechaincompress=threshold=0.015:ratio=4:attack=250:release=1200[duck]")
parts.append(f"[voice][duck]amix=inputs=2:normalize=0:dropout_transition=0,atrim=0:{total:.2f},loudnorm=I=-16:TP=-1.5:LRA=11[out]")
cmd += ["-filter_complex", ";".join(parts), "-map", "[out]", "-c:a", "aac", "-b:a", "192k", str(OUT / "audio.m4a")]
subprocess.run(cmd, check=True)

# 3) mux
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(OUT / "video_only.mp4"), "-i", str(OUT / "audio.m4a"), "-c", "copy", "-shortest",
                "-movflags", "+faststart", str(OUT / "wsp_tiny_walkthrough.mp4")], check=True)

# 4) captions: sentences spread over each beat's audio by length
def stamp(s):
    ms = int(round(s * 1000)); h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); sec, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{sec:02d},{ms:03d}"
cues = []
for b in T:
    text = beats[b["id"]].replace("G P T six point two Astra", "GPT-6.2-Astra").replace("MIT's", "MIT's")
    sents = [s for s in re.split(r"(?<=[.?!:])\s+", text) if s]
    chunks = []
    for s in sents:  # split long sentences at commas
        while len(s) > 84 and "," in s[20:84]:
            cut = s.rfind(",", 20, 84) + 1
            chunks.append(s[:cut]); s = s[cut:].strip()
        chunks.append(s)
    L = sum(len(c) for c in chunks); t = b["start"] + shift
    for c in chunks:
        d = b["audio"] * len(c) / L
        cues.append((t, t + d - 0.05, c)); t += d
(OUT / "wsp_tiny_walkthrough.srt").write_text("\n".join(f"{i}\n{stamp(a)} --> {stamp(z)}\n{c}\n" for i, (a, z, c) in enumerate(cues, 1)))
print("done", round(total, 1), "s")
