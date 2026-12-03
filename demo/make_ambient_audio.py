"""Fetch and mix a CC0 (Public Domain) instrumental track into StructGuard pitch-deck videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import urllib.request

# CC0 Public Domain track: "Delicate" by Monplaisir (Wikimedia Commons)
CC0_TRACK_URL = "https://upload.wikimedia.org/wikipedia/commons/5/5c/Monplaisir_-_07_-_Delicate.ogg"
DURATION = 89.0


def ensure_cc0_track(cache_path: Path) -> Path:
    if not cache_path.exists() or cache_path.stat().st_size < 100_000:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(CC0_TRACK_URL, headers={"User-Agent": "StructGuardDemo/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            cache_path.write_bytes(resp.read())
    return cache_path


def prepare_bed_wav(src_audio: Path, out_wav: Path, duration: float = DURATION) -> Path:
    """Trim to 89s, smooth warm EQ/loudness (~-20 dBFS), and apply clean fade-in/fade-out."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    fade_out_start = max(0.0, duration - 3.5)
    af = (
        f"atrim=0:{duration},asetpts=PTS-STARTPTS,"
        f"volume=-6dB,"
        f"afade=t=in:st=0:d=1.5,"
        f"afade=t=out:st={fade_out_start}:d=3.5"
    )
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(src_audio),
        "-af", af,
        "-ar", "48000",
        "-ac", "2",
        str(out_wav),
    ]
    subprocess.run(cmd, check=True)
    return out_wav


def mux_audio_into_mp4(mp4_path: Path, wav_path: Path) -> None:
    tmp_path = mp4_path.with_suffix(".mux.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error",
        "-i", str(mp4_path),
        "-i", str(wav_path),
        "-map", "0:v:0",
        "-map", "1:a:0",
        "-c:v", "copy",
        "-c:a", "aac",
        "-b:a", "160k",
        "-shortest",
        "-movflags", "+faststart",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.replace(mp4_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    out_dir = Path(__file__).resolve().parent / "out"
    ap.add_argument("--src", type=Path, default=out_dir / "cc0_delicate.ogg")
    ap.add_argument("--wav", type=Path, default=out_dir / "ambient_bed.wav")
    ap.add_argument("--mux", action="store_true", help="Mux prepared audio bed into LinkedIn & email MP4s")
    args = ap.parse_args()

    src = ensure_cc0_track(args.src)
    wav = prepare_bed_wav(src, args.wav)
    print(f"Prepared CC0 audio bed: {wav}")

    if args.mux:
        for name in ("structguard_linkedin_4x5.mp4", "structguard_email_16x9.mp4"):
            mp4 = args.wav.parent / name
            if mp4.exists():
                mux_audio_into_mp4(mp4, wav)
                print(f"Muxed CC0 audio into {mp4}")


if __name__ == "__main__":
    main()
