"""Synthesize a clean, royalty-free 89s dark-ambient synth bed for StructGuard pitch-deck videos."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, sosfilt

SR = 48000
DURATION = 89.0


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _soft_saw(phase: np.ndarray) -> np.ndarray:
    """Band-limited-friendly warm hybrid triangle/saw wave."""
    tri = 2.0 * np.abs(2.0 * (phase / (2.0 * np.pi) - np.floor(phase / (2.0 * np.pi) + 0.5))) - 1.0
    sin = np.sin(phase)
    return 0.65 * tri + 0.35 * sin


def generate_ambient_bed(out_wav: Path, duration: float = DURATION, sr: int = SR) -> Path:
    n = int(round(duration * sr))
    t = np.arange(n, dtype=np.float64) / sr

    # 90 BPM (beat = 2/3 s); 4-chord progression cycling every 16s (4s per chord):
    # Dm9 -> Bbmaj7 -> C6/9 -> Am7
    chords = [
        [50, 57, 64, 65, 69],  # D3, A3, E4, F4, A4
        [46, 53, 60, 62, 69],  # Bb2, F3, C4, D4, A4
        [48, 55, 62, 64, 67],  # C3, G3, D4, E4, G4
        [45, 52, 59, 60, 67],  # A2, E3, B3, C4, G4
    ]
    roots = [38, 34, 36, 33]  # D2, Bb1, C2, A1

    chord_len_s = 4.0
    pad_l = np.zeros(n, dtype=np.float64)
    pad_r = np.zeros(n, dtype=np.float64)
    sub = np.zeros(n, dtype=np.float64)

    # Smooth crossfaded chord pads with slight stereo detune
    total_chords = int(np.ceil(duration / chord_len_s)) + 1
    xfade = 0.65
    for idx in range(total_chords):
        c_start = idx * chord_len_s
        s0 = max(0, int((c_start - xfade) * sr))
        s1 = min(n, int((c_start + chord_len_s + xfade) * sr))
        if s0 >= n or s1 <= s0:
            continue

        seg_t = t[s0:s1]
        env = np.ones_like(seg_t)
        # Smooth raised-cosine fade-in & fade-out for seamless harmonic transitions
        in_mask = seg_t < (c_start + xfade)
        if np.any(in_mask):
            p = np.clip((seg_t[in_mask] - (c_start - xfade)) / (2.0 * xfade), 0.0, 1.0)
            env[in_mask] = 0.5 * (1.0 - np.cos(np.pi * p))
        out_mask = seg_t > (c_start + chord_len_s - xfade)
        if np.any(out_mask):
            p = np.clip((seg_t[out_mask] - (c_start + chord_len_s - xfade)) / (2.0 * xfade), 0.0, 1.0)
            env[out_mask] *= 0.5 * (1.0 + np.cos(np.pi * p))

        notes = chords[idx % len(chords)]
        chord_l = np.zeros_like(seg_t)
        chord_r = np.zeros_like(seg_t)
        for ni, midi in enumerate(notes):
            f0 = _midi_to_hz(midi)
            detune = 1.0 + (0.0018 if ni % 2 == 0 else -0.0018)
            chord_l += _soft_saw(2.0 * np.pi * f0 * seg_t + ni * 0.7)
            chord_r += _soft_saw(2.0 * np.pi * (f0 * detune) * seg_t + ni * 1.1)

        chord_l /= len(notes)
        chord_r /= len(notes)
        pad_l[s0:s1] += env * chord_l
        pad_r[s0:s1] += env * chord_r

        f_sub = _midi_to_hz(roots[idx % len(roots)])
        sub[s0:s1] += env * np.sin(2.0 * np.pi * f_sub * seg_t)

    # Low-pass filter pads heavily for warm, non-fatiguing tech-demo tone
    sos_pad = butter(4, 720.0, btype="low", fs=sr, output="sos")
    pad_l = sosfilt(sos_pad, pad_l)
    pad_r = sosfilt(sos_pad, pad_r)

    # Gentle LFO breathing across the 89s arc
    lfo = 0.78 + 0.22 * np.sin(2.0 * np.pi * (t / 16.0) - np.pi / 2)
    pad_l *= lfo
    pad_r *= lfo

    # Subtle rhythmic tech pulse (muted low-mid pluck every 0.5s = 120 BPM half-beat feel)
    step = 0.5
    arp_notes = [69, 64, 62, 60]  # A4, E4, D4, C4 gentle upper shimmer
    pulse_l = np.zeros(n, dtype=np.float64)
    pulse_r = np.zeros(n, dtype=np.float64)
    num_steps = int(duration / step)
    for k in range(num_steps):
        ts = k * step
        # Bring in the gentle pulse cleanly after the 5.5s Hook
        if ts < 5.5 or ts > duration - 4.0:
            continue
        i0 = int(ts * sr)
        i1 = min(n, i0 + int(0.42 * sr))
        lt = t[i0:i1] - ts
        amp = np.exp(-lt / 0.11) * (1.0 - np.exp(-lt / 0.008))
        # Accent slightly on downbeats
        vel = 1.0 if (k % 4 == 0) else 0.55
        f_p = _midi_to_hz(arp_notes[k % len(arp_notes)])
        tone = np.sin(2.0 * np.pi * f_p * lt)
        pan_l = 0.62 if (k % 2 == 0) else 0.38
        pan_r = 1.0 - pan_l
        pulse_l[i0:i1] += vel * amp * tone * pan_l
        pulse_r[i0:i1] += vel * amp * tone * pan_r

    sos_pulse = butter(2, 1100.0, btype="low", fs=sr, output="sos")
    pulse_l = sosfilt(sos_pulse, pulse_l)
    pulse_r = sosfilt(sos_pulse, pulse_r)

    # Mix layers cleanly with generous headroom
    mix_l = 0.52 * pad_l + 0.22 * sub + 0.16 * pulse_l
    mix_r = 0.52 * pad_r + 0.22 * sub + 0.16 * pulse_r

    # Master fade-in (1.5s) and fade-out (3.0s)
    fade_in_n = int(1.5 * sr)
    fade_out_n = int(3.0 * sr)
    master_env = np.ones(n, dtype=np.float64)
    master_env[:fade_in_n] = np.sin(np.linspace(0, np.pi / 2, fade_in_n)) ** 2
    master_env[-fade_out_n:] = np.cos(np.linspace(0, np.pi / 2, fade_out_n)) ** 2

    stereo = np.stack([mix_l * master_env, mix_r * master_env], axis=-1)

    # Normalize to polite background level (~-22 dBFS RMS / ~-14 dBFS peak)
    rms = np.sqrt(np.mean(stereo ** 2)) + 1e-12
    target_rms = 10.0 ** (-22.0 / 20.0)
    stereo = stereo * (target_rms / rms)
    peak = np.max(np.abs(stereo))
    if peak > 0.35:
        stereo = stereo * (0.35 / peak)

    out_wav.parent.mkdir(parents=True, exist_ok=True)
    pcm16 = np.clip(stereo * 32767.0, -32768, 32767).astype(np.int16)
    wavfile.write(str(out_wav), sr, pcm16)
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
        "-b:a", "128k",
        "-shortest",
        "-movflags", "+faststart",
        str(tmp_path),
    ]
    subprocess.run(cmd, check=True)
    tmp_path.replace(mp4_path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav", type=Path, default=Path(__file__).resolve().parent / "out" / "ambient_bed.wav")
    ap.add_argument("--mux", action="store_true", help="Mux generated bed into LinkedIn and email MP4s")
    args = ap.parse_args()

    wav = generate_ambient_bed(args.wav)
    print(f"Generated ambient bed: {wav}")

    if args.mux:
        out_dir = wav.parent
        for name in ("structguard_linkedin_4x5.mp4", "structguard_email_16x9.mp4"):
            mp4 = out_dir / name
            if mp4.exists():
                mux_audio_into_mp4(mp4, wav)
                print(f"Muxed ambient bed into {mp4}")


if __name__ == "__main__":
    main()
