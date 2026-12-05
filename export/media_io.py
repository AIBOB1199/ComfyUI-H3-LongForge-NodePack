from __future__ import annotations
import os
import subprocess
from pathlib import Path
from typing import BinaryIO
import torch
from ..core.timeline import FPS

def _decode_video(video_vae, latent: torch.Tensor, expected_frames: int, scene_index: int) -> torch.Tensor:
    images = video_vae.decode(latent)
    if images.ndim == 5:
        images = images.reshape(-1, images.shape[-3], images.shape[-2], images.shape[-1])
    if images.ndim != 4:
        raise ValueError(f"LongForge Native video VAE returned unexpected shape {tuple(images.shape)}")
    images = images.detach().to(device="cpu").contiguous()
    # Validate in bounded frame blocks. Converting an entire long fp16 image
    # sequence to fp32 just for this check can add gigabytes of CPU staging.
    for start in range(0, int(images.shape[0]), 4):
        if not bool(torch.isfinite(images[start:start+4]).all().item()):
            raise ValueError(f"LongForge Native decoded video contains NaN/Inf at S{scene_index}")
    actual = int(images.shape[0])
    if actual < int(expected_frames):
        raise ValueError(f"LongForge Native S{scene_index} decoded {actual} frames; expected {expected_frames}")
    if actual > int(expected_frames):
        images = images[:int(expected_frames)]
    return images.contiguous()


def _write_rgb24(handle: BinaryIO, images: torch.Tensor, *, expected_hw: tuple[int, int] | None = None) -> tuple[int, int, int]:
    if images.numel() == 0:
        if expected_hw is None:
            raise ValueError("cannot establish video geometry from an empty frame batch")
        return 0, expected_hw[0], expected_hw[1]
    if images.ndim != 4 or int(images.shape[-1]) < 3:
        raise ValueError(f"LongForge Native decoded IMAGE must be [F,H,W,C>=3], got {tuple(images.shape)}")
    height, width = int(images.shape[1]), int(images.shape[2])
    if expected_hw is not None and (height, width) != expected_hw:
        raise ValueError(f"LongForge Native decoded video geometry changed: {(height,width)} != {expected_hw}")
    # Convert in small blocks so uint8 staging never scales with complete scene duration.
    count = int(images.shape[0])
    for start in range(0, count, 16):
        import comfy.model_management
        comfy.model_management.throw_exception_if_processing_interrupted()
        block = images[start:start+16, ..., :3].float().clamp(0.0, 1.0)
        block = torch.floor(block*255.0+0.5).to(torch.uint8).contiguous()
        handle.write(block.numpy().tobytes(order="C"))
    return count, height, width


def _write_rgb48(handle: BinaryIO, images: torch.Tensor, *, expected_hw: tuple[int, int]) -> tuple[int, int, int]:
    if images.ndim != 4 or tuple(images.shape[1:]) != (*expected_hw,3):
        raise ValueError('RTX export received unexpected RGB frame dimensions.')
    from comfy import model_management as mm
    for frame in images:
        mm.throw_exception_if_processing_interrupted()
        pixels = torch.floor(frame.float().clamp(0.0,1.0)*65535.0+0.5).to(torch.int32)
        handle.write(pixels.numpy().astype('<u2',copy=False).tobytes(order='C'))
    return len(images), *expected_hw


def _write_audio_f32(path: Path, waveform: torch.Tensor) -> tuple[int, int, float]:
    value = waveform.detach().to(device="cpu", dtype=torch.float32).contiguous()
    if value.ndim != 3 or int(value.shape[0]) != 1:
        raise ValueError(f"LongForge Native export expects audio batch=1 [1,C,S], got {tuple(value.shape)}")
    if not bool(torch.isfinite(value).all().item()):
        raise ValueError("LongForge Native audio contains NaN/Inf before ffmpeg")
    channels, samples = int(value.shape[1]), int(value.shape[2])
    if channels < 1 or channels > 8:
        raise ValueError(f"LongForge Native unsupported audio channel count: {channels}")
    interleaved = value[0].transpose(0, 1).contiguous()
    with open(path, "wb") as handle:
        handle.write(interleaved.numpy().tobytes(order="C"))
        handle.flush()
        os.fsync(handle.fileno())
    peak = float(value.abs().max().item()) if value.numel() else 0.0
    return channels, samples, peak


def _write_lossless_wav(ffmpeg: str, audio_path: Path, wav_path: Path,
                        sample_rate: int, channels: int, samples: int) -> None:
    """Wrap the exact float32 export input in a lossless diagnostic WAV."""
    expected = int(samples) * int(channels) * 4
    if int(samples) <= 0 or not 1 <= int(channels) <= 8 or int(sample_rate) <= 0:
        raise ValueError('Invalid diagnostic WAV geometry')
    if audio_path.stat().st_size != expected:
        raise ValueError('Diagnostic WAV source does not match the exported audio timeline')
    command = [ffmpeg, '-hide_banner', '-loglevel', 'error', '-nostdin', '-y',
               '-f', 'f32le', '-ar', str(int(sample_rate)), '-ac', str(int(channels)),
               '-i', str(audio_path), '-map', '0:a:0', '-c:a', 'pcm_f32le',
               '-map_metadata', '-1', str(wav_path)]
    duration = samples / sample_rate
    subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                   check=True, timeout=max(180, int(duration * 2) + 90))


def _ffmpeg_command(ffmpeg: str, width: int, height: int, total_frames: int, sample_rate: int, channels: int,
                    audio_path: Path, output_path: Path, preset: str, crf: int, metadata_path=None) -> list[str]:
    command = [
        ffmpeg, "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s:v", f"{width}x{height}", "-r", str(FPS), "-i", "pipe:0",
        "-f", "f32le", "-ar", str(int(sample_rate)), "-ac", str(int(channels)), "-i", str(audio_path),
    ]
    flags = '+faststart'
    if metadata_path is not None:
        command += ['-f', 'ffmetadata', '-i', str(metadata_path), '-map_metadata', '2']
        flags += '+use_metadata_tags'
    else:
        command += ['-map_metadata', '-1']
    command += [
        "-map", "0:v:0", "-map", "1:a:0",
        "-c:v", "libx264", "-preset", str(preset), "-crf", str(int(crf)), "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        # The RGB24 pipe already contains exactly total_frames and export_chain
        # checks the emitted count. -frames:v terminates the *whole* mux when
        # the last video frame is encoded, dropping up to one trailing AAC
        # packet (~32 ms at 32 kHz), as seen in a four-scene export. Limit by
        # the common timeline duration instead and let pipe EOF close video.
        "-t", f"{int(total_frames) / FPS:.9f}", "-movflags", flags, str(output_path),
    ]
    return command
