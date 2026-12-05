"""Resolve a real encoder, skipping incompatible Python ffmpeg wrappers on PATH."""
from functools import lru_cache
from pathlib import Path
import re
import shutil
import subprocess


@lru_cache(maxsize=16)
def _check(path, modified, size):
    del modified, size  # cache invalidates when the executable changes
    options = {"stdout": subprocess.PIPE, "stderr": subprocess.STDOUT,
               "timeout": 10, "check": False}
    if hasattr(subprocess, "CREATE_NO_WINDOW"):
        options["creationflags"] = subprocess.CREATE_NO_WINDOW
    try:
        version = subprocess.run([path, "-hide_banner", "-version"], **options)
        if version.returncode or not re.search(rb"\bffmpeg version\b", version.stdout, re.I):
            return False
        encoders = subprocess.run([path, "-hide_banner", "-encoders"], **options)
        return (encoders.returncode == 0 and all(re.search(rb"\s" + name + rb"\s", encoders.stdout)
                                                for name in (b"libx264", b"aac")))
    except (OSError, subprocess.TimeoutExpired):
        return False


def resolve_ffmpeg():
    candidates = [shutil.which("ffmpeg")]
    try:
        import imageio_ffmpeg
        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except (ImportError, OSError, RuntimeError):
        pass
    for candidate in dict.fromkeys(candidates):
        if not candidate:
            continue
        try:
            stat = Path(candidate).stat()
        except OSError:
            continue
        if _check(str(candidate), stat.st_mtime_ns, stat.st_size):
            return str(candidate)
    raise RuntimeError("No usable FFmpeg with libx264 and AAC was found. Install imageio-ffmpeg "
                       "in ComfyUI's own Python, or provide a real FFmpeg executable on PATH.")
