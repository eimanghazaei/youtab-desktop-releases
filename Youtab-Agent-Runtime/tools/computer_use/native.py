"""Pinned Windows x64 Computer Use files for the CLI and Electron."""
from __future__ import annotations

import ctypes
import functools
import hashlib
import os
from pathlib import Path
import sys

_PINS = {
    "LICENSE": "d0a32419a44fa38d5023d1431dfcbedd1457eb5e7b2e6c7c87ca064facb41b41",
    "THIRD_PARTY_NOTICES.md": "bd142f2ece9af16b8218377c48ff9119642a202301df1ac71126771e9ae8721a",
    "cua-driver.exe": "9b7e46e59312ef9a23b1f359707efaf5609a878d89313880aadaee9633870d02",
    "cua-driver-uia.exe": "39bd3af4387d5f5f1ba02b3f6a472a6992f76260d813e05894739e2c43a00012",
    "capture.dll": "87db3c4a695698c2b0779bd7bc15b88112a33a7ba46f634a19a8e9f436480dba",
}


def _directory() -> Path:
    return Path(os.environ.get("YOUTAB_AGENT_CUA_RESOURCES") or
                Path(__file__).resolve().parents[2] / "native" / "cua-driver")


@functools.lru_cache(maxsize=8)
def _matches(path: Path, fingerprint: tuple) -> bool:
    # A replacement invalidates the cache key. Never load a self-reported digest.
    return hashlib.sha256(path.read_bytes()).hexdigest() == _PINS[path.name]


def _verified(path: Path) -> bool:
    try:
        if not path.is_absolute() or path.resolve(strict=True) != path or not path.is_file():
            return False
        stat = path.stat()
        return _matches(path, (stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns))
    except OSError:
        return False


def bundled_driver() -> str | None:
    if sys.platform != "win32" or ctypes.sizeof(ctypes.c_void_p) != 8:
        return None
    directory = _directory()
    driver = directory / "cua-driver.exe"
    if not directory.exists() and not os.getenv("YOUTAB_AGENT_CUA_RESOURCES"):
        return None
    if not _verified(driver) or not _verified(directory / "cua-driver-uia.exe"):
        raise RuntimeError("Computer Use driver integrity check failed. Repair the Desktop installation.")
    return str(driver)


@functools.lru_cache(maxsize=1)
def _capture_decoder():
    if sys.platform != "win32":
        return None
    path = _directory() / "capture.dll"
    if not _verified(path):
        return None
    try:
        # Only resolve system dependencies, never search the current directory.
        fn = ctypes.CDLL(str(path), winmode=0x800).youtab_capture_dimensions_v1
        fn.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
        fn.restype = ctypes.c_uint64
        return fn
    except (OSError, AttributeError):
        return None


def image_dimensions(data: str) -> tuple[int, int] | None:
    decoder = _capture_decoder()
    if decoder and data.isascii():
        packed = decoder(data.encode("ascii"), len(data))
        if packed:
            return packed >> 32, packed & 0xffffffff
    return None
