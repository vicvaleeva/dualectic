"""The phosphorus data of the fits, fetched into ~/.cache/dualectic/ and checked by sha256.

- GAP-20 fitting data: V. L. Deringer, M. A. Caro, G. Csanyi, Nat. Commun. 11, 5461 (2020),
  doi:10.5281/zenodo.4003703, CC-BY-4.0. PBE+MBD; stress = -virial / volume.
- Test data: https://github.com/libAtoms/testing-framework, tests/P (no licence stated: cited,
  not redistributed).
"""

import hashlib
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from dualectic.train import data
from dualectic.train.core import Frame

CACHE = Path.home() / ".cache" / "dualectic"
_TESTS = "https://raw.githubusercontent.com/libAtoms/testing-framework/public/tests/P/"


@dataclass(frozen=True)
class Source:
    """A data file: its URL, sha256, file name in CACHE and size limit in bytes."""

    url: str
    sha256: str
    name: str
    max_bytes: int = 200 << 20


def _test(path: str, sha256: str) -> Source:
    return Source(_TESTS + path, sha256, "phosphorus-tests/" + path.replace("/", "_"), 20 << 20)


SOURCES = {
    "phosphorus": Source(
        "https://zenodo.org/api/records/4003703/files/P_GAP_20_fitting_data.xyz/content",
        "ab30590180688bfceb9be8fd7231d469a8cc1eb71b570eeb1b2084b924083590",
        "P_GAP_20_fitting_data.xyz",
    ),
    "phosphorus-test": _test(
        "EFV_test/P_test_set.xyz",
        "8dc3647d89e222e6e7b93f58429fb57274afe8b2d4fc071a114e9b945b3515dd",
    ),
    "P2-dimer-C2v": _test(
        "P4_scans/P2_dimer_scan_C2v_mbd.xyz",
        "b6bcdb6c856ec5d961c154aafee47a76f084c4c49bab50832b4c5bd0955248e4",
    ),
    "P4-dimer-C3v": _test(
        "P4_scans/P4_dimer_scan_C3v_mbd.xyz",
        "ddcca6da61ff2cd67d4189bc1bfb3f0db536861b15f3530d8a63e3cf19c9292d",
    ),
    "P4-dimer-D3h": _test(
        "P4_scans/P4_dimer_scan_D3h_mbd.xyz",
        "4cd0fa3b21d7a2df908579a4a9ceaaa2a55b6ec402744ece5397477620237ebd",
    ),
    "black-exfoliation": _test(
        "black_exfoliation/exfoliation_mbd_reference.xyz",
        "fbec8de1e47e626de1200f7606dcccf0771b6f256c8c3fae4f5e4e5027f7be57",
    ),
    "Hittorf-exfoliation-ActaB1969": _test(
        "Hittorf_exfoliation/Hittorf_scan_ActaB1969_mbd.xyz",
        "cefc4d87f737f8d422bcfbd27ebeb73c5dd3dee78ae118417232c4f12ca20b56",
    ),
    "Hittorf-exfoliation-Angew2020": _test(
        "Hittorf_exfoliation/Hittorf_scan_Angew2020_mbd.xyz",
        "e21f98445d9a823d28efe05ac2c765764e8b592d63d6aafe6b5cfe6e638fdbab",
    ),
    "P2-dimer": _test(
        "dimer/dimer_mbd_reference.xyz",
        "7ab2d231f826ed2bdca1c80a3b7d860df53712a1fcac017346ce6d9ac641a6f6",
    ),
}
SCANS = [k for k in SOURCES if k not in ("phosphorus", "phosphorus-test")]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, cache: Path = CACHE) -> Path:
    """Path of SOURCES[name] in cache, downloaded if missing; RuntimeError on a sha256 mismatch
    or a failed download."""
    source = SOURCES[name]
    path = cache / source.name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        request = urllib.request.Request(source.url, headers={"User-Agent": "python-urllib"})
        try:
            with urllib.request.urlopen(request, timeout=120) as response, open(part, "wb") as out:
                while chunk := response.read(1 << 20):
                    if out.tell() + len(chunk) > source.max_bytes:
                        raise RuntimeError(f"{source.url} is larger than {source.max_bytes} bytes")
                    out.write(chunk)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            part.unlink(missing_ok=True)
            raise RuntimeError(
                f"{path} is missing and {source.url} could not be read ({error}); "
                "fetch it where there is network (python -m scripts.train.fit phosphorus "
                "--fetch-only) into the same cache"
            ) from None
        part.rename(path)
    if (digest := _sha256(path)) != source.sha256:
        raise RuntimeError(f"{path} has sha256 {digest}, expected {source.sha256}")
    return path


def read_xyz(
    path: Path | str,
    symbols: Sequence[str],
    default_group: str = "none",
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
) -> list[Frame]:
    """Frames of an extended-XYZ file of periodic cells: energy, forces, stress from the virial,
    group from config_type. ValueError for a structure that is not a periodic cell."""
    frames = data.read(
        path,
        symbols,
        "extxyz",
        stress_key=None,
        default_group=default_group,
        dtype=dtype,
        device=device,
    )
    if any(f.cell is None for f in frames):
        raise ValueError(f"{path}: a structure without a periodic cell")
    return frames
