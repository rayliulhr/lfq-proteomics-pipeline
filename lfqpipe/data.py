"""Fetching the public example: MaxQuant output for the PXD001819 yeast / UPS1 spike-in."""

from __future__ import annotations

import gzip
import hashlib
import shutil
import tarfile
import urllib.request
from pathlib import Path

# MaxQuant 1.6.10 proteinGroups.txt for PRIDE PXD001819 (Ramus et al. 2016, J Proteomics 132:51-62),
# distributed as example data inside the CRAN package wrProteo (GPL-3, Wolski). It is downloaded,
# not copied into this repository.
FILE_IN_PACKAGE = "wrProteo/inst/extdata/proteinGroups.txt.gz"
GZ_SHA256 = "33c0bcd1ceaf3819d472cda4c2c34ba18dbade5a8ff2b7d5eb24b5cc5ed2a359"
URLS = [
    "https://raw.githubusercontent.com/cran/wrProteo/2.2.0/inst/extdata/proteinGroups.txt.gz",
    "https://cran.r-project.org/src/contrib/Archive/wrProteo/wrProteo_2.2.0.tar.gz",
    "https://cran.r-project.org/src/contrib/wrProteo_2.2.0.tar.gz",
]


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch_example(dest="data/PXD001819_proteinGroups.txt.gz") -> Path:
    """Download the example file to `dest` (verified by SHA-256) and return its path."""
    dest = Path(dest)
    if dest.exists() and _sha256(dest) == GZ_SHA256:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    errors = []
    for url in URLS:
        tmp = dest.with_suffix(".download")
        try:
            urllib.request.urlretrieve(url, tmp)
            if url.endswith(".tar.gz"):
                with tarfile.open(tmp) as tar:
                    member = tar.extractfile(FILE_IN_PACKAGE)
                    with open(dest, "wb") as out:
                        shutil.copyfileobj(member, out)
                tmp.unlink()
            else:
                tmp.replace(dest)
            if _sha256(dest) == GZ_SHA256:
                return dest
            errors.append(f"{url}: checksum mismatch")
        except Exception as exc:  # network or archive problems: try the next mirror
            errors.append(f"{url}: {exc}")
        finally:
            if tmp.exists():
                tmp.unlink()
    dest.unlink(missing_ok=True)
    raise RuntimeError("could not fetch the example file:\n" + "\n".join(errors))
