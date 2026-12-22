"""Repository-local temporary directory helpers to avoid writing to a full system /tmp."""

from __future__ import annotations

import os
import tempfile
from typing import Optional

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PROJECT_TMP_DIR = os.path.join(PROJECT_ROOT, "tmp")


def get_project_temp_dir(subdir: Optional[str] = None) -> str:
    """Return a gitignored temporary directory inside the repository.

    Respects ``HUMANEGO_TMP_DIR`` when explicitly provided; otherwise defaults to
    ``<repo>/tmp`` (already ignored by ``.gitignore``).
    """
    override = os.environ.get("HUMANEGO_TMP_DIR")
    base = os.path.realpath(override) if override else PROJECT_TMP_DIR
    path = os.path.join(base, subdir) if subdir else base
    os.makedirs(path, exist_ok=True)
    return path


def configure_project_temp_dir(
    subdir: Optional[str] = None,
    *,
    force: bool = True,
    set_mpl_config_dir: bool = True,
) -> str:
    """Redirect Python ``tempfile`` and subprocess temp env vars into the repo temp dir.

    Setting ``TMPDIR``, ``TEMP``, ``TMP`` and ``tempfile.tempdir`` guarantees that both
    the current Python process and spawned subprocesses (workers, ``ffmpeg``, etc.)
    never fall back to system ``/tmp``.
    """
    path = get_project_temp_dir(subdir)
    for var in ("TMPDIR", "TEMP", "TMP"):
        if force or not os.environ.get(var):
            os.environ[var] = path
    tempfile.tempdir = path
    if set_mpl_config_dir and not os.environ.get("MPLCONFIGDIR"):
        os.environ["MPLCONFIGDIR"] = get_project_temp_dir("mpl")
    return path
