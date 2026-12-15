"""Drop-in ``custom_rasterizer_kernel`` package (wrapper around ``_C``).

The compiled pybind11 extension is built as ``custom_rasterizer_kernel._C``.
This package initialises the ROCm runtime environment *before* the extension
is dlopened and then re-exports its public API, so ``import
custom_rasterizer_kernel`` and ``custom_rasterizer_kernel.rasterize_image``
keep working exactly as before.

Why the wrapper exists (TheRock modular ROCm SDK, e.g. rocm/pytorch:rocm10.2):

* ``librocm-openblas.so.0`` lives in
  ``_rocm_sdk_core/lib/host-math/lib`` -- neither a direct ``DT_NEEDED`` of
  the extension nor reachable through a plain ``DT_RPATH``, because glibc
  stops honouring a parent object's RPATH once the search traverses an
  intermediate shared object that carries its own ``DT_RUNPATH``
  (``libc10_hip.so`` has one; see ROCm/TheRock#10499, ROCm/TheRock#9586).
* PyTorch defers ``rocm_sdk`` runtime initialisation until
  ``torch.cuda.is_available()`` / ``torch.cuda.init()``, so a bare
  ``import torch`` does not necessarily preload the modular SDK libraries.

The wrapper therefore (1) imports torch, (2) on ROCm builds nudges
``torch.cuda.is_available()`` and preloads ``librocm-openblas*.so*`` from the
sibling modular SDK directories with ``RTLD_GLOBAL``, and only then (3)
imports and re-exports the ``_C`` extension.
"""

from __future__ import annotations

import ctypes
import glob
import os
import pkgutil
import sys
from pathlib import Path

# Safety net for flat-layout source shadowing (see pypa/cibuildwheel#1534):
# if Python is started from an unbuilt repository root that contains a
# custom_rasterizer_kernel/ directory without the compiled _C*.so, extend
# __path__ with any sibling directories providing the same package so
# `from . import _C` still locates the built extension in site-packages.
__path__ = pkgutil.extend_path(__path__, __name__)

import torch


def _preload_rocm_openblas() -> None:
    """Preload modular-SDK openblas before the extension is dlopened.

    Searches the ``_rocm_sdk_core`` directories that are siblings of this
    package inside site-packages (host-math first -- that is where
    librocm-openblas.so.0 lives -- then rocm_sysdeps). Loading with
    RTLD_GLOBAL makes the symbols available to every subsequently loaded
    object, which is exactly what the transitive librocblas/hipblas
    dependency needs when ld.so cannot reach the nested dirs itself.
    """
    site_packages = Path(__file__).resolve().parent
    search_dirs = [
        site_packages / "_rocm_sdk_core" / "lib" / "host-math" / "lib",
        site_packages / "_rocm_sdk_core" / "lib" / "rocm_sysdeps" / "lib",
        site_packages / "_rocm_sdk_libraries" / "lib",
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for library in sorted(glob.glob(str(directory / "librocm-openblas*.so*"))):
            try:
                ctypes.CDLL(library, mode=os.RTLD_GLOBAL)
            except OSError:
                # Not fatal: another mechanism (RPATH, LD_LIBRARY_PATH or
                # torch's rocm_sdk preloader) may still resolve it.
                pass


def _initialise_rocm_runtime() -> None:
    if getattr(torch.version, "hip", None) is None:
        return
    # Trigger PyTorch's own rocm_sdk runtime initialisation. Safe on
    # CPU-only hosts (returns False, never raises in practice, but be
    # defensive anyway).
    try:
        torch.cuda.is_available()
    except Exception:
        pass
    _preload_rocm_openblas()


_initialise_rocm_runtime()

# Import the compiled extension only after the ROCm runtime is ready.
from . import _C  # noqa: E402

# Re-export the full public API of the extension so this package is a
# drop-in replacement for the old flat custom_rasterizer_kernel module.
for _name in dir(_C):
    if not _name.startswith("_"):
        globals()[_name] = getattr(_C, _name)

__extension_file__ = _C.__file__
del _name