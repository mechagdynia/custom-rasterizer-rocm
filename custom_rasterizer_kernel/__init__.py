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
sibling modular SDK directories with ``RTLD_GLOBAL`` (Linux only), and only
then (3) imports and re-exports the ``_C`` extension.

On Windows (``sys.platform == "win32"``) there is no ``RTLD_GLOBAL`` /
ld.so machinery: DLL resolution goes through the process DLL search path.
The wrapper instead registers the torch ``lib`` directory plus the HIP SDK
``bin`` and CUDA ``bin`` directories with ``os.add_dll_directory`` before
importing ``_C``, so ``amdhip64.dll``, ``torch_hip.dll`` and their transitive
dependencies resolve without touching ``PATH``.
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

_DLL_DIRECTORY_HANDLES: list = []


def _preload_rocm_openblas() -> None:
    """Preload modular-SDK openblas before the extension is dlopened.

    Searches the ``_rocm_sdk_core`` directories that are siblings of this
    package inside site-packages (host-math first -- that is where
    librocm-openblas.so.0 lives -- then rocm_sysdeps). Loading with
    RTLD_GLOBAL makes the symbols available to every subsequently loaded
    object, which is exactly what the transitive librocblas/hipblas
    dependency needs when ld.so cannot reach the nested dirs itself.

    Linux only: ``ctypes``/``RTLD_GLOBAL`` are ELF loader concepts; on
    Windows the equivalent is handled by :func:`_register_windows_dll_dirs`.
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


def _windows_dll_search_dirs() -> list[Path]:
    """Collect the DLL directories that must be registered on win32.

    ``torch/lib`` always (torch_hip.dll, c10_hip.dll and their dependencies),
    plus the HIP SDK ``bin`` (``HIP_PATH``, ``ROCM_PATH``/``ROCM_HOME``) and
    CUDA toolkit ``bin`` (``CUDA_PATH``/``CUDA_HOME``) when present.
    """
    directories: list[Path] = [Path(torch.__file__).resolve().parent / "lib"]
    for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
        raw = os.environ.get(env_var)
        if raw:
            directories.append(Path(raw) / "bin")
    for env_var in ("CUDA_PATH", "CUDA_HOME"):
        raw = os.environ.get(env_var)
        if raw:
            directories.append(Path(raw) / "bin")
    return directories


def _register_windows_dll_dirs() -> None:
    """Register DLL search directories for the extension import on Windows.

    ``os.add_dll_directory`` (Python >= 3.8 on Windows) is the supported
    replacement for editing ``PATH``: each registered directory is searched
    when ``_C.pyd`` and its dependencies (amdhip64.dll, torch_hip.dll, ...)
    are loaded. The returned handles are kept for the process lifetime.
    """
    for directory in _windows_dll_search_dirs():
        if not directory.is_dir():
            continue
        try:
            handle = os.add_dll_directory(str(directory))
        except (OSError, AttributeError):
            # Missing directory or platform without the API: not fatal.
            continue
        if handle is not None:
            _DLL_DIRECTORY_HANDLES.append(handle)


def _initialise_rocm_runtime() -> None:
    if sys.platform == "win32":
        # Windows: register DLL search directories instead of ELF preloading.
        # Done unconditionally (also for CPU-only CUDA-on-Windows builds)
        # because torch/lib may still be needed by the extension.
        _register_windows_dll_dirs()
    if getattr(torch.version, "hip", None) is None:
        return
    # Trigger PyTorch's own rocm_sdk runtime initialisation. Safe on
    # CPU-only hosts (returns False, never raises in practice, but be
    # defensive anyway).
    try:
        torch.cuda.is_available()
    except Exception:
        pass
    if sys.platform != "win32":
        # ELF-only preload path; Windows uses os.add_dll_directory above.
        _preload_rocm_openblas()


_initialise_rocm_runtime()

try:
    # Import the compiled extension only after the ROCm runtime is ready.
    from . import _C  # noqa: E402
except ImportError as _exc:
    # The native extension was skipped at build time (no hipcc/nvcc on the
    # machine, or CUSTOM_RASTERIZER_SKIP_NATIVE=1). The package still
    # installs so CPU-side imports and packaging metadata work; anything
    # that actually rasterizes raises instead.
    import warnings

    warnings.warn(
        "custom_rasterizer_kernel: native extension _C is not available "
        f"({ _exc }); the package was built without the HIP/CUDA kernels.",
        RuntimeWarning,
        stacklevel=1,
    )
    __extension_file__ = None
else:
    # Re-export the full public API of the extension so this package is a
    # drop-in replacement for the old flat custom_rasterizer_kernel module.
    for _name in dir(_C):
        if not _name.startswith("_"):
            globals()[_name] = getattr(_C, _name)

    __extension_file__ = _C.__file__
    del _name