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
The wrapper instead registers, via ``os.add_dll_directory``, the torch
``lib`` directory, the sibling TheRock modular ROCm SDK ``bin``/``lib``
directories (``_rocm_sdk_core`` etc. -- covers modular ROCm PyTorch wheels
and ``ComfyUI_windows_portable`` embedded-Python layouts with no
system-wide ROCm), plus the HIP SDK ``bin`` (``HIP_PATH``/``ROCM_PATH``/
``ROCM_HOME``) and CUDA toolkit ``bin`` (``CUDA_PATH``/``CUDA_HOME``) when
present, before importing ``_C``. Missing directories are skipped without
raising; if ``amdhip64.dll`` still cannot be resolved on a ROCm build, an
actionable ``ImportError`` is raised instead of a bare
``DLL load failed while importing _C``.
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

    Search order (first hit wins for each distinct DLL):

    1. ``torch/lib`` -- always (torch_hip.dll, c10_hip.dll and their
       dependencies; present in every ROCm/CUDA torch wheel).
    2. The TheRock modular ROCm SDK directories installed as siblings of
       site-packages (``_rocm_sdk_core/bin`` and ``_rocm_sdk_core/lib`` --
       on Windows the modular SDK ships ``amdhip64.dll`` under both; the
       ``lib`` entry covers layouts where the DLL sits next to the import
       libraries). This covers modular ROCm PyTorch wheels without any
       system-wide ROCm install. Candidate site-packages roots are
       derived from BOTH ``torch.__file__`` and this package's own
       location, plus the importable ``rocm_sdk`` aggregator's parent
       directory, so repo checkouts and editable installs (where this
       package is NOT inside site-packages) still find the SDK that sits
       next to torch.
    3. The HIP SDK ``bin`` from ``HIP_PATH`` / ``ROCM_PATH`` / ``ROCM_HOME``
       (standard venv + system HIP SDK).
    4. The CUDA toolkit ``bin`` from ``CUDA_PATH`` / ``CUDA_HOME`` (CUDA
       compatibility builds).

    ``ComfyUI_windows_portable`` layouts are covered by (1) and (2): the
    embedded Python's site-packages carries the ROCm torch wheel and (when
    present) the modular SDK module wheels, with no ``HIP_PATH`` set and no
    system-wide ROCm. Missing or unset entries are skipped without raising.
    """
    directories: list[Path] = [Path(torch.__file__).resolve().parent / "lib"]

    # Candidate site-packages roots: torch's own location (torch/lib's
    # parent) and this package's location. They coincide in a normal
    # install but differ for repo checkouts / editable installs, where
    # torch and the modular SDK still live in site-packages.
    roots = [
        Path(torch.__file__).resolve().parent.parent,
        Path(__file__).resolve().parent.parent,
    ]
    # TheRock also ships an importable rocm_sdk aggregator module inside
    # site-packages (site-packages/rocm_sdk/__init__.py); the _rocm_sdk_*
    # module dirs are its SIBLINGS, i.e. the parent of its package dir.
    try:
        import rocm_sdk  # noqa: PLC0415 - optional
    except Exception:
        pass
    else:
        root = getattr(rocm_sdk, "__file__", None)
        if root:
            roots.append(Path(root).resolve().parent.parent)
    seen: set[Path] = set()
    for root in roots:
        for module in ("_rocm_sdk_core", "_rocm_sdk_libraries", "_rocm_sdk_devel"):
            for sub in ("bin", "lib"):
                candidate = root / module / sub
                if candidate not in seen:
                    seen.add(candidate)
                    directories.append(candidate)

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

    Directories that do not exist are skipped silently; an ``OSError`` from
    ``os.add_dll_directory`` itself (e.g. a path that vanished between the
    check and the call, or a non-directory entry) is likewise non-fatal --
    the loader may still resolve the DLLs from ``PATH`` or a later
    directory.
    """
    for directory in _windows_dll_search_dirs():
        try:
            if not directory.is_dir():
                continue
            handle = os.add_dll_directory(str(directory))
        except (OSError, AttributeError):
            # Missing/unreadable directory or platform without the API:
            # not fatal.
            continue
        if handle is not None:
            _DLL_DIRECTORY_HANDLES.append(handle)


def _check_amdhip64_resolvable() -> None:
    """Emit an actionable diagnostic when amdhip64.dll cannot be resolved.

    Runs before the ``_C`` import. If neither ``PATH`` nor the registered
    DLL directories provide ``amdhip64.dll`` (or its versioned spelling on
    some SDK layouts), the import of ``_C`` would fail with a bare
    ``DLL load failed while importing _C``; this helper instead raises an
    ``ImportError`` explaining the supported fixes. Never raises when the
    DLL is present or when running on a non-win32 platform.
    """
    if sys.platform != "win32":
        return
    import shutil as _shutil

    found = _shutil.which("amdhip64.dll") or _shutil.which("amdhip64_6.dll")
    if found:
        return
    for directory in _windows_dll_search_dirs():
        try:
            if directory.is_dir() and (
                (directory / "amdhip64.dll").is_file()
                or any(directory.glob("amdhip64*.dll"))
            ):
                return
        except OSError:
            continue
    raise ImportError(
        "custom_rasterizer_kernel: amdhip64.dll could not be resolved. "
        "Install a ROCm-enabled PyTorch build (which ships the HIP runtime "
        "in torch/lib), or the ROCm/HIP SDK for Windows (sets HIP_PATH). "
        f"Registered DLL directories: "
        f"{[str(d) for d in _windows_dll_search_dirs()]}"
    )


def _initialise_rocm_runtime() -> None:
    if sys.platform == "win32":
        # Windows: register DLL search directories instead of ELF preloading.
        # Done unconditionally (also for CPU-only CUDA-on-Windows builds)
        # because torch/lib may still be needed by the extension.
        _register_windows_dll_dirs()
        if getattr(torch.version, "hip", None) is not None:
            # Fail with an actionable message instead of a bare
            # "DLL load failed while importing _C" when the HIP runtime is
            # genuinely absent.
            _check_amdhip64_resolvable()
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