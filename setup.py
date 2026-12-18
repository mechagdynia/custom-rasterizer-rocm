"""Build the drop-in custom_rasterizer_kernel extension for ROCm or CUDA.

Supported platforms:
* Linux (the fully verified path): native HIP against a ROCm PyTorch build,
  or the CUDA compatibility build.
* Windows (``sys.platform == "win32"``): MSVC/clang-cl host builds with
  ``/O2 /fp:precise`` and the HIP SDK / CUDA toolkit located via ``HIP_PATH``,
  ``ROCM_PATH``/``ROCM_HOME``, or ``CUDA_PATH``; device compilation goes
  through the HIP SDK's ``hipcc`` (``--offload-arch`` flags from
  ``PYTORCH_ROCM_ARCH``, which also bypasses the broken ``offload-arch.exe``
  launchers shipped in some Windows ROCm portable distributions -- see
  ComfyUI-Hunyuan3DWrapper issue #201). Windows GPU testing is experimental;
  CPU reference behaviour is identical across platforms.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

from setuptools import setup

def _require_torch():
    """Import torch lazily so the platform helpers stay unit-testable.

    The module-level helpers below do not need torch; only the extension
    definition at the bottom does. Deferring the import lets the test-suite
    exercise the build-flag logic without a PyTorch installation.
    """
    try:
        import torch
        from torch.utils.cpp_extension import (
            BuildExtension,
            CppExtension,
            CUDAExtension,
            library_paths,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch must be installed before building custom-rasterizer-rocm. "
            "Install the ROCm PyTorch wheel, then run "
            "`python -m pip install --no-build-isolation .`."
        ) from exc
    return torch, BuildExtension, CppExtension, CUDAExtension, library_paths


ROOT = Path(__file__).parent.resolve()
# Portable wheel default: the full documented support range RDNA2 (gfx1030)
# through RDNA4 (gfx1201). Used only when PYTORCH_ROCM_ARCH is unset AND no
# GPU is visible during the build (CI wheel builds and sdist rebuilds);
# on-machine builds detect the installed GPU instead.
DEFAULT_ROCM_ARCHES = ("gfx1030", "gfx1100", "gfx1101", "gfx1102", "gfx1200", "gfx1201")


# Kept as an alias so tests/docs can reference the canonical portable set.
PORTABLE_ROCM_ARCHES = DEFAULT_ROCM_ARCHES


def _normalise_rocm_arches(raw: str) -> str:
    """Normalise a raw PYTORCH_ROCM_ARCH value to 'gfxA;gfxB;...' form.

    Accepts ';', ',' or whitespace separated architectures (the Windows HIP
    SDK and ComfyUI portable docs spell them ';'-separated, shell scripts
    space-separated). Invalid values raise instead of silently producing an
    unusable wheel: a typo like 'gfx1030;' with a stray token must not
    degrade to a default build.
    """
    arches = [item for item in re.split(r"[;,\s]+", raw.strip()) if item]
    if not arches:
        raise RuntimeError("PYTORCH_ROCM_ARCH was set but contains no architectures")
    for arch in arches:
        if not re.fullmatch(r"gfx[0-9a-f]+(?::[A-Za-z0-9_+-]+)*", arch):
            raise RuntimeError(f"Invalid ROCm architecture in PYTORCH_ROCM_ARCH: {arch!r}")
    return ";".join(dict.fromkeys(arches))


def _offload_arch_probe_works(torch) -> bool:
    """True when torch's GPU architecture auto-detection is usable.

    On Windows the ROCm portable distributions (ComfyUI_windows_portable and
    friends) have shipped ``offload-arch.exe`` launchers with hardcoded CI
    runner paths baked in (e.g. ``D:\\a\\ComfyUI\\python_embeded\\python.exe``
    -- see ComfyUI-Hunyuan3DWrapper issue #201 and ROCm/TheRock#9209). When
    torch's own arch detection (``torch._C._cuda_getArchFlags``, which backs
    ``_get_rocm_arch_flags`` when ``PYTORCH_ROCM_ARCH`` is unset) cannot run,
    the only reliable path is an explicit ``PYTORCH_ROCM_ARCH``; probing it
    here converts that into an actionable error message instead of a
    cryptic launcher failure deep inside the compile step.
    """
    try:
        torch._C._cuda_getArchFlags()
    except Exception as exc:  # noqa: BLE001 - launcher failures vary widely
        print(
            f"WARNING: GPU architecture auto-detection failed ({exc!r}); this "
            "is typical of Windows ROCm portable installs with a broken "
            "offload-arch.exe launcher. Set PYTORCH_ROCM_ARCH explicitly, e.g.\n"
            f'    set PYTORCH_ROCM_ARCH={";".join(PORTABLE_ROCM_ARCHES)}'
        )
        return False
    return True


def _detect_rocm_arches(torch=None) -> str:
    """Resolve the target GPU architectures for this build.

    Priority:
    1. ``PYTORCH_ROCM_ARCH`` when set (also the documented bypass for broken
       ``offload-arch.exe`` on Windows portable ROCm installs) -- never
       probes the GPU in this case.
    2. torch's own arch auto-detection (works on Linux; on Windows may fail
       with the broken-launcher issue, which is why an explicit env var is
       always the recommended path there).
    3. The documented portable fallback set.
    """
    configured = os.environ.get("PYTORCH_ROCM_ARCH")
    if configured:
        arches = _normalise_rocm_arches(configured)
        print(f"Using PYTORCH_ROCM_ARCH override: {arches}")
        return arches

    detected: list[str] = []
    if torch is not None and torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(device_index)
            arch = getattr(properties, "gcnArchName", "").split(":", 1)[0]
            if re.fullmatch(r"gfx[0-9a-f]+", arch) and arch not in detected:
                detected.append(arch)

    if not detected and torch is not None and _offload_arch_probe_works(torch):
        # torch may know the arch list it was built for even without a
        # visible GPU (e.g. building portable wheels on a CPU-only runner).
        arch_flags = torch._C._cuda_getArchFlags() or ""
        for token in arch_flags.split():
            arch = token.split(":", 1)[0]
            if re.fullmatch(r"gfx[0-9a-f]+", arch) and arch not in detected:
                detected.append(arch)

    if not detected:
        detected.extend(DEFAULT_ROCM_ARCHES)
        print(
            "No ROCm GPU was visible while building; using wheel fallback "
            f"architectures: {';'.join(detected)}"
        )

    return ";".join(detected)


def _rocm_sdk_dirs(suffix: str) -> list[Path]:
    """Locate TheRock modular SDK directories (e.g. 'include' or 'lib')."""
    purelib = Path(sysconfig.get_paths()["purelib"])
    candidates = [
        purelib / "_rocm_sdk_devel" / suffix,
        purelib / "_rocm_sdk_core" / suffix,
        purelib / "_rocm_sdk_libraries" / suffix,
    ]
    rocm_home = os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH")
    if rocm_home:
        candidates.append(Path(rocm_home) / suffix)
    return [path for path in candidates if path.is_dir()]


def _rocm_devel_include_dirs() -> list[str]:
    """Find headers supplied by TheRock's optional rocm-sdk-devel wheel."""
    return [str(path) for path in _rocm_sdk_dirs("include")]


def _rocm_devel_lib_dirs() -> list[str]:
    """Find unversioned linker scripts shipped with rocm-sdk-devel.

    The runtime-only wheels (rocm-sdk-core / rocm-sdk-libraries) contain
    versioned shared objects such as libamdhip64.so.7 but no unversioned
    libamdhip64.so, so `-lamdhip64` fails to resolve without these dirs.
    """
    return [str(path) for path in _rocm_sdk_dirs("lib")]


def _device_no_fma_flags() -> list[str]:
    """Return the device-compiler flag that disables FMA contraction.

    The edge-function evaluation in src/rasterizer.h must round bit-identically
    on host and device (see the comment there); with FMA contraction enabled
    the HIP compiler fuses the final subtraction with one product and pixels
    exactly on a shared triangle diagonal pick a different winner than the CPU.

    * nvcc / hipcc-on-nvcc use ``--fmad=false``.
    * hipcc-on-clang (ROCm's clang-based hipcc) rejects ``--fmad`` and
      forwards unknown options to clang++, whose spelling is
      ``-ffp-contract=off``.
    * On Windows the HIP SDK ships a clang-cl based ``hipcc`` which rejects
      ``--fmad`` the same way, so the clang spelling ``-ffp-contract=off``
      is returned directly WITHOUT probing: some Windows ROCm portable
      distributions (ComfyUI_windows_portable) ship broken ``offload-arch.exe``
      / launcher wrappers with hardcoded CI-runner paths
      (e.g. ``D:\\a\\ComfyUI\\python_embeded\\python.exe``, wrapper issue #201)
      and any subprocess probe can hang or die with a cryptic error. The
      timeout-guarded probe below runs on POSIX hosts only.
    """
    if sys.platform == "win32":
        # clang-cl understands -ffp-contract=off; --fmad is nvcc-only and
        # Windows hipcc is clang-cl based. Never probe on win32: broken
        # ROCm portable launchers (offload-arch.exe) must not be touched.
        return ["-ffp-contract=off"]
    hipcc = shutil.which("hipcc")
    if hipcc:
        try:
            probe = subprocess.run(
                [hipcc, "--fmad=false", "-x", "hip", "-nocudalib", "-c", "-", "-o", os.devnull],
                input="",
                capture_output=True,
                text=True,
                timeout=120,
            )
            if probe.returncode == 0:
                return ["--fmad=false"]
        except (OSError, subprocess.SubprocessError):
            pass
        return ["-ffp-contract=off"]
    # Plain nvcc (CUDA PyTorch compatibility builds).
    return ["--fmad=false"]


def _windows_host_flags() -> list[str]:
    """Host compiler flags for win32 builds (MSVC or clang-cl).

    ``/O2`` matches the Linux ``-O3``-class optimisation level PyTorch itself
    ships with; ``/fp:precise`` pins IEEE-strict host rounding so the edge
    function rounds identically to the device compiler (whose contraction is
    disabled separately -- see ``_device_no_fma_flags``).

    When the host compiler is clang-cl (or AMD's amdclang-cl wrapper) -- the
    CI builds extensions with ROCm's bundled clang-cl because AMD's Windows
    PyTorch itself is clang-cl-built and cl.exe cannot link its
    clang-cl-exported c10.lib (C++11 inheriting-ctor ABI bug,
    llvm/llvm-project#174204 / TheRock#2733) -- ``/O2`` and ``/fp:precise``
    keep their MSVC meaning, but /fp:precise does NOT guarantee that clang
    front-end FMA contraction stays off, so ``/clang:-ffp-contract=off`` is
    appended for exact host/device parity (mirrors the device-side flag in
    ``_device_no_fma_flags``).
    """
    flags = ["/O2", "/fp:precise"]
    compiler = (
        os.environ.get("CXX")
        or os.environ.get("CC")
        or ""
    )
    base = os.path.basename(compiler).lower()
    if base in ("clang-cl", "clang-cl.exe", "amdclang-cl", "amdclang-cl.exe"):
        flags.append("/clang:-ffp-contract=off")
    return flags


def _windows_hip_sdk_dirs() -> dict[str, Path]:
    """Locate the Windows HIP SDK include/lib/bin directories.

    Search order: ``HIP_PATH`` (the canonical HIP SDK root), then
    ``ROCM_PATH`` / ``ROCM_HOME``. Returns only directories that exist;
    when no env-var root yields anything, falls back to the TheRock
    modular SDK module wheels installed next to site-packages
    (``_rocm_sdk_devel``/``_rocm_sdk_core``/``_rocm_sdk_libraries``), so a
    wheel-only install (no system HIP SDK) can still find headers/libs.

    ``include`` collects include dirs from ALL discovered roots (not just
    the first that has one): torch's ``headeronly/util/complex.h`` does
    ``#include <thrust/complex.h>`` for HIP builds and rocThrust ships in
    ``_rocm_sdk_devel/include`` while the HIP runtime headers ship in
    ``_rocm_sdk_core/include`` -- neither root alone is sufficient.
    ``lib``/``bin`` keep the first-root-wins behaviour.
    """
    roots: list[Path] = []
    for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
        raw = os.environ.get(env_var)
        if raw:
            roots.append(Path(raw))
    found: dict[str, Path] = {}
    includes: list[Path] = []
    for root in roots:
        for name in ("include", "lib", "bin"):
            candidate = root / name
            if candidate.is_dir():
                if name == "include":
                    includes.append(candidate)
                else:
                    found.setdefault(name, candidate)
    if not includes:
        # No env root provided an include dir at all: fall back to the
        # modular SDK module wheels next to site-packages.
        purelib = Path(sysconfig.get_paths()["purelib"])
        for module in ("_rocm_sdk_devel", "_rocm_sdk_core", "_rocm_sdk_libraries"):
            for name in ("include", "lib", "bin"):
                candidate = purelib / module / name
                if not candidate.is_dir():
                    continue
                if name == "include":
                    includes.append(candidate)
                else:
                    found.setdefault(name, candidate)
    if includes:
        # De-duplicate while preserving discovery order.
        seen: list[Path] = []
        for path in includes:
            if path not in seen:
                seen.append(path)
        found["include"] = seen[0]
        found["include_all"] = seen  # type: ignore[assignment]
    return found


def _windows_rocm_sdk_bin_dirs() -> list[Path]:
    """Locate TheRock modular SDK / HIP SDK ``bin`` directories (hipcc).

    ``rocm-sdk-devel`` ships ``hipcc.bat`` under ``bin`` on Windows. Used
    by :func:`_device_compiler_available` to detect a device compiler in
    wheel-only installs (no system HIP SDK, no hipcc on PATH), and by the
    win32 link configuration to find the SDK ``lib`` directory that sits
    next to it.
    """
    candidates: list[Path] = []
    for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
        raw = os.environ.get(env_var)
        if raw:
            candidates.append(Path(raw) / "bin")
    purelib = Path(sysconfig.get_paths()["purelib"])
    for module in ("_rocm_sdk_devel", "_rocm_sdk_core", "_rocm_sdk_libraries"):
        candidates.append(purelib / module / "bin")
    seen: list[Path] = []
    for path in candidates:
        if path.is_dir() and path not in seen:
            seen.append(path)
    return seen


def _windows_cuda_dirs() -> dict[str, Path]:
    """Locate the CUDA toolkit include/lib/bin directories on Windows.

    Uses ``CUDA_PATH`` (or ``CUDA_HOME``) as the toolkit root. The Windows
    toolkit keeps its libraries under ``lib/x64``; the returned mapping keys
    are plain ``include`` / ``lib`` / ``bin``.
    """
    raw = os.environ.get("CUDA_PATH") or os.environ.get("CUDA_HOME")
    if not raw:
        return {}
    root = Path(raw)
    found: dict[str, Path] = {}
    for key, relative in (("include", "include"), ("lib", "lib/x64"), ("bin", "bin")):
        candidate = root / relative
        if candidate.is_dir():
            found[key] = candidate
    return found


def _rocm_runtime_rpath_flags() -> list[str]:
    """Embed a portable RPATH so the built _C*.so finds ROCm libs at runtime.

    The modular TheRock SDK wheels scatter ROCm runtime libraries across
    nested directories of the *parent* of the installed
    custom_rasterizer_kernel/ package directory:

      site-packages/_rocm_sdk_core/lib                    (libamdhip64.so.7)
      site-packages/_rocm_sdk_core/lib/host-math/lib      (librocm-openblas.so.0)
      site-packages/_rocm_sdk_core/lib/rocm_sysdeps/lib
      site-packages/_rocm_sdk_libraries/lib
      site-packages/_rocm_sdk_devel/lib
      site-packages/torch/lib

    The compiled extension is custom_rasterizer_kernel/_C*.so, i.e. one
    directory *below* site-packages, so every entry is relative to
    $ORIGIN/.. to keep the wheel relocatable in any environment. Only
    $ORIGIN-relative paths are embedded: no build-machine absolute paths
    (e.g. /usr/local/lib/...) may leak into DT_RPATH.

    --disable-new-dtags is deliberate: it emits the legacy DT_RPATH,
    which per ld.so(8) "is applied to searches for all children in the
    dependency tree", whereas DT_RUNPATH "are searched only to find
    those objects required by DT_NEEDED (direct dependencies) entries
    and do not apply to those objects' children". Transitive ROCm
    dependencies such as librocm-openblas.so.0 (pulled in below
    libtorch/libamdhip64) may need this; the Python-level preload in
    custom_rasterizer_kernel/__init__.py is the robust belt-and-braces
    counterpart because glibc stops honouring a parent's RPATH once it
    traverses an intermediate object that carries its own DT_RUNPATH.

    $ORIGIN is passed through a Python string so no shell/ninja layer
    can expand it away.
    """
    flags = ["-Wl,--disable-new-dtags"]
    origin_entries = [
        "$ORIGIN/../_rocm_sdk_core/lib",
        "$ORIGIN/../_rocm_sdk_core/lib/host-math/lib",
        "$ORIGIN/../_rocm_sdk_core/lib/rocm_sysdeps/lib",
        "$ORIGIN/../_rocm_sdk_libraries/lib",
        "$ORIGIN/../_rocm_sdk_devel/lib",
        "$ORIGIN/../torch/lib",
        "$ORIGIN/../custom_rasterizer",
    ]
    for entry in origin_entries:
        flags.append(f"-Wl,-rpath,{entry}")
    return flags


is_win32 = sys.platform == "win32"


def _safe_cuda_library_paths(library_paths) -> list[str]:
    """Return torch's CUDA/HIP library paths, or [] on CPU-only runners.

    ``torch.utils.cpp_extension.library_paths(device_type="cuda")`` raises
    ``OSError: CUDA_HOME environment variable is not set`` when no CUDA
    toolkit (and no ROCm toolchain) is discoverable -- which happens on
    CPU-only CI runners with a CPU-only torch build. The HIP/CUDA link
    directories are an additive convenience (the wheel's runtime resolution
    goes through RPATH / os.add_dll_directory), so an unavailable toolkit
    degrades to an empty list instead of aborting the build configuration.
    """
    try:
        return list(library_paths(device_type="cuda"))
    except (OSError, ValueError):
        return []


def _skip_native_requested() -> bool:
    """True when CUSTOM_RASTERIZER_SKIP_NATIVE=1/true/yes was set."""
    return os.environ.get("CUSTOM_RASTERIZER_SKIP_NATIVE", "").strip().lower() in {
        "1",
        "true",
        "yes",
    }


def _device_compiler_available(is_rocm: bool) -> bool:
    """True when a compiler capable of building .hip/.cu sources exists.

    On win32 the HIP SDK / CUDA toolkit provide hipcc / nvcc next to their
    include/lib directories, or the TheRock modular SDK wheels ship
    ``hipcc.bat`` under their ``bin`` directory; on Linux they must be on
    PATH. Without one, torch's cpp_extension would fall back to plain c++
    on .hip sources and fail, so the build is skipped instead (CPU-only CI
    runners).
    """
    if is_win32:
        if is_rocm and (
            shutil.which("hipcc") or _windows_hip_sdk_dirs() or _windows_rocm_sdk_bin_dirs()
        ):
            return True
        if not is_rocm and (shutil.which("nvcc") or _windows_cuda_dirs()):
            return True
        return False
    if is_rocm:
        return shutil.which("hipcc") is not None
    return shutil.which("nvcc") is not None


def _build_extension():
    """Define the extension and invoke setup(); runs only for real builds.

    Torch is imported lazily (see ``_require_torch``) so the platform helper
    functions above stay unit-testable without a PyTorch installation. When
    torch is absent entirely -- e.g. the sdist step of ``python -m build``
    runs in an isolated environment where no torch can be declared as a
    build requirement -- the build degrades to metadata-only instead of
    aborting; wheel builds for distribution always run with the ROCm/CUDA
    torch installed (``--no-build-isolation``).
    """
    try:
        torch, BuildExtension, CppExtension, CUDAExtension, library_paths = _require_torch()
    except RuntimeError:
        print(
            "PyTorch is not installed in this build environment; skipping "
            "the native extension and generating package metadata only. "
            "Install the ROCm PyTorch wheel and rebuild with "
            "--no-build-isolation for the native extension."
        )
        setup()
        return

    is_rocm = torch.version.hip is not None
    is_cuda = torch.version.cuda is not None

    if _skip_native_requested():
        print(
            "CUSTOM_RASTERIZER_SKIP_NATIVE is set; skipping the native "
            "extension build (Python-only package metadata install)."
        )
        setup()
        return

    # On every platform (including win32) a missing device compiler means we
    # must not invoke plain c++ on device sources; degrade to a metadata-only
    # install instead (CPU-only CI runners; Windows without an installed HIP
    # SDK or rocm-sdk-devel wheel).
    if (is_rocm or is_cuda) and not _device_compiler_available(is_rocm):
        missing = "hipcc" if is_rocm else "nvcc"
        print(
            f"No {missing} compiler found (PATH, HIP_PATH/ROCM_PATH, or "
            "modular rocm-sdk wheels); skipping the native extension build "
            "instead of invoking plain c++ on device sources. Install the "
            "ROCm/CUDA toolkit, or set CUSTOM_RASTERIZER_SKIP_NATIVE=1 to "
            "silence this."
        )
        setup()
        return

    if is_rocm:
        rocm_arches = _detect_rocm_arches(torch)
        os.environ["PYTORCH_ROCM_ARCH"] = rocm_arches
        device_source = "src/rasterizer_hip.hip"
        # -ffp-contract=off / -fcf-protection-equivalent fmad flag: disable
        # FMA contraction so the edge-function rounding in rasterizer.h is
        # identical on host and device (see the comment there). The device
        # flag differs per compiler: hipcc-on-clang forwards unknown options
        # to clang++ (which uses -ffp-contract=), while hipcc-on-nvcc and
        # nvcc use --fmad=false.
        if is_win32:
            # Windows: MSVC/clang-cl host flags; /fp:precise keeps host
            # rounding IEEE-strict so it matches the contraction-free device
            # compiler (hipcc.bat rejects --fmad, so the clang spelling
            # -ffp-contract=off is used without probing -- see
            # _device_no_fma_flags).
            cxx_flags = _windows_host_flags()
            device_flags = ["-O2"] + _device_no_fma_flags()
            # CI log audit: prove which host-compiler branch fired (the
            # clang-cl path adds /clang:-ffp-contract=off).
            print("host flags:", " ".join(cxx_flags))
            print("device flags:", " ".join(device_flags))
            extension_factory = CppExtension
            # Windows HIP SDK / CUDA toolkit / modular-SDK directories (no
            # RPATH: DLL search order is handled at runtime by
            # os.add_dll_directory in the package __init__; link-time dirs
            # are resolved here). The modular SDK bin dirs contribute their
            # sibling lib dirs (amdhip64.lib, c10_hip.lib, torch_hip.lib).
            hip_dirs = _windows_hip_sdk_dirs()
            cuda_dirs = _windows_cuda_dirs()
            sdk_lib_dirs = [
                path.parent / "lib"
                for path in _windows_rocm_sdk_bin_dirs()
                if (path.parent / "lib").is_dir()
            ]
            library_dirs = [
                str(path)
                for path in (
                    *(value for key, value in hip_dirs.items()
                      if key != "include_all"),
                    *cuda_dirs.values(),
                    *sdk_lib_dirs,
                )
            ]
            extension_kwargs = {
                "library_dirs": [*library_dirs, *_safe_cuda_library_paths(library_paths)],
                "libraries": ["amdhip64", "c10_hip", "torch_hip"],
            }
            # ALL discovered HIP include roots go onto the include path:
            # torch's headeronly/util/complex.h pulls in <thrust/complex.h>
            # (rocThrust, shipped by _rocm_sdk_devel/include) while the HIP
            # runtime headers live in _rocm_sdk_core/include.
            hip_includes = [
                str(path)
                for path in hip_dirs.get("include_all", [])
            ] or ([str(hip_dirs["include"])] if "include" in hip_dirs else [])
            backend_include_dirs = [
                *hip_includes,
                str(cuda_dirs["include"]) if "include" in cuda_dirs else "",
            ]
            backend_include_dirs = [entry for entry in backend_include_dirs if entry]
        else:
            cxx_flags = ["-O3", "-ffp-contract=off"]
            device_flags = ["-O3"] + _device_no_fma_flags()
            extension_factory = CppExtension
            rocm_lib_dirs = _rocm_devel_lib_dirs()
            extension_kwargs = {
                "library_dirs": [*rocm_lib_dirs, *_safe_cuda_library_paths(library_paths)],
                "libraries": ["amdhip64", "c10_hip", "torch_hip"],
                # Runtime RPATH so the wheel resolves libamdhip64.so.* from
                # the modular TheRock SDK dirs (or /opt/rocm) without
                # LD_LIBRARY_PATH.
                "extra_link_args": _rocm_runtime_rpath_flags(),
            }
            backend_include_dirs = _rocm_devel_include_dirs()
        print(f"Building native HIP extension for {rocm_arches} (PyTorch HIP {torch.version.hip})")
    elif is_cuda:
        device_source = "src/rasterizer_cuda.cu"
        cxx_flags = _windows_host_flags() if is_win32 else ["-O3", "-ffp-contract=off"]
        device_flags = ["-O3"] + _device_no_fma_flags()
        if os.name == "nt":
            device_flags += ["-Xcompiler", "/Zc:preprocessor"]
        extension_factory = CUDAExtension
        extension_kwargs = {}
        backend_include_dirs = []
        if is_win32:
            cuda_dirs = _windows_cuda_dirs()
            if cuda_dirs:
                extension_kwargs["library_dirs"] = [str(p) for p in cuda_dirs.values()]
                backend_include_dirs = [
                    str(cuda_dirs["include"]) if "include" in cuda_dirs else ""
                ]
                backend_include_dirs = [entry for entry in backend_include_dirs if entry]
        print(f"Building CUDA compatibility extension (CUDA {torch.version.cuda})")
    else:
        if is_win32:
            raise RuntimeError(
                "custom-rasterizer-rocm needs a ROCm-enabled PyTorch build "
                "(or CUDA PyTorch for the compatibility build)."
            )
        # CPU-only CI runner with a CPU-only torch build: there are no device
        # sources to compile and no device compiler to compile them with.
        # Install the Python package metadata only (same code path as the
        # explicit CUSTOM_RASTERIZER_SKIP_NATIVE opt-out).
        print(
            "PyTorch reports neither HIP nor CUDA; skipping the native "
            "extension build and installing the Python-only package."
        )
        setup()
        return

    extension = extension_factory(
        # Built as custom_rasterizer_kernel._C inside the custom_rasterizer_kernel
        # package; the package __init__ preloads ROCm runtime libs (modular
        # TheRock SDK) and re-exports the extension symbols, so
        # `import custom_rasterizer_kernel` stays a drop-in replacement.
        name="custom_rasterizer_kernel._C",
        sources=[
            "src/rasterizer.cpp",
            "src/grid_neighbor.cpp",
            device_source,
        ],
        include_dirs=[str(ROOT / "src"), *backend_include_dirs],
        extra_compile_args={"cxx": cxx_flags, "nvcc": device_flags},
        **extension_kwargs,
    )

    setup(
        ext_modules=[extension],
        cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
    )


if __name__ == "__main__":
    _build_extension()
