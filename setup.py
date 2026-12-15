"""Build the drop-in custom_rasterizer_kernel extension for ROCm or CUDA."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sysconfig
from pathlib import Path

from setuptools import setup

try:
    import torch
    from torch.utils.cpp_extension import (
        BuildExtension,
        CppExtension,
        CUDAExtension,
        library_paths,
    )
except ImportError as exc:  # pragma: no cover - exercised before pytest can load
    raise RuntimeError(
        "PyTorch must be installed before building custom-rasterizer-rocm. "
        "Install the ROCm PyTorch wheel, then run "
        "`python -m pip install --no-build-isolation .`."
    ) from exc


ROOT = Path(__file__).parent.resolve()
DEFAULT_ROCM_ARCHES = ("gfx1100", "gfx1200", "gfx1201")


def _normalise_rocm_arches(raw: str) -> str:
    arches = [item for item in re.split(r"[;,\s]+", raw.strip()) if item]
    if not arches:
        raise RuntimeError("PYTORCH_ROCM_ARCH was set but contains no architectures")
    for arch in arches:
        if not re.fullmatch(r"gfx[0-9a-f]+(?::[A-Za-z0-9_+-]+)*", arch):
            raise RuntimeError(f"Invalid ROCm architecture in PYTORCH_ROCM_ARCH: {arch!r}")
    return ";".join(dict.fromkeys(arches))


def _detect_rocm_arches() -> str:
    configured = os.environ.get("PYTORCH_ROCM_ARCH")
    if configured:
        return _normalise_rocm_arches(configured)

    detected: list[str] = []
    if torch.cuda.is_available():
        for device_index in range(torch.cuda.device_count()):
            properties = torch.cuda.get_device_properties(device_index)
            arch = getattr(properties, "gcnArchName", "").split(":", 1)[0]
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
    """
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


is_rocm = torch.version.hip is not None
is_cuda = torch.version.cuda is not None

if is_rocm:
    rocm_arches = _detect_rocm_arches()
    os.environ["PYTORCH_ROCM_ARCH"] = rocm_arches
    device_source = "src/rasterizer_hip.hip"
    # -ffp-contract=off / -fcf-protection-equivalent fmad flag: disable FMA
    # contraction so the edge-function rounding in rasterizer.h is identical
    # on host and device (see the comment there). The device flag differs per
    # compiler: hipcc-on-clang forwards unknown options to clang++ (which
    # uses -ffp-contract=), while hipcc-on-nvcc and nvcc use --fmad=false.
    cxx_flags = ["/O2"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
    device_flags = ["-O3"] + _device_no_fma_flags()
    extension_factory = CppExtension
    rocm_lib_dirs = _rocm_devel_lib_dirs()
    extension_kwargs = {
        "library_dirs": [*rocm_lib_dirs, *library_paths(device_type="cuda")],
        "libraries": ["amdhip64", "c10_hip", "torch_hip"],
        # Runtime RPATH so the wheel resolves libamdhip64.so.* from the
        # modular TheRock SDK dirs (or /opt/rocm) without LD_LIBRARY_PATH.
        "extra_link_args": _rocm_runtime_rpath_flags(),
    }
    backend_include_dirs = _rocm_devel_include_dirs()
    print(f"Building native HIP extension for {rocm_arches} (PyTorch HIP {torch.version.hip})")
elif is_cuda:
    device_source = "src/rasterizer_cuda.cu"
    cxx_flags = ["/O2"] if os.name == "nt" else ["-O3", "-ffp-contract=off"]
    device_flags = ["-O3"] + _device_no_fma_flags()
    if os.name == "nt":
        device_flags += ["-Xcompiler", "/Zc:preprocessor"]
    extension_factory = CUDAExtension
    extension_kwargs = {}
    backend_include_dirs = []
    print(f"Building CUDA compatibility extension (CUDA {torch.version.cuda})")
else:
    raise RuntimeError(
        "custom-rasterizer-rocm needs a ROCm-enabled PyTorch build "
        "(or CUDA PyTorch for the compatibility build)."
    )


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
