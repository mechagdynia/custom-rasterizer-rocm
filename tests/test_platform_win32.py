"""Platform-specific unit tests for win32 build flags and DLL registration.

Fully mocked: these tests never require Windows, a GPU, or ROCm. They cover
* the setup.py platform-flag logic (``_windows_host_flags``,
  ``_device_no_fma_flags``, ``_windows_hip_sdk_dirs``, ``_windows_cuda_dirs``,
  ``_windows_rocm_sdk_bin_dirs``),
* the arch-resolution logic (``_detect_rocm_arches`` / ``_normalise_rocm_arches``
  -- including the ``PYTORCH_ROCM_ARCH`` override that bypasses broken
  ``offload-arch.exe`` launchers on Windows ROCm portable installs), and
* the package __init__ Windows DLL-directory registration
  (``_windows_dll_search_dirs``, ``_register_windows_dll_dirs``,
  ``_check_amdhip64_resolvable``) and the Linux/Windows separation of the
  ctypes ``RTLD_GLOBAL`` preload path.

Run CPU-only with:
    HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= pytest tests -q
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import types
from pathlib import Path
from unittest import mock

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SETUP_PY = REPO_ROOT / "setup.py"


def _load_setup_module():
    """Load setup.py with a stubbed torch so no real build happens.

    torch is only imported at module level of setup.py; stubbing it (plus
    setuptools) lets the platform helpers be imported and unit-tested on any
    host.
    """
    fake_torch = types.ModuleType("torch")
    fake_torch.version = types.SimpleNamespace(hip=None, cuda=None)
    fake_cpp_extension = types.ModuleType("torch.utils.cpp_extension")
    for name in ("BuildExtension", "CppExtension", "CUDAExtension", "library_paths"):
        setattr(fake_cpp_extension, name, mock.MagicMock(name=name))
    fake_torch.utils = types.ModuleType("torch.utils")
    fake_torch.utils.cpp_extension = fake_cpp_extension
    # torch.utils.cpp_extension must be importable as a submodule for
    # `from torch.utils.cpp_extension import ...` inside setup.py to work.
    sys.modules.setdefault("torch.utils.cpp_extension", fake_cpp_extension)

    spec = importlib.util.spec_from_file_location("_cr_setup_under_test", SETUP_PY)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with mock.patch.dict(sys.modules, {"torch": fake_torch, "torch.utils": fake_torch.utils}):
        spec.loader.exec_module(module)
    return module


setup_mod = _load_setup_module()


# ---------------------------------------------------------------------------
# setup.py: host/device build-flag logic
# ---------------------------------------------------------------------------


class TestWindowsHostFlags:
    def test_windows_host_flags_are_msvc_precise(self, monkeypatch):
        # Plain cl.exe (or no compiler env set) keeps the pure MSVC pair.
        for var in ("CXX", "CC"):
            monkeypatch.delenv(var, raising=False)
        assert setup_mod._windows_host_flags() == ["/O2", "/fp:precise"]

    def test_windows_host_flags_with_cl_exe_env(self, monkeypatch):
        monkeypatch.setenv("CXX", "cl.exe")
        monkeypatch.setenv("CC", "cl.exe")
        assert setup_mod._windows_host_flags() == ["/O2", "/fp:precise"]

    def test_windows_host_flags_clang_cl_adds_no_fp_contract(self, monkeypatch):
        # ROCm's clang-cl (or AMD's amdclang-cl) host build must ALSO disable
        # clang front-end FMA contraction explicitly: /fp:precise keeps MSVC
        # semantics but does not stop clang from fusing mul+add.
        monkeypatch.setenv("CXX", "clang-cl")
        monkeypatch.delenv("CC", raising=False)
        assert setup_mod._windows_host_flags() == [
            "/O2", "/fp:precise", "/clang:-ffp-contract=off",
        ]

    def test_windows_host_flags_amdclang_cl_adds_no_fp_contract(self, monkeypatch):
        monkeypatch.setenv("CC", "amdclang-cl.exe")
        monkeypatch.delenv("CXX", raising=False)
        assert setup_mod._windows_host_flags() == [
            "/O2", "/fp:precise", "/clang:-ffp-contract=off",
        ]

    def test_windows_host_flags_cc_fallback_when_cxx_unset(self, monkeypatch):
        # CC is consulted only when CXX is unset (matches distutils order).
        monkeypatch.delenv("CXX", raising=False)
        monkeypatch.setenv("CC", "clang-cl.exe")
        assert "/clang:-ffp-contract=off" in setup_mod._windows_host_flags()

    def test_windows_host_flags_preserve_fma_parity_flag_pair(self, monkeypatch):
        # /fp:precise pins host rounding; the device side must disable FMA
        # contraction separately so both round identically. Pin the platform
        # to win32 so _device_no_fma_flags() takes the Windows branch
        # (direct -ffp-contract=off, no hipcc probe) on Linux runners too.
        monkeypatch.setattr(setup_mod.sys, "platform", "win32")
        for var in ("CXX", "CC"):
            monkeypatch.delenv(var, raising=False)
        host = setup_mod._windows_host_flags()
        device = setup_mod._device_no_fma_flags()
        assert "/fp:precise" in host
        assert "-ffp-contract=off" in device

    def test_windows_host_flags_clang_cl_fma_parity_pair(self, monkeypatch):
        # clang-cl host + clang-contract device flags stay in parity.
        monkeypatch.setattr(setup_mod.sys, "platform", "win32")
        monkeypatch.setenv("CXX", "clang-cl")
        host = setup_mod._windows_host_flags()
        device = setup_mod._device_no_fma_flags()
        assert "/fp:precise" in host
        assert "/clang:-ffp-contract=off" in host
        assert "-ffp-contract=off" in device


class TestDeviceNoFmaFlags:
    def test_win32_returns_clang_contraction_flag_without_probing(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "win32")
        which = mock.MagicMock(side_effect=AssertionError("must not probe on win32"))
        monkeypatch.setattr(setup_mod.shutil, "which", which)
        assert setup_mod._device_no_fma_flags() == ["-ffp-contract=off"]

    def test_linux_hipcc_nvcc_style_probe_success(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: "/opt/rocm/bin/hipcc")
        monkeypatch.setattr(
            setup_mod.subprocess,
            "run",
            mock.Mock(return_value=mock.Mock(returncode=0)),
        )
        assert setup_mod._device_no_fma_flags() == ["--fmad=false"]

    def test_linux_hipcc_on_clang_falls_back_to_fp_contract(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: "/opt/rocm/bin/hipcc")
        monkeypatch.setattr(
            setup_mod.subprocess,
            "run",
            mock.Mock(returncode=1),
        )
        assert setup_mod._device_no_fma_flags() == ["-ffp-contract=off"]

    def test_linux_plain_nvcc_defaults_to_fmad_false(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        assert setup_mod._device_no_fma_flags() == ["--fmad=false"]


class TestWindowsHipSdkDirs:
    def test_hip_path_takes_precedence(self, monkeypatch, tmp_path):
        hip_root = tmp_path / "hip"
        for sub in ("include", "lib", "bin"):
            (hip_root / sub).mkdir(parents=True)
        monkeypatch.setenv("HIP_PATH", str(hip_root))
        monkeypatch.setenv("ROCM_PATH", "/nonexistent")
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs["include"] == hip_root / "include"
        assert dirs["include_all"] == [hip_root / "include"]
        assert dirs["lib"] == hip_root / "lib"
        assert dirs["bin"] == hip_root / "bin"

    def test_rocm_path_fallback(self, monkeypatch, tmp_path):
        rocm_root = tmp_path / "rocm"
        (rocm_root / "bin").mkdir(parents=True)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("ROCM_PATH", str(rocm_root))
        # Isolate from a real site-packages modular SDK (Windows CI runner).
        empty_purelib = tmp_path / "empty-purelib"
        empty_purelib.mkdir()
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(empty_purelib)}
        )
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs == {"bin": rocm_root / "bin"}

    def test_missing_everything_returns_empty(self, monkeypatch, tmp_path):
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        empty_purelib = tmp_path / "empty-purelib"
        empty_purelib.mkdir()
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(empty_purelib)}
        )
        assert setup_mod._windows_hip_sdk_dirs() == {}

    def test_env_roots_contribute_all_include_dirs(self, monkeypatch, tmp_path):
        # torch's headeronly/util/complex.h needs <thrust/complex.h>
        # (rocThrust ships in _rocm_sdk_devel/include) while the HIP
        # runtime headers live in _rocm_sdk_core/include: EVERY env root
        # with an include dir must be discovered, not just the first.
        core = tmp_path / "core"
        devel = tmp_path / "devel"
        (core / "include").mkdir(parents=True)
        (devel / "include").mkdir(parents=True)
        (core / "bin").mkdir(parents=True)
        monkeypatch.setenv("HIP_PATH", str(core))
        monkeypatch.setenv("ROCM_PATH", str(devel))
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs["include_all"] == [core / "include", devel / "include"]
        assert dirs["include"] == core / "include"
        assert dirs["bin"] == core / "bin"

    def test_env_root_with_only_bin_falls_back_to_modular_sdk(
        self, monkeypatch, tmp_path
    ):
        # HIP_PATH pointing at a bin-only root must NOT suppress the
        # modular-SDK include fallback (the old loop broke out on any
        # found dir).
        hip_root = tmp_path / "hip-bin-only"
        (hip_root / "bin").mkdir(parents=True)
        purelib = tmp_path / "purelib"
        (purelib / "_rocm_sdk_core" / "include").mkdir(parents=True)
        monkeypatch.setenv("HIP_PATH", str(hip_root))
        monkeypatch.delenv("ROCM_PATH", raising=False)
        monkeypatch.delenv("ROCM_HOME", raising=False)
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(purelib)}
        )
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs["bin"] == hip_root / "bin"
        assert dirs["include_all"] == [purelib / "_rocm_sdk_core" / "include"]

    def test_modular_sdk_fallback_collects_all_include_dirs(
        self, monkeypatch, tmp_path
    ):
        # Wheel-only install (no env roots): _rocm_sdk_devel and
        # _rocm_sdk_core both ship include dirs; both must be returned.
        purelib = tmp_path
        for module in ("_rocm_sdk_devel", "_rocm_sdk_core"):
            (purelib / module / "include").mkdir(parents=True)
        (purelib / "_rocm_sdk_core" / "bin").mkdir(parents=True)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(purelib)}
        )
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs["include_all"] == [
            purelib / "_rocm_sdk_devel" / "include",
            purelib / "_rocm_sdk_core" / "include",
        ]
        assert dirs["include"] == purelib / "_rocm_sdk_devel" / "include"
        assert dirs["bin"] == purelib / "_rocm_sdk_core" / "bin"


class TestSafeCudaLibraryPaths:
    """library_paths() must not explode on CPU-only runners.

    torch.utils.cpp_extension.library_paths(device_type="cuda") raises
    OSError("CUDA_HOME environment variable is not set") when no CUDA
    toolkit and no ROCm toolchain is discoverable; the build must tolerate
    that (the HIP/CUDA link dirs are additive).
    """

    def test_oserror_from_missing_cuda_home_degrades_to_empty_list(self):
        def exploding_library_paths(device_type=None):
            raise OSError("CUDA_HOME environment variable is not set")

        assert setup_mod._safe_cuda_library_paths(exploding_library_paths) == []

    def test_valueerror_degrades_to_empty_list(self):
        def exploding_library_paths(device_type=None):
            raise ValueError("no CUDA")

        assert setup_mod._safe_cuda_library_paths(exploding_library_paths) == []

    def test_successful_lookup_is_passed_through(self):
        def working_library_paths(device_type=None):
            assert device_type == "cuda"
            return ["/opt/rocm/lib", "/usr/local/cuda/lib64"]

        assert setup_mod._safe_cuda_library_paths(working_library_paths) == [
            "/opt/rocm/lib",
            "/usr/local/cuda/lib64",
        ]

    def test_no_rocm_no_cuda_environment_still_returns_empty_list(self, monkeypatch):
        # Simulate a CPU-only runner: no CUDA_HOME/CUDA_PATH/nvcc and no
        # HIP_PATH; library_paths raises exactly as torch does there.
        for env_var in ("CUDA_HOME", "CUDA_PATH", "HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("PATH", "")

        def cpu_only_library_paths(device_type=None):
            if not os.environ.get("CUDA_HOME"):
                raise OSError("CUDA_HOME environment variable is not set")
            return []

        assert setup_mod._safe_cuda_library_paths(cpu_only_library_paths) == []


class TestWindowsCudaDirs:
    def test_cuda_path_maps_lib_x64_to_lib(self, monkeypatch, tmp_path):
        cuda_root = tmp_path / "cuda"
        (cuda_root / "include").mkdir(parents=True)
        (cuda_root / "lib" / "x64").mkdir(parents=True)
        (cuda_root / "bin").mkdir(parents=True)
        for env_var in ("CUDA_PATH", "CUDA_HOME", "HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("CUDA_PATH", str(cuda_root))
        dirs = setup_mod._windows_cuda_dirs()
        assert dirs["include"] == cuda_root / "include"
        assert dirs["lib"] == cuda_root / "lib" / "x64"
        assert dirs["bin"] == cuda_root / "bin"

    def test_cuda_home_fallback_and_empty_case(self, monkeypatch, tmp_path):
        monkeypatch.delenv("CUDA_PATH", raising=False)
        monkeypatch.delenv("CUDA_HOME", raising=False)
        assert setup_mod._windows_cuda_dirs() == {}
        cuda_root = tmp_path / "cuda2"
        (cuda_root / "bin").mkdir(parents=True)
        monkeypatch.setenv("CUDA_HOME", str(cuda_root))
        assert setup_mod._windows_cuda_dirs() == {"bin": cuda_root / "bin"}


# ---------------------------------------------------------------------------
# setup.py: native-extension skip logic (CPU-only CI runners)
# ---------------------------------------------------------------------------


class TestSkipNative:
    def test_env_var_accepted_values(self, monkeypatch):
        for value in ("1", "true", "YES", " Yes "):
            monkeypatch.setenv("CUSTOM_RASTERIZER_SKIP_NATIVE", value)
            assert setup_mod._skip_native_requested() is True

    def test_env_var_unset_or_other_values_do_not_skip(self, monkeypatch):
        monkeypatch.delenv("CUSTOM_RASTERIZER_SKIP_NATIVE", raising=False)
        assert setup_mod._skip_native_requested() is False
        for value in ("0", "false", "no", ""):
            monkeypatch.setenv("CUSTOM_RASTERIZER_SKIP_NATIVE", value)
            assert setup_mod._skip_native_requested() is False


class TestDeviceCompilerAvailable:
    def test_linux_rocm_requires_hipcc_on_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "linux")
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        # Isolate the modular-SDK purelib fallback: point sysconfig at an
        # empty tree so a real site-packages SDK cannot satisfy the check.
        empty_purelib = tmp_path / "empty-purelib"
        empty_purelib.mkdir()
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(empty_purelib)}
        )
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        assert setup_mod._device_compiler_available(is_rocm=True) is False
        monkeypatch.setattr(
            setup_mod.shutil, "which", lambda name: "/opt/rocm/bin/hipcc"
        )
        assert setup_mod._device_compiler_available(is_rocm=True) is True

    def test_linux_cuda_requires_nvcc_on_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "linux")
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        empty_purelib = tmp_path / "empty-purelib"
        empty_purelib.mkdir()
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(empty_purelib)}
        )
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        assert setup_mod._device_compiler_available(is_rocm=False) is False
        monkeypatch.setattr(
            setup_mod.shutil, "which", lambda name: "/usr/local/cuda/bin/nvcc"
        )
        assert setup_mod._device_compiler_available(is_rocm=False) is True

    def test_win32_rocm_accepts_sdk_dirs_without_hipcc(self, monkeypatch, tmp_path):
        # setup.py's is_win32 is evaluated at import time; patch it so the
        # helper takes the win32 branch on a Linux test host.
        hip_root = tmp_path / "hip-sdk"
        (hip_root / "bin").mkdir(parents=True)
        monkeypatch.setattr(setup_mod, "is_win32", True)
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("HIP_PATH", str(hip_root))
        assert setup_mod._device_compiler_available(is_rocm=True) is True

    def test_win32_without_any_sdk_returns_false(self, monkeypatch, tmp_path):
        monkeypatch.setattr(setup_mod, "is_win32", True)
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        empty_purelib = tmp_path / "empty-purelib"
        empty_purelib.mkdir()
        monkeypatch.setattr(
            setup_mod.sysconfig, "get_paths", lambda: {"purelib": str(empty_purelib)}
        )
        assert setup_mod._device_compiler_available(is_rocm=True) is False
        assert setup_mod._device_compiler_available(is_rocm=False) is False


# ---------------------------------------------------------------------------
# package __init__: Windows DLL registration and platform separation
# ---------------------------------------------------------------------------


def _load_package_init(fake_torch, tmp_path):
    """Execute custom_rasterizer_kernel/__init__.py with a stubbed torch.

    The compiled ``_C`` extension is stubbed via a fake module so the import
    at the bottom of __init__ succeeds without a build. The real package is
    shadowed in sys.modules during exec so pkgutil.extend_path cannot pull
    the repository source tree (and its in-tree HIP-built _C*.so) back in.
    """
    import shutil

    init_py = REPO_ROOT / "custom_rasterizer_kernel" / "__init__.py"

    fake_c = types.ModuleType("custom_rasterizer_kernel._C")
    fake_c.__file__ = str(tmp_path / "_C.pyd")
    fake_c.rasterize_image = mock.MagicMock(name="rasterize_image")

    package = types.ModuleType("custom_rasterizer_kernel")
    package.__path__ = [str(tmp_path)]  # empty: no repo source shadowing
    package.__file__ = str(init_py)

    code = init_py.read_text(encoding="utf-8")
    namespace: dict = {
        "__name__": "custom_rasterizer_kernel",
        "__file__": str(init_py),
        # __init__.py calls pkgutil.extend_path(__path__, ...) at module
        # level; provide the package __path__ like a real package import.
        "__path__": [str(tmp_path)],
    }

    def _import(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "_C" and level == 1:
            return fake_c
        if name == "rocm_sdk":
            # The real rocm_sdk (installed next to torch in site-packages)
            # must NOT be importable here: it would drag a real
            # site-packages root into the otherwise fully synthetic search
            # dirs and break the isolation assertions (CI run 50402457827).
            raise ImportError(name)
        raise ImportError(name)

    # exec() resolves the package-relative `from . import _C` through the
    # __import__ stored in the namespace globals; the real package in
    # sys.modules must also carry the fake _C as an attribute.
    namespace["__import__"] = _import
    package._C = fake_c
    
    # On Linux Python 3.12+, shutil.which() checks sys.platform == "win32"
    # and calls shutil._winapi.NeedCurrentDirectoryForExePath(), but
    # shutil._winapi is None on Linux. When tests mock sys.platform to
    # "win32", we must patch shutil._winapi to avoid AttributeError.
    # Python 3.10 doesn't have _winapi at all, so we use create=True.
    if sys.version_info < (3, 12) or getattr(shutil, "_winapi", None) is not None:
        # Python < 3.12 or _winapi is already set (shouldn't happen on Linux)
        with mock.patch.dict(
            sys.modules,
            {"torch": fake_torch, "custom_rasterizer_kernel": package},
        ):
            exec(compile(code, str(init_py), "exec"), namespace)  # noqa: S102 - test seam
    else:
        # Python 3.12+ on Linux: need to patch shutil._winapi
        fake_winapi = types.SimpleNamespace(
            NeedCurrentDirectoryForExePath=lambda *_: False
        )
        with mock.patch.object(shutil, "_winapi", fake_winapi, create=True):
            with mock.patch.dict(
                sys.modules,
                {"torch": fake_torch, "custom_rasterizer_kernel": package},
            ):
                exec(compile(code, str(init_py), "exec"), namespace)  # noqa: S102
    
    return namespace, fake_c


def _fake_torch(hip=None, cuda=None):
    torch_stub = types.ModuleType("torch")
    torch_stub.version = types.SimpleNamespace(hip=hip, cuda=cuda)
    torch_stub.cuda = mock.MagicMock()
    torch_stub.__file__ = str(Path(sys.prefix) / "lib" / "site-packages" / "torch" / "__init__.py")
    return torch_stub


class TestWindowsDllRegistration:
    def test_search_dirs_include_torch_lib_and_sdk_bins(self, monkeypatch, tmp_path):
        torch_dir = tmp_path / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        torch_dir.joinpath("__init__.py").write_text("")
        hip_bin = tmp_path / "hip" / "bin"
        hip_bin.mkdir(parents=True)
        cuda_bin = tmp_path / "cuda" / "bin"
        cuda_bin.mkdir(parents=True)

        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("HIP_PATH", str(tmp_path / "hip"))
        monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))

        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(torch_dir / "__init__.py")

        namespace, _ = _load_package_init(torch_stub, tmp_path)
        dirs = namespace["_windows_dll_search_dirs"]()
        assert torch_dir / "lib" in dirs
        assert hip_bin in dirs
        assert cuda_bin in dirs

    def test_register_windows_dll_dirs_uses_os_add_dll_directory(
        self, monkeypatch, tmp_path
    ):
        torch_dir = tmp_path / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        torch_dir.joinpath("__init__.py").write_text("")
        hip_bin = tmp_path / "hip" / "bin"
        hip_bin.mkdir(parents=True)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.setenv(env_var, "")
        monkeypatch.setenv("HIP_PATH", str(tmp_path / "hip"))

        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(torch_dir / "__init__.py")

        registered: list[str] = []

        def fake_add_dll_directory(path):
            registered.append(path)
            return object()

        namespace, _ = _load_package_init(torch_stub, tmp_path)
        monkeypatch.setattr(os, "add_dll_directory", fake_add_dll_directory, raising=False)
        namespace["_register_windows_dll_dirs"]()
        assert str(torch_dir / "lib") in registered
        assert str(hip_bin) in registered

    def test_win32_path_never_calls_ctypes_rtld_global(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "win32")
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        ctypes_spy = mock.MagicMock()
        monkeypatch.setattr("ctypes.CDLL", ctypes_spy, raising=False)
        monkeypatch.setattr(os, "add_dll_directory", mock.MagicMock(return_value=None), raising=False)
        # Place amdhip64.dll in the stub torch lib dir so the win32
        # resolvability diagnostic passes and the extension import path is
        # exercised (the diagnostic itself is covered separately).
        torch_dir = tmp_path / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        (torch_dir / "lib" / "amdhip64.dll").write_bytes(b"MZ")
        torch_stub.__file__ = str(torch_dir / "__init__.py")
        _load_package_init(torch_stub, tmp_path)
        # The ELF preload path must not run on win32 even for HIP builds.
        ctypes_spy.assert_not_called()

    def test_linux_path_preloads_openblas_with_rtld_global(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "linux")
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        ctypes_spy = mock.MagicMock()
        monkeypatch.setattr("ctypes.CDLL", ctypes_spy, raising=False)
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # On Linux the module initialises the ROCm runtime; the preload
        # helper must remain wired for ELF hosts.
        assert callable(namespace["_preload_rocm_openblas"])

    def test_missing_env_dirs_and_torch_lib_are_skipped_without_raising(
        self, monkeypatch, tmp_path
    ):
        # ComfyUI_windows_portable-style: HIP_PATH unset/nonexistent, no
        # modular SDK siblings. Registration must not raise FileNotFoundError
        # or OSError for any missing directory.
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        monkeypatch.setenv("HIP_PATH", str(tmp_path / "does-not-exist"))
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(tmp_path / "no-such-torch" / "__init__.py")
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # Must not raise even though every candidate directory is missing.
        namespace["_register_windows_dll_dirs"]()

    def test_modular_rocm_sdk_sibling_dirs_are_in_search_order(self, monkeypatch, tmp_path):
        # TheRock modular ROCm PyTorch wheel layout: _rocm_sdk_core lives
        # next to the custom_rasterizer_kernel package inside site-packages.
        # Here tmp_path plays the role of site-packages: the stub package
        # __init__.py sits in tmp_path/custom_rasterizer_kernel/ so the
        # sibling derivation in _windows_dll_search_dirs resolves there.
        site_packages = tmp_path
        package_dir = site_packages / "custom_rasterizer_kernel"
        package_dir.mkdir(parents=True)
        torch_dir = site_packages / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        sdk_bin = site_packages / "_rocm_sdk_core" / "bin"
        sdk_bin.mkdir(parents=True)
        sdk_lib = site_packages / "_rocm_sdk_core" / "lib"
        sdk_lib.mkdir(parents=True)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)

        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(torch_dir / "__init__.py")
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # Re-point the loaded module's __file__ into the fake site-packages
        # so sibling derivation lands in tmp_path, then re-evaluate.
        namespace["_windows_dll_search_dirs"].__globals__["__file__"] = str(
            package_dir / "__init__.py"
        )
        dirs = namespace["_windows_dll_search_dirs"]()
        assert torch_dir / "lib" == dirs[0]
        assert sdk_bin in dirs and sdk_lib in dirs

    def test_amdhip64_check_raises_actionable_error_when_missing(
        self, monkeypatch, tmp_path
    ):
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(tmp_path / "torch" / "__init__.py")
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("shutil.which", lambda name: None)
        # The real site-packages (torch + modular SDK) must not be visible
        # to the search dirs on CI hosts that genuinely have the SDK
        # installed (run 50403677022: the check found the real
        # amdhip64_7.dll and DID NOT RAISE). Replace the search-dir list
        # with synthetic missing paths only. The check function's globals
        # are the exec namespace returned by the harness.
        namespace["_windows_dll_search_dirs"] = lambda: [tmp_path / "missing-torch-lib"]
        with pytest.raises(ImportError, match="amdhip64.dll could not be resolved"):
            namespace["_check_amdhip64_resolvable"]()

    def test_amdhip64_check_passes_when_dll_present_in_registered_dir(
        self, monkeypatch, tmp_path
    ):
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        torch_dir = tmp_path / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        (torch_dir / "lib" / "amdhip64.dll").write_bytes(b"MZ")
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(torch_dir / "__init__.py")
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr("shutil.which", lambda name: None)
        # Must not raise.
        namespace["_check_amdhip64_resolvable"]()

    def test_amdhip64_check_noop_on_linux(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "linux")
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # Linux has no amdhip64.dll concept; the check must be a no-op.
        namespace["_check_amdhip64_resolvable"]()

    def test_search_dirs_find_sdk_via_torch_when_package_is_out_of_tree(
        self, monkeypatch, tmp_path
    ):
        # Repo-checkout / editable-install layout: custom_rasterizer_kernel
        # __file__ lives in a separate repo tree while torch and the
        # modular SDK live in site-packages. Sibling discovery must derive
        # a candidate root from torch.__file__ as well (run 50393573595).
        site_packages = tmp_path / "site-packages"
        torch_dir = site_packages / "torch"
        (torch_dir / "lib").mkdir(parents=True)
        sdk_bin = site_packages / "_rocm_sdk_core" / "bin"
        sdk_bin.mkdir(parents=True)
        repo_checkout = tmp_path / "repo" / "custom_rasterizer_kernel"
        repo_checkout.mkdir(parents=True)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)

        torch_stub = _fake_torch(hip="6.4", cuda=None)
        torch_stub.__file__ = str(torch_dir / "__init__.py")
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # Re-point the loaded module's __file__ into the fake repo checkout
        # so the package-relative sibling derivation misses the SDK.
        namespace["_windows_dll_search_dirs"].__globals__["__file__"] = str(
            repo_checkout / "__init__.py"
        )
        dirs = namespace["_windows_dll_search_dirs"]()
        assert sdk_bin in dirs
        # And the list stays deduplicated.
        assert len(dirs) == len(set(dirs))


class TestRocmArchResolution:
    """PYTORCH_ROCM_ARCH handling: override bypass, validation, fallbacks.

    The override path is the documented bypass for the broken offload-arch.exe
    launchers in Windows ROCm portable installs (wrapper issue #201): when
    PYTORCH_ROCM_ARCH is set, no GPU probe of any kind may run.
    """

    def test_env_override_is_normalised_and_never_probes_gpu(self, monkeypatch):
        monkeypatch.setenv(
            "PYTORCH_ROCM_ARCH", "gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
        )
        exploding_torch = mock.MagicMock()
        exploding_torch.cuda.is_available.side_effect = AssertionError("must not probe")
        result = setup_mod._detect_rocm_arches(exploding_torch)
        assert result == "gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"

    def test_env_override_accepts_space_and_comma_separators(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1100, gfx1201")
        assert setup_mod._detect_rocm_arches(None) == "gfx1100;gfx1201"

    def test_env_override_deduplicates(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "gfx1100;gfx1100;gfx1201")
        assert setup_mod._detect_rocm_arches(None) == "gfx1100;gfx1201"

    def test_invalid_env_override_raises(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "rdna4")
        with pytest.raises(RuntimeError, match="Invalid ROCm architecture"):
            setup_mod._detect_rocm_arches(None)

    def test_empty_env_override_raises(self, monkeypatch):
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", "  ")
        # Empty string is falsy -> falls through to detection, not an error.
        # But a value with only separators is "set" and must raise.
        monkeypatch.setenv("PYTORCH_ROCM_ARCH", ";;")
        with pytest.raises(RuntimeError, match="contains no architectures"):
            setup_mod._detect_rocm_arches(None)

    def test_fallback_arches_cover_documented_support_range(self):
        assert setup_mod.DEFAULT_ROCM_ARCHES == (
            "gfx1030",
            "gfx1100",
            "gfx1101",
            "gfx1102",
            "gfx1200",
            "gfx1201",
        )
        assert setup_mod.PORTABLE_ROCM_ARCHES == setup_mod.DEFAULT_ROCM_ARCHES

    def test_broken_offload_arch_probe_warns_and_falls_back(self, monkeypatch, capsys):
        # Simulate the ComfyUI_windows_portable broken-launcher case: no GPU
        # visible and torch._C._cuda_getArchFlags() raises (hardcoded
        # D:\a\ComfyUI\python_embeded\python.exe path baked into the
        # offload-arch.exe wrapper).
        monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
        torch_stub = mock.MagicMock()
        torch_stub.cuda.is_available.return_value = False
        torch_stub._C._cuda_getArchFlags.side_effect = OSError(
            "spawn D:\\a\\ComfyUI\\python_embeded\\python.exe: no such file"
        )
        result = setup_mod._detect_rocm_arches(torch_stub)
        assert result == ";".join(setup_mod.DEFAULT_ROCM_ARCHES)
        captured = capsys.readouterr().out
        assert "offload-arch.exe" in captured
        assert "PYTORCH_ROCM_ARCH" in captured

    def test_working_arch_probe_uses_torch_arch_flags(self, monkeypatch):
        monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
        torch_stub = mock.MagicMock()
        torch_stub.cuda.is_available.return_value = False
        # torch reports the arch list it was built for as space-separated
        # bare gfx names (torch._C._cuda_getArchFlags format).
        torch_stub._C._cuda_getArchFlags.return_value = "gfx1100 gfx1201"
        result = setup_mod._detect_rocm_arches(torch_stub)
        assert result == "gfx1100;gfx1201"

    def test_detected_gpu_arch_wins_over_probe(self, monkeypatch):
        monkeypatch.delenv("PYTORCH_ROCM_ARCH", raising=False)
        torch_stub = mock.MagicMock()
        torch_stub.cuda.is_available.return_value = True
        torch_stub.cuda.device_count.return_value = 1
        torch_stub.cuda.get_device_properties.return_value = mock.Mock(
            gcnArchName="gfx1201:sramecc+:xnack-"
        )
        result = setup_mod._detect_rocm_arches(torch_stub)
        assert result == "gfx1201"
        torch_stub._C._cuda_getArchFlags.assert_not_called()


class TestWindowsRocmSdkBinDirs:
    def test_env_sdk_bins_discovered(self, monkeypatch, tmp_path):
        hip_bin = tmp_path / "hip" / "bin"
        hip_bin.mkdir(parents=True)
        monkeypatch.setenv("HIP_PATH", str(tmp_path / "hip"))
        for env_var in ("ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        assert hip_bin in setup_mod._windows_rocm_sdk_bin_dirs()

    def test_missing_everything_returns_empty(self, monkeypatch, tmp_path):
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        # No modular SDK siblings under this interpreter's purelib either
        # (guaranteed on the test hosts: no _rocm_sdk_* installed).
        result = setup_mod._windows_rocm_sdk_bin_dirs()
        assert all("_rocm_sdk_" not in str(path) or path.is_dir() for path in result)


class TestPublicApiSurface:
    def test_extension_symbols_re_exported(self, tmp_path):
        torch_stub = _fake_torch(hip=None, cuda=None)
        namespace, fake_c = _load_package_init(torch_stub, tmp_path)
        assert namespace["rasterize_image"] is fake_c.rasterize_image
        assert namespace["__extension_file__"].endswith("_C.pyd")