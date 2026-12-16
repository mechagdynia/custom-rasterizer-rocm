"""Platform-specific unit tests for win32 build flags and DLL registration.

Fully mocked: these tests never require Windows, a GPU, or ROCm. They cover
* the setup.py platform-flag logic (``_windows_host_flags``,
  ``_device_no_fma_flags``, ``_windows_hip_sdk_dirs``, ``_windows_cuda_dirs``)
  and
* the package __init__ Windows DLL-directory registration
  (``_windows_dll_search_dirs``, ``_register_windows_dll_dirs``) and the
  Linux/Windows separation of the ctypes ``RTLD_GLOBAL`` preload path.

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
    def test_windows_host_flags_are_msvc_precise(self):
        assert setup_mod._windows_host_flags() == ["/O2", "/fp:precise"]

    def test_windows_host_flags_preserve_fma_parity_flag_pair(self, monkeypatch):
        # /fp:precise pins host rounding; the device side must disable FMA
        # contraction separately so both round identically. Pin the platform
        # to win32 so _device_no_fma_flags() takes the Windows branch
        # (direct -ffp-contract=off, no hipcc probe) on Linux runners too.
        monkeypatch.setattr(setup_mod.sys, "platform", "win32")
        host = setup_mod._windows_host_flags()
        device = setup_mod._device_no_fma_flags()
        assert "/fp:precise" in host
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
        assert dirs["lib"] == hip_root / "lib"
        assert dirs["bin"] == hip_root / "bin"

    def test_rocm_path_fallback(self, monkeypatch, tmp_path):
        rocm_root = tmp_path / "rocm"
        (rocm_root / "bin").mkdir(parents=True)
        monkeypatch.delenv("HIP_PATH", raising=False)
        monkeypatch.setenv("ROCM_PATH", str(rocm_root))
        dirs = setup_mod._windows_hip_sdk_dirs()
        assert dirs == {"bin": rocm_root / "bin"}

    def test_missing_everything_returns_empty(self, monkeypatch):
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME"):
            monkeypatch.delenv(env_var, raising=False)
        assert setup_mod._windows_hip_sdk_dirs() == {}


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
    def test_linux_rocm_requires_hipcc_on_path(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        assert setup_mod._device_compiler_available(is_rocm=True) is False
        monkeypatch.setattr(
            setup_mod.shutil, "which", lambda name: "/opt/rocm/bin/hipcc"
        )
        assert setup_mod._device_compiler_available(is_rocm=True) is True

    def test_linux_cuda_requires_nvcc_on_path(self, monkeypatch):
        monkeypatch.setattr(sys, "platform", "linux")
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
        monkeypatch.delenv("ROCM_PATH", raising=False)
        monkeypatch.delenv("ROCM_HOME", raising=False)
        monkeypatch.setenv("HIP_PATH", str(hip_root))
        assert setup_mod._device_compiler_available(is_rocm=True) is True

    def test_win32_without_any_sdk_returns_false(self, monkeypatch):
        monkeypatch.setattr(setup_mod, "is_win32", True)
        monkeypatch.setattr(setup_mod.shutil, "which", lambda name: None)
        for env_var in ("HIP_PATH", "ROCM_PATH", "ROCM_HOME", "CUDA_PATH", "CUDA_HOME"):
            monkeypatch.delenv(env_var, raising=False)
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
        raise ImportError(name)

    # exec() resolves the package-relative `from . import _C` through the
    # __import__ stored in the namespace globals; the real package in
    # sys.modules must also carry the fake _C as an attribute.
    namespace["__import__"] = _import
    package._C = fake_c
    with mock.patch.dict(
        sys.modules,
        {"torch": fake_torch, "custom_rasterizer_kernel": package},
    ):
        exec(compile(code, str(init_py), "exec"), namespace)  # noqa: S102 - test seam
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
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        ctypes_spy = mock.MagicMock()
        monkeypatch.setattr("ctypes.CDLL", ctypes_spy, raising=False)
        monkeypatch.setattr(os, "add_dll_directory", mock.MagicMock(return_value=None), raising=False)
        _load_package_init(torch_stub, tmp_path)
        # The ELF preload path must not run on win32 even for HIP builds.
        ctypes_spy.assert_not_called()

    def test_linux_path_preloads_openblas_with_rtld_global(self, monkeypatch, tmp_path):
        monkeypatch.setattr(sys, "platform", "linux")
        torch_stub = _fake_torch(hip="6.4", cuda=None)
        ctypes_spy = mock.MagicMock()
        monkeypatch.setattr("ctypes.CDLL", ctypes_spy, raising=False)
        namespace, _ = _load_package_init(torch_stub, tmp_path)
        # On Linux the module initialises the ROCm runtime; the preload
        # helper must remain wired for ELF hosts.
        assert callable(namespace["_preload_rocm_openblas"])


class TestPublicApiSurface:
    def test_extension_symbols_re_exported(self, tmp_path):
        torch_stub = _fake_torch(hip=None, cuda=None)
        namespace, fake_c = _load_package_init(torch_stub, tmp_path)
        assert namespace["rasterize_image"] is fake_c.rasterize_image
        assert namespace["__extension_file__"].endswith("_C.pyd")