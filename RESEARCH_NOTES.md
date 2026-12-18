# Research notes: `custom_rasterizer` on ROCm

Research performed on 2026-12-12 before changing the rasterizer sources.

## Reference snapshots

- `kijai/ComfyUI-Hunyuan3DWrapper`: commit
  `2609efa38f6a98292476f714839b7c1e5f9b699a`.
- `TwelveNights/Hunyuan3D-2.1-rocm`: commit
  `ad0d862e0e36726deba4f377f4c588a261de9707`.
- The wrapper snapshot already detects `torch.version.hip` for its local version
  string and contains the Windows-safe `int64_t` z-buffer changes, but it still
  presents the device source as CUDA (`.cu`, CUDA spellings, and
  `CUDAExtension`). PyTorch may hipify this implicitly. This project will keep a
  native HIP source instead of depending on implicit hipification.

## Confirmed bugs and traps

1. **The texture path depends on the compiled rasterizer.** Early upstream
   guidance called the texture CUDA extension NVIDIA-only, but users later
   reported successful Linux ROCm builds and texture generation on a 7900 XTX.
   A reproducible route is PyTorch hipify followed by compiling the generated HIP
   sources. See [Hunyuan3D-2 issue #52](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/issues/52).

2. **`long` is not a portable 64-bit z-buffer type.** Linux LP64 happens to make
   `long` 64-bit; Windows LLP64 makes it 32-bit. Casting the approximately 2^62
   z-buffer sentinel to `long` on Windows initializes it to zero. Consequently no
   positive triangle token can win `atomicMin`, `visible_mask` stays empty, and a
   later `max()` on the empty depth selection fails. Use `int64_t` for the
   sentinel and every `Tensor::data_ptr` specialization. This also avoids the
   Windows unresolved `data_ptr<long>` specialization. See
   [Hunyuan3D-2.1 issue #195](https://github.com/Tencent-Hunyuan/Hunyuan3D-2.1/issues/195)
   and [wrapper issue #211](https://github.com/kijai/ComfyUI-Hunyuan3DWrapper/issues/211).

3. **An empty `visible_mask` is a symptom, not a valid CPU/GPU tolerance.** CPU
   fallback has been reported to hide the failure, but tests must explicitly
   exercise overlapping faces and verify the winning face/barycentrics so the
   z-buffer regression cannot pass silently.

4. **Build backend selection must use `torch.version.hip`, not the Python device
   name `cuda`.** PyTorch intentionally retains the `torch.cuda` API on ROCm.
   Checking only `torch.cuda.is_available()` or importing CUDA-branded APIs is
   therefore insufficient to select source/flags. An AMD fork cited in issue
   #195 uses `torch.version.hip` to select HIP inputs.

5. **RDNA4 needs a real `gfx12xx` code object.** Falling back from `gfx1200` to a
   `gfx1100` build does not repair a broken toolchain and is not a valid RDNA4
   binary strategy. `PYTORCH_ROCM_ARCH` must be accepted explicitly, with
   `gfx1100`, `gfx1200`, and `gfx1201` supported. A successful community build
   for another architecture required setting `PYTORCH_ROCM_ARCH` because PyTorch
   auto-detection omitted it. See
   [Hunyuan3D-2 issue #373](https://github.com/Tencent-Hunyuan/Hunyuan3D-2/issues/373).

6. **Windows portable ROCm can contain a broken `offload-arch.exe` launcher.** In
   the reported RDNA4 case it retained a GitHub Actions Python path on `D:` and
   could not start from the user's `C:` installation. This is a packaging/toolchain
   launcher fault, not evidence that the kernel cannot target RDNA4. Native Linux
   ROCm is the primary supported build environment for this project; source types
   remain fixed-width and C++ stays MSVC-compatible. See
   [wrapper issue #201](https://github.com/kijai/ComfyUI-Hunyuan3DWrapper/issues/201).

7. **The corresponding ROCm report found no device-runtime incompatibility.** AMD
   triage identified the missing HIP build configuration in upstream
   `custom_rasterizer`, then worked on a Windows/TheRock workaround. The report
   was moved from `ROCm/ROCm#6184` to
   [TheRock issue #9209](https://github.com/ROCm/TheRock/issues/9209).

8. **Python/torch ABI compatibility matters for wheels.** A copied `.pyd`/`.so`
   built for another Python minor, PyTorch, or ROCm runtime can import-fail even
   when its filename appears compatible. Wheels must be built and tested inside
   each target image and installed into a clean environment before pytest.

9. **Do not add NVIDIA pip packages to make a ROCm compile succeed.** Some early
   community recipes supplied CUDA header packages merely to let the original
   CUDA source compile. A native HIP port should include HIP runtime headers and
   use ROCm PyTorch's extension machinery, without CUDA runtime dependencies.

10. **Mixed iGPU/dGPU systems can select the wrong architecture.** Community
    installers select the primary dGPU before hipify/build. Explicit
    `PYTORCH_ROCM_ARCH` remains the reproducible choice for wheel builds. See the
    [Hunyuan3D-2-ROCm build notes](https://github.com/yuripourre/Hunyuan3D-2-ROCm).

11. **Reddit reports are useful validation, not release artifacts.** A Windows
    RDNA4 user reported a working custom rasterizer with PyTorch
    `2.9.1+rocm7.2.1`, but distributed the binary through an ephemeral file host.
    Another report builds native Windows ROCm only after initializing the Visual
    Studio environment and TheRock SDK. These reports support feasibility, but a
    random binary must not be used for this package. See
    [the RX 9070 XT report](https://www.reddit.com/r/ROCm/comments/1t1ebz0/comfyui_hunyuan3dwrapper_working_on_9070xt_with/)
    and [the Windows/TheRock discussion](https://www.reddit.com/r/ROCm/comments/1szdfx6/hunyuan3d21_did_anyone_manage_to_make_it_work/).

## Port decisions

- Use fixed-width `int64_t` throughout the token/z-buffer interface.
- Keep CPU and HIP entry points in one extension and expose the upstream module
  names unchanged: Python package `custom_rasterizer` and extension module
  `custom_rasterizer_kernel`.
- Keep device code in a HIP source and include HIP runtime plus the PyTorch HIP
  stream header. Do not retain CUDA-only compiler flags.
- Use portable C++17 and conservative HIP flags (`-O3`, `-std=c++17`). Let
  PyTorch translate `PYTORCH_ROCM_ARCH` into the appropriate `--offload-arch`
  arguments. Do not hard-code a host GPU.
- If no architecture is supplied and no local GPU is discoverable, default to a
  documented multi-architecture build for `gfx1100;gfx1200;gfx1201` rather than
  silently producing an unusable wheel.
- Verify exact face indices for non-boundary pixels, visible masks, depth derived
  from barycentrics, and barycentric coordinates with a small numerical tolerance.
  Rasterization edge rules can make shared-edge pixels ambiguous, so tests must
  avoid treating a valid tie as a kernel failure.

## Windows/TheRock build findings (Gate 5, verified against CI + wheel contents)

12. **The ROCm 7.2.1 Windows wheels split headers across module wheels, and
    pip never extracts the devel payload.** Verified by inspecting the
    `repo.radeon.com/rocm/windows/rocm-rel-7.2.1/` wheels directly
    (2026-12-18, re-confirmed): `rocm_sdk_core-7.2.1-py3-none-win_amd64.whl`
    ships the HIP runtime headers (`_rocm_sdk_core/include/` with `CL/`,
    `amd_comgr/`, `hip/`; 95 files) and the clang resource headers, but NO
    `thrust/`; `rocm_sdk_devel-7.2.1` is an 8-entry stub whose entire
    payload is a 1.2 GB `_devel.tar` containing `_rocm_sdk_devel/include/`
    (1721 files: `thrust/` (rocThrust incl. `complex.h`), `hipcub/`,
    `rocprim/`, `half/`, `hipsparse/`, `rocblas/`, `miopen/`, ...) and
    `_rocm_sdk_devel/lib/` (3981 files, incl. 209 top-level+llvm `*.lib`
    import libs) -- pip installs only the Python stub, so no
    `_rocm_sdk_devel` directory ever appears on the runner (confirmed by
    the CI diagnostic step: `_rocm_sdk* dirs: ['_rocm_sdk_core',
    '_rocm_sdk_libraries_custom']`, thrust hits NONE);
    `rocm_sdk_libraries_custom` ships only runtime DLLs. torch's
    `headeronly/util/complex.h` does `#include <thrust/complex.h>` and
    `ATen/hip/HIPContextLight.h` does `#include <hipsparse/hipsparse.h>`
    for HIP builds. **Exact overlap audit (devel vs core, wheel-level):**
    ZERO path overlap for both `include/` and top-level `lib/*.lib`; the
    runtime import lib `amdhip64.lib` (what torch's `CUDAExtension` links
    on ROCm, plus `c10_hip`/`torch_hip` from torch itself) already ships in
    the CORE wheel's `lib/` -- the devel tar has no `amdhip64.lib` and only
    needs to supply math-library import libs (`hipsparse.lib`, `rocblas.lib`
    etc., 13 top-level) plus the headers. The CI install step therefore
    extracts the FULL `_rocm_sdk_devel/include/` tree (never overwriting
    existing core files) plus the top-level `_rocm_sdk_devel/lib/*.lib`
    (skipping `llvm/**`) into `_rocm_sdk_core/` -- the HIP_PATH/ROCM_PATH
    root the build wrapper exports -- so headers resolve via
    `-I<HIP_PATH>/include` and the linker via `-L<HIP_PATH>/lib` without
    further setup.py changes. `setup.py` additionally puts every discovered
    `_rocm_sdk_*/include` dir on the include path, not just
    `HIP_PATH/include`. The `rocm_sdk` CLI's official unpack (`rocm-sdk
    init`) would extract the whole 1.2 GB tar (bin/cmake/libexec/share
    included, multi-GB) and is unnecessary here.
13. **The include-wall is iterative: torch's ATen HIP headers chain into
    library headers too.** After `thrust/complex.h` was resolved (run
    50312139670: compile advanced past `torch/headeronly/util/complex.h`),
    the build failed at `torch/include/ATen/hip/HIPContextLight.h:9`:
    `fatal error: 'hipsparse/hipsparse.h' file not found` -- the same
    unextracted `_devel.tar` problem, next include subtree (`hipsparse/`,
    `hipblas/`, `rocsparse/`, etc. all ship in the tar). Fixed by extracting
    the FULL `_rocm_sdk_devel/include/` tree (1721 files, verified zero path
    overlap with core's `CL/`, `amd_comgr/`, `hip/`) plus the top-level
    math-library import libs from `_rocm_sdk_devel/lib/` (13 `*.lib`;
    `llvm/**` skipped) into `_rocm_sdk_core/`.
14. **MSVC 14.4x+ conflicts with ROCm 7.2.1 clang HIP math headers.** The
    windows-latest toolchain (VS 18 Enterprise, MSVC 14.52.37025) exposes the
    C99 comparison predicates (`isgreater`, `isless`, ...) as host+device
    constexpr builtins; ROCm's `__clang_cuda_math_forward_declares.h` and
    `__clang_hip_cmath.h` unconditionally re-declare them `__device__`-only,
    and clang rejects overloading a host `__device__` builtin. The CI install
    step guards those declarations/definitions/re-exports with
    `#if !defined(_MSC_VER)` before building (same approach as
    [gufo-org/gufo#775](https://github.com/gufo-org/gufo/pull/775)).
15. **The `rocm_sdk_core` Windows wheel DOES ship amdgcn device bitcode —
    but in a layout clang does not probe, and the Linux .deb substitute
    breaks hipLink.** Verified locally (2026-12-18): the core wheel carries
    71 TheRock Windows-built `.bc` files under
    `_rocm_sdk_core/lib/llvm/amdgcn/bitcode/` (hip.bc, ocml.bc, ockl.bc,
    oclc_*.bc, asanrtl.bc), but clang probes the resource-dir path
    `lib/llvm/lib/clang/<ver>/lib/amdgcn/bitcode/` instead, hence the
    earlier "cannot find ROCm device library" failures. Seeding that probe
    path from the Linux `rocm-device-libs` .deb got past the lookup but
    failed at hipLink: the Linux modules carry `wchar_size=4` (Linux ABI)
    while Windows-compiled user code emits `wchar_size=2` (MSVC `wchar_t`
    is 2 bytes) — `fatal error: cannot link module '': linking module flags
    'wchar_size': IDs have conflicting values: 'i32 4' ... 'i32 2'`
    (run 50317109436). `llvm-dis` on the core wheel's own hip.bc/ocml.bc
    confirms `!"wchar_size", i32 2` — they are ABI-matched to Windows. The
    CI install step now copies the core wheel's OWN bitcode into the probe
    path (the .deb is no longer used). With this fix the ENTIRE compile
    stage passes (run 50333466208: all three .obj files build, including
    `rasterizer_hip.hip` -> device code + hipLink).
16. **The AMD ROCm Windows torch `c10.lib` is missing the inherited
    `c10::ValueError` constructor export (known upstream bug) — resolved
    by building the extension with ROCm's `clang-cl.exe`.** Run
    50333466208 failed only at the final link:
    `LNK2001: unresolved external symbol "__declspec(dllimport) ...
    c10::ValueError::ValueError(c10::SourceLocation, std::string)"`
    (`__imp_??0ValueError@c10@@QEAA@USourceLocation@1@V?$basic_string@...`),
    then `LNK1120: 1 unresolved externals`. Root cause:
    [ROCm/TheRock#2733](https://github.com/ROCm/TheRock/issues/2733) /
    [llvm/llvm-project#174204](https://github.com/llvm/llvm-project/issues/174204)
    -- AMD builds its Windows PyTorch with ROCm's `clang-cl.exe`, and
    clang does not emit dllimport stubs for C++11 inheriting constructors
    (`class C10_API ValueError : public Error { using Error::Error; };` in
    `c10/util/Exception.h`) the way MSVC does, so clang-cl-built `c10.lib`
    lacks the ctor that `cl.exe`-compiled extension objects import.
    Verified locally (2026-12-18) against the exact CI wheel
    (`torch-2.9.1+rocm7.2.1-cp312-cp312-win_amd64.whl`): `llvm-nm` on
    `torch/lib/c10.lib` shows ONLY the copy+move `ValueError` ctors
    (`??0ValueError@c10@@QEAA@AEBV01@@Z`, `...$$QEAV01@@Z`) while the base
    `Error(SourceLocation, std::string)` ctor IS exported — exactly the
    dumpbin evidence in llvm#174204. No newer Windows wheel fixes it
    (repo.radeon.com tops out at rocm-rel-7.2.1; llvm#174204 still open).
    **Fix applied (AMD-official, per TheRock#2733 comments by jammm and
    TheRock's own `external-builds/pytorch/build_prod_wheels.py`):**
    compile the extension's host units with the `clang-cl.exe` that ships
    in `rocm_sdk_core` at `lib/llvm/bin/`, so the mangled-name ABI matches
    the torch libs by construction. CI changes: after `vcvarsall x64`,
    prepend `%HIP_PATH%\lib\llvm\bin` to `PATH`, set `CC=clang-cl`,
    `CXX=clang-cl`, `DISTUTILS_USE_SDK=1`; `ninja` must be on `PATH`
    because torch's `cpp_extension` only honours `CC`/`CXX` on the ninja
    path (distutils ignores them otherwise — pypa/setuptools#5117). The
    build step audits the verbose log to prove clang-cl (not `cl.exe`)
    compiled the host `.obj` units; Gate 1 additionally asserts the pyd
    does not import `??0ValueError@c10@@...`. `setup.py`
    (`_windows_host_flags`) keeps `/O2 /fp:precise` for `cl.exe` and
    appends `/clang:-ffp-contract=off` when `CXX`/`CC` is clang-cl /
    amdclang-cl, so host-side FMA contraction stays disabled for exact
    CPU/GPU parity (mirrors the device-side flag). Rejected alternatives:
    patching the installed `c10/util/Exception.h` (mutates the torch
    package; brittle across upgrades) and `-DC10_API=__declspec(dllexport)`
    extension flags (masks the broken import lib).

17. **Windows DLL discovery must not assume the package lives in
    site-packages** (CI runs 50393573595 / 50396057907 / 50398768136).
    The modular TheRock SDK ships `amdhip64_7.dll` under
    `_rocm_sdk_core/bin` in site-packages -- NOT in `torch/lib` -- so
    `_windows_dll_search_dirs()` originally derived the `_rocm_sdk_*`
    sibling root solely from `Path(__file__).parent.parent`. That fails
    whenever `custom_rasterizer_kernel` is imported from a repo checkout
    or editable install (Gate 3 pytest runs from the repo root), and the
    amdhip64 resolvability check then raised. Fix: derive candidate roots
    from BOTH `torch.__file__` and the package `__file__` (plus the
    importable `rocm_sdk` module root when present), deduplicated in
    order. Do NOT work around this by exporting `HIP_PATH`/`ROCM_PATH` in
    the CI step: run 50396057907 proved the exports leak into the
    env-isolation unit tests (10 failures) -- those tests now explicitly
    `delenv` all five SDK/CUDA env vars to stay hermetic.

18. **Gate 3 pytest must run against the BUILT wheel, not the repo
     checkout** (found auditing run 50405161462: `51 passed, 0 skipped` =
     `test_platform_win32.py` alone). Running pytest from the repo root
     imports the SOURCE-tree `custom_rasterizer_kernel`, whose `_C` import
     fails at init time on the runner (run 50405161462 logged a
     circular-import warning); `tests/conftest.py` then sets
     `collect_ignore = ["test_rasterizer.py"]` and the CPU rasterization
     cases never execute. `pkgutil.extend_path` does NOT save this: the
     source `__init__.py` raises during its own import, and extend_path
     only appends site-packages dirs that are already on `sys.path`
     (verified locally -- a "fake site-packages" simulation only "worked"
     because the repo root was on `sys.path`). Fix: `pip install --no-deps
     dist/*.whl`, then run pytest from a TEMP dir against an out-of-tree
     COPY of `tests/` with the repo root on `PYTHONPATH`, so
     `custom_rasterizer_kernel` resolves to the installed wheel's
     `__init__.py` + `_C.cp312-win_amd64.pyd` (mirrors the proven Gate 2
     clean-room import) while `test_platform_win32.py`'s `REPO_ROOT`
     (= `Path(__file__).parents[1]`, i.e. the temp dir) still finds
     `setup.py` via the copied `tests/` layout. Same class of bug fixed
     in `scripts/verify_windows_gpu.ps1`: it masked
     `HIP/ROCR/CUDA_VISIBLE_DEVICES` before running pytest, forcing the 5
     GPU parity tests to skip while asserting "0 skipped" -- the GPU must
     stay visible for that gate (the script now runs ONLY
     `pytest tests/test_rasterizer.py` -- 12 passed, 0 skipped: 7 CPU
     rasterizer + 5 HIP parity; test_platform_win32.py is CI-side Gate 3
     territory, not on-hardware parity, so including it would inflate the
     expected count to 63 and mix concerns).

## Host facts affecting later phases

- ROCm metadata: `7.1.1`; `hipcc`: `7.1.52801-9999` (Clang 21.1.8).
- `/dev/kfd` and `/dev/dri` are absent in the current execution environment, so
  `rocminfo` cannot enumerate a GPU.
- System Python is 3.14.4 and has no `torch` installed.
- Docker CLI 29.9.2 is present, but the current user cannot access the Docker
  daemon socket.

These are execution blockers for real GPU compilation/tests and Docker wheel
validation, not results to be filled in or simulated.
