"""Shared test configuration: skip kernel-dependent modules on CPU-only hosts.

tests/test_rasterizer.py exercises the compiled custom_rasterizer_kernel
extension. On a build host without hipcc/nvcc (or with
CUSTOM_RASTERIZER_SKIP_NATIVE=1) setup.py installs the package without the
_C extension and custom_rasterizer_kernel.__extension_file__ is None;
importing the test module would then fail. Declaring the file in the
test-directory collect_ignore makes pytest skip collection of it entirely.
"""

from __future__ import annotations

import custom_rasterizer_kernel

if custom_rasterizer_kernel.__extension_file__ is None:
    collect_ignore = ["test_rasterizer.py"]