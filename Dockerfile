# Build and install the custom_rasterizer_kernel ROCm extension on top of an
# official ROCm PyTorch image. The verified testbed stack is ROCm 10.2.0 /
# Ubuntu 24.04 / Python 3.12 / PyTorch 2.15.0.
FROM rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0

# Portable wheel targets (override with --build-arg PYTORCH_ROCM_ARCH=...).
ENV PYTORCH_ROCM_ARCH="gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201"
ENV PYTORCH_HIP_ALLOC_CONF="expandable_segments:True"

WORKDIR /workspace

# Copy the repository and build the wheel with build isolation disabled so
# the build sees the installed torch.
COPY . /workspace/custom-rasterizer-rocm

RUN python3 -m pip wheel --no-build-isolation \
        /workspace/custom-rasterizer-rocm -w /tmp/dist && \
    python3 -m pip install --no-deps /tmp/dist/*.whl && \
    rm -rf /tmp/dist

WORKDIR /workspace
CMD ["python3", "-c", "import custom_rasterizer_kernel; print(custom_rasterizer_kernel.__extension_file__)"]
