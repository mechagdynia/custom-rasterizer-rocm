# syntax=docker/dockerfile:1.7

ARG BASE_IMAGE=rocm/pytorch:rocm10.2.0_ubuntu24.04_py3.12_pytorch_release_2.15.0@sha256:fe66c7b7b2d746d028471685eab44b399c8a31b89a66bf5ca6c6473cd5432fb1
FROM ${BASE_IMAGE}

ARG PYTORCH_ROCM_ARCH=gfx1201
ENV PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_NO_CACHE_DIR=1 \
    PYTORCH_ROCM_ARCH=${PYTORCH_ROCM_ARCH} \
    PYTHONUNBUFFERED=1

COPY benchmarks/comfyui/comfyui-requirements.txt /tmp/comfyui-requirements.txt
RUN python3 -m pip install -r /tmp/comfyui-requirements.txt

# Cache-buster: this ARG is not referenced by any instruction, so changing it
# (the verify script passes the current epoch seconds) invalidates this layer
# and every layer below it, while everything ABOVE it - including the expensive
# comfyui-requirements pip install - stays cached.  This replaces the old
# full --no-cache build (~10 min) with a ~1 min rebuild.
ARG SOURCE_CACHE_BUSTER=0

COPY . /opt/custom-rasterizer-rocm
RUN python3 -m pip install --no-build-isolation /opt/custom-rasterizer-rocm \
    && cd /opt/custom-rasterizer-rocm/benchmarks/baselines/upstream_hipified \
    && python3 setup.py bdist_wheel --dist-dir /tmp/upstream-wheel \
    && python3 -m pip install /tmp/upstream-wheel/*.whl \
    && rm -rf /tmp/upstream-wheel /opt/custom-rasterizer-rocm/build

WORKDIR /workspace/ComfyUI
EXPOSE 8188

CMD ["python3", "/workspace/ComfyUI/main.py", "--base-directory", "/workspace/runtime", "--listen", "0.0.0.0", "--port", "8188", "--offline", "--lowvram", "--disable-pinned-memory", "--disable-all-custom-nodes", "--whitelist-custom-nodes", "rasterizer_benchmark"]
