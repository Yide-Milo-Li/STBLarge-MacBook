# syntax=docker/dockerfile:1
# STBLarge on a DGX Spark (arm64, CUDA 13). See docs/docker.md.
# Build, in the repository's directory: docker build -f docker/Dockerfile -t stblarge .
ARG CUDA_VERSION=13.0.3

# ---- build: the engine library, the converters, the Python package
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu24.04 AS build
# sm_121: DGX Spark (GB10). No GPU is visible during docker build, so it is set here.
ARG ARCH=sm_121
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends g++ make python3 python3-venv
# cuBLAS for the image you run: this toolkit's, the version the library is built against. The links stay links.
RUN mkdir /opt/cublas && cp -P /usr/local/cuda/lib64/libcublas.so.* /usr/local/cuda/lib64/libcublasLt.so.* /opt/cublas/
WORKDIR /opt/stblarge
COPY . .
# The library links libcuda; at build time that is the toolkit's stub, at run time the driver's.
ENV LIBRARY_PATH=/usr/local/cuda/lib64/stubs
RUN make -C stbl ARCH=${ARCH} libstbl.so entconv f12conv f12resconv entxconv
# The image groups that need only Pillow. NemoChonk-Nano's, mistral-images, also needs OpenCV and is not installed.
RUN python3 -m venv /opt/venv && \
    /opt/venv/bin/pip install --no-cache-dir -e '.[qwen-images,hy4-images,glm-images,ds-images,inkling-images]'
# The converters record the source revision; the image has no .git, so pass it:
#   docker build -f docker/Dockerfile --build-arg STBL_REVISION=$(git rev-parse --short=12 HEAD) -t stblarge .
ARG STBL_REVISION=
RUN echo "${STBL_REVISION}" > stbl/REVISION

# ---- run: no compiler; the CUDA runtime is linked into libstbl.so, cuBLAS comes from the build stage, the driver from the host
FROM nvidia/cuda:${CUDA_VERSION}-base-ubuntu24.04
# make: stblarge checks the converters are built before it converts (they are, so it compiles nothing).
RUN --mount=type=cache,target=/var/lib/apt/lists,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends python3 make
# cuBLAS, which the engine opens when it needs it: for images on DeepSeek-V4.1 and for --prefill fast.
COPY --from=build /opt/cublas/ /usr/local/lib/
RUN ldconfig
COPY --from=build /opt/stblarge /opt/stblarge
COPY --from=build /opt/venv /opt/venv
# Run with --user "$(id -u):$(id -g)" so that files written to the mounts stay yours.
RUN mkdir -p /home/stbl/.cache /home/stbl/.local/state /home/stbl/models && chmod -R 1777 /home/stbl
ENV HOME=/home/stbl PATH=/opt/venv/bin:$PATH
USER 1000:1000
WORKDIR /home/stbl
EXPOSE 8008
ENTRYPOINT ["stblarge"]
CMD ["--help"]
