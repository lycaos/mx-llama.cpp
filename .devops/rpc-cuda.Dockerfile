ARG UBUNTU_VERSION=24.04
ARG CUDA_VERSION=12.8.1
ARG BASE_CUDA_DEV_CONTAINER=docker.io/nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION}
ARG BASE_CUDA_RUN_CONTAINER=docker.io/nvidia/cuda:${CUDA_VERSION}-runtime-ubuntu${UBUNTU_VERSION}

FROM ${BASE_CUDA_DEV_CONTAINER} AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        libgomp1 \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

ARG BUILD_JOBS=""

RUN cmake -S . -B build \
      -DCMAKE_BUILD_TYPE=Release \
      -DGGML_CUDA=ON \
      -DGGML_RPC=ON \
      -DGGML_RPC_RDMA=OFF \
      -DGGML_NATIVE=OFF \
      -DCMAKE_CUDA_ARCHITECTURES=120 \
      -DLLAMA_BUILD_TESTS=OFF \
      -DLLAMA_BUILD_EXAMPLES=OFF \
      -DLLAMA_BUILD_SERVER=OFF \
      -DLLAMA_OPENSSL=OFF \
      -DCMAKE_EXE_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
      -DCMAKE_SHARED_LINKER_FLAGS="-Wl,--allow-shlib-undefined" \
    && cmake --build build --target ggml-rpc-server --config Release -j"${BUILD_JOBS:-$(nproc)}" \
    && mkdir -p /opt/rpc-install/bin /opt/rpc-install/lib \
    && cp build/bin/ggml-rpc-server /opt/rpc-install/bin/ \
    && find build -name "libggml*.so*" -exec cp -P {} /opt/rpc-install/lib/ \;

FROM ${BASE_CUDA_RUN_CONTAINER}

ARG GIT_COMMIT=rpc-cuda
ARG GIT_COMMIT_FULL=rpc-cuda
ARG GIT_BRANCH=gfx906
ARG BUILT_AT=""
LABEL org.opencontainers.image.source="https://github.com/lycaos/mx-llama.cpp" \
      org.opencontainers.image.title="mx-llama.cpp-rpc-cuda" \
      org.opencontainers.image.description="ggml-rpc-server built from lycaos/mx-llama.cpp for CUDA sm_120 (RTX 5060 Ti)" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      built.at="${BUILT_AT}" \
      com.mxxm.git-branch="${GIT_BRANCH}" \
      upstream.commit="${GIT_COMMIT_FULL}" \
      upstream.repo="https://github.com/lycaos/mx-llama.cpp.git"

RUN apt-get update && apt-get install -y --no-install-recommends \
        libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV LD_LIBRARY_PATH=/usr/local/nvidia/lib64:/usr/local/nvidia/lib:/usr/local/lib:${LD_LIBRARY_PATH}

COPY --from=build /opt/rpc-install/bin/ggml-rpc-server /usr/local/bin/ggml-rpc-server
COPY --from=build /opt/rpc-install/lib/ /usr/local/lib/

RUN ldconfig

ENTRYPOINT ["/usr/local/bin/ggml-rpc-server"]
