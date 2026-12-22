ARG ROCM_BUILDER_IMAGE=docker.io/mixa3607/rocm-gfx906:7.2.1-complete
ARG MXXM_RUNTIME_IMAGE=docker.io/mxxm/mx-llama.cpp:gfx906

FROM ${ROCM_BUILDER_IMAGE} AS build

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        git \
        libssl-dev \
        curl \
        ca-certificates \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY . /src

ENV HF_UI_VERSION=b12500
ARG BUILD_JOBS=""

RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build \
      -DCMAKE_INSTALL_PREFIX=/opt/llama-install \
      -DGGML_HIP=ON \
      -DGGML_HIP_GRAPHS=ON \
      -DGGML_HIP_RCCL=ON \
      -DGGML_RPC=ON \
      -DGGML_RPC_RDMA=OFF \
      -DGGML_NATIVE=OFF \
      -DLLAMA_OPENSSL=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DAMDGPU_TARGETS=gfx906 \
      -DCMAKE_BUILD_TYPE=Release \
      -DHIP_COMPILER=clang \
      -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" \
    && cmake --build build --config Release -j"${BUILD_JOBS:-$(nproc)}" \
    && cmake --install build

FROM ${MXXM_RUNTIME_IMAGE}

ARG GIT_COMMIT=gfx906
ARG GIT_COMMIT_FULL=gfx906
ARG GIT_BRANCH=gfx906
ARG BUILT_AT=""
LABEL org.opencontainers.image.source="https://github.com/lycaos/mx-llama.cpp" \
      org.opencontainers.image.title="mx-llama.cpp" \
      org.opencontainers.image.description="Performance-tuned llama.cpp for AMD gfx906 (MI50/MI60), multi-GPU -tps + Qwen4 & LLAMA_PLE_SHARD Q8_0 fix" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.revision="${GIT_COMMIT}" \
      built.at="${BUILT_AT}" \
      com.mxxm.git-branch="${GIT_BRANCH}" \
      mxxm.base.commit="557a6068f4c5c8fb0ba9982d2a912eeeb2dcaa08" \
      upstream.commit="${GIT_COMMIT_FULL}" \
      upstream.repo="https://github.com/lycaos/mx-llama.cpp.git"

RUN rm -f /usr/local/bin/llama-* \
          /usr/local/lib/libggml* \
          /usr/local/lib/libllama* \
          /usr/local/lib/libmtmd* \
    && ([ -e /opt/rocm-7.2.1 ] || ln -s /opt/rocm /opt/rocm-7.2.1)

COPY --from=build \
    /opt/llama-install/bin/llama-server \
    /opt/llama-install/bin/llama-bench \
    /opt/llama-install/bin/llama-cli \
    /opt/llama-install/bin/llama-completion \
    /opt/llama-install/bin/llama-perplexity \
    /opt/llama-install/bin/llama-mtmd-cli \
    /usr/local/bin/

COPY --from=build /opt/llama-install/lib/ /usr/local/lib/

RUN ldconfig
