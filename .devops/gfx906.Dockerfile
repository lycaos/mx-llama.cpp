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

RUN HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
    cmake -S . -B build \
      -DCMAKE_INSTALL_PREFIX=/opt/llama-install \
      -DGGML_HIP=ON \
      -DGGML_HIP_GRAPHS=ON \
      -DGGML_HIP_RCCL=ON \
      -DLLAMA_OPENSSL=ON \
      -DLLAMA_BUILD_TESTS=OFF \
      -DAMDGPU_TARGETS=gfx906 \
      -DCMAKE_BUILD_TYPE=Release \
      -DHIP_COMPILER=clang \
      -DCMAKE_CXX_FLAGS="-O3 -Wno-unused-command-line-argument" \
    && cmake --build build --config Release -j"$(nproc)" \
    && cmake --install build

FROM ${MXXM_RUNTIME_IMAGE}

ARG GIT_COMMIT=qwen4-gfx906
LABEL org.opencontainers.image.revision=${GIT_COMMIT} \
      com.mxxm.git-branch="qwen4-gfx906"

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
