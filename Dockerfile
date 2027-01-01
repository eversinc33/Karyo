# ---- Builder Stage ----
FROM ubuntu:24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    curl \
    g++ \
    git \
    libgmp-dev \
    libgtest-dev \
    libmpfr-dev \
    libsqlite3-dev \
    libunicorn-dev \
    libzstd-dev \
    libzydis-dev \
    llvm-19-dev \
    meson \
    ninja-build \
    pkg-config \
    python3 \
    python3-dev \
    python3-pip \
    && rm -rf /var/lib/apt/lists/* \
    && pip3 install --no-cache-dir --break-system-packages nanobind

# Install LIEF C++ SDK
RUN mkdir -p /opt/lief \
    && curl -fsSL https://github.com/lief-project/LIEF/releases/download/0.17.1/LIEF-0.17.1-Linux-x86_64.tar.gz \
       | tar -xz --strip-components=1 -C /opt/lief

# Build & install Bitwuzla shared library
COPY devtools/install-bitwuzla.sh /tmp/install-bitwuzla.sh
RUN bash /tmp/install-bitwuzla.sh /opt/bitwuzla && rm -f /tmp/install-bitwuzla.sh

# Install Unicorn 2.1.4 (Ubuntu 24.04 ships 2.0.1 which lacks rdrand & PC-sync fixes required by Karyo v0.3.0)
RUN apt-get update && apt-get install -y --no-install-recommends p7zip-full \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/unicorn \
    && curl -fsSL https://github.com/unicorn-engine/unicorn/releases/download/2.1.4/ubuntu-cmake-shared-x64.7z -o /tmp/unicorn.7z \
    && 7z x /tmp/unicorn.7z -o/opt/unicorn 'include/*' 'lib/*' -y >/dev/null \
    && rm -f /tmp/unicorn.7z \
    && cp -a /opt/unicorn/lib/libunicorn.so* /usr/local/lib/ \
    && ldconfig

WORKDIR /opt/karyo
COPY . /opt/karyo

RUN cmake -B /opt/karyo/build -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DLLVM_DIR=/usr/lib/llvm-19/cmake \
      -DLIEF_DIR=/opt/lief/lib/cmake/LIEF \
    && cmake --build /opt/karyo/build -j"$(nproc)" \
    && ctest --test-dir /opt/karyo/build --output-on-failure

# ---- Runtime Stage (includes g++ & llvm-19-dev for compiling native LLVM pass plugins) ----
FROM ubuntu:24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    g++ \
    libgmp10 \
    libllvm19 \
    libmpfr6 \
    libsqlite3-0 \
    libunicorn2t64 \
    libzstd1 \
    libzydis4.0t64 \
    llvm-19-dev \
    python3 \
    python3-pytest \
    python3-setuptools \
    python3-unicorn \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /opt/bitwuzla/lib /opt/bitwuzla/lib
COPY --from=builder /opt/unicorn/lib/libunicorn.so* /usr/local/lib/
RUN ldconfig
COPY --from=builder /opt/karyo/build/python /opt/karyo/build/python
COPY --from=builder /opt/karyo/python /opt/karyo/python
COPY --from=builder /opt/karyo/third_party/sleigh/specs /opt/karyo/third_party/sleigh/specs
COPY --from=builder /opt/karyo/examples /opt/karyo/examples
COPY --from=builder /opt/karyo/tests/python /opt/karyo/tests/python
COPY --from=builder /opt/karyo/pyproject.toml /opt/karyo/pyproject.toml

ENV PYTHONPATH="/opt/karyo/build/python:/opt/karyo/python"
ENV PATH="/usr/local/bin:${PATH}"

# Mount your host analysis directory at /work so samples, scripts, patched PEs,
# and transactional *.karyo SQLite workspaces persist across ephemeral runs.
WORKDIR /work

CMD ["python3"]
