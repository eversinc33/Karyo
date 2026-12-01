FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    cmake \
    curl \
    g++ \
    libgtest-dev \
    libsqlite3-dev \
    libunicorn-dev \
    libz3-dev \
    libzstd-dev \
    libzydis-dev \
    llvm-19-dev \
    ninja-build \
    pkg-config \
    python3 \
    python3-dev \
    python3-pytest \
    python3-setuptools \
    python3-unicorn \
    && rm -rf /var/lib/apt/lists/*

# Install LIEF C++ SDK
RUN mkdir -p /opt/lief \
    && curl -fsSL https://github.com/lief-project/LIEF/releases/download/0.17.1/LIEF-0.17.1-Linux-x86_64.tar.gz \
       | tar -xz --strip-components=1 -C /opt/lief

WORKDIR /opt/karyo
COPY . /opt/karyo

RUN cmake -B /opt/karyo/build -G Ninja \
      -DCMAKE_BUILD_TYPE=RelWithDebInfo \
      -DLLVM_DIR=/usr/lib/llvm-19/cmake \
      -DLIEF_DIR=/opt/lief/lib/cmake/LIEF \
    && cmake --build /opt/karyo/build -j"$(nproc)" \
    && install -m 0755 /opt/karyo/build/karyo-cli /usr/local/bin/karyo-cli \
    && printf '#!/bin/sh\nexec python3 -m karyo "$@"\n' > /usr/local/bin/karyo \
    && chmod 0755 /usr/local/bin/karyo

ENV PYTHONPATH="/opt/karyo/build/python:/opt/karyo/python"
ENV PATH="/usr/local/bin:${PATH}"

# Mount your host analysis directory at /work so samples, scripts, patched PEs,
# and transactional *.karyo SQLite workspaces persist across ephemeral runs.
WORKDIR /work

CMD ["python3", "-m", "karyo", "--help"]
