FROM debian:bullseye-20241111-slim

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        age \
        bash \
        build-essential \
        ca-certificates \
        curl \
        git \
        libavformat-dev \
        libwebp-dev \
        pkg-config \
        sudo \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# create user with assumed permissions for vs code use
RUN useradd -m -s /bin/bash slugbot \
    && echo "slugbot ALL=(all) NOPASWD:ALL" > /etc/sudoers.d/slugbot \
    && chmod 0440 /etc/sudoers.d/slugbot

USER slugbot
WORKDIR /home/slugbot/

RUN mkdir -p /home/slugbot/.local/opt/ \
    # install conda
    && curl -fsSL https://repo.anaconda.com/miniconda/Miniconda3-latest-Linux-x86_64.sh -o /tmp/install-conda.sh \
    && echo "53a86109463cfd70ba7acab396d416e623012914eee004729e1ecd6fe94e8c69  /tmp/install-conda.sh" | sha256sum -c - \
    && chmod u+x /tmp/install-conda.sh \
    && /tmp/install-conda.sh -b -p /home/slugbot/.local/opt/conda \
    && rm /tmp/install-conda.sh \
    # install uv
    && curl -fsSL https://github.com/astral-sh/uv/releases/download/0.7.13/uv-installer.sh -o /tmp/install-uv.sh \
    && echo "1bd6dcfae3377079ed9ebeb47cc814b0a9b6f42a81089e97de49cd26f7b9d2d2  /tmp/install-uv.sh" | sha256sum -c - \
    && chmod u+x /tmp/install-uv.sh \
    && /tmp/install-uv.sh \
    && rm /tmp/install-uv.sh \
    # install go
    && curl -fsSL "https://go.dev/dl/go1.24.1.linux-amd64.tar.gz" -o /tmp/go.tar.gz \
    && echo "cb2396bae64183cdccf81a9a6df0aea3bce9511fc21469fb89a0c00470088073  /tmp/go.tar.gz" | sha256sum -c - \
    && tar -C /home/slugbot/.local/opt -xzf /tmp/go.tar.gz \
    && rm /tmp/go.tar.gz

ENV PATH="/home/slugbot/.local/opt/conda/bin:$PATH"
ENV PATH="/home/slugbot/.local/opt/go/bin:${PATH}"

# a layer for some quality-of-life stuff
RUN echo "alias ll='ls -al'" >> /home/slugbot/.bashrc
