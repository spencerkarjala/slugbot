FROM debian:bullseye-20241111-slim

RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bash \
        ca-certificates \
        curl \
        git \
        sudo \
        xz-utils \
    && rm -rf /var/lib/apt/lists/*

# create user with assumed permissions for vs code use
RUN useradd -m -s /bin/bash vscode && \
    echo "vscode ALL=(all) NOPASWD:ALL" > /etc/sudoers.d/vscode && \
    chmod 0440 /etc/sudoers.d/vscode

# init nix store for persistent mounting later
RUN mkdir /nix && chmod 1775 /nix && chown -R vscode /nix

USER vscode
WORKDIR /home/vscode/

# install nix
RUN curl -L https://nixos.org/nix/install -o install-nix.sh && \
    bash install-nix.sh --no-daemon && \
    rm install-nix.sh

# automatically load nix shells when interactive shells are opened, and enable flakes
RUN echo ". /home/vscode/.nix-profile/etc/profile.d/nix.sh" >> /home/vscode/.bashrc \
    && mkdir -p /home/vscode/.config/nix \
    && echo "experimental-features = nix-command flakes" > /home/vscode/.config/nix/nix.conf

# set up some environment variables for nix in non-login shells
ENV USER=vscode
ENV HOME=/home/vscode
ENV PATH=/home/vscode/.nix-profile/bin:${PATH}
