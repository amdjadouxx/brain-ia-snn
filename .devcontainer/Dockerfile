FROM mcr.microsoft.com/devcontainers/python:3.11

ARG USERNAME=vscode
ARG USER_UID=1000
ARG USER_GID=$USER_UID

# System deps: git (graphify hooks), build tools, ripgrep, fzf, ast-grep
RUN apt-get update && apt-get install -y --no-install-recommends \
        git \
        curl \
        wget \
        ripgrep \
        fzf \
        tmux \
        iptables \
        ipset \
        build-essential \
    && rm -rf /var/lib/apt/lists/*

# ast-grep for AST-based code search
RUN curl -fsSL https://github.com/ast-grep/ast-grep/releases/latest/download/app-x86_64-unknown-linux-gnu.tar.gz \
    | tar -xz -C /usr/local/bin/ 2>/dev/null || true

# Configure git defaults (required by graphify hook install)
RUN git config --global user.email "dev@brain-ia" && \
    git config --global user.name "brain-ia-proj" && \
    git config --global init.defaultBranch main

# Python 3.11 is provided by the base image
# Install ML stack system deps (for matplotlib backends)
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 \
        libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

COPY .devcontainer/post_install.py /opt/post_install.py

USER $USERNAME
