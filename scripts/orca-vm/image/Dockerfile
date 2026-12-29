FROM node:22-bookworm-slim AS agent
RUN npm install --global --include=optional @anthropic-ai/claude-code@2.1.358 && claude --version

FROM mcr.microsoft.com/playwright/python:v1.66.1-noble@sha256:1d5f6a9023d01cfbde83df74ac04bd7993bdde2ca3533ae78d1d06db8a2bc9f2
COPY --from=agent /usr/local/ /usr/local/
RUN apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        ca-certificates curl git gh openssh-server python3-venv \
    && for algorithm in rsa ecdsa ed25519; do \
        rm -f "/etc/ssh/ssh_host_${algorithm}_key" "/etc/ssh/ssh_host_${algorithm}_key.pub"; \
    done \
    && mkdir -p /run/sshd && useradd --create-home --home-dir /workspace --shell /bin/bash orca \
    && claude --version && python --version && gh --version

# The headless distribution provides the CLI. The SSH recipe never starts orca serve.
ARG TARGETARCH
RUN set -eu; \
    case "$TARGETARCH" in \
      amd64) arch=x64; sha=cf2a0f3e9558d408edea9c9b92b0e8057b7c352d1dd7e137cd211e037c028dd7 ;; \
      arm64) arch=arm64; sha=0b3a1bc709596e1cf2fcb34854b3fb2509b03a0cdf76bf7cd5e7314c5cfa530b ;; \
      *) echo "Unsupported platform $TARGETARCH" >&2; exit 1 ;; \
    esac; \
    curl -fsSL --retry 3 "https://github.com/stablyai/orca/releases/download/v1.4.327/orca-server-linux-$arch.tar.gz" -o /tmp/orca.tar.gz; \
    echo "$sha  /tmp/orca.tar.gz" | sha256sum -c -; \
    mkdir /opt/orca-server; \
    tar -xzf /tmp/orca.tar.gz -C /opt/orca-server --strip-components=1; \
    rm /tmp/orca.tar.gz; \
    ln -s /opt/orca-server/bin/orca-ide /usr/local/bin/orca-ide

COPY --chmod=755 entrypoint.sh /usr/local/bin/orca-docker-ssh-entrypoint
COPY --chmod=755 checkout.sh /usr/local/bin/orca-checkout
WORKDIR /workspace
ENTRYPOINT ["/usr/local/bin/orca-docker-ssh-entrypoint"]
