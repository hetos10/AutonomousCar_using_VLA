#!/usr/bin/env bash
# Build and push the Module 1 image to Docker Hub.
#   docker login                                   # once
#   docker/publish.sh <dockerhub-user> [version] [--with-checkpoint checkpoints/<run>/best.pt]
# Pushes <user>/my-vla-module1:<version> and :latest. With --with-checkpoint a second image
# <user>/my-vla-module1:<version>-weights additionally contains that trained checkpoint (for evaluation/inference without mounts).
set -euo pipefail
cd "$(dirname "$0")/.."
USER_NAME="${1:?usage: publish.sh <dockerhub-user> [version] [--with-checkpoint path]}"; shift
VERSION="${1:-$(git describe --tags --always --dirty 2>/dev/null || echo dev)}"; [ $# -gt 0 ] && shift || true
CKPT=""
if [ "${1:-}" = "--with-checkpoint" ]; then CKPT="${2:?path to checkpoint}"; fi
IMG="${USER_NAME}/my-vla-module1"

if git status --porcelain 2>/dev/null | grep -q .; then echo "WARNING: uncommitted changes - the image will not match a git commit"; fi
docker build -t "${IMG}:${VERSION}" -t "${IMG}:latest" \
  --build-arg UID="$(id -u)" --build-arg GID="$(id -g)" \
  --label org.opencontainers.image.revision="$(git rev-parse HEAD 2>/dev/null || echo unknown)" .
docker run --rm "${IMG}:${VERSION}" test -q          # never push an image whose tests fail
docker push "${IMG}:${VERSION}"; docker push "${IMG}:latest"

if [ -n "${CKPT}" ]; then
  tmp="$(mktemp -d)"; cp "${CKPT}" "${tmp}/best.pt"
  printf 'FROM %s:%s\nCOPY --chown=vla:vla best.pt /workspace/my_vla_model/checkpoints/release/best.pt\n' "${IMG}" "${VERSION}" > "${tmp}/Dockerfile"
  docker build -t "${IMG}:${VERSION}-weights" "${tmp}" && docker push "${IMG}:${VERSION}-weights"
  rm -rf "${tmp}"
fi
echo "pushed ${IMG}:${VERSION}"
