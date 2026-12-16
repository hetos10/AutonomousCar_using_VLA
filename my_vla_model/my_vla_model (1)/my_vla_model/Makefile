# Convenience wrappers around docker compose. SERVICE=gpu (default) or SERVICE=cpu.
SERVICE ?= gpu
RUN = mkdir -p raw_dataset data checkpoints results && UID=$$(id -u) GID=$$(id -g) docker compose run --rm $(SERVICE)

# Code lives in src/, so a local (non-Docker) run needs MY_VLA_ROOT pointing at this folder.
export MY_VLA_ROOT := $(CURDIR)

.PHONY: test-local build test smoke gpu-check shell train tensorboard clean-results
test-local:   ; pip install --no-deps -e . && python -m pytest
build:        ; UID=$$(id -u) GID=$$(id -g) docker compose build $(SERVICE)
test:         ; $(RUN) test
smoke:        ; $(RUN) smoke
gpu-check:    ; $(RUN) gpu-check
shell:        ; $(RUN) shell
train:        ; $(RUN) train $(ARGS)
tensorboard:  ; UID=$$(id -u) GID=$$(id -g) docker compose run --rm --service-ports $(SERVICE) tensorboard
clean-results:; rm -rf results/*
