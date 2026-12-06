IMAGE ?= yubi-illiquid-valuation:1.0.0
PYTHON ?= python3
OUT ?= artifacts
export PYTHONPATH := src
export PYTHONHASHSEED := 0

.PHONY: help install lock run run-small test bench serve docker-build docker-run docker-test docker-serve clean

help: ## list targets
	@grep -E "^[a-z-]+:.*##" $(MAKEFILE_LIST) | awk -F ":.*## " "{printf \"  %-14s %s\n\", \$$1, \$$2}"

install: ## install the hash-locked dependency set into the current environment
	$(PYTHON) -m pip install --require-hashes --no-deps -r requirements.lock

lock: ## re-resolve requirements.in -> requirements.lock (with hashes)
	$(PYTHON) -m piptools compile --generate-hashes --strip-extras --allow-unsafe --no-header -o requirements.lock requirements.in

run: ## end-to-end: simulate, train, calibrate, evaluate, stress, audit, benchmark
	$(PYTHON) -m illiquid_valuation run --out $(OUT)

run-small: ## same pipeline on a reduced configuration (~10 s)
	$(PYTHON) -m illiquid_valuation run --small --out $(OUT)

test: ## unit + property + adversarial + invariant + end-to-end tests
	$(PYTHON) -m pytest tests

bench: ## latency / throughput benchmarks only
	$(PYTHON) -m illiquid_valuation bench

serve: ## REST API on :8000 (docs at /docs)
	$(PYTHON) -m illiquid_valuation serve --host 0.0.0.0 --port 8000

docker-build: ## build the pinned production image
	docker build -t $(IMAGE) .

docker-run: docker-build ## ONE COMMAND: build + run the full routine in the container (reports -> ./artifacts)
	mkdir -p $(OUT)
	docker run --rm --network none --user "$$(id -u):$$(id -g)" -v "$(CURDIR)/$(OUT):/app/artifacts" $(IMAGE)

docker-test: docker-build ## run the test-suite inside the container
	docker run --rm --network none --entrypoint python $(IMAGE) -m pytest tests

docker-serve: docker-build ## serve the API from the container
	docker run --rm -p 8000:8000 $(IMAGE) serve --host 0.0.0.0 --port 8000

clean: ## remove generated artefacts
	rm -rf $(OUT) .pytest_cache .hypothesis
