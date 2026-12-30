.PHONY: verify check examples compare consumer

PYTHON ?= python3
SEEDS ?= 256
ROUNDS ?= 128

verify: check examples compare consumer

check:
	blood check --frozen
	blood lint --frozen
	blood test --frozen
	blood test --release --frozen
	blood test --engine native --guard --frozen
	blood test --release --seeds $(SEEDS) --frozen

build:
	mkdir -p build

examples: | build
	awk '/^```blood$$/{code=1; next} /^```$$/{code=0} code' README.md | diff -u examples/main.blood -
	blood build --frozen examples.main -o build/center
	./build/center

compare: | build
	blood build --frozen validation.main -o build/validate
	$(PYTHON) validation/compare.py --rounds $(ROUNDS)

# Isolated downstream consumer, including a deliberate compile failure.
# Only files in an ephemeral directory are changed by the negative test.
consumer:
	@set -eu; root=$$PWD; revision=$$(git rev-parse HEAD); \
	tmp=$$(mktemp -d); trap 'rm -rf "$$tmp"' EXIT; cd "$$tmp"; \
	blood new consumer; cd consumer; \
	blood pkg add "file://$$root" --rev "$$revision" --name hematite; \
	blood pkg add blas; \
	sed 's/namespace examples/namespace consumer/' "$$root/examples/main.blood" > main.blood; \
	blood run --release; \
	cp "$$root/validation/escape.blood.txt" escape.blood; \
	if blood check >check.log 2>&1; then echo "dangling view was accepted"; exit 1; fi; \
	grep view_escapes check.log
