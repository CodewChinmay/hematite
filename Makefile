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
	awk '/^```blood$$/{code=1; next} /^```$$/{code=0} code' skills/hematite/SKILL.md | sed 's/^namespace demo$$/namespace examples.predict/' | diff -u examples/predict.blood -
	blood build --frozen examples.predict.main -o build/predict
	./build/predict
	blood build --frozen examples.main -o build/center
	./build/center
	blood build --frozen examples.views.main -o build/views
	./build/views
	blood build --frozen examples.nearest.main -o build/nearest
	./build/nearest
	blood build --frozen native_example.main -o build/native
	./build/native

compare: | build
	blood build --frozen validation.main -o build/validate
	$(PYTHON) validation/compare.py --rounds $(ROUNDS)
	$(PYTHON) validation/compare.py --grid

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
	grep view_escapes check.log; \
	cp "$$root/validation/alias.blood.txt" escape.blood; \
	if blood check >check.log 2>&1; then echo "aliased output was accepted"; exit 1; fi; \
	grep call_aliases check.log

.PHONY: benchmark
benchmark: | build
	blood build --frozen benchmarks.main -o build/measure
	$(PYTHON) benchmarks/run.py
