BUILD ?= build
JOBS  ?= $(shell nproc)

.PHONY: all configure build clean check check-e2e align fixtures dist mutate

all: build

configure:
	cmake -B $(BUILD) -DCMAKE_BUILD_TYPE=Release

build: configure
	cmake --build $(BUILD) -j$(JOBS)

clean:
	rm -rf $(BUILD)

# Unit + integration tests (CPU and GPU). Output goes to a file: piping make's
# output through head/tail kills it with SIGPIPE and hides the real exit code.
check: build
	ctest --test-dir $(BUILD) --output-on-failure > /tmp/draw_check.log 2>&1 || \
		{ cat /tmp/draw_check.log; exit 1; }
	@tail -20 /tmp/draw_check.log

check-e2e: build
	DRAW_E2E=1 ctest --test-dir $(BUILD) -L e2e --output-on-failure > /tmp/draw_e2e.log 2>&1 || \
		{ cat /tmp/draw_e2e.log; exit 1; }
	@tail -30 /tmp/draw_e2e.log

# Regenerate every numeric fixture from the real ComfyUI weights (cold start).
fixtures:
	tools/make-txt2img-workflow.py
	tools/align/dump_weights.py
	tools/align/dump_quant.py
	tools/align/dump_ops.py
	tools/align/dump_tokens.py
	tools/align/dump_te.py
	tools/align/dump_dit.py
	tools/align/dump_sample.py

# Layer-by-layer comparison of draw dump vs the python reference dumps.
align: build
	tools/align/compare.py

dist: build
	tools/make-dist.sh

mutate:
	@echo "diff-mode mutation test: see gbot CLAUDE.md; run after git add"
