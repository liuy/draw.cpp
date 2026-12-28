BUILD ?= build
JOBS  ?= $(shell nproc)

.PHONY: all configure build clean check check-e2e check-mem align fixtures bench mutate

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

# Memory-safety gate for the fused kernels: compute-sanitizer memcheck over the quant
# suite. PYTORCH_NO_CUDA_MEMORY_CACHING=1 is load-bearing - the caching allocator
# suballocates from big cudaMalloc blocks, so an out-of-bounds write landing in the
# block's slack is invisible to the sanitizer AND to the bit-level tests (they only
# compare the in-bounds bytes; "right value, wrong address" is exactly what they miss).
# ~3 min.
check-mem: build
	DRAW_FIXTURE_DIR=tests/fixtures PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
		compute-sanitizer --tool memcheck $(BUILD)/test_quant > /tmp/draw_memcheck.log 2>&1 || \
		{ cat /tmp/draw_memcheck.log; exit 1; }
	@tail -3 /tmp/draw_memcheck.log

# Regenerate every numeric fixture from the real ComfyUI weights (cold start).
fixtures:
	tools/make-txt2img-workflow.py
	tools/align/dump_weights.py
	tools/align/dump_quant.py
	tools/align/dump_ops.py
	tools/align/dump_tokens.py
	tools/align/dump_te.py
	tools/align/dump_dit.py
	tools/align/dump_dit_prefix.py
	tools/align/dump_dit_prefix.py --ref
	tools/align/dump_sample.py
	tools/align/dump_sample.py --ref
	tools/align/dump_vision.py
	tools/align/dump_dit_ref.py
	tools/align/dump_vae_decode_stages.py
	tools/align/dump_flux2_vae.py
	tools/align/dump_flux3.py
	tools/align/dump_flux3.py --base
	tools/align/dump_flux3.py --base --i2i
	tools/align/dump_flux3_i2i.py
	tools/align/dump_o1.py
	tools/align/dump_o1_i2i.py

# The acceptance comparison: draw's e2e output (produced by make check-e2e) vs ComfyUI's
# reference PNG. compare.py has no defaults by design (--ref/--got are required), so the
# canonical pair is spelled out here.
align: build
	@test -f tests/fixtures/large/draw_baseline.png || { \
		echo "no tests/fixtures/large/draw_baseline.png - run make check-e2e first"; exit 1; }
	~/apps/ComfyUI/venv214/bin/python tools/align/compare.py --ref tests/fixtures/large/baseline.png \
		--got tests/fixtures/large/draw_baseline.png --ssim 0.95

# The four-party op bench (round 12/13): C++ bench_ops produces the ours rows, the
# python script times comfy_kitchen eager/triton/native in venv214 and merges both
# into one table. Needs the GPU free and ComfyUI stopped; output to a file per the
# long-command rule, tail prints the unified table.
bench: build
	$(BUILD)/bench_ops > /tmp/bench_ops.json
	@~/apps/ComfyUI/venv214/bin/python tools/bench/bench_kernels.py \
		--ours-json /tmp/bench_ops.json > /tmp/bench_kernels.log 2>&1 || \
		{ cat /tmp/bench_kernels.log; exit 1; }
	@tail -40 /tmp/bench_kernels.log

mutate:
	@echo "diff-mode mutation test: see gbot CLAUDE.md; run after git add"
