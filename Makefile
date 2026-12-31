BUILD ?= build
JOBS  ?= $(shell nproc)
# Gates run against the tests/fixtures tree (2-step anchors, re-anchored from comfy
# bitwise; the qwen shared unit-test fixtures ride in the same tree). The env is read
# at run time by test_util.h / the e2e mains.
.PHONY: all configure build clean check check-e2e check-mem lint align fixtures bench mutate
all: build
configure:
	cmake -B $(BUILD) -DCMAKE_BUILD_TYPE=Release
build: configure
	cmake --build $(BUILD) -j$(JOBS)
clean:
	rm -rf $(BUILD)
# Unit/integration gate against the 2-step anchor fixture tree. GPU suites declare
# the gpu resource and serialize; the CPU suites fill the gaps in parallel. Output goes
# to a file: piping make's output through head/tail kills it with SIGPIPE and hides the
# real exit code.
# check is THE daily gate: unit lane, then the e2e anchors, then memcheck overlapped
# with lint (memcheck holds the GPU plus a few cores, lint is CPU-only - the overlap
# buys the whole lint lane for free). Each lane consults the per-suite verdict cache
# (tools/verdict.py): suites whose key (binary content + fixtures + env) still matches
# a green verdict are skipped; DRAW_FORCE=1 runs everything.
check: build
	DRAW_FIXTURE_DIR=tests/fixtures python3 tools/verdict.py run --lane unit \
		--build $(BUILD) --jobs $(JOBS) \
		--resource-spec $(CURDIR)/tools/ctest_resources.json \
		> /tmp/draw_check.log 2>&1 || { cat /tmp/draw_check.log; exit 1; }
	@tail -12 /tmp/draw_check.log
	DRAW_E2E=1 DRAW_FIXTURE_DIR=tests/fixtures python3 tools/verdict.py run --lane e2e \
		--build $(BUILD) > /tmp/draw_e2e.log 2>&1 || { cat /tmp/draw_e2e.log; exit 1; }
	@tail -30 /tmp/draw_e2e.log
	@make lint > /tmp/draw_lint_gate.log 2>&1 & \
	LINT_PID=$$!; \
	make check-mem || { kill $$LINT_PID 2>/dev/null; exit 1; }; \
	wait $$LINT_PID; \
	grep -q "warnings: 0 " /tmp/draw_lint_gate.log || { echo "lint gate failed - see /tmp/draw_lint_gate.log"; exit 1; }
# e2e gate: the 2-step anchors through the full Pipeline, byte-equal to comfy's own
# renders at the same (seed, steps, resolution). The official full-param anchors have
# NO dedicated gate (2-step anchors prove the same code; a full-param pass would need
# its own re-dumped fixture tree via the dump tools' default anchors). Same verdict
# cache as the unit lane, namespaced per lane (DRAW_E2E=1 vs the cheap-skip plain run).
check-e2e: build
	DRAW_E2E=1 DRAW_FIXTURE_DIR=tests/fixtures python3 tools/verdict.py run --lane e2e \
		--build $(BUILD) > /tmp/draw_e2e.log 2>&1 || { cat /tmp/draw_e2e.log; exit 1; }
	@tail -30 /tmp/draw_e2e.log
# Memory-safety gate over the fused/quant CUDA kernels only: the CPU-only cases buy
# nothing under the sanitizer. PYTORCH_NO_CUDA_MEMORY_CACHING=1 is load-bearing - the
# caching allocator suballocates from big cudaMalloc blocks, so an out-of-bounds write
# landing in the block's slack is invisible to the sanitizer AND to the bit-level
# tests. compute-sanitizer only sees the OOB when each tensor gets its own cudaMalloc.
# The --test-case filter keeps exactly the kernel-touching cases (doctest wildcards).
# Verdicts live in the mem lane (test_quant's key under the sanitizer env fingerprint).
check-mem: build
	DRAW_FIXTURE_DIR=tests/fixtures PYTORCH_NO_CUDA_MEMORY_CACHING=1 \
	python3 tools/verdict.py mem --build $(BUILD) -- \
		compute-sanitizer --tool memcheck $(BUILD)/test_quant "--test-case=hadamard*,QuantLinear*,int8_gemm_lt*,the CUDA fused path*,the K=4096 fused*,a non-bf16 CUDA*,forward_swiglu*,int8_mm pads*,pack_qkv*,scaled_mm_bf16,sdpa_flash*,sdpa_memeff*,elt_addcmul*,elt_silu*,elt_gelu*,elt_add is*,elt_add_into*,the fp32 sampler*,elt_where*,the elementwise route*,norm_rms_norm*,norm_layer_norm*,norm_group_norm*,norm_batch_norm*,the norm route*,conv2d is bitwise*,conv3d is bitwise*,the unclaimed conv forms*,up_nearest2d*,up_bicubic2d_identity*,rng_randn_cuda*,create_cat*,create_stack*,create_arange*,create_pad*,create_index_select*" \
		> /tmp/draw_memcheck.log 2>&1 || { cat /tmp/draw_memcheck.log; exit 1; }
	@grep -E "ERROR SUMMARY|test cases" /tmp/draw_memcheck.log
lint:
	@command -v clang-tidy >/dev/null || { echo "clang-tidy not found - install with: pip install clang-tools && clang-tools install clang-tidy"; exit 1; }
	@test -f build/compile_commands.json || { echo "build/compile_commands.json missing - reconfigure with -DCMAKE_EXPORT_COMPILE_COMMANDS=ON"; exit 1; }
	@python3 tools/verdict.py lint --build $(BUILD) --jobs $(JOBS)
# Regenerate every fixture (cold start), all of it into tests/fixtures: the shared
# qwen dumps from the real ComfyUI weights, then the 2-step anchors - render_anchors.sh
# drives the ComfyUI-ref server, and dump_anchor_fixtures.sh re-runs each dump tool at
# 2 steps (every dump validates its terminal latent bitwise against the server render
# before writing, so a diverged run cannot become a fixture).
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
	tools/align/dump_vision.py
	tools/align/dump_dit_ref.py
	tools/align/dump_vae_decode_stages.py
	tools/align/render_anchors.sh
	tools/align/dump_anchor_fixtures.sh
	@echo "fixtures ready (2-step anchors re-rendered, dumps validated bitwise)"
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
