# cutlass_extensions

Vendored CUTLASS extension headers, kept verbatim (do not modify; upstream is
the maintained reference).

- `epilogue/broadcast_load_epilogue_c2x.hpp` - NVIDIA (BSD-3-Clause), taken
  from vLLM `csrc/cutlass_extensions/epilogue/` (Apache-2.0 project).
  `VisitorRowOrScalarBroadcast` / `VisitorColOrScalarBroadcast`: per-row and
  per-column scale loads for the Sm80 epilogue visitor tree, with a
  "tensor vs scalar" broadcast flag. Used by the fused dequant epilogue in
  `src/cutlass_gemm.cu`.
- `epilogue/epilogue_per_row_per_col_scale.h` and `gemm/*` - removed (the
  TRT-LLM EpilogueWithVisitorFromExistingEpilogue pairing misbehaved against
  CUTLASS 3.7's MmaMultistage int8 kernels on sm_89; the Sm80EVT visitor tree
  replaced it).

Provenance chain for the removed trio (kept for the record): SGLang
(`python/sglang/kernels/jit/csrc/gemm/convrot_int8/cutlass_extensions/`)
<- TensorRT-LLM `cpp/tensorrt_llm/cutlass_extensions` <- CUTLASS 2.x.
