// Ported from comfy_kitchen (Apache-2.0) tensor/int8_utils.py and
// backends/eager/quantization.py:719-1081. See the line references in the .cpp.
#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <torch/torch.h>

#include "safetensors.h"

namespace draw {

enum class QuantMode { INT8_MM, DEQUANT };

/**
 * One int8_tensorwise + convrot linear layer.
 *
 * The checkpoint stores `weight` as [N, K] int8 with a per-output-channel `weight_scale`
 * [N, 1]; the weight is already Hadamard-rotated offline, so the forward only has to rotate
 * the activation into the same basis and the rotation cancels in the product.
 */
struct QuantLinear {
  Tensor w;            // [N, K] int8, the layout safetensors already stores
  Tensor w_scale;      // [N, 1] float32
  Tensor w_deq;        // DEQUANT mode only: [N, K] in the compute dtype, un-rotated
  Tensor bias;         // optional [N] in the compute dtype; added after the bf16 rescale
                       // exactly like comfy_kitchen's int8_linear tail (eager/
                       // quantization.py:1085-1087: result + bias.reshape(1, -1))
  int group = 256;
  QuantMode mode = QuantMode::INT8_MM;

  /** [..., K] -> [..., N], in x's dtype. */
  Tensor forward(const Tensor &x) const;

  /** int8_linear with input_act="swiglu": [..., 2K] rows of [gate | up] -> [..., N]; on
   *  CUDA the activation rides inside the quantize kernel, exactly the silu -> mul ->
   *  quantize sequence. */
  Tensor forward_swiglu(const Tensor &x) const;
};

/** The normalized regular Hadamard matrix [n, n], cached per (n, device). */
Tensor hadamard(int n, Device device);
Tensor hadamard(int n, Device device, DType dtype);
/** Column-major walk order companion of hadamard(): the same matrix transposed, cached. */
Tensor hadamard_t(int n, Device device, DType dtype);

/** x [..., K] rotated in groups of h.size(0): view(-1, K/g, g) @ h, in x's dtype. */
Tensor rotate_act(const Tensor &x, const Tensor &h);

/** Per-row int8 quantization: (q int8 [M, K], scale float32 [M, 1]). */
std::pair<Tensor, Tensor> quant_rowwise(const Tensor &x);

/** a [M, K] @ bT [K, N] with the cuBLASLt padding rules applied; int32 [M, N]. */
Tensor int8_mm(const Tensor &a, const Tensor &bT);

/** a [M, K] @ w [N, K]^T via cuBLASLt IMMA with the weight in its stored layout;
 *  int32 [M, N]. Integer accumulation is exact, so this is bit-identical to int8_mm
 *  while reaching roughly 4x the tensor-core throughput (a real algo heuristic and a
 *  64 MiB workspace, which at::_int_mm's default policy lacks). */
Tensor int8_gemm_lt(const Tensor &a, const Tensor &w);

/** q [N, K] int8 * scale [N, 1] then un-rotate: the TE / --no-int8 path. */
Tensor dequant_convrot_weight(const Tensor &q, const Tensor &scale, int group, DType out);

/** One `{layer}.{weight,weight_scale,comfy_quant[,bias]}` triple from a checkpoint as a
 *  QuantLinear: validates the blob's format/convrot fields the way comfy's loader does
 *  (ops.py load_linear), materializes the int8 weight on `device`, and carries the bias
 *  in bf16 for the post-rescale tail add. Shared by the DiT linears and the O1 ViT
 *  merger (the only quantized modules of the vision tower). */
QuantLinear load_quant_linear(const SafeFile &file, const std::string &layer, Device device,
                              QuantMode mode);
/** Count of compiled CUTLASS tile configs behind scaled_mm_bf16. */
int scaled_mm_num_configs();
/** a [M, K] int8 @ w [N, K]^T with the per-row a_scale [M, 1] and per-column
 *  w_scale [N, 1] folded into the GEMM epilogue; bf16 [M, N] out, bitwise the ATen
 *  chain quant_rowwise -> int8_mm -> fp32 rescale. config < 0 runs the cuBLASLt +
 *  rescale-kernel fallback, 0.. selects one CUTLASS tile, -2 autotunes once per
 *  (m, k, n) and caches the fastest backend. */
Tensor scaled_mm_bf16(const Tensor &a, const Tensor &w, const Tensor &a_scale,
                      const Tensor &w_scale, int config = -2);

/** Gather rows of an int8 embedding table and un-rotate only those rows. */
Tensor dequant_embedding(const Tensor &q, const Tensor &scale, const Tensor &ids, int group);

/** Concatenate q/k/v linears into one QuantLinear whose rows are q|k|v. The int8 GEMM
 *  accumulates exactly and the rescale is elementwise, so the packed forward is bitwise
 *  the three separate ones - it only spends one activation rotation and quantization
 *  instead of three. DEQUANT mode keeps the three linears uncombined: a wider bf16 GEMM
 *  may reduce in a different order and is not bitwise-safe. */
QuantLinear pack_qkv(const QuantLinear &q, const QuantLinear &k, const QuantLinear &v);
/** silu(gate) * up over the two halves of the last dimension. */
Tensor swiglu(const Tensor &x);

}  // namespace draw
