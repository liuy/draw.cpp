// Ported from comfy_kitchen (Apache-2.0) tensor/int8_utils.py and
// backends/eager/quantization.py:719-1081. See the line references in the .cpp.
#pragma once

#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <torch/torch.h>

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
  at::Tensor w;        // [N, K] int8, the layout safetensors already stores
  at::Tensor w_scale;  // [N, 1] float32
  at::Tensor w_deq;    // DEQUANT mode only: [N, K] in the compute dtype, un-rotated
  int group = 256;
  QuantMode mode = QuantMode::INT8_MM;

  /** [..., K] -> [..., N], in x's dtype. */
  at::Tensor forward(const at::Tensor &x) const;

  /** int8_linear with input_act="swiglu": [..., 2K] rows of [gate | up] -> [..., N]; on
   *  CUDA the activation rides inside the quantize kernel, exactly the silu -> mul ->
   *  quantize sequence. */
  at::Tensor forward_swiglu(const at::Tensor &x) const;
};

/** The normalized regular Hadamard matrix [n, n], cached per (n, device). */
at::Tensor hadamard(int n, at::Device device);
at::Tensor hadamard(int n, at::Device device, at::ScalarType dtype);

/** x [..., K] rotated in groups of h.size(0): view(-1, K/g, g) @ h, in x's dtype. */
at::Tensor rotate_act(const at::Tensor &x, const at::Tensor &h);

/** Per-row int8 quantization: (q int8 [M, K], scale float32 [M, 1]). */
std::pair<at::Tensor, at::Tensor> quant_rowwise(const at::Tensor &x);

/** a [M, K] @ bT [K, N] with the cuBLASLt padding rules applied; int32 [M, N]. */
at::Tensor int8_mm(const at::Tensor &a, const at::Tensor &bT);

/** a [M, K] @ w [N, K]^T via cuBLASLt IMMA with the weight in its stored layout;
 *  int32 [M, N]. Integer accumulation is exact, so this is bit-identical to int8_mm
 *  while reaching roughly 4x the tensor-core throughput (a real algo heuristic and a
 *  64 MiB workspace, which at::_int_mm's default policy lacks). */
at::Tensor int8_gemm_lt(const at::Tensor &a, const at::Tensor &w);

/** q [N, K] int8 * scale [N, 1] then un-rotate: the TE / --no-int8 path. */
at::Tensor dequant_convrot_weight(const at::Tensor &q, const at::Tensor &scale, int group,
                                  at::ScalarType out);

/** Gather rows of an int8 embedding table and un-rotate only those rows. */
at::Tensor dequant_embedding(const at::Tensor &q, const at::Tensor &scale, const at::Tensor &ids,
                             int group);

/** Concatenate q/k/v linears into one QuantLinear whose rows are q|k|v. The int8 GEMM
 *  accumulates exactly and the rescale is elementwise, so the packed forward is bitwise
 *  the three separate ones - it only spends one activation rotation and quantization
 *  instead of three. DEQUANT mode keeps the three linears uncombined: a wider bf16 GEMM
 *  may reduce in a different order and is not bitwise-safe. */
QuantLinear pack_qkv(const QuantLinear &q, const QuantLinear &k, const QuantLinear &v);
/** silu(gate) * up over the two halves of the last dimension. */
at::Tensor swiglu(const at::Tensor &x);

}  // namespace draw
