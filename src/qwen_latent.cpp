// Ported from ComfyUI comfy/latent_formats.py:955-982 (QwenImage21, GPL-3.0). The
// constants are the float32 values ComfyUI stores, transcribed at full precision so the
// rounding matches rather than the 4-decimal source text.
#include "qwen_latent.h"

namespace draw {
namespace {

constexpr float kMean[64] = {
    0.512600005f, 0.772099972f, -0.0631000027f, 1.3506f, -0.78549999f, -2.10249996f, -0.345800012f, 1.37220001f,
    1.88730001f, -1.7177f, -0.651000023f, 0.273200005f, 0.756200016f, -0.616299987f, -1.02769995f, 3.8362999f,
    2.02099991f, 0.0472000018f, 0.931999981f, 2.00869989f, 2.49539995f, -0.1391f, -1.42490005f, 1.84640002f,
    -0.523599982f, 1.28260005f, 3.7046001f, -1.30350006f, 2.72860003f, -1.45179999f, -1.90359998f, -1.99549997f,
    -0.0342000015f, -1.02649999f, -0.763599992f, 3.05550003f, 0.0746000037f, -3.07509995f, -0.107600003f, 1.73759997f,
    -1.09140003f, -1.94350004f, -0.278400004f, -1.36800003f, 0.48089999f, -0.443300009f, 0.376399994f, 0.572899997f,
    -2.05949998f, 1.09599996f, -1.32599998f, -2.02110004f, -5.01789999f, 0.527499974f, 4.01620007f, 1.85049999f,
    0.302599996f, 1.93729997f, 1.49370003f, 0.263200015f, 0.554700017f, -1.71210003f, -0.156200007f, 0.0304000005f,
};

constexpr float kStd[64] = {
    3.20009995f, 3.29360008f, 3.43210006f, 3.00909996f, 3.10610008f, 4.03789997f, 4.0704999f, 3.79099989f,
    3.07850003f, 3.6500001f, 3.93079996f, 3.09039998f, 2.87779999f, 3.76749992f, 3.73200011f, 5.07560015f,
    3.28640008f, 4.03970003f, 3.13170004f, 4.04430008f, 2.92490005f, 3.9454f, 3.09879994f, 4.24889994f,
    3.48959994f, 3.8513f, 3.93230009f, 3.47189999f, 3.74979997f, 4.28299999f, 3.56940007f, 4.24669981f,
    3.90370011f, 3.29469991f, 5.07700014f, 3.50749993f, 3.26999998f, 3.47670007f, 2.80629992f, 5.11250019f,
    3.53270006f, 4.78329992f, 3.12859988f, 4.18190002f, 3.8527f, 3.83119988f, 3.56049991f, 4.38749981f,
    3.96239996f, 4.01679993f, 3.56430006f, 4.05499983f, 5.56139994f, 4.29629993f, 4.40799999f, 3.49589992f,
    3.87470007f, 3.76079988f, 3.57349992f, 3.14899993f, 3.76620007f, 3.67459989f, 3.45630002f, 3.81609988f,
};

}  // namespace

at::Tensor QwenImage21Latent::mean(at::Device device, at::ScalarType dtype) {
  return at::from_blob(const_cast<float *>(kMean), {1, channels, 1, 1},
                       at::TensorOptions().dtype(at::kFloat))
      .to(at::TensorOptions().device(device).dtype(dtype));
}

at::Tensor QwenImage21Latent::std(at::Device device, at::ScalarType dtype) {
  return at::from_blob(const_cast<float *>(kStd), {1, channels, 1, 1},
                       at::TensorOptions().dtype(at::kFloat))
      .to(at::TensorOptions().device(device).dtype(dtype));
}

at::Tensor QwenImage21Latent::process_in(const at::Tensor &latent) {
  return (latent - mean(latent.device(), latent.scalar_type())) /
         std(latent.device(), latent.scalar_type());
}

at::Tensor QwenImage21Latent::process_out(const at::Tensor &latent) {
  return latent * std(latent.device(), latent.scalar_type()) +
         mean(latent.device(), latent.scalar_type());
}

}  // namespace draw
