// FLUX.3 Klein's pipeline family: this shell delegates to draw_core's Flux3Pipeline
// (the fat-Tensor vertical slice). The legacy at:: Pipeline keeps the family dispatch,
// the phasing (enter/release) and the shared timing fields; the mmaps stay warm on the
// shell's core pipeline so repeated generations skip the page-cache cold start.
#include "pipeline.h"
#include "compat.h"

namespace draw {

GenResult Pipeline::generate_flux3(const SampleParams &params) {
  if (!flux3_core_) {
    flux3_core_ = std::make_unique<core::Flux3Pipeline>(models_dir_, tokenizer_dir_,
                                                        compat::from_aten_device(device_), model_);
  }
  return flux3_core_->generate(params);
}

}  // namespace draw
