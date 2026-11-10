#include "zsplat/GaussianCloud.h"

#include <utility>

#include "ztensor/zt/utility/Log.h"

namespace zsplat {

GaussianCloud::GaussianCloud(zt::Tensor means,
                             zt::Tensor log_scales,
                             zt::Tensor rotations,
                             zt::Tensor opacity_logits,
                             zt::Tensor sh_dc,
                             zt::Tensor sh_rest,
                             int sh_degree)
    : means_(std::move(means)),
      log_scales_(std::move(log_scales)),
      rotations_(std::move(rotations)),
      opacity_logits_(std::move(opacity_logits)),
      sh_dc_(std::move(sh_dc)),
      sh_rest_(std::move(sh_rest)),
      sh_degree_(sh_degree) {
    const auto check = [this](const char* name,
                              const zt::Tensor& tensor,
                              int64_t width) {
        ZT_CHECK(tensor.defined(), "{} must be defined", name);
        const bool valid_shape =
            tensor.dim() == 2 && tensor.size(1) == width && tensor.size(0) >= 0;
        ZT_CHECK(
            valid_shape, "{} must have shape [N, {}] with N >= 0", name, width);
        ZT_CHECK(tensor.size(0) == means_.size(0),
                 "{} has {} rows, expected {}",
                 name,
                 tensor.size(0),
                 means_.size(0));
        ZT_CHECK(tensor.scalar_type() == zt::kFloat,
                 "{} must have float32 dtype",
                 name);
        const auto& device = tensor.device();
        const auto& expected = means_.device();
        const bool same_device = device.type() == expected.type() &&
                                 device.index() == expected.index();
        ZT_CHECK(same_device,
                 "{} is on {}, expected {}",
                 name,
                 device.string(),
                 expected.string());
    };
    check("means", means_, 3);
    check("log_scales", log_scales_, 3);
    check("rotations", rotations_, 4);
    check("opacity_logits", opacity_logits_, 1);
    check("sh_dc", sh_dc_, 3);

    const int64_t rest_width = sh_rest_count(sh_degree_);
    ZT_CHECK(sh_rest_.defined(), "sh_rest must be defined");
    ZT_CHECK(sh_rest_.dim() == 3 && sh_rest_.size(0) == means_.size(0) &&
                 sh_rest_.size(1) == rest_width && sh_rest_.size(2) == 3,
             "sh_rest must have shape [N, {}, 3] for sh_degree {}, got {}",
             rest_width,
             sh_degree_,
             sh_rest_.string());
    ZT_CHECK(sh_rest_.scalar_type() == zt::kFloat,
             "sh_rest must have float32 dtype");
    const auto& device = sh_rest_.device();
    const auto& expected = means_.device();
    const bool same_device =
        device.type() == expected.type() && device.index() == expected.index();
    ZT_CHECK(same_device,
             "sh_rest is on {}, expected {}",
             device.string(),
             expected.string());
}

}  // namespace zsplat
