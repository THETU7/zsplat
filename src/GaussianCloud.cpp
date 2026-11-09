#include "zsplat/GaussianCloud.h"

#include <utility>

#include "ztensor/zt/utility/Log.h"

namespace zsplat {

GaussianCloud::GaussianCloud(zt::Tensor means,
                             zt::Tensor log_scales,
                             zt::Tensor rotations,
                             zt::Tensor opacity_logits,
                             zt::Tensor sh_dc)
    : means_(std::move(means)),
      log_scales_(std::move(log_scales)),
      rotations_(std::move(rotations)),
      opacity_logits_(std::move(opacity_logits)),
      sh_dc_(std::move(sh_dc)) {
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
}

}  // namespace zsplat
