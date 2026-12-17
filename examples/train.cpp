#include <filesystem>
#include <iostream>
#include <optional>
#include <string>

#include "ztensor/zt/TensorFactories.h"

#include "ColmapTraining.h"
#include "Ppm.h"
#include "zsplat/Training.h"

namespace {

zt::Tensor render_view(const zsplat::GaussianCloud& cloud,
                       const zsplat::PinholeCamera& camera,
                       const zsplat::RenderOptions& options = {}) {
    zsplat::RenderContext context;
    zt::Tensor image;
    zsplat::render(cloud, camera, options, context, image);
    return image;
}

uint64_t parse_steps(const std::string& arg) {
    ZT_CHECK(!arg.empty() &&
                 arg.find_first_not_of("0123456789") == std::string::npos,
             "steps must be a positive integer");
    const auto steps = std::stoull(arg);
    ZT_CHECK(steps > 0, "steps must be a positive integer");
    return steps;
}

void train_synthetic(uint64_t steps) {
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto means = zt::zeros({1, 3}, options);
    means.slice(1, 2, 3).fill_(3.0F);
    auto rotations = zt::zeros({1, 4}, options);
    rotations.slice(1, 0, 1).fill_(1.0F);
    const auto scales = zt::full({1, 3}, -1.5F, options);
    const auto opacity = zt::full({1, 1}, 1.0F, options);
    const auto empty = zt::empty({1, 0, 3}, options);
    const zsplat::PinholeCamera camera({24, 20, 22, 22, 12, 10}, {});
    const auto target_dc = zt::full({1, 3}, 0.8F, options);
    const auto target = render_view(
        {means, scales, rotations, opacity, target_dc, empty, 0}, camera);
    const auto initial_dc = zt::full({1, 3}, -0.8F, options);
    zsplat::TrainingOptions settings;
    settings.means_lr = 0;
    settings.log_scales_lr = 0;
    settings.rotations_lr = 0;
    settings.opacity_lr = 0;
    settings.sh_dc_lr = 0.03F;
    settings.dssim_weight = 0;
    settings.densify_interval = 0;
    settings.opacity_reset_interval = 0;
    zsplat::Trainer trainer(
        {means, scales, rotations, opacity, initial_dc, empty, 0}, settings);
    const float first = trainer.step(camera, target).loss;
    for (uint64_t step = 1; step < steps; ++step) {
        trainer.step(camera, target);
    }
    zt::Tensor gradient;
    const float last =
        zsplat::photometric_loss(
            render_view(trainer.active_cloud(), camera), target, 0, gradient)
            .item<float>();
    ZT_CHECK(last < first, "synthetic training loss did not decrease");
    std::cout << "iteration " << trainer.iteration() << ", L1 " << first
              << " -> " << last << '\n';
}

void train_scene(const std::filesystem::path& scene_dir,
                 const std::filesystem::path& image_dir,
                 const std::filesystem::path& output_dir,
                 uint64_t steps,
                 const std::string& checkpoint,
                 float mip_variance,
                 bool smooth_3d,
                 std::string policy,
                 bool abs_gradient,
                 bool noise,
                 int64_t cap,
                 std::optional<bool> stop_the_pop_binning) {
    zsplat::ColmapTrainingHooks hooks;
    hooks.step = [steps, i = uint64_t{0}](const zsplat::TrainingStep& result,
                                          int64_t image,
                                          const zsplat::Trainer&) mutable {
        if (i == 0 || i == steps - 1 || result.iteration % 100 == 0) {
            std::cout << "iteration " << result.iteration << ", image " << image
                      << ", loss " << result.loss << ", gaussians "
                      << result.gaussians << ", cloned " << result.cloned
                      << ", split " << result.split << ", pruned "
                      << result.pruned << ", candidates " << result.candidates
                      << ", exchanged " << result.exchanged << ", refilled "
                      << result.refilled << ", appended " << result.appended
                      << ", relocated " << result.relocated << '\n'
                      << std::flush;
        }
        ++i;
    };
    zsplat::ColmapTrainingConfig config{
        scene_dir, image_dir, output_dir, checkpoint, steps};
    config.mip_variance = mip_variance;
    config.smooth_3d = smooth_3d;
    config.density_policy = policy;
    config.abs_gradient = abs_gradient;
    config.position_noise = noise;
    config.max_gaussians = cap;
    config.stop_the_pop_binning = stop_the_pop_binning;
    const auto result = zsplat::train_colmap(config, hooks, true);
    const auto& holdout = result.holdout.value();
    zsplat_example::write_ppm(holdout.rgb,
                              (output_dir / "holdout.ppm").string());
    std::cout << "held-out image " << holdout.image_id << ", PSNR "
              << holdout.psnr << " dB\n";
    std::cout << "Training throughput: " << result.steps_per_second
              << " steps/s\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc >= 2 && argc <= 3 && std::string(argv[1]) == "synthetic") {
            train_synthetic(argc == 3 ? parse_steps(argv[2]) : 40);
            return 0;
        }
        if (argc >= 6 && std::string(argv[1]) == "colmap") {
            std::string checkpoint;
            float mip = 0;
            bool smooth = false;
            std::string policy = "legacy";
            bool abs_gradient = false;
            bool noise = false;
            int64_t cap = 1000000;
            std::optional<bool> balanced;
            for (int i = 6; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--density-policy" && i + 1 < argc)
                    policy = argv[++i];
                else if (arg == "--position-noise")
                    noise = true;
                else if (arg == "--max-gaussians" && i + 1 < argc) {
                    auto limit = parse_steps(argv[++i]);
                    if (limit > 2147483647)
                        throw std::invalid_argument("invalid point limit");
                    cap = static_cast<int64_t>(limit);
                } else if (arg == "--abs-gradient")
                    abs_gradient = true;
                else if (arg == "--smooth-3d")
                    smooth = true;
                else if (arg == "--stop-the-pop-binning")
                    balanced = true;
                else if (arg == "--no-stop-the-pop-binning")
                    balanced = false;
                else if (arg == "--mip-variance" && i + 1 < argc) {
                    const std::string value = argv[++i];
                    size_t end = 0;
                    mip = std::stof(value, &end);
                    if (end != value.size())
                        throw std::invalid_argument("invalid Mip variance");
                } else if (arg.find("--") != 0 && checkpoint.empty())
                    checkpoint = arg;
                else
                    throw std::invalid_argument("unexpected argument " + arg);
            }
            train_scene(argv[2],
                        argv[3],
                        argv[4],
                        parse_steps(argv[5]),
                        checkpoint,
                        mip,
                        smooth,
                        policy,
                        abs_gradient,
                        noise,
                        cap,
                        balanced);
            return 0;
        }
        std::cerr << "usage: zsplat_train synthetic [steps]\n"
                  << "       zsplat_train colmap <scene_dir> <image_dir> "
                     "<output_dir> <steps> [checkpoint] [--mip-variance "
                     "pixels_squared] [--smooth-3d] [--density-policy "
                     "legacy|topk|weighted|error|edge|igs+|mcmc|mrnf] "
                     "[--position-noise] [--max-gaussians N] [--abs-gradient] "
                     "[--stop-the-pop-binning | "
                     "--no-stop-the-pop-binning]\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
    }
    return 1;
}
