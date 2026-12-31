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

void print_scores(const zsplat::EvaluationSummary& scores) {
    if (scores.corrected) std::cout << "corrected ";
    std::cout << "PSNR " << scores.psnr << " dB, SSIM " << scores.ssim;
    if (scores.corrected)
        std::cout << ", raw PSNR " << scores.raw_psnr << " dB, raw SSIM "
                  << scores.raw_ssim;
}

void train_scene(const zsplat::ColmapTrainingConfig& config) {
    const auto& output_dir = config.output;
    const auto steps = config.steps;
    zsplat::ColmapTrainingHooks hooks;
    hooks.step = [steps, i = uint64_t{0}](
                     const zsplat::TrainingStep& result,
                     int64_t image,
                     const zsplat::Trainer& trainer) mutable {
        // Refine has already synchronized the trainer stream and retired
        // its gather buffers. Only the standalone process owns the whole
        // device pool. Never trigger this global trim from Trainer::step.
        if (result.memory.row_bytes && trainer.options().compact_sh &&
            trainer.options().adaptive_mrnf())
            zt::Tensor::TrimMemoryPool();
        if (i == 0 || i == steps - 1 || result.iteration % 100 == 0 ||
            result.retired || result.exchanged || result.relocated ||
            result.memory.row_bytes || result.igs_target) {
            std::cout << "iteration " << result.iteration << ", image " << image
                      << ", loss " << result.loss << ", gaussians "
                      << result.gaussians << ", cloned " << result.cloned
                      << ", split " << result.split << ", pruned "
                      << result.pruned << ", retired " << result.retired
                      << ", candidates " << result.candidates << ", exchanged "
                      << result.exchanged << ", refilled " << result.refilled
                      << ", appended " << result.appended << ", relocated "
                      << result.relocated;
            std::cout << ", photometric " << result.photometric << ", gain "
                      << result.exposure_gain << ", scale_weight "
                      << result.scale_weight;
            for (auto f : zsplat::loss_fields)
                if (f.value != &zsplat::LossWeights::scale_decay)
                    std::cout << ", " << f.name << " "
                              << result.losses.*f.value;
            const auto& m = result.memory;
            if (m.row_bytes)
                std::cout << ", requested_append " << m.requested
                          << ", append_limit " << m.limit << ", capacity "
                          << m.capacity << ", allocations " << m.allocations
                          << ", row_bytes " << m.row_bytes
                          << ", temporary_bytes " << m.temporary_bytes
                          << ", available_bytes " << m.available_bytes
                          << ", refine_ms " << m.milliseconds;
            if (result.igs_target)
                std::cout << ", igs_target " << result.igs_target
                          << ", igs_recovery " << result.igs_recovery
                          << ", edge_fallback " << result.edge_fallback
                          << ", uniform_fallback " << result.uniform_fallback;
            std::cout << '\n' << std::flush;
        }
        ++i;
    };
    hooks.ready = [](const auto&, const auto&, const auto& trainer) {
        const auto& o = trainer.options();
        std::cout
            << "preset "
            << zsplat::preset_names.at(static_cast<size_t>(o.preset))
            << ", density "
            << zsplat::policy_names.at(static_cast<size_t>(o.density_policy))
            << ", sampling "
            << zsplat::sampling_names.at(static_cast<size_t>(o.mcmc_sampling))
            << ", exposure mode " << zsplat::exposure_name(o) << ", grid start "
            << o.grid_start << ", noise " << o.position_noise << ", total "
            << o.total_steps << ", cap " << o.max_gaussians << ", extent "
            << o.scene_extent << ", init " << o.init_scale << " "
            << o.init_opacity;
        for (auto f : zsplat::loss_fields)
            std::cout << ", " << f.name << "=" << o.*f.value;
        if (o.scheduled_igs())
            std::cout << ", quadratic IGS+ budget, reset opacity "
                      << o.reset_opacity;
        else
            std::cout << ", growth fraction " << o.grow_fraction;
        std::cout << ", SH interval " << o.sh_interval << ", refine "
                  << o.densify_from << " " << o.densify_interval
                  << ", grow until "
                  << (o.total_steps ? o.grow_until : o.densify_until)
                  << ", refine until " << o.densify_until << ", reset "
                  << o.opacity_reset_interval << ", DSSIM " << o.dssim_weight
                  << ", late factor " << o.late_factor << ", rates "
                  << o.means_lr << " " << o.log_scales_lr << " "
                  << o.rotations_lr << " " << o.opacity_lr << " " << o.sh_dc_lr
                  << " " << o.sh_rest_lr << ", final means/scale "
                  << (o.total_steps ? o.means_lr_end : o.means_lr) << " "
                  << (o.total_steps ? o.log_scales_lr_end : o.log_scales_lr)
                  << '\n';
    };
    std::optional<zsplat::EvaluationSummary> benchmark;
    if (config.benchmark)
        hooks.evaluated = [&](const zsplat::EvaluationSummary& scores) {
            benchmark = scores;
        };
    const auto result = zsplat::train_colmap(config, hooks, true);
    const auto& holdout = result.holdout.value();
    zsplat_example::write_ppm(holdout.rgb,
                              (output_dir / "holdout.ppm").string());
    std::cout << "held-out image " << holdout.image_id << ", ";
    print_scores(holdout.scores);
    std::cout << ", raw edge MSE " << holdout.edge_mse << '\n';
    if (benchmark) {
        std::cout << "benchmark mean (" << benchmark->views << " views), ";
        print_scores(*benchmark);
        std::cout << '\n';
    }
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
            zsplat::ColmapTrainingConfig config{
                argv[2], argv[3], argv[4], {}, parse_steps(argv[5])};
            for (int i = 6; i < argc; ++i) {
                const std::string arg = argv[i];
                if (arg == "--benchmark")
                    config.benchmark = true;
                else if (arg == "--seed" && i + 1 < argc) {
                    std::string value = argv[++i];
                    auto seed = value == "0" ? 0 : parse_steps(value);
                    ZT_CHECK(seed <= 2147483647, "invalid seed");
                    config.seed = static_cast<int64_t>(seed);
                } else if (arg == "--preset" && i + 1 < argc)
                    config.preset = argv[++i];
                else if (arg == "--exposure-mode" && i + 1 < argc)
                    config.exposure_mode = argv[++i];
                else if (arg == "--grid-start" && i + 1 < argc)
                    config.grid_start =
                        static_cast<int64_t>(parse_steps(argv[++i]));
                else if (arg == "--losses" && i + 1 < argc)
                    config.losses = argv[++i];
                else if (arg == "--total-steps" && i + 1 < argc)
                    config.total_steps = parse_steps(argv[++i]);
                else if (arg == "--density-policy" && i + 1 < argc)
                    config.density_policy = argv[++i];
                else if (arg == "--mcmc-sampling" && i + 1 < argc)
                    config.mcmc_sampling = argv[++i];
                else if (arg == "--no-position-noise")
                    config.position_noise = false;
                else if (arg == "--position-noise")
                    config.position_noise = true;
                else if (arg == "--refine-mib" && i + 1 < argc) {
                    std::string value = argv[++i];
                    auto mib = value == "0" ? 0 : parse_steps(value);
                    if (mib > 2147483647)
                        throw std::invalid_argument("invalid refine_mib");
                    config.refine_mib = static_cast<int64_t>(mib);
                } else if (arg == "--max-gaussians" && i + 1 < argc) {
                    auto limit = parse_steps(argv[++i]);
                    if (limit > 2147483647)
                        throw std::invalid_argument("invalid point limit");
                    config.max_gaussians = static_cast<int64_t>(limit);
                } else if (arg == "--abs-gradient")
                    config.abs_gradient = true;
                else if (arg == "--compact-adam")
                    config.compact_adam = true;
                else if (arg == "--compact-sh" || arg == "--no-compact-sh")
                    config.compact_sh = arg == "--compact-sh";
                else if (arg == "--sparse-sh" || arg == "--no-sparse-sh")
                    config.sparse_sh = arg == "--sparse-sh";
                else if (arg == "--smooth-3d")
                    config.smooth_3d = true;
                else if (arg == "--stop-the-pop-binning")
                    config.stop_the_pop_binning = true;
                else if (arg == "--no-stop-the-pop-binning")
                    config.stop_the_pop_binning = false;
                else if (arg == "--mip-variance" && i + 1 < argc) {
                    const std::string value = argv[++i];
                    size_t end = 0;
                    config.mip_variance = std::stof(value, &end);
                    if (end != value.size())
                        throw std::invalid_argument("invalid Mip variance");
                } else if (arg.find("--") != 0 && config.checkpoint.empty())
                    config.checkpoint = arg;
                else
                    throw std::invalid_argument("unexpected argument " + arg);
            }
            train_scene(config);
            return 0;
        }
        std::cerr
            << "usage: zsplat_train synthetic [steps]\n"
            << "       zsplat_train colmap <scene_dir> <image_dir> "
               "<output_dir> <steps> [checkpoint] [--benchmark] [--seed "
               "N] [--preset "
               "legacy|vanilla|mrnf|mcmc|igs+] [--total-steps N] "
               "[--exposure-mode off|simple|ppisp|exposure_correction] "
               "[--grid-start step] [--losses preset|name=weight,...] "
               "[--mip-variance "
               "pixels_squared] [--smooth-3d] [--compact-sh|--no-compact-sh] "
               "[--sparse-sh|--no-sparse-sh] [--compact-adam] "
               "[--density-policy "
               "legacy|topk|weighted|error|edge|igs+|mcmc|mrnf] "
               "[--position-noise|--no-position-noise] [--mcmc-sampling "
               "error|opacity] [--max-gaussians N] [--refine-mib N] "
               "[--abs-gradient] "
               "[--stop-the-pop-binning | "
               "--no-stop-the-pop-binning]\n";
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
    }
    return 1;
}
