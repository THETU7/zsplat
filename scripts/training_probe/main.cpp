#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>

#include "ztensor/zt/cuda/Guard.h"

#include "kernel/Photometric.h"
#include "Trace.h"
#include "training/ColmapTraining.h"
#include "training/cuda/JpegDecoder.h"
#include "training/TrainingEvaluation.h"
#include "training/TrainingInternal.h"
#include "zsplat/Colmap.h"

namespace {
namespace fs = std::filesystem;
using namespace zsplat;

struct Views {
    fs::path images;
    std::vector<ColmapTrainingView> train, held;
};

Views load(const fs::path& root, int scale, const TrainingOptions& options) {
    Views views;
    views.images =
        root / (scale == 1 ? "images" : "images_" + std::to_string(scale));
    auto scene = load_colmap_sparse(
        {(root / "sparse/0").string(), views.images.string()});
    std::sort(scene.images.begin(),
              scene.images.end(),
              [](const auto& a, const auto& b) { return a.name < b.name; });
    ZT_CHECK(options.benchmark_ids.size() == scene.images.size(),
             "expected a benchmark checkpoint from the same scene");
    for (size_t i = 0; i < scene.images.size(); ++i) {
        const auto& im = scene.images[i];
        ZT_CHECK(options.benchmark_ids[i] == im.id, "checkpoint split changed");
        (i % 8 ? views.train : views.held)
            .push_back({im.id, im.name, camera_for(scene, im)});
    }
    return views;
}

void run(const fs::path& scene,
         const std::string& checkpoint,
         const fs::path& out,
         bool nvtx_only) {
    const zt::Device device(zt::kCUDA);
    const zt::CUDAScopedDevice guard(device);
    probe::start(out, nvtx_only);
    auto trainer = Trainer::load_checkpoint(checkpoint, device);
    const auto& options = trainer.options();
    const auto initial = trainer.iteration();
    JpegCache cache(0);
    detail::JpegDecoder decoder(cache, device, false);
    std::ofstream steps(out / (nvtx_only ? "nvtx.csv" : "steps.csv"));
    steps << "step,action,sample,scale,id,width,height,iteration,rows,"
             "capacity,sh_capacity,loss,refine,limit\n"
          << std::setprecision(9);
    std::map<int, Views> data;
    std::ifstream plan(out / "plan.txt");
    ZT_CHECK(steps && plan, "cannot open plan or steps");
    zt::Tensor::TrimMemoryPool();
    int step = 0, scale = 0;
    uint64_t sample = 0;
    std::string op;
    while (plan >> op) {
        ZT_CHECK(plan >> sample >> scale, "invalid probe plan");
        ++step;
        if (op == "driver_trim" || op == "tensor_trim") {
            probe::begin(step, op.c_str());
            if (op == "driver_trim") {
                cudaMemPool_t pool{};
                int index = 0;
                ZT_CUDA_CHECK(cudaGetDevice(&index));
                ZT_CUDA_CHECK(cudaDeviceGetDefaultMemPool(&pool, index));
                ZT_CUDA_CHECK(cudaMemPoolTrimTo(pool, 0));
            } else {
                zt::Tensor::TrimMemoryPool();
            }
            probe::begin(step, "end");
            continue;
        }
        const bool eval = op == "eval";
        ZT_CHECK(eval || op == "fixed" || op == "train", "invalid action");
        if (!data.count(scale))
            data.emplace(scale, load(scene, scale, options));
        const auto& views = data.at(scale);
        const auto& v =
            eval ? views.held.at(sample % views.held.size())
                 : views.train.at(detail::sample_view(
                       options.seed, initial + sample, views.train.size()));
        const auto& k = v.camera.intrinsics_as<zsplat::PinholeIntrinsics>();
        auto decode = [&] {
            return decoder.load((views.images / v.name).string(), k);
        };
        TrainingStep result{};
        if (eval) {
            probe::begin(step, "eval_render");
            auto image = TrainingEvaluation::prepare(trainer).render(v.camera);
            image.clamp_(zt::Scalar(0.F), zt::Scalar(1.F));
            probe::begin(step, "eval_score");
            auto target = decode();
            result.loss = kernel::evaluation_dssim(image, target).item<float>();
            kernel::evaluation_mse(image, target);
        } else {
            probe::begin(step, "decode");
            auto target = decode();
            probe::begin(step, "prepare");
            // A fresh copy forces snapshot isolation. Every fixed replay
            // observes the same inputs and exercises the detached fallback.
            if (op == "fixed") {
                auto copy = trainer;
                result = copy.step(v.camera, target, v.id);
            } else {
                result = trainer.step(v.camera, target, v.id);
            }
        }
        probe::begin(step, "end");
        steps << step << ',' << op << ',' << sample << ',' << scale << ','
              << v.id << ',' << k.width << ',' << k.height << ','
              << trainer.iteration() << ',' << TrainingEvaluation::size(trainer)
              << ',' << trainer.capacity() << ','
              << TrainingEvaluation::sh_capacity(trainer) << ',' << result.loss
              << ',' << (result.memory.row_bytes != 0) << ','
              << result.memory.limit << '\n';
    }
    ZT_CHECK(step && plan.eof(), "empty or unreadable probe plan");
    steps.close();
    ZT_CHECK(steps, "probe write failed");
    probe::finish();
}
}  // namespace

int main(int argc, char** argv) {
    try {
        ZT_CHECK(
            argc == 5 && (std::string(argv[4]) == "nvtx" ||
                          std::string(argv[4]) == "trace"),
            "usage: zsplat_training_probe SCENE CHECKPOINT DIR trace|nvtx");
        run(argv[1], argv[2], argv[3], std::string(argv[4]) == "nvtx");
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
