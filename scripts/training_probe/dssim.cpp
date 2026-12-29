// Isolate the cost of recomputing strip halos. Both layouts borrow the same
// allocation. Measure memory peaks separately with the training trace.
#include <cmath>
#include <iostream>

#include "ztensor/zt/cuda/Exception.h"
#include "ztensor/zt/cuda/Guard.h"
#include "ztensor/zt/cuda/Stream.h"
#include "ztensor/zt/TensorFactories.h"

#include "Event.h"
#include "raster/RasterInternal.h"
#include "training/TrainingLoss.h"

namespace {
struct Result {
    zt::Tensor loss, grad, map;
};

void measure(int w, int h, int calls) {
    const auto stream = zt::cuda::GetStream();
    const auto options = zt::TensorOptions().device(zt::Device(zt::kCUDA));
    auto sequence = zt::arange(3 * w * h, options).view({3, h, w});
    const auto x = .5F + .5F * sequence.sin();
    const auto y = .5F + .5F * sequence.cos();
    sequence = {};
    const auto full = zt::empty({9 * w * h}, options);
    const auto bounded =
        full.narrow(0, 0, zsplat::RasterWorkspace::photometric_scratch(w * h));
    zsplat::probe::Event start, end;
    for (bool contrast : {false, true}) {
        auto run = [&](const zt::Tensor& workspace) {
            Result r;
            r.loss = zsplat::detail::training_photometric(
                x, y, .2F, r.grad, contrast ? &r.map : nullptr, workspace);
            return r;
        };
        float loss_error, grad_error, map_error = 0.F;
        {
            const auto a = run(full);
            const auto b = run(bounded);
            loss_error = std::abs(a.loss.item<float>() - b.loss.item<float>());
            grad_error = (a.grad - b.grad).abs().max().item<float>();
            if (contrast) map_error = (a.map - b.map).abs().max().item<float>();
            ZT_CHECK(loss_error == 0 && grad_error == 0 && map_error == 0,
                     "DSSIM mismatch for {}x{}: loss {}, gradient {}, map {}",
                     w,
                     h,
                     loss_error,
                     grad_error,
                     map_error);
        }

        // Warm both launch geometries and the output allocator. Time whole
        // batches to avoid per-call synchronisation, including for small RGBs.
        for (int i = 0; i < 4; ++i) {
            run(full);
            run(bounded);
        }
        int batch = 0;
        for (int round = 0; round < 2; ++round) {
            for (bool limit : {false, true, true, false}) {
                const auto& workspace = limit ? bounded : full;
                ZT_CUDA_CHECK(cudaEventRecord(start.handle, stream));
                for (int i = 0; i < calls; ++i) run(workspace);
                ZT_CUDA_CHECK(cudaEventRecord(end.handle, stream));
                ZT_CUDA_CHECK(cudaEventSynchronize(end.handle));
                float ms = 0.F;
                ZT_CUDA_CHECK(
                    cudaEventElapsedTime(&ms, start.handle, end.handle));
                std::cout << w << ',' << h << ',' << contrast << ',' << ++batch
                          << ',' << (limit ? "bounded" : "full") << ',' << calls
                          << ',' << workspace.numel() * sizeof(float) << ','
                          << ms / calls << ',' << loss_error << ','
                          << grad_error << ',' << map_error << '\n';
            }
        }
    }
}
}  // namespace

int main() {
    try {
        const zt::CUDAScopedDevice guard{zt::Device(zt::kCUDA)};
        std::cout << "width,height,contrast,batch,layout,calls,scratch_bytes,"
                     "ms_per_call,loss_abs,grad_max_abs,map_max_abs\n";
        measure(5187, 3361, 16);
        measure(2594, 1681, 48);
        measure(1297, 840, 128);
        measure(389, 259, 512);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
