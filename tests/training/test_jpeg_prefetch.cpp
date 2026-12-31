#include <chrono>
#include <filesystem>
#include <fstream>
#include <vector>

#include "training/cuda/JpegDecoder.h"

#include <gtest/gtest.h>

namespace {
using zsplat::detail::JpegDecoder;

TEST(JpegPrefetch, AlternatingSizesReuseStorageUntilSustainedDownsize) {
    zsplat::detail::JpegPixels slot;
    const zt::Device device(zt::kCUDA);
    ASSERT_TRUE(slot.resize(17, 35, device));
    const auto* initial = slot.pixels.data_ptr();
    for (int i = 0; i < 8; ++i) {
        EXPECT_FALSE(slot.resize(1, 23, device));
        EXPECT_EQ(slot.pixels.numel(), 3 * 23);
        EXPECT_FALSE(slot.resize(35, 17, device));
        EXPECT_EQ(slot.pixels.size(2), 17);
        EXPECT_EQ(slot.pixels.data_ptr(), initial);
    }
    for (int i = 0; i < 3; ++i) EXPECT_FALSE(slot.resize(1, 23, device));
    EXPECT_TRUE(slot.resize(1, 23, device));
    EXPECT_EQ(slot.storage.numel(), 3 * 23);
    EXPECT_TRUE(slot.resize(5000, 5000, device));
    EXPECT_TRUE(slot.resize(1, 23, device));
}

TEST(JpegPrefetch, NormalizationMatchesByteConversionExactly) {
    auto bytes = zt::empty({3, 1, 257}, zt::TensorOptions().dtype(zt::kByte));
    for (int i = 0; i < bytes.numel(); ++i)
        bytes.data_ptr<uint8_t>()[i] = static_cast<uint8_t>(i);
    auto pixels = bytes.to(zt::Device(zt::kCUDA));
    auto expected = pixels.to(zt::kFloat) / 255.F;
    auto actual = zsplat::detail::jpeg_target(pixels);
    EXPECT_EQ((expected - actual).abs().max().item<float>(), 0);
    EXPECT_ANY_THROW(zsplat::detail::jpeg_target(expected));
}

TEST(JpegPrefetch, ValidatesOverride) {
    using zsplat::detail::jpeg_prefetch_enabled;
    EXPECT_TRUE(jpeg_prefetch_enabled(nullptr));
    EXPECT_TRUE(jpeg_prefetch_enabled("1"));
    EXPECT_FALSE(jpeg_prefetch_enabled("0"));
    EXPECT_THROW(jpeg_prefetch_enabled(""), std::runtime_error);
    EXPECT_THROW(jpeg_prefetch_enabled("2"), std::runtime_error);
}

class JpegPrefetchTest : public testing::Test {
protected:
    const zt::Device device{zt::kCUDA};
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("zsplat-prefetch-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));
    const zsplat::PinholeIntrinsics small{23, 17, 10, 10, 10, 10};
    const zsplat::PinholeIntrinsics large{35, 26, 10, 10, 10, 10};

    void SetUp() override {
        ASSERT_TRUE(std::filesystem::create_directory(dir));
    }
    void TearDown() override { std::filesystem::remove_all(dir); }

    // Generate odd-sized RGB fixtures without adding a JPEG library.
    std::string image(const char* name,
                      const zsplat::PinholeIntrinsics& d,
                      int color) const {
        auto pixels =
            zt::full({3, d.height, d.width},
                     color,
                     zt::TensorOptions().dtype(zt::kByte).device(device));
        return encode(name, pixels, NVJPEG_CSS_444);
    }

    std::string encode(const char* name,
                       zt::Tensor pixels,
                       nvjpegChromaSubsampling_t subsampling) const {
        using zsplat::detail::check_jpeg;
        nvjpegHandle_t handle{};
        check_jpeg(nvjpegCreateSimple(&handle), name);
        std::unique_ptr<nvjpegHandle, decltype(&nvjpegDestroy)> owner(
            handle, nvjpegDestroy);
        const cudaStream_t stream = zt::cuda::GetStream();
        nvjpegEncoderState_t state{};
        check_jpeg(nvjpegEncoderStateCreate(handle, &state, stream), name);
        std::unique_ptr<nvjpegEncoderState,
                        decltype(&nvjpegEncoderStateDestroy)>
            encoder(state, nvjpegEncoderStateDestroy);
        nvjpegEncoderParams_t params{};
        check_jpeg(nvjpegEncoderParamsCreate(handle, &params, stream), name);
        std::unique_ptr<nvjpegEncoderParams,
                        decltype(&nvjpegEncoderParamsDestroy)>
            settings(params, nvjpegEncoderParamsDestroy);
        check_jpeg(
            nvjpegEncoderParamsSetSamplingFactors(params, subsampling, stream),
            name);
        const auto height = pixels.size(1), width = pixels.size(2);
        nvjpegImage_t input{};
        for (int c = 0; c < 3; ++c) {
            input.channel[c] =
                pixels.data_ptr<uint8_t>() + (c * width * height);
            input.pitch[c] = static_cast<size_t>(width);
        }
        check_jpeg(nvjpegEncodeImage(handle,
                                     state,
                                     params,
                                     &input,
                                     NVJPEG_INPUT_RGB,
                                     static_cast<int>(width),
                                     static_cast<int>(height),
                                     stream),
                   name);
        size_t n = 0;
        check_jpeg(
            nvjpegEncodeRetrieveBitstream(handle, state, nullptr, &n, stream),
            name);
        std::vector<unsigned char> bytes(n);
        check_jpeg(nvjpegEncodeRetrieveBitstream(
                       handle, state, bytes.data(), &n, stream),
                   name);
        ZT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto path = (dir / name).string();
        std::ofstream(path, std::ios::binary)
            .write(reinterpret_cast<const char*>(bytes.data()),
                   static_cast<std::streamsize>(n));
        return path;
    }
};

#ifdef NVJPEG_FLAGS_UPSAMPLING_WITH_INTERPOLATION
TEST_F(JpegPrefetchTest, InterpolatesSubsampledChromaAcrossColorEdges) {
    // Equal luminance on both sides of a chroma block boundary. With
    // nearest upsampling the two middle pixels copy their outer neighbors.
    auto rgb = zt::full({3, small.height, small.width},
                        80,
                        zt::TensorOptions().dtype(zt::kByte).device(device));
    rgb[0].slice(1, 0, 16).fill_(160);
    rgb[1].slice(1, 16, small.width).fill_(121);
    const auto path = encode("edge.jpg", rgb, NVJPEG_CSS_420);
    zsplat::JpegCache cache(4096);
    JpegDecoder decoder(cache, device, true);
    auto image = decoder.load(path, small);
    decoder.prefetch(path, small);
    auto prefetched = decoder.load(path, small);
    EXPECT_EQ((image - prefetched).abs().max().item<float>(), 0.F);
    const auto red = image[0][8].cpu();
    const float* row = red.data_ptr<float>();
    EXPECT_GT(row[14] - row[15], .04F);
    EXPECT_GT(row[15] - row[16], .08F);
    EXPECT_GT(row[16] - row[17], .04F);
}
#endif

TEST_F(JpegPrefetchTest, ReusesAndResizesSlotsOnCallerStream) {
    auto a = image("a.jpg", small, 30);
    auto b = image("b.jpg", small, 150);
    auto c = image("c.jpg", large, 200);
    zsplat::JpegCache cache(0);
    JpegDecoder sync(cache, device, false);
    ASSERT_FALSE(sync.enabled());
    auto x = sync.load(a, small);
    auto y = sync.load(b, small);
    auto z = sync.load(c, large);
    ZT_CUDA_CHECK(cudaStreamSynchronize(zt::cuda::GetStream()));
    cudaStream_t stream{};
    ZT_CUDA_CHECK(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    const cudaStream_t home = zt::cuda::GetStream();
    {
        zt::cuda::CUDAStreamGuard guard(stream);
        JpegDecoder reader(cache, device, true);
        std::vector<zt::Tensor> targets;
        for (const auto& path : {a, b, b, a, c, c, a, b, c, c, b, a}) {
            const auto& d = path == c ? large : small;
            {
                zt::cuda::CUDAStreamGuard prefetch(home);
                reader.prefetch(path, d);
            }
            EXPECT_TRUE(reader.enabled());
            targets.push_back(reader.load(path, d));
        }
        EXPECT_EQ(zt::cuda::GetStream(), stream);
        size_t i = 0;
        for (const auto& expected : {x, y, y, x, z, z, x, y, z, z, y, x}) {
            EXPECT_EQ((targets[i++] - expected).abs().max().item<float>(), 0.F);
        }
        reader.prefetch(c, large);  // Cancellation with outstanding work.
    }
    ZT_CUDA_CHECK(cudaStreamDestroy(stream));
}

TEST_F(JpegPrefetchTest, SpeculativeFailureRetriesOnlyAtConsumption) {
    const auto path = image("a.jpg", small, 100);
    zsplat::JpegCache cache(4096);
    JpegDecoder reader(cache, device, true);
    reader.prefetch(path, large);
    EXPECT_FALSE(reader.enabled());
    EXPECT_THROW(reader.load(path, large), std::runtime_error);
    EXPECT_NO_THROW(reader.load(path, small));
    JpegDecoder missing(cache, device, true);
    const auto next = (dir / "missing.jpg").string();
    missing.prefetch(next, small);
    EXPECT_FALSE(missing.enabled());
    image("missing.jpg", small, 120);
    EXPECT_NO_THROW(missing.load(next, small));
}
}  // namespace
