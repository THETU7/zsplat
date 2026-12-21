#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>

#include "training/JpegCache.h"

#include <gtest/gtest.h>

namespace {
TEST(JpegCacheLimit, ValidatesMiBAndOverflow) {
    EXPECT_EQ(zsplat::jpeg_cache_limit(nullptr), 512U << 20);
    EXPECT_EQ(zsplat::jpeg_cache_limit("0"), 0U);
    EXPECT_EQ(zsplat::jpeg_cache_limit("32"), 32U << 20);
    for (const auto* value :
         {"", "-1", "1.5", "2m", "17592186044416", "9999999999999999999999999"})
        EXPECT_THROW(zsplat::jpeg_cache_limit(value), std::runtime_error);
}

class JpegCacheTest : public testing::Test {
protected:
    const std::filesystem::path dir =
        std::filesystem::temp_directory_path() /
        ("zsplat-jpeg-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()));

    void SetUp() override {
        ASSERT_TRUE(std::filesystem::create_directory(dir));
    }
    void TearDown() override { std::filesystem::remove_all(dir); }

    std::string write(const char* name, const std::string& data) {
        auto path = dir / name;
        std::ofstream(path, std::ios::binary) << data;
        return path.string();
    }
};

TEST_F(JpegCacheTest, HitPromotesAndAvoidsFileRead) {
    zsplat::JpegCache cache(5);
    auto a = write("a", std::string("a\0", 2));
    auto b = write("b", "bbb");
    auto first = cache.load(a);
    EXPECT_EQ(*first, (std::vector<unsigned char>{'a', 0}));
    auto second = cache.load(b);
    EXPECT_EQ(cache.used_bytes(), 5U);
    std::filesystem::remove(a);
    EXPECT_EQ(cache.load(a), first);
    cache.load(write("c", "cc"));
    EXPECT_EQ(cache.evictions(), 1U);
    EXPECT_EQ(cache.used_bytes(), 4U);
    EXPECT_EQ(cache.load(a), first);
    EXPECT_NE(cache.load(b), second);
    EXPECT_EQ(cache.hits(), 2U);
    EXPECT_EQ(cache.misses(), 4U);
}

TEST_F(JpegCacheTest, OversizedBypassesAndExactFitEvictsMultiple) {
    zsplat::JpegCache cache(4);
    auto a = write("a", "a");
    auto first = cache.load(a);
    cache.load(write("b", "bb"));
    auto large = write("large", "12345");
    auto bypass = cache.load(large);
    EXPECT_EQ(bypass->size(), 5U);
    EXPECT_NE(cache.load(large), bypass);
    EXPECT_EQ(cache.used_bytes(), 3U);
    EXPECT_EQ(cache.load(a), first);
    cache.load(write("c", "1234"));
    EXPECT_EQ(cache.evictions(), 2U);
    EXPECT_EQ(cache.used_bytes(), 4U);
}

TEST_F(JpegCacheTest, ZeroDisablesCaching) {
    zsplat::JpegCache cache(0);
    auto a = write("a", "a");
    auto first = cache.load(a);
    EXPECT_NE(cache.load(a), first);
    EXPECT_EQ(cache.used_bytes(), 0U);
    EXPECT_EQ(cache.misses(), 2U);
}

TEST_F(JpegCacheTest, ReadFailuresDoNotPolluteCache) {
    zsplat::JpegCache cache(1);
    auto a = write("a", "a");
    auto first = cache.load(a);
    EXPECT_THROW(cache.load((dir / "missing").string()), std::runtime_error);
    EXPECT_THROW(cache.load(write("empty", "")), std::runtime_error);
    EXPECT_EQ(cache.load(a), first);
    EXPECT_EQ(cache.evictions(), 0U);
}
}  // namespace
