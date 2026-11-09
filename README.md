# zsplat

用 C++17 和 ztensor 学习、实现 3D Gaussian Splatting（3DGS）。当前入口是
`zsplat::GaussianCloud`，它用一组 `zt::Tensor` 表示场景中的高斯。示例从 CPU
张量构造点集，测试检查输入契约。从针孔相机、COLMAP 加载到光栅化和训练的交付范围
与验收方法见[分阶段实现计划](docs/ROADMAP.md)。

## 构建与运行

需要 CMake 3.21 或更高版本、C++17 编译器、Eigen3 和 spdlog 的开发包。
默认构建测试，需要 GoogleTest。下面的命令在仓库根目录执行。

```sh
git submodule update --init third_party/ztensor
cmake -S . -B build -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Debug
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
./build/zsplat_basic
```

默认使用 CPU。只构建库时，可在配置命令中加上
`-DBUILD_TESTING=OFF -DZSPLAT_BUILD_EXAMPLES=OFF`。

## 与 ztensor 联调

默认构建使用父仓库锁定的 `third_party/ztensor` 提交。要立即测试相邻工作区中的
修改（包括尚未提交的改动），将 CMake 指向那份源码，使用单独的构建目录。

```sh
cmake -S . -B build-local -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Debug \
    -DZSPLAT_ZTENSOR_SOURCE_DIR=/home/thetu/code/ztensor
cmake --build build-local --parallel 4
ctest --test-dir build-local --output-on-failure
```

也可以直接在子模块中开发。先同步到 zsplat 记录的版本，再创建上游主题分支。
以下以 `feat/example-op` 为分支名。脚本默认推送到子模块的 `origin`。

```sh
scripts/ztensor.sh sync
git -C third_party/ztensor switch -c feat/example-op
# 在 third_party/ztensor 中修改、测试，并按 Conventional Commits 提交。
scripts/ztensor.sh push feat/example-op
```

如果要把同一提交交给本机的 ztensor 仓库，将仓库路径作为最后一个参数。
该命令在目标仓库创建或快进同名分支。

```sh
scripts/ztensor.sh push feat/example-op /home/thetu/code/ztensor
```

上游合并后，在 zsplat 中更新依赖。以下命令从干净的子模块工作区检出上游
`main`，运行前面的默认构建和测试后，再提交新的子模块指针。

```sh
git -C third_party/ztensor fetch origin main
git -C third_party/ztensor switch --detach FETCH_HEAD
cmake --build build --parallel 4
ctest --test-dir build --output-on-failure
git add third_party/ztensor
git commit -m "build(deps): update ztensor"
```

## 许可证

zsplat 采用 [MIT 许可证](LICENSE)。
