# zsplat

用 C++17 和 ztensor 学习、实现 3D Gaussian Splatting（3DGS）。当前入口是
`zsplat::GaussianCloud`，它用一组 `zt::Tensor` 表示场景中的高斯（含 0–3 阶球谐
系数）；示例从 CPU 张量构造点集，测试检查输入契约。`zsplat::PinholeCamera` 提供
遵循 COLMAP 约定的针孔投影，`zsplat::load_colmap_sparse` 读取 COLMAP 二进制稀疏
重建到与文件格式无关的 `zsplat::Scene`，`zsplat::init_from_points` 由稀疏点生成
初始高斯，`zsplat::load_gaussian_ply` / `save_gaussian_ply` 以 Graphdeco 原版
3DGS PLY 布局交换模型参数（解析基于内嵌的 [miniply](third_party/miniply)）。
从光栅化到训练的交付范围与验收方法见[分阶段实现计划](docs/ROADMAP.md)。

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

## 本机数据验收

`zsplat_colmap_check` 是路线图阶段 2 的验收工具：加载本机 Mip-NeRF 360 `360_v2`
场景，重投影 `IMAGE_ID=1` 观测到的稀疏点并输出中位数误差，再对照 `images_4`
缩放内参。在仓库根目录执行：

```sh
./build/zsplat_colmap_check bicycle
```

数据根目录来自环境变量 `ZSPLAT_DATA_ROOT`，未设置时读取根目录下被 git 忽略的
`.env.local`（内容形如 `ZSPLAT_DATA_ROOT=/path/to/360_v2`）。

`zsplat_init_check` 是阶段 3 的初始化验收工具：由场景稀疏点生成初始高斯并核对
中心、颜色、尺度和 PLY 往返。

```sh
./build/zsplat_init_check bicycle
```

`zsplat_ply_check` 是阶段 3 的 PLY 交换验收工具：读入一个 3DGS 模型、用 zsplat
重写并逐字段核对；当源文件使用参考实现的规范属性布局时，还要求数据段与原文件
逐字节一致。

```sh
./build/zsplat_ply_check /path/to/model.ply
```

`zsplat_render_check` 从 COLMAP 稀疏点初始化高斯，在 CUDA 上渲染指定图像。
省略图像 ID 时选择 ID 最小的注册图像。示例将结果写到当前目录的
`render_<image_id>.ppm`，并打印 tile 实例数和包含图像回读的耗时。

```sh
cmake -S . -B build-cuda -DCMAKE_CXX_COMPILER=clang++ -DBUILD_CUDA_MODULE=ON
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
./build-cuda/zsplat_render_check bicycle 1
```

## 训练与断点恢复

CUDA 构建在工具包提供 nvJPEG 开发库时会生成 `zsplat_train`。可以先运行固定
高斯数量的单视图实验，示例只优化球谐 DC 颜色，打印训练前后的 L1。

```sh
./build-cuda/zsplat_train synthetic 40
```

COLMAP 模式使用 nvJPEG 读取目标图像。传入场景目录和 JPEG 目录，程序按图像 ID
排序，留出 ID 最小的图像，并从其余图像采样训练。支持 `images_8` 等缩小后的
JPEG 目录，内参根据实际图像尺寸缩放。

```sh
SCENE=/path/to/360_v2/bicycle
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/bicycle 600
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/bicycle 200 \
    build-cuda/bicycle/training.ckpt
```

步数表示本次运行新增的迭代数。输出目录保存完整模型 `model.ply`、留出视图
`holdout.ppm` 和断点 `training.ckpt`，终端打印留出视图 PSNR。程序每 1000 步
及本次运行结束时写入断点。恢复时使用同一场景和图像目录。

库调用入口是 [`zsplat::Trainer`](include/zsplat/Training.h)。默认使用
`0.8 × L1 + 0.2 × (1 − SSIM) / 2` 和按参数组设置学习率的 Adam，逐步启用更高阶
球谐。增密根据可见高斯的平均屏幕空间梯度选择克隆或分裂，分裂沿最长主轴生成
两个较小的子高斯。裁剪移除低不透明度高斯，可选按屏幕半径裁剪。保留行沿用
Adam 动量，新行从零动量开始。断点包含训练设置、采样种子、迭代、当前球谐
阶数、全部模型参数、Adam 动量和增密统计。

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
