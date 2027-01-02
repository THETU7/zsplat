# zsplat

zsplat 是用 C++17 和 ztensor 实现的 3D Gaussian Splatting（3DGS）
训练与渲染库。它从 COLMAP 二进制稀疏重建读取相机和点云，以稀疏点初始化高斯，
在 CUDA 上训练和渲染，并以 Graphdeco 3DGS PLY 格式交换模型。

## 源码结构

公共接口位于 [include/zsplat](include/zsplat)。场景、相机、初始化和文件读写的实现位于 [src](src) 根目录。

| 模块 | 职责 | 测试 |
| --- | --- | --- |
| [kernel](src/kernel) | 光栅化、致密化、Adam 和光度损失的设备分派与实现 | [算子测试](tests/test_kernel.cpp) |
| [density](src/density) | 致密化策略、拓扑计划、行存储与显存预算 | [致密化测试](tests/density) |
| [training](src/training) | 训练预设与调度、优化循环、损失、断点和 COLMAP 任务 | [训练测试](tests/training/test_training.cpp) |
| [raster](src/raster) | 投影、分桶排序、合成和反向传播 | [光栅化测试](tests/raster/test_raster.cpp) |
| [viewer](src/viewer) | Qt 界面、Vulkan 预览、训练任务与 MCP 服务 | [MCP 集成检查](tests/viewer_mcp_check.py) |

算子按 ztensor 的目录约定组织。业务代码调用 `zsplat::kernel`，在
`src/kernel/<Op>.h` 声明接口，在同名 `.cpp` 按输入设备分派。
[共享数学函数](src/kernel/common)使用普通 C++ 头文件，包含四元数、采样、Adam 单步更新和球谐基函数。
主机与设备共用的函数用 `ZSPLAT_HOST_DEVICE` 标注，显式舍入由 [Platform.h](src/kernel/common/Platform.h) 处理。
[CUDA 实现](src/kernel/cuda)使用 `*CUDA.cu`，线程块配置、CUB 排序和 warp 归约留在该目录的
`.cuh` 中。新增后端时，在对应子目录（如 `cpu/` 或 `hip/`）实现算子，
补充分派分支和 CMake 源文件列表。光度损失和视图平滑保留通用张量路径，
完整渲染和训练目前仍需 CUDA。nvJPEG 解码和查看器互操作由各自目标单独构建。

## 构建与测试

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

渲染和训练使用 CUDA 构建。CUDA 测试需要可访问的 NVIDIA GPU，训练示例还需要
CUDA 工具包提供 nvJPEG 开发库。

```sh
cmake -S . -B build-cuda -DCMAKE_CXX_COMPILER=clang++ -DBUILD_CUDA_MODULE=ON
cmake --build build-cuda --parallel 4
ctest --test-dir build-cuda --output-on-failure
```

## 训练与断点恢复

先用 `zsplat_train` 运行固定高斯数量的单视图实验。示例只优化球谐 DC 颜色，
打印训练前后的 L1。

```sh
./build-cuda/zsplat_train synthetic 40
```

COLMAP 模式接受 `PINHOLE` 相机模型。场景目录须包含 `sparse/0/` 下的
`cameras.bin`、`images.bin` 和 `points3D.bin`。同时传入 JPEG 目录，可使用
`images_8` 等下采样图像，内参会按实际宽高分别缩放。程序留出 ID 最小的图像，
并从其余图像采样训练。

```sh
SCENE=/path/to/360_v2/bicycle
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/bicycle 600
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/bicycle 200 \
    build-cuda/bicycle/training.ckpt
```

COLMAP 训练按需在主机内存中缓存 JPEG 压缩数据，默认每个任务最多 512 MiB。
启动 CLI、Viewer 或 MCP 服务前可设置环境变量 `ZSPLAT_JPEG_CACHE_MIB`，值为非负
整数，设为 `0` 关闭缓存。超出容量时先淘汰最久未使用的图像，单张超过上限则
直接读取，保留已有缓存。上限只计缓存的 JPEG 字节，不包括索引、读取中的临时
数据和解码张量。命中后仍需 nvJPEG 解码。训练期间请保持源文件不变，任务结束
后释放缓存，断点续训时重新填充。

```sh
ZSPLAT_JPEG_CACHE_MIB=128 ./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/cache128 600
```

COLMAP 训练默认使用[单张异步预取](docs/JPEG_PREFETCH.md)。独立 CUDA 流
提前解码下一张 JPEG，两个 RGB 字节缓冲区交替使用。启动 CLI、Viewer 或 MCP
服务前可设置 `ZSPLAT_JPEG_PREFETCH=0` 切回同步解码，设为 `1` 或不设置时启用。
此开关独立于压缩缓存，不写入断点，续训可切换。预取不可用时记录警告并回退。
支持色度插值的 nvJPEG 版本在训练和评测时都会启用插值。旧工程在同一模型上的
分数也可能因此变化，[Room 复测](docs/EXPOSURE.md#mrnf-画质复测)单独计算了这部分影响。

[Mip-Splatting 抗混叠](docs/RASTER.md#mip-splatting-抗混叠) 的两项滤波默认都关闭。
新训练可单独添加 `--mip-variance 0.1` 或 `--smooth-3d`，也可一起使用。
续训由断点恢复。3D 平滑已写入 PLY，2D 方差需在渲染时指定相同的值。

```sh
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/mip 600 \
    --mip-variance 0.1 --smooth-3d
./build-cuda/zsplat_render_check "$SCENE" 1 --ply build-cuda/mip/model.ply --mip-variance 0.1
```

CUDA 渲染和新训练默认开启像素中心剔除和 warp 协作写入。新训练可加
`--no-stop-the-pop-binning` 关闭，续训保留断点设置。用 `zsplat_render_check "$SCENE" 1 --compare-binning --ply /path/to/model.ply`
与已有紧致分箱对照，详见[实测与算法](docs/RASTER.md#stopthepop-剔除与负载均衡)。

步数表示本次运行新增的迭代数。输出目录保存完整模型 `model.ply`、留出视图
`holdout.ppm` 和断点 `training.ckpt`，终端打印留出视图的 PSNR 和 SSIM。程序每 1000 步
及本次运行结束时写入断点。恢复时使用同一场景和图像目录。

库调用入口是 [`zsplat::Trainer`](include/zsplat/Training.h)。默认使用
`0.8 × L1 + 0.2 × (1 − SSIM) / 2` 和按参数组设置学习率的 Adam，逐步启用更高阶
球谐。增密根据可见高斯的平均屏幕空间梯度选择克隆或分裂，分裂沿最长主轴生成
两个较小的子高斯。裁剪移除低不透明度高斯，可选按屏幕半径裁剪。保留行沿用
Adam 动量，新行从零动量开始。断点包含训练设置、采样种子、迭代、当前球谐
阶数、全部模型参数、Adam 动量和增密统计。

连续 CUDA 图像默认使用[融合 D-SSIM 实现](docs/FUSED_DSSIM.md)。大图自动分条，
将反向系数的空间需求限制在 48 MiB，保留原图边界和归约顺序。CPU 和非连续
视图沿用张量实现。两条路径使用相同的窗口、边界和梯度定义，浮点归约顺序不同，
标量损失可能有舍入差异。

CUDA 训练使用[融合 Adam](docs/FUSED_ADAM.md)。没有外部快照或训练器副本时，
普通步和增密步都直接更新参数和动量。增密重排行时[复用一块临时缓冲区](docs/refine-adam/README.md)，
保护被多次读取的父行。持有快照时仍分离输出。断点保存完整球谐及两组动量。

新建 COLMAP 训练选择 `--preset mrnf` 时默认开启 `--compact-sh` 和 `--sparse-sh`。
高阶 SH 使用 FP16，两组高阶 Adam 动量各用 BF16，三阶融合路径延迟不可见行的更新。
用 `--no-sparse-sh` 只关闭稀疏更新，或用 `--no-compact-sh` 关闭两项并恢复 FP32。
其他预设默认使用 FP32，仍可显式开启这两项。
还可在 `--compact-sh` 基础上使用 `--compact-adam`，将高阶 SH 的两组动量压成每系数共 2 字节，其他参数的两组动量改为 BF16。此选项有损，独立于 `--sparse-sh`，默认关闭。续训从断点恢复这三项设置。
详见[高阶 SH 对照](docs/compact-sh/README.md)、[工作区复用、可见行反向与 Adam 压缩](docs/training-p6/README.md)、[小图工作区分档和增密显存对照](docs/training-p7/README.md)及[分阶段扩容与在线评估显存对照](docs/training-p8/README.md)。

新建训练默认使用 `legacy` 和 FP32。训练报告中的“常规组”显式启用了 `--preset mrnf --compact-sh --sparse-sh`，压缩组另加 `--compact-adam`。各阶段的启用条件、原图训练和混合分辨率显存对照见 [P9 报告](docs/training-p9/README.md)。

### 多视角评测

自适应 MRNF 训练默认使用 [warp 归约](docs/mrnf-warp/README.md)合并反向合成的密度统计写入。在 Adam 更新后，[融合内核](docs/mrnf-noise/README.md)原地更新统计窗口和最大半径，并按原随机序列扰动位置。[后续优化](docs/training-hotspots/README.md)进一步合并反向统计归约、延迟 SH 更新和 JPEG 归一化，减少评测临时显存。各报告均包含 garden 和 room 各 30000 步的优化前后对照。

[训练显存对照](docs/training-memory/README.md)包含与 LichtFeld Studio 的 30000 步实测。
紧凑 SH 的自适应 MRNF 在预算允许时提前预留接近上限的容量。
独立 COLMAP 训练程序还会在增密调整后清理进程显存池，查看器及嵌入式 Trainer 不触发全局清理。

[训练性能基线](docs/lf-baseline/README.md)记录了 zsplat 和 LichtFeld Studio 在相同数据上运行 MRNF 前 3000 步的吞吐率、显存和复测命令。

[高斯尺度与 Bicycle 细节对照](docs/mrnf-detail/README.md)记录 Room 和 Bicycle
各 30000 步的校正与原始画质、训练速度和显存，并与 LichtFeld-Studio 比较。
前几轮结果见 [SH 和几何 Adam 优化](docs/mrnf-optim/README.md)、
[光栅与曝光提速](docs/mrnf-speed/README.md)和[显存对照](docs/mrnf-memory/README.md)。

新建有调度的训练可加 `--seed 0 --benchmark`。例如以下命令在同一条 30000 步轨迹上采集 7000 和 30000 步结果。

```bash
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" "$OUT" 30000 \
  --preset vanilla --seed 0 --max-gaussians 500000 --benchmark
```

按文件名从第一张开始每八张留出一张。输出含划分、逐图指标、训练曲线、Refine 统计和待评分的渲染图。CLI 打印首张留出图的分数，再用 `benchmark mean` 报告所有留出图的算术平均。多视角 LPIPS、参考实现和批量汇总见 [2G 对照](docs/2g/README.md)。普通训练仍按最小 ID 留出一张。

### 训练预设与总步数

`--preset` 选择完整训练预设，`--density-policy` 可单独覆盖候选策略。省略预设时沿用
`legacy` 的固定学习率和不限总步数的训练方式。其余预设默认计划 30000 步。
位置参数中的步数只指定本次追加量。以下两次调用共执行一个 30000 步计划。

```sh
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/mrnf 7000 \
    --preset mrnf --total-steps 30000 --max-gaussians 1000000
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/mrnf 23000 \
    build-cuda/mrnf/training.ckpt
```

| 预设 | 默认候选策略 | 初始尺度倍率 / 不透明度 | 默认上限 | 增长截止 / 调整截止 |
| --- | --- | --- | ---: | --- |
| `legacy` | legacy，最长轴二分 | 1 / 0.1 | 100 万 | 15000 / 15000 |
| `vanilla` | legacy，局部高斯随机二分 | 1 / 0.1 | 100 万 | 15000 / 15000 |
| `mrnf` | mrnf | 0.1 / 0.5 | 500 万 | 27500 / 28500 |
| `mcmc` | mcmc | 0.1 / 0.5 | 100 万 | 25000 / 25000 |
| `igs+` | igs+ | 0.1 / 0.1 | 400 万 | 15000 / 15000 |

截止步不包含在对应阶段中。新预设按总步数相对 30000 的比例缩放事件时间和间隔，
正数四舍五入后至少为 1。调整发生在间隔的整数倍。新计划超过剩余步数会报错。
续训传断点和本次追加量，可另设本次显存预算。V9 保存已解析的调度。

`--preset mrnf` 启用结构误差评分、持续位置扰动和接近满额时的贡献淘汰与交换。
新任务使用两近邻距离初始化尺度，默认的 `init_scale=0.1` 对应两段距离之和的
四分之一，再按场景范围限幅。将该参数加倍会让初始尺度也加倍。训练每轮打乱
视角并逐一遍历，允许被截到黑色的球谐通道向亮处恢复。V22 和 V19 断点按种子和步数
重建视角顺序。V22 在增长初期分裂时同时缩小三轴和不透明度。V19 和 V10 续训保留
原有分裂规则。V10 还保留有放回的视角抽样、原有的颜色梯度和 Adam 参数。
单独传 `--density-policy mrnf` 保留旧版评分和满额交换。日志中 `retired` 已计入 `pruned`。
直接使用 C++ MRNF 预设时请将 `training_views` 设为实际训练视角数，COLMAP 入口自动计算。
详见 [2B 实现和验证](docs/DENSIFICATION_ROADMAP.md#2b--mrnf)。

`--preset mcmc` 默认按窗口内单视角混合误差峰值有放回采样（`--mcmc-sampling error`）。
改用 `--mcmc-sampling opacity` 可按存活行不透明度采样。两者默认每步施加协方差噪声，
可用 `--no-position-noise` 关闭。`relocated` 只计失活行回填，`appended` 是净增长。
V11 保存采样方式、噪声开关和误差峰值。单独传 `--density-policy mcmc` 沿用旧版单副本行为。
详见 [2C 实现和验证](docs/DENSIFICATION_ROADMAP.md#2c--mcmc)。

`--preset igs+` 按高误差和边缘联合评分无放回分裂。默认容量 400 万，按初始行数和
实际增长轮次生成二次预算曲线。日志中的 `igs_target` 是本轮目标，`gaussians` 是实际点数。
每 3000 步把不透明度上限重置为 0.1，下一轮暂停低不透明度裁剪。V12 保存初始行数和评分窗口。
旧断点和单独指定 `--density-policy igs+` 保留原有评分与 5% 增长规则。
详见 [2D 实现和验证](docs/DENSIFICATION_ROADMAP.md#2d--igs)。

C++ 调用 `training_preset(preset, scene_extent, total_steps, cap)` 获取配置，
用 `training_schedule(options, iteration, max_sh_degree)` 查看从 1 开始的绝对步调度。
新 MRNF 任务用 `mrnf_scene_extent(points, camera_extent)` 估计位置学习率所需的场景尺度。
从稀疏点初始化时将配置中的 `init_scale`、`init_opacity` 传给
`init_mrnf_from_points`（新 MRNF）或 `init_from_points`（其他预设）。
直接构造 Trainer 时会保留传入高斯的初值。

### 曝光和可选损失

查看器 **Loss & regularization → Exposure**、命令行 `--exposure-mode` 和 Agent
的 `exposure_mode` 共用以下模式。留空时沿用旧权重规则。

| 模式 | 参数值 | 学习的内容 |
| --- | --- | --- |
| Off | `off` | 关闭曝光校正 |
| Simple | `simple` | 每张图一个增益，对数增益正则化权重默认 0.001 |
| PPISP | `ppisp` | 每张图的曝光与色度变换，每台相机的暗角与响应曲线 |
| Exposure Correction | `exposure_correction` | PPISP 固定响应曲线为恒等映射，加入逐图局部曝光和色度残差网格 |

```sh
./build-cuda-rel/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda-rel/isp-run 7000 \
    --preset mrnf --total-steps 7000 --benchmark --seed 17 --max-gaussians 250000 \
    --exposure-mode exposure_correction --grid-start 1000
```

`--grid-start` 仅用于 Exposure Correction，默认从第 1000 步起启用网格。
计划短于该步数时不会训练网格。显式模式优先于 `--losses` 的 `exposure`，其他损失照常保留。
新建 Exposure Correction 使用 V18 保存逐图和逐相机参数、Adam 状态、网格和上次更新步。
旧 V17 工程保留原算法，独立 PPISP 继续写入 V17。新版 Exposure Correction 默认让 GPU
保留最近两张照片的网格及 Adam 状态，其余存放在主存。在启动 CLI、Viewer 或 Agent 服务前
设置 `ZSPLAT_GRID_CACHE=all` 可恢复全显存驻留。两种策略都在 GPU 上更新网格。
续训时省略模式及网格参数。[实现和双场景实测](docs/EXPOSURE.md)说明了与参考实现的区别。

新任务可用 `--losses` 传逗号分隔的 `名称=权重`。
新建 COLMAP 训练时，MRNF 预设搭配 MRNF 增密策略会根据初始点云和训练相机
自动选择 `log_radius`（0 到 0.0001），按三轴方差占比分配收缩梯度，减轻短轴过度收缩。
`--losses log_radius=0` 关闭，`--losses log_radius=.00005` 固定权重。
直接使用 C++ `training_preset` 时默认关闭。显式设置 `scale`、`log_scale`（包括 0）
或加载实验组合也会关闭自动选择。`log_scale` 保留逐轴等权收缩，两种对数权重不能同时为正。
见[高斯形状和边缘细节实测](docs/mrnf-shape/README.md)。
其他附加项默认关闭。
首项写 `preset` 可先加载下表中的实验组合，再覆盖单项。权重须有限且非负，0 关闭。
续训省略此选项。V13 保存原有权重及按图像 ID 索引的曝光和 Adam 状态。
`log_scale` 非零写 V20 前缀，`log_radius` 非零写 V21 前缀。续训沿用断点中的权重。

```sh
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/loss-test 200 \
    --preset mrnf --total-steps 200 --max-gaussians 58000 --losses preset,depth=0
```

| 训练预设 | `--losses preset` |
| --- | --- |
| mrnf | `exposure=.001,scale=.01,scale_decay=1,gradient=.05,fine=.02,rank=.001,depth=.01,sh=.001,dc=.0001,entropy=.001` |
| mcmc | `scale=.01,opacity=.01` |
| igs+ | `gradient=.05,fine=.02` |
| vanilla、legacy | 全关 |

各策略也可单独指定任意项。只有 `scale_decay` 需要有限计划，范围 [0,1]。
C++ 可给 `TrainingOptions` 的同名字段赋值（`scale`、`opacity` 分别对应
`scale_regularization`、`opacity_regularization`），或用
`static_cast<zsplat::LossWeights&>(options) = zsplat::loss_preset(options.preset);`。
使用新模式时将 `TrainingOptions::exposure_mode` 设为 `ExposureMode::PPISP` 或
`ExposureMode::Correction`，保持 `exposure=0`。使用 Simple 时保留默认模式并设正权重。
调用 `trainer.step(camera, target, image_id, camera_id)`，跨续训保持两种非负 ID 稳定。
单相机可省略 `camera_id`。新建 Exposure Correction 时建议在第一步前调用
`trainer.register_exposure_views(image_ids, camera_ids, total_views)`，两个 ID 列表只包含训练图，
总数包含留出图，用于网格平滑项归一化。COLMAP 入口自动完成登记。流式输入也可逐步添加照片，
全局曝光与色度在所有已登记照片上保持零均值。只有一张照片时全局增益固定为 1。
`trainer.exposure_gain(id)` 只返回全局增益，未登记图像返回 1。

**Exposure Correction** 默认报告邻帧校正后的 PSNR 和 SSIM，同时保留原始指标。
`--benchmark` 的 `views.csv` 逐图记录，`curve.csv` 按视角取平均，两者的 `psnr`、`ssim`
是校正值，`raw_psnr`、`raw_ssim` 沿用原始浮点渲染的评测方式。其他曝光模式仍以原始值为主。
预览、`holdout.ppm`、`.rgb` 和 PLY 保持原样。校正后的 SSIM 只统计完整窗口，
与历史原始值的边缘处理不同，详见[评测口径和实测](docs/EXPOSURE.md#评测口径)。

日志中 `loss` 等于 `photometric` 加各项加权贡献。`gain` 为本步前向增益，
`scale_weight` 为当前尺度权重。留出评估还打印原始渲染的边缘 RGB MSE。
详见[公式和双场景消融](docs/DENSIFICATION_ROADMAP.md#2e--曝光损失与正则化)。

### 致密化策略

新训练通过 `--density-policy` 选择策略。梯度策略包括 `legacy`、`topk`、`weighted`。`legacy` 按输入行顺序分配剩余名额。
`topk` 优先选择平均梯度分数最高的候选，同分按行号。`weighted` 按正分数无放回采样，零权重不补位。三种模式都先裁剪再计算剩余预算，
已有点数超过上限时停止增长。加 `--abs-gradient` 可在逐像素规约前取投影梯度分量的绝对值，
只改变候选评分。

另有五种实验策略。用 `error` 或 `edge` 单独测量误差或边缘，`igs+` 联合两者，
`mcmc` 按不透明度重定位，`mrnf` 增加衰减和满额交换。这五种模式可加
`--position-noise` 扰动新增点对，与 `--abs-gradient` 不兼容。所有策略都可用
`--max-gaussians N` 覆盖预设的增长上限。续训省略这些参数，使用断点设置。

```sh
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/topk 600 --density-policy topk --abs-gradient
```

库调用使用 `TrainingOptions::density_policy` 和 `abs_gradient`。如需单独读取混合贡献，
调用 `raster_backward(context, image_gradient, grads, true)`，从 `grads.density_stats` 读取
每行的绝对梯度 x、y、参与像素数、混合权重和及峰值。详见[致密化路线图](docs/DENSIFICATION_ROADMAP.md)。

#### 策略实现

[训练预设与调度](src/training/TrainingSchedule.cpp)解析完整计划。[每步控制](src/density/Density.cpp)决定要收集的统计、是否生成结构误差图以及位置扰动的时机。梯度路径直接生成计划，其余路径由 [MapCUDA.cpp](src/kernel/cuda/MapCUDA.cpp) 分派。

| 模块 | 负责的行为 |
| --- | --- |
| [vanilla](src/kernel/cuda/VanillaCUDA.cu) | 屏幕梯度统计，Legacy、Top-K 和 Weighted 选点，确定性或 Vanilla 随机分裂 |
| [mrnf](src/kernel/cuda/MrnfCUDA.cu) | 贡献历史、遮挡保护、淘汰、交换与调整前扰动，兼容六列旧策略 |
| [mcmc](src/kernel/cuda/McmcCUDA.cu) | 多副本重定位、联合校正与调整后持续噪声 |
| [igs](src/kernel/cuda/IgsCUDA.cu) | 中位数归一化、分级采样、增长曲线与恢复期保护 |
| [legacy](src/kernel/cuda/LegacyCUDA.cu) | Error、Edge、旧版 IGS+ 和单副本 MCMC 的六列图像评分路径 |

各模块共享 [采样](src/kernel/common/Sampling.h)、[统计](src/kernel/cuda/StatisticsCUDA.cu)和[行映射](src/kernel/cuda/TopologyCUDA.cu)，通过 [DensityPlan](src/density/DensityPlan.h) 交给[存储层](src/density/DensityStorage.cpp)执行。[显存预算](src/density/DensityBudget.cpp)只约束追加量。单独指定策略和恢复旧断点时，仍按保存的预设、策略及版本字段选择路径。

### Refine 显存预算

训练器在 GPU 上预留行空间。渲染、训练、PLY 和断点只读取活跃行。默认按当前设备空闲显存扣除 64 MiB 余量，
再估算本轮排序、行映射和扩容的开销。用 `--refine-mib N` 进一步限制允许追加点的预算，单位为 MiB。
省略或传 0 使用自动预算。新训练和续训均可指定，断点只保留原有点数上限和训练计划。C++ 用
`Trainer::set_refine_budget(bytes)` 设置字节数。

```sh
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/limited 100 \
    --preset igs+ --total-steps 600 --max-gaussians 58000 --refine-mib 1
./build-cuda/zsplat_train colmap "$SCENE" "$SCENE/images_8" build-cuda/limited 500 \
    build-cuda/limited/training.ckpt
```

每轮日志的 `requested_append` 为应用点数上限并扣除回填后的追加请求，`appended` 为实际追加。
`append_limit` 为 `none`、`budget`（手动预算）或 `cuda`（设备余量）。
`capacity` 包含空闲行，`allocations` 计持久缓冲区整组分配次数，含初始化。
预算不足时仍可裁剪、回填和优化已有点。预算只控制追加决策，无法限制整个进程的显存峰值。
基础训练、调整工作区和其他进程仍需足够显存。详见[估算与实测](docs/DENSIFICATION_ROADMAP.md#2f--gpu-存储与显存预算)。

## 渲染与数据检查

`zsplat_render_check` 从 COLMAP 稀疏点初始化高斯，并渲染指定图像。省略图像
ID 时选择 ID 最小的注册图像。示例在当前目录写出 `render_<image_id>.ppm`，
并打印 tile 实例数和包含图像回读的耗时。

```sh
./build-cuda/zsplat_render_check /path/to/360_v2/bicycle 1
```

`zsplat_colmap_check` 检查稀疏点重投影及 `images_4` 的内参缩放，
`zsplat_init_check` 检查高斯初始化与 PLY 往返。两者从
`ZSPLAT_DATA_ROOT` 环境变量或仓库根目录的 `.env.local` 读取数据根目录。
`zsplat_ply_check` 读写模型并逐字段核对数值，规范属性布局还会校验数据段的字节一致性。

```sh
export ZSPLAT_DATA_ROOT=/path/to/360_v2
./build/zsplat_colmap_check bicycle
./build/zsplat_init_check bicycle
./build/zsplat_ply_check /path/to/model.ply
```

## 静态模型查看器

查看器默认关闭。构建需要 Qt 6 Widgets、Qt 6 Network、Vulkan 开发库和 `glslc`，
运行需要支持 Vulkan 的图形设备和 Qt SVG 图标插件。可以打开 Graphdeco 二进制 PLY，选择
COLMAP 稀疏目录后可显示相机视锥，并从工具栏跳转到数据集相机。

```sh
cmake -S . -B build-viewer -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Release -DZSPLAT_BUILD_VIEWER=ON
cmake --build build-viewer --parallel 4
./build-viewer/zsplat_viewer /path/to/model.ply --colmap /path/to/scene/sparse/0
./build-viewer/zsplat_viewer_check
```

不带参数启动时，欢迎页提供最近打开的五个路径。可拖入单个 PLY 文件、COLMAP
稀疏目录或含 `sparse/0` 的数据集根目录。打开目录只加载相机，不启动训练。
最近路径和窗口布局保存在本机 Qt 设置中。正常关闭窗口后，下次启动恢复窗口位置、
侧栏尺寸、面板分区和训练分组状态。`View → Reset layout` 恢复默认布局。
在 **Language / 语言** 菜单中选择跟随系统、简体中文或 English，立即切换并记住
选择。构建时若有 Qt Linguist 的 `lrelease`，查看器会嵌入编译后的翻译资源，
否则直接读取内嵌的 TS 词条。

视口左侧浮动工具依次为旋转、平移、缩放、居中和专注模式。前三项切换左键
拖动方式，默认旋转。右下角 XYZ 指示器随相机旋转，可在 `View` 中独立关闭。
按 `F11` 切换专注模式，按 `Esc` 退出。右键、中键或 Shift 加左键拖动平移，滚轮缩放，
`F` 将模型居中并重置旋转中心。左键双击视口中的模型可将命中的三维点平滑移到画面
中央，随后左键旋转会围绕该点进行。双击背景保持原视角。
也可以从窗口工具栏打开 PLY 和 COLMAP 目录。
在右侧[渲染 → 相机](docs/VIEWER.md#投影与标准视图)中选择投影模型并编辑参数。支持透视、正交、鱼眼、
360° 全景、OpenCV 和薄棱镜鱼眼。小键盘 5 切换透视和正交，1、3、7 选择前、
右、顶视图。COLMAP 加载和 CUDA 训练仍只支持无畸变针孔相机。

右侧 `Scene` 显示当前高斯模型和相机。输入图像名称或 ID 筛选，双击相机
跳转，双击模型居中。右侧复选框分别控制模型和相机视锥。拖动分隔条可调整
场景树高度。打开 PLY 自动切到 `Rendering`，训练启动时切到 `Training`。

`Rendering` 可调整背景、坐标轴、相机视锥、地面网格、SH 阶数上限、Mip、
渲染比例及高斯近远裁剪距离。渲染比例只改变内部计算分辨率，截图保留视口尺寸。
修改垂直视场角会切到自由相机，重新跳转时恢复数据集内参。预览设置不修改
训练参数，训练期间预览 Mip 跟随训练配置。

在工具栏、渲染面板或视口内用数字键切换预览。静态模型和训练预览共用这些设置。

| 按键 | 模式 | 用途 |
| --- | --- | --- |
| `1` | RGB | 查看彩色模型 |
| `2` | 深度 | 默认用 LichtFeld 色带显示中值深度，可切换到加权平均深度、灰度或 Turbo 色带 |
| `3` | 法线 | 查看从加权平均深度估算的相机空间表面法线 |
| `4` | Alpha | 查看累计不透明度，白色为不透明，黑色为透明 |

`zsplat_viewer_check` 使用合成场景检查透明合成、深度映射、单点深度、
倾斜平面法线和遮挡边界。可进一步用下方 MCP 集成脚本检查实际窗口。

状态栏按约一秒的采样窗口显示实际呈现帧率，静止时显示 `Idle`。
Linux 下，VRAM 通过 NVIDIA NVML 显示当前显卡的已用显存和总显存，包含 CUDA
训练、渲染及其他进程的用量。无法读取时显示 `VRAM unavailable`。
训练时显示本次运行的平均迭代速度，
剩余时间按剩余步数估算，不包含最终保存。

同一构建启用 `BUILD_CUDA_MODULE=ON` 后，可在 NVIDIA GPU 上比较固定相机的
Vulkan 和 CUDA RGB。传入模型、稀疏目录和图像 ID 时，校验以最长边不超过
1024 像素的渲染尺寸同比缩放焦距和主点。

```sh
./build-viewer/zsplat_viewer_check --cuda
./build-viewer/zsplat_viewer_check --cuda /path/to/model.ply /path/to/scene/sparse/0 1
```

### CUDA/Vulkan 模型交接

在 Linux 上同时启用 `ZSPLAT_BUILD_VIEWER` 和 `BUILD_CUDA_MODULE`，
构建后在支持 Vulkan 1.2 和外部时间线信号量的 NVIDIA GPU 上运行验收示例。
参数是 CUDA 设备序号，默认为 0。示例按设备 UUID 选择同一块 Vulkan GPU，
从 CUDA 流发布合成模型，并对照静态上传路径校验 Vulkan 渲染结果。

```sh
cmake -S . -B build-cuda-viewer -DCMAKE_CXX_COMPILER=clang++ \
    -DCMAKE_BUILD_TYPE=Release -DZSPLAT_BUILD_VIEWER=ON -DBUILD_CUDA_MODULE=ON
cmake --build build-cuda-viewer --parallel 4
./build-cuda-viewer/zsplat_viewer_interop_check 0
```

### 窗口内训练

同一 Linux 构建提供训练面板，需要 CUDA 工具包中的 nvJPEG。在右侧
`Dataset` 填写含 `sparse/0` 的场景目录、JPEG 目录和输出目录。在
`Training settings` 选择预设和本次新增步数（`Run steps`），点击
`Start training`。选择 `training.ckpt` 后可续训，训练计划从检查点恢复。
`View → Training panel` 可切换到训练面板。训练时参数锁定，仍可折叠分组、
查看实时 Loss 曲线或停止任务。保存完成后可点击 `Open output folder`。

在预设下方的 `Max Gaussians` 可直接设置增密时的高斯数量上限。
MRNF 默认为 5,000,000，IGS+ 为 4,000,000，其他预设为 1,000,000。
初始点云超过上限时不会被截断。展开下方各组可调整增密时机、裁剪阈值、
学习率、初始化和损失参数。点击数值旁的 ↶ 恢复当前预设值。
续训沿用检查点中的参数。详见[训练参数](docs/VIEWER.md#训练参数)。

也可以从命令行启动。

```sh
SCENE=/path/to/360_v2/bonsai
./build-cuda-viewer/zsplat_viewer --train "$SCENE" --images "$SCENE/images_8" \
    --output build-cuda-viewer/bonsai --steps 600
```

默认每 10 步尝试发布一次模型。面板分别显示已完成的训练迭代和当前图像对应的
模型迭代，拖动、缩放和数据集相机跳转在训练时也可用。正常结束后保持当前视角，
继续显示最后一次迭代的模型。输出目录保存 `model.ply` 和 `training.ckpt`。
重启后可用 `Open PLY…` 打开完整模型，或用 `--resume` 继续训练。
`--cuda-device` 选择 CUDA 设备序号，`--publish-every` 调整预览发布间隔。

## 库接口

Qt/Vulkan 查看器的架构和分阶段验收条件见 [训练与模型查看器方案](docs/VIEWER.md)。

### 从 MCP 客户端操作查看器

启动要控制的窗口，在 MCP 客户端添加 Streamable HTTP 地址
`http://127.0.0.1:45677/mcp`。例如，用 Codex CLI 连接运行中的窗口。

```bash
./build-viewer/zsplat_viewer --mcp-port 45677
codex mcp add zsplat --url http://127.0.0.1:45677/mcp
```

客户端通过 `tools/list` 获取参数。用 `scene.open_ply` 和 `scene.open_colmap`
打开模型和相机。调用 `camera.list` 查找 COLMAP 图像 ID，再调用
`camera.jump_to`。相机操作返回后，`viewport.capture` 返回下一帧的 PNG
和帧 ID。路径按查看器进程的工作目录解析，客户端可直接传绝对路径。

CUDA 查看器还注册 `training.start`、`training.stop` 和 `training.get_status`。
启动时传入场景、JPEG 和输出路径，可选传入断点以续训。状态分别报告训练迭代和
显示的模型迭代，最后报告 PLY 与断点路径。

新启动一个测试窗口并保持可见。以下 Python 标准库脚本会切换语言和场景，检查相机、
四种模式的 PNG 捕获，以及不同渲染比例下的拾取和旋转中心。测试会更新最近打开的路径。
在含窗口内训练的构建中，附加 `--training` 还会验证实时预览、训练结束后的浏览、
续训和取消。

```bash
python3 tests/viewer_mcp_check.py 45677 /path/to/model.ply /path/to/scene/sparse/0
# CUDA 查看器可追加
# --training /path/to/scene /path/to/scene/images_8 /path/to/new-output
```
查看器的 MCP 接入规划及用户操作覆盖要求见
[原生 AI Agent 操作](docs/VIEWER.md#原生-ai-agent-操作)。

- [Camera.h](include/zsplat/Camera.h) 定义统一的相机内参、位姿、投影和反投影。场景中的共享标定为 `SceneCamera`，用 `camera_for(scene, image)` 创建带位姿的 `Camera`。
- [Colmap.h](include/zsplat/Colmap.h) 加载稀疏重建，[Init.h](include/zsplat/Init.h) 初始化高斯。
- [GaussianCloud.h](include/zsplat/GaussianCloud.h) 定义原始参数约定，[Ply.h](include/zsplat/Ply.h) 定义 PLY 交换格式。
- [Raster.h](include/zsplat/Raster.h) 定义 CUDA 前向渲染与显式反向接口。实现约定见 [CUDA 光栅器](docs/RASTER.md)。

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
