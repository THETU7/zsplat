# 第四阶段实施方案：原论文光栅化与显式反向传播

细化 [ROADMAP.md](ROADMAP.md) 阶段 4 的交付路径。首版实现以本机
`/home/thetu/git/gaussian-splatting` 的原生实现为主要参考，覆盖其
`submodules/diff-gaussian-rasterization` 的前向与反向行为，并直接在 CUDA 上
实现：内核结构与参考实现对应，排序先用随 CUDA 工具链发布的 CUB（与参考
实现同款），CPU 等其它后端后续添加；在此基础上再逐步扩展新特性与新算子
（见[后续方向](#后续方向)）。zsplat 采用 MIT 许可证，光栅器依据
[论文](https://arxiv.org/abs/2308.04079)独立实现，参考实现只用于核对算法
行为，不复制其源码（其许可证为非商业研究与评估用途）。

## 现状盘点

已有基线：`GaussianCloud`（原始表示：log 尺度、logit 不透明度、未归一化
`wxyz` 四元数、0–3 阶球谐）、`PinholeCamera`（COLMAP 约定投影）、
`Scene`/`load_colmap_sparse`、`init_from_points`、PLY 交换。

ztensor（无 autograd，默认 CPU 构建）已提供逐元素、matmul、规约、
cumsum/cumprod、gather/scatter/index_add_/where/clamp 等算子，多数带 CUDA
实现；**没有排序算子**。GPU 后端按 `-DBUILD_CUDA_MODULE=ON` 开启（NVIDIA
CUDA；同一套源码经 `zt/cuda/Vendor.h` 重映射亦可编成 HIP），该宏由
`zt::ztensor` 以 PUBLIC 编译定义传播给使用方，并对外提供流管理
（`zt::cuda::GetStream()` 等）。排序不经过 zt：直接用 CUDA 工具链自带的
CUB（`cub::DeviceRadixSort`），不新增依赖。

## 总体设计

### 流水线与参考实现的对应

| 步骤 | 参考实现 | zsplat 组件 |
| --- | --- | --- |
| 逐高斯预处理（剔除、投影、Σ、EWA、conic、半径、SH 颜色） | `forward.cu` `preprocessCUDA` + `computeCov3D`/`computeCov2D`/`computeColorFromSH` | 4.1 投影与二维协方差 |
| tile 分箱与深度排序 | `rasterizer_impl.cu` `duplicateWithKeys` + `cub::DeviceRadixSort` + `identifyTileRanges` | 4.2 分箱与排序 |
| 逐像素前到后合成 | `forward.cu` `renderCUDA` | 4.3 前向合成 |
| 合成反向（重放混合） | `backward.cu` `renderCUDA` | 4.4 反向 · 合成部分 |
| cov2D 与投影反向 | `backward.cu` `computeCov2DCUDA` + `preprocessCUDA` 前半 | 4.4 反向 · 几何部分 |
| SH 与 cov3D 反向 | `backward.cu` `computeColorFromSH` + `computeCov3D` | 4.4 反向 · 外观与参数部分 |

前向把反传所需中间量存入 `RenderContext`（对应参考实现的
Geometry/Binning/Image 三组状态）：`radii`、屏幕中心、视深、`cov3D[6]`、
`conic_opacity`、SH 颜色与 clamp 标志、`tiles_touched`/`point_offsets`、
排序后的实例表与每 tile 区间、`final_T`、`n_contrib`，以及相机内参与位姿的
快照。反向从 `[3, H, W]` 的图像梯度出发，输出对 `GaussianCloud` 全部原始
参数的梯度。

公共接口形如 `render(cloud, camera, options, context, out_image)` 与
`raster_backward(context, dL_dimage, out_grads)`，放在 `include/zsplat/Raster.h`。
实现按 ztensor 的分层：`src/Raster.cpp` 做入口检查与主机侧编排，CUDA 内核在
`src/RasterCUDA.cu`（`BUILD_CUDA_MODULE` 门控）里按上表各步骤组织，入口按
张量设备分发——首个后端只有 CUDA，后续其它后端在同一分发点接入。内核在
`zt::cuda::GetStream()` 上启动，直接读写 `zt::Tensor::data_ptr`；
`RenderContext` 的中间量全部是设备张量。图像与梯度张量沿用参考实现的
`[3, H, W]` 通道在前布局。

### 与参考实现的有意偏离

1. **完整内参直投像素坐标。** 参考实现经 NDC 投影矩阵（隐含主点在图像中心）
   再 `ndc2Pix` 回像素；zsplat 直接用 `u = fx·xc/zc + cx`、`v = fy·yc/zc + cy`，
   EWA 雅可比同样用 `fx, fy`。像素采样点位于 `(i + 0.5, j + 0.5)`，与阶段 1
   的连续坐标约定一致；反向中 mean2D→mean3D 的链式法则也按 `fx, fy` 直接
   推导，不引入 `0.5·W` 的 NDC 缩放。这正是 ROADMAP 要求检验偏心主点的
   前提。近平面剔除（`zc ≤ 0.2`）之后再除以深度，无需参考实现的 `1e-7` 分母
   松弛。
2. **激活在光栅器内部完成。** 参考实现吃激活后的尺度/不透明度/归一化四元数，
   激活梯度由 PyTorch autograd 承担；ztensor 无 autograd，zsplat 的入口直接
   接受 `GaussianCloud` 的原始表示，反向输出对原始参数的梯度：log 尺度乘
   `exp(log_s)`，不透明度乘 `σ·(1−σ)`，四元数先归一化使用、反传时补上
   归一化雅可比（参考实现中该 `dnormvdv` 被注释，因其输入已归一化）。
3. **键位打包排序。** 沿用参考实现的做法：键为
   `tile_id << 32 | 深度位模式`（float 的位模式对正数保序，深度经近平面
   剔除后恒正），值是高斯 ID，`cub::DeviceRadixSort::SortPairs` 只排前
   `32 + tile 位数` 个低位。每高斯写入偏移用 ztensor 的一维 Int64 CUDA
   `cumsum(0)` 计算，再用 `item<int64_t>()` 回读实例总数。后续 CPU 后端
   可改为按 `(tile_id, 深度)` 浮点比较的稳定排序，语义等价。
4. **累加顺序的影响。** 同一像素内按排序序串行遍历，前向完全确定；反向中
   跨像素对逐高斯梯度的累加用 `atomicAdd`（与参考实现一致），顺序不定，
   浮点结果有微小抖动。有限差分与 golden 基线比较因此使用相对容差；如需
   严格确定性，后续可增加确定性的分段归约路径。
5. **数值常数对齐参考实现**，保证行为可对照：二维协方差加 `0.3` 低通方差、
   `α` 上限 `0.99` 与下限 `1/255`、透过率截止 `1e-4`、视野钳制
   `1.3·tan(fov/2)`（钳制发生时该方向梯度置零）、SH 颜色加 `0.5` 后 clamp
   到 0 并记录标志（反传时该通道梯度清零）、半径 `ceil(3·sqrt(λmax))` 且
   特征值判别式下限 `0.1`。`scale_modifier` 与背景色进入 `RenderOptions`。

## 分阶段交付

每个子阶段在 `-DBUILD_CUDA_MODULE=ON` 构建下独立构建、测试通过后提交
（默认 CPU 构建不编光栅化目标，保持现有测试全绿），Conventional Commits
（`feat(raster): …` / `test(raster): …`）。

### 4.1 投影与二维协方差

内容：逐高斯预处理内核：世界→相机（位姿旋转矩阵随内核参数传入，约定同
`PinholeCamera::world_to_camera`）；近平面剔除；
投影像素中心；激活与四元数归一化后按 `Σ = (RS)ᵀ(RS)` 组装 `cov3D[6]`；
EWA 二维协方差 `Σ' = J·W·Σ·Wᵀ·Jᵀ`（`J` 为 `fx, fy` 的 2×3 雅可比，先做
视野钳制）、加 `0.3` 后求逆得 conic；特征值定半径与覆盖 tile 矩形；按观察
方向求值 0–3 阶球谐颜色（加 0.5、clamp、记标志）。

交付：`src/RasterCUDA.cu` 预处理内核与 `src/Raster.cpp` 的设备分发、上下文
分配 + `tests/test_raster.cpp` 首批用例。

验收：640×480、`(fx, fy, cx, cy) = (400, 320, 300, 200)`、`R = I`、
`t = (-1, 0, 0)`，单个高斯置于 `(2, 1, 4)` → 屏幕中心 `(400, 280)`，与
`PinholeCamera::project` 一致；取旋转各向异性协方差（如绕 z 轴 45°），
conic 特征方向与半轴对照手算 EWA；半径覆盖 3σ 椭圆；近平面后的高斯被
剔除；三阶 SH 颜色对照实球谐闭式。

### 4.2 tile 分箱与深度排序

内容：由半径计算 `tiles_touched`（16×16 tile），设备端包含式前缀和得每高斯写入偏移；
`duplicateWithKeys` 内核生成键位打包的键值对（不可见高斯不产生实例）；
`cub::DeviceRadixSort::SortPairs` 排序得实例表；`identifyTileRanges` 内核
扫描得每 tile 的 `[start, end)` 区间。CUB 的临时空间先以 `nullptr` 探询
尺寸、再在设备上分配。

验收：小网格上手排实例序列——区间按 tile 单调，tile 内按深度从前往后；
零半径与被剔除高斯不出现；`tiles_touched` 总和等于实例数。

### 4.3 前向合成

内容：逐像素按区间顺序混合：`α = min(0.99, σ(logit)·G)`，`G` 为 conic 二次
型；跳过 `α < 1/255`；`T·(1−α) < 1e-4` 终止；`C += c·α·T`；输出
`C + T·bg`、`final_T`、`n_contrib`。`n_contrib` 记录最后参与合成的实例在
tile 区间内从 1 开始的位置，且透过率截止处的实例不参与合成。每 tile 一个 16×16 线程块，分批经共享
内存协作装载实例数据，与参考实现同构。

验收：两个不透明度 0.5、颜色红/绿的前后高斯，重叠像素手算
`C = 0.5·红 + 0.25·绿 + 0.25·bg`；交换深度结果随之交换（ROADMAP 验收）；
不透明度趋近 1 时后方高斯贡献趋近 0；空白像素等于背景色。

### 4.4 显式反向

内容：从后往前重放混合（用保存的 `final_T`、`n_contrib` 与实时累积的
`accum_rec`），得 `dL_dcolor`、`dL_dα` → `dL_dopacity`、屏幕空间中心梯度
`dL_dmean2D`（阶段 5 增密直接需要）与 `dL_dconic`；cov2D 反向经 `J`、`W`、
`t` 展开，得 `dL_dcov3D` 与均值梯度中的几何部分；投影反向把 `dL_dmean2D`
按 `fx, fy` 链式法则折回 3D；SH 反向得 `dL_dsh` 与方向归一化产生的均值
梯度；cov3D 反向得尺度与旋转梯度。最后统一乘激活雅可比，写出对原始参数
的梯度。

调用 `raster_backward(context, dL_dimage, grads)` 时，`context` 来自完整的
`render` 调用。前向在设备上保存求导所需的参数快照，调用者可在同一流上更新
原始参数。`dL_dimage` 是同设备的 float32 `[3, H, W]` 张量。`RenderGradients`
中六组参数梯度与 `GaussianCloud` 各字段同形，`means2D` 为 `[N, 2]`，单位为
像素。反向固定前向的剔除、排序和混合决策，并沿用参考实现对 `0.99` 上限的
直通梯度。

验收：3 个高斯、16×16 图像的小场景，深度序、可见性、半径与阈值
（`α` 远离 `1/255` 与 `0.99`、`T` 远离 `1e-4`）在扰动 ε 内不变，对全部
原始参数在设备上扰动并重渲染做中心差分，相对误差 `< 1e-2`（ROADMAP
验收）；单高斯 `dL_dmean2D` 与解析导数一致；红绿遮挡例的 `∂C/∂opacity`
与手算符号一致。

### 4.5 整合、示例与回归基线

内容：公开 `render`/`raster_backward` 与 `RenderOptions`；示例
`examples/render_check.cpp`（`zsplat_render_check <scene> [image_id]`）：加载
COLMAP 场景、`init_from_points` 生成初始高斯（`.to(cuda)` 后上设备）、渲染
一个已标定视图并写 PPM，打印实例数与耗时；小合成场景的图像与梯度作为
golden 张量入库（反向含原子累加，比较用相对容差），成为后续性能优化的
回归基线。可选 `scripts/compare_reference.py`：在本机已装
diff-gaussian-rasterization 的环境中，对同一模型与视图逐像素对照（手动
运行，不进 CTest）。CMake 接线：`BUILD_CUDA_MODULE=ON` 时 zsplat
`enable_language(CUDA)` 并设置与 ztensor 一致的 CUDA 标准与架构，
`src/Raster.cpp` 与 `src/RasterCUDA.cu` 入库、链 `CUDA::cudart`（CUB 头文件
随工具链提供）；光栅化测试与示例仅在开启 CUDA 模块时构建，CPU 默认构建
保持现有测试全绿。

验收：ROADMAP 阶段 4 全部验收项通过；CUDA 构建与默认 CPU 构建的 `ctest`
均全绿；示例在本机 `bicycle` 场景可渲染。

## 后续方向

阶段 4 交付后，按需推进：

- **其它后端。** CPU 后端：内核用 OpenMP 改写，排序换成浮点比较的稳定
  排序，复用同一 `RenderContext` 布局、同一组测试与 golden 基线（容差
  对照）；接入点即 `src/Raster.cpp` 的设备分发。HIP 后端：经 ztensor
  `Vendor.h` 的既有重映射直接编译 `.cu`，CUB 换成提供相同 API 的 hipCUB
  （rocPRIM）。
- **上游算子（ztensor）。** `repeat_interleave`（tile 实例展开的通用化）；
  若 CPU 后端需要通用排序，再上游化稳定 `sort`/`argsort`。按 AGENTS.md
  流程在 ztensor 分支开发，用 zsplat 光栅器验证真实调用场景。
- **光栅器特性。** 反深度输出（参考实现 `invdepth` 分支）、抗锯齿
  （`antialiasing` 标志的 `h_convolution_scaling` 语义）、`radii`/可见性
  过滤的公开接口。
- **性能。** SoA 参数布局、共享内存批量装载与寄存器缓存、并行分箱与排序
  融合；以 4.5 基线衡量，与参考实现的吞吐对照。
- **阶段 5 接口预留。** 屏幕空间中心梯度、`final_T`、逐高斯可见性已是
  反向输出的一部分，训练循环可直接消费。
