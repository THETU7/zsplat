# 3DGS 光栅化改进调研

以 zsplat 的原版 3DGS 路径做基准，逐项复现公开方法，量化每项改动带来的变化。本文重点覆盖光栅化、透明合成和训练反向，并记录会影响对比的模型与训练策略。LichtFeld-Studio 对照基于 2026-12-12 的本地版本 `405ef3e4b`。[3DGS 原论文](https://arxiv.org/abs/2308.04079) · [LichtFeld-Studio 对照版本](https://github.com/MrNeRF/LichtFeld-Studio/tree/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2)

## 两个项目的光栅化路径

| 路径 | 投影、分箱与合成 | 代码 |
| --- | --- | --- |
| zsplat CUDA 训练 | 针孔相机，EWA 雅可比投影，二维协方差加 `0.3I`。用最大特征值导出的 3σ 方框分配 16×16 tile，再默认使用两段稳定排序，可选 `(tile ID, 中心深度)` 打包键排序。默认紧致分箱在原版方框内裁掉低于混合阈值的 tile。每像素做前向 alpha 合成，反向逆序重放，默认启用 warp 内梯度规约和 8×8 子块调度。 | [实现约定](RASTER.md) · [CUDA 内核](../src/kernel/cuda/RasterCUDA.cu) |
| zsplat Vulkan 查看器 | 保留原版深度顺序，用 opacity 椭圆收紧 CUDA 半径方框内的 tile，再排序、合成。CUDA 紧致分箱沿用相同的椭圆裁剪思路。 | [投影和分箱 shader](../src/viewer/shaders/project.comp) · [Vulkan 调度](../src/viewer/GaussianRaster.cpp) |
| LichtFeld-Studio CUDA FastGS | 常规训练路径。支持 opacity 椭圆分箱、按规模选择打包排序或两段稳定排序、可选屏幕空间 Mip filter。反向有子 tile 和 warp 级梯度规约等内核变体。 | [训练分派](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/trainer.cpp#L9436) · [FastGS 实现及出处](https://github.com/MrNeRF/LichtFeld-Studio/tree/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization) |
| LichtFeld-Studio CUDA gsplat/GUT | 开启 GUT 的训练路径。用无迹变换投影并按像素射线求值 3D 高斯，可处理鱼眼等非线性相机。论文还讨论滚动快门和二次射线，本地训练调用的第二组相机位姿传空。 | [GUT 调用](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/gsplat_rasterizer.cpp#L536) · [3DGUT 论文与演示](https://research.nvidia.com/labs/toronto-ai/3DGUT/) |
| LichtFeld-Studio Vulkan 查看器 | 随渲染模式、输出用途和设备能力分派，包含常规 alpha 合成、GUT、HiGS 宏 tile，以及基础随机累积和 SteadySplats。精确深度、部分覆盖层和确定性导出会限制随机路径。 | [查看器分派](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/visualizer/rendering/vksplat_viewport_renderer.cpp#L2612) · [Vulkan 渲染器](https://github.com/MrNeRF/LichtFeld-Studio/tree/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/rendering/rasterizer/vulkan) |

## 各项改进分别解决什么

| 改进 | 改动和作用 | 代价与对照点 |
| --- | --- | --- |
| **紧致 tile 分箱** | 原版方框容易把大量空 tile 分配给细长或旋转的高斯。用达到混合阈值的二维椭圆求紧 AABB，再按 tile 行或列裁出有效区间，减少实例、排序显存和无效像素求值。 | 要额外计算相交，收益取决于高斯形状和分辨率。FastGS 按 opacity 阈值定义支持域，阈值椭圆可能超出原版 3σ 方框并带来新增贡献。因此先在原版方框内收紧，再单独比较按阈值定义完整支持域。 [Speedy-Splat](https://speedysplat.github.io/) · [FlashGS](https://arxiv.org/abs/2408.07967) |
| **两段稳定排序** | 先按深度排序可见高斯，再依照该顺序生成实例，最后只按 tile ID 稳定排序。实例多于可见高斯时，更多数据走窄键排序，可降低带宽。 | 额外一次可见高斯排序和索引重排。FastGS 在小规模帧保留打包键路径。两种模式应检查逐 tile 的实例顺序，尤其是同深度 tie。 [Splatshop](https://onlinelibrary.wiley.com/doi/full/10.1111/cgf.70214) |
| **反向梯度规约和任务切分** | zsplat 的像素线程会向同一个高斯做多次全局原子加。可先在 warp 内合并梯度，再探索按高斯批次或子 tile 分派重放，减少争用和 tile 间负载不均。 | 规约、快照和重放也消耗寄存器、显存或带宽，适合分别测。FastGS 有多种反向路径，Taming 3DGS 是其高效反向的参考之一。 [Taming 3DGS](https://arxiv.org/abs/2406.15643) |
| **Mip-Splatting 抗混叠** | 2D 滤波近似像素面积积分，增加屏幕协方差的同时用行列式比补偿峰值 opacity，减少缩小或降分辨率时的增亮与混叠。3D 平滑从训练相机的采样率约束最小有效尺度，缓解放大时的侵蚀和高频伪影。 | [已实现独立开关和缩放对照](RASTER.md#mip-splatting-抗混叠)，默认均关闭。真实场景多尺度重训评估待做。FastGS 的 `mip_filter` 默认关闭，开启后在加滤波前后分别计算协方差行列式来补偿 opacity。 [Mip-Splatting](https://arxiv.org/abs/2311.16493) · [FastGS 二维滤波代码](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/include/kernels_forward.cuh#L275) |
| **StopThePop 局部重排序** | 两个重叠高斯的中心深度会随相机转动交换，整片像素可能同时跳色。按射线估计局部深度，通过层次队列逐步细化顺序，缓解 popping。 | 每像素完整排序可作小场景参考，实际路径要权衡队列大小和额外求值。[剔除与负载均衡](RASTER.md#stopthepop-剔除与负载均衡) 已在 CUDA 紧致分箱中默认开启，完整局部重排序仍待独立验证。 [StopThePop](https://arxiv.org/abs/2402.00525) |
| **逐射线 3D 求值与 Hybrid Transparency** | 逐射线计算高斯最大响应可缓解近景大高斯受局部线性投影产生的形变。Hybrid Transparency 对前部少量贡献按序合成，尾部做顺序无关近似，减少透明排序成本。 | 求值方式和合成方式分别影响画面。用近景大高斯观察形变，用多层半透明重叠比较尾部近似误差。FastGS 的架构说明引用该工作，默认投影内核仍可见 EWA 协方差计算。 [Hybrid Transparency](https://doi.org/10.1111/cgf.70014) |
| **3DGUT 非线性投影** | 将 3D 高斯的 sigma points 经完整相机投影得到屏幕覆盖，再沿像素射线在 3D 中求值。鱼眼、畸变针孔等相机可以沿用 tile 光栅框架。 | sigma points、射线生成、相交和梯度都要验证。可先拆出针孔逐射线求值，再加 UT 和鱼眼测试。LichtFeld-Studio 的 GUT 是单独的训练分支。 [3DGUT](https://research.nvidia.com/labs/toronto-ai/3DGUT/) |
| **HiGS 宏 tile** | 用粗 tile 分箱与排序，用更细的 tile 混合，在有界的深度批次内用 bitmask 分发。这能减少大分辨率下重复的实例并限制中间缓冲峰值。 | 增加 mask、分批合成和调度复杂度。对比普通 tile 时要同时记录峰值显存、投影/排序/合成耗时。LichtFeld-Studio 将其接入 Vulkan 查看器。 [HiGS](https://research.nvidia.com/labs/sil/projects/higs/) |
| **随机透明合成与 SteadySplats** | StochasticSplats 用概率采样估计透明合成，把显式排序成本换成采样方差。SteadySplats 引入空间与时间重采样，论文还包含面向低方差的训练。 | 要看单帧噪声、静止时收敛速度、移动时闪烁和显露区域拖影。LichtFeld-Studio 提供两种随机显示模式，需单独核对查看器与论文训练部分。 [StochasticSplats](https://ubc-vision.github.io/stochasticsplats/) · [SteadySplats](https://derthomy.github.io/SteadySplats/) |

紧致分箱可从 zsplat 的 `α = opacity · exp(-q/2)` 直接推导。对于 `α ≥ 1/255`，屏幕二次型满足 `q ≤ 2 ln(255 · opacity)`。等式对应椭圆边界，所以仅靠 3σ 方框尺寸推不出实际混合支持域。同一个方法的两个实验可以分别回答「过滤原版不会混合的 tile 能省多少」和「完整 opacity 支持域会改变哪些像素」。[zsplat 混合约定](RASTER.md) · [Speedy-Splat](https://speedysplat.github.io/)

## 会影响对比的模型与训练改动

- **增密、剪枝和预算**会改变高斯数量和分布。Speedy-Splat 同时提出了剪枝，Taming 3DGS 有预算控制，3DGS-MCMC 改写了增密和重定位。固定模型的分箱实验可以单独量出光栅器收益。评估策略本身时，再用相同训练数据、步数和高斯预算比较画质、显存与训练时间。 [Speedy-Splat](https://speedysplat.github.io/) · [Taming 3DGS](https://arxiv.org/abs/2406.15643) · [3DGS-MCMC](https://proceedings.neurips.cc/paper_files/paper/2024/hash/93be245fce00a9bb2333c17ceae4b732-Abstract-Conference.html)
- **2DGS** 改用定向的平面高斯，通过射线与平面求交并加入几何约束，主要收益是更一致的深度、法线和表面。可以单独做表示层实验，用深度或网格质量衡量。 [2D Gaussian Splatting](https://surfsplatting.github.io/)
- **场景 LOD** 用分层表示减少当前视角的活跃高斯，对超大场景尤其有用。HiGS 的层次作用在屏幕分箱，场景 LOD 的层次作用在载入与选取哪些高斯。比较 LOD 时还要观察层级切换和流式加载。 [Hierarchical 3D Gaussians](https://repo-sam.inria.fr/fungraph/hierarchical-3d-gaussians/)

## 后续独立实现和对比顺序

1. **固定原版基准。** 选同一份训练后的 PLY、相机轨迹、分辨率、背景、SH 阶数和 GPU。使用 CUDA event 在预热后分阶段测投影、分箱、排序、混合和反向，另记整帧耗时、峰值显存、可见高斯数与 tile 实例数。先用合成场景找预期差异，再选 Mip-NeRF 360 的室内和室外场景复测。跨项目对比时记录深度、像素中心和 alpha 截止约定。 [Mip-NeRF 360](https://arxiv.org/abs/2111.12077)
2. **紧致分箱 → 两段排序 → 反向规约。** 每次只改一项。用旋转细椭圆、tile 边界、同深度重叠和高覆盖场景检查像素及透过率，核对逐 tile 排序和梯度容差。用实例数、排序峰值显存和反向毫秒数分别解释收益。
3. **2D Mip → 3D 平滑。** 固定相机做分辨率扫描，再用相机推拉做缩放轨迹。2D 滤波和 3D 平滑各做一次消融，对照边缘细节、闪烁及同尺度画质。
4. **逐像素深度参考 → StopThePop 局部重排序 → 逐射线响应。** 先用小场景量化相机转动时的深度交换和帧间突变，再比较局部排序。逐射线响应单独用近景测试，GUT 和畸变相机暂缓。Hybrid Transparency 在有逐像素排序参考后可以单独验证尾部近似。
5. **HiGS 与随机透明合成。** 保留两条实验。HiGS 先在 1080p、4K 测显存和各阶段负载，随机透明则固定采样预算，对照静止收敛和运动画质。
