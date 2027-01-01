# CUDA 多通道前向渲染

目标是让调用者从同一组高斯和针孔相机按需获取 RGB、Alpha、深度和表面法线。
第一版只做前向。保留现有 `render`、`raster_backward` 和训练默认行为。
[最小示例](../examples/render_outputs.cpp) 可在 CUDA 构建目录运行 `./zsplat_render_outputs`。

## 参考路径与选择

对照 LichtFeld-Studio `405ef3e4b` 的两条路径。

- CUDA [gsplat 输出分派](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/gsplat_rasterizer.cpp#L569)
  区分累计深度 D、期望深度 ED 和组合通道，独立返回 Alpha。
  [GeometryFeatures.cu](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/gsplat/GeometryFeatures.cu#L53)
  从高斯最短轴生成朝向相机的法线特征。它与深度图重建的法线有不同的几何含义。
- [VkSplat 视口](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/visualizer/rendering/vksplat_viewport_renderer.cpp#L9506)
  为法线单独累积期望深度。以已通过同相机截图验收的
  [zsplat 查看器](VIEWER.md#与-lichtfeld-studio-对照深度和法线) 为几何显示基准。
  默认深度视图与拾取用中值深度，表面法线固定用期望深度。

## 调用契约

[Raster.h](../include/zsplat/Raster.h) 提供独立前向入口。下面的例子按视口规则生成几何图，再将其映射到 RGB。

```cpp
zsplat::RenderRequest request;
request.profile = zsplat::RasterProfile::ViewerGeometry;
request.alpha = request.expected_depth = request.median_depth = true;
request.depth_normal = true;
auto maps = zsplat::render_outputs(cloud, camera, options, request);
zsplat::DepthDisplayOptions display;
display.depth_min = 1;
display.depth_max = 12;
auto depth = zsplat::visualize_depth(maps.median_depth, maps.alpha, display);
auto normal = zsplat::visualize_normals(maps.depth_normal);
```

| 字段 | 形状 | 定义 |
| --- | --- | --- |
| `rgb` | [3,H,W] | 同所选合成规则下的背景混合颜色 |
| `alpha` | [1,H,W] | 累计不透明度 1 − T |
| `accumulated_depth` | [1,H,W] | Σ wᵢ Zᵢ，wᵢ 为贡献前的透射率乘以当前 αᵢ |
| `expected_depth` | [1,H,W] | Σ wᵢ Zᵢ / Σ wᵢ，分母有效时计算 |
| `median_depth` | [1,H,W] | 累计不透明度首次达到 0.5 时该高斯的 Z |
| `depth_normal` | [3,H,W] | 相机空间单位法线，遵循 COLMAP 右、下、前坐标约定，朝向相机 |

- 返回独立持有的连续 float32 CUDA 张量，使用调用方当前 ztensor 流。未请求字段
  为未定义张量，空请求报错。沿用已有输入校验，避免增加主机同步。深度沿相机
  光轴度量，单位与模型一致。无有效深度时为 0，无有效法线时为零向量。
- 只请求法线时内部保留所需深度和有效性，完成后释放临时量。数值结果不经过
  色带、曝光或近远范围归一化。显示端将法线转换为右、上、朝向相机再编码 RGB。
- 默认 `RasterProfile::Training` 复用当前 CUDA 合成规则，按 Z 排序，截断值
  1/255，上限 0.99，提前终止的实例不参与累计。Alpha 与旧路径 `1 - final_T`
  一致。保持原有近裁剪和 3σ 支持域。
- `ViewerGeometry` 对齐第六阶段深度和法线。按距离平方稳定排序，另外保存 Z。
  对齐视锥边界、投影协方差上限、支持域和 Mip。裁剪范围为 `near_plane < Z <= far_plane`，近面默认 0.2，远面默认 0 表示禁用。截断值 0.5/255，
  上限 0.999。使 T 低于 1e-4 的末项计入深度分子和分母，颜色与覆盖率停在
  此项之前。分母必须单独累计。法线使用 0.02 覆盖率门限并排除无效深度。
- 同一请求内共享一套投影、排序和合成规则。若需同时精确复现 GUI 的 RGB 和
  几何模式，分别请求两种配置。两种顺序在遮挡交界处可能选择不同的高斯。

## 从现有张量生成显示图

`normals_from_depth(expected_depth, alpha, intrinsics)` 可直接复用已有的期望深度图。
对中心和上下左右四个像素检查深度、覆盖率和 5% 深度跳变，再用反投影点的
中心差分叉积求法线，图像边界无效。显示时零向量使用背景色。

`visualize_depth` 可传入中值或期望深度。将 `colormap` 设为 `DepthPalette::Gray`
得到近白远黑的灰度图，另有 `Palette`（默认）与 `Turbo`。设 `auto_range = true`
可在设备上统计可见深度范围，平面使用色带中点。显示图按覆盖率与背景混合。
三个辅助函数均接收 CUDA float32，必要时复制非连续输入，返回独立的 [3,H,W] 张量。

## 分步实现与验收

| 步骤 | 交付 | 通过条件 |
| --- | --- | --- |
| 7.1 | 最小 CUDA 示例与 Alpha，先建立旧版 RGB 耗时和显存基线 | RGB 与现有前向一致，Alpha 对照 final_T，验证空场景、全裁剪、非默认流和重复调用 |
| 7.2 | 在像素合成中按需输出累计、期望和中值深度 | 以独立标量计算核对半透明多层、等深、恰好跨 0.5、不足 0.5、饱和末项及非整 tile 图像 |
| 7.3 | 增加 ViewerGeometry 投影、分箱、排序及合成配置 | 两种排序实现保持一致，覆盖径向顺序与 Z 顺序相反、大高斯、偏心主点、Mip、近远裁剪 |
| 7.4 | CUDA 四邻域反投影和叉积重建法线，独立提供深度及法线可视化 | 核对正面与倾斜平面、缺失邻点和 5% 断层。验证近白远黑灰度、线性与对数混合色带和覆盖率融合 |
| 7.5 | 三方同相机截图和原始张量对照，训练回归及性能分析 | 分开报告有效掩码差异、深度误差、法线夹角、PNG 误差、耗时和显存。核对原有训练损失与梯度 |

在 [Raster.cpp](../src/raster/Raster.cpp) 与
[RasterCUDA.cu](../src/kernel/cuda/RasterCUDA.cu) 中优先复用分箱与合成逻辑。
现有 `ImageOnly` 在分箱后释放 `depths`，新路径须按需求延长其生命周期。
保持纯 RGB 内核不增加深度累积、临时图和反向快照。只求几何时跳过 SH 求值。
分箱、子块剔除和混合必须共用同一组阈值，避免预先丢弃可见贡献。

每步单独实现、独立审查、测试后提交。首版用 C++ 示例和自动化检查驱动，
保留现有 Vulkan 视口。若增加用户可见的 CUDA 导出，同步提供 GUI 和 MCP 命令，
共享相机、模式、参数校验及结果状态。后续按训练需求单独设计高斯最短轴法线、
Alpha 与期望深度反传，做有限差分验证。中值跨阈值选点不默认提供梯度。

## 三方对照条件

沿用第六阶段的 Bicycle 模型和 COLMAP 图像 1 的位姿。先固定垂直视场角 40°、
1380×880、主点居中、黑底、裁剪范围 0.1 至 100000、显示范围 1 至 12，
关闭 Mip、LOD 和叠层。LichtFeld 的实时渲染高度也要等于 880。
CUDA 和 Vulkan 先对照原始深度及法线，再用同一显示规则比较三方 PNG。
另测偏心相机和多分辨率。性能测试在同一 GPU 上交替运行基线和新版，预热后
比较纯 RGB、几何输出和组合请求的中位数及峰值显存，单独记录主机读回时间。
