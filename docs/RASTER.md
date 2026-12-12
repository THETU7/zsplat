# CUDA 光栅器

社区方案、LichtFeld-Studio 对照与逐项验证计划见
[3DGS 光栅化改进调研](RASTER_ROADMAP.md)。

[Raster.h](../include/zsplat/Raster.h) 定义 `render`、`raster_backward` 和
`RenderContext` 的张量契约。[Raster.cpp](../src/Raster.cpp) 检查输入并分配张量，
[RasterCUDA.cu](../src/RasterCUDA.cu) 执行设备端计算。内核使用调用方当前的
ztensor CUDA 流，中间量保留在设备上。分箱时回读一次实例总数以分配排序缓冲区。

## 前向

1. 将世界坐标变换到相机坐标，剔除深度 `z ≤ 0.2` 的高斯。使用完整针孔内参
   `u = fx·x/z + cx`、`v = fy·y/z + cy` 投影，像素中心位于
   `(i + 0.5, j + 0.5)`。EWA 雅可比在视野边缘对 `x/z` 和 `y/z` 做钳制，
   投影中心仍使用原始比值。二维协方差加入 `0.3I` 后求逆，覆盖半径取最大
   特征值平方根的三倍并向上取整。球谐颜色加 `0.5` 后将负值截为零。
2. 按 16×16 tile 展开可见高斯。对覆盖 tile 数做包含式前缀和，按 tile ID 和
   正浮点深度的位模式打包排序键，由 CUB 稳定排序。同深度实例保留输入顺序。
3. 每像素从近到远累积 `C += c·α·T`，最终加上 `T·background`。跳过
   `α < 1/255` 的实例，将 α 限制在 `0.99`。若混合当前实例会使透过率
   低于 `1e-4`，在该实例之前停止。上下文记录最终透过率和最后参与混合的
   实例在 tile 区间内从 1 开始的位置。

## 反向

反向按前向记录从远到近重放混合，沿投影、协方差、球谐求值和参数激活求导，
输出对六组原始高斯参数的梯度。屏幕中心梯度使用像素单位，训练增密按图像宽高
将其转换到归一化坐标。反向固定前向的剔除、排序和混合决策，并对 `0.99`
的 α 上限使用直通梯度。

跨像素的梯度通过 `atomicAdd` 累加，浮点结果可能因累加顺序产生微小差异。
[光栅器测试](../tests/test_raster.cpp) 覆盖偏心主点、合成顺序和参数梯度的有限差分，
比较梯度时使用数值容差。

zsplat 的光栅器依据论文独立实现，使用 Graphdeco 光栅器核对算法行为。
[3DGS 论文](https://arxiv.org/abs/2308.04079) ·
[Graphdeco 光栅器许可证](https://github.com/graphdeco-inria/diff-gaussian-rasterization/blob/main/LICENSE.md)
