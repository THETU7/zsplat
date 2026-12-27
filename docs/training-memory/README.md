# P5 训练显存、评测和 LichtFeld 对照

在 RTX 5060 Ti 上重新串行完成 **6 组 30000 步**。对照 P4，garden 的显存中位数下降 **32 MiB**，峰值下降 **64 MiB**。room 分别下降 **160 和 192 MiB**。完整训练时间变化在 1.4% 以内。P5 的显存中位数仍比 LichtFeld Studio（LF）高 196 / 212 MiB。

## 同一项目优化前后

| 场景 | 版本 | 训练秒 | 步/秒 | 中位 MiB | P99 MiB | 峰值 MiB | 最终高斯数 |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| garden | P4 | 223.989 | 133.935 | 782 | 878 | 878 | 499957 |
| garden | P5 | 220.906 | 135.804 | 750 | 782 | 814 | 499943 |
| room | P4 | 128.991 | 232.574 | 792 | 888 | 888 | 499974 |
| room | P5 | 128.372 | 233.696 | 632 | 664 | 696 | 499966 |

[完整记录](results.csv)中训练计时扣除在线评测，包含中途保存。[分阶段统计](phases.csv)每组均完成 174 次增密调整，未触发预算限制。[峰值采样](peaks.csv)显示 garden P5 最高值只采到一次，排除评测步日志至下一条进度日志的区间后，garden 的峰值为 846 → 782 MiB，room 为 888 → 696 MiB。这些区间可能还包含保存和后续训练步。

[同断点复测](replay.csv)从同一场景 P2 第 20000 步断点按 P4、P5、P5、P4 续训各 1000 步，每次含 6 次拓扑调整。按总步数除以总训练时间，garden 为 122.28 → 122.40 步/秒（+0.10%），room 为 219.90 → 215.10（−2.18%）。中位显存分别为 740 → 740 和 646 → 582 MiB，峰值为 774 → 740 和 744 → 646 MiB。短测不经历从初始点云扩容的过程。当前证据支持降低显存，尚不足以认定训练稳定加速。

### 留出质量

下表按每张留出图等权平均，P4 → P5。garden 最终 PSNR 增加 0.0092 dB，LPIPS 增加 0.000076，room 最终 PSNR 增加 0.0426 dB，LPIPS 降低 0.000012。训练含原子累加与离散选点，每场景各版本仅一个种子，差值不代表统计显著性。

| 场景 | 步数 | PSNR dB ↑ | SSIM ↑ | LPIPS ↓ |
| --- | ---: | ---: | ---: | ---: |
| garden | 7000 | 25.7839 → 25.8117 | 0.78288 → 0.78299 | 0.24094 → 0.24105 |
| garden | 30000 | 26.3920 → 26.4012 | 0.80667 → 0.80689 | 0.20808 → 0.20816 |
| room | 7000 | 31.2653 → 31.3506 | 0.94753 → 0.94747 | 0.06877 → 0.06765 |
| room | 30000 | 33.2240 → 33.2666 | 0.96082 → 0.96129 | 0.05051 → 0.05050 |

## 同数据集的 LF 完整基线

跨项目使用[进程墙钟](comparison.csv)，包括加载、训练、在线评测、保存和退出。zsplat 评测 32 次，LF 评测 2 次，保存内容和调度也不同。两版共用同一离线评测程序。下表反映各自工作流完成 30000 步的成本，不能用于比较达到同质量所需时间。

| 场景 | 程序 | 全程秒 | 全程步/秒 | 中位 / 峰值 MiB | PSNR ↑ | SSIM ↑ | LPIPS ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| garden | LF | 239.127 | 125.46 | 554 / 1260 | 27.1166 | 0.82522 | 0.18533 |
| garden | P5 | 234.904 | 127.71 | 750 / 814 | 26.4012 | 0.80689 | 0.20816 |
| room | LF | 75.606 | 396.79 | 420 / 516 | 34.0570 | 0.95947 | 0.04711 |
| room | P5 | 134.032 | 223.83 | 632 / 696 | 33.2666 | 0.96129 | 0.05050 |

LF 的 garden 峰值集中在第 7000、30000 步附近。按日志划分，第 6900–7100 步峰值 1260 MiB，第 7100–29900 步最高仅 558 MiB。room 在这两个区间分别为 516 和 422 MiB。[共同窗口](common-windows.csv)中，第 20100–20900 步 LF 与 P5 的 garden 速度为 124.97 / 121.97 步/秒，显存中位数为 554 / 782 MiB，room 分别为 409.29 / 220.38 步/秒、422 / 632 MiB。LF 进度条先刷新后更新文本，按[进度源码](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/progress.cpp#L95-L103)将打印步数加 100。日志时差会受缓冲和调度影响。

## 显存差距与优化优先级

同一进程的活跃张量请求、分配器向 CUDA 申请的块、CUDA 池保留量和 nvidia-smi 进程显存是不同层次的观测量，不能相加。以下按实测影响、可适用的训练阶段和对质量的风险排序。测试中未改变参数精度、随机数、损失或增密选点规则。

### 1. 先处理扩容与缓存

[增密预算](../../src/density/DensityBudget.cpp)按当前容量约 25% 的增量扩容。[行重排](../../src/density/DensityStorage.cpp)需要同时保留旧行和新目的地。每代包含参数、动量、窗口等二十多个分配。ztensor 的 [SizeBucketedPool](../../third_party/ztensor/src/core/tensor/cuda/internal/SizeBucketedPool.hpp) 在 16–256 MiB 区间按 16 MiB 向上分桶。缓存预算为总显存的 1/96，限制在 64–256 MiB。这块卡约为 170 MiB。近 50 万行时每个高阶 SH 张量申请约 42.92 MiB，按 48 MiB 分配，三个张量仅取整就多约 15.25 MiB。

[分配器探针](allocator.csv)在 3000 步短测的第 2999 步完成后同步，清空 ztensor 缓存并再次同步。下表单位为 MiB，同一行的活跃请求在清理前后不变。

| 场景 | 版本 | 活跃请求 | CUDA 已用，清理前 → 后 | CUDA 保留，清理前 → 后 |
| --- | --- | ---: | ---: | ---: |
| garden | P4 | 254.74 | 450.75 → 287.50 | 640 → 608 |
| garden | P5 | 254.74 | 445.75 → 287.50 | 544 → 480 |
| room | P4 | 204.52 | 420.00 → 257.50 | 576 → 544 |
| room | P5 | 237.67 | 358.25 → 269.50 | 448 → 416 |

garden P4 释放约 163 MiB 缓存块，但 CUDA 保留量仅下降 32 MiB。存活分配的布局和驱动释放粒度都会影响可归还量，不能把所有剩余差额归为碎片。room P5 提前达到 50 万行容量，活跃请求多 33.15 MiB，保留量反而低 128 MiB。

实施两项改动。

- [独立 COLMAP 命令](../../examples/train.cpp)仅在紧凑 SH、自适应 MRNF 的增密步骤返回后调用上游 TrimMemoryPool。此时重排暂存已释放。它会同步设备、处理延迟释放并清理池，计入训练总耗时，位于 refine_ms 计时之外。查看器及嵌入式 Trainer 不主动清理进程全局池。
- [容量策略](../../src/density/Density.cpp)仅在确实要扩容、没有外部快照、上限不超过当前行数两倍、整代逻辑大小不超过 256 MiB 且原预算足够时一次预留到上限。只改变存储容量，活跃行仍由原计划决定。其他情况保留原渐进扩容，避免大场景按配置上限提前占满显存。

[短测消融](short.csv)每项分别跑 3000 步，下面是第 2100–2800 步进程显存中位数。选择 2800 为终点以避开 LF 最后一次进度输出受末步评测延迟的影响。第 2999 步的诊断清理在该窗口之后。实验版本都使用相同的计数探针，短测峰值不能替代正式训练峰值。

| 改动 | garden MiB | room MiB |
| --- | ---: | ---: |
| P4 | 814 | 696 |
| 只在每次增密后清缓存 | 718 | 568 |
| 仅预留，允许最多五倍 | 718 | 664 |
| 五倍预留及缩短张量存活期、精简评测 | 750 | 696 |
| 上一行再清缓存 | 686 | 568 |
| 两倍预留、精简评测、清缓存，正式 P5 | 718 | 600 |
| LF | 504 | 320 |

五倍预留加清理虽然在中段节省更多，但前 100–1000 步中位数为 650 / 536 MiB，正式方案为 458 / 344 MiB。仅清缓存也值得比较，它在 room 的中段更低，全程短测峰值为 846 / 760 MiB，正式方案为 750 / 728 MiB。不同分配顺序会改变池的高水位，收益不能简单相加。

### 2. 减少评测和导出峰值

[训练评测](../../src/training/Training.cpp)在多视角评测前一次结清待补算的 SH 更新。三阶紧凑布局且无平滑时，几何预处理后直接从半精度系数计算可见行颜色。避免全量转换为 FP32，50 万行减少约 85.83 MiB 临时请求。其余阶数和平滑路径仍按原语义计算。导出 PLY 时先把原始高阶系数传到 CPU 再转 FP32，增加的是主机侧的临时存储。公开 cloud、active_cloud、render 及断点格式保持不变。

### 3. 缩短反向传播前的张量存活期

[分箱结束后](../../src/raster/Raster.cpp)释放私有上下文的 conic、tiles_touched 和 point_offsets，每行合计 28 B，50 万行约 13.35 MiB。反向仍使用 conic_opacity，深度损失仍可读 depths。生成密度图后释放 RGB 图和对比度误差图，garden 再减少 24.94 MiB，room 减少 2.31 MiB。第 2990 步 Adam 前 garden 活跃请求 403.58 → 365.28 MiB，与这两部分相符。room 为 284.06 → 304.12 MiB，包含前述额外预留。评测、训练反向和导出分处不同阶段，不能把临时节省之和当作进程峰值降幅。

## 优化后的剩余差距

### Nsight 的分配证据

[采集结果](nsys.csv)取第 2471–2570 步的 100 个 train_step 范围。沿用[此前 LF 采集](../lf-baseline/PROFILE.md)的原始 SQLite，P4、P5 以同一窗口重新采集。使用 Nsight Systems 的 CUDA_GPU_MEMORY_USAGE_EVENTS，筛选设备内存 memKind 2，从进程开始对分配加、释放减，计算活动记录的净字节及窗口内高点。这里的事件发生在分配器下层，不能直接代替活跃张量计数，虚拟地址映射和上下文也可能不完整。表中峰值是净分配记录的峰值，非进程峰值。

| 场景 | 项目 | 分配 / 释放次数 | 窗口入口 MiB | 窗口峰值 MiB | 窗口结束 MiB |
| --- | --- | ---: | ---: | ---: | ---: |
| garden | LF | 19 / 20 | 361.17 | 364.29 | 358.05 |
| garden | P4 | 903 / 900 | 463.27 | 555.27 | 477.27 |
| garden | P5 | 908 / 902 | 433.77 | 532.27 | 485.27 |
| room | LF | 0 / 0 | 212.26 | 212.26 | 212.26 |
| room | P4 | 554 / 553 | 383.03 | 398.03 | 385.03 |
| room | P5 | 254 / 253 | 392.28 | 398.28 | 394.28 |

1. **工作区重用仍有差距。** LF 的 [FastGS 分阶段分配器](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/src/rasterization_api.cu#L293-L370)为前向、损失、反向复用空间，按[可见行数](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/src/rasterization_api.cu#L38-L51)计算主要反向辅助量。zsplat 的 [RasterBackward](../../src/raster/Raster.cpp)按总行数分配位置、缩放、旋转、不透明度、DC、屏幕坐标及 MRNF 的七列统计，共 23 个 FP32，50 万行约 43.87 MiB，另有临时 conic 梯度和前向上下文。稀疏 Adam 节省不可见行读写，但上述张量仍为稠密布局。P5 room 的下层分配次数下降，garden 未降。下一步优先验证跨阶段工作区复用，注意视图别名、跨流生命周期和外部快照。不能把分配次数直接换成可节省的 MiB。
2. **动量存储仍相差约 66.76 MiB。** 按三阶 50 万行计算，zsplat 高阶每行 45 个 FP16 值、两组 BF16 动量，合计 270 B。LF 的 [Q16 值](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/core/include/core/sh_value_quant.hpp#L29-L42)为 45 × 2 B，[动量编码](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/optimizer/adam_optimizer.cpp#L707-L745)按 [12 个 float4 槽](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/core/include/core/splat_data.hpp#L277-L284)共 48 × 2 B。高阶每行差 84 B，其他 14 个参数的双动量每行差 14 × (8 − 4) = 56 B。合计 140 B/行，忽略分块边界、填充、缩放信息和预留容量。这只能解释全程中位差的一部分。进一步降低位宽将改变优化器数值和断点表示，本次保留原精度。
3. **统计与分配开销。** zsplat 另存 11 列历史和 3 列标量，50 万行约 26.70 MiB，稀疏计数约 0.48 MiB。LF 也保存策略状态，不能将这部分全部算为差额。对比中位数时也不能将上面的逻辑字节、驱动池保留和不同窗口的事件峰值直接相减来归因。

## 复测与验证

- RTX 5060 Ti，驱动 620.85.02，Release。P4 为 `e0a8bdc`，训练程序 SHA256 前 16 位 `0ef2d5009b84f5d8`，P5 为 `6580ca08830a5017`。LF 为 `405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2`，程序为 `80dcda0f298e38db`。未修改 LF 或 ztensor。
- 每次从 COLMAP 重建独立初始化。顺序为 P4 garden、P5 garden、P5 room、P4 room，之后单独复测及 LF garden、LF room。garden 使用 images_4（1297 × 840，161 训练、24 留出），room 使用 images_8（389 × 259，272 训练、39 留出）。两版 zsplat 的 split.tsv 逐字节一致，每场景核对 474 条日志中的迭代和图像 ID 配对。LF 核对全部留出文件名。两项目使用各自相机采样和 MRNF 实现。
- [监测](../../scripts/benchmark_lf.py)按训练 PID 每 10 ms 采样 nvidia-smi，短峰可能遗漏。短测诊断使用构建目录临时编译的探针，在训练线程分阶段累计分配表请求并查询 CUDA 默认池。正式长测未注入探针。[训练曲线](curves.csv)为浮点评测，[分段记录](windows.csv)按日志计时。原始数据、临时脚本及 Nsight 跟踪在本机 build-p5 目录。
- [统一评分](../../scripts/score_2g.py)对 7000、30000 步均使用 8 位 RGB 和 LF compare。依据 [LF 标题栏高度](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/metrics/eval_image_labels.cpp#L61-L63)修正裁图，同时兼容旧版 20 像素标题栏。逐图验证 LF 拼图左侧真值与原始 JPEG 解码像素相同。共 [252 条 zsplat](views.csv) 与 [126 条 LF](lf-views.csv) 记录。
- CPU CTest 77/77，CUDA CTest 162/162，Python 基准测试 6/6。新增及扩展覆盖容量、预算不足、复用和上限、私有上下文释放、公开快照、稀疏补算后的评测与稠密渲染一致、CPU 导出和标题栏错位检测。

以下为 garden 的命令。room 使用 room 目录和 images_8。两版 zsplat 分别使用各自的程序和独立输出目录。

```bash
SCENE=/home/thetu/data/3dgs/360_v2/garden
./build-cuda-rel/zsplat_train colmap "$SCENE" "$SCENE/images_4" build-p5/example-z 30000 \
  --benchmark --preset mrnf --seed 0 --max-gaussians 500000 --compact-sh --sparse-sh
/home/thetu/git/LichtFeld-Studio/build/LichtFeld-Studio --headless \
  -d "$SCENE" -o build-p5/example-lf --images images_4 -r 1 --seed 0 \
  --strategy mrnf --eval --test-every 8 --iter 30000 --max-cap 500000
```
