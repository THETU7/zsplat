# MRNF 训练显存优化与 30000 步对照

**Room** 的训练峰值减少 174 MiB（34.0%），与 LichtFeld 的差距从 216 缩小到 42 MiB。相对旧版，吞吐下降 3.1%，校正 PSNR 变化 -0.024 dB，SSIM 变化 +0.00009，LPIPS 变化 -0.00002。

**Bicycle** 的训练峰值减少 116 MiB（23.8%），与 LichtFeld 的差距从 194 缩小到 78 MiB。相对旧版，吞吐下降 2.7%，校正 PSNR 变化 -0.004 dB，SSIM 变化 -0.00002，LPIPS 变化 -0.00100。

主要变化来自曝光网格双槽换页和 ztensor 的分配粒度。两场景的高斯上限、优化器精度、输入分辨率和评测划分保持不变。依赖改动已合入 ztensor 主分支，详见[构建与统计说明](#复现与统计)。

## 训练速度与显存

| 场景 | 实现 | 训练步/秒 | 避开保存的步/秒 | 全程秒数 | 训练中位 (MiB) | 训练峰值 (MiB) | 整进程峰值 (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Room | 优化前 | 451.8 | 468.7 | 68.44 | 512 | 512 | 512 |
| Room | 优化后 | 437.9 | 452.7 | 70.81 | 338 | 338 | 338 |
| Room | LichtFeld | 597.4 | 597.0 | 51.36 | 264 | 296 | 382 |
| Bicycle | 优化前 | 425.3 | 437.9 | 71.69 | 488 | 488 | 488 |
| Bicycle | 优化后 | 413.7 | 424.1 | 73.69 | 340 | 372 | 372 |
| Bicycle | LichtFeld | 489.3 | 489.1 | 62.53 | 260 | 294 | 476 |

Bicycle 两次训练的显存中位数都是 340 MiB，整进程采样中有 3.1%、0.5% 到达 372 MiB。仅看 4000 步短跑会低估峰值。两场景的训练峰值仍高于 LichtFeld。LichtFeld 最终评测另有显存峰值，整进程口径下两者的排序发生了变化。

## 留出视角画质

| 场景 | 实现 | 校正 PSNR (dB) | 校正 SSIM | 校正 LPIPS | 原始 PSNR (dB) | 原始 SSIM | 原始 LPIPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Room | 优化前 | 34.195 | 0.95816 | 0.05061 | 29.653 | 0.95479 | 0.05151 |
| Room | 优化后 | 34.171 | 0.95825 | 0.05058 | 29.639 | 0.95489 | 0.05149 |
| Room | LichtFeld | 34.007 | 0.95798 | 0.05166 | 29.299 | 0.95391 | 0.05272 |
| Bicycle | 优化前 | 26.148 | 0.77029 | 0.25054 | 23.621 | 0.76725 | 0.25154 |
| Bicycle | 优化后 | 26.143 | 0.77026 | 0.24954 | 23.628 | 0.76728 | 0.25049 |
| Bicycle | LichtFeld | 26.232 | 0.77536 | 0.24678 | 23.511 | 0.77005 | 0.24824 |

PSNR 和 SSIM 越高越好，LPIPS 越低越好。校正指标使用邻帧曝光参数。原始列是同一模型关闭曝光校正后的结果。每次运行的留出视角、最终高斯数、指标和耗时见 [12 次训练](trials.csv)。[逐图评分](per-view.csv)覆盖 128 组配对，`before`、`zs`、`lf` 分别表示旧版、优化版和 LichtFeld。

Room 的两次校正 PSNR 相对旧版分别变化 −0.108 和 +0.061 dB。两次方向不同，不足以说明出现系统性画质退化。与 LichtFeld 对照时，Room 的校正 PSNR 和 SSIM 领先，Bicycle 的三项校正指标仍有差距。

## 多出的显存用在哪里

[上一轮 30000 步](../mrnf-30k/README.md)的训练峰值在 Room 和 Bicycle 上分别高出 216、194 MiB。排查时分开观察活跃张量、CUDA 默认池和 NVML 进程显存。三者有重叠，不能直接相加。下面是固定 17 号种子、保留 30000 步日程、跑到 4000 步的独立诊断。

| 4000 步实验 | Room 进程峰值 (MiB) | Bicycle 进程峰值 (MiB) |
| --- | ---: | ---: |
| 原版，全量网格驻留 | 512 | 488 |
| 原版，只切换到原有同步双槽 | 448 | 448 |
| 新版训练代码，旧版 ztensor，异步双槽 | 448 | 448 |
| 新版训练代码，新版 ztensor，全量网格驻留 | 408 | 416 |
| 新版训练代码，新版 ztensor，异步双槽 | 338 | 340 |

- **每张训练图的曝光网格。** 一个网格连同两份 FP32 Adam 动量占 216 KiB，原分配器给它 256 KiB。Room 有 272 张训练图，Bicycle 有 169 张。与保留两张相比，净张量需求分别多 56.95、35.23 MiB。考虑固定块分配，旧版仅换缓存策略实测节省 64、40 MiB。
- **小张量的固定块。** 原 ztensor 按大小分档，8 到 256 KiB 的六个档位各自首次分配就保留 8 MiB，即使临时张量释放也不会立即归还。新版每档先按 32 个块分配，首批限制在 256 KiB 至 2 MiB，后续按需增长，每次新增不超过 8 MiB。
- **大张量的取整和缓存。** 25 万行、三阶 SH 的参数和两份动量各需 22500000 字节，原来分别取整至 32 MiB，仅这三块就多约 31.63 MiB。新版将超过 8 MiB 的请求直接交给流有序的 CUDA 分配器，驱动池的释放阈值从 64 MiB 调为 8 MiB。阈值不限制活跃显存。中小张量继续按原策略复用。
- **临时工作区。** [曝光损失](../../src/kernel/cuda/PhotometricCUDA.cu)把原始图梯度和对比度图放进可用的工作区尾部，放不下时按原路径分配。两者在光栅反传前用完。[增密](../../src/kernel/cuda/TopologyCUDA.cu)在排序后提前释放键、索引和计数，腾出空间给行号扫描。旧依赖下进程峰值与同步双槽相同，不能把这两处复用单独算成固定的峰值收益。

[分项记录](ablation.csv)中的 `probe=1` 表示链接分配探针并在采样点同步。这里仅比较内存，正式速度来自无探针的 Release 训练。额外试过只让不超过 2 KiB 的小请求使用固定块、只让大于 256 KiB 且不超过 2 MiB 的请求走取整缓存。保留全量网格时进程峰值反而升至 972、780 MiB，切换同步双槽为 364、364 MiB。该实验未实现 LichtFeld 的精确尺寸缓存，未采用。

### 分配探针

| 场景 | 版本 | 步末活跃请求 (MiB) | 活跃请求峰值 (MiB) | 默认池已用峰值 (MiB) | 默认池保留峰值 (MiB) |
| --- | --- | ---: | ---: | ---: | ---: |
| Room | 优化前 | 176.00 | 222.16 | 238.00 | 256 |
| Room | 优化后 | 119.04 | 165.21 | 193.37 | 224 |
| Bicycle | 优化前 | 155.14 | 206.78 | 227.50 | 256 |
| Bicycle | 优化后 | 119.91 | 171.75 | 186.61 | 192 |

[沿程采样](pool.csv)中的 `live` 统计 ztensor CUDA 分配入口收到的有效字节数，包含从独立小块池分出的张量。默认池由 CUDA 的 Used 和 Reserved 计数器报告，独立小块池、上下文和其他库的直接分配不一定计入。峰值是至第 4000 步的独立高水位，可能出现在不同时间。原版 Room 的第 4000 步额外强制清池后，默认池已用从 204.50 降到 153.00 MiB，保留量仍为 256 MiB，进程峰值仍为 512 MiB。单纯提高清理频率不能消除分配取整或回收仍被活跃张量占用的块。

### 与 LichtFeld 的关系

参考 LichtFeld-Studio `405ef3e4b` 的 [双槽网格](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/components/bilateral_grid.cpp#L815)、[训练内存池](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/core/tensor/internal/memory_pool.hpp#L170)和[分桶策略](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/core/tensor/internal/size_bucketed_pool.hpp#L37)。LichtFeld 训练时对不超过 2 KiB 的请求使用固定块，对不超过 2 MiB 的部分请求按桶缓存，另有 2 至 16 MiB 的精确尺寸缓存。zsplat 使用 ztensor 的分配接口，在现有层次上缩小首次分配和缓存范围。

[网格换页](../../src/training/Appearance.cpp)借用外观损失原有的标量同步完成异步上传和写回。已激活的冷网格占用普通主存，另需 432 KiB 固页主存中转。设置 `ZSPLAT_GRID_CACHE=all` 可恢复全量驻留。采样、行数上限、网格格式和 Adam 精度均未改动。LichtFeld 的 [Adam](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/optimizer/adam_optimizer.cpp#L723)使用压缩动量。本轮 zsplat 维持原有的高阶 SH 半精度参数和 BF16 动量，未启用有损的 `--compact-adam`。两者的优化器状态、渲染工作区和内存分配仍有差别，不能将剩余差额全部归给其中某一项。

## 复现与统计

在同一次执行环境中串行重测三个 Release 程序。使用 RTX 5060 Ti（16311 MiB，驱动 620.85.02），桌面同时使用该卡。之前执行环境中断后，重新构建并核对了训练程序校验值，所有正式组从头开始。正式对照未混用[上次的训练计时](../mrnf-30k/README.md)。

| 实现 | 训练程序 | 网格策略 |
| --- | --- | --- |
| 优化前 | zsplat `5eecd01` 和 ztensor `e321e1f` | `ZSPLAT_GRID_CACHE=all` |
| 优化后 | zsplat 基于 `dcdcb18` 的本次改动和 ztensor `33d8241`（已合入 `6d4328f`） | 未设置变量，默认异步双槽 |
| LichtFeld | LichtFeld-Studio `405ef3e4b` | 原生双槽 |

ztensor 的内存池策略作用于使用该版本的 CUDA 工作负载。父仓库固定在 [PR #5](https://github.com/THETU7/ztensor/pull/5) 合并后的 `6d4328f`，与实测的 `33d8241` 源码一致。仅更新 zsplat 也能使用异步双槽和工作区复用，具体见 4000 步分项对照。本次未验证其他显卡、大分辨率、不同高斯上限或其他 ztensor 工作负载的性能。

三组分别使用 17 和 42 两个种子，在两个场景上各自从 COLMAP 点云训练 30000 步，共 12 次。先跑优化版 Room 17、Bicycle 17、Bicycle 42、Room 42，再在 Bicycle 17、Room 17、Room 42、Bicycle 42 之间交替安排旧版与 LichtFeld 的顺序。每次单进程独占训练任务，未并发计时。每组只有两个种子，运行顺序、桌面负载和 CUDA 浮点归约的差异可能影响小幅变化。

- 使用 Mip-NeRF 360 的 `images_8`。Room 分辨率为 389 × 259，训练 272 张，留出 39 张。Bicycle 为 618 × 411，训练 169 张，留出 25 张。三组均为 MRNF、Exposure Correction、上限 250000，第 1000 步激活网格，每 163 步细化，第 27500 步停止增长，第 28500 步停止细化。各自保留学习率、正则和渲染实现。
- 画质以邻帧曝光校正为主。两个 zsplat 程序分别重载最终断点，导出原始和校正渲染，使用 LichtFeld `compare` 对 RGB8 图像评分。LichtFeld 校正值来自原生末步评测，原始值来自同一工程关闭曝光及标定校正后的评测。核对所有留出文件名和逐像素参考值。原始 SSIM 也按 LichtFeld 有效窗口计算。对每个种子的留出视角等权平均，再对两次训练等权平均。
- 训练速度取第 1000 步结束至第 30000 步评测开始，合计 58000 步除以两次有效训练秒数之和。zsplat 使用 `curve.csv` 的训练时间差，扣除中间评测。LichtFeld 从进度日志估算，打印的 900 对应约第 1000 步。两者都保留中间写盘开销。[分段计时](intervals.csv)另按每千步的 100 到 900 步统计，并避开增长和细化截止点各前后 100 步，每次覆盖 22800 步。
- 全程秒数含启动、评测和写盘。zsplat 定期评测和保存断点，最后导出 PLY。LichtFeld 在末步评测并保存工程。离线重渲染和评分不计入训练耗时。
- NVML 按计算进程 PID 约每 10 至 11 ms 采样，含 CUDA 上下文及池保留量。训练峰值覆盖预热并剔除评测时间窗，zsplat 的各次评测窗口按评测步日志至 `curve.csv` 文件大小变化估算。训练中位数从第 1000 步后取样，两次各自的中位数再取平均。两个峰值列都取两次的最大值，整进程峰值包含评测和导出。短暂分配可能漏采。[每千步统计](vram.csv)按进度日志近似划分区间。

在仓库根目录编译对应版本，按场景和种子使用独立输出目录。`SCENE` 指向 room 或 bicycle，`SEED` 为 17 或 42，`LF` 指向 LichtFeld-Studio 源码目录。复现旧版时改用旧程序并设置 `ZSPLAT_GRID_CACHE=all`。

```sh
env -u ZSPLAT_GRID_CACHE ZSPLAT_JPEG_PREFETCH=1 stdbuf -oL ./build-cuda-rel/zsplat_train \
    colmap "$SCENE" "$SCENE/images_8" "$OUTPUT/zs" 30000 \
    --preset mrnf --total-steps 30000 --max-gaussians 250000 \
    --exposure-mode exposure_correction --grid-start 1000 --benchmark --seed "$SEED"

"$LF/build/LichtFeld-Studio" --headless -d "$SCENE" -o "$OUTPUT/lf" \
    --images images_8 -r 1 --seed "$SEED" --strategy mrnf --eval --test-every 8 \
    --steps-scaler 1 --eval-steps 30000 --max-cap 250000 --exposure-correction \
    --no-calibration-correction --gradient-loss-weight 0 --no-save-eval-images
```
