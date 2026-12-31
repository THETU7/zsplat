# Room 与 Bicycle 的 30000 步 MRNF 对照

## 留出集画质

主指标采用 Exposure Correction 的邻帧校正。每个场景使用两组种子，PSNR 和 SSIM 越高越好，LPIPS 越低越好。原始列对应关闭曝光校正后的同一模型。

| 场景 | 实现 | 校正 PSNR (dB) | 校正 SSIM | 校正 LPIPS | 原始 PSNR (dB) | 原始 SSIM | 原始 LPIPS |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Room | zsplat | 34.142 | 0.95823 | 0.05074 | 29.634 | 0.95484 | 0.05170 |
| Room | LichtFeld | 34.040 | 0.95777 | 0.05218 | 29.255 | 0.95366 | 0.05328 |
| Bicycle | zsplat | 26.127 | 0.76960 | 0.25111 | 23.633 | 0.76666 | 0.25200 |
| Bicycle | LichtFeld | 26.232 | 0.77560 | 0.24568 | 23.514 | 0.77028 | 0.24712 |

**Room 的均值接近。** zsplat 在两个种子的校正 PSNR 分别高 0.062、0.142 dB，78 组配对中有 54 组 PSNR 更高、57 组 LPIPS 更低。仍有局部例外，书架视角 `DSCF4939.JPG` 的两个种子平均低 2.975 dB，原始渲染的差距约为 0.802 dB。

**Bicycle 的校正画质由 LichtFeld 领先。** zsplat 的校正 PSNR 平均低 0.105 dB，50 组配对中有 46 组 SSIM 更低。未校正的 PSNR 则高 0.118 dB，但 SSIM 和 LPIPS 仍落后。长椅视角 `_DSC8703.JPG` 校正后平均低 0.791 dB。两个种子的观察不足以推广到其他场景。

逐次结果见 [8 次训练](trials.csv)，逐图结果见 [128 组配对评分](per-view.csv)。其中 `zs` 表示 zsplat，`lf` 表示 LichtFeld-Studio。

## 速度和显存

| 场景 | 实现 | 训练步/秒 | 全程耗时 (s) | 训练显存中位 (MiB) | 训练峰值 (MiB) | 整进程峰值 (MiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Room | zsplat | 395.5 | 78.41 | 512 | 512 | 512 |
| Room | LichtFeld | 512.7 | 59.78 | 264 | 296 | 382 |
| Bicycle | zsplat | 376.2 | 81.09 | 488 | 488 | 488 |
| Bicycle | LichtFeld | 433.5 | 70.53 | 261 | 294 | 478 |

zsplat 在 Room 和 Bicycle 上的训练吞吐率分别低 22.9% 和 13.2%，训练峰值分别高 216 MiB 和 194 MiB。Bicycle 的整进程峰值只差 10 MiB，因为 LichtFeld 在最终评测时从训练期最高 294 MiB 上升到 478 MiB。

另按[进度日志分段计时](intervals.csv)，避开每千步的保存和评测。第 1000 步后，每千步取第 100 到 900 步之间的区间。增长和细化的截止点各额外排除前后 100 步，单次共覆盖 22800 步。在这些区间内，Room 的 zsplat 和 LichtFeld 分别为 408.9 和 511.9 步/秒，Bicycle 分别为 386.8 和 432.8 步/秒。避开保存和评测后仍存在速度差距。

## 设置和复测

在同一块用作桌面显示的 RTX 5060 Ti（16311 MiB，驱动 620.85.02）上串行运行两个 Release 程序。zsplat 为 `5eecd01`，ztensor 为 `e321e1f`，LichtFeld-Studio 为 `405ef3e4b`。每个场景、每个实现分别用种子 17 和 42 从 COLMAP 稀疏点重新训练，第二组交换先后顺序，共八次训练。

使用 Mip-NeRF 360 的 `images_8`。Room 为 389 × 259，272 张训练图、39 张留出图。Bicycle 为 618 × 411，169 张训练图、25 张留出图。逐一核对两边留出文件名。两边均使用 MRNF 和 Exposure Correction，上限 250000，PPISP 预热 500 步，第 1000 步启用网格，每 163 步细化，第 27500 步停止增长，第 28500 步停止细化。学习率、正则、点交换和渲染器保留各自实现。结果只适用于这组分辨率和容量。

- 画质以邻帧曝光校正为主。重载 zsplat 断点的原始和校正渲染，量化到 RGB8，用 LichtFeld `compare` 计算三个指标。LichtFeld 的校正值取末步原生评测，原始值从同一工程关闭曝光与标定校正后复评。128 对参考图的 RGB 值逐像素相同。两套程序各自的校正 PSNR 在重渲染后与在线评测的逐图差异均小于 0.001 dB。按留出图等权平均，再对两个种子等权平均。表中的原始 SSIM 也使用相同的有效窗口，与 zsplat 在线全图 `raw_ssim` 有区别。
- 训练速度取第 1000 步结束至第 30000 步评测开始的吞吐率，两个种子合计 58000 步除以合计有效秒数。zsplat 使用 `curve.csv` 中的累计训练时间差，已扣除中间评测。LichtFeld 根据进度日志接收时间估算，该版本每 100 步先打印再更新后缀，显示 900 对应约第 1000 步。两边都保留中途保存的开销。
- 全程耗时取两次进程耗时的平均，含启动、评测与写盘。zsplat 每千步评测并保存断点，增长和细化截止时也评测，最后导出 PLY。LichtFeld 仅末步评测，包含 LPIPS，保存工程。额外的断点回放与离线评分单独进行。
- 用 NVML 按训练 PID 每约 11 ms 采样，包含 CUDA 上下文及显存池保留量。训练峰值剔除评测窗口，zsplat 根据评测步日志和 `curve.csv` 刷新时间估算窗口。整进程峰值包括评测和输出。训练显存中位数取两次运行各自中位数的均值，峰值均取两次运行的最大值，极短的瞬时峰值可能漏采。

在仓库根目录设置 `SCENE` 为数据集的 room 或 bicycle 目录，`LF` 为 LichtFeld-Studio 源码目录，`SEED` 为 17 或 42。每组使用独立的 `OUTPUT` 目录。

```sh
ZSPLAT_GRID_CACHE=all ZSPLAT_JPEG_PREFETCH=1 stdbuf -oL ./build-cuda-rel/zsplat_train \
    colmap "$SCENE" "$SCENE/images_8" "$OUTPUT/zs" 30000 \
    --preset mrnf --total-steps 30000 --max-gaussians 250000 \
    --exposure-mode exposure_correction --grid-start 1000 --benchmark --seed "$SEED"

"$LF/build/LichtFeld-Studio" --headless -d "$SCENE" -o "$OUTPUT/lf" \
    --images images_8 -r 1 --seed "$SEED" --strategy mrnf --eval --test-every 8 \
    --steps-scaler 1 --eval-steps 30000 --max-cap 250000 --exposure-correction \
    --no-calibration-correction --gradient-loss-weight 0 --no-save-eval-images
```
