# P9 复测方法

## 正式计时

各构建使用单独的目录。以下命令面向 Linux、CUDA 13.3 和 SM 120。其他显卡按本机设置架构。建议在各自的源码目录构建 P8（`205e8cc`）和 P9，使用相同的 ztensor 子模块版本。先设置 `P8` 为 P8 的 `zsplat_train` 路径。

```bash
cmake -S . -B build-p9/cuda -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DBUILD_CUDA_MODULE=ON \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build-p9/cuda --parallel 4
ctest --test-dir build-p9/cuda --output-on-failure
python3 -m unittest discover -s tests -p 'test_*.py'

P9=build-p9/cuda/zsplat_train
python3 scripts/benchmark_p9.py build-p9/matrix --baseline "$P8" --train "$P9" \
  --cases full half small room --modes default lf-default lf fp32 regular compressed \
  --plan-only
```

[矩阵脚本](../../scripts/benchmark_p9.py)默认读 `~/data/3dgs/360_v2` 和 `~/git/LichtFeld-Studio/build/LichtFeld-Studio`，可用 `--data` 和 `--lf` 覆盖。需 Python、NumPy 和 Pillow。去掉 `--plan-only` 才会串行启动训练，默认每次从头跑 30,000 步，每个进程使用新目录。加 `--abba` 可让每个 zsplat 案例按先后、后先次序交错复测。加 `--score` 在所有训练结束后调用 [score_2g.py](../../scripts/score_2g.py)，每张留出图等权，单独统计第 7,000 和 30,000 步的 PSNR、SSIM、LPIPS 和边缘 MSE。原图每次仅两轮浮点 RGB 导出就需要约 9.35 GiB，另需模型、断点及评分空间。

```bash
python3 scripts/benchmark_p9.py build-p9/pair --baseline "$P8" --train "$P9" \
  --cases full --modes regular compressed
python3 scripts/benchmark_p9.py build-p9/report --score --report-only build-p9/pair/full-*
```

- `full`、`half`、`small` 分别是 garden 的 images、images_2、images_4，`room` 用 images_8。核对 COLMAP 名称和 ID、所有 JPEG 尺寸、日志中的采样相机、增密步及限流记录、留出图数量和导出尺寸。输出目录名在同一次汇总中须唯一。
- `default` 使用 zsplat 的 legacy、FP32、默认上限与单图留出。legacy 禁用多视图 benchmark。`lf-default` 沿用 LF 默认设置，只指定数据、图像目录、训练步数和无界面输出。二者仅用于了解默认工作流成本。
- MRNF 对齐组统一 50 万上限、种子 0、按文件名排序从第一张开始每八张留出一张。zsplat 的 `fp32` 在新版 MRNF 上追加 `--no-compact-sh`，旧版沿用 FP32 默认值，`regular` 显式开启紧凑、稀疏 SH，`compressed` 再加有损动量压缩。`lf` 显式传 `-r 1 --max-width 0` 关闭缩放，核验日志和留出拼图。跨项目比较用完整进程时间。随机序列、初始化、增密规则、损失（包括 LF 的模糊容忍和边界处理）、相机校正、评测与导出日程仍有差异。
- 训练器秒数含中途断点，扣除在线评估。墙钟包括加载、在线评估、导出和退出，离线评分另计。zsplat 的评估 FPS 只计预热后出图。LF 的单图评估时间单列。`ply_after_ckpt_s` 是最终断点与 PLY 的文件修改时间差，只近似反映主机传输和写入时间。PID 样本按 10 ms 请求，实际频率见 `samples_per_s`，可能漏掉两次采样之间的短峰。
- 每次保留命令、环境、PID、日志、显存采样、返回码、进程秒数和完整训练产物。汇总区分成功、失败和缺失评分。若日志未给出失败步或分配字节，相应列保持空白，不从末条进度推算。

## 分阶段诊断

对应提交见[对照版本](README.md#实现和对照版本)。要给 P8 加探针，使用 `6ac1692` 的 `zsplat_training_probe`，其中尚无两个 CUDA 微基准。P9.2 使用 `59102c1`。复现显存表中借用缓冲前的 `p9` 时，在 `df745a7` 的独立副本中将 `src/raster/` 换回 `0251ea7` 的版本，保留 `df745a7` 对 `RasterCUDA.cu` 的颜色内核改动。`final` 使用完整 P9。追踪阶段均不预取。

单独启用诊断构建。仅探针进程注册观察器，正常训练无需启用此选项。诊断不更改训练配置、采样器、GUI 或 Agent 的能力。断点应来自同场景的 benchmark 训练，并留够追加步数。可在新目录按下例生成。

```bash
cmake -S . -B build-p9/diag -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CXX_COMPILER=/usr/bin/clang++ -DBUILD_CUDA_MODULE=ON \
  -DCMAKE_CUDA_HOST_COMPILER=/usr/bin/g++-15 -DCMAKE_CUDA_ARCHITECTURES=120 \
  -DZSPLAT_BUILD_TRAINING_PROBE=ON
cmake --build build-p9/diag --parallel 4 --target zsplat_training_probe zsplat_adam_probe zsplat_dssim_probe
SCENE=/home/thetu/data/3dgs/360_v2/garden
"$P8" colmap "$SCENE" "$SCENE/images_4" build-p9/seed 20000 \
  --benchmark --preset mrnf --seed 0 --max-gaussians 500000 --compact-sh --sparse-sh
CKPT=build-p9/seed/training.ckpt
PROBE=build-p9/diag/zsplat_training_probe
python3 scripts/trace_training.py "$SCENE" "$CKPT" build-p9/order --probe "$PROBE" --repeats 3
python3 scripts/trace_training.py "$SCENE" "$CKPT" build-p9/frozen --probe "$PROBE" \
  --patterns mix group --trim none driver both --rounds 3 --fixed
python3 scripts/trace_training.py "$SCENE" "$CKPT" build-p9/eval --probe "$PROBE" \
  --patterns mix --steps 64 --eval-every 16 --nsys
python3 scripts/training_probe/cache.py build-p9/frozen/*-0 > build-p9/cache.csv
build-p9/diag/zsplat_dssim_probe > build-p9/dssim.csv
build-p9/diag/zsplat_adam_probe > build-p9/adam.csv
```

[计划生成和汇总](../../scripts/trace_training.py)每个组合用独立进程，禁用 JPEG 缓存和预取。每轮先执行指定步数，再回小图 8 步，按选项不清理、仅清 CUDA 默认池或继续清张量池，最后再跑 8 步。训练模式持续推进。固定回放每步复制同一 Trainer，只更新副本，强制走共享快照保护路径，额外存储也计入峰值。两种模式分开比较。mix 和 group 先生成完全相同的相机采样索引与尺寸配对，再按 4212 中的位置稳定分组。定期评估选用留出图，不参与训练。观察增密和扩容可用第 1,000 步断点配 `--patterns small --steps 700`，观察停止增密可用第 28,000 步断点配 `--patterns small --steps 505`。

[分配探针](../../scripts/training_probe/Trace.cpp)通过 GNU 链接器的 `--wrap` 在静态链接的 LP64 Linux 程序中记录固定版本 ztensor 的 CUDA 请求和返回驱动的块。升级上游时复核符号、分桶和命中计数。使用默认单设备和张量池，不要设置 `ZT_DISABLE_CUDA_CACHE=1`。同步采样会改变池保留量。

| 文件 | 口径 |
|---|---|
| plan.txt、steps.csv | 顺序、相机与尺寸、绝对迭代、活跃行、逻辑容量和实际 SH 容量。评估列记录 DSSIM，训练列记录训练损失。 |
| events.csv | 按发生顺序记录逻辑 alloc/free 和实际异步 acquire/evict。live 含 slab 请求。capacity 和 cached 仅统计观察到的异步分配块，bucket 为 0 的小请求不纳入。单位字节。 |
| phases.csv | 逐阶段同步，记录请求与分桶容量末值和独立峰值、命中、未命中、归还驱动次数、CUDA 池当前值和高水位。sort 行末的 visible 与 scratch_floats 是可见行及工作区 FP32 元素数。 |
| cycles.csv | 每轮大图阶段的峰值、回小图、各次清理及再次运行的末值。每种高水位独立取最大值。 |
| nsys.csv | 第二个进程只标 NVTX，不做逐阶段同步。按启动线程和 correlation ID 匹配设备内核及分配。gpu_ms 是内核时间之和，allocated_bytes 是累计流量。net_peak_bytes 在分配及内核开始时对设备内存事件的净字节取峰值，包括此前未标记阶段的存量。 |
| cache.csv | [离线模拟](../../scripts/training_probe/cache.py)只重放非 slab 块。observed 取实测，其他行只估算申请次数、有效请求外的分桶容量和空闲块，不预测耗时或驱动保留量。 |

[压缩组交错回放](ADAM.md) · [DSSIM 原图与分条对照](../FUSED_DSSIM.md#p9-大图分条)
