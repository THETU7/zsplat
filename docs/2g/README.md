# 2G 长程对照

暂时保留 `legacy`。只有相同场景、留出划分、上限和种子的结果可作同预算比较。预设同时改变初始化、学习率和增长规则，不能把整套预设的差值归因于某个算子。

## 首轮结果（2026-12-19 至 20）

按本次确认的范围完成 **16/16 项**。room 和 bicycle 各跑四个 zsplat 预设、三个 LichtFeld 策略和一次原版 Graphdeco。统一种子 0，zsplat 和 LichtFeld 上限 50 万，原版自然增长。**保留 legacy 默认值**。本轮没有训练 legacy，无法判断切换对已有用户的净收益。单种子也无法估计方差，未做同时间质量对照。

表中 PSNR 为 dB，SSIM、LPIPS 和活跃点数取第 30000 步，耗时为训练进程总秒数。详见 [32 组指标](results.csv)、[1024 条逐图评分](views.csv)、[244 个在线曲线采样](curves.csv)、[同预算配对差值](paired.csv)和[运行环境](environment.json)。CSV 中 z、lf、graph 分别对应下表三个引擎，cap=0 表示未传上限。

| 场景 | 实现 | PSNR 7k | PSNR 30k | SSIM | LPIPS ↓ | 活跃点 | 秒 | 峰值 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| room | zsplat igs+ | 31.039 | 33.502 | 0.9624 | 0.0487 | 500000 | 914.8 | 2136 |
| room | LichtFeld igs+ | 30.870 | 33.221 | 0.9620 | 0.0471 | 500000 | 98.3 | 448 |
| room | zsplat mcmc | 31.610 | 33.009 | 0.9583 | 0.0556 | 500000 | 1041.5 | 2072 |
| room | LichtFeld mcmc | 30.408 | 32.914 | 0.9605 | 0.0512 | 500000 | 113.6 | 454 |
| room | zsplat mrnf | 31.182 | 33.219 | 0.9607 | 0.0504 | 499980 | 893.1 | 2200 |
| room | LichtFeld mrnf | 32.609 | 34.035 | 0.9596 | 0.0471 | 500000 | 85.2 | 516 |
| room | zsplat vanilla | 30.665 | 32.673 | 0.9544 | 0.0631 | 500000 | 853.0 | 2072 |
| room | Graphdeco vanilla | 30.621 | 32.812 | 0.9605 | 0.0551 | 767160 | 720.1 | 2752 |
| bicycle | zsplat igs+ | 25.628 | 26.532 | 0.8137 | 0.1767 | 500000 | 1229.2 | 2272 |
| bicycle | LichtFeld igs+ | 25.818 | 26.264 | 0.8157 | 0.1729 | 500000 | 99.3 | 546 |
| bicycle | zsplat mcmc | 24.807 | 25.801 | 0.7719 | 0.2321 | 500000 | 1410.3 | 2208 |
| bicycle | LichtFeld mcmc | 25.211 | 26.290 | 0.8079 | 0.1929 | 500000 | 116.7 | 550 |
| bicycle | zsplat mrnf | 25.563 | 26.350 | 0.8106 | 0.1812 | 499965 | 1386.2 | 2400 |
| bicycle | LichtFeld mrnf | 26.644 | 27.119 | 0.8273 | 0.1608 | 500000 | 113.7 | 610 |
| bicycle | zsplat vanilla | 24.692 | 25.748 | 0.7511 | 0.2719 | 500000 | 973.9 | 2176 |
| bicycle | Graphdeco vanilla | 25.791 | 26.902 | 0.8470 | 0.1237 | 3824303 | 2852.4 | 9974 |

### 如何解读

- **zsplat 内部**　IGS+ 在两景的最终 PSNR、SSIM 和 LPIPS 最好，较本项目 Vanilla 分别提升 0.830 和 0.784 dB。代价是固定轨迹 FPS 从 489/551 降至 380/385，两轮存活率从 95.2%/81.5% 降至 77.0%/71.8%。MRNF 在 bicycle 用 127.6 秒达到在线 25 dB，快于 IGS+ 的 152.5 秒。不能只依据最终 PSNR 选择训练预设。
- **同预算跨项目**　以下均为 zsplat 减 LichtFeld。MRNF 最差 PSNR 差在 room（−0.816 dB），最大 LPIPS 回退在 bicycle（+0.0204）。MCMC 在 room 高 0.095 dB，在 bicycle 低 0.489 dB，后者 LPIPS 增加 0.0392。IGS+ 在 room 高 0.281 dB、bicycle 高 0.268 dB，LPIPS 分别增加 0.0016、0.0038。三组均未体现耗时、峰值显存或活跃点数改善 10% 的效率优势。LichtFeld 三组均启用相机校准，MRNF 开启曝光，MRNF 与 MCMC 的尺度正则均为 0.01，MCMC 不透明度正则为 0.01。性能差距包含光栅器、优化器、解码缓存和评测频率等因素。
- **原版自然增长**　Vanilla 与 Graphdeco 的最终差值为 room −0.140 dB、bicycle −1.155 dB。原版在 bicycle 达到 382 万点，无法据此判断同上限质量。原版两处 PLY 重新渲染后的所有 GT 与统一参考 RGB8 逐像素一致。LichtFeld 12 组离线均值相对其原生未对齐均值的最大绝对偏差分别为 PSNR 0.000008 dB、SSIM 0.0000006、LPIPS 0.0000004。

### 失败、重试和验证

1. 初次试跑的控制脚本退出后，旧版 room Vanilla 子进程仍在运行，确认后停止并剔除旧记录。独立 LichtFeld 预跑同样未计入本表。正式 room Vanilla 初段与预跑及测试有 GPU 竞争，耗时和峰值仅供诊断，不作效率判定。所有正式 zsplat 运行均未触发追加显存限流。
2. 原版扩展初次构建遇到编译器版本和头文件问题，使用下述构建环境完成。room 的 render.py 首次因缺少 torchvision 失败。安装 torchvision 0.28.0+cu130 后从原 PLY 补做两次渲染和评测，没有重训。16 项均有完整记录，无 OOM，未降低上限。
3. CPU CTest 70/70、真实 GPU CTest 125/125、Python 评测测试 5/5 通过。查看器 MCP 集成检查通过，覆盖任务状态、输出文件、留出与续训。未手动点击训练对话框。修改的 C++ 文件通过 clang-format 检查。

## 数据和复现

采用 Mip-NeRF 360 的 `images_8`，按完整相对文件名字节升序排列，索引从 0 开始，8 的倍数为测试图。保存的 [room](room.tsv) 有 272 张训练图、39 张测试图、112627 个初始点，[bicycle](bicycle.tsv) 分别为 169、25、54275。使用数据集已有的 COLMAP 稀疏重建，不重新跑 SfM。训练采样、相机范围、3D 平滑和 MRNF 视角计数只用训练集。初始点不按测试图做筛选或播种。相同随机种子不保证跨引擎视角序列相同，CUDA 原子累加也不保证逐位重放。

环境为 RTX 5060 Ti 16 GiB、驱动 620.85.02、CUDA 13.3、SM 120、Clang C++17、Release `-O3 -DNDEBUG`。zsplat 以 `5697840` 加本次改动构建，ztensor `e321e1f`。LichtFeld-Studio 使用 `405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2`，Graphdeco gaussian-splatting 使用 `54c035f7834b564019656c3e3fcc3646292f727d`。本机原版使用 PyTorch 2.13.0+cu130，GCC 15 编译两个 CUDA 扩展，在构建副本的 rasterizer_impl.h 补充缺失的 cstdint 头。使用独立数据目录让原版写入 points3D.ply。

按 [README](../../README.md) 构建 CUDA 版，准备 Python 3、NumPy、Pillow、nvidia-smi、上述版本的 LichtFeld 可执行文件和 Graphdeco 训练环境。以下命令从仓库根目录运行，环境变量分别指向数据集根目录、新输出目录、LichtFeld 程序、Graphdeco 仓库及其 Python 解释器。

```bash
python3 scripts/benchmark_2g.py "$DATA" "$OUT" \
  --train "$PWD/build-cuda-rel/zsplat_train" --lf "$LF" \
  --graph "$GRAPH" --python "$GRAPH_PYTHON" --caps 500000 --seeds 0
python3 scripts/report_2g.py "$OUT"
```

- 加 `--plan-only` 只生成 `plan.json`。省略 `--caps` 和 `--seeds` 展开 50 万、100 万、300 万、各自默认与种子 0、1、2。0 表示省略上限参数。原版没有原生上限，safe_state 固定种子 0，只作默认对照。未传 `--graph` 则不运行原版。可用 `--scenes` 和 `--images` 切换场景及 JPEG 子目录，要求相机为受支持的 COLMAP 针孔模型。
- 每项有独立目录、命令、运行状态和日志。重复运行同一清单跳过完成项，保留异常目录以便诊断。重试前将异常目录移到清单外存档。失败不降低上限。若训练已成功且目录含 `trained`，给同一条命令加 `--retry-evaluation` 可只重试失败的渲染与评测。LichtFeld 和原版的训练与评测依赖各自的运行环境，查看器和 Agent 只启动 zsplat 训练。
- `results.csv` 逐次记录两处采样，`summary.csv` 按种子汇总均值和样本标准差，`paired.csv` 按场景、预设、上限与步数统计匹配种子的 zsplat 减参考值及样本标准差，单种子离散度留空。`worst.csv` 取平均 PSNR 差最小的场景。`incomplete.csv` 列出待测、运行中、失败或缺少指标的项。存在未完成项时汇总命令返回非零。

## 指标与限制

- 所有路径均用同一组原始 JPEG 经 Pillow 解码为 RGB8 目标。zsplat 在第 7000 步和末步导出裁剪至 [0,1] 的 float32 CHW，评测时四舍五入至 RGB8。LichtFeld 读取该版本保存的右半幅渲染图，原版用 render.py 从对应 PLY 渲染。逐图验证文件名或相机顺序与尺寸，统一调用 LichtFeld `compare`，按视角等权平均 PSNR、SSIM 和 LPIPS，不使用对齐后指标。边缘掩码取目标 RGB 与左或上邻居的通道平均绝对差大于 0.1 的像素，统计 RGB MSE，空掩码记 0。
- 每次运行使用一个 30000 步计划。zsplat 的 `views.csv`、`curve.csv` 在每 1000 步、停止增长、停止调整和末步记录。本次实验的在线分数来自 nvJPEG 与 float32，SSIM 使用零填充 11×11 高斯窗，σ=1.5。达标时间取每 1000 步首次平均在线主 PSNR ≥25 dB 的累计训练秒数。离线 RGB8 与在线指标分开。核对同一批 RGB8 的 compare 均值与 LichtFeld 原生未对齐均值时容差取 PSNR 0.0001 dB，SSIM、LPIPS 各 0.00001。
- 新运行启用 Exposure Correction 时，在线主值改为[邻帧校正分数](../EXPOSURE.md#评测口径)。`curves.csv` 保留 `raw_*` 和可用的 `camera_*`、`nearest_*`，旧文件没有 `raw_*` 时沿用当时的主值。2G、P9 离线报告用 `score_source` 标明输入来源，`raw_rgb` 是 zsplat 的未校正渲染，`lf_eval_png` 和 `graph_render_png` 分别是 LichtFeld 和 Graphdeco 的评测图片。
- `seconds` 包含 JPEG 解码、训练、行追踪与之前的周期断点写入，扣除评测，采样点同步 CUDA 流。`wall_s` 从创建训练进程到退出，包含加载、内置评测和写盘，不含后续独立渲染和 compare。各引擎评测与落盘频率不同。`peak_mib` 每 100 ms 由 nvidia-smi 按训练 PID 取峰值，可能遗漏瞬时分配。渲染 FPS 在同一有序留出轨迹预热一次后同步计时，不含解码与指标。
- `refine.csv` 记录每轮同步耗时。P95 取最近秩。以行映射追踪克隆子行、分裂后的两个子行和 MCMC 重定位/追加行，MCMC 供体即使重置动量仍保留身份。两轮后存活比例按出生行数加权，末两轮尚无完整观察期，排除在分母外。诊断只读行映射，不参与更新。参考实现未导出同口径的 Refine、行存活、分配容量与固定轨迹 FPS，留空。
- 同预算固定上限和初始稀疏点，不强制活跃行数相同。Vanilla 初始尺度乘数/不透明度为 1/0.1，500 起每 100 步调整，15000 截止。MRNF 为 0.1/0.5，每 163 步调整，27500 停止增长、28500 停止调整。MCMC 为 0.1/0.5，使用误差采样、连续噪声，25000 截止。IGS+ 为 0.1/0.1，每 500 步调整，15000 截止。默认上限依次为 100 万、500 万、100 万、400 万。
- zsplat 使用黑背景、SH3、各预设学习率和光度损失，未额外指定 `--losses preset`。LichtFeld 用各自训练默认设置，保留 training_config.json。其 MRNF 默认开启曝光和相机校准，zsplat 未跟随。Vanilla 随机分裂、MRNF 预算调度、MCMC 多副本校正、IGS+ 二次增长计划已接入。初始尺度估计、梯度尺度、边缘与误差图、窗口历史、随机数及调整顺序仍有差异，详见 [2A–2F](../DENSIFICATION_ROADMAP.md#2a--训练预设与调度)。

## 其余清单

[remaining.tsv](remaining.tsv) 排除已安排的 16 项，保留 494 项。Mip-NeRF 360 剩余 154 项，Tanks & Temples 和 Deep Blending 各 170 项。后两套数据使用 [INRIA 发布的 COLMAP 包](https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/datasets/input/tandt_db.zip)（SHA-256 `816e62f22a161abbfe841d2a6b10cdf036e297c9fa289b3bfeee9c6ec526d7e1`），已检查压缩包 CRC、JPEG 和 PINHOLE 元数据。保留原始 images 分辨率。下列命令只生成计划，不启动训练。根目录下分别放置 360_v2、tandt、db 子目录。去掉 `--plan-only` 可执行，支持按上限、种子、场景继续筛选。

```bash
for dataset in 360_v2 tandt db; do
    case "$dataset" in
        360_v2) views=(--images images_8 --scenes room bicycle) ;;
        tandt)  views=(--images images --scenes train truck) ;;
        db)     views=(--images images --scenes drjohnson playroom) ;;
    esac
    python3 scripts/benchmark_2g.py "$ROOT/$dataset" "$OUT/$dataset" \
      --manifest docs/2g/remaining.tsv "${views[@]}" --plan-only \
      --train "$PWD/build-cuda-rel/zsplat_train" --lf "$LF" \
      --graph "$GRAPH" --python "$GRAPH_PYTHON"
done
```
