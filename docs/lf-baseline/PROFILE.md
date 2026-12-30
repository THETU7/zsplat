# MRNF 训练差距的定位与优化顺序

2026-12-27，沿用[基线](README.md)的版本、GPU、场景、图像、种子、划分、MRNF 和 50 万上限。结论适用于正在增密的三阶 SH 训练。跑完 28500 步后统计路径会变，不能据此预测长程加速比。

## 优先级

1. **先改 MRNF 的反向合成统计写入**。同输入回放每步平均节省 garden 16.64 ms、room 1.48 ms。仅在训练私有路径启用，保留公共梯度输出。下文有端到端实测。
2. **以显存为目标，先消除增密时整套 Adam 输出的暂存，再调整缓存**。第 2445 步直接观察到约 259 / 207 MiB 的活跃请求增量。普通步只会间接受益于更低的分配高水位。先缩短渲染上下文、图像梯度和临时梯度的存活期，再分组更新并重排，最后才考虑改 ztensor。不要在每步强制清池。
3. **以速度为目标，第二项先优化高阶 SH 与 Adam**。当前两场景该内核相对 LichtFeld 多 0.83 / 0.64 ms。先用现有 FP32 模式作为参照，试验独立的紧凑动量和 SH 存储选项，再做按活跃块更新。兼顾显存，但精度、断点格式和优化轨迹风险更高。
4. **优化 MRNF 噪声及窗口更新**。独立的 diffuse 和 fold_mrnf 合计 0.77 / 0.77 ms，是整段消失时的理论上限。先优化噪声，低分辨率尤其值得测。对实时性优先且不接受精度变化的任务，可先于量化实施。
5. **最后复测同步、排序、解码与损失**。先在第 1 项落地后重新采样，再决定是否改调度。以上收益相互影响，不能直接相加。

## 哪些 GPU 操作拉开了差距

下表为 Nsight Systems 2026.1.3 采集第 2471–2570 步的均值，单位 ms/步。两个项目都在第 2445 步调整过拓扑，窗口内没有千步评测或拓扑调整。每个场景每个项目采集一次。详见[内核统计](kernels.csv)。

| 操作 | garden zsplat | garden LF | room zsplat | room LF |
| --- | ---: | ---: | ---: | ---: |
| 100 步墙钟跨度 / 100 | 24.050 | 7.575 | 5.488 | 2.381 |
| GPU 活动区间并集 / 100 | 23.517 | 7.397 | 5.264 | 2.149 |
| 反向合成 | 18.788 | 1.707 | 2.226 | 0.444 |
| 高阶 SH 反向与更新 | 1.306 | 0.478 | 1.002 | 0.363 |
| 几何预处理反向与其余 Adam 主内核 | 0.591 | 0.518 | 0.436 | 0.366 |
| 正向合成 | 0.479 | 0.597 | 0.256 | 0.212 |
| 所有设备复制 | 0.188 | 0.310 | 0.078 | 0.067 |

几何一行对 zsplat 求 preprocess_backward 和五次 update 的和，对 LF 求 preprocess_backward_sparse_geom_cu 与 adam_decay_invisible_geom_cu 的和。LF 在几何中还融合了噪声。每行只列对应主内核，省略了其他算子。LF 还运行双边网格、PPISP、校准等，例如 garden 的网格梯度内核用 0.390 ms。两边没有逐帧相同的投影与混合工作量，单个内核差值可大于整步差值。

### 1. 同输入验证反向合成

[zsplat 合成](../../src/kernel/cuda/RasterCUDA.cu#L916)已用[warp 归约](../../src/kernel/cuda/WarpGradients.cuh)合并 9 个参数梯度，但每个有效像素与高斯的交点仍向同一高斯写 **6 次 atomicAdd 和 1 次 atomicMax**。两项为误差图和边缘图得分，五项为绝对梯度 x/y、计数、权重和、最大权重。一个 warp 内同一轮的 id 相同，像素重叠越多，竞争越重。

[MRNF fold](../../src/kernel/cuda/MrnfCUDA.cu#L145)只读取两个得分和后两项统计。使用 maps 时不执行[普通梯度累计](../../src/training/Training.cpp#L389)，默认熵正则为零。LF 实际调用的是 [FastGS 64 线程内核](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh#L3495-L3566)，把 MRNF 权重和得分纳入分层归约，最大值用 warp max。两者已有覆盖掩码，重复实现掩码不能解决这里的逐像素写入。

在独立构建中，对每个 zsplat 输入顺次重放四种内核，逐步轮换次序。用同流 CUDA Event 夹住单次 launch，清零输出和最终供训练使用的原版调用不计时。每个场景 100 次，详见[逐次回放](replay.csv)。序号按反向调用计数。

| 变体 | garden ms | room ms | 用途 |
| --- | ---: | ---: | --- |
| 原版七项逐像素原子写 | 18.729 | 2.156 | 参照 |
| 只保留 MRNF 所需四项，仍逐像素写 | 10.782 | 1.337 | 隔离三个多余通道 |
| 四项按 warp 归约，单 lane 写回 | 2.093 | 0.671 | 原型 |
| 全关密度统计 | 1.067 | 0.394 | 只估算余量，无法正常增密 |

原型对三个和、一个最大值分别做 16、8、4、2、1 距离的 shuffle，非贡献像素填零。每个 warp 每次重放最多四次统计原子写。原型仍按原尺寸分配统计缓冲，不预期明显降低显存。两场景各 100/100 次快于原版。正式实现应由 [Trainer::step](../../src/training/Training.cpp#L173) 显式传递统计需求。若熵正则要读计数、其他策略需要完整统计、公共调用要求五列输出或没有覆盖掩码，保留现有路径。保持逐像素反向顺序，测试部分覆盖、空 tile、边界、极低透明度、峰值和不同规模下的数值误差。

### 从头训练 3000 步验证

按原型、原版、原型顺序跑两场景，[逐次记录](prototype.csv)包含最终活跃数、逐图均值和显存。原版为本轮单次复测，原型两次取均值。窗口与基线相同，按第 2100–2900 步的日志时差计算。全程包括评测、断点和导出。

| 场景 | 窗口 ms/步，原版 → 原型 | 窗口加速 | 全程秒，原版 → 原型 | 全程加速 | 原版 PSNR | 两次原型 PSNR |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| garden | 23.93 → 7.02 | 3.41× | 56.83 → 18.66 | 3.05× | 25.047 | 25.069、25.030 |
| room | 5.53 → 3.86 | 1.43× | 13.64 → 9.94 | 1.37× | 29.369 | 29.482、29.218 |

原型 garden 约 142 步/s，已接近 LF 基线 133 步/s。room 约 259 步/s，仍低于 LF 的 427 步/s。两项目默认训练内容不同，不能据此推断同等画质下的速度。room 一次低了 0.15 dB，SSIM 从 0.92374 降到 0.92260。归约改变浮点求和顺序，可能影响选点。样本不足以证明质量等价，正式合并前应跑多种子 7k/30k 和断点续训。room 原型窗口显存中位数两次均为 952 MiB，原版为 920 MiB，未显示稳定的显存收益。

## 显存从哪里来

[探针原始数据](memory.csv)在 zsplat 各阶段入口记录 ztensor 存活请求字节、CUDA 默认池 UsedMemCurrent 与 ReservedMemCurrent。三者是不同层次的计数，不能相加。小块 slab、桶对齐、缓存和驱动页粒度都会造成差异。LF 的进程显存见[独立采样](results.csv)，没有用 zsplat 的分配器计数推断 LF 的精确分项。

| 观测点，MiB | garden | room |
| --- | ---: | ---: |
| 第 2500 步进入前向，存活请求 | 327.25 | 252.16 |
| 进入 Adam 前，存活请求 | 478.70 | 333.63 |
| 第 2445 步进入 Adam 前 | 480.84 | 335.44 |
| 第 2445 步 Adam 后、扰动前 | 740.08 | 542.40 |
| 第 2571 步清池前，默认池使用 / 保留 | 523.25 / 832 | 428 / 768 |
| 清池后，默认池使用 / 保留 | 371 / 736 | 276 / 608 |
| 第 2599 步结束时，默认池使用 / 保留 | 493.25 / 800 | 368 / 608 |

- [预算代码](../../src/density/DensityBudget.cpp#L19)给出每行 764 B。三阶 59 个 FP32 参数及两份动量共 708 B，加上 3 个统计量和 11 个窗口量。第 2500 步 garden 活跃 412694 行、容量 423477，room 活跃 328670 行、容量 343706。仅容量乘行宽就约 308.5 / 250.4 MiB。满 50 万时约 364.3 MiB。
- [增密步](../../src/training/Training.cpp#L197)为防止 gather 覆盖仍会被读取的旧行，强制 stage。2445 步更新前 383483 / 305112 行乘 708 B 对应 258.9 / 206.0 MiB，与观察量级一致。[commit_rows](../../src/density/DensityStorage.cpp#L51)还要处理预留容量、快照和同源多次复制。优先让更新后不影响选点的 SH 分组延迟到 plan 已知时分块写入，保留快照分离、旧行多次读取和新增行清零语义。不要把整套暂存直接改成原地覆盖。
- [ztensor 池](../../third_party/ztensor/src/core/cuda/CudaMemoryPool.cpp#L349)在窗口外同步并调用一次 trim_cached_memory，存活请求不变，实际保留量只下降 96 / 160 MiB，garden 28 步后已回升 64 MiB。保留量与存活量之差不能当作全部可释放空间。建议按增密代际复用 workspace，记录分配大小及生命周期，再评估分桶或稀有大块缓存预算。

## 其余优化的依据与风险

**高阶 SH 与 Adam**。zsplat [fused_sh](../../src/kernel/cuda/RasterCUDA.cu#L1460) 已融合求导和更新，但不可见行也读写 45 个 FP32 系数、两组 FP32 动量。按每项一次读写，光这部分每行就有 1080 B 逻辑流量。LF 的 [Adam 布局](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/optimizer/adam_optimizer.cpp#L710-L739) 对 SH 两个动量合计用 2 B/单元，其他组用 4 B/单元。Nsight 捕获的 [SH 内核](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh#L1490-L1510) 为 16 基、UPDATE_SHN 和 VALUE_Q16 均开启，用活跃块索引和共享查找表。只算 45 个高阶系数，把值从 4 B 降为 2 B、动量从合计 8 B 降为 2 B，50 万行的理想差额为 171.7 MiB，未扣除对齐、量化边界与元数据。分开做存储精度和稀疏更新实验。不能直接跳过不可见行，须验证延迟动量及参数演进、再可见时误差、增密前状态、断点恢复和 PLY 导出。

**噪声及统计窗口**。[diffuse](../../src/kernel/cuda/MrnfCUDA.cu#L169) 用[双精度随机采样](../../src/kernel/common/Sampling.h#L20)，三轴独立调用，包含 exp、log 和 cos。LF [几何更新](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/rasterization/fastgs/rasterization/include/kernels_backward.cuh#L1337-L1394)先筛掉高不透明度行，单精度成对生成正态数，限幅规则也不同。先测保持随机序列的提前过滤和减少均值复制，再单独评估改变随机数实现。fold_mrnf 每行复制 11 个数再修改，尝试无快照时原地更新。验证更新顺序、种子复现、扰动分布和留出质量。

**同步**。garden 的 cudaMemcpyAsync 主机累计时间看似每步 22.87 ms，其中前向约 21.61 ms。[分箱计数读回](../../src/kernel/cuda/RasterCUDA.cu#L1787)与[损失读回](../../src/training/Training.cpp#L280)会等待排队任务。每步 16 B 和 4 B 两次 D2H 设备复制合计仅约 0.0014 ms，GPU 活动并集与窗口跨度接近。不能把 CPU 等待与 GPU 时间相加。延迟读回需要维持非有限损失阻止参数更新的语义。

## 复核方法

- 用基线脚本同一命令将步数改为 2600，LF 追加 `--profile-window=2471:2571`。zsplat 复制 Training.cpp 与 ColmapTraining.cpp 到构建目录，沿用 Release 编译命令和原静态库，在加载目标到 step 返回间插入 NVTX。仅在临时构建读取分配表。LF 的标记位于 train_step 内，主机边界略有差异。
- 使用 `nsys profile -s none --cpuctxsw=none -t cuda,nvtx --cuda-memory-usage=true --export=sqlite`。取 100 个 train_step 范围首尾，以范围内提交的 CUDA Runtime correlationId 关联 kernel、memcpy 和 memset，包含其他流。核函数按 shortName 聚合后除以 100，重叠区间只在计算并集时去重。异步任务可跨边界，所以并集只作忙碌程度参考。
- 回放、原型训练与 Nsight 分开执行。临时原型只验证本次 MRNF 配置，尚未实现完整分派、数值回归或其他策略支持，不可替代发布程序。原始跟踪、临时源码、编译脚本与日志保存在本地 `build-lf-profile/`，未修改两个训练库和 ztensor 子模块。
