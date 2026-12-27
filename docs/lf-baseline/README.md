# LichtFeld Studio 与 zsplat 训练性能基线

查看[源码对比、Nsight 采样和优化优先级](PROFILE.md)，其中包含 MRNF 反向合成原型的端到端验证。

2026-12-26 在同一块 RTX 5060 Ti（16311 MiB，驱动 620.85.02，兼作桌面显示）上串行运行两个 Release 命令行程序。每个组合从 COLMAP 稀疏点重新开始，使用 MRNF、种子 0、上限 500000，运行原调度的前 3000 步。这里比较的是现有程序的训练表现，未测试 GUI 帧率或等质量收敛时间。

## 结果

按全程吞吐率，LichtFeld 在 garden 和 room 上分别达到 zsplat 的 2.43 倍和 1.79 倍。以第 2100–2900 步作为优化对照窗口，吞吐率差距扩大到 3.12 倍和 2.33 倍，zsplat 的显存中位数分别为 LichtFeld 的 2.13 倍和 2.88 倍。

garden 的全程峰值容易掩盖训练差距。两次带时间戳的 LichtFeld 运行在末步评测前最高为 512、514 MiB，评测开始后都达到 1256 MiB。zsplat 三次全程峰值在 1230–1358 MiB 之间。优化训练时建议同时跟踪窗口吞吐率和窗口显存，部署时另看全程峰值。

| 场景 | 实现 | 最终高斯数 | 全程秒 | 全程步/秒 | 全程峰值 MiB | 窗口步/秒 | 窗口显存中位 MiB | 窗口峰值 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| garden | LichtFeld | 500000 | 23.56 | 127.35 | 1256 | 132.65 | 495 | 509 |
| garden | zsplat | 500000 | 57.23 | 52.42 | 1230 | 42.45 | 1054 | 1230 |
| room | LichtFeld | 405526 | 7.51 | 399.51 | 498 | 427.33 | 320 | 366 |
| room | zsplat | 405309 | 13.41 | 223.67 | 1048 | 183.24 | 920 | 1016 |

[逐次数据](results.csv)中 lf 为 LichtFeld，z 为 zsplat。全程指标取三次运行的中位数，包含首次运行。第 2100–2900 步窗口避开了启动、每千步的评测和断点写入，仍包含增密与图像加载。garden 第一次用了原有的 2G 采样器，未记录阶段时间戳，该窗口仅有两次数据。room 有三次。

## 数据和口径

- 使用 Mip-NeRF 360 的 garden（images_4，1297 × 840，161 训练、24 留出）和 room（images_8，389 × 259，272 训练、39 留出）。两个项目直接读相同 JPEG，LichtFeld 用 `-r 1`。按文件名排序从第 0 张起每 8 张留出一张。逐轮核对 zsplat 划分与 LichtFeld 评测文件名。跨引擎的采样顺序、增密、损失和图像处理仍有差异。
- 全程秒数从创建进程前计到退出，包含初始化、训练、评测和写盘。步/秒用 3000 除以全程秒数。zsplat 在 1000、2000、3000 步评测并写断点，末尾导出 PLY。LichtFeld 在末步做含 LPIPS 的评测并保存 .licht。两个程序内置计时对评测的处理不同，不能直接比较日志中的吞吐率。
- 窗口步/秒按收到进度日志的时间差估计。此版本 LichtFeld 每 100 步先打印进度再设置新文本，故用显示的 2000 和 2800 对应实际 2100 和 2900。升级后需复核 `src/training/progress.cpp`。日志异步输出可能引入误差。
- 用 `nvidia-smi` 约每 100 ms 采样，按训练 PID 过滤。显存包含 CUDA 上下文和分配器保留空间，短峰可能漏采。CSV 中 median_mib 是单次全程样本的中位数，peak_mib 是单次最大值，late_ 前缀表示窗口统计。估算容量时请同时看各次最大值和其他进程用量。
- [历史 30000 步实验](../2g/README.md)使用另一版 zsplat。短程测试仍在增长，不能线性外推到完整训练。

## 复测

在仓库根目录使用新输出目录。脚本复用 2G 的命令构造和划分检查，需要 Python 3.10+、NumPy、Pillow 和 nvidia-smi。保留每次命令、日志、采样及模型。加 `--report-only` 可从已有的完整输出重新生成 CSV。

```sh
python3 scripts/benchmark_lf.py /home/thetu/data/3dgs/360_v2 build-lf-repeat \
  --train build-cuda-rel/zsplat_train \
  --lf /home/thetu/git/LichtFeld-Studio/build/LichtFeld-Studio
```

| 项目 | 工作树 HEAD | 可执行文件 SHA-256 |
| --- | --- | --- |
| zsplat | `1480471688e4d2609ed69e739db795c770cc8301` | `52f442513f36979fc82333c1d1db51cb2754ee4ab2d34e4ccc4d7dc4f1eb24f1` |
| LichtFeld Studio | `405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2` | `80dcda0f298e38db4413fe92f70b3ed3481953513d29d887e531005960448d94` |

ztensor 子模块为 `e321e1f071edd78ab5157db7b268c8113c9f53e3`。本次构建了 zsplat_train，LichtFeld 使用已有二进制，未重新编译核对源码对应关系。
