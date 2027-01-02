# 训练与模型查看器方案

新增可选的 `zsplat_viewer`。Qt 6 Widgets 负责主窗口、视口容器、按钮和训练
面板。中央原生 3D 视口由 zsplat 管理 Vulkan 设备、队列、交换链、相机和帧
提交。高斯投影、排序、合成和显示都在 GPU 上完成。

三维实现参考 LichtFeld-Studio 的 Vulkan 视口、VkSplat 和 CUDA/Vulkan 交接
机制。视口、投影、分桶和合成着色器在 zsplat 中实现。基数排序着色器改编自
VkSplat 附带的 [MIT 实现](../src/viewer/shaders/radix/LICENSE)，遵循仓库的
[MIT 许可证](../LICENSE)。
建议提供默认关闭的 `ZSPLAT_BUILD_VIEWER` 构建选项，启用后才查找 Qt 和
Vulkan。静态浏览使用 Vulkan。实时训练接入还需要 zsplat 的 CUDA 后端。

## 视口与渲染

- 使用同一视口浏览训练中的模型、训练刚结束的模型和从磁盘打开的 Graphdeco
  `model.ply`。支持轨道旋转、平移、缩放和模型居中。提供 COLMAP 数据时，
  显示相机视锥并支持跳转到数据集相机。相机操作和窗口尺寸变化可以独立触发重绘。
- Vulkan 计算管线按当前视口相机完成投影、裁剪、分桶、深度排序和透明合成。
  最后的图形阶段呈现高斯结果并绘制坐标轴和相机视锥。
- 沿用 [GaussianCloud](../include/zsplat/GaussianCloud.h) 的原始参数布局和
  [Camera](../include/zsplat/Camera.h) 的 COLMAP 坐标约定。
  按有效渲染尺寸缩放数据集相机的 `fx/fy/cx/cy`，保持原始主点。使用同一模型、
  相机和背景与 [CUDA 前向](RASTER.md) 做容差对比，覆盖偏心主点、球谐颜色、
  等深排序和透明合成。

### 投影与标准视图

在右侧“渲染 → 相机”选择相机模型，直接编辑当前模型的参数。修改后按回车或
移开焦点即可更新预览。侧栏、“投影”菜单和 `camera.set_projection` 共用视口相机。投影只影响预览和截图，
训练仍使用数据集的针孔相机。`viewer.get_state.camera` 返回 `model`、
`intrinsics` 和位姿。像素原点在左上角，像素中心从 (0.5, 0.5) 开始。
`camera.jump_to` 恢复 COLMAP 针孔相机，`camera.set_fov` 切回自由透视相机。

| model | 参数及深度 |
| --- | --- |
| `pinhole` | 透视投影，`fx/fy` 为像素焦距，深度为相机空间 Z |
| `orthographic` | 正交投影，`sx/sy` 为每世界单位像素数，深度为相机空间 Z |
| `fisheye` | 等距鱼眼，默认短边 180°，支持四项径向畸变，深度为射线距离 |
| `equirectangular` | 经度 360°、纬度 180° 覆盖整个视口，深度为射线距离 |
| `opencv` | 透视加三项径向及两项切向畸变，深度为相机空间 Z |
| `thin_prism_fisheye` | 等距鱼眼叠加径向、切向和薄棱镜畸变，深度为射线距离 |

正交模式可传 `vertical_extent` 指定画面高度覆盖的世界单位数。省略时按旋转
中心处的比例切换。滚轮和 `camera.zoom` 同比改变可见高度。小键盘 5 切换透视和正交。
`camera.set_standard_view` 的 `view` 支持 `front/back`、`right/left`、
`top/bottom`、`isometric`。小键盘 1、3、7 对应前、右、顶视图，加 Ctrl 反向。
前视朝 +Z，右视朝 −X，顶视朝 +Y。更改视图后先等待 `viewport.capture`，
再调用 `viewport.pick` 获取该帧的中值深度和世界坐标。

透视、鱼眼、OpenCV 和薄棱镜鱼眼都可在侧栏修改焦距 `fx/fy` 和主点 `cx/cy`。
修改透视相机的垂直视场角会重置焦距和主点，切换标准视图保留自定义标定。
正交模式显示垂直范围，全景覆盖整个球面，没有可调焦距。近远裁剪适用于所有模型。
对于支持焦距的模型，也可从“投影 → 镜头标定…”修改镜头。
默认 OpenCV 使用焦距 0.8 倍长边和径向系数 `[-0.1, 0.02, 0, 0]`，薄棱镜
鱼眼使用 `[0.002, -0.002]` 的棱镜系数。这些预览参数只用于演示。
在顶部菜单重新选择当前非线性镜头可恢复默认值。全景在 2:1 视口下两个方向角分辨率相同。

通过 `camera.set_projection` 传入 `lens=[fx,fy,cx,cy]` 可替换默认标定，
单位是当前视口像素。以 `camera.intrinsics.width/height` 为准，窗口和渲染尺寸
变化时按两轴分别缩放。焦距范围为 [1e-9, 1e12]，其他参数绝对值不超过 1e12。
针孔模型只接受 `lens`，不接受畸变系数。其他标定模型有 `lens` 时未指定的畸变系数均取零。可选 `radial=[k1,k2,k3,k4]`（OpenCV
要求 k4 为零），OpenCV 和薄棱镜鱼眼另接受 `tangential=[p1,p2]`，
薄棱镜鱼眼还接受 `prism=[sx1,sy1]`。请使用在有效视场内可逆的标定。
画面中心须能反投影到相机前方。以下为 1280×720 视口的调用参数。

```json
{
  "model": "thin_prism_fisheye",
  "lens": [300, 300, 640, 360],
  "radial": [0.01, 0, 0, 0],
  "tangential": [0.001, 0],
  "prism": [0.002, -0.002]
}
```

`camera.depth_metric` 返回 `camera_z` 或 `ray_distance`，用于解释深度、裁剪和拾取。
非线性模型采用局部 Jacobian 近似投影协方差。OpenCV 沿用针孔模型的范围限制，
RGB 和 Alpha 以主点为中心，深度和法线以画幅中心为准，向两侧各延伸对应尺寸的
65%。超出后使用该范围边界的射线计算协方差，保留高斯中心的实际投影位置。
若边界像素无法反投影，着色器在镜头平面上从光轴到原始射线之间二分查找有效采样点。
若主点在画外且未找到范围内的有效点，则采用光轴处的导数。这些回退仅用于估算
协方差，既保留可见高斯，也限制近裁剪面附近画外高斯的放大率。
拾取与法线仍要求实际像素有有效逆解。零畸变时沿用针孔投影。
全景分桶跨左右边界时
每个高斯对同一像素只合成一次，极点附近限制经度放大率。大高斯、极区和强畸变
边缘可能出现近似误差。无有效逆解的像素无法拾取。C++ `Camera::project` 和
`unproject` 的非线性张量路径限 CPU，Vulkan 视口在 GPU 上投影高斯。

## 训练与模型交接

训练线程拥有 [Trainer](../include/zsplat/Training.h)，在一次训练迭代完整提交后
读取 `active_cloud()`。这些张量共享训练存储，因此首版由训练流按发布频率把
参数复制到视口拥有的 Vulkan 共享缓冲区。每个已发布版本携带迭代数、高斯数量和
有效球谐阶数。视口可用最近一版完整模型连续渲染，训练面板分别显示训练迭代和
当前画面对应的模型迭代。

用设备 UUID 匹配 CUDA 与 Vulkan。Vulkan 分配可导出内存和外部时间线信号量，
CUDA 导入后用设备内复制写入空闲缓冲区。生产完成信号使该版本可供 Vulkan 使用。
视口切换到新版本后，旧版本由 Vulkan 在最后一次 GPU 读取完成时归还。发布端只
复用已经归还的缓冲区。所有缓冲区都在用时可跳过中间版本。增密需要扩容时先准备
新缓冲区，再等旧缓冲区的在途访问完成后回收。

训练正常结束时保证最后一次模型交接，保留当前视角并继续浏览。复用
[`zsplat_train`](../examples/train.cpp) 的数据加载、取样、训练与保存流程，
产出 `model.ply` 和用于续训的 `training.ckpt`，保存成功后再在界面标记产物
可用。训练窗口使用训练当时的有效球谐阶数，PLY 保存完整系数，重新打开完整 PLY
时画面可能因球谐阶数不同而有差异。

## 原生 AI Agent 操作

查看器内嵌 MCP 服务，让 Agent 操作用户正在看的 Qt 窗口和 Vulkan 视口。
后续新增或实质修改的用户操作原则上都必须同步提供原生 Agent 入口。覆盖场景与
文件操作、相机和视口、训练与续训、保存与导出，以及后续新增的编辑工具、面板和
对话框。轨道旋转、平移和缩放提供语义化的相机命令。已有用户操作按工作流逐步补齐。
确实需要人工参与或由系统接管的步骤按 [仓库开发约定](../AGENTS.md#原生-ai-agent-支持)
记录例外，并向 Agent 返回可识别的等待状态。

### 接入方式

- GUI 和 MCP 共用命令入口及参数校验。文件选择框负责收集路径，MCP 工具通过
  参数传入路径。工具和场景对象使用稳定 ID，数据集相机使用 COLMAP 图像 ID。
  工具描述公开参数、结果和可用条件，操作结果提供结构化状态和失败原因。
- 请求通过 `QMetaObject::invokeMethod` 排队到 Qt 主线程，再调用现有窗口和
  视口命令。训练继续由训练线程执行。长任务返回任务 ID，支持查询进度、结果和
  取消状态。训练状态分别报告已完成的训练迭代、已呈现的模型迭代，以及保存成功的
  产物路径。
- 用 `--mcp-port` 显式启动内嵌 Streamable HTTP MCP 服务。客户端连接
  `http://127.0.0.1:<port>/mcp`。工具调用返回 JSON 响应，使用无会话 ID 的
  HTTP/1.1 连接。监听器仅绑定 IPv4 回环地址，并拒绝携带浏览器 `Origin` 的请求。
- `viewport.capture` 从 Vulkan 呈现路径抓取带坐标轴和相机视锥的视口 PNG。
  客户端须等目标操作返回后请求捕获。查看器请求重绘，从下一次成功提交呈现的
  交换链图像读取像素，等待 GPU 复制完成后返回。响应包含 PNG、帧 ID、像素尺寸、
  COLMAP 相机 ID 和模型迭代。并发操作会影响下一帧的内容。每次只处理一个捕获，
  需要可见的视口和支持传输读回的 Vulkan 表面。
- 原生文件选择器和模态对话框由用户或系统处理。对话框打开时，`viewer.get_state`
  返回 `waiting_for_user: true`，修改场景、相机和训练的命令也会返回
  `waiting_for_user`。用户关闭对话框后，Agent 可重新查询状态和执行命令。
  窗口关闭时取消待处理的帧捕获，停止训练线程并关闭监听器。

### 首批工具与验收

| 能力 | 工具 |
| --- | --- |
| 场景 | `scene.open_ply`、`scene.open_colmap` |
| 相机与视口 | `camera.list`、`camera.jump_to`、`camera.set_projection`、`camera.set_standard_view`、`camera.frame_model`、`camera.set_pivot`、`camera.orbit`、`camera.pan`、`camera.zoom`、`viewer.get_state`、`viewport.pick`、`viewport.set_guides`、`viewport.capture` |
| 训练与续训 | `training.start`、`training.stop`、`training.get_status`、`training.get_loss_history`、`training.open_output` |
| 训练面板 | `training.link_dataset`、`training.set_parameters`、`viewer.set_training_panel`、`viewer.get_state` |

CUDA 训练构建中，`viewer.set_training_panel` 的 `visible` 控制面板显隐。
指定 `section` 后只改变分组展开状态，支持 `training`、`dataset`、`schedule`、
`density`、`rates`、`initialization`、
`loss`、`rendering`、`advanced`。从 `viewer.get_state.training_panel` 读取结果。
`training.get_loss_history` 返回最近任务 ID 和曲线使用的 `[迭代, loss]` 采样点。
按界面刷新采样，最多保留 1024 点，达到上限时对已有点隔点抽样。
`training.open_output` 只接受已完成任务的 ID（默认最近任务），由桌面打开
保存目录。返回值表示系统接受了打开请求，产物路径以任务状态为准。

### 界面语言

在菜单栏的 **Language / 语言** 菜单选择跟随系统、简体中文或 English。切换立即生效，
保存在本机 Qt 设置中，不重新加载场景或重启训练。默认跟随系统，中文系统显示简体中文，
其他系统显示英文。原生文件对话框的系统按钮取决于桌面语言，底层库诊断保留原文。

Agent 调用 `viewer.set_language`，参数 `language` 取 `system`、`zh_CN` 或 `en`。
命令结果和 `viewer.get_state` 用 `language` 返回偏好，`effective_language` 返回实际
生效的 `zh_CN` 或 `en`。MCP 的命令和参数标识、预设名称等数据值始终保持不变。

新增界面文案时，在 [zh_CN.ts](../src/viewer/translations/zh_CN.ts) 的 `Viewer`
上下文维护简体中文翻译。使用 `ui_text` 翻译即时文本，常驻控件用 `bind_ui` 或
`ui_label`、`ui_caption`、`ui_item`、`ui_tip` 绑定到语言变更信号。构建时若有
Qt Linguist 的 `lrelease` 则生成并嵌入 QM，否则嵌入同一份 TS。两条路径均使用
单一上下文，不使用复数或消歧义形式。

### 双击设置旋转中心

在视口中左键双击模型，选中的三维点成为新的旋转中心，视图保持朝向和观察距离，
约 250 毫秒内平滑居中。非专注模式下，旋转中心标记会在约一秒内淡出。
旋转、平移或缩放可以中断过渡。双击背景
保持原视角，按 `F` 或调用 `camera.frame_model` 恢复整个模型居中。

- `viewport.pick` 和 `camera.set_pivot` 接收视口归一化坐标 `x`、`y`，
  从左上角向右、向下递增，取值为 `[0, 1)`。截图像素 `(i, j)` 对应
  `x = (i + 0.5) / width`、`y = (j + 0.5) / height`，不需要再乘显示缩放比例。
  更改模型、相机或渲染参数后，先等待 `viewport.capture` 成功再拾取。
- `viewport.pick` 返回 `frame_id` 和 `hit`。命中时还返回当前相机度量下的 `depth`
  和世界坐标 `position`（三个数的数组）。训练期间可能已经呈现新模型，若需要与
  截图严格对应，请比较拾取和截图的 `frame_id`。所有显示模式均取累计不透明度首次达到
  0.5 的深度，忽略辅助线。没有可用帧或像素未达到该阈值时，`hit` 为假。
  在前后物体交界处或半透明区域，不同模式的合成顺序和阈值可能使拾取结果略有差异。
- `camera.set_pivot` 可以直接传 `position`，此时省略 `x`、`y`。默认平滑居中，
  `animate=false` 可立即完成。命令返回查看器状态和是否接受目标的 `applied`，
  屏幕坐标未命中时为假。读取 `viewer.get_state` 的 `camera.pivot` 获取当前中心，
  `camera.centering` 为假时表示没有进行中的居中过渡。视口不可见时，指定世界坐标
  会立即完成居中。

### 工作区和性能

- `viewer.get_state.workspace` 包含欢迎页状态、最近路径、左键工具、方向指示器、
  专注模式以及侧栏宽度和场景区高度。`scene.open_path` 和拖放、最近路径按钮
  共用加载逻辑。传入 PLY、COLMAP 稀疏目录或数据集根目录即可退出欢迎页。
  仅进入空视口可调用 `viewer.set_workspace` 并传入 `show_viewport=true`。
- `viewer.set_workspace` 的 `tool` 取 `orbit`、`pan` 或 `zoom`。
  `compass` 控制指示器，`focus` 切换专注模式，`reset_layout=true` 重置布局。
  `panel_width` 和 `scene_height` 为逻辑像素，实际值受窗口大小和控件最小尺寸限制。
  直接操作相机仍使用 `camera.orbit`、`camera.pan`、`camera.zoom` 和
  `camera.frame_model`。浮动控件与指示器会出现在 `viewport.capture` 的呈现帧中。
  如需纯模型画面，开启专注模式并通过 `viewport.set_guides` 隐藏辅助线。
- `viewer.get_state.performance` 返回 `fps` 和底栏 **VRAM** 对应的
  `vram_used_bytes`、`vram_total_bytes`。每秒刷新一次，按当前视口 GPU 的 UUID
  查询 NVML，显示整张卡的已用显存与总显存，包含 CUDA 训练、渲染和其他进程。
  Linux 构建时需要提供支持 `nvmlMemory_v2` 的 `nvml.h`，运行时动态加载
  `libnvidia-ml.so.1`。无法取得读数时两项均为 `null`，底栏显示 **VRAM unavailable**。
  原有 `device_local_bytes`、`budget_bytes` 仍表示 Vulkan 的进程用量估算与动态预算。
  训练任务状态还包含
  `steps_per_second` 和 `eta_seconds`，没有运行中的有效速度时 ETA 为空。

### 场景树与预览设置

- `viewer.set_inspector` 设置 `page`（`rendering`、`training`、`hidden`）、
  相机搜索词 `filter` 和相机分组展开状态 `expanded`。空字符串清除搜索。
  `camera.list` 可传入同样的 `filter` 查询相机，不传时返回全部相机。
- `viewport.set_rendering` 只更新传入字段。支持 `model_visible`、`axes`、
  `frustums`、`grid`、`background`（`#RRGGBB`）、`sh_degree`（-1 使用当前
  模型，0 到 3 限制上限）、`render_scale`（0.25 到 1）、`near_plane` 和
  `far_plane`（0 表示无限远）。`viewport.set_guides` 关闭时隐藏全部辅助线，
  开启时显示坐标轴和视锥。Mip 沿用 `viewport.set_mip_variance`。
- 工具栏、渲染侧栏和 `viewport.set_rendering` 共用 `mode`。在视口按
  `1` 切换到彩色（`rgb`，默认），`2` 切换到深度（`depth`），`3` 切换到法线
  （`normal`），`4` 切换到累计不透明度（`alpha`，黑色为透明，白色为不透明）。
  显示模式不改变训练。深度和法线模式按相机到高斯中心的距离排序（正交按 Z 排序），单个高斯
  的透明合成权重采用 0.5/255 的不透明度截断值和 0.999 的不透明度上限。
  RGB 和 Alpha 按当前相机的深度度量排序，截断值为 1/255，上限为 0.99。
- 法线模式固定使用按合成贡献加权平均的深度，将上下左右四个邻点反投影到相机空间，
  通过两条切向量的叉积求法线并使其朝向相机。以右、上、朝向相机为正轴，将法线分量
  从 [-1, 1] 映射到 RGB 的 [0, 1]。正对相机的平面呈蓝紫色。中心或任一邻点
  无效、累计不透明度低于 0.02，或邻点与中心深度相差超过 5% 时，显示背景色。
- 深度采用当前投影的 `depth_metric`。`depth_statistic` 可选 `median`（默认，累计不透明度
  首次达到 0.5 时的深度）或 `expected`（按合成贡献加权平均）。此选项不改变
  法线重建和拾取所用的深度。`depth_colormap` 可选 `palette`（默认，LichtFeld
  色带，近暖远冷）、`gray`（近白远黑）或 `turbo`。显示采用线性和对数混合映射，
  透明区域按覆盖率与背景混合。
- 每次加载 PLY 或训练场景时，按各坐标轴两端各去掉 1% 后的包围盒估算场景半径，
  将 `depth_min` 设为 1，`depth_max` 设为半径并限制在 [1.0001, 10000] 内。
  无有效半径时使用 0.1 和 100。可手动设置范围（0 ≤ 最小值 < 最大值 ≤ 10⁷），
  或开启 `depth_auto`（默认关闭），逐帧按有效像素的最小和最大深度调整映射。
  范围外的值映射到色带端点，裁剪面保持不变。切换模式保留深度设置。
- `camera.set_fov` 的 `degrees` 设置垂直视场角（1 到 179 度），退出数据集相机。
  `viewer.get_state` 返回 `inspector`、`rendering`、`model_count`、
  `model_sh_degree` 和 `mip_variance`。原生颜色选择器由用户操作，打开时
  `waiting_for_user` 为真。Agent 可直接传入背景颜色，无需打开选择器。

使用 MCP 客户端连接运行中的查看器，发现工具，在同一窗口打开 PLY、加载 COLMAP、
跳转相机并抓取新帧，核对相机 ID、画面和帧标识。通过 MCP 启动训练后，在 GUI 中
拖动相机并从 Agent 侧读取进度，验证两端共用视角和状态。训练结束后核对最终模型
迭代及保存产物，并验证取消、无效参数和窗口关闭时的结果。
后续用稳定 ID 注册菜单动作、面板和模态操作，新功能按同样的方式验收。

训练工具仅在含 CUDA 窗口内训练功能的构建中注册。传入 `checkpoint_path` 可续训，
`steps` 为新增迭代数。用 `task_id` 查询或停止训练。省略 ID 时使用最新任务。
已结束任务在当前窗口生命周期内可按 ID 查询。只有两个文件都保存成功后才返回
`artifacts`，最终帧已提交呈现后才返回 `complete`。静态 PLY 的画面迭代为
`null`，自由相机的 COLMAP 相机 ID 为 `null`。

客户端配置和验收脚本见 [README](../README.md#从-mcp-客户端操作查看器)。

HTTP 传输和工具发现遵循 [MCP 传输规范](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports)
和 [MCP 工具规范](https://modelcontextprotocol.io/specification/2025-11-25/server/tools)。

参考 LichtFeld-Studio 的 [内嵌 MCP 服务与客户端连接](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/docs/docs/development/mcp/connecting-clients.md)、
[GUI 操作注册](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/app/mcp_ui_registry_tools.cpp)
和 [查看器线程调度](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/app/include/app/mcp_app_utils.hpp)。

### 与 LichtFeld-Studio 对照深度和法线

对照版本为 `405ef3e4b` 的 [VkSplat 视口合成](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/visualizer/rendering/resources/viewport/vksplat_compose.comp)。
以下步骤适用于透视相机、Studio 配置、3DGS 透明合成和不透明背景。

1. 加载同一份 PLY，确保两边模型的世界变换一致。关闭辅助线、界面叠层、Mip 和
   LOD。使用黑色背景。选定 COLMAP 相机后，在 zsplat 中用 `camera.set_fov`
   设置共同的垂直视场角，使像素为正方形、主点居中。
2. 从 `viewer.get_state.camera` 读取世界到相机的旋转矩阵 R（由
   `rotation_wxyz` 转换）和平移 t。LichtFeld 的 `set_camera` 使用眼点
   −Rᵀt、前向 Rᵀ(0,0,1) 和上向 Rᵀ(0,−1,0)，目标点取眼点加前向的正倍数。
3. 使用相同的输出宽高和深度范围，关闭逐帧自动范围。LichtFeld 导出时会根据
   **输出高度与实时渲染高度的比例** 调整高斯投影。调节 `render_scale`，直到
   `capture_viewport().image.shape[0]` 等于输出高度，再调用
   `export_viewport_image`。zsplat 用 `render_scale=1` 和 `viewport.capture`。
4. 分别核对法线、中值深度色带和近白远黑灰度图。直接比较原尺寸 PNG 的 RGB
   通道，统计每通道平均绝对误差及三个通道均相同的像素占比。深度阈值附近的
   浮点差异可能使个别像素在前景和背景间切换。

## 实现与验收

| 阶段 | 交付和验收 |
| --- | --- |
| 1. 静态 3D 浏览 | Qt 窗口内打开 PLY，完成 Vulkan 高斯渲染、自由浏览、窗口缩放和 COLMAP 相机跳转。用固定相机对照 CUDA 渲染结果。 |
| 2. CUDA/Vulkan 模型交接 | 在目标 NVIDIA GPU 上用最小示例验证同设备匹配、双向同步、繁忙时跳过更新、缓冲区扩容和关闭时的资源回收。 |
| 3. 实时训练与结果浏览 | 从训练迭代边界发布模型和指标，验证拖动相机和增密时持续显示，训练结束后保留视角并显示最终模型，重启后可打开导出的 PLY。 |
| 4. 原生 AI Agent 操作 | 在同一窗口通过 MCP 完成模型加载、相机操作、帧捕获和训练控制，验证 GUI 与 Agent 共用命令和状态。 |

静态查看器的构建与操作见 [README](../README.md#静态模型查看器)。
第一阶段使用 16×16 tile。投影工作组按透明度确定椭圆覆盖范围，沿 tile 条带
裁剪后批量分配实例。支持 32 线程子组的设备使用 GPU 基数排序处理较大的列表，
其余情况使用块内双调排序和块间归并。两条路径均按 tile、深度和高斯输入索引排序。
合成内核使用 4×4 像素子块遮罩，从近到远混合，整个 tile 达到透过率阈值时停止。
图形管线直接读取合成结果并叠加坐标轴和相机视锥。每次重绘只回读一个实例计数
用于确定排序规模。模型和像素保留在 Vulkan 缓冲区中，容量受设备约束。

相机移动和窗口尺寸变化触发的重绘均从完整模型开始，按当前视角裁剪不可见高斯。

`zsplat_viewer_check` 使用偏心主点、球谐颜色和同深度高斯做固定像素检查。
`--cuda` 将 Vulkan 合成后的 Float32 RGB 与 CUDA 前向比较，输出最大绝对误差
和 RMSE。该校验在图形显示和引导线叠加之前取样。

第二阶段的 `ModelExchange` 使用两个可按需扩容的槽位。每个槽位使用一份
Vulkan 专用内存分配和一个外部时间线信号量，通过 Linux 文件描述符导入 CUDA。
`try_publish` 在训练流上打包原始参数，支持 `active_cloud()` 返回的非连续
球谐视图。视口调用 `poll` 选择最近完成的版本并直接绑定共享缓冲区。Vulkan
通过显式队列族所有权转移和时间线信号量取得与归还槽位。关闭时先停止发布，
再等待两端在途访问结束并回收资源。

[`zsplat_viewer_interop_check`](../src/viewer/InteropCheck.cpp) 验证 UUID
匹配、繁忙时跳过、扩容、归还后复用、发布后修改训练数据以及关闭时等待待处理版本，
并将共享模型的渲染结果与静态上传路径对照。构建和运行命令见
[README](../README.md#cudavulkan-模型交接)。

第三阶段的 Qt 训练面板与 `zsplat_train colmap` 共用数据加载、取样、训练与保存
流程。训练线程只在迭代提交后发布模型，Qt 线程分别读取训练进度和最近呈现的
模型迭代。结束时，训练线程反复尝试发布最终版本，交接成功后写入 PLY 和
断点。面板在两个文件都保存成功后提供路径。窗口内训练使用当前有效球谐阶数，
重新打开 PLY 时使用文件中的完整系数。窗口操作见 [README](../README.md#窗口内训练)。

RTX 5060 Ti 上使用 `bonsai/images_8` 和默认配置各训练 600 步。窗口以
每 10 步一次的频率尝试发布，运行中执行 58 次相机旋转。以下是各一次运行的
结果。发布延迟计算至 Vulkan 提交呈现请求，显存使用 `nvidia-smi` 按进程采样。

| 运行方式 | 训练步速 | 视口帧率 | 平均发布延迟 | 采样峰值显存 |
| --- | ---: | ---: | ---: | ---: |
| 命令行 | 93.5 步/秒 | — | — | 712 MiB |
| X11 窗口预览 | 76.9 步/秒 | 15.7 帧/秒 | 30.1 ms | 898 MiB |

当前实现保留设备内复制交接。

## 参考实现

参考 LichtFeld-Studio 提交 `405ef3e4b` 的
[Vulkan 视口设计](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/docs/development/vulkan-viewer-migration.md)、
[VkSplat 渲染器](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/visualizer/rendering/vksplat_viewport_renderer.cpp)、
[tile 着色器](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/rendering/rasterizer/vulkan/shader/src/slang/tile_shader.slang)、
[合成着色器](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/rendering/rasterizer/vulkan/shader/src/slang/alphablend_shader.slang)、
[基数排序着色器](https://github.com/MrNeRF/LichtFeld-Studio/tree/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/rendering/rasterizer/vulkan/shader/src/radix_sort)、
[模型输入布局](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/visualizer/rendering/vksplat_input_packer.hpp)
和
[训练端读写同步](https://github.com/MrNeRF/LichtFeld-Studio/blob/405ef3e4b5b7084004271dc56c6e0b93c3b7fdd2/src/training/trainer.cpp#L3691)。

## Mip 抗混叠

打开 PLY 后，工具栏的 **Mip…** 和 `viewport.set_mip_variance` 共用同一设置。
传入 `{"mip_variance": 0.1}` 设置像素方差，0 恢复原版。
`viewer.get_state` 返回当前值。每次打开 PLY 时重置为 0，训练进行中禁止手动修改。

训练面板 **Advanced** 中的 **Higher SH** 默认选择 **Preset default**，对应 `training.start` 省略精度参数。
MRNF 预设自动开启紧凑和稀疏 SH，其他预设使用 FP32。手动选择 FP32 对应 `compact_sh=false`。
选择 FP16 + BF16 Adam 对应 `compact_sh=true`，稠密模式设 `sparse_sh=false`，稀疏模式设 `sparse_sh=true`。
选择 **FP16 + compact Adam** 对应 `compact_sh=true` 和 `compact_adam=true`，同样用 `sparse_sh` 指定是否稀疏。
[紧凑 Adam](training-p6/README.md)降低高阶 SH 与几何动量的精度。该项默认关闭。
开启稀疏模式或紧凑 Adam 均需要 `compact_sh`。续训时省略这三项，加载后通过
`training.get_status` 查询断点恢复的值。[压缩模式说明](compact-sh/README.md)列出了适用条件。

新训练可在训练面板中选择二维方差和三维平滑，或给 `training.start` 传入
`mip_variance` 和 `smooth_3d`，默认分别为 0 和 false。续训从断点读取两项设置。
场景加载完成后，`training.get_status` 返回训练实际使用的值，预览自动跟随。

## StopThePop 分箱

新训练默认开启 **StopThePop binning**。可在训练面板取消勾选，或向
`training.start` 传入 `"stop_the_pop_binning": false`。加载完成后通过
`training.get_status` 查询同名字段。续训从断点恢复，不能覆盖。
该选项只影响 CUDA 训练的分箱工作，Vulkan 预览保留原有路径。

## 恢复 Dataset

打开 COLMAP 根目录或其 `sparse/0` 时会填写 **Scene**，优先选择 **Images**
下的 `images` 目录。仅有一个 `images_*` 候选时也可自动填写。请核对实际训练分辨率。
通过查看器训练成功后，查看器在本机按输出目录记住数据集路径。
重新打开该目录或其中的 `model.ply` 时会填回路径，并选中同目录下已有的 `training.ckpt`。

旧模型没有记录图片目录时，打开 `model.ply`，在 **Dataset** 中指定 **Scene** 和
**Images**，确认 **Output** 对应这个模型，点击 **Link dataset**。该关联保存在本机，
移动输出目录或换电脑后需要重新关联。Agent 使用 `training.link_dataset`，
传入 `scene_path`、`images_path`、`output_path`。用 `viewer.get_state` 的
`training_panel.dataset` 查看四个路径。要从续训切换回新训练，清空 **Checkpoint**，
或单独调用 `training.set_parameters` 并传入 `{"checkpoint_path":""}`。

## 训练预设与调度

**Training seed** 和 **Benchmark** 分别对应 `training.start` 的 `seed`（0 至 2147483647）和 `benchmark`（默认 false）。多视角评测要求新建非 legacy 预设。用任务 ID 调用 `training.get_status` 查看 `seed`、`benchmark`、`held_out` 和训练进度，可用 `training.stop` 取消。完成后 `artifacts` 另含 `split`、`views`、`curve`、`refine` 四个路径。[评测断点](2g/README.md) 用 V14 前缀保存按文件名排序的图像 ID。续训自动恢复划分和种子，拒绝 ID 序列变化。续训不重启多视角评测和行追踪，正式比较使用连续完整训练。

训练面板的 **Preset** 对应 `training.start` 的 `preset`，可选
`legacy`（默认）、`vanilla`、`mrnf`、`mcmc`、`igs+`。后四项支持 **Plan steps**
（`total_steps`，默认 30000）。**Run steps**（`steps`）控制本次执行量。
新训练默认跟随计划步数，legacy 默认 30000。可手动缩短本次训练，点击 ↶ 恢复跟随。
续训默认追加 1000 步，剩余计划不足时请手动缩短。查看器命令行和 MCP 使用相同默认值。
例如新任务传入 `{"preset":"mrnf","total_steps":30000,"steps":7000}` 和场景、图像及输出路径。
续训传 `checkpoint_path` 并设置 `steps`，省略预设、总步数和增密参数。

加载后 `training.get_status` 返回 `preset`、`total_steps`（0 表示不限）、
`grow_until`、`refine_until`、`active_sh_degree`。完成更新后 `learning_rates`
报告最近一步各参数组的实际学习率。`target_iteration` 仍表示本次任务的目标迭代。

### 训练参数

**Training settings → Max Gaussians**（`max_gaussians`）限制增密时的总数。
MRNF 默认 5,000,000，IGS+ 默认 4,000,000，其他预设默认 1,000,000。
已有点数超过上限时不会强制裁剪。实际追加量还受显存预算和策略限制。
切换预设或调整计划步数、数量上限时，未手动修改的值会重新计算。
手动设置的步数为绝对值，点击对应行的 ↶ 可恢复自动计算。

| 面板分组 | Agent 参数 |
| --- | --- |
| Refinement schedule | `sh_interval`、`densify_from`、`grow_until`、`densify_until`、`densify_interval`、`opacity_reset_interval` |
| Densification & pruning | `grow_fraction`、`densify_grad_threshold`、`clone_scale_fraction`、`min_opacity`、`reset_opacity`、`max_screen_radius` |
| Learning rates | `means_lr`、`means_lr_end`、`log_scales_lr`、`log_scales_lr_end`、`rotations_lr`、`opacity_lr`、`sh_dc_lr`、`sh_rest_lr`、`late_factor` |
| Initialization | `init_scale`、`init_opacity` |
| Loss & regularization | `dssim_weight` |

调度参数取非负整数。`sh_interval` 为 0 时直接启用全部 SH 阶数。
`densify_interval` 和 `opacity_reset_interval` 为 0 时分别关闭增密调整和不透明度重置。
`grow_fraction` 取 (0, 1]，用于 MRNF 和 MCMC 增长。裁剪阈值 `min_opacity`
须小于 `reset_opacity`。位置学习率 `means_lr` 和 `means_lr_end` 按场景尺度归一化，
训练时乘以场景尺度。新 MRNF 任务取稀疏点云各轴第 10 到第 90 百分位跨度的中位数。
共线时取最大跨度，退化或少于三个点时回退到相机范围。其他预设仍按相机范围计算。
MRNF 的 `init_scale` 默认为 0.1，此时初始尺度由两近邻距离决定。
legacy 不支持初始化参数、`grow_until`、`grow_fraction`、
终值学习率和 `late_factor`。

空闲时可用 `training.set_parameters` 修改新训练面板，例如
`{"preset":"mrnf","max_gaussians":58000,"dssim_weight":0.3}`。
用 `{"reset":"max_gaussians"}` 恢复单项，或用 `{"reset":"all"}` 清除数值覆盖。
通过 `viewer.get_state` 的 `training_panel.parameters` 查看面板值。
直接调用 `training.start` 时须将所需覆盖项作为顶层参数传入，该命令独立于面板暂存值。
加载后用 `training.get_status` 的 `parameters` 和顶层 `max_gaussians` 核对实际配置。
续训从检查点恢复这些参数，不能覆盖。

### 曝光与损失

在 **Loss & regularization → Exposure** 选择 Off、Simple、PPISP 或 Exposure Correction。
Simple 的 **Simple weight** 对应 `losses` 中的 `exposure`，默认 0.001。
PPISP 按照片学习曝光和色彩，按相机学习暗角和响应曲线。Exposure Correction
关闭响应曲线拟合，在 **Grid start** 指定的步数加入每张图的局部校正网格。
该步数为绝对迭代号，默认 1000。

Agent 在 `training.set_parameters` 或 `training.start` 中使用 `exposure_mode`，
可选 `off`、`simple`、`ppisp`、`exposure_correction`。例如
`{"exposure_mode":"exposure_correction","grid_start":1000}`。
只有最后一种接受 `grid_start`。显式模式覆盖损失串中的曝光开关。
旧配置省略模式时，正曝光权重选择 Simple，零权重选择 Off。续训自动恢复这些设置。
`training.get_status` 返回 `exposure_mode`、`grid_start` 和 `grid_active`。
新版 Exposure Correction 默认让最近两张训练照片的网格和 Adam 状态常驻显存。
在启动 Viewer 或 Agent 服务前设置 `ZSPLAT_GRID_CACHE=all` 可切换为全显存驻留。
续训允许更换[缓存策略](EXPOSURE.md#显存和检查点)。

训练面板显示最近一次评测的 PSNR 和 SSIM。**Corrected** 表示 Exposure Correction 的
邻帧校正结果，悬停可查看原始值、步数和留出图数量。**Raw** 表示其他模式的原始值。
Benchmark 每次对全部留出图取算术平均。普通训练和续训在启用 Exposure Correction 时，
结束后评测第一张留出图。恢复多视角划分时仍保留全部留出图，不把它们用于训练。

`training.get_status` 返回的 `evaluation` 与 `viewer.get_state` 的 `training.evaluation`
共用同一份数据。未评测时为 `null`，有结果时包含 `iteration`、`views`、`corrected`、
`psnr`、`ssim`、`raw_psnr` 和 `raw_ssim`。当 `corrected=false` 时两组值相同。

预览和导出的 PLY 不包含逐图校正，详细区别见[曝光实测](EXPOSURE.md#评测口径)。

新建训练时，**Loss weights** 与 `training.start` 的可选字符串 `losses`
共用[权重解析和预设](../README.md#曝光和可选损失)。例如
`{"preset":"mrnf","losses":"preset,depth=0,gradient=.03"}`。
新建 MRNF 任务且使用 MRNF 增密策略时，留空将按初始点云与训练相机范围自动选择
`log_radius`，最大 0.0001。输入 `log_radius=0` 关闭，或使用
`{"preset":"mrnf","losses":"log_radius=.00005"}` 固定权重。
显式设置 `scale`、`log_scale` 或使用 `preset` 实验组合也会关闭自动选择。
`log_radius` 按方差占比分配收缩梯度，`log_scale` 对每个轴等权，两者不能同时为正。
续训时输入框禁用，Agent 省略该参数。
悬停 **Loss** 查看最近一步的分项。调用 `training.get_status` 读取
`loss_weights`（解析后配置）、`scale_weight`（当前尺度权重）、
`image_id`、`exposure_gain`（前向增益）和 `loss_terms`。
有训练结果时，`loss_terms` 各项之和为 `loss`，包括校正后的 `photometric`；
`exposure` 在 Simple 中计对数增益先验，在新模式中计外观正则项和已激活的网格平滑项。预览保持单位增益。


## 致密化策略

新训练面板的 **Density policy** 和 **AbsGS** 分别对应 `training.start` 的
`density_policy`（`legacy`、`topk`、`weighted`、`error`、`edge`、`igs+`、`mcmc`、`mrnf`，默认跟随预设）与
`abs_gradient`（默认 false）。例如指定 `"density_policy": "topk", "abs_gradient": true`。
加载完成后用 `training.get_status` 查看同名字段和实际克隆、分裂、裁剪计数。
续训省略这些选项，沿用断点设置。见[命令行与评分规则](../README.md#致密化策略)。

**Refine budget (MiB)** 对应 `training.start` 的 `refine_mib`，整数范围 0 至 2147483647。
省略或设为 0 时按设备空闲显存估算。新建和续训都可传入，例如 `{"refine_mib":128}`。
该值仅影响本次任务的追加决策，见[预算说明](../README.md#refine-显存预算)。
在致密化计数上悬停可查看最近一轮的追加请求、实际数、限制原因和容量。
`training.get_status` 返回 `refine_mib` 和 `last_refine`。后者含 `requested_append`、`appended`、
`append_limit`、`capacity`、`allocations`、`row_bytes`、`temporary_bytes`、`available_bytes` 和
`refine_ms`。尚未调整时 `row_bytes` 为零。顶层 `appended` 仍为任务累计值。

**Max Gaussians** 对应 `max_gaussians`（默认跟随预设），**Position noise** 对应
`position_noise`（跟随预设，MCMC 默认开启，其他默认关闭）。前三种策略可选 AbsGS，后五种可选位置噪声。
例如向 `training.start` 额外传入 `{"density_policy":"mrnf","max_gaussians":58000}`。
当训练预设和策略均为 `mcmc` 时，**MCMC sampling** 对应 `mcmc_sampling`。
选 `error`（默认）按窗口误差峰值采样，选 `opacity` 按不透明度采样。
例如 `{"preset":"mcmc","mcmc_sampling":"opacity","position_noise":false}`
关闭每步协方差扰动。状态返回实际采样方式，未启用多副本时为 `legacy`。
多副本模式下 `relocated` 等于 `refilled`，仅 `appended` 增加点数。

在 **Training preset** 选择 `igs+` 并保留默认策略，或向 `training.start` 传
`{"preset":"igs+","total_steps":30000,"max_gaussians":4000000}`。
`training.get_status` 的 `igs_budget` 表示是否启用 2D。训练期间悬停在增密计数上，
可查看本任务最近一次调整的目标点数 `igs_target`（尚未调整时为 0）、是否处于重置恢复期
`igs_recovery`，以及本任务累计的边缘回退 `edge_fallback` 和均匀回退 `uniform_fallback` 数量。
`candidates` 只统计高误差预筛后的正分候选，`split` 包含回退选中的供体。

`training.get_status` 返回生效的配置、当前活跃数 `gaussians` 以及本任务累计的
`candidates`、`pruned`、`exchanged`、`refilled`、`appended`、`relocated`。
训练面板悬停在增密计数上可查看候选、交换、回填、追加和贡献淘汰量。
`retired` 是 `pruned` 中按贡献淘汰的数量。选择 **Preset** 为 `mrnf` 或传
`{"preset":"mrnf"}` 启用 2B，状态中的 `training_views` 表示用于历史衰减的训练视角数。
旧 MRNF 路径该值为 0。预设自带持续扰动，**Position noise** 单独控制分裂扰动。
