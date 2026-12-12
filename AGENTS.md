# zsplat 开发约定

zsplat 负责 3DGS 的场景数据、相机、渲染和训练逻辑。可复用的张量算子、设备后端
和内存管理放在上游 ztensor。新增功能从可以运行的最小示例开始。构建、测试和
依赖更新命令见 [README.md](README.md)。

## 目录与接口

- `include/zsplat/` 放公共头文件，`src/` 放实现，公共接口使用 `zsplat` 命名空间。
- `examples/` 展示调用者如何使用公共接口，`tests/` 按模块组织 GoogleTest 用例。
- `GaussianCloud.h` 定义高斯参数的形状、类型和坐标约定。改动契约时同步更新示例和测试。
- 使用 `zt::Tensor` 和上游公开头文件。张量视图可共享存储，接口应写清何时复制数据。
  在公共入口检查形状、dtype 和设备，避免为元数据检查把张量搬回 CPU。

## 原生 AI Agent 支持

- 后续新增或实质修改的用户操作，原则上都必须在同一改动中提供原生 AI Agent 入口。
  菜单、工具栏、快捷键和视口手势提供的业务能力也适用。例如轨道旋转应有可调用的
  相机操作。已有用户操作逐步补齐。
- GUI 和 Agent 共用命令入口、参数校验和应用状态。使用稳定的命令及对象 ID，
  提供可发现的参数定义、结构化结果以及状态查询。长任务返回任务 ID，并提供进度、
  结果和已有的取消能力。修改用户操作时验证 GUI 与 Agent 的结果一致。
- 仅限确实需要人工参与或由系统接管的步骤可以例外。文档应说明原因、人工步骤，
  以及 Agent 如何识别阻塞和确认完成。查看器接入方案见
  [原生 AI Agent 操作](docs/VIEWER.md#原生-ai-agent-操作)。

## 代码与验证

- 使用 C++17，关闭编译器扩展，优先用 Clang 构建。沿用 ztensor 的严格告警配置。
- 根目录的 `.clang-format` 复用上游配置（Google 风格、4 空格、80 列）。
  `.clang-tidy` 沿用上游检查项并覆盖 zsplat 头文件。更新依赖后检查两份配置是否需要同步。
- 类型使用 `PascalCase`，面向张量的函数和局部变量使用 `snake_case`。
  日志和前置条件检查使用上游的 `ZT_LOG_*`、`ZT_CHECK`。
- 提交前构建并运行 CTest，同时检查所修改的 C++ 文件。检查当前全部项目源码可用
  `find include src examples tests -type f \( -name '*.h' -o -name '*.cpp' \) -exec clang-format --dry-run -Werror {} +`。

## 上游与提交

- `third_party/ztensor` 是固定版本的 Git 子模块。修改它时先读其中的
  [AGENTS.md](third_party/ztensor/AGENTS.md)，在 ztensor 分支上提交并运行相关上游测试。
- 改动上游时用 zsplat 验证真实调用场景。记录依赖版本时，选取上游已可获取的提交，
  并在默认子模块构建下复测。
- 两个仓库均使用 Conventional Commits，形式为 `type(scope): description`，
  scope 可省略。例如 `feat(scene): add camera intrinsics`、
  `test(scene): cover empty gaussian clouds`、`build(deps): update ztensor`。
