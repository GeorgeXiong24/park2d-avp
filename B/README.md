# B：车辆、运动学、专家与样本

本目录实现计划书中 B 成员负责的模块 2、共享运动学和模块 3：

- `vehicle.py`：随机生成符合计划书范围的车辆。
- `kinematics.py`：唯一的车辆运动/功耗积分入口，以及功率曲线和九个功率档的能耗。
- `expert.py`：0.5 米栅格 Dijkstra、车位进位路径、纯追踪速度/转向控制、噪声示范和 M2 成功率评估。
- `samples.py`：行驶/选位批的构造、校验、打包及持久化。
- `common.py`：B 模块所需的共享数据类、常数、特征和操作词编解码。

所有源码、测试和生成的数据都留在 `B/` 内。**本仓库还没有 A 模块**，因此场地生成、起始状态、车身碰撞、到达判定和渲染不会被伪造；它们由 `SampleDependencies` 显式注入。该接口对应计划书中的 `build_lot`、`initial_state`、`collides`、`arrived` 和 `render`。`render(lot, target_bay)` 必须返回 RGB `uint8` 数组，形状为 `(3, 160, 256)`；`target_bay=None` 表示不高亮车位。

## 使用

从仓库根目录导入：

```python
from B import build_vehicle, step
from B.expert import ExpertDependencies, expert_drive
from B.samples import SampleDependencies, build_motion_samples, build_select_samples
```

样本生成器需传入由 A 模块提供的依赖。例如：

```python
deps = SampleDependencies(
    build_lot=build_lot,
    initial_state=initial_state,
    collides=collides,
    arrived=arrived,
    render=render,
)
motion = build_motion_samples(4000, deps=deps)
selection = build_select_samples(3000, deps=deps)
```

默认保存到 `B/data/`：行驶照片为 `motion_photo.npy`（读取时可用 `mmap_mode="r"`），行驶其余字段为 `motion.npz`，选位字段为 `select.npz`。可用 `output_dir` 指定 `B/` 内的其他数据目录，传入 `None` 可只返回批而不落盘。生成函数会在可配置的种子尝试上限内未能达到请求数时抛出 `RuntimeError`，不会静默返回不完整数据。

`workers=None` 默认使用进程池；传 `workers=1` 可在调试器或交互式环境中单进程运行。并行调用时，传入的 A 模块适配函数需为可 pickle 的模块顶层函数；从脚本启动时应将生成入口放在 `if __name__ == "__main__":` 保护块内。两个生成器都支持 `max_seed_attempts` 限制重试量。

M2 原型评估示例：

```python
from B.expert import ExpertDependencies, evaluate_expert, save_expert_report

report = evaluate_expert(
    100,
    build_lot=build_lot,
    build_vehicle=build_vehicle,
    deps=ExpertDependencies(initial_state, collides, arrived),
)
save_expert_report(report)
```

`report` 按小/中/大车型分别记录样本数、成功率、超时数和失败原因。GIF 人工检查使用 A 模块的动画接口；A 实现前不能生成有意义的场地 GIF 或实测 M2 报告。

## 测试

需要 NumPy；本实现的单元测试使用 Python 标准库：

```bash
python3 -m unittest discover -s B/tests -v
```
