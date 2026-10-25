# B 接口变量 / B Interface Variables

## 中文

### B 使用的全局常量

| 名称 | 简介 |
|---|---|
| `G` | 重力加速度，m/s² |
| `R_WHEEL` | 车轮半径，m |
| `SUB_DT`, `SUBSTEPS`, `DT_OP` | 积分步长、每操作积分次数、操作时长 |
| `MAX_OPS`, `SEQ_LEN` | 最大操作数、序列长度 |
| `MAX_BAYS` | 最大车位数 |
| `IMG_H`, `IMG_W`, `SCALE`, `MARGIN`, `PATCH` | 图像尺寸、像素比例、边距、图像 patch 边长 |
| `P_REF_PER_KG` | 功率档参考值，W/kg |
| `END`, `BOS`, `PAD`, `N_OUT` | 结束词、起始词、填充词、网络输出类别数 |
| `PHYS_DIM`, `STATE_DIM` | 车辆参数和车辆状态特征维度 |
| `STEER_DELTA`, `POWER_LEVEL` | 转向增量档位、功率档位 |

### 与 A 成员交接的变量

| 接口 | 输入变量（数据） | 返回变量（数据） |
|---|---|---|
| `build_lot()` | 无 | `lot`: `Lot` 场地及车位、障碍、入口信息 |
| `initial_state(lot, vehicle)` | `lot`: 场地；`vehicle`: 车辆参数 | `state`: 初始车辆状态 |
| `collides(lot, vehicle, state, bay_index)` | 场地、车辆、当前状态、目标车位下标 | `collided`: 是否碰撞 |
| `arrived(lot, vehicle, state, bay_index)` | 场地、车辆、当前状态、目标车位下标 | `arrived`: 是否到达 |
| `render(lot, target_bay)` | `lot`: 场地；`target_bay`: 目标车位下标或 `None` | `photo`: `uint8` RGB 图像，`(3,160,256)` |
| `animate(lot, vehicle, states, bay_index, path)` | 场地、车辆、状态序列、目标车位、输出路径 | GIF 动画文件 |

### 与 C 成员交接的变量

**B 提供给 C 的行驶数据 `motion.npz`：**

| 变量名 | 数据 |
|---|---|
| `physics` | 车辆参数，`float32 (N,10)` |
| `tokens_in`, `tokens_out` | 网络输入操作词和预测目标，`int64 (N,201)` |
| `states` | 每步车辆状态特征，`float32 (N,201,6)` |
| `energy9` | 每步九种功率档能耗，`float32 (N,201,9)` |
| `length`, `seed`, `bay_index` | 序列长度、随机种子、目标车位下标，`int64 (N,)` |
| `expert_energy` | 专家轨迹能耗，`float32 (N,)` |
| `noisy` | 是否使用噪声示范，`bool (N,)` |
| `motion_photo.npy` 中的 `photo` | 出发图像，`uint8 (N,3,160,256)` |

**B 提供给 C 的选位数据 `select.npz`：**

| 变量名 | 数据 |
|---|---|
| `photo` | 场地图像，`uint8 (N,3,160,256)` |
| `physics` | 车辆参数，`float32 (N,10)` |
| `bay_feat` | 车位坐标和朝向，`float32 (N,96,4)` |
| `bay_patch` | 车位对应的图像 patch 下标，`int64 (N,96)` |
| `mask` | 有效空车位标记，`float32 (N,96)` |
| `cost` | 专家到各车位的能耗，`float32 (N,96)` |
| `label` | 最低能耗车位下标，`int64 (N,)` |
| `seed` | 场地随机种子，`int64 (N,)` |

**C 调用 B 运行时接口：**

| B 接口 | 输入变量（数据） | 返回变量（数据） |
|---|---|---|
| `step(vehicle, state, op)` | 车辆、当前状态、操作词 | `state_next`: 新状态；`energy`: 本操作能耗（J） |
| `build_vehicle()` | 无 | `vehicle`: 车辆参数 |
| `power_curve(vehicle, v)` | 车辆、当前速度 | 当前可用功率（W） |
| `bin_energies(vehicle, state)` | 车辆、当前状态 | `energy9`: 九档操作能耗（J） |

## English

### B Global Constants

| Name | Description |
|---|---|
| `G` | Gravitational acceleration, m/s² |
| `R_WHEEL` | Wheel radius, m |
| `SUB_DT`, `SUBSTEPS`, `DT_OP` | Integration step, integration steps per operation, operation duration |
| `MAX_OPS`, `SEQ_LEN` | Maximum operations and sequence length |
| `MAX_BAYS` | Maximum number of bays |
| `IMG_H`, `IMG_W`, `SCALE`, `MARGIN`, `PATCH` | Image size, pixel scale, margin, and image-patch size |
| `P_REF_PER_KG` | Reference power level, W/kg |
| `END`, `BOS`, `PAD`, `N_OUT` | End token, beginning token, padding token, and output class count |
| `PHYS_DIM`, `STATE_DIM` | Vehicle-physics and vehicle-state feature dimensions |
| `STEER_DELTA`, `POWER_LEVEL` | Steering-increment and power-level bins |

### Variables Exchanged with Member A

| Interface | Input variables (data) | Return variable (data) |
|---|---|---|
| `build_lot()` | None | `lot`: lot, bays, obstacles, and entrance |
| `initial_state(lot, vehicle)` | `lot`: lot; `vehicle`: vehicle parameters | `state`: initial vehicle state |
| `collides(lot, vehicle, state, bay_index)` | Lot, vehicle, current state, target-bay index | `collided`: collision flag |
| `arrived(lot, vehicle, state, bay_index)` | Lot, vehicle, current state, target-bay index | `arrived`: arrival flag |
| `render(lot, target_bay)` | `lot`: lot; `target_bay`: bay index or `None` | `photo`: RGB `uint8` image, `(3,160,256)` |
| `animate(lot, vehicle, states, bay_index, path)` | Lot, vehicle, state sequence, target-bay index, output path | GIF animation file |

### Variables Exchanged with Member C

**Driving data provided by B in `motion.npz`:**

| Name | Data |
|---|---|
| `physics` | Vehicle features, `float32 (N,10)` |
| `tokens_in`, `tokens_out` | Input operation tokens and prediction targets, `int64 (N,201)` |
| `states` | Per-step vehicle-state features, `float32 (N,201,6)` |
| `energy9` | Per-step energy for nine power levels, `float32 (N,201,9)` |
| `length`, `seed`, `bay_index` | Sequence length, random seed, target-bay index, `int64 (N,)` |
| `expert_energy` | Expert trajectory energy, `float32 (N,)` |
| `noisy` | Whether noisy demonstrations were used, `bool (N,)` |
| `photo` in `motion_photo.npy` | Initial images, `uint8 (N,3,160,256)` |

**Bay-selection data provided by B in `select.npz`:**

| Name | Data |
|---|---|
| `photo` | Lot images, `uint8 (N,3,160,256)` |
| `physics` | Vehicle features, `float32 (N,10)` |
| `bay_feat` | Bay coordinates and heading, `float32 (N,96,4)` |
| `bay_patch` | Image-patch index for each bay, `int64 (N,96)` |
| `mask` | Valid, unoccupied-bay mask, `float32 (N,96)` |
| `cost` | Expert energy to each bay, `float32 (N,96)` |
| `label` | Lowest-energy bay index, `int64 (N,)` |
| `seed` | Lot random seed, `int64 (N,)` |

**Runtime interfaces C calls from B:**

| B interface | Input variables (data) | Return variables (data) |
|---|---|---|
| `step(vehicle, state, op)` | Vehicle, current state, operation token | `state_next`: next state; `energy`: operation energy (J) |
| `build_vehicle()` | None | `vehicle`: vehicle parameters |
| `power_curve(vehicle, v)` | Vehicle, current speed | Available power (W) |
| `bin_energies(vehicle, state)` | Vehicle, current state | `energy9`: energy for nine power bins (J) |
