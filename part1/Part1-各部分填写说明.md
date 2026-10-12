# Project Part 1 各部分填写说明

提交文档是 `Project Part 1 Submission Document.docx`。本文件只说明每一部分写什么，并给出可直接粘贴的英文。不要把中文说明粘进 Word，也不要改项目指南。

封面里的题目、成员和日期已经写好，下面只核对。正文从 **Problem Definition** 开始粘贴。

老师的指南比模板多一项：**Modules and associated descriptions**。模板没有这个标题，但 Part 1 的 PDF 要求包含它。建议加在 Functionalities 和 Structure Diagram 之间。结构图只展开一个顶层模块，其余模块用文字说明。

全文用英文。Part 1 是分析与设计，写系统将要做什么，不写代码、网络层数和训练参数。

三人分工可以按三个主体对应：停车场建模、车辆建模、两个学习模型。正文里不必写谁负责哪一块。

---

## 0. 封面（已基本完成，只核对）

模板这一页已经有：


| 项目                 | 现有内容                                                                                                          | 处理                                        |
| ------------------ | ------------------------------------------------------------------------------------------------------------- | ----------------------------------------- |
| System/Application | An Efficient Indoor Parking Space 2D Allocation System with Driverless Vehicle Control based on Deep Learning | 保留，与 `plan.txt` 的题目一致                     |
| Part               | Part 1: Analysis & Design                                                                                     | 保留                                        |
| Group members & ID | Dommy 24099；George 24412；Nicole 26801                                                                         | 核对拼写和学号                                   |
| Due date           | 2026/10/16                                                                                                    | 与老师确认。指南写的是 Week 9 周一 16:30，延长截止为次日 16:30 |
| Teacher            | Mr Bashir                                                                                                     | 保留                                        |


封面不需要再写问题背景。若学校要求班级或科目，补一行 `A1 Computer Science` 即可。

---

## 1. Problem Definition

### 这一节填什么

这一节按论文 Introduction 来写，顺序是：

1. 自动驾驶进入商场、写字楼、机场等室内停车场，用户在入口下车，车自己完成选位、规划、避障和入库。
2. 室内与开阔道路的差别，以及“最近空位”在多车时会造成绕行、冲突和死锁。问题收束到二维车位分配和无人驾驶控制的联合决策。
3. 现有检测、路径规划和控制做了什么，以及停车场模型、车辆模型、分阶段处理和深度学习用途上的不足。
4. 本项目的三个模块：二维停车场、抽象车辆、两阶段深度学习。训练先学行驶，运行时先选位再驶入。
5. 把任务写成给定地图、车位和车辆后，为每辆车选位、生成无碰撞路径并输出加速度和前轮转角。
6. 四条本项目要做的贡献。多层、动态占用预测、多车协同调度放在后续扩展。

下面的英文可以直接粘贴。相对你给的那一版，只改了提交文档里不能出现的部分：

- 用 this project，不用 this paper。这是 Part 1 项目文档。
- 去掉 [1]–[6]。没有真实文献和文末参考文献时，不要留编号。
- 实验写成 will be examined。Part 1 还没有结果，不能写已经验证。
- 删掉 “Section 2 reviews related work...”。提交文档没有这些章节。

### 粘贴到 Word 的英文

With the rapid development of autonomous driving technology, L4/L5 driverless vehicles are expected to enter indoor parking environments such as shopping malls, office buildings, and airports. Autonomous valet parking is widely regarded as a key application for improving user experience and parking efficiency. In this setting, users can leave their vehicles at an entrance or a designated drop-off zone, and the vehicles then select a parking space, plan a route, avoid obstacles, and park. This reduces the time users spend searching for a space and reversing into it. It also reduces the energy use and emissions caused by low-speed cruising, improves the use and turnover of parking spaces, and provides a basis for later automatic retrieval, charging, and scheduling.

Indoor parking environments differ from open roads. GPS signals are often weak or unavailable, so a vehicle in a real car park must depend on vision, ranging sensors, and sensors fixed in the building. Indoor layouts are usually narrow, dense with columns, and complicated by one-way lanes, junctions, dead ends, and temporary obstacles. Occupancy changes over time as vehicles arrive, stay, and leave. Several driverless vehicles may request parking at the same time. A greedy rule such as “nearest vacant space first” or “first come, first served” can then produce local congestion, repeated detours, conflicts, and deadlocks, increasing energy use, completion time, and safety risk. The central problem is therefore not only to park one vehicle automatically, but to allocate two-dimensional parking spaces and control driverless vehicles together when the layout is constrained and more than one vehicle may be present.

Existing work has made progress on vacant-space detection, path planning, and vehicle control. Convolutional detectors can identify empty bays; A, Dijkstra, and RRT can produce global paths; and PID, model predictive control, or deep reinforcement learning can be used for trajectory tracking and parking. Several limitations remain. Parking-lot models are often too simple: walls, obstacles, bays, and entrances and exits are not exposed as data that can be changed, so the same model cannot support a range of layouts. Vehicles are often reduced to points or to rectangles of one fixed size, with the wheels placed at the four corners, while differences in mass, powertrain, and steering angle are ignored. Allocation, path planning, and low-level control are often handled as separate stages rather than as one decision. Deep learning is used mainly for perception, and less often for motion control, bay selection, and hierarchical decisions. A configurable, parameterised, and learnable two-dimensional framework for indoor parking is still needed.

To address these issues, this project proposes an efficient indoor parking-space 2D allocation system with driverless vehicle control based on deep learning. The system has three core modules: a 2D parking-lot model, an abstract vehicle model, and a deep-learning module for parking-space allocation and control.

The parking-lot module randomly generates a single-storey rectangular car park. Multi-storey car parks are left as a later extension. The module exposes the positions of the walls, each parking space, the obstacles, and the entrance and exit. Obstacles are regular shapes, such as rectangular or circular columns, so that collision checking stays simple. The entrance is the starting point, and the exit may coincide with the entrance. The user can change the size of the building, add or remove obstacles, and change the arrangement of bays. These layouts supply the varied scenes used to train and test the learned modules.

The vehicle module represents each vehicle as a rectangle on the same plane. It exposes length, width, mass, engine type and power curve, tyre positions, and the steering-angle limit. Tyre positions are not assumed to lie at the four corners. They are set through wheelbase, track width, and front and rear overhang. The powertrain is an electric motor or an n-cylinder petrol engine, each with a power curve. Random parameters follow realistic patterns: a smaller vehicle usually has a lower mass and is not given a high-output V8 engine, whereas a larger vehicle may have greater mass and higher power. Height is not modelled, on the assumption that the storey is high enough. The problem then stays on two-dimensional allocation, planning, and control.

The allocation and control module uses a two-stage learning framework. In the first stage, a low-level motion model is trained so that a randomly generated vehicle can move from a start pose to a specified target in a randomly generated car park, without colliding with walls, obstacles, bay boundaries, or other vehicles. This stage learns the vehicle’s kinematic response, local obstacle avoidance, and arrival at the target. In the second stage, a parking-space selection model is trained. Using the vehicle’s attributes, bay locations, distance from the entrance, aisle congestion, obstacle layout, and how difficult a bay is to enter, it assigns a suitable bay. A heavier or larger vehicle is preferred for a bay closer to the entrance, on a wider aisle, or easier to enter; a smaller vehicle may be given a bay that is farther away or tighter. When the system is used, the selection model first outputs the target bay, and the motion model then drives the vehicle into it. The two stages are trained separately and used together.

In general form, the task takes a parking-lot map G = (V, E), a set of parking spaces P, a set of vehicles N, and the initial state of each vehicle. For each vehicle the system selects a space p in P, produces a collision-free route from the entrance to that space, and outputs low-level commands such as acceleration and front-wheel steering angle. The aim is to reduce total energy use, completion time, travel distance, congestion, and conflicts, while respecting kinematic limits, collision avoidance, and the need to finish without deadlock. The present project studies this task on one storey, with the two learned stages above. Several vehicles may appear in one layout, and a moving vehicle must not occupy the same space as another. A full cooperative scheduler for many vehicles requesting bays at the same instant, together with dynamic occupancy prediction, is a later extension. The decision task can be treated as a sequential decision problem and trained with deep reinforcement learning and a hierarchical policy. It is not necessary, at this stage, to introduce a separate perception system or a graph neural network.

The main contributions of this project are as follows.

1. A configurable 2D model of an indoor car park, which exposes walls, parking spaces, obstacles, and the entrance and exit, and which allows the building size and the obstacles to be changed.
2. A parameterised model of heterogeneous vehicles, exposing length, width, mass, engine type and power curve, tyre positions, and steering limits to the allocation and control modules.
3. A two-stage deep-learning framework in which the low-level motion model is trained first and the high-level parking-space selection model is trained second, so that allocation and driverless control are learned separately and then used together.
4. An evaluation, to be carried out on randomly generated car parks and vehicles, of collision avoidance, arrival at the target, bay allocation, energy use, and completion time.

Multi-storey layouts, prediction of changing occupancy, and cooperative scheduling of many vehicles at once are left as extensions for which this simulation is the base.

---

## 2. System/Application Functionalities

### 这一节填什么

模板要求至少四个具体功能。功能写使用者能看到的行为：输入是什么、系统做什么、结果是什么。

下面写五个。前四个对应计划里的停车场、车辆、选位和行驶；第五个把“高效”变成可以比较的时间和能耗。训练顺序写在第 3 和第 4 个功能里，避免和运行顺序混在一起。

运行时的主流程仍是：生成停车场、生成车辆、选一个车位、驶入、报告时间和能耗。引言里的多车是问题背景；当前系统允许场内有其他车辆，行驶时不得与它们重叠，但多车同时协同调度写成后续扩展。功能和结构图不要再写成“场内没有其他车”。

### 粘贴到 Word 的英文

The system provides the following functions.

**1. Generate and edit a single-storey car park**

The system creates a rectangular, single-storey indoor car park. The layout states the position of the boundary walls, every parking bay, at least one obstacle, and the entrance and exit. The obstacle stands for a fixed feature such as a load-bearing wall and is a regular shape. The entrance is the point at which a vehicle starts, and the entrance and exit may occupy the same position. Some bays may be marked occupied so that allocation has a real choice. The user can change the size of the building and add further obstacles, and can also request a new random layout. A car park of more than one storey is not part of this function.

**2. Generate a realistic abstract vehicle**

The system represents one vehicle as a rectangle on the same two-dimensional plan. The rectangle carries a length, a width, a mass, a powertrain, a power curve, the positions of the wheels, and the maximum angle of the steered wheels. The powertrain is either an electric motor or a petrol engine described by its number of cylinders. The wheels are not placed at the four corners unless the generated data happens to put them there. Random values are drawn together so that they remain plausible: a smaller vehicle is given a smaller mass and is not given a large, high-output engine. The height of the vehicle is not represented.

**3. Allocate a bay according to the vehicle and the layout**

Given one vehicle at the entrance and the current car park, the system selects one free bay. Walls, obstacles, and occupied bays are not candidates. The choice uses the vehicle as well as the distance: a heavier vehicle is directed toward a bay that requires less travel, so that time and energy are considered when the bay is chosen. The result is a single target bay. This function is trained after the vehicle can already be driven to a specified target. In use, allocation comes before the drive.

**4. Drive the vehicle into the allocated bay**

The system moves the vehicle from the entrance to the bay selected above. Movement respects the rectangle, the wheel positions, and the steering limit. During the manoeuvre the vehicle must not intersect a wall, an obstacle, a bay it is not entering, or another vehicle already in the layout. The drive ends when the vehicle is in the target bay at an acceptable heading, or when a collision or a failed attempt is recorded. The motion model is trained first. Its training task is to take a random vehicle in a random car park to a target that has already been specified. The same model is later used for the bay chosen by allocation.

**5. Report arrival, time, and energy**

For each attempt the system records whether the vehicle arrived, the time taken, and an estimate of energy use based on the mass, the powertrain and power curve, and the motion that was carried out. These records allow two choices of bay, or two completed drives, to be compared by time and energy as well as by success or collision.

---

## 3. Modules and Associated Descriptions

### 这一节填什么

指南要求每个主要模块都有说明。在 Word 里于 Structure Diagram 之前插入标题 **Modules and Associated Descriptions**，再粘贴下面的英文。

这里写程序如何分成模块、每个模块的输入和输出、以及调用关系。结构图上的五个顶层模块都要在这里出现。只把 `DriveToBay` 拆到下一级，因为指南只要求展开任意一个顶层模块。

两套顺序都要保留，老师容易在这里扣分：

- **训练：** 先训练 `DriveToBay`，目标位置是给定的；再训练 `SelectBay`。
- **运行：** `BuildCarPark` → `BuildVehicle` → `SelectBay` → `DriveToBay` → `ReportResult`。

`ChooseAction` 只是行驶模块里的一个子模块。神经网络不代替整个系统。

### 粘贴到 Word 的英文

The system is controlled by one top-level module, `IndoorParkingSystem`. It calls five primary modules in the order used at run time. Data passed between modules are the car-park layout, the vehicle model, the chosen bay, and the result of the drive.

**IndoorParkingSystem**

This module runs one simulation. It calls `BuildCarPark`, `BuildVehicle`, `SelectBay`, `DriveToBay`, and `ReportResult`. It does not itself decide a bay or move the vehicle. It passes the layout and the vehicle to the modules that need them, passes the selected bay to `DriveToBay`, and passes the drive record to `ReportResult`.

**BuildCarPark**

This module constructs the two-dimensional layout. Its input is either a request for a random layout or a user edit. A user edit may change the size of the building or add an obstacle. Its output is the layout: boundary walls, the list of bays and which of them are occupied, at least one regular obstacle, and the entrance and exit. The entrance includes the starting position and heading of the vehicle. This output is passed to `SelectBay` and `DriveToBay`.

**BuildVehicle**

This module constructs one abstract vehicle. Its input is a request to generate a vehicle within realistic limits. Its output is the vehicle model: length, width, mass, powertrain type, power curve, wheel positions, and maximum steering angle. The same model is passed to `SelectBay`, `DriveToBay`, and `ReportResult`. `SelectBay` uses the mass and power information when preferring a shorter trip for a heavier vehicle. `DriveToBay` uses the body, the wheels, and the steering limit when moving the rectangle. `ReportResult` uses the mass and the power curve when estimating energy.

**SelectBay**

This module chooses one free bay. Its inputs are the layout and the vehicle model. It rejects occupied bays and any position blocked by a wall or an obstacle. Its output is one target bay, including the position and heading required to park there. That bay is passed to `DriveToBay`. The module is trained only after `DriveToBay` can already reach a specified target. During training, candidate bays can be judged by the journey that the motion module produces. At run time this module is called before `DriveToBay`.

**DriveToBay**

This module drives the vehicle from the entrance to a specified bay. Its inputs are the layout, the vehicle model, and the target bay. Its outputs are the sequence of poses, a collision flag, an arrival flag, and the motion record needed to compute time and energy. It is the first model to be trained. In that training the target is given, and both the vehicle and the car park are random. At run time the target is the bay returned by `SelectBay`.

`DriveToBay` is the primary module expanded in the structure chart. It repeats the following sub-modules until the arrival flag or the collision flag is set.

- `ObserveState` reads the current pose, the target bay, and the nearby walls and obstacles, and passes that state to `ChooseAction`.
- `ChooseAction` returns the steering angle and speed for the next step. This is the learned driving decision. It does not select the bay.
- `UpdatePose` applies that action to the rectangle, using the wheel positions and the steering limit, and appends the new pose to the motion record.
- `CheckCollision` compares the rectangle with the walls, the obstacles, the bays the vehicle must not enter, and any other vehicle already in the layout. It returns the collision flag.
- `CheckArrival` compares the pose with the target bay and returns the arrival flag.

**ReportResult**

This module receives the vehicle model and the motion record. It presents whether the vehicle arrived, the time taken, and the estimated energy use. It does not change the layout or choose another bay.

---

## 4. Structure Diagram

### 这一节填什么

模板的标题是 Structure Diagram。指南要的是 **structure chart**：所有一级模块都出现，并且只把其中一个一级模块展开到下一级。

不要交流程图，也不要交神经网络结构图。`ChooseAction` 在图里是一个矩形子模块。

图中符号：

- 矩形表示模块。
- 从上到下的连线表示调用。调用顺序自左向右。
- `DriveToBay` 下方用弧形箭头表示重复，旁边写 `until arrivedFlag or collisionFlag`。
- 连线旁用箭头标出传递的数据。控制标志用 `collisionFlag` 和 `arrivedFlag`。
- `BuildCarPark` 内部的“随机生成或手工修改”写在第 3 节即可，图上不再展开，以免出现两个被展开的一级模块。

正式图用 Word 形状或手绘后插入 PDF。下面的图只是草稿。

### 图上要出现的层次

```text
                         IndoorParkingSystem
            _____________|____________|____________|____________
           |             |            |            |            |
     BuildCarPark  BuildVehicle   SelectBay   DriveToBay   ReportResult
                                                   |
                     until arrivedFlag or collisionFlag
                     _________________________________
                    |        |        |        |       |
              ObserveState ChooseAction UpdatePose CheckCollision CheckArrival
```

自左向右的五个框就是全部一级模块。只有 `DriveToBay` 下面有子模块。

### 连线旁要标的数据


| 调用                                 | 传入                                              | 返回                                                     |
| ---------------------------------- | ----------------------------------------------- | ------------------------------------------------------ |
| IndoorParkingSystem → BuildCarPark | 随机生成，或用户修改的建筑尺寸和新增障碍                            | carParkLayout                                          |
| IndoorParkingSystem → BuildVehicle | 生成一辆车的请求                                        | vehicleModel                                           |
| IndoorParkingSystem → SelectBay    | carParkLayout, vehicleModel                     | targetBay                                              |
| IndoorParkingSystem → DriveToBay   | carParkLayout, vehicleModel, targetBay          | poseSequence, collisionFlag, arrivedFlag, motionRecord |
| IndoorParkingSystem → ReportResult | vehicleModel, motionRecord                      | arrival, timeUsed, energyUsed                          |
| DriveToBay → ObserveState          | currentPose, targetBay, nearby obstacles        | state                                                  |
| DriveToBay → ChooseAction          | state, steering limit                           | steerAngle, speed                                      |
| DriveToBay → UpdatePose            | currentPose, steerAngle, speed, wheel positions | newPose                                                |
| DriveToBay → CheckCollision        | newPose, carParkLayout                          | collisionFlag                                          |
| DriveToBay → CheckArrival          | newPose, targetBay                              | arrivedFlag                                            |


`carParkLayout` 包含墙、每个车位及其占用状态、至少一个规则障碍、入口和出口。`vehicleModel` 包含长、宽、质量、动力形式、功率曲线、轮胎位置和最大转角。

图下可以加一句英文：

`The chart shows every primary module. Only DriveToBay is expanded, into the repeated steps that move the vehicle until it arrives or a collision is detected.`

---

## 5. Evidence of Collaboration

### 这一节填什么

模板要求三件真实材料，不能用文字代替，也不能事后编造时间：

1. 一张第 4–6 周的协作照片，带拍摄时间。
2. 另一张第 4–6 周的协作照片，带拍摄时间。
3. 一份关于本项目的在线沟通记录。

照片里要能看出是本组在做这个项目：至少两名成员、纸上或屏幕上的停车场草图、车辆参数或模块划分。每张图下用英文写日期、地点和当时在决定什么，例如 `5 Oct 2026, classroom: agreed the car park would be one storey and the entrance would be the start pose.`

在线记录用微信、Teams 或邮件的截图。画面里保留日期、参与人和讨论内容，例如谁做停车场、车辆参数是否包含功率曲线、先训练行驶再训练选位。与项目无关的聊天不要截进去。电话号码和头像可以打码，学号与项目内容要留下来。

如果第 4 周尚未分组，使用第 5 周和第 6 周的原始照片，并在图注写明实际日期。不要修改照片的时间信息。

这一节没有可代写的正文。材料齐了再插入 Word。

---

## 提交前核对

- 封面题目与五个部分的说法一致：单层、二维、入口出发、矩形车辆、先训练行驶再训练选位、运行时先选位再驶入。
- Problem Definition 使用引言的段落顺序。文中没有参考文献编号，也没有 “Section 2 …” 这种论文目录。实验写成将要评估，不写成已经完成。
- Functionalities 至少四条；当前文本有五条，每条都有输入、行为和结果。
- 五个一级模块在文字和图里名称相同：`BuildCarPark`、`BuildVehicle`、`SelectBay`、`DriveToBay`、`ReportResult`。
- 结构图展开的只有 `DriveToBay`。
- 多层停车场只出现在“以后可以扩展”的句子里，没有写成当前功能。
- 协作证据是两张第 4–6 周的时间戳照片，加一份在线讨论截图。
- 导出 PDF 上传 Teams。迟交且没有可接受理由时，延长截止日前只记一半分；超过延长截止日记 0 分。

