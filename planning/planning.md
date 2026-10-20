# Project Plan

Five decisions have been finalized:

1. Select a bay based on the total energy the expert actually uses to drive to it. A bay the vehicle cannot enter is not a label.
2. After the driving network writes each operation, use `step` to calculate the new vehicle state and provide it as numeric input for the next step. Do not send a new image.
3. At deployment, generate 16 operation sequences at once, simulate them first, then execute the sequence that arrives with the lowest total energy.
4. Separate friction into two terms: the traction coefficient `mu` limits longitudinal force, while the rolling-resistance coefficient `c_rr` consumes energy.
5. Differences from Part 1 may be retained; document the reasons in Section 17 for use in later documentation.

## 1. Feasibility

The full workflow is achievable with only `numpy`, `shapely`, `matplotlib`, and `torch`. The driving network has about 2.02 million parameters. On the CPU available here, one training step (batch size 16, sequence length 201) takes about 0.2–0.3 seconds; training on 4,000 sequences for 30 epochs takes about 30–40 minutes. Generating 200 operations takes about 0.7 seconds for one sequence and about 3.7 seconds for 16 sequences together.

Two things can only be determined by measurement:

- **How many bays the expert can park in.** This determines how quickly samples can be collected and which bays count as enterable. Measure this at milestone M2 in Section 4.
- **How often a full operation sequence written by the network can be executed to park in a bay.** Training loss only indicates whether the next token is predicted correctly given an expert prefix. This version reduces the risk in three ways: state input at every step, noisy expert demonstrations, and selection among 16 candidates.

## 2. Changes from the Original Plan

### Physics and Operation Tokens

- **Power levels.** At parking speeds, the original power levels have only three distinct effects. With `mu = 0.8`, at 1 m/s, levels 0–3 all produce maximum braking at −7.85 m/s², while levels 5–8 all produce +7.85 m/s²; speed changes by 0.78 m/s every 0.1 seconds. Energy is identical for levels 5–8, so they cannot be distinguished. This version scales power levels to parking-speed magnitudes based on vehicle mass and spaces them non-uniformly. At 1 m/s, the speed changes from one operation are −1.0, −0.61, −0.29, −0.15, −0.02 (coasting), +0.04, +0.10, +0.21, and +0.43 m/s, nearly the same for all three vehicle types.
- **Rolling resistance.** The original model has no rolling resistance. At zero power, the vehicle coasts at a constant speed, and driving 20 or 60 meters both consumes 4.7 kJ, making energy independent of distance. This version adds rolling resistance and specifies efficiency, regenerative braking, and idle/accessory power by powertrain type. For the same “start, cruise at 2.5 m/s, stop” pattern, energy over 20 and 60 meters is respectively: 11 and 27 kJ for a 1.6-ton electric vehicle, 65 and 149 kJ for a 1.1-ton three-cylinder petrol vehicle, and 127 and 298 kJ for a 2-ton six-cylinder petrol vehicle.
- **Reference point.** The original `step` integrates the vehicle as though its center were the rear axle. After a full-lock 90-degree turn, the vehicle center differs from the bicycle model by 1.86 meters; front swing is underestimated and rear swing is overestimated. In this version, `(x, y)` in the state is the midpoint of the rear axle. The measured turning radius in a full-lock circle exactly matches `wheelbase / tan(max_steer_deg)`.
- **Steering levels and operation duration.** The original increment allowed up to 40 degrees every 0.1 seconds, which is almost an instantaneous full turn. In this version, each operation lasts 0.2 seconds and performs two 0.1-second integration steps; the steering increments are 0, ±1, ±2, ±4, and ±8 degrees, with a maximum rate of 40 degrees/second.
- **Step limit.** The original limit is 200 steps × 0.1 seconds = 20 seconds. At 7–13 km/h, this only allows 32–49 meters of travel. Far-away bays in large lots are dropped due to timeout, biasing the samples toward nearby bays. This version allows 200 operations × 0.2 seconds = 40 seconds, covering about 88 meters at a 2.5 m/s cruise. Sequence length remains 201.
- **Maximum steering angle.** The original range of 25–35 degrees is too small; at 25 degrees, the turning circle is close to that of a large bus. For a “single circular arc, nose-in, with parked cars in bays on both sides,” the required aisle width is: 10.5–11.4 meters for a large vehicle at 25 degrees; 9.4–9.8 meters at 32 degrees; 7.6–8.2 meters for a medium vehicle at 36 degrees; and 5.3–6.5 meters for a small vehicle at 40 degrees. If both sides are empty and the vehicle may drive over empty bays, only 2.6–5.0 meters are needed. This version uses a maximum steering angle of 32–40 degrees and aisle widths of 7.0–8.5 meters. A large vehicle will be unable to enter a bay with parked vehicles on both sides; the bay-selection process is intended to exclude that case.

### Lot and Visualization

- **Starting point.** The original starting point places the entire vehicle outside the entrance line. The image has only a 4-pixel margin, so the vehicle barely fits in the image and already intersects the wall at the start. This version places the rear of the vehicle just inside the entrance line, with the whole vehicle inside the lot.
- **Maximum number of bays.** A 70 × 40 meter lot can fit 80–90 bays at realistic dimensions, so the original limit of 48 is insufficient. This version allows 96.
- **Bay opening.** Add `entry_heading` to a bay: the vehicle heading when parked nose-in. The expert uses it to plan the parking approach, and arrival detection uses it too.
- **Arrival detection.** Add a condition that speed must be below 0.1 m/s; otherwise, driving quickly through the bay center would count as arriving.
- **Visualization.** The original 128×128 image scales with lot size, so the scale varies by a factor of 1.75 between lots, but the network is not told the scale. A 70 × 40 meter lot also fills only about half the image height. This version uses 160×256 at a fixed scale of 3.5 pixels/meter for all lots. A bay is about 9–10 × 18–19 pixels, a vehicle about 13–18 × 6–7 pixels, and one patch is about 4.6 meters on a side.

### Networks

- **Vehicle parameters.** The original `physics` contains only three values—mass, `mu`, and `p_max`—and omits wheelbase, maximum steering angle, and vehicle dimensions, even though turning radius and whether the vehicle can enter a bay depend directly on them. This version uses 10 values; see Section 7.
- **State input.** The driving network receives the position, heading, speed, and tire bearing calculated by `step` at every step.
- **Noisy demonstrations.** Half of the expert samples have noise added during execution, while the labels retain the expert's corrective operation. The network therefore sees how to recover after deviating from the route.
- **Candidate selection.** At deployment, generate 16 sequences at once (the first greedy, the rest sampled), simulate them, then choose the lowest-energy sequence that arrives.
- **Bay selection.** Include each bay's own coordinates and heading when scoring it, so adjacent bays in the same patch can receive different scores. Use soft labels. Initialize the bay-selection encoder with the driving encoder's weights, giving “train driving first, then bay selection” a practical purpose.

### Bay-Selection Labels

In the original cost, “distance × mass/1500,” mass is constant for a given vehicle and multiplying by it does not change which bay minimizes the cost. Thus, mass has no effect on bay selection, and “heavier vehicles park closer” was not actually implemented. In this version, the label is the bay with the lowest total energy after the expert actually drives to it; bays the expert cannot enter are not labels. Vehicle properties affect the choice in three ways: dimensions and turning radius determine whether the vehicle can enter; mass and rolling resistance determine driving energy; and powertrain type determines efficiency and idle power, so petrol vehicles with high idle power place more value on travel time.

### Interfaces

The original plan used `initial_state` without assigning its implementation to anyone; collision, arrival, and energy-reporting functions had no signatures; and the run loop did not check collision or arrival. This version specifies these functions and adds Module 7 (orchestration and result reporting), corresponding to Part 1's `ReportResult`.

## 3. Overall Workflow

```text
Training (one time)
  Modules 1, 2, 4, and shared functions → Module 3 generates driving and bay-selection samples
  Module 5 trains the driving network
  Module 6 initializes from the driving network's encoder weights, then trains the bay-selection network

Run (once per vehicle)
  lot = build_lot()
  vehicle = build_vehicle()
  bay = select_bay(lot, vehicle)                        # Module 6
  result = drive(lot, vehicle, bay, n=16)               # Module 5: generate 16, simulate, select
  report = make_report(vehicle, result)                 # Module 7
  animate(lot, vehicle, result.states, bay, "run.gif")  # Module 4, for people only
```

Development order:

```text
M0  common.py (all three people)
M1  Modules 1 and 2, shared functions (step, collision, arrival), Module 4
M2  Module 3 expert prototype; measure success rate
M3  Module 3 bulk sample generation
M4  Module 5      M5  Module 6      M6  Module 7 and evaluation
```

Modules 5 and 6 do not need to wait for real samples. First, wire up the networks with random dummy data of exactly the right shapes and get the training loops running.

## 4. Work Assignment

Assign A, B, and C according to each person's strengths.

| Role | Responsibilities | Functions to deliver |
| --- | --- | --- |
| A: Lot and visualization | Module 1, Module 4, shared geometry functions | `build_lot`, `edit_lot`, `render`, `save_png`, `animate`, `body_center`, `body_polygon`, `initial_state`, `collides`, `arrived` |
| B: Vehicle and expert | Module 2, shared kinematics, Module 3 | `build_vehicle`, `power_curve`, `step`, `bin_energies`, `expert_drive`, `build_motion_samples`, `build_select_samples` |
| C: Networks and orchestration | Modules 5, 6, and 7 | `train_drive`, `generate`, `drive`, `train_select`, `select_bay`, `run_once`, `make_report`, `evaluate` |

B carries the greatest risk: the expert determines the quality and quantity of samples. After A completes Modules 1 and 4, A can help with the grid-based planning in the expert (steps 1 and 2 of Section 11).

Milestones and deliverables:

- **M0** `common.py`: constants, data classes, operation-token encoding/decoding, and documented stubs for all functions. After review by all three people, do not casually change field names.
- **M1** Lot, vehicle, `step`, collision, arrival, and top-down visualization work. Each person delivers unit tests and several images.
- **M2** Expert prototype: 100 random lots, with one randomly selected empty bay per lot. Report success rates (separately for small, medium, and large vehicles) and reasons for failure. If the success rate is below about 40%, adjust according to Section 18 before bulk generation.
- **M3** At least 4,000 driving samples and samples from at least 3,000 lots for bay selection, generated using multiprocessing.
- **M4** Driving network: validation-set cross-entropy; greedy and best-of-16 arrival rates on the fixed test set.
- **M5** Bay-selection network: agreement with expert labels and energy regret.
- **M6** Orchestration demo (GIF) and the evaluation table in Section 16.

## 5. Shared Conventions

- Units: meters, seconds, kilograms, watts, joules.
- Coordinates: origin at the lower-left corner of the lot; `x` points right (along the lot's length), and `y` points up (along its width).
- Vehicle heading `heading` is in radians, positive counterclockwise, with 0 pointing along +x. Tire bearing `bearing_deg` and operation increments are in degrees, positive clockwise. Their positive directions are opposite; convert consistently in `step`: `steer_ccw = -radians(bearing_deg)`.
- The state's `(x, y)` is the **midpoint of the rear axle**. The vehicle center is `length/2 - backwheel_loc` ahead of it.
- Random-generation modules take no business inputs. Each sample has its own seed: first call `np.random.seed(seed)`, then call `build_lot()` and `build_vehicle()` in that order. The same seed must always produce the same lot and vehicle. Save the seed with each sample and use it to reconstruct the sample during validation. Driving-sample seeds start at 0; bay-selection sample seeds start at 1,000,000. The fixed test set uses 900000–900199, which must never be used for training.
- Libraries: `numpy`, `shapely`, `matplotlib`, `torch`, and standard-library `heapq`, `dataclasses`, and `multiprocessing`. Use Matplotlib's built-in `PillowWriter` for GIFs. Do not install `sympy`, `torchvision`, or `stable-baselines3`.

```text
pip install numpy shapely matplotlib torch
```

Constants in `common.py`:

```python
G = 9.81                 # m/s²
R_WHEEL = 0.31           # m
SUB_DT = 0.1             # s, one integration step
SUBSTEPS = 2             # two integration steps per operation
DT_OP = 0.2              # s, duration of one operation
MAX_OPS = 200            # at most 200 operations, or 40 s
SEQ_LEN = 201            # operations plus [END]
MAX_BAYS = 96
IMG_H, IMG_W = 160, 256
SCALE = 3.5              # pixels/meter, same for all lots
MARGIN = 4               # pixels
PATCH = 16               # patch side; 10 rows × 16 columns = 160 patches
P_REF_PER_KG = 2.5       # W/kg, power-level reference
END, BOS, PAD = 81, 82, 83
N_OUT = 82               # prediction classes: operation tokens 0–80 and [END]
PHYS_DIM = 10
STATE_DIM = 6
```

File layout:

```text
park2d-avp/
  avp/
    common.py       constants, data classes, operation-token encoding/decoding, physics and state features (all three)
    kinematics.py   step, power_curve, bin_energies (B)
    geometry.py     body_center, body_polygon, initial_state, collides, arrived (A)
    lot.py          Module 1 (A)
    vehicle.py      Module 2 (B)
    render.py       Module 4 (A)
    expert.py       Module 3 expert driver (B)
    samples.py      Module 3 sample generation (B)
    vit.py          ViT encoder shared by both networks (C)
    drive_net.py    Module 5 (C)
    select_net.py   Module 6 (C)
    run.py          Module 7 (C)
  tests/            one test file per source file
  data/  models/  outputs/
```

## 6. Shared Objects

```python
@dataclass
class Bay:
    cx: float              # bay center, meters
    cy: float
    direct: int            # 0: long side along x; 1: long side along y
    entry_heading: float   # parked nose-in heading (radians): 0, pi/2, pi, or -pi/2
    occupied: bool         # True: occupied by a stationary vehicle; cannot select or enter

@dataclass
class Lot:
    lot_length: float      # x direction, 40–70
    lot_width: float       # y direction, 24–40
    bay_length: float      # 5.0–5.5
    bay_width: float       # 2.5–3.0
    aisle_width: float     # 7.0–8.5
    bays: list             # 1–96 Bay objects
    obstacles: list        # at least 1; see format below
    entrance_mid: tuple    # (x, y), on left or right wall
    entrance_width: float
    entrance_heading: float  # points into the lot: 0 at left wall, pi at right wall
    exit_mid: tuple        # may be the same as the entrance
    exit_width: float

@dataclass
class Vehicle:
    length: float          # 3.8–5.0
    width: float           # 1.6–2.0
    mass: float            # 1100–2000
    powertrain: str        # "electric" or "petrol"
    n_cyl: int             # petrol engine cylinders: 3/4/6/8; 0 for electric
    mu: float              # traction coefficient, 0.7–0.9
    c_rr: float            # rolling-resistance coefficient, 0.010–0.015
    p_max: float           # peak power, W
    tau_max: float         # maximum engine or motor torque, N·m
    omega_rated: float     # rated angular speed, rad/s; p_max = tau_max * omega_rated
    gear: float            # total ratio in the lowest gear
    eta_drive: float       # drive efficiency
    eta_regen: float       # regenerative-braking ratio
    p_aux: float           # idle or accessory power, W
    forewheel_loc: float   # distance from front axle to front of vehicle, meters
    backwheel_loc: float   # distance from rear axle to rear of vehicle, meters
    max_steer_deg: float   # 32–40

@dataclass
class State:
    x: float               # rear-axle midpoint
    y: float
    heading: float         # radians, positive counterclockwise, (-pi, pi]
    v: float               # m/s, non-negative
    bearing_deg: float     # degrees, positive clockwise, |bearing_deg| <= max_steer_deg
```

There are only two obstacle types. Construct polygons directly from these values with Shapely; do not pass functional strings:

```text
{"type": "circle", "cx": 20.0, "cy": 12.0, "r": 0.4}
{"type": "rect", "x_min": 30.0, "y_min": 5.0, "x_max": 31.0, "y_max": 6.0}
```

The caller computes wheelbase; do not store it separately: `wheelbase = length - forewheel_loc - backwheel_loc`.

## 7. Operation Tokens and Numeric Network Inputs

The steering angle in an operation is an **increment** applied to the previous tire bearing. If the previous bearing is 30 degrees and this increment is +8 degrees, the result is 38 degrees; if the vehicle's `max_steer_deg` is 36, clamp it to 36 degrees. Power is the engine output for these 0.2 seconds; a negative value means braking and changes the existing speed. Time is not output by the network.

```text
op = power_bin * 9 + steer_bin                        # 0–80; each bin is 0–8
STEER_DELTA = [-8, -4, -2, -1, 0, 1, 2, 4, 8]         # degrees, positive clockwise
POWER_LEVEL = [-2, -1, -1/2, -1/4, 0, 1/8, 1/4, 1/2, 1]
p_ref = P_REF_PER_KG * mass                           # 3.75 kW at 1500 kg
power = min(p_ref * POWER_LEVEL[power_bin], p_max)
```

`[END]` is 81; `[BOS]` is 82 and appears only at the start of decoder input; padding is 83. The prediction head outputs 82 classes: 0–80 and `[END]`.

There are more braking levels than drive levels because power converts to force as `power / speed`; at higher speeds, the same negative power brakes less strongly.

`common.physics_vector(vehicle)` returns 10 values used by both networks:

```text
[mass/2000, length/5, width/2, wheelbase/3, max_steer_deg/40,
 mu, c_rr/0.015, p_max/200000, 1 if electric else 0, p_aux/10000]
```

`common.state_features(vehicle, state)` returns 6 values used only by the driving network:

```text
[cx/70, cy/40, cos(heading), sin(heading), v/3, bearing_deg/40]      # (cx, cy) is the vehicle center
```

## 8. Shared Functions

### Kinematics (B, `kinematics.py`)

```text
step(vehicle, state, op) -> (state_next, energy_J)
```

```text
steer_bin, power_bin = op % 9, op // 9
bearing = clip(bearing + STEER_DELTA[steer_bin], -max_steer_deg, max_steer_deg)   # once per operation
P = min(p_ref * POWER_LEVEL[power_bin], p_max)
F_up = min(tau_max * gear / R_WHEEL, mu * mass * G)          # low-speed torque and traction limits
repeat SUBSTEPS times, each with SUB_DT:
    F = P / max(v, 0.5)
    if F > 0: F = min(F, F_up); otherwise F = max(F, -mu * mass * G)
    v_new = max(0, v + (F - c_rr * mass * G) / mass * SUB_DT)
    s = (v + v_new) / 2 * SUB_DT                               # distance traveled in this substep
    x += s * cos(heading)
    y += s * sin(heading)
    heading += s / wheelbase * tan(-radians(bearing))
    energy += (F * s / eta_drive if F > 0 else -eta_regen * (-F) * s) + p_aux * SUB_DT
    v = v_new
normalize heading to (-pi, pi]
```

- Define the sign and clamping of the steering increment only here. The expert, sample generation, network, and execution all call this function.
- Speed cannot fall below 0, so the vehicle cannot reverse. At a standstill, if power is insufficient to overcome rolling resistance, the vehicle does not move.
- Energy: drive work is converted into consumed energy using efficiency; electric vehicles recover `eta_regen` of braking energy, recorded as negative energy; petrol vehicles do not recover braking energy; idle or accessory power accumulates over time.

```text
power_curve(vehicle, v) -> W        # maximum available power at this speed, for reporting and plotting
P_avail(v) = min(p_max, F_up * max(v, 0.5))

bin_energies(vehicle, state) -> (9,)
    Energy (J) for one operation from state for each of the nine power levels. Steering does not affect energy.
    Reuse the same longitudinal-calculation code as step; do not implement it a second time.
```

Tests:

- At full steering and about 1 m/s, the circle radius equals `wheelbase / tan(max_steer_deg)` within 2%.
- Deceleration in the coasting level (power bin 4) equals `c_rr * G`.
- Applying +8 degrees to 30 degrees clamps to `max_steer_deg`.
- At speed 0, braking levels do not make speed negative; starting from rest requires level 5 or higher.

### Geometry (A, `geometry.py`)

```text
body_center(vehicle, state) -> (cx, cy)
body_polygon(vehicle, state) -> shapely Polygon
    Front of vehicle is wheelbase + forewheel_loc ahead of rear axle; rear is backwheel_loc behind it;
    each side is width/2 away.

initial_state(lot, vehicle) -> State
    Heading is entrance_heading; midpoint of the rear of the vehicle is 0.1 m inside the entrance midpoint:
    (x, y) = entrance_mid + (backwheel_loc + 0.1) * (cos h, sin h), v = 0, bearing_deg = 0.

collides(lot, vehicle, state, bay_index) -> bool
    Return True if any part of the vehicle polygon is outside the lot rectangle or intersects an obstacle
    or occupied bay. Empty bays and the target bay may be driven over. Cache the union of static obstacles
    as prepared geometry keyed by (lot, bay_index).

arrived(lot, vehicle, state, bay_index) -> bool
    Vehicle center is less than 0.5 m from the bay center, |wrap(heading - entry_heading)| < 0.2 radians,
    and v < 0.1 m/s.
```

Tests:

- The starting point is not in collision.
- A vehicle placed in an occupied bay collides; a vehicle at the target bay center with the correct heading and speed 0 is arrived.
- The area of the vehicle polygon equals `length × width`.

## 9. Module 1: Parking Lot (A)

Generate a drivable, single-level lot and provide its geometry. Random generation takes no input.

```text
build_lot() -> Lot
edit_lot(lot, edit) -> Lot
```

Must guarantee (check each item during acceptance):

- Dimensions are within the ranges in Section 6.
- All bays are inside the lot, and bays do not overlap each other or obstacles; there are 1–96 bays, with about 30% marked occupied.
- At least one obstacle; in random generation, obstacles are not placed in aisles or blocking the entrance.
- The entrance is on the left or right wall and faces an aisle; there are no bays or obstacles within 6 meters inside the entrance.
- Each bay's `entry_heading` points from the aisle into the bay (nose-in).

Suggested generation method: lay out 1–2 aisles along the x direction, each with one row of perpendicular bays on either side (`direct = 1`, openings facing the aisle); between two aisles, place two rows back-to-back. Leave vertical connector aisles, each as wide as a regular aisle, at both ends of the lot. Obstacles can be cylindrical columns with radii of 0.3–0.5 meters or square columns 0.6–1.0 meters on each side, placed at the ends of bay rows or in place of one or two bays. A rectangular load-bearing wall segment can also replace several bays.

Use `edit` only for manual lot editing; other modules do not construct it:

```text
{"type": "resize", "lot_length": 60, "lot_width": 32}   # rearrange bays by the same rules; keep obstacles that remain inside
{"type": "add_obstacle", "shape": {...}}                  # remove bays overlapping it; do not intrude within 6 m inside the entrance
{"type": "remove_obstacle", "index": 0}                   # keep at least one obstacle
{"type": "set_occupied", "bay": 12, "value": True}
```

If an edit puts the lot outside the ranges in Section 6, raise `ValueError`, since the network has not seen lots outside that range.

Do not handle: vehicles, bay selection, driving, or drawing.

## 10. Module 2: Vehicle (B)

Generate one vehicle's dimensions, powertrain, and energy parameters; no input.

```text
build_vehicle() -> Vehicle
power_curve(vehicle, v) -> W        # implemented in kinematics.py; see Section 8
```

Keep random-generation rules inside the module:

- Vehicle length 3.8–5.0 m; width 1.6–2.0 m, increasing with length.
- Mass 1100–2000 kg, increasing with length; electric vehicles get about 150 kg of extra battery mass, then clamp to the range.
- `forewheel_loc` 0.7–1.0 m, `backwheel_loc` 0.6–1.1 m; ensure wheelbase is between 2.3 and 3.1 m.
- `max_steer_deg` 32–40 degrees, with shorter vehicles tending toward larger values.
- About 40% are electric. Petrol-engine cylinder count depends on vehicle length: short vehicles have 3 or 4 cylinders; long vehicles have 4, 6, or 8.
- `p_max`: 60–250 kW for petrol, 70–250 kW for electric; both increase with mass. Do not give short vehicles high power.
- `omega_rated`: 550–650 rad/s for petrol, 400–700 rad/s for electric; `tau_max = p_max / omega_rated`.
- `gear`: 12–15 for petrol, 8–10 for electric.
- `mu` 0.7–0.9, `c_rr` 0.010–0.015.
- Electric: `eta_drive = 0.88`, `eta_regen = 0.6`, `p_aux` 300–600 W. Petrol: `eta_drive = 0.25`, `eta_regen = 0`, and `p_aux` is idle fuel-consumption power, about `1300 × n_cyl` W with ±10% variation.

Acceptance: Generate 1,000 vehicles and check the ranges, positive wheelbase, mass and `p_max` increasing with vehicle length, and the presence of both powertrain types.

Do not handle: lots, trajectories, or networks.

## 11. Module 3: Expert and Samples (B)

Generate expert trajectories and organize them into network-readable batches. Call Modules 1, 2, 4, and shared functions; do not modify network weights.

```text
expert_drive(lot, vehicle, bay_index, noise=0.0) -> Episode or None
build_motion_samples(n_episodes, seed0=0) -> MotionBatch
build_select_samples(n_lots, seed0=1_000_000) -> SelectBatch
```

`Episode` contains `ops_exec` (operations actually executed), `ops_label` (operations the expert intended, ending in `[END]`), `states` (the initial `State` and each state after an operation), and `energy` (J).

### Expert Driver

1. **Grid.** Use 0.5-meter cells. Treat locations outside the lot, obstacles, and occupied bays as non-traversable after expanding them by `width/2 + 0.3` meters; empty bays and the target bay are traversable. Each cell has cost `1 + 2 × max(0, 1.5 − distance to nearest non-traversable cell) / 1.5`, encouraging routes along aisle centers rather than turns close to obstacles.
2. **One Dijkstra run.** Compute distances from the grid cell containing the starting point to all cells. All bays in a lot share this one result.
3. **Parking approach.** First drive straight about 3 meters along the aisle, then follow a circular arc to turn to `entry_heading`, then drive straight to the bay center. Calculate both left-turn and right-turn approaches: start with an arc radius of `1.1 × wheelbase / tan(max_steer_deg)` and gradually increase it; gradually lengthen the straight segment after the arc starting at 0. Check each combination along its full length with `collides` and select the first collision-free one. If both directions work, choose the one with lower Dijkstra cost from the start; if the adjacent bay on the swing-out side is occupied but the bay on the other side is empty, prefer the other direction.
4. **Reference path.** Connect the Dijkstra path (remove unnecessary bends using a line-of-sight method) to the parking approach, with points every 0.25 meters.
5. **Tracking**, once per operation:
   - Steering: use pure pursuit with a lookahead distance of `1.5 + 0.5 v` meters to get the desired tire bearing; choose the closest `STEER_DELTA` bin to the increment `desired − bearing_deg`.
   - Speed: target speed is `min(2.5, sqrt(1.0 × local turn radius), sqrt(2 × 1.0 × distance to endpoint))`, capped at 0.8 m/s during the parking approach. Acceleration is `a = clip(2 × (v_target − v), −2.5, 1.0)`. Required power is `(mass × a + c_rr × mass × G) × max(v, 0.5)`; choose the nearest power bin.
   - This drives off smoothly, coasts when possible, and slows down early to save energy. This is the driving style the network learns.
6. **Noise** (only during sample generation). If `noise > 0`, each operation has this probability of being executed using an adjacent bin (steering or power bin ±1). Store the operation actually executed in `ops_exec`, and the expert's intended operation in `ops_label`.
7. **Termination.** After each operation, check for collision and return `None` if one occurs; if arrived, append `[END]` to `ops_label` and return; if more than 200 operations have been used, return `None`.

### Driving Samples `MotionBatch`

For each sample, set a seed, build a lot and vehicle, and give the expert a randomly selected empty bay. If it fails, try another empty bay in the same lot, up to 3 attempts. Half the samples use `noise = 0`, and the other half use `noise = 0.15`. Generate about 4,000 samples using multiprocessing.

If the expert uses K operations:

| Field | Shape | Contents |
| --- | --- | --- |
| `photo` | (N, 3, 160, 256) uint8 | Image at the start; target bay is green |
| `physics` | (N, 10) float32 | See Section 7 |
| `tokens_in` | (N, 201) int64 | `[BOS]`, executed `op_1 … op_K`, then 83 |
| `tokens_out` | (N, 201) int64 | Expert `op_1 … op_K`, `[END]`, then −100 (excluded from loss) |
| `states` | (N, 201, 6) float32 | At position t: state features after the first t operations, i.e. where the vehicle is when predicting `tokens_out[t]` |
| `energy9` | (N, 201, 9) float32 | At position t: energy for each of nine power levels from that state, divided by `p_ref × DT_OP`; 0 at the `[END]` position |
| `length` | (N,) int64 | K + 1, including `[END]` |
| `seed`, `bay_index` | (N,) int64 | Reconstruct the lot, vehicle, and target |
| `expert_energy` | (N,) float32 | Expert's total sequence energy, J |
| `noisy` | (N,) bool | Whether noise was applied |

Store photos separately in `data/motion_photo.npy`; load them with `np.load(..., mmap_mode="r")`. 4,000 uint8 images take about 0.5 GB; as float32 they would take 2 GB. Store the remaining fields in `data/motion.npz`.

### Bay-Selection Samples `SelectBatch`

For each lot, set a seed, build a lot and vehicle, and render one starting image without any green bay. Take the 6 empty bays with the lowest Dijkstra cost (cost is measured at a point on the aisle centerline in front of each bay), have the expert drive to each once without noise, and record total energy; mark bays the expert cannot enter as infinity. If all 6 are unreachable, try the next 6, up to 18; if none are reachable, discard the lot. The label is the bay with the lowest energy. Generate samples for about 3,000 lots using multiprocessing.

| Field | Shape | Contents |
| --- | --- | --- |
| `photo` | (N, 3, 160, 256) uint8 | Starting image, no green bay |
| `physics` | (N, 10) float32 | See Section 7 |
| `bay_feat` | (N, 96, 4) float32 | `[cx/70, cy/40, cos(entry_heading), sin(entry_heading)]` |
| `bay_patch` | (N, 96) int64 | Patch containing bay center: `(row // 16) * 16 + col // 16`, values 0–159 |
| `mask` | (N, 96) float32 | 1 for empty bays; 0 for occupied and padded slots |
| `cost` | (N, 96) float32 | Total expert driving energy; infinity if not tried or not enterable |
| `label` | (N,) int64 | Index of the lowest-energy bay |
| `seed` | (N,) int64 | Reconstruct the lot and vehicle |

Acceptance: deliver the M2 success-rate report; make GIFs of 20 randomly selected samples and manually check that routes look reasonable; for samples without noise, `tokens_in[1:K+1]` must exactly match `tokens_out[0:K]`.

Do not modify network weights.

## 12. Module 4: Top-Down View (A)

Rasterize the geometry into a fixed-size array. The image for people and the image read by the network come from the same `render` call.

```text
render(lot, vehicle, state, bay_index=None) -> photo     # (3, 160, 256) uint8
save_png(photo, path, upscale=4)
animate(lot, vehicle, states, bay_index, path)           # GIF
```

Use the same scale for all lots. Pixel coordinates:

```text
col = floor(MARGIN + x * SCALE)                # 0–255
row = floor(IMG_H - MARGIN - y * SCALE)        # 0–159; larger y is higher up
World coordinates at pixel center: x = (col + 0.5 - MARGIN) / SCALE, y = (IMG_H - MARGIN - row - 0.5) / SCALE
```

A 70 × 40 meter lot occupies 245 × 140 pixels; smaller lots sit in the lower-left corner, with the rest of the image filled with the outside-lot color.

Draw colors (RGB 0–255) in this order; later items cover earlier items:

```text
outside lot   (64, 64, 64)
ground        (255, 255, 255)
empty bay     (70, 110, 230)    inset 0.3 m on all four sides, leaving white lines between adjacent bays
occupied bay  (245, 150, 40)
target        (40, 180, 70)     draw only if bay_index is not None
obstacle      (0, 0, 0)
wall          (128, 128, 128)   1 pixel wide at the lot boundary, with gaps at entrances and exits
rear half     (220, 40, 40)
front half    (130, 0, 0)
```

Rasterize directly with numpy: first calculate the world coordinates at each pixel center; use inequalities for rectangles, distance for circles, and projections along the vehicle axle direction for the vehicle body. Do not use antialiasing; the image must contain only the colors above. Use Matplotlib only to save upscaled PNGs and GIFs. Do not draw arrows, front-wheel marks, speed lines, text, or axes; do not draw `bearing_deg`.

When `bay_index` is `None`, the image is for the bay-selection network; when an index is given, it is for the driving network and for people to see the selected result. During execution, an image may be drawn at each step for people, but these images are not sent back to the network.

Acceptance: on a known lot, the pixel at the bay center has the corresponding color and the pixel at the vehicle's front is dark red; drawing one image takes no more than 20 ms.

Do not choose bays or operations.

## 13. Module 5: Driving Network (C)

Write an operation sequence from the starting image and select the best sequence at deployment. Do not reselect the bay.

```text
train_drive(motion_npz) -> save models/drive.pt
generate(lot, vehicle, bay_index, n=1) -> list[Rollout]   # first greedy, rest sampled at temperature 1.0
drive(lot, vehicle, bay_index, n=16) -> Rollout            # call generate, then select the best
```

`Rollout` contains `ops` (ending with `[END]` or containing 200 operations), `states`, `energy` (J), `arrived`, and `collided`.

### Architecture

```text
photo (B,3,160,256) / 255 → split into 160 patches (10 rows × 16 columns, row-major), each 16·16·3 = 768 → linear 128 → (B,160,128)
prepend a class vector; map physics (B,10) linearly to 128 dimensions and add it to the class vector; add 161 learnable positional encodings → (B,161,128)
4-layer encoder: 4-head self-attention, feed-forward 128→512→128, pre-LayerNorm → memory (B,161,128)
Encode each starting image once.

Input at decoder position t = token embedding(tokens_in[t]) + positional encoding[t] + linear(states[t], 6→128)
  token embedding has 84 IDs; 83 is padding; 201 positional encodings
4-layer decoder: causal self-attention, cross-attention to memory, feed-forward 128→512→128
output linear 128→82 → (B,201,82)
```

About 2.02 million parameters.

### Training

Use teacher forcing: feed the entire expert sequence in one forward pass. The causal mask allows position t to see only `[BOS]`, the first t executed operations, and their corresponding states; the target is `tokens_out[t]`. The vehicle does not actually need to drive, and the network's own predictions are not fed back during training.

Calculate loss at every position where `tokens_out ≠ −100`:

```text
p = softmax(logits[t])                              # 82 classes
E_i = energy9[t, power_bin(i)]                      # energy for the power bin of operation token i (0–80)
E_expert = energy9[t, power_bin(tokens_out[t])]
L_energy[t] = sum_{i=0..80} p_i * max(0, E_i - E_expert)
L = cross_entropy + 0.1 * L_energy                  # cross-entropy only at the [END] position
```

Cross-entropy pulls probability toward the expert's bin; the energy term only penalizes bins that consume more energy than the expert at this step. The energy values for the power bins now differ (at 1 m/s for a 1.1-ton petrol vehicle, bins 5–8 are 1058, 1343, 1936, and 3195 J), so this term has a real effect. It does not account for the cost of driving slowly and idling longer, and it will not make the network more efficient than the expert. Total-sequence energy is handled in three ways: the expert already drives efficiently, the 16-candidate selection compares total energy, and bay labels use total energy.

Use Adam, learning rate 3e-4, batch size 16, 30 epochs, gradient clipping at 1.0, and random weight initialization. Split by seed 9:1 into training and validation sets. Record validation cross-entropy each epoch; every 5 epochs, greedily generate and execute on 100 validation seeds and record the arrival rate. Train the bay-selection network after the driving network.

### Generation and Selection

Generation is autoregressive: initially the input consists only of the starting image, `[BOS]`, and the starting state. Execute each token as it is written, then produce the next:

```text
1. Run the decoder with the tokens written so far and each step's state; take the 82 scores at the last position.
2. Choose the maximum greedily or sample at temperature 1.0.
3. If the token is [END], stop.
4. Otherwise, state, e = step(vehicle, state, op); accumulate energy.
5. If collides is true, mark collision and stop.
6. Append the new state's features to the input for the next step.
Stop after 200 operations as well. At termination, use arrived to determine arrival.
```

Do not render a new image during generation. This loop corresponds to `DriveToBay` in Part 1: ObserveState (state derived by `step`) → ChooseAction (next token) → UpdatePose (`step`) → CheckCollision → CheckArrival.

`drive` encodes the starting image once and generates 16 sequences together. Among sequences that arrive without collision, select the one with the lowest energy. If none do, return sequence 0 and mark it as a failure. Expected runtime on this machine is about 4 seconds.

Optional switch (off by default): also add the target bay's position relative to the vehicle, `[dx/10, dy/10, cos dθ, sin dθ]` in the vehicle body coordinate system, to each step's input. Turn this on only if validation arrival rate is low.

### Acceptance

Report three items:

1. Validation cross-entropy decreases; the `[END]` position is within a few operations of the expert's.
2. Greedy single-sequence arrival and collision rates on the fixed test set.
3. Best-of-16 arrival and collision rates, and energy relative to the expert.

Failure to meet items 2 or 3 does not mean training is implemented incorrectly. Inspect the failed-run GIFs first.

Do not reselect the bay or execute sequences sampled by the network during training.

## 14. Module 6: Bay-Selection Network (C)

Select an index among empty bays; do not write operations.

```text
train_select(select_npz) -> save models/select.pt
select_bay(lot, vehicle) -> bay_index
```

Architecture:

```text
ViT with the same encoder architecture as Module 5; initialize from drive.pt encoder weights and save separately afterward
photo + physics → (B,161,128); drop the class vector → patch features (B,160,128)
For bay b: take the feature for its patch (128 dimensions), concatenate bay_feat (4 dimensions) and physics (10 dimensions), 142 total
       → 142→128→64→1 (ReLU) → score
Set scores at mask-0 positions to −1e9; apply softmax over 96 positions
select_bay returns the empty bay with the highest score
```

Coordinates and heading allow two bays in the same patch to receive different scores.

Use soft labels for the loss:

```text
q_b ∝ exp(−(cost_b − cost_min) / (0.05 × cost_min))     q_b = 0 for bays where cost is inf
L = −sum_b q_b · log p_b
```

Bays whose energy differs by only a few percent get similar weights, rather than being treated as entirely wrong because of a 1% difference. Ordinary cross-entropy using only `label` can be used as a comparison.

Encoder learning rate 1e-4, scoring layers 3e-4, batch size 32, 20 epochs.

Acceptance:

1. Agreement rate with expert labels.
2. Energy regret: on the fixed test set, have the expert drive to the bay chosen by the network and compute the mean of `E_selected / E_optimal − 1`.
3. Proportion of selections that are not enterable.

Confusing adjacent bays is acceptable; the main concern is whether regret is small.

Do not write operation sequences.

## 15. Module 7: Orchestration and Result Reporting (C)

Corresponds to Part 1's `IndoorParkingSystem` and `ReportResult`.

```text
run_once(seed=None, n=16, gif=None) -> dict
make_report(vehicle, rollout) -> dict
evaluate(seeds) -> evaluation table
```

`run_once` performs one run in the order in Section 3. `make_report` returns whether the vehicle arrived, whether it collided, elapsed time (number of operations × 0.2 seconds), total energy (kJ) and the idle/accessory portion (`p_aux × elapsed time`), and driving distance. `evaluate` outputs the table in Section 16 on the fixed test set.

## 16. Evaluation and Fixed Test Set

Fixed test set: seeds 900000–900199, representing 200 lots and vehicles, never used for training. For each seed, have the bay-selection network choose a bay and the driving module drive to it; then have the expert drive to the same bay as a baseline.

| Subject | Metrics |
| --- | --- |
| Expert | Success rate (separately for small, medium, and large vehicles), average energy, average number of operations |
| Driving, one greedy sequence | Arrival rate, collision rate, energy relative to expert |
| Driving, best of 16 | Arrival rate, collision rate, energy relative to expert |
| Bay selection | Agreement with expert labels, average regret, proportion of selections that are not enterable |
| Overall | Arrival rate, average time, average energy (separately for electric and petrol vehicles) |

Use this table to compare different training versions.

## 17. Differences from Part 1

Module mapping: `BuildCarPark` is Module 1; `BuildVehicle` is Module 2; `SelectBay` is Module 6; `DriveToBay` is Module 5 plus shared functions; `IndoorParkingSystem` and `ReportResult` are Module 7. Module 3 (samples) and Module 4 (top-down view) support training and visualization and do not appear in Part 1's architecture diagram.

Document the following differences from Part 1 in subsequent documentation:

1. **Observation method.** Part 1's ObserveState reads the current pose and nearby obstacles at every step. In the implementation, the full-floor top-down image is observed once at the start; each subsequent state is inferred by `step` from the known map, with no new image. The loop structure remains ObserveState → ChooseAction → UpdatePose → CheckCollision → CheckArrival. Rationale: the project assumes the full-floor plan is known before driving; the simulation is deterministic, so the inferred state is the true state.
2. **ChooseAction output.** Part 1 specifies “steering angle and speed.” The implementation uses one operation token containing a tire-bearing increment (added to the previous value) and engine power, lasting 0.2 seconds; the full sequence ends with `[END]`. Rationale: power directly determines energy, and increments correspond to continuous steering-wheel movement.
3. **Validation before execution.** The implementation generates 16 sequences at once, simulates them on the known map, then executes the one that arrives with the lowest energy. Part 1 does not include this step.
4. **Driving over empty bays is allowed.** Part 1 says the vehicle cannot intersect non-target bays. The implementation only prohibits walls, obstacles, and occupied bays. Rationale: with nose-in-only parking, the swing-out before entering often crosses adjacent empty bays; calculations show that medium and large vehicles require aisles 7.6–9.8 meters wide when cars are parked on both sides.
5. **Bay-selection criterion.** Part 1 says “heavier vehicles are directed to bays requiring less travel.” The implementation selects for each vehicle the enterable bay with the lowest total energy based on the expert's actual drive. Mass contributes to energy; dimensions and turning radius determine enterability; powertrain type determines efficiency and idle power. With only one vehicle at a time, the most energy-efficient bay is often simply the nearest enterable bay, so “heavier vehicles park closer” will not necessarily occur in every lot.
6. **How bays are evaluated during training.** Part 1 says candidate bays can be evaluated using routes produced by the driving module. The implementation evaluates them using routes from the expert driver; the expert and driving network use the same `step`. The trained driving network is only used at deployment.
7. **No reversing.** The vehicle can only move forward and must park nose-in. Part 1's problem definition mentions the time and energy costs of reversing; this system does not support reversing.
8. **Starting point.** The rear of the vehicle is just inside the entrance line, with the entire vehicle inside the lot. The original module description placed the front line at the entrance.
9. **Result reporting.** Keep `ReportResult`, implemented by Module 7. Energy calculations use efficiency, regeneration, and idle power according to powertrain type, drawing on the power curve and cylinder count specified in Part 1.

## 18. Risks and Alternatives

| Risk | What to check first | Alternative |
| --- | --- | --- |
| Low expert success rate (M2 below about 40%) | Whether failures occur during parking entry due to collision, timeout, or an unworkable route | Widen aisles to 8.5–9 m and bays to 3 m; use a two-part approach (“swing out, then turn in”); switch to Hybrid A* (search over position and heading, generating arcs with `step`); change to 60-degree angled bays, which require only a 60-degree nose-in turn; consider supporting reversing only as a last resort |
| Low greedy arrival rate for driving network | Failed-run GIFs: does it deviate at the start or during parking entry? | Enable target-relative-position input; increase the proportion of noisy samples; increase samples to 10,000–20,000; increase the number of candidates to 32 |
| Bay-selection network cannot distinguish adjacent bays | Regret | Add a “bay query cross-attention to patches” layer before scoring |
| Generation too slow | Time per step | Add key-value caching to the decoder; reduce the number of candidates |
| CPU training too slow | Time per training step | Reduce epochs; use a university GPU or Colab |