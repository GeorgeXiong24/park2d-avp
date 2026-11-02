# Park2D Parking Workbench

[English](README.md) | [Chinese](README_zh.md)

A 2D parking simulation with sample generation, neural training, energy-based bay selection, and sequential multi-vehicle demonstrations.

The driving model predicts target-bay reachability and generates actions. The selection model ranks successful bays by energy; it has no reachability classifier. Interface text, messages, and code remain English. Deployment instructions are available in English and Chinese.

## 1. Install and launch

This code distribution supports CPU, NVIDIA CUDA, and Intel XPU. Its requirements install PyTorch 2.10.0+xpu for Windows x64 / Python 3.13; the XPU build also runs on CPU. Tkinter/ttk is included in standard Windows Python. Qt is not required.

From this directory:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe GUI.py
```

If dependencies are already installed in your current Python environment:

```powershell
python GUI.py
```

A machine-specific Shapely copy is available in Ccode/.deps. Install requirements when using another machine or Python version. For NVIDIA deployment, install a CUDA build of PyTorch 2.10 in a separate environment instead of the XPU build; the same model checkpoint can be loaded on that device.

### Intel Arc XPU

This code directory contains the latest synchronized CUDA/XPU experiment code. From this directory, you can reuse an existing environment with ..\code_experiment_xpu\.venv\Scripts\python.exe .\GUI.py (XPU/CPU) or ..\code_experiment_cuda\.venv\Scripts\python.exe .\GUI.py (CUDA/CPU). The local requirements.txt retains the XPU default. Existing datasets and checkpoints remain in their original directories and can be selected with Browse. Select xpu in the Device field on Driving, Selection, and Demo. The default remains cpu. CLI training and labeling accept --device xpu. An unavailable accelerator produces an explicit error instead of silently switching devices. Without an explicit device, training prefers CUDA, then XPU, then CPU; AVP_DEVICE can override that automatic choice.

Verify the installed build with:

```powershell
.\.venv\Scripts\python.exe -c "import torch; print(torch.__version__); print(torch.xpu.is_available()); print(torch.xpu.get_device_name(0) if torch.xpu.is_available() else 'XPU unavailable')"
```

For PyTorch 2.10, Intel lists Windows graphics driver 32.0.101.8331 or newer. See the [Intel prerequisites](https://www.intel.com/content/www/us/en/developer/articles/tool/pytorch-prerequisites-for-intel-gpu/2-10.html) and [PyTorch XPU guide](https://docs.pytorch.org/docs/2.10/notes/get_start_xpu.html). This project does not install or change the system graphics driver.

The neural networks run on the selected device; geometry, expert planning, rendering, and vehicle simulation remain CPU work. Start with FP32 and small batches. XPU checkpoint tensors are saved on CPU, including optimizer state. CPU and active-accelerator RNG states are restored for same-task resume. Cross-device training need not reproduce bit-identical numbers. Simulation temporarily saves/restores the active device RNG, and it retains policy/environment checks.

Choose cpu, xpu, or cuda before each training or deployment task, provided that device is available. Device controls are locked while a GUI task runs. To switch a training task, use Stop safely, wait for completion, select the new device, enable weight loading, and choose the latest numbered checkpoint. Continue with the same dataset to restore optimizer state; changes in dataset or training stage start a new training context. Incomplete epochs are repeated. Selection prediction moves both its model and inputs to the requested device; when it also invokes driving reachability, that model moves too. The expert-only demo always uses CPU, regardless of the Device field. Switching only the compute device does not change the environment identity; data and weight compatibility still depends on the collision/layout rules below.

Close an older running window and reopen GUI.py to load updated code. Windows-provided file-dialog controls follow the operating-system language.

### Windows Tcl/Tk startup errors

If startup reports `Can't find a usable init.tcl`, the Python installation may contain Tcl/Tk scripts outside its automatic search path. The GUI now checks the active Python installation's `tcl/tcl<version>/init.tcl` and `tcl/tk<version>/tk.tcl` before opening the window. This also works from a virtual environment; no machine-specific paths are stored in the project.

If these files are absent, repair the base Python installation with the **tcl/tk and IDLE** component enabled. Installing a package named `tk` with pip does not repair Python's Tcl/Tk runtime. Explicit `TCL_LIBRARY` and `TK_LIBRARY` environment settings are respected; remove obsolete settings before retrying. To check the active interpreter independently, run `python -m tkinter` (this standalone command does not use the project's automatic discovery).

## 2. GUI workflow

Collision validation now uses version 2: each action retains both 0.1-second physics arcs, and collision checks conservatively cover the swept vehicle body between their endpoints. Motion integration, energy accounting, the 300-action budget, and the unrestricted final parking heading are unchanged. Layout version remains 2. This is a real simulation-rule change: existing datasets and weights are retained, but old motion datasets must be regenerated/revalidated, raw scenes regenerated into a new directory, and simulation labels, driving reachability, and selection retrained under the new environment. Compatible old driving weights may initialize motion fine-tuning; do not reuse old reachability/energy labels as current results.

Neural Demo, command-line run, and final evaluation now reject incompatible deployment conditions before planning. Both reachability and energy-selection labels must match the loaded motion policy, current environment, candidate count, operation budget, and the greedy-plus-temperature-1 sampling strategy. A mismatch reports the settings used for training; select those settings or regenerate labels and retrain the affected stages. Expert-only Demo needs no neural calibration, but an optional expert selection model must match the current expert and its fixed 300-operation budget. Device selection remains independent of these checks.

The right panel uses separate resizable grid areas for scene preview and statistics. At the minimum window size, training curves and the scrollable energy table retain space; curve coordinates use the real canvas dimensions rather than an assumed minimum height.

The tabs are Motion data, Scenes, Driving, Selection, and Demo. The right panel shows the current scene, matching vehicle parameters, split counts, and training curves. Progress and errors appear below. Computation runs in a separate process, keeping the window responsive.

An epoch traverses the eligible training split once; validation rows are excluded from gradient updates. Batch size controls samples per optimizer update. Rows per save controls sample-generation shards, independently of training: weights are saved after each completed epoch and validation. Driving motion uses expert action sequences; reachability uses success/failure results from the frozen driving policy. The same raw scenes can provide reachability and selection labels.

Layouts use version 2: reserve entrance clearance and the circulation skeleton, generate 2-4 large rectangular/circular building structures, arrange complete bays with clearance around them, then place 1-4 smaller obstacles inside aisles. Small obstacles are not inserted between bays. The end connectors remain clear; aisle obstacles can change detours, turning room, and vehicle-specific success. Geometry alone is not a reachability label. Expert failure means no successful trajectory was found within its search and 300-operation budget, not proof of physical impossibility.

After this layout update, create new motion and scene directories, regenerate teacher labels, fine-tune/train motion, then recalibrate driving reachability and retrain/transfer selection on matching labels. Old files are retained. Datasets from the old environment cannot be resumed or silently used for current motion training. Old compatible driving weights can initialize training; their old reachability calibration and selection deployment status are invalidated by the environment fingerprint. The same seed reproduces a lot only within the same generator version. Existing GUI data generation, preview, and demo use the updated generator automatically.

### Motion data

Set successful sample count, rows per save, worker count, starting seed, and output parent, then choose Generate motion data.

Each sample includes a target-marked overhead image, possibly occupied surrounding bays, 18 vehicle features, expert actions, stepwise states, and energy supervision. Clean and noisy demonstrations are included. Start with about 20 samples to check generation before scaling up.

Every new run creates training_datasets/motion_TIMESTAMP_ID. Use Resume directory to continue an incomplete task. The manifest fixes its original count and seeds; committed batches are retained.

### Scenes

Defaults are 1000 independent lots with 3 vehicles per lot: 3000 rows, typically 900 training layouts and 100 validation layouts. Prefer increasing the number of lots before adding many vehicles to a small set of layouts. Dataset inspection shows both row and distinct-layout counts. Lot geometry is generated once per lot and reused; each vehicle still has its own parameters, image, and seed.

Generate parking lots and choose Vehicles per lot. Every configuration stores a fresh rendering of the matching body, full lot geometry, vehicle parameters, bay features, and occupancy, without a marked target.

Scenes are saved in a new scenes_TIMESTAMP_ID directory. No model is needed at this stage. The same raw scenes can later be labeled by different teachers. All vehicles sharing a parking lot stay together in training or validation.

### Driving

One driving checkpoint includes motion generation and reachability. Training stage choices are:

- Motion + reachability: train motion, freeze the validation-best policy, simulate scenes, then train only its reachability head.
- Motion only: train actions first and calibrate reachability later.
- Reachability only: load existing trained driving motion weights and choose matching scenes or labels.

Select Motion dataset and, when needed, Reachability scenes / labels. Enable Load driving weights explicitly to resume; a path left in the field without enabling loading is ignored. Set epochs, batch sizes, candidates, operation limit, device, seed, and output parent.

Default stage outputs:

```text
Ccode/models/drive/
  drive_YYYYMMDD_HHMMSS_ID/
    motion/
      drive_000001.pt
      drive_best.pt
      drive_split.json
      drive_history.jsonl
    reach/
      drive_000001.pt
      drive_best.pt
      drive_split.json
      drive_history.jsonl
```

Reachability training needs successful and failed simulations. An early driver may fail every attempt: motion weights are still saved, but improve driving before recalibration. Never invent positive labels.

### Selection

Choose raw scenes or a completed simulation-label directory, then a teacher:

- Trained driving model: provide driving motion weights. The frozen policy attempts each empty bay, retaining the minimum energy among successful candidates.
- Expert algorithm: no driving weights are needed. The expert planner/controller attempts every empty bay, with up to 300 operations.

Raw scenes are labeled before training. Matching completed labels are reused; incomplete labels resume when the same scenes and teacher are selected. Labels are tied to source dataset, teacher/policy, environment, and budget. Different teachers/settings create separate directories.

Selection learns energy ranking only among scenes with at least two successful bays. Failed and unknown bays are excluded from the ranking softmax. A scene with one successful bay has no ranking comparison. Both training and validation need eligible scenes. All-failed scenes remain available for driving reachability.

The default checkpoint parent is Ccode/models/selection. Each training invocation creates a new selection_TIMESTAMP_ID subdirectory. Enable loading selection weights to resume into another new directory. When changing teachers, explicitly enable parameter transfer; optimizer state resets for the new task.

Expert energy differs from neural driving energy. Before using expert-trained selection with neural driving, transfer/train on labels generated by that neural policy. The runtime rejects unmatched teacher/policy combinations.

### Demo

Choose Expert baseline with both weight fields empty to demonstrate parking without training. It simulates free bays and selects the lowest-energy successful expert result. Matching expert-trained energy-selection weights may also be used.

Neural network mode needs matching driving and selection checkpoints. Driving motion and reachability must both be trained. The selection teacher must match that driving policy.

Vehicles enter sequentially:

1. The front-edge midpoint is aligned with the entrance and the vehicle is stationary.
2. Driving reachability filters empty bays; selection ranks energy.
3. Mark the target while the displayed vehicle remains still.
4. Generate all candidate actions autoregressively, updating virtual states in the background.
5. Play only a fully simulated, successful candidate with minimum energy.
6. Commit occupancy after playback, retain the parked vehicle, and replan for the next one.

Neural bay attempts defaults to 3. The planner tries bays in predicted energy order, stopping at the first bay with a successful trajectory. It chooses the lowest-energy candidate within that bay. Failed plans are discarded before the next bay is marked; the displayed vehicle stays stationary throughout planning. Each bay retains the candidate count, operation budget, and probability threshold used for calibration. Total search is bounded by bay attempts × candidates × operations; it does not lower the threshold to force a result. The CLI equivalent is --bay-attempts.

If all attempted bays fail, the vehicle stays still and no bay is occupied. Expert mode is explicitly a planner baseline, not a neural result. Candidate count, threshold, and Neural bay attempts apply only to neural mode; expert planning tries all free bays with up to 300 operations per bay.

Pause/resume or Space controls playback. Planning may continue during a pause, but occupancy cannot be committed before playback confirmation.

During a demo, the right panel shows an energy table for each vehicle and the total parked energy in kJ and Wh. A Playing (planned) row shows the selected validated trajectory's predicted energy; it enters the total only after playback is confirmed and the vehicle is committed as parked. Failed stationary vehicles contribute zero. Stopping an unfinished playback does not add it to the total; completed rows remain visible. Starting a new demo resets the table and total. Values use net simulated vehicle energy, including drivetrain losses and auxiliary consumption minus regenerative recovery; they exclude computer power and unexecuted candidate plans. The activity log retains per-vehicle values and the final total. The training loss panel returns when training starts.

The panel also shows parking success rate among processed vehicles and mean energy per successfully parked vehicle. With no parked vehicles, mean energy is unavailable. Compare these metrics together: a lower total caused by fewer successful cars does not show improved efficiency. Export report saves JSON or CSV, including per-vehicle and summary results; an interrupted demo exports only confirmed rows and JSON marks it incomplete. CSV separates vehicle and summary row types; exclude the summary when summing vehicle energies. This remains sequential energy ranking for each arriving vehicle, without fleet-wide assignment optimization.

## PPO fine-tuning and model architecture

Recommended order: **Motion only → PPO energy only → Reachability only → Selection**. Motion + reachability remains available for the original supervised workflow.

In Driving, choose **PPO energy only** after completing Motion pretraining. Enable loading driving weights and select a complete **PPO raw scenes** directory. PPO never reads expert actions or calls an expert. Defaults: **episodes / epoch 128**, **passes / rollout 4**, **trajectory batch 2**, **validation episodes 64**, **rollout batch 8**, **learning rate 0.00001**, **min validation success 0.8**. An epoch is a collect/update/validate/save cycle, not a full dataset pass. The sampler visits one vehicle per lot before another round, and visits every usable training row before repeating across epochs. Each new cycle can choose a different free target. All free targets are still possible; failure does not prove physical unreachability.

A separate training-only critic uses decoder hidden states (128 → 64 Tanh → 1). PPO uses clip 0.2, gamma 1, GAE lambda 0.95, value coefficient 0.5, entropy coefficient 0.001, gradient norm 0.5, and early stopping at approximate KL 0.03. Actor and critic update; reachability stays frozen. Reward is now **outcome − net energy / Eref**, where outcome is +2 for successful stopped parking, −2 for collision, and −1 for other failure. Eref is one conservative physical energy upper bound shared by every vehicle in the dataset at the selected operation budget. It is computed from vehicle power, force, efficiency, auxiliary draw and integration step, not from expert actions or outcome labels. Equal joule savings therefore have equal weight across cars; expectation is linear in energy. Energy costs are applied at each step, including failed attempts. The distance potential resets at termination, so its total is a per-start constant. Physics and regenerative accounting are unchanged.

Training and validation remain separated by lot seed. Validation uses the same held-out scene/target pairs and greedy actions every epoch, covering distinct lots before reusing them. Startup evaluates the actual loaded policy, including on resume. The success gate protects both the original same-task baseline and the current run starting success rate, the configured minimum, and at least one success. **Every target successfully parked by the run starting policy must remain successful; their paired mean energy may not increase.** Best uses mean kJ on this fixed population, avoiding changes caused by dropping expensive successes. If startup has no successful targets, the first eligible epoch establishes that population. Overall successful mean energy and paired energy are logged separately, along with a Wilson 95% interval for success rate and lot coverage. Numbered checkpoints are always saved; if no epoch passes both gates, no best is produced and GUI keeps its prior path. Rejected PPO weights can resume training but cannot generate deployment labels, calibrate reachability or deploy. Curves show training/validation returns; PPO loss does not select best. A validation pass does not guarantee unseen-scene performance or global energy optimality.

Each PPO run has its own ppo/ directory inside the GUI driving run (or a standalone ppo_TIMESTAMP_ID directory from CLI/API), with the latest five numbered weights and one qualifying best. Checkpoints include actor, critic, optimizer, RNG, PPO epoch/configuration, original and run-start baselines, paired energy reference targets, per-target validation, and metrics. Identical dataset/settings restore the optimizer, RNG, epoch and history into a new output directory. Changing PPO settings or dataset resets that context. **PPO v2 changes the objective/sampling/validation: a pre-v2 PPO checkpoint transfers weights and critic but starts a new optimizer context.** Existing Motion weights and compatible complete datasets remain reusable. Finish PPO before regenerating policy-bound labels, calibrating reachability, and training selection for the frozen final actor.

```powershell
python -B main.py train-ppo --weights '<pretrained-drive-checkpoint>' --dataset-dir '<raw-scenes-directory>' --epochs 10 --episodes-per-epoch 128 --ppo-updates 4 --batch-size 2 --validation-episodes 64 --rollout-batch 8 --max-ops 300 --min-success-rate 0.8 --device xpu --models-dir Ccode/models/drive
```

Use --device cuda with the separate CUDA environment. Keep dataset and PPO settings identical for continuation. PPO rollout batch controls simultaneous neural inference during collection/validation; it is independent of PPO trajectory batch, which controls gradient-update memory. Reduce rollout batch to 1–4 if inference memory is tight; reduce trajectory batch for training memory. Physics, geometry and collisions remain CPU work. First run 1–2 epochs as a functional check, then raise validation episodes to 128 or cover more held-out lots for a longer run. Reserved final test seeds stay independent. An interrupted Motion checkpoint is a valid continuation point; complete its intended pretraining before judging policy quality or starting expensive PPO.

The complete architecture is:

- **Observation encoder:** target-marked 160×256 RGB image, split into 160 patches of 16×16; a CLS token receives a linear embedding of 18 vehicle features. The 161 tokens use width 128, four Transformer encoder layers, four heads and feed-forward width 512.
- **Driving actor:** four causal Transformer decoder layers of width 128, four heads and feed-forward width 512. Inputs are previous action tokens, positional embeddings and six vehicle-state features per step, with cross-attention to the initial encoded observation. The output has 82 classes: 9 power × 9 steering actions plus END. The actor autoregressively updates virtual state before predicting the next action.
- **PPO critic:** the independent 128 → 64 → 1 value head above, saved only as training metadata. It is not required by deployment and does not share the reachability head's meaning.
- **Driving reachability:** the target-conditioned CLS embedding feeds 128 → 64 ReLU → 1, followed by sigmoid. It estimates success under the frozen actor and a specified candidate/operation/sampling budget. Retraining this head leaves the actor fingerprint unchanged.
- **Energy selection:** a separate instance of the same ViT architecture, initialized from the driver's encoder when starting driver-based selection training. Its parameters subsequently train independently. For each free bay, gather its patch token, concatenate 18 vehicle and 4 bay features (150 total), and score with 150 → 128 → 64 → 1. Soft energy-ranking supervision includes only successful bays, with at least two needed per ranking sample. Reachability classification belongs to the driver.
- **Deployment:** filter free bays with the calibrated driving reachability head, rank energy with the selector, try bounded ranked bays, generate candidate trajectories while the car stays stationary, verify collision/arrival, and play the lowest-energy successful candidate within the first successful ranked bay. Commit occupancy and energy only after playback. Arrival requires the full vehicle body inside the bay and stopped, with no final-heading requirement. Multi-car behavior remains sequential rather than fleet-wide assignment optimization.

## 3. Saving, recovery, and stopping

Every training invocation, including a resume, creates a new timestamp-and-ID directory under Checkpoint parent / --models-dir. GUI driving stages share one drive_TIMESTAMP_ID root with motion and reach subdirectories. CLI/API training creates a separate motion_TIMESTAMP_ID, reach_TIMESTAMP_ID, or selection_TIMESTAMP_ID directory. Existing run directories and their weights are retained.

Every complete epoch saves a checkpoint. Within each run and stage, retain the latest five numbered files plus one separate *_best.pt selected only from epochs completed in that run. A historical best from another run is not copied into the new run. Best files are excluded from rolling cleanup. File numbering restarts at 000001; resumed epoch numbers continue from the loaded weights. The GUI log and training result show the actual output path and update the model fields to the new best checkpoint.

Same-task resume restores optimizer and RNG state into a fresh output directory. Changing data, teacher, or stage starts a new training context. epochs means additional epochs. Use a recent numbered checkpoint to continue the latest saved epoch, or best to restart from that run's best epoch.

Each saved epoch appends metrics to drive_history.jsonl or select_history.jsonl beside its checkpoint series. Resume carries matching dataset, training context, and stage records up to the selected checkpoint epoch into the new history file, preserving curves across successive runs. Keep the history file with the weights; older checkpoints without it still load, but cannot restore earlier curves. Batch progress reports training/validation throughput and approximate time remaining in the current section; generation reports committed rows, and neural planning reports the operation budget step. Estimates exclude later sections and future labeling work.

A missing drive.pt/select.pt path may resolve to the latest numbered checkpoint; it does not automatically select best.

Stop safely uses cooperative cancellation. It may wait for the current expert calculation or batch to finish. Committed samples and complete epoch checkpoints remain; repeat an incomplete epoch. Do not run multiple writers against one resume directory. Stopping playback does not commit an unfinished parking attempt.

## 4. Validation and final testing

Validation samples remain inside the selected dataset directory. Split by scene_seed when present, otherwise seed. Usually seeds divisible by 10 enter validation; small datasets have fallback rules. No parking lot crosses the split, even with different vehicles.

Validation runs without gradient updates after every epoch and before checkpoint saving:

- Driving motion: cross-entropy; best minimizes validation CE.
- Driving reachability: BCE plus accuracy/recall metrics; best minimizes validation BCE.
- Energy selection: ranking loss plus optimal-bay agreement and relative energy regret; best minimizes ranking loss.

The Metric stage selector retains each stage's curves within the current training job. Blue solid lines/square points show training; orange dashed lines/hollow circles show validation, including when the curves overlap or only one epoch exists. Legends show the latest values; unavailable/non-finite values appear as N/A rather than zero. The horizontal axis uses actual epoch numbers when resuming. Driving motion plots the training objective (CE + energy penalty) and validation CE, so these two values have different definitions. Reachability plots training/validation BCE; selection plots training/validation soft-target ranking cross-entropy. Training values average the batches during parameter updates; validation uses the fixed model at the end of the epoch. A nonzero ranking loss can be correct because its target distribution is soft. Curves reset for a new job. Plotting itself does not alter data or weights; collision-rule compatibility is handled separately.

drive_split.json / select_split.json in the checkpoint directory records dataset ID/path and row indices. Selection additionally records energy_train_indices and energy_validation_indices for actual ranking supervision. The window displays both total split counts and energy-eligible counts.

Low loss does not establish closed-loop parking ability or calibrated probabilities. Check arrival, collision, rejection, false-positive, and energy-regret metrics independently. Reserved test seeds 900000–900199 are excluded from training and labeling; use them only after choosing models and settings.

Final evaluation runs the expert independently across all free bays, even when neural reachability rejects every bay. Expert success uses the best successful expert bay; energy ratios compare expert and neural trajectories targeting the same bay. Reachability rejection, failed planning, and successful alternative-bay attempts are reported separately. Evaluation additionally simulates other free bays to measure selection regret; that counterfactual search is outside deployment execution.

## 5. Command-line alternatives

Replace angle-bracket placeholders with actual paths.

```powershell
# Generate motion demonstrations and reusable target-free scenes
python -B training_dataset_gen.py --kind motion --samples 4000 --workers 2
python -B training_dataset_gen.py --kind scenes --lots 1000 --vehicles-per-lot 3

# Train driving motion
python -B main.py train-drive --weights none --dataset-dir '<motion-directory>' --epochs 30 --models-dir Ccode/models/drive/motion

# Label scenes with the frozen driver, then train its reachability head
python -B training_dataset_gen.py --kind selection --source '<scene-directory>' --teacher driver --weights '<motion-best-checkpoint>' --candidates 16 --max-ops 300
python -B main.py calibrate --weights '<motion-best-checkpoint>' --dataset-dir '<driving-label-directory>' --epochs 5 --models-dir Ccode/models/drive/reach

# Train energy-only selection
python -B main.py train-select --teacher driver --drive-weights '<reachability-best-checkpoint>' --weights none --dataset-dir '<driving-label-directory>' --models-dir Ccode/models/selection

# Expert alternative
python -B training_dataset_gen.py --kind selection --source '<scene-directory>' --teacher expert
python -B main.py train-select --teacher expert --weights none --dataset-dir '<expert-label-directory>' --models-dir Ccode/models/expert_selection

# Model execution and independent evaluation
python -B main.py run --seed 3 --candidates 16 --max-ops 300 --threshold 0.5
python -B main.py evaluate --candidates 16 --max-ops 300 --threshold 0.5
```

Use --transfer with an existing selection checkpoint to change teachers explicitly. To resume motion/scene generation, use training_dataset_gen.py --resume '<incomplete-directory>'. Reuse the same raw scenes and teacher to resume teacher labeling.

## 6. Compatibility and limitations

Use this matching experimental source for CPU, XPU, or CUDA deployment. Runtime compatibility metadata preserves the real environment identity across test-only backend removal; later calculation-rule changes still invalidate incompatible calibration and caches.

The operation ceiling and default budget are now 300 per candidate, including expert execution. Motion tensors have 301 positions to include the final END label. Old 200-operation driving checkpoints and 201-position motion samples require regeneration and retraining; old files are retained. The environment fingerprint changes with this upgrade, so regenerate raw scenes and simulation labels, recalibrate driving reachability, and retrain matching selection weights. Existing incompatible generation tasks cannot be resumed across the upgrade.

Vehicle input has 18 features (schema 2). Images are 160x256 at 3 pixels/meter with horizontal origin -6 meters. The front midpoint aligns with the entrance; state (x,y) is still the rear axle midpoint. Observation version is 2.

Old 10-feature, rear-aligned, or older imaging data/weights are rejected. Energy-only selection architecture is version 3; older combined selection/reachability weights require retraining.

Exact source anchors in Ccode/avp/localization_compatibility.json preserve identities across audited non-semantic changes. This performance/progress update preserves the preceding collision-version-2 environment and per-seed scene generator identity: CPU/XPU rollouts and saved scene arrays were checked for equivalence. Pre-swept-collision datasets remain incompatible. Keep this runtime metadata file; edits outside its exact audited hashes invalidate calibration or generation caches normally.

Runtime candidates, operation limits, and sampling are checked against reachability and selection label metadata before neural deployment. Alternative-bay attempts change the number of bays searched, not the per-bay calibrated budget. A success probability describes the selected policy and budget, not a proof of geometric reachability.

Reverse driving, arbitrary starting states, simultaneous moving-vehicle coordination, and fleet-wide assignment optimization are not implemented. Swept-body collision validation is implemented conservatively; parked vehicles occupy an entire bay for planning.

For large runs, measure a small scene set first. Current improvements include batched reachability, shared target-image encodings during labeling, batched token/state device transfers, lot-geometry reuse, teacher-label caching, expert-grid reuse, grouped validation, bounded shards, and process-based tasks. Autoregressive decoding still recomputes its full prefix; decoder key/value caching remains a possible future optimization.

## 7. Project layout

```text
GUI.py                       Window entry point
main.py                      Interactive command-line entry
training_dataset_gen.py      New/resumable sample generation
requirements.txt             Dependencies
README.md                    Deployment and usage guide
README.zh-CN.md              Chinese deployment and usage guide
Acode/                       Lot geometry and rendering
Bcode/                       Vehicles, kinematics, expert, samples
Ccode/avp/                   Models, GUI, background jobs, demo
Ccode/.deps/                 Optional machine-specific dependencies
training_datasets/           Created when generating data
Ccode/models/                Created when saving weights
```

This code directory is synchronized with the latest matching CUDA/XPU experimental runtime, including PPO v2. Existing datasets, weights and local dependencies are retained. Default new outputs are relative to this code directory; select experiment datasets and weights explicitly when reusing them.
