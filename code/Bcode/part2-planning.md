# Plan: Write the Bcode Program Introduction Document

## Goal
Write an individual submission document introducing the parking-simulation program and explaining the Bcode module. Exclude the video section. Follow the submission template and rubric, with particular care to provide a verifiable test plan rather than unsupported claims.

## Recommended document structure
1. **Cover details** — complete System/Application, Module Name, Name & ID, Due date, and Teacher.
2. **Program introduction** — summarize the 2D parking simulation and its workflow from `README.md`: scene/vehicle setup, parking reachability and driving, energy-based bay selection, and (briefly) how the full application fits together. Distinguish the Bcode expert planner/data-generation role from neural-network training and the wider GUI.
3. **Module scope and inputs/outputs** — identify Bcode as the submitted module; explain its environment callback dependency on Acode; describe inputs (lot, vehicle, initial state, target/callbacks or seeded sample-generation settings) and outputs (executed parking episode, evaluation report, or generated datasets).
4. **Code organization and operation** — summarize `common.py`, `vehicle.py`, `kinematics.py`, `planning.py`, `expert.py`, `samples.py`, `integration.py`, and `evaluate.py`. Trace one short flow: initialize dependencies/scene → generate vehicle → plan and execute a collision-checked route → return an episode or report.
5. **Programming concepts and maintainability** — point to concrete examples in the submitted module that demonstrate input, collections, a parameterized student-developed function, sequencing, selection, iteration, a call to that function, and output. Use meaningful identifiers/comments as evidence. Acknowledge code authored by others where applicable; describe only the student's own contribution accurately.
6. **Program code** — include the required code in the template or explain exactly which Bcode files form the submitted module, following the teacher's preferred submission format.
7. **Test plan and results** — include a table with test purpose, test data/setup, expected result, and actual outcome. Add pass/fail and evidence (console output, saved report, or captured state) for clarity.
8. **Limitations / conclusion** — briefly note that Bcode uses environment callbacks supplied by Acode and that a successful route-planning check is not equivalent to evaluating trained neural-network performance.

## Testing section: recommended cases

| Scenario | Purpose and test data | Expected result | Actual outcome |
|---|---|---|---|
| 1. Valid parking route | Use a small deterministic lot with a reachable empty bay, a valid vehicle and start state, and controlled `ExpertDependencies` callbacks. Run `expert_drive`. | Returns an `Episode`; the route reaches the target, operations terminate with `END`, no transition collision is reported, and energy is finite/non-negative. | Record returned result, arrival/collision observation, energy, and pass/fail. |
| 2. Invalid or blocked start | Use a controlled setup where the initial state collides with an obstacle (or use a target known to be unreachable). Enable the `diagnostics` mapping. | Returns `None`; diagnostics report the corresponding reason (`initial_collision` or `unreachable_start`); no successful episode is claimed. | Record actual return value, diagnostic reason, and pass/fail. |
| 3. Motion-step behavior | Call `kinematics.step` with a valid state, vehicle, and known operation, first without and then with trace enabled. | State changes according to the operation; energy is valid; trace contains motion segments suitable for swept-collision checking. | Record input operation, relevant before/after state and energy, trace result, and pass/fail. |
| 4. Seeded evaluation (optional) | Run `evaluate_expert` on a small fixed seed range with the same dependency callbacks and settings. | Produces a report with counts consistent with the attempted seeds; repeated runs under identical deterministic setup agree. | Record seed range, counts/report path, repeatability observation, and pass/fail. |

No dedicated Bcode test files were found, so describe checks accurately as manual or integration tests unless automated test cases are added. Do not fill the actual-outcome column with expected behavior: execute the checks first, then record observed results. Keep model-validation metrics from the README separate from these Bcode functional checks; neural-network accuracy or selection metrics are not substitutes for demonstrating route execution, collision handling, and failure behavior.

## Key files to consult while writing
- `README.md` — project introduction and validation context.
- `part2/2_Project Part 2 Submission Document.docx` — required submission fields and sections.
- `part2/2_Requirements for Code and Video.docx` — code/content criteria; omit video-specific material.
- `part2/2_Project Part 2 Rubric.docx` — maintainability and test-plan criteria.
- `code/Bcode/common.py`, `kinematics.py`, `planning.py`, `expert.py`, `integration.py`, and `evaluate.py` — examples and behavior to cite.

## Verification before submission
- Confirm every required template field and non-video rubric requirement is addressed.
- Check that claims about code features are supported by the cited Bcode implementation and distinguish Bcode from the larger application.
- Run at least two test scenarios and populate actual outcomes with observed results; include clear test data and expected/actual results for each.
- Check spelling, module/file names, code ownership acknowledgments, and consistency between described behavior and recorded test evidence.
