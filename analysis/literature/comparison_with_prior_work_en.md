# Does robotics pretraining reduce demonstration requirements?

Under the project's training-time budget, neither pretrained vision–language–action policy showed a consistent advantage at the lowest demonstration budget. ACT benefited most from additional demonstrations. This comparison informs policy selection under resource constraints. It does not identify the causal effect of pretraining.

## Evaluation and provenance

We used the frozen results documented in `weekly_progress_2026-12-15.md` and `results/S5_frame0_fix.md` §12. During reset, a second position assignment left derived simulator quantities stale. The evaluator called `mj_forward` and regenerated the initial observation without advancing time. Checkpoints and initial positions were retained (`report_draft_A.md` §1). The main analysis excludes earlier evaluations and extended training runs.

N denotes demonstrations per task. Entries report successes (percentage) across 10 tasks, 20 episodes per task and three training seeds (1000–1002), yielding 600 evaluations per cell. We aggregated the first three model identifiers in `results/S5_runs.csv` by N and verified the all rows in `results/B_state/S5/summary.csv` against task counts for the state baseline. Changes are percentage points calculated from counts.

|Model ID|N = 10|N = 25|N = 50|Δ 10→50 (pp)|
|---|---:|---:|---:|---:|
|act_f0fix|338 (56.33%)|459 (76.50%)|492 (82.00%)|+25.67|
|smolvla_f0fix|330 (55.00%)|348 (58.00%)|364 (60.67%)|+5.67|
|xvla_f0fix|334 (55.67%)|329 (54.83%)|340 (56.67%)|+1.00|
|mlp_multi_f0fix|408 (68.00%)|454 (75.67%)|475 (79.17%)|+11.17|

The multitask MLP observes explicit goal coordinates. At N = 50, ACT recorded 17 more successes overall, yet assembly alone contributed a margin of 47 (55 versus 8 of 60). The MLP led by 30 successes across the remaining tasks (`results/B_state/REPORT.md`, `results/B_state/S5/summary.csv`). Task weighting can therefore reverse the ranking.

## Comparison with published evaluations

|Model|Benchmark|Score|PDF|
|---|---|---:|---|
|ACT|Cube Transfer / Insertion (human demos)|50% / 20%|ACT_2023.pdf p. 8, Table I|
|SmolVLA 0.45B|Meta-World / LIBERO|57.3% / 87.3%|SmolVLA_2025.pdf p. 11, Table 2|
|X-VLA 0.9B|LIBERO / RoboTwin-2.0 Easy / Hard|98.1% / 70.0% / 39.0%|X-VLA_2025.pdf p. 9, Table 2|

The [extracted results](literature_comparison.csv) separate task endpoints and benchmark averages. ACT originally combined overlapping predictions for bimanual control and distinguished scripted from human demonstrations (ACT, pp. 4–5, 8). Our implementation uses one camera and a four-dimensional state. Its ResNet18 backbone inherits ImageNet weights, while the remaining policy parameters are randomly initialized. SmolVLA and X-VLA additionally receive language instructions and load `lerobot/smolvla_base` and `lerobot/xvla-base`, respectively (`report_draft_A.md`, Table 2).

X-VLA reports no corresponding Meta-World result. Even on LIBERO, SmolVLA inherits only VLM weights in simulation, whereas X-VLA draws on approximately 290K robot episodes and uses a different adaptation schedule (SmolVLA, pp. 10–11, Table 2, X-VLA, pp. 8 and 28, Table 9). The published gap cannot isolate the contribution of soft prompts.

### The closest comparison: SmolVLA on Meta-World

The MT50 experiment used 50 demonstrations per task across 50 tasks (2,500 episodes), with 10 binary completion trials per task. The 0.45B model scored 82.5%, 41.8%, 45.0% and 60.0% across Easy, Medium, Hard and Very Hard, respectively (SmolVLA_2025.pdf, pp. 8 and 11, Table 2). The reported 57.3% is consistent with an unweighted mean of the displayed strata. Exact task counts cannot be recovered from that average. At the same per-task budget, our subset contains 500 demonstrations and yields 60.67%, approximately 3.37 percentage points higher (project table above). Without matched tasks and aggregation weights, this difference provides no evidence of superior performance.

The published simulation policy replanned after every action and trained for 100,000 updates with batch size 64 without robotics pretraining. Our policy retained the pretrained action expert, trained for 20,000 updates with batch size 16 and executed 50 actions before observing again (SmolVLA, pp. 10–11, Table 2, `report_draft_A.md`, Table 2). Longer open-loop execution may delay corrective feedback. The simultaneous changes in task composition and control frequency prevent attribution to either factor.

## Sample efficiency and uncertainty

At an illustrative 75% target, ACT and the multitask MLP first crossed the threshold at N = 25 among the tested budgets. Neither VLA reached it by N = 50 (project table). These observations bound performance at the sampled budgets without identifying the minimum required dataset size. At N = 10, the image policies differed by at most eight successes in 600 evaluations. Such proximity does not establish equivalence.

The corrected action-expert ablation retains the SmolVLA backbone and varies expert initialization. Counts below come from smolvla_f0fix and smolvla_noexpert_f0fix in `results/S5_runs.csv`, cross-checked against `results/S_summary.md` §1.

|N|Pretrained / random successes (each out of 600)|Gain (pp)|Gain by seed (pp)|
|---|---|---:|---|
|10|330 / 312|+3.00|+1.5, +2.0, +5.5|
|50|364 / 359|+0.83|−2.5, 0, +5.0|

All seeds favored pretraining at the lower budget. The direction varied at the higher budget. Three training seeds reused the same 200 initial positions (`report_draft_A.md` §4). The 600 evaluations cannot serve as independent training replicates. The pattern suggests a modest benefit but provides limited evidence for an interaction with dataset size. On SO100, pretraining increased the multitask mean from 51.7% to 78.3% under partial credit (SmolVLA, pp. 8 and 12, Table 5). This outcome measures a different criterion from binary task completion.

Under approximately matched training time, ACT, SmolVLA and X-VLA processed 784,000, 320,000 and 144,000 samples and executed chunks of 100, 50 and 30 actions, respectively. SmolVLA froze its VLM while X-VLA updated all parameters. Smaller subsets inherited normalization statistics from all 500 episodes, including nine unsuccessful demonstrations (`report_draft_A.md` §4 and Table 2). Repeated sample exposure and unique demonstrations are distinct resources. A stronger design would vary initialization within each architecture, match tasks and replanning frequency, compare time-matched and update-matched budgets separately, estimate normalization statistics within each subset and replicate across additional training seeds and independent test positions.
