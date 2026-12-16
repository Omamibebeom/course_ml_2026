# Failure case analysis of the reviewed S5 video sample

We inspected time-ordered frames from **62 clips** at 50 demonstrations per task. Of 42 unsuccessful episodes, 35 supported a primary visual diagnosis and seven required further review. Twenty successful episodes served as controls. The distributions below describe classified failures in this sample only. They cannot estimate prevalence across the full 600 evaluations per model.

## Provenance and selection

A recursive scan for MP4, AVI, MOV, MKV and WEBM files identified 1,600 videos. All matched the Drive index and original evaluation records. The pre-fix R and S1 stages contributed 400 and 600 clips respectively. Only the 600 corrected S5 clips entered the sampling frame. ACT and SmolVLA each contributed 300 S5 clips across ten tasks. No X-VLA footage was present. ACT uses an ImageNet-pretrained visual backbone.

Following [the export script](../../train_vla/d_drive_folder.py), we verified task, configuration, filename, one-based episode number, original video path and success flag against the index and the R, S1, S4 and S5 JSON records. We also reconciled S5 task totals with [S5_runs.csv](../../results/S5_runs.csv). Only the first ten of twenty results per task and configuration have video paths. The mapping establishes the exported episode label. It does not independently verify reset ordering across all twenty simulator episodes.

The five target tasks yielded 300 eligible S5 clips. We pooled training seeds 1000–1002 within each model and task, sorted paths, and sampled without replacement using Python random.Random(42), with caps of five failures and two controls per group. The available failure counts fell below five for ACT bin picking (3), ACT assembly (1) and SmolVLA door opening (3). We retained all failures in those groups.

OpenCV decoded each selected clip. We inspected 16 frames per clip including endpoints, the midpoint and additional high-motion frames, then examined denser sequences around unsuccessful interactions. Each failure has a supplementary 12-frame sheet. The timestamps refer to video time at 80 fps. Frame sampling may miss brief contacts. These annotations reflect one visual review without independent inter-rater validation.

## Coding and results

A grasp failure required an attempted pickup without visible sustained transport or clear lift. A drop required visible lift followed by separation and descent. Misalignment described a transported object visibly offset or tilted at the target. Incomplete manipulation required visible progress followed by a stalled, unsuccessful interaction. Each classified episode received one primary label. Failure to reach, incorrect direction, oscillation and other confirmed phenomena received no primary assignments. Ambiguous clips were excluded from the denominator.

|Model|Reviewed|Controls|Failures|Pending|Classified|Grasp failure|Dropped|Misalignment|Incomplete|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|ACT|29|10|19|3|16|5|5|1|5|
|SmolVLA|33|10|23|4|19|10|2|4|3|

Grasp failures accounted for 15/35 (42.86%), incomplete manipulation for 8/35 (22.86%), drops for 7/35 (20.00%) and misalignment for 5/35 (14.29%). SmolVLA contributed 10 grasp failures among 19 classified cases and ACT contributed 5 among 16. Unequal task composition, per-group caps and restricted episode coverage preclude a model-level comparison of underlying failure probabilities.

|Task|Reviewed|Classified failures|Pending|Primary outcomes|
|---|---:|---:|---:|---|
|Hammer|14|7|3|5 drops, 2 grasp failures|
|Shelf placement|14|8|2|6 grasp failures, 2 drops|
|Bin picking|12|7|1|7 grasp failures|
|Door opening|12|8|0|8 incomplete manipulations|
|Assembly|10|5|1|5 misalignments|

All 42 unsuccessful clips contained 500 frames (6.25 seconds). Termination and truncation flags were unavailable. Timeout was recorded separately as unknown and did not enter the type counts. The [summary](failure_case_summary.csv) uses classified failures within each stratum as the denominator. Blank percentages indicate no denominator. Rows marked all are aggregates.

## Visual evidence and unresolved cases

[Fig12](figures/Fig12.pdf) shows within-model proportions. [Fig13](figures/Fig13.pdf) separates primary counts, pending reviews and controls. [Fig14](figures/Fig14.pdf) illustrates four cases selected after coding. These examples do not add observations.

- **C18, ACT.** The blue block rises with the gripper around 0.59 s and separates by 0.71 s. Contact measurements would help establish whether grip was lost.
- **C35, SmolVLA.** At 1.14 s the fingers rise without the green cube, which remains in the red bin. Closure timing is a hypothesis requiring pose data.
- **C41, ACT.** The door rotates before the fingers move away around 0.88 s. A joint-angle trace would clarify the remaining distance to the success threshold.
- **C56, SmolVLA.** The ring tilts against the post around 1.25–1.85 s and later rests beside it. A three-dimensional pose trace could test the alignment hypothesis.

C04, C10 and C12 require distinguishing hammer displacement from brief lift. C16 and C25 have partially occluded block contacts. The final cube position in C31 and insertion depth in C57 remain unresolved. See [case records](failure_cases.csv) for timestamps, observations, hypotheses and review flags. The [Chinese report](failure_analysis.md) provides direct links to detail sheets and reproduction commands.
