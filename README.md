# RoboRacer SLAM and MPC

This directory runs alongside the existing ROS stack. It uses the Windows multi-track Unity player and its lockstep bridge. The controller accepts LiDAR, IMU and rear wheel encoder telemetry without a ROS graph.

| Directory | Contents |
| --- | --- |
| `sim/` | Multitrack and official players, survey driver, and vehicle probes |
| `localization/` | Scan matching, pose and speed estimation, and survey map building |
| `planning/` | Minimum-curvature paths, speed profiles, and joint minimum-time planning |
| `tracking/` | MPC tracker |
| `ui/` | Dashboard and saved-path catalog |
| `validation/` | Core tests and matched race benchmarks |

`run.py` is the main entry point. Earlier script and module names remain available for archived experiments.

## Run the dashboard

From the repository root in PowerShell:

```powershell
uv venv slam_mpc/.venv
uv pip install --python slam_mpc/.venv/Scripts/python.exe -r slam_mpc/requirements.txt
slam_mpc/.venv/Scripts/python.exe slam_mpc/run.py gui --track icra-2026 --map-dir slam_mpc/runs/icra-2026/autonomous --speed 8.8 --lateral 7.4
```

The last command loads the recorded Track 3 walls and raceline. Select **Race** to run three laps. The dashboard shows the estimated path, current scan, map and speed. To start from a blank map, omit `--map-dir`, select the course, then use **Map**. Once mapping completes, select **Optimize Raceline** to generate and validate a race path in one step. Use **Race** to replay the selected result. The **Map** and **Path** lists load earlier surveys and profiles.

Switching courses in the dashboard loads the new course's pace. IROS 2026 defaults to a 6.5 m/s speed cap and a 4.0 m/s² lateral acceleration cap. You can edit the caps after selecting the course. The CLI uses the same defaults and accepts explicit `--speed` and `--lateral` overrides.

The dashboard is visible with the headless Unity player, the configuration used for 10 Hz validation. `--visible` opens the rendered Unity player in addition to the dashboard. Its render loop can drop sensor frames. The run summary records missing LiDAR sequences and command periods.

For the stock competition build, select an ICRA 2026 path and click **Race Official Track 3**. Open the player's menu and click **Connect**, leaving its local IP and port as shown by the dashboard. For a profile without a complete three-lap official result, the button retains the selected geometry and limits the speed profile and command rate to the verified stock-player envelope. An official profile with three clean laps replays its recorded targets. The normal **Race** button replays in multitrack Unity.

By default the runner looks for the installed multi-track player under the existing RoboRacerRL project in this user's Documents folder. Use `--source` to specify a different RoboRacerRL directory containing `bridge.py`, `protocol.py`, and `simulator-multitrack/AutoDRIVE Parallel Racing.exe`.

## Map, plan and race from the command line

```powershell
$py = 'slam_mpc/.venv/Scripts/python.exe'
$map = 'slam_mpc/runs/icra-2026/new-map'
& $py slam_mpc/run.py map --track icra-2026 --output $map
& $py slam_mpc/run.py plan --map-dir $map
& $py slam_mpc/run.py race --track icra-2026 --map-dir $map --speed 8.8 --lateral 7.4 --rate 10 --laps 3
& $py -m unittest discover -s slam_mpc -v
```

Choose the wall with `--wall-side right` or `--wall-side left`. The rate must divide the LiDAR rate. At 10 Hz, the controller holds the command for four received 40 Hz scans. Unity is stepped once per scan and race attempts end at the first collision.

Use `survey.py map` with the same arguments for a development survey on a known course. This uses the exported centerline and Unity position to steer during surveying. Both mapping modes build the walls with sensor localization. Racing uses scan-to-scan motion, IMU, wheel encoders and saved LiDAR walls. Unity pose is written to telemetry for error analysis.

The map assumes a single closed driving circuit. Localization starts at the spawn pose used for mapping. On a long straight with parallel walls, LiDAR constrains heading and lateral position while IMU, encoder motion and any visible longitudinal features constrain forward travel. Mapping ends on an estimated return to the start after a turn around the circuit. The loop closure registers the returning scan against the start scan and distributes the correction over the measured path.

## Control model

The MPC solves a linear bicycle model in CVXPY with OSQP at the command period. It uses the simulator's 0.324 m Ackermann wheelbase, ±30° steering range and rear-axle reference. The LiDAR origin is 0.2733 m ahead of the rear axle. The encoder conversion was checked against Unity motion on a straight. The IMU and scan displacement reduce the influence of wheel spin and brake lockup.

The speed profile uses the periodic minimum-curvature line and cyclic acceleration/braking passes. Each pass uses the smaller of two limits. The speed-dependent drive or brake limit describes the longitudinal response measured in Unity. The tire limit is the remaining longitudinal acceleration after the raceline's lateral acceleration is subtracted in quadrature from the configured grip-circle radius. Every newly generated profile uses this model. Each race saves the applied profile and its limits.

The default was checked offline against 18 saved racelines on five courses. The following Unity runs used the shared model and existing race settings. The saved profiles from the Track 3 pace study remain available as separate inputs.

| Course | Clean laps (s) | Logs |
| --- | --- | --- |
| Track 3 / ICRA 2026 | 13.016, 12.347, 12.344 | [Race](runs/grip-circle-default/icra-2026/summary.json) |
| IROS 2026 | 13.443, 13.246, 13.227 | [Race](runs/grip-circle-default/iros-2026/summary.json) |
| ICRA 2025 | 14.775, 14.506, 14.521 | [Race](runs/grip-circle-default/icra-2025/summary.json) |
| IROS 2024 | 15.536, 15.408, 15.403 | [Race](runs/grip-circle-default/iros-2024/summary.json) |
| Older Track 3 survey at default pace | 19.063, 18.718 | [Race](runs/grip-circle-default/track3-older-map-stock-pace/summary.json) |

All 14 laps were collision-free. The summaries record skipped LiDAR scans, so these runs support clean-lap completion and approximate pace comparisons.

## Recorded results

All results below use the sensor localizer during racing and the normal spawn. Every listed run completed three clean laps with zero skipped LiDAR frames and a 100 ms command period. These are repeated laps in a single run.

| Course | Survey driver | Speed / lateral caps | Clean laps (s) | Logs |
| --- | --- | --- | --- | --- |
| Track 3 / ICRA 2026 | Right-wall follower | 8.8 m/s / 7.4 m/s² | 13.504, 12.899, 12.862 | [Dashboard race](runs/icra-2026/race-20261208-011113/summary.json) |
| Track 3 / ICRA 2026 | Right-wall follower with sensor-only closure | 8.8 m/s / 7.4 m/s² | 13.535, 12.915, 12.912 | [Repeat on a new map](runs/icra-2026/slam-race/summary.json) |
| IROS 2026 | Right-wall follower with sensor-only closure | 7.5 m/s / 5.5 m/s² | 12.000, 11.764, 11.775 | [Race](runs/iros-2026/slam-race/summary.json) |
| ICRA 2025 | Left-wall follower | 7.5 m/s / 5.0 m/s² | 14.923, 14.679, 14.678 | [Race](runs/icra-2025/wall-race/summary.json) |
| IROS 2024 | Unity-guided survey | 6.5 m/s / 4.2 m/s² | 15.443, 15.346, 15.335 | [Race](runs/iros-2024/validation-10hz/summary.json) |

The Track 3 dashboard run had a 3.9 ms solver P95 and 5.8 ms processing P95, with zero 100 ms compute overruns. The guided IROS 2026 map also completed [11.972, 11.737 and 11.730 s laps](runs/iros-2026/validation-10hz/summary.json). At the tested pace, position error was more pronounced on that course's long straight. Track 3 profiles of 9.3 m/s with 8.0 m/s² and 9.6 m/s with 8.7 m/s² both collided.

CDC 2024 tracked for [65.0 s without a collision](runs/cdc-2024/retry-race/summary.json). The estimated pose crossed the start three times, with approximately 17.2 s and 17.3 s between returns. Unity registered zero official laps. CDC TechFest 2025 did not produce a usable circuit. Both wall-following directions stalled, and the centerline-guided survey collided. The exported collider corridor also failed the single-infield check needed by the reused raceline planner.

## IROS 2026 pace recheck

The dashboard previously carried the Track 3 caps of 8.8 m/s and 7.4 m/s² into IROS 2026. With those settings the car reached full steering lock at the first hairpin and [hit the wall at 4.30 s](runs/recheck/iros-2026/track3-pace-repro/summary.json). At the new defaults, we regenerated the speed profile on the original map, on the earlier SLAM map, and on two independent IROS 2026 wall-following surveys. Each finished three clean laps at 10 Hz with zero skipped LiDAR frames.

| Map | Clean laps (s) | Logs |
| --- | --- | --- |
| Map from the two dashboard crashes | 13.370, 13.142, 13.163 | [Race](runs/recheck/iros-2026/user-conservative/summary.json) |
| Earlier SLAM map | 13.316, 13.113, 13.129 | [Race](runs/recheck/iros-2026/prior-conservative/summary.json) |
| Fresh wall-following map A | 13.285, 13.081, 13.086 | [Race](runs/recheck/iros-2026/fresh-a-race/summary.json) |
| Fresh wall-following map B | 13.286, 13.098, 13.101 | [Race](runs/recheck/iros-2026/fresh-b-race/summary.json) |
| Fresh Track 3 map at the Track 3 race pace | 13.530, 12.898, 12.872 | [Race](runs/recheck/icra-2026/fresh-a-race/summary.json) |
| Fresh ICRA 2025 map from a guided survey | 14.873, 14.637, 14.628 | [Race](runs/recheck/icra-2025/guided-b-race/summary.json) |

The generated profiles matched the station positions of their own validated minimum-curvature paths. The sampled profiles also stayed inside the configured speed and combined acceleration envelopes, including across the lap seam.

The [ICRA 2025 wall-following survey](runs/recheck/icra-2025/fresh-a/summary.json) timed out. The guided survey built its replacement map from LiDAR, IMU and encoder data while Unity pose steered the survey car.

## Speed-dependent profile comparison

I ran 33 longitudinal probes across Track 3, IROS 2026, and ICRA 2025, including repeated runs at each speed and a high-speed check on each course. The pooled straight-line measurements were similar across courses. At 2–3 m/s, drive acceleration was about 4.7 m/s² and zero-throttle braking was about 6.1 m/s². At 7–8 m/s, those were about 3.4 and 7.4 m/s². One high-speed Track 3 probe contacted a wall late in the stop. The lockstep player has no runtime tire-friction control through its parallel bridge. These results cover the stock surfaces and settings of the tested courses.

The comparisons below use the same map, raceline, MPC and pace caps within each pair. The first three courses use independent surveys from the initial screening maps. Flying-lap medians exclude the standing start. Both profiles completed 15 of 15 laps across these four runs, with zero skipped LiDAR scans.

| Course | Fixed-limit baseline | Speed-dependent limits | Improvement |
| --- | ---: | ---: | ---: |
| Track 3 / ICRA 2026 | [12.905 s](runs/profile-study/icra-2026/heldout-baseline/summary.json) | [12.765 s](runs/profile-study/icra-2026/heldout-fit-repeat/summary.json) | 0.140 s |
| IROS 2026 | [13.089 s](runs/profile-study/iros-2026/heldout-baseline/summary.json) | [12.950 s](runs/profile-study/iros-2026/heldout-fit-repeat/summary.json) | 0.139 s |
| ICRA 2025 | [14.693 s](runs/profile-study/icra-2025/heldout-baseline/summary.json) | [14.558 s](runs/profile-study/icra-2025/heldout-fit-repeat/summary.json) | 0.135 s |
| IROS 2024 | [15.346 s](runs/profile-study/iros-2024/baseline/summary.json) | [15.262 s](runs/profile-study/iros-2024/fit/summary.json) | 0.084 s |

The extra 100 ms braking lead slowed all three screening courses. The planned steering-rate reserve showed no consistent advantage. Raising the straight speed cap helped on some courses in screening. This study introduced speed-dependent acceleration and braking before the move to the grip-circle model.

The shipped launcher also completed [two three-lap runs](runs/profile-study/iros-2026/production-original/summary.json) on the original IROS 2026 dashboard map. Flying laps ranged from 13.006 to 13.029 s. Unity skipped two scans in the first run and [seven in the repeat](runs/profile-study/iros-2026/production-repeat/summary.json).

The archived **13.3548 s Track 3 MPC** profile completed three laps when projected onto the current raceline, with a [13.287 s flying median](runs/profile-study/icra-2026/archive/summary.json). The speed-dependent profile ran a [12.738 s flying median](runs/profile-study/icra-2026/fit/summary.json) on that same map. The archive was transferred by spatial alignment, so its original run and the replay are separate measurements.

The **10.9158 s PPO** training lap is logged as a lap result. The nearest saved checkpoint has full sampled playback traces, including an 11.021 s lap at its native 40 Hz rate. I projected the median speed from ten consecutive flying laps onto the current raceline. That [PPO-derived speed reference collided on its first 10 Hz MPC lap](runs/profile-study/icra-2026/ppo-teacher/summary.json). This tests transferring the PPO's observed pace to the current line and controller. The original PPO lap time includes the policy's own steering and throttle decisions.

## Track 3 fixed-raceline pace near 12 seconds

The test held the raceline and MPC fixed. The first change separated the powertrain limit from the tire grip limit. Available longitudinal acceleration is the smaller of the speed-dependent drive/brake limit and the grip left after cornering. At the same 8.8 m/s speed cap, that changed the flying median from about 12.74 s to [12.35 s](runs/track3-12s/circle-same-cap/summary.json). Raising just the cap from 8.8 to 10.5 m/s with this model brought it to [12.30 s](runs/track3-12s/circle-high-cap/summary.json). A more targeted profile used a 9.5 m/s cap and smooth changes to the lateral envelope in sectors with room to accelerate.

| Survey | Flying laps | Standing-start lap | Evidence |
| --- | --- | --- | --- |
| Fresh A | 12.048–12.062 s | 12.772 s | [Five-lap tuning repeat](runs/track3-12s/narrow-exact/summary.json) |
| Fresh A, saved-profile playback | 12.060–12.073 s | 12.788 s | [Four-lap launcher check](runs/track3-12s/saved-profile-validation/summary.json) |
| Independent SLAM survey | 12.072–12.082 s | 12.801 s | [Five-lap validation](runs/track3-12s/narrow-heldout/summary.json) |

Most of the gain came from reaching about 8.97 m/s on the opening straight (previously 8.31 m/s), and from carrying more speed through stations 19–30 and 57–62.6 m. Those two sections saved about 0.15 s and 0.11 s. The opening 9 m saved about 0.09 s. Stations refer to distance along the Fresh A raceline.

Use the tested profile with its matching map. The loader compares station, position, and curvature samples with the current planned raceline.

```powershell
$py = 'slam_mpc/.venv/Scripts/python.exe'
& $py slam_mpc/run.py race --track icra-2026 --map-dir slam_mpc/runs/recheck/icra-2026/fresh-a --profile slam_mpc/runs/track3-12s/narrow-exact/profile.npz --laps 4
```

For the independent survey, use `slam_mpc/runs/icra-2026/slam-final` with `slam_mpc/runs/track3-12s/narrow-heldout/profile.npz`. Ordinary races generate a profile with the shared grip-circle model. The saved files also contain manually tuned sector adjustments.

### Crash on the older survey

The identical aggressive profile hit the bend near station 36 m on the [first test](runs/track3-12s/narrow-third/summary.json) and on the [second lap of the same-cadence rerun](runs/track3-12s/crash-same-cadence/summary.json). Both runs had 100 ms command periods and zero skipped LiDAR scans. Immediately before contact, the car was 0.44–0.51 m off the line, while the estimated rear-axle position was only about 0.07 m from Unity's ground truth. On the first attempt, measured yaw was about 1.6 rad/s as the bicycle model predicted 4.8–5.2 rad/s from actual speed and wheel angle. The prior profile stayed within about 0.08–0.09 m of the line at the same station. This points to the faster profile exhausting cornering margin and exposing a limit of the bicycle model. The simpler friction-circle profile passed that bend on the older survey and [later hit another bend](runs/track3-12s/circle-third/summary.json), so the faster profiles are specific to the validated surveys.

## Turning calibration and Track 3 geometry study

`turn_calibration.py` collects matched steering and throttle steps, fits a yaw-response model on whole courses, and evaluates it on a held-out course. From the repository root, the commands below reproduce the fit. The collection commands start an independent Unity instance per course and reset the car between trials.

```powershell
$py = 'slam_mpc/.venv/Scripts/python.exe'
$data = 'slam_mpc/runs/geometry-study/calibration'
foreach ($course in @('icra-2025', 'icra-2026', 'iros-2026')) {
    & $py slam_mpc/turn_calibration.py collect $course "$data/$course" --repeats 2
}
& $py slam_mpc/turn_calibration.py fit $data --held-out iros-2026
```

Held-out yaw-rate RMSE was 0.842 rad/s for the bicycle model, 0.297 rad/s with lateral saturation alone, and 0.068 rad/s with measured longitudinal acceleration. The runtime calibration trial had mixed completion at the aggressive pace, so the calibration stays offline. [Calibration scores and parameters](runs/geometry-study/calibration/fit.json)

The raceline study compared curvature-gradient smoothing, steering-rate smoothing, joint curvature/length costs, and bounded periodic offsets. The local study directory contains the offline search and simulator replay scripts, candidate geometry, recorded profiles, and measured results. [Study report](runs/geometry-study/report.md)

## Select a saved map or path in the dashboard

Open the GUI with `slam_mpc/.venv/Scripts/python.exe slam_mpc/run.py gui`. Select the course first. **Map** lists surveys by name and save date. **Path** lists the generated minimum-curvature line and saved race profiles for that course. Each saved profile shows its map, best recorded clean lap, and control rate. Selecting one switches to its map and loads the recorded speed targets and control rate. Select **Race** to replay it in multitrack Unity. Select the minimum-curvature entry to generate speed targets from the speed and lateral cap fields.

Use **Sort paths** to order the selected course's paths by best clean lap or saved date. The lists refresh when the dashboard saves a run or map. **Refresh Lists** picks up results saved by another process. **Browse Map File** can add an external `map.yaml` to the current session.

The ICRA 2026 entries marked **official, timing compensated** load the recorded pace and command rate with the synchronized bridge reply and short pose prediction when you select **Race Official Track 3**. The CLI enables the same mode with `--official --official-compensation`. The [parity study](runs/parity-study-20261208/report.md) records the validation runs.

## Tight-turn reserve and candidate ranking

The optional lower lateral cap for tight turns reduces planned speed where the MPC needs more authority to correct yaw. The shared powertrain and grip-circle passes still apply to the entire lap. Choose a tested saved profile in the dashboard, or use the same rule on a compatible raceline from the command line:

```powershell
$py = 'slam_mpc/.venv/Scripts/python.exe'
& $py slam_mpc/run.py race --track icra-2026 --map-dir slam_mpc/runs/icra-2026/autonomous --path slam_mpc/runs/geometry-study/held-out-search/E-2.0.npz --speed 10 --lateral 9.3 --tight-lateral 6.8 --laps 3
```

`benchmark.py` races the candidate files and pace settings from a JSON configuration. It ranks completed attempts first, then collisions and clean-lap count, then median and P90 flying laps. Use a new output folder for each comparison. Pass `--official` to replay the same Track 3 comparison with timing compensation. Click **Connect** in the official player's menu at the start of each attempt. [Example configuration](runs/reserve-study/held-compare.json) · [Reserve study, plots, and results](runs/reserve-study/report.md)

The [joint optimization readiness study](runs/official-readiness/report.md) compares repeat 10 Hz and 20 Hz control on Track 3 and tests half-second predictions against 40 Hz telemetry. The new-session default is 10 Hz. Saved 20 Hz profiles show their rate in the dashboard.

The [command cadence study](runs/cadence-study-20261208/report.md) compares 20 Hz and 40 Hz in lockstep Unity and on official Track 3. The verified official profile ran six clean laps at 20 Hz. In the dashboard, select `cadence-study-20261208/official/20-compiled` and use **Race Official Track 3** to replay its recorded targets and rate.

## Joint trajectory and speed planning

The offline solver varies periodic lateral offsets and squared speed together. It minimizes lap time within track, powertrain, lateral load, curvature, and steering-rate bounds. The optimizer checks the oriented footprint at a finer spacing before exporting. New paths carry their generation timestamp. The dashboard uses the path file's modification time for older artifacts.

```powershell
uv pip install --python slam_mpc/.venv/Scripts/python.exe casadi
$env:PYTHONPATH = (Resolve-Path .\slam_mpc).Path
$py = 'slam_mpc/.venv/Scripts/python.exe'
$map = 'slam_mpc/runs/recheck/icra-2026/fresh-a'
$out = 'slam_mpc/runs/joint-study/my-candidate'
& $py -m planning.joint $map $out --speed 10.5 --lateral 9.6 --tight-lateral 7.0 --offset .14
& $py slam_mpc/run.py race --map-dir $map --path "$out/path.npz" --profile "$out/profile.npz" --rate 20 --laps 3
```

The solver proposes candidates for closed-loop validation. Use **Refresh Lists** to find an exported candidate in the dashboard. [Joint solver results and stock Track 3 replays](runs/joint-study/report.md)

### Refine a validated joint candidate

`Plan` in the dashboard builds a minimum-curvature line. The controls below it expose the joint planning workflow.

- **Joint Plan** generates a raceline and speed profile and selects them when the solve finishes. It uses the pace fields when starting from a map and inherits the limits from a selected joint profile.
- **Optimize Raceline** generates a minimum-curvature baseline if the map has no path, then runs joint geometry and speed optimization at course-specific pace settings. It also tests faster profiles on the original line. Finalists race the starting line and profile in two three-lap lockstep attempts. A winner must complete both attempts with zero skipped scans and compute overruns, and improve the median flying lap by at least 0.15 s if the baseline completes both attempts. Track 3 pace testing uses at least 20 Hz, and the saved winner carries its tested control rate. If the first screen finds no winner, the tuner tries joint refinements and uses collision logs to limit changes near failed sections. Full validation takes several minutes. **Stop** cancels the current race or stops after the current solver pass.
- **Race Latest Plan** runs the newest saved plan for the selected course in lockstep Unity. The label beside it shows the plan and survey it will use.
- **Test Official Pace** runs the selected speed profile on official Track 3 with timing compensation and its saved targets. **Race Official Track 3** uses the usual conservative fallback for profiles without a verified official result.

On ICRA 2025, **Optimize Raceline** also screens a shorter line at 20 Hz. Its speed profile reduces speed where curvature changes quickly and advances braking targets for tight corners. The dashboard validates candidates in lockstep. Use the stock player to check official lap times. [ICRA 2025 stock-player commands](SETUP-WINDOWS.md#official-icra-2025-competition-build)

The ICRA 2025 tuner also tries a line that stays farther inside as corners unwind. It preserves the tested trajectory through the sharpest hairpins and compares the driven exits at the same points on the original raceline in two three-lap attempts. It keeps the refinement when the median exit moves at least 5 cm inward, the 90th percentile moves outward by at most 2 cm, and the median flying lap is within 0.05 s of the original. This pass also works when tuning a saved race profile.

`planning.refinement` runs several joint solves with smaller movement bounds, using the validated candidate's pace limits. It exports each feasible proposal. Race the proposals with `benchmark.py`. Use `--backtrack PROPOSAL` and pass the corresponding race folders with `--collision-run` to generate smaller steps and restore the baseline line and speed automatically near observed crashes.

Under **ICRA 2026 → Path**, the Fresh A entry `iterative-joint-20261208/fresh/official/protected-repeat/3` replays the refined line with **Race Official Track 3**. Refresh the list if the dashboard is already open. [Refinement commands, plots, and matched tests](runs/iterative-joint-20261208/report.md)
