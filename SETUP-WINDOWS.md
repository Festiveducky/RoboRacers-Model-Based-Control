# Set up SLAM and MPC on another Windows PC

Use this guide to run the model-based RoboRacer controller on a Windows x64 computer. The controller lives at the root of this repository. The separate runtime ZIP supplies the custom multi-track AutoDRIVE player, its Python bridge, and a starter survey. The Python runner launches the player on localhost and advances the simulation in lockstep. It requires no Unity Editor, ROS 2, WSL, Docker, or PPO training environment.

## Get the files

- Install [Git for Windows](https://git-scm.com/install/windows) and [uv](https://docs.astral.sh/uv/getting-started/installation/). Start a new PowerShell window after installation. The commands below use Python 3.13 and can install it through uv.
- Clone [RoboRacers-Model-Based-Control](https://github.com/Festiveducky/RoboRacers-Model-Based-Control). The controller snapshot used for the handoff is [`6ff5086`](https://github.com/Festiveducky/RoboRacers-Model-Based-Control/tree/6ff5086d1cc0bd90fea4607a71d5815d4b5a4417).
- The controller imports odometry and planning helpers from the sibling [AutoDRIVE DevKit](https://github.com/Festiveducky/autodrive_devkit/tree/25942748c6f0c14816468b09c903ca435b334cf6). The sparse checkout below fetches the Python package and skips the historical experiment files.
- Get `slam-mpc-runtime-win-x64.zip` from the [runtime release](https://github.com/Festiveducky/RoboRacers-Model-Based-Control/releases/tag/slam-mpc-runtime-v1) once it is published, or copy the same ZIP over USB or a private file share. Put the ZIP in Downloads for the commands below.

Runtime ZIP SHA-256

```text
FE58C542AF41461E7F575A9B507E79D552120E93ABF98AACE1F05436FFEB1587
```

## Install and verify

Run this in a folder where you want the checkout. If you already cloned it, open PowerShell at the repository root and skip the controller clone and `Set-Location` lines. Use a short workspace path such as `C:\dev`. The DevKit and runtime folders go beside the checkout.

```powershell
git clone https://github.com/Festiveducky/RoboRacers-Model-Based-Control.git
Set-Location .\RoboRacers-Model-Based-Control

git clone --filter=blob:none --no-checkout https://github.com/Festiveducky/autodrive_devkit.git ..\autodrive_devkit
git -C ..\autodrive_devkit sparse-checkout set --cone autodrive_roboracer config
git -C ..\autodrive_devkit checkout --detach 25942748c6f0c14816468b09c903ca435b334cf6

$zip = Join-Path $env:USERPROFILE 'Downloads\slam-mpc-runtime-win-x64.zip'
$parent = Split-Path -Parent (Get-Location).Path
$source = Join-Path $parent 'slam-mpc-runtime'
$expectedHash = 'FE58C542AF41461E7F575A9B507E79D552120E93ABF98AACE1F05436FFEB1587'
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expectedHash) {
    throw 'Runtime ZIP checksum mismatch.'
}
Expand-Archive -LiteralPath $zip -DestinationPath $parent

$seed = Join-Path $source 'starter-data\runs\icra-2026\autonomous'
$courseRuns = Join-Path (Get-Location).Path 'runs\icra-2026'
New-Item -ItemType Directory -Path $courseRuns -Force | Out-Null
$map = Join-Path $courseRuns 'autonomous'
if (-not (Test-Path -LiteralPath $map)) {
    Copy-Item -LiteralPath $seed -Destination $map -Recurse
}

uv venv --python 3.13 .venv
$python = (Resolve-Path '.\.venv\Scripts\python.exe').Path
uv pip install --python $python -r requirements.txt
& $python -m unittest discover -s . -v
```

Reuse an existing sibling DevKit checkout if it already has the pinned commit and the `autodrive_roboracer` directory. If the runtime is already extracted, skip `Expand-Archive` and set `$source` to the folder containing `bridge.py`, `protocol.py`, `run_control.py`, and `simulator-multitrack\AutoDRIVE Parallel Racing.exe`. Keep the Unity DLLs and the `AutoDRIVE Parallel Racing_Data` folder beside the executable. Pass `--source $source` to the simulator commands so the runner uses that folder.

### Run one headless lap

Use the bundled ICRA 2026 (Track 3) survey and minimum-curvature line. Use the conservative pace caps below for setup verification.

```powershell
$smoke = Join-Path '.\runs\setup-check' (Get-Date -Format 'yyyyMMdd-HHmmss')
& $python .\run.py race --source $source --track icra-2026 --map-dir $map --speed 5.0 --lateral 3.0 --rate 10 --laps 1 --output $smoke
Get-Content (Join-Path $smoke 'summary.json')
```

A successful run exits with code 0 and records `"result": "completed"`, one value under `clean_laps_s`, and `"collisions": 0`. The handoff check on the source Windows PC recorded a 19.24 s clean lap with zero skipped LiDAR scans at this pace. The output folder also holds `unity.log` and `telemetry.jsonl`. A connection timeout usually calls for checking the player path, its neighboring DLLs and data folder, and `unity.log`. For a failed lap, keep the full run directory so the summary and telemetry can be inspected together.

### Open the dashboard

```powershell
& $python .\run.py gui --source $source --track icra-2026 --map-dir $map --speed 5.0 --lateral 3.0
```

Select **Race** for a normal three-lap run. Add `--visible` to the launch command if you want the Unity window when a run starts. To start with a blank map, omit `--map-dir $map`. Select **Map**, then **Optimize Raceline** once the map is saved. The optimizer generates and tests race paths in the lockstep player and selects the validated winner for **Race**. The ZIP includes centerline CSVs for all six selectable courses for the development survey mode in `survey.py`.

### Optional official Track 3 player

For **Race Official Track 3**, download and extract the [official ICRA 2026 compete build for Windows](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases/download/2026-icra/autodrive_simulator_compete_windows.zip). Pass its actual path to the dashboard.

```powershell
$official = 'C:\path\to\AutoDRIVE Simulator.exe'
& $python .\run.py gui --source $source --map-dir $map --speed 5.0 --lateral 3.0 --official-player $official
```

Select **Race Official Track 3** in the dashboard. In the official player's menu, click **Connect** using the local IP and port shown by the dashboard. The standard **Race** button still launches the bundled lockstep player. [AutoDRIVE ICRA 2026 downloads and documentation](https://autodrive-ecosystem.github.io/competitions/roboracer-sim-racing-icra-2026/)

### Official ICRA 2025 competition build

Download the [ICRA 2025 Windows compete ZIP](https://github.com/AutoDRIVE-Ecosystem/AutoDRIVE-RoboRacer-Sim-Racing/releases/download/2025-icra/autodrive_simulator_compete_windows.zip) and extract it to its own directory. Keep the ICRA 2025 executable separate from the ICRA 2026 executable.

```powershell
$player = 'C:\path\to\icra-2025\autodrive_simulator\AutoDRIVE Simulator.exe'
$map = '.\runs\icra-2025\stock-survey'
$plan = '.\runs\icra-2025\short-line'
& $python .\run.py map --track icra-2025 --official --official-compensation --official-player $player --source $source --wall-side left --output $map
& $python .\run.py plan --map-dir $map
& $python -m planning.joint $map $plan --speed 10.3 --lateral 8.5 --tight-lateral 6.4 --length-cost 0.24 --curvature-jerk 26 --tight-brake-lead 0.28
& $python .\run.py race --track icra-2025 --official --official-compensation --official-player $player --source $source --map-dir $map --path "$plan/path.npz" --profile "$plan/profile.npz" --rate 20 --laps 3
```

Click the connection control in the official player's left menu when the mapping or race command prints its localhost address. Compare flying laps in `summary.json`. These use the competition player's recorded last-lap times.

## Bring over previous experiments if needed

The starter ZIP contains one Track 3 survey and its raceline. The research logs and tuned profiles referenced in [README.md](README.md) live under the original project's ignored `slam_mpc/runs/` directory. Copy the experiments you want to continue to this checkout's `runs/`, keeping their relative structure. For older saved profiles missing from the dashboard, check the matching `summary.json` for old absolute `map_dir` and `path_file` values. Update those paths in the destination copy and click **Refresh Lists**. Keep the profile and its matching map and raceline together.

## Handoff to Codex

> Read SETUP-WINDOWS.md in Festiveducky/RoboRacers-Model-Based-Control and follow it on this Windows PC. Use the release asset or the local copy I supplied, verify the checksum, install the Python environment, and run the unit tests and the headless Track 3 smoke test. Show me the run summary and open the dashboard. Preserve the existing controller and simulator settings during setup.

## Publish this handoff

Put this file at the repository root as `SETUP-WINDOWS.md`. Attach `slam-mpc-runtime-win-x64.zip` to a GitHub release tagged `slam-mpc-runtime-v1` to activate the download link above. You can also keep the ZIP private and provide it to the receiving PC separately. Keep the ZIP out of ordinary Git history. [Create a release in RoboRacers-Model-Based-Control](https://github.com/Festiveducky/RoboRacers-Model-Based-Control/releases/new)
