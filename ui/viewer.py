"""Tk dashboard for live mapping and tracking."""
from collections import deque
from datetime import datetime
from pathlib import Path
from queue import Empty, SimpleQueue
from threading import Event, Thread
import tkinter as tk
from tkinter import filedialog, ttk

import numpy as np

from ui.catalog import PATH_SORTS, manifest, scan, sort_paths
from planning.profile import OFFICIAL_TRACK3_PACE, pace_limits
from run import run
from sim.player import TRACKS
from localization.core import transform


def show(options):
    root = tk.Tk()
    root.title("RoboRacer Mapping and MPC")
    root.geometry("1040x790")
    root.configure(bg="#101923")
    controls = ttk.Frame(root, padding=10)
    controls.pack(fill="x")
    initial_course = options.track
    if options.map_dir is not None and (options.map_dir / "summary.json").is_file():
        initial_course = manifest(options.map_dir / "summary.json").get("track", initial_course)
    course = tk.StringVar(value=initial_course)
    picker = ttk.Combobox(controls, textvariable=course, values=TRACKS, state="readonly", width=14)
    picker.pack(side="left")
    rate = tk.DoubleVar(value=options.rate)
    initial_speed, initial_lateral = pace_limits(initial_course, options.speed, options.lateral)
    speed = tk.DoubleVar(value=initial_speed)
    lateral = tk.DoubleVar(value=initial_lateral)

    def load_pace(_event=None):
        speed_cap, lateral_cap = pace_limits(course.get())
        speed.set(speed_cap)
        lateral.set(lateral_cap)

    pace_fields = []
    for label, value in (("Hz", rate), ("Speed cap (m/s)", speed), ("Lateral cap (m/s²)", lateral)):
        ttk.Label(controls, text=label).pack(side="left", padx=(8, 2))
        entry = ttk.Entry(controls, width=5, textvariable=value)
        entry.pack(side="left")
        if value is not rate:
            pace_fields.append(entry)
    library = ttk.Frame(root, padding=(10, 0, 10, 6))
    library.pack(fill="x")
    library.columnconfigure(1, weight=1)
    ttk.Label(library, text="Map").grid(row=0, column=0, sticky="w", padx=(0, 8))
    ttk.Label(library, text="Path").grid(row=1, column=0, sticky="w", padx=(0, 8))
    map_picker = ttk.Combobox(library, state="readonly")
    path_picker = ttk.Combobox(library, state="readonly")
    path_order = tk.StringVar(value=PATH_SORTS[0])
    path_sorter = ttk.Combobox(library, textvariable=path_order, state="readonly",
                              values=PATH_SORTS, width=13)
    official_replay = tk.StringVar()
    latest_plan_label = tk.StringVar()
    map_picker.grid(row=0, column=1, sticky="ew", pady=(0, 3))
    path_picker.grid(row=1, column=1, sticky="ew")
    status = tk.StringVar(value="Choose a saved map or path, or map the selected track.")
    metrics = tk.StringVar()
    canvas = tk.Canvas(root, bg="#101923", highlightthickness=0)
    ttk.Label(root, textvariable=metrics, padding=8).pack(fill="x")
    canvas.pack(fill="both", expand=True)
    ttk.Label(root, textvariable=status, padding=8, wraplength=1000).pack(fill="x")
    queue = SimpleQueue()
    stop = Event()
    worker = None
    map_dir = options.map_dir.resolve() if options.map_dir else None
    external_maps = {map_dir: initial_course} if map_dir else {}
    saved_maps, saved_paths = [], []
    map_choices, path_choices = [], []
    selected_path = None
    latest_plan = None
    history = deque(maxlen=1500)
    wall_history = deque(maxlen=250)
    walls = route = latest = None

    def load_map(path, geometry=None):
        nonlocal walls, route
        with np.load(path / "walls.npz") as data:
            new_walls = data["points"]
        route_file = geometry or path / "route/path.npz"
        new_route = None
        if route_file.is_file():
            with np.load(route_file) as data:
                new_route = data["xy"]
        walls, route = new_walls, new_route

    def update_choices():
        nonlocal map_choices, path_choices, latest_plan
        map_choices = [entry for entry in saved_maps if entry.track == course.get()]
        path_choices = sort_paths((entry for entry in saved_paths if entry.survey.track == course.get()),
                                  path_order.get())
        map_picker["values"] = [f"{entry.name} | {entry.date}" for entry in map_choices]
        path_picker["values"] = [entry.label for entry in path_choices]
        map_picker.set(next((label for label, entry in zip(map_picker["values"], map_choices)
                             if entry.folder == map_dir), "Choose a map"))
        path_picker.set(selected_path.label if selected_path in path_choices else "Choose a path")
        latest_plan = max(
            (entry for entry in path_choices if entry.profile is None or
             entry.geometry.parent.name.startswith(("joint-plan-", "auto-tune-"))),
            key=lambda entry: (entry.geometry.stat().st_mtime, not entry.official_verified), default=None)
        if latest_plan is None:
            latest_plan_label.set("No generated path for this course.")
        else:
            name = latest_plan.geometry.parent.name if latest_plan.profile else "Minimum curvature"
            latest_plan_label.set(f"Latest · {name} · {latest_plan.survey.name}")
        latest_button.configure(state="normal" if latest_plan else "disabled")
        if course.get() == "icra-2026" and selected_path is not None:
            if selected_path.official_verified:
                replay = "Official replay uses the saved speed targets."
            else:
                replay = (f"Official replay uses the fallback limits of {OFFICIAL_TRACK3_PACE[0]:g} m/s "
                          "and up to 10 Hz.")
            official_replay.set(replay)
        else:
            official_replay.set("")
        for entry in pace_fields:
            entry.configure(state="disabled" if selected_path and selected_path.profile else "normal")

    def refresh_library():
        nonlocal saved_maps, saved_paths, selected_path
        saved_maps, saved_paths = scan(options.output, external_maps)
        if selected_path is not None and selected_path.survey.folder == map_dir:
            selected_path = next((entry for entry in saved_paths
                                  if entry.survey.folder == map_dir and entry.geometry == selected_path.geometry
                                  and entry.profile_key == selected_path.profile_key
                                  and entry.control_rate == selected_path.control_rate
                                  and entry.official_compensation == selected_path.official_compensation
                                  and entry.official_verified == selected_path.official_verified), None)
        if selected_path is None or selected_path.survey.folder != map_dir:
            selected_path = next((entry for entry in saved_paths
                                  if entry.survey.folder == map_dir and entry.profile is None), None)
        update_choices()

    def choose(folder, path=None, from_worker=False):
        nonlocal map_dir, selected_path, latest
        if not from_worker and worker and worker.is_alive():
            update_choices()
            return
        try:
            load_map(folder, path.geometry if path else None)
        except (OSError, ValueError, KeyError) as exc:
            status.set(str(exc))
            return
        map_dir = folder
        selected_path = path or next((entry for entry in saved_paths
                                     if entry.survey.folder == folder and entry.profile is None), None)
        if selected_path and selected_path.control_rate:
            rate.set(selected_path.control_rate)
        latest = None
        history.clear()
        wall_history.clear()
        metrics.set("")
        update_choices()
        status.set(selected_path.label if selected_path else "Map selected. Select Optimize Raceline.")

    def choose_map(_event):
        index = map_picker.current()
        if index >= 0:
            choose(map_choices[index].folder)

    def choose_path(_event):
        index = path_picker.current()
        if index >= 0:
            entry = path_choices[index]
            choose(entry.survey.folder, entry)

    def choose_course(_event):
        nonlocal map_dir, selected_path, walls, route, latest
        if worker and worker.is_alive():
            course.set(active_course)
            return
        load_pace()
        map_dir = selected_path = walls = route = latest = None
        history.clear()
        wall_history.clear()
        metrics.set("")
        canvas.delete("all")
        update_choices()

    def browse_map():
        if worker and worker.is_alive():
            return
        selection = filedialog.askopenfilename(initialdir=options.output,
                                               filetypes=[("RoboRacer map", "map.yaml")])
        if not selection:
            return
        folder = Path(selection).resolve().parent
        track = manifest(folder / "summary.json").get("track", course.get())
        external_maps[folder] = track
        refresh_library()
        if track != course.get():
            course.set(track)
            load_pace()
        choose(folder)

    map_picker.bind("<<ComboboxSelected>>", choose_map)
    path_picker.bind("<<ComboboxSelected>>", choose_path)
    path_sorter.bind("<<ComboboxSelected>>", lambda _event: update_choices())
    picker.bind("<<ComboboxSelected>>", choose_course)
    ttk.Button(library, text="Browse Map File", command=browse_map).grid(row=0, column=2, padx=(8, 0))
    ttk.Button(library, text="Refresh Lists", command=refresh_library).grid(row=1, column=2, padx=(8, 0))
    ttk.Label(library, text="Sort paths").grid(row=2, column=1, sticky="e", padx=(0, 4))
    path_sorter.grid(row=2, column=2, sticky="e", pady=(4, 0))
    active_course = initial_course

    def launch(mode, official=False, test_pace=False):
        nonlocal worker, walls, route, latest, active_course
        if worker and worker.is_alive():
            return
        current = type(options)(**vars(options))
        planning = mode in ("joint-plan", "auto-tune")
        current.mode, current.track, current.map_dir = mode, course.get(), map_dir
        current.official = official
        current.official_pace = official and not test_pace and (selected_path is None or not selected_path.official_verified)
        current.official_compensation = official and (test_pace or bool(selected_path and selected_path.official_compensation))
        current.path = selected_path.geometry if (mode == "race" or planning) and selected_path else None
        current.profile = selected_path.profile if current.path else None
        current.wall_side = wall.get()
        try:
            current.rate = rate.get()
            current.speed, current.lateral = ((None, None) if current.profile and not planning
                                              else pace_limits(current.track, speed.get(), lateral.get()))
            if not np.isfinite(current.rate) or current.rate <= 0:
                raise ValueError
        except (tk.TclError, ValueError):
            status.set("Enter positive values for the control rate and speed profile limits.")
            return
        run_name = "official-race" if official else mode
        date_format = "%Y%m%d-%H%M%S-%f" if planning else "%Y%m%d-%H%M%S"
        output = options.output / current.track / datetime.now().strftime(f"{run_name}-{date_format}")
        if planning and map_dir is None:
            status.set("Select or create a map first.")
            return
        if mode == "race":
            if current.path is None:
                status.set("Select a map with a generated raceline.")
                return
            if official:
                from sim.official import TRACK, find_player
                if current.track != TRACK:
                    status.set("Select ICRA 2026 to race on official Track 3.")
                    return
                if test_pace and current.profile is None:
                    status.set("Select a saved speed profile to test on official Track 3.")
                    return
                current.official_player = (options.official_player or find_player(options.source))
                if current.official_player is None or not current.official_player.is_file():
                    selection = filedialog.askopenfilename(
                        title="Select the official Track 3 player", filetypes=[("Unity player", "*.exe")])
                    if not selection:
                        return
                    current.official_player = options.official_player = Path(selection)
            load_map(map_dir, current.path)
        elif mode == "map":
            walls = route = None
        latest = None
        history.clear()
        wall_history.clear()
        stop.clear()
        active_course = current.track

        def work():
            try:
                if mode == "plan":
                    if current.map_dir is None:
                        raise ValueError("Select or create a map first.")
                    from localization.mapping import plan
                    plan(current.map_dir)
                    geometry = current.map_dir / "route/path.npz"
                    queue.put({"status": f"Raceline saved in {geometry.parent}", "refresh": True,
                               "select_geometry": geometry})
                elif planning:
                    from validation.tune import joint_plan, tune
                    if mode == "joint-plan":
                        joint_plan(current.map_dir, current.path, output, current.speed, current.lateral,
                                   current.profile, rate=current.rate)
                        geometry, message = output / "path.npz", "Joint raceline and speed profile saved."
                    else:
                        geometry, message = tune(current.map_dir, current.track, current.path, current.profile,
                                                 output, current.speed, current.lateral, current.rate,
                                                 current.source, lambda text: queue.put({"status": text}), stop.is_set)
                    queue.put({"status": message, "refresh": True, "select_geometry": geometry})
                else:
                    result = run(current, output, queue.put, stop.is_set)
                    if mode == "map" and result["result"] == "completed":
                        queue.put({"map_dir": output, "status": f"Map saved in {output}. Select Optimize Raceline.", "refresh": True})
                    elif mode == "race":
                        queue.put({"refresh": True})
            except Exception as exc:
                queue.put({"status": str(exc)})

        pace = " with the official pace limits" if current.official_pace else ""
        status.set(f"Starting {mode} on {current.track}{pace}…")
        worker = Thread(target=work, daemon=True)
        worker.start()

    def race_latest():
        if latest_plan is not None and not (worker and worker.is_alive()):
            choose(latest_plan.survey.folder, latest_plan)
            if selected_path == latest_plan:
                launch("race")

    ttk.Button(controls, text="Map", command=lambda: launch("map")).pack(side="left", padx=4)
    ttk.Button(controls, text="Optimize Raceline", command=lambda: launch("auto-tune")).pack(side="left", padx=4)
    ttk.Button(controls, text="Plan", command=lambda: launch("plan")).pack(side="left", padx=4)
    ttk.Button(controls, text="Race", command=lambda: launch("race")).pack(side="left", padx=4)
    ttk.Button(library, text="Race Official Track 3",
               command=lambda: launch("race", official=True)).grid(row=2, column=1, sticky="w", pady=(4, 0))
    ttk.Label(library, textvariable=official_replay).grid(row=3, column=1, sticky="w", pady=(4, 0))
    tuning = ttk.Frame(library)
    tuning.grid(row=4, column=1, columnspan=2, sticky="ew", pady=(7, 3))
    ttk.Button(tuning, text="Joint Plan", command=lambda: launch("joint-plan")).pack(side="left")
    ttk.Button(tuning, text="Test Official Pace",
               command=lambda: launch("race", official=True, test_pace=True)).pack(side="left", padx=4)
    latest_button = ttk.Button(tuning, text="Race Latest Plan", command=race_latest)
    latest_button.pack(side="left", padx=(14, 4))
    ttk.Label(tuning, textvariable=latest_plan_label).pack(side="left")
    wall = tk.StringVar(value=options.wall_side)
    ttk.Label(controls, text="Wall").pack(side="left", padx=(12, 2))
    ttk.Combobox(controls, textvariable=wall, values=("right", "left"), state="readonly",
                 width=6).pack(side="left")
    ttk.Button(controls, text="Stop", command=stop.set).pack(side="right", padx=4)

    def update():
        nonlocal latest, map_dir
        try:
            while True:
                row = queue.get_nowait()
                if "status" in row or "refresh" in row:
                    if "map_dir" in row:
                        map_dir = row["map_dir"].resolve()
                    if row.get("refresh"):
                        refresh_library()
                        geometry = row.get("select_geometry")
                        planned = next((entry for entry in path_choices
                                        if geometry is not None and entry.geometry == geometry.resolve()), None)
                        if planned is not None:
                            choose(planned.survey.folder, planned, from_worker=True)
                        elif map_dir is not None:
                            load_map(map_dir, selected_path.geometry if selected_path else None)
                    if "status" in row:
                        status.set(row["status"])
                else:
                    latest = row
                    history.append(row["pose"][:2])
                    if walls is None and row["sequence"] % 16 == 3:
                        wall_history.append(transform(row["scan"][::4], row["pose"]))
        except Empty:
            pass
        if latest is not None or walls is not None:
            scan = np.empty((0, 2))
            if latest is not None:
                scan = transform(latest["scan"], latest["pose"])
                metrics.set(f"{course.get()}    {latest['t']:.1f} s    "
                            f"{latest['speed']:.2f} m/s    Lap {latest['lap_count']}    "
                            f"Control {latest['solve_ms']:.1f} ms")
            dots = walls[::3] if walls is not None else (
                np.concatenate(wall_history) if wall_history else np.array(history))
            bounds = np.vstack((dots, scan))
            lo, hi = bounds.min(axis=0) - 1, bounds.max(axis=0) + 1
            width, height = canvas.winfo_width(), canvas.winfo_height()
            scale = min(width / (hi[0] - lo[0]), height / (hi[1] - lo[1]))
            center = (lo + hi) / 2

            def screen(points):
                return (np.asarray(points) - center) * [scale, -scale] + [width / 2, height / 2]

            canvas.delete("all")
            for xy, color in ((dots, "#597185"), (scan[::3], "#5cc9d8")):
                for x, y in screen(xy):
                    canvas.create_rectangle(x, y, x + 1, y + 1, fill=color, outline="")
            if route is not None:
                canvas.create_line(*screen(np.vstack((route, route[0]))).ravel(),
                                   fill="#7eecae", width=2)
            if len(history) > 1:
                canvas.create_line(*screen(history).ravel(), fill="#ffbd69", width=2)
            if latest is not None:
                arrow = transform(np.array([[0, -.12], [.36, 0], [0, .12]]), latest["pose"])
                canvas.create_polygon(*screen(arrow).ravel(), fill="#ffbd69")
        root.after(100, update)

    def close():
        stop.set()
        if worker and worker.is_alive():
            root.after(100, close)
        else:
            root.destroy()

    root.protocol("WM_DELETE_WINDOW", close)
    refresh_library()
    if map_dir is not None:
        choose(map_dir)
    update()
    root.mainloop()
