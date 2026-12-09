"""Find recorded maps and replayable paths for the dashboard."""
from dataclasses import dataclass
from datetime import datetime
from functools import cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


@dataclass(frozen=True)
class MapEntry:
    folder: Path
    track: str
    name: str
    date: str


@dataclass(frozen=True)
class PathEntry:
    survey: MapEntry
    geometry: Path
    profile: Path | None
    label: str
    profile_key: bytes | None = None
    control_rate: float | None = None
    official_verified: bool = False
    official_compensation: bool = False
    saved_at: float = 0.
    best_lap: float = float("inf")


PATH_SORTS = ("Fastest lap", "Newest first", "Oldest first")


def sort_paths(paths, order):
    if order == "Newest first":
        return sorted(paths, key=lambda entry: (-entry.saved_at, entry.label))
    if order == "Oldest first":
        return sorted(paths, key=lambda entry: (entry.saved_at, entry.label))
    return sorted(paths, key=lambda entry: (entry.best_lap, -entry.saved_at, entry.label))


def manifest(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def signature(path):
    """The same geometry identity that Route.load_speed_profile checks."""
    try:
        with np.load(path) as data:
            return tuple(sha256(np.ascontiguousarray(data[key], dtype=np.float64)).digest()
                         for key in ("s", "xy", "curvature"))
    except (OSError, ValueError, KeyError, BadZipFile):
        return None


def speed_signature(profile):
    with np.load(profile) as data:
        if "speed" not in data or data["speed"].shape != data["s"].shape:
            return None
        return sha256(np.ascontiguousarray(data["speed"], dtype=np.float64)).digest()


@cache
def geometry_date(path, modification):
    """Display the generation time, with filesystem time for older artifacts."""
    try:
        with np.load(path) as data:
            if "generated_at" in data:
                return datetime.fromisoformat(str(data["generated_at"])).astimezone().strftime("%Y-%m-%d %H:%M")
    except (OSError, ValueError, BadZipFile):
        pass
    return datetime.fromtimestamp(modification).strftime("%Y-%m-%d %H:%M")


def path_date(path):
    return geometry_date(path, path.stat().st_mtime)


def scan(root, external_maps=None):
    root = root.resolve()
    external_maps = {path.resolve(): track for path, track in (external_maps or {}).items()}
    folders = {metadata.parent for metadata in root.rglob("map.yaml")}
    folders.update(external_maps)
    identify = cache(signature)
    maps = {}
    paths = []
    geometry = {}
    profiles = {}
    for folder in sorted(folders):
        if not (folder / "map.yaml").is_file() or not (folder / "walls.npz").is_file():
            continue
        track = manifest(folder / "summary.json").get("track", external_maps.get(folder))
        if not track:
            continue
        name = folder.name
        if sum(folder.name == other.name for other in folders) > 1:
            name = f"{folder.parent.name} / {name}"
        date = datetime.fromtimestamp((folder / "map.yaml").stat().st_mtime).strftime("%Y-%m-%d %H:%M")
        map_entry = maps[folder] = MapEntry(folder, track, name, date)
        default = folder / "route/path.npz"
        if default.is_file():
            geometry[identify(default)] = default
            label = f"Minimum curvature | {name} | {path_date(default)} | Generate speed profile"
            paths.append(PathEntry(map_entry, default, None, label, saved_at=default.stat().st_mtime))

    # Historical research runs recorded geometry samples in profile.npz.
    # Match those samples to their original candidate, which also stores heading.
    for candidate in root.rglob("*.npz"):
        if ".tuning" in candidate.relative_to(root).parts:
            continue
        if candidate.name not in ("path.npz", "profile.npz", "applied_profile.npz", "walls.npz"):
            try:
                with np.load(candidate) as data:
                    if "heading" in data:
                        key = identify(candidate)
                        if key is not None:
                            geometry.setdefault(key, candidate)
            except (OSError, ValueError, BadZipFile):
                continue

    for profile in (*root.rglob("profile.npz"), *root.rglob("applied_profile.npz")):
        if ".tuning" in profile.relative_to(root).parts:
            continue
        metadata = manifest(profile.with_name("summary.json"))
        compensated = (metadata.get("player") == "official"
                       and metadata.get("official_compensation") is True)
        if profile.name == "applied_profile.npz" and not compensated:
            continue
        survey = maps.get(Path(metadata.get("map_dir", "")).resolve())
        key = identify(profile) if survey else None
        if key is None or metadata.get("track") != survey.track:
            continue
        default = survey.folder / "route/path.npz"
        recorded_path = metadata.get("path_file")
        if recorded_path:
            candidate = Path(recorded_path)
        elif identify(default) == key:
            candidate = default
        else:
            candidate = geometry.get(key)
            # Geometry from another survey must never be used as a fallback.
            if candidate is not None and candidate.name == "path.npz":
                candidate = None
        if candidate is None or identify(candidate) != key:
            continue
        speed_key = speed_signature(profile)
        if speed_key is None:
            continue
        laps = metadata.get("clean_laps_s") or []
        name = profile.parent.relative_to(root).as_posix()
        feedback = metadata.get("feedback_mode")
        if feedback is None and ("truth" in name or profile.parent.name.startswith("gt-")):
            feedback = "Unity feedback"
        rate = metadata.get("control_hz")
        player = metadata.get("player", "multitrack")
        verified = (player == "official" and metadata.get("result") == "completed"
                    and not metadata.get("collisions") and len(laps) >= 3)
        group = (survey.folder, key, speed_key, feedback or "sensors", rate, player, verified, compensated)
        existing = profiles.get(group)
        best_time = min(laps, default=float("inf"))
        if existing is not None and best_time >= existing[0]:
            continue
        time = f"{best_time:.3f} s best ({len(laps)} clean)" if laps else "No clean lap recorded"
        if metadata.get("collisions"):
            time += ", collision"
        if feedback and feedback != "sensors":
            time += f", {feedback}"
        if rate:
            time += f" at {rate:g} Hz"
        if compensated:
            time += " (official, timing compensated)"
        elif player == "official":
            time += " (official)"
        elif player == "multitrack":
            time += " (lockstep)"
        saved_at = profile.stat().st_mtime
        date = datetime.fromtimestamp(saved_at).strftime("%Y-%m-%d %H:%M")
        label = f"{name} | {survey.name} | {time} | {date}"
        profiles[group] = best_time, PathEntry(survey, candidate, profile, label, speed_key, rate,
                                              verified, compensated, saved_at, best_time)
    paths.extend(entry for _, entry in sorted(profiles.values(), key=lambda item: (item[0], item[1].label)))
    raced = {entry.geometry for entry in paths if entry.profile}
    for candidate in root.rglob("candidate.json"):
        if ".tuning" in candidate.relative_to(root).parts:
            continue
        info = manifest(candidate)
        survey = maps.get(Path(info.get("map_dir", "")).resolve())
        path = candidate.with_name("path.npz")
        profile = candidate.with_name("profile.npz")
        if survey is None or path in raced or not path.is_file() or not profile.is_file():
            continue
        if not identify(path) or identify(path) != identify(profile):
            continue
        speed_key = speed_signature(profile)
        if speed_key is None:
            continue
        name = candidate.parent.relative_to(root).as_posix()
        validation = info.get("lockstep_validation")
        rate = info.get("control_hz")
        if validation:
            best = validation["best_flying_s"]
            laps = validation["clean_laps"]
            result = f"{best:.3f} s best ({laps} clean) at {rate:g} Hz (lockstep)"
        else:
            best = float("inf")
            result = "No race recorded"
        label = f"{name} | {survey.name} | {result} | {path_date(path)}"
        paths.append(PathEntry(survey, path, profile, label, profile_key=speed_key, control_rate=rate,
                               saved_at=profile.stat().st_mtime, best_lap=best))
    return sorted(maps.values(), key=lambda entry: (entry.date, entry.name), reverse=True), paths
