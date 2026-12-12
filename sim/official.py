"""Connect a stock AutoDRIVE Unity player to the SLAM/MPC runner."""
import asyncio
import json
import os
from pathlib import Path
import subprocess
import sys
from threading import Condition, Event, Thread
from time import monotonic
from uuid import uuid4

from aiohttp import WSMsgType, web
import numpy as np

from sim.player import decode_frame
from localization.core import wrap

TRACK = "icra-2026"
STOCK_LIDAR = (-3*np.pi/4, np.deg2rad(.25), .06, 10.)
SPAWNS = {
    TRACK: np.array([.8008, 3.1583, -np.pi/2]),
    "icra-2025": np.array([.7408, 3.1583, -np.pi/2]),
}
REPLY_BUDGET = .023
POSE_LEAD = .025


def predict_pose(pose, speed, yaw_rate):
    """Advance the estimated rear axle to expected command application."""
    yaw = yaw_rate * POSE_LEAD
    direction = pose[2] + yaw / 2
    distance = speed * POSE_LEAD
    return pose + [distance * np.cos(direction), distance * np.sin(direction), yaw]


def find_player(source):
    configured = os.environ.get("ROBORACER_OFFICIAL_PLAYER")
    try:
        configured = configured or json.loads((source / "local-settings.json").read_text()).get("official_player")
    except (OSError, ValueError):
        pass
    for path in (Path(configured) if configured else None, source / "official/AutoDRIVE Simulator.exe"):
        if path and path.is_file():
            return path
    return None


class StockClock:
    """Recover continuous physics time from the official lap clock."""

    def __init__(self):
        self.lap = None
        self.offset = 0.
        self.last = -np.inf

    def update(self, lap, elapsed, last_lap):
        if self.lap is not None and lap != self.lap:
            if lap != self.lap + 1 or not np.isfinite(last_lap):
                raise RuntimeError("The official player reset during the attempt.")
            self.offset += last_lap
        self.lap = lap
        timestamp = self.offset + elapsed
        if timestamp < self.last - .01:
            raise RuntimeError("The official lap clock reset during the attempt.")
        if timestamp - self.last < .024:
            return None
        self.last = timestamp
        return timestamp


class OfficialSimulator:
    """Receive live snapshots and hold the most recent command between solves."""

    def __init__(self, player, source, output, publish, stopped, port=4567, rate=10, *, track=TRACK):
        self.player_path = Path(player).resolve()
        self.output = output.resolve()
        self.publish = publish
        self.stopped = stopped
        self.port = port
        self.rate = rate
        self.track = track
        self.command = (0., 0.)
        self.compensate_timing = False
        self.clock = StockClock()
        self.changed = Condition()
        self.shutdown = Event()
        self.ready = Event()
        self.latest = self.error = self.player = None
        self.sequence = self.consumed = 0
        sys.path.insert(0, str(source))
        from protocol import Decoder, command_fields
        self.decoder = Decoder()
        self.command_fields = command_fields

    async def _serve(self):
        self.loop = asyncio.get_running_loop()
        self.action_ready = asyncio.Event()
        peers = set()

        async def socket(request):
            if peers:
                return web.Response(status=409)
            ws = web.WebSocketResponse(max_msg_size=32*1024**2)
            await ws.prepare(request)
            peers.add(ws)
            sid = uuid4().hex
            await ws.send_str("0" + json.dumps(dict(sid=sid, upgrades=[], pingInterval=25000, pingTimeout=60000)))
            await ws.send_str("40")
            await ws.send_str('42["connect",{}]')
            try:
                async for message in ws:
                    if message.type != WSMsgType.TEXT:
                        continue
                    packet = message.data
                    if packet.startswith("2"):
                        await ws.send_str("3" + packet[1:])
                    elif packet == "40":
                        await ws.send_str("40" + json.dumps({"sid": sid}))
                    elif packet.startswith("42"):
                        event, data = json.loads(packet[2:])
                        if event == "Bridge":
                            previous = self.sequence
                            self.action_ready.clear()
                            self._receive(data)
                            if self.compensate_timing and self.sequence != previous:
                                # Let the controller answer this snapshot within a fixed budget.
                                try:
                                    await asyncio.wait_for(self.action_ready.wait(), REPLY_BUDGET)
                                except TimeoutError:
                                    pass
                            await ws.send_str(self._reply(self.command))
            except ConnectionResetError:
                pass
            except (ValueError, KeyError, RuntimeError) as exc:
                self.error = exc
            finally:
                peers.discard(ws)
                with self.changed:
                    self.changed.notify_all()
            return ws

        app = web.Application()
        app.router.add_get("/socket.io/", socket)
        runner = web.AppRunner(app)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", self.port).start()
            self.ready.set()
            while not self.shutdown.is_set():
                await asyncio.sleep(.02)
        finally:
            for ws in list(peers):
                try:
                    await ws.send_str(self._reply((0., 0.)))
                except ConnectionResetError:
                    pass
                await ws.close()
            await runner.cleanup()

    def _reply(self, action):
        if self.track == "icra-2025":
            # The 2025 stock protocol uses a global reset field.
            throttle, steering = action
            return "42" + json.dumps(["Bridge", {
                "V1 Throttle": str(throttle), "V1 Steering": str(steering), "Reset": "False",
            }])
        fields = self.command_fields({1: action})
        fields.update({"V1 Headlights": "0", "V1 Indicators": "0"})
        return "42" + json.dumps(["Bridge", fields])

    def _receive(self, data):
        required = ("LIDAR Range Array", "Lap Count", "Lap Time", "Last Lap Time")
        if not all("V1 " + field in data for field in required):
            return
        timestamp = self.clock.update(int(data["V1 Lap Count"]), float(data["V1 Lap Time"]),
                                      float(data["V1 Last Lap Time"]))
        if timestamp is not None:
            data.pop("V1 Front Camera Image", None)
            with self.changed:
                self.sequence += 1
                self.latest = timestamp, self.sequence, data
                self.changed.notify_all()

    def _server_thread(self):
        try:
            asyncio.run(self._serve())
        except Exception as exc:
            self.error = exc
        finally:
            self.ready.set()

    def __enter__(self):
        self.thread = Thread(target=self._server_thread, daemon=True)
        self.thread.start()
        try:
            if not self.ready.wait(5) or self.error:
                raise RuntimeError(f"Could not start the official bridge on port {self.port}: {self.error}")
            args = [str(self.player_path), "-ip", "127.0.0.1", "-port", str(self.port),
                    "-force-d3d11", "-job-worker-count", "2", "-screen-fullscreen", "0",
                    "-screen-width", "1000", "-screen-height", "650",
                    "-logFile", str(self.output / "official-unity.log")]
            self.player = subprocess.Popen(args, cwd=self.player_path.parent)
            self.publish({"status": f"Official {self.track} at {self.rate:g} Hz. Open the player menu and click Connect on 127.0.0.1:{self.port}."})
            self.current = self._next_frame(timeout=90)
            origin = self.current.truth
            spawn = SPAWNS[self.track]
            if (np.linalg.norm(origin[:2] - spawn[:2]) > .30
                    or abs(wrap(origin[2] - spawn[2])) > .30
                    or self.current.truth_speed > .25):
                raise RuntimeError(f"Start the official {self.track} player at its normal spawn before connecting.")
            self.origin = origin
            return self
        except BaseException:
            self.__exit__()
            raise

    def _next_frame(self, timeout):
        deadline = monotonic() + timeout
        with self.changed:
            while self.sequence <= self.consumed:
                if self.error:
                    raise RuntimeError(str(self.error))
                if self.stopped() or self.player.poll() is not None:
                    raise RuntimeError("The official player was stopped.")
                if monotonic() >= deadline:
                    raise RuntimeError(f"No new telemetry from the official {self.track} player.")
                self.changed.wait(.1)
            timestamp, self.consumed, data = self.latest
        value = self.decoder.decode(data, 1)
        frame = decode_frame(value, timestamp, self.consumed, STOCK_LIDAR)
        if "Linear Velocity" not in value.fields:
            frame.truth_speed = abs(float(value.fields["Speed"]))
        return frame

    def frame(self):
        return self.current

    def step(self, throttle, steer):
        self.command = throttle, steer
        if self.compensate_timing:
            self.loop.call_soon_threadsafe(self._action_processed, self.consumed)
        return self._next_frame(timeout=4)

    def _action_processed(self, sequence):
        if self.sequence == sequence:
            self.action_ready.set()

    def __exit__(self, *_):
        self.command = (0., 0.)
        self.shutdown.set()
        self.thread.join(2)
        if self.player is not None and self.player.poll() is None:
            self.player.terminate()
            try:
                self.player.wait(5)
            except subprocess.TimeoutExpired:
                self.player.kill()
                self.player.wait()
