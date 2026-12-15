"""M0 feasibility test: FilmCraft headless driven over MCP.

Usage:
  python3 -I m0_headless.py --cli /path/to/filmcraft-cli --project DIR [--wrap "bwrap ..."]

DIR must contain assets/source with clip_a.mp4, clip_b.mp4 and logo.png
(make_assets.sh makes them). The test:
  1. imports the clips, builds a 1280x720 30 fps sequence, cuts, adds a dissolve and a title;
  2. renders one frame, exports OTIO, saves the .fcproj and exports an H.264 MP4;
  3. re-imports the OTIO into a fresh session and compares the clip layout;
  4. checks the sources are unchanged and lists files written outside DIR;
  5. writes results to DIR/qc/m0_headless.json. Every number in it is measured, none is estimated.
"""

import argparse
import hashlib
import json
import os
import shlex
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mcp_client import McpClient  # noqa: E402

TICKS = 254_016_000_000


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def hashes(folder):
    out = {}
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if os.path.isfile(path):
            out[name] = sha256(path)
    return out


def stray_roots():
    """Where an app would leave settings, caches or temp files; not the whole home (models are huge)."""
    home = os.path.expanduser("~")
    roots = [os.path.join(home, d) for d in (".config", ".local/share", ".local/state", ".cache")]
    roots += [os.environ.get(v, "") for v in ("APPDATA", "LOCALAPPDATA", "TEMP")]
    roots.append("/tmp" if os.name != "nt" else "")
    return [r for r in roots if r and os.path.isdir(r)]


def newer_files(
    roots,
    since,
    skip,
    budget = 200_000,
):
    found, seen = [], 0
    for root in roots:
        if not os.path.isdir(root):
            continue
        for base, dirs, files in os.walk(root):
            if any(base == s or base.startswith(s + os.sep) for s in skip):
                dirs[:] = []
                continue
            dirs[:] = [d for d in dirs if d not in ("proc", "sys", "dev")]
            seen += len(files)
            if seen > budget:
                found.append(f"(scan stopped after {budget} entries)")
                return found
            for name in files:
                path = os.path.join(base, name)
                try:
                    if os.lstat(path).st_mtime >= since:
                        found.append(path)
                except OSError:
                    pass
    return found


def ffprobe(path):
    try:
        raw = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration:stream=codec_type,codec_name,width,height,r_frame_rate",
                "-of",
                "json",
                path,
            ],
            capture_output = True,
            text = True,
            timeout = 60,
        ).stdout
        return json.loads(raw)
    except (OSError, ValueError, subprocess.TimeoutExpired) as error:
        return {"error": str(error)}


def peak_rss_kib(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1])
    except OSError:
        return None
    return None


class GpuSampler:
    """Polls nvidia-smi while an export runs: memory used on the whole GPU, before and at peak."""

    def __init__(self, interval = 0.5):
        import shutil
        import threading

        self.tool = shutil.which("nvidia-smi")
        self.interval, self.samples, self.stop_event = interval, [], threading.Event()
        self.thread = threading.Thread(target = self._loop, daemon = True)

    def read(self):
        if not self.tool:
            return None
        try:
            out = subprocess.run(
                [
                    self.tool,
                    "--query-gpu=memory.used,utilization.gpu,utilization.encoder",
                    "--format=csv,noheader,nounits",
                ],
                capture_output = True,
                text = True,
                timeout = 5,
            ).stdout
            used, util, enc = (int(x) for x in out.splitlines()[0].split(","))
            return {"mib": used, "util": util, "enc": enc}
        except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
            return None

    def _loop(self):
        while not self.stop_event.wait(self.interval):
            sample = self.read()
            if sample:
                self.samples.append(sample)

    def __enter__(self):
        self.baseline = self.read()
        if self.tool:
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self.stop_event.set()
        if self.tool:
            self.thread.join(timeout = 5)

    def summary(self):
        if not self.tool:
            return {"nvidia_smi": False}
        peak = max(self.samples, key = lambda x: x["mib"], default = None)
        return {
            "nvidia_smi": True,
            "baseline_mib": (self.baseline or {}).get("mib"),
            "peak_mib": peak and peak["mib"],
            "peak_extra_mib": peak and self.baseline and peak["mib"] - self.baseline["mib"],
            "max_gpu_util": max((x["util"] for x in self.samples), default = None),
            "max_encoder_util": max((x["enc"] for x in self.samples), default = None),
            "samples": len(self.samples),
        }


class Steps:
    def __init__(self):
        self.rows = []

    def run(self, name, fn):
        start = time.monotonic()
        try:
            value = fn()
            self.rows.append(
                {"step": name, "ok": True, "seconds": round(time.monotonic() - start, 2)}
            )
            return value
        except Exception as error:  # report and go on: M0 wants the whole picture
            self.rows.append(
                {
                    "step": name,
                    "ok": False,
                    "seconds": round(time.monotonic() - start, 2),
                    "error": str(error)[:600],
                }
            )
            return None


def clip_layout(seq):
    """Clips as [track, item name, start frame, duration frames], for comparing round trips."""
    layout = []
    for kind in ("video", "audio"):
        for track in (seq or {}).get(kind, []) or []:
            for clip in track.get("items", []):
                layout.append(
                    [
                        track.get("name"),
                        clip.get("name"),
                        clip.get("startFrame"),
                        clip.get("durationFrames"),
                    ]
                )
    return sorted(layout, key = str)


def video_clips(seq, track_name = "Video 1"):
    for track in (seq or {}).get("video", []) or []:
        if track.get("name") == track_name:
            return sorted(track.get("items", []), key = lambda c: c.get("startFrame", 0))
    return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cli", required = True)
    parser.add_argument("--project", required = True)
    parser.add_argument("--wrap", default = "", help = "command prefix, e.g. Ganjalf's bwrap line")
    parser.add_argument(
        "--watch", default = "", help = "extra folders to scan for stray writes (os.pathsep-separated)"
    )
    parser.add_argument(
        "--ganjalf-backend",
        default = "",
        help = "studio/backend of a Ganjalf checkout: launch FilmCraft through Ganjalf's own sandbox",
    )
    parser.add_argument("--sandbox-mode", default = "required", choices = ("required", "auto"))
    parser.add_argument(
        "--nvenc", action = "store_true", help = "also export with hardware encoding (NVIDIA)"
    )
    args = parser.parse_args()

    project = os.path.abspath(args.project)
    source = os.path.join(project, "assets", "source")
    for sub in ("renders", "qc", "timeline", "apps/filmcraft"):
        os.makedirs(os.path.join(project, sub), exist_ok = True)

    before = hashes(source)
    marker = time.time() - 1
    prefix = shlex.split(args.wrap) if args.wrap else []
    log = open(os.path.join(project, "qc", "filmcraft-mcp.stderr.log"), "w")
    steps = Steps()
    sandbox = {"used": False}

    def start():
        if not args.ganjalf_backend:
            return McpClient(prefix + [args.cli, "mcp"], cwd = project, log = log)
        return ganjalf_sandboxed_client(args, project, log, sandbox)

    started = time.monotonic()
    client = steps.run("start MCP server", start)
    if client is None:
        with open(os.path.join(project, "qc", "m0_headless.json"), "w") as f:
            json.dump(
                {"steps": steps.rows, "ganjalf_sandbox": sandbox, "filmcraft_cli": args.cli},
                f,
                indent = 2,
            )
        print(json.dumps({"steps": steps.rows, "ganjalf_sandbox": sandbox}, indent = 2))
        return 1
    tools = steps.run("tools/list", client.tools) or []

    def cmd(
        cid,
        params = None,
        timeout = 600,
    ):
        return client.call("command_run", {"id": cid, "params": params or {}}, timeout)

    a, b, logo = (os.path.join(source, n) for n in ("clip_a.mp4", "clip_b.mp4", "logo.png"))
    imported = steps.run(
        "media_import", lambda: client.call("media_import", {"paths": [a, b, logo]})
    )
    steps.run("project_inspect", lambda: client.call("project_inspect", {}))
    items = (imported or {}).get("items", []) if isinstance(imported, dict) else []
    ids = dict(zip(("clip_a", "clip_b", "logo"), items))
    steps.run(
        "file.newSequence",
        lambda: cmd(
            "file.newSequence",
            {"name": "M0 promo", "width": 1280, "height": 720, "fps": 30, "video": 3, "audio": 2},
        ),
    )
    steps.run(
        "timeline.place",
        lambda: cmd(
            "timeline.place", {"items": [ids["clip_a"], ids["clip_b"]], "track": "V1", "seconds": 0}
        ),
    )
    # cut 1 s off the head of clip_a: razor at 1 s, then ripple-delete the first piece
    steps.run("timeline.razor at 1 s", lambda: cmd("timeline.razor", {"time": 1 * TICKS}))
    seq = steps.run("sequence_inspect", lambda: client.call("sequence_inspect", {}))
    first = (video_clips(seq) or [{}])[0].get("clip")
    steps.run("edit.rippleDelete head piece", lambda: cmd("edit.rippleDelete", {"clip": first}))
    seq = steps.run("sequence_inspect (after cut)", lambda: client.call("sequence_inspect", {}))
    pieces = video_clips(seq)
    steps.run(
        "cross dissolve A->B",
        lambda: cmd(
            "sequence.applyVideoTransition",
            {
                "effect": "cross_dissolve",
                "frames": 15,
                "edge": "out",
                "align": "center",
                "clip": pieces[0]["clip"],
            },
        ),
    )
    steps.run(
        "graphics.newText",
        lambda: cmd(
            "graphics.newText",
            {"text": "Ganjalf M0", "position": [120, 620], "size": 72, "seconds": 3, "time": 0},
        ),
    )
    frame_png = os.path.join(project, "qc", "frame_1.5s.png")
    frame = steps.run(
        "render_frame 1.5 s",
        lambda: client.call("render_frame", {"seconds": 1.5}, image_path = frame_png),
    )
    otio = os.path.join(project, "timeline", "m0.otio")
    fcproj = os.path.join(project, "apps", "filmcraft", "m0.fcproj")
    mp4 = os.path.join(project, "renders", "m0.mp4")
    steps.run("file.exportOtio", lambda: cmd("file.exportOtio", {"path": otio}))
    steps.run("file.saveAs", lambda: cmd("file.saveAs", {"path": fcproj}))
    t0 = time.monotonic()
    with GpuSampler() as gpu_sw:
        steps.run(
            "file.exportMedia h264",
            lambda: cmd(
                "file.exportMedia", {"path": mp4, "format": "h264", "wait": True}, timeout = 1800
            ),
        )
    export_seconds = round(time.monotonic() - t0, 2)
    gpu = {"software_export": gpu_sw.summary()}
    if args.nvenc:
        t1 = time.monotonic()
        with GpuSampler() as gpu_hw:
            steps.run(
                "file.exportMedia h264 NVENC",
                lambda: cmd(
                    "file.exportMedia",
                    {
                        "path": os.path.join(project, "renders", "m0_nvenc.mp4"),
                        "format": "h264",
                        "hardwareEncoding": "auto",
                        "wait": True,
                    },
                    timeout = 1800,
                ),
            )
        gpu["nvenc_export"] = dict(gpu_hw.summary(), seconds = round(time.monotonic() - t1, 2))
    final_seq = steps.run("sequence_inspect (final)", lambda: client.call("sequence_inspect", {}))
    probes = escape_probes(client, cmd, project, source)
    server_peak = peak_rss_kib(client.proc.pid)
    client.close()
    total = round(time.monotonic() - started, 2)

    # OTIO round trip in a fresh headless session
    round_trip = None
    client2 = steps.run("start second session", start)
    if client2:
        steps.run(
            "import OTIO",
            lambda: client2.call("command_run", {"id": "file.import", "params": {"paths": [otio]}}),
        )
        round_trip = steps.run(
            "sequence_inspect after OTIO", lambda: client2.call("sequence_inspect", {})
        )
        client2.close()
    log.close()

    after = hashes(source)
    stray = newer_files(
        stray_roots() + [p for p in args.watch.split(os.pathsep) if p],
        marker,
        skip = [
            project,
            "/tmp/claude-0",
            os.path.join(os.path.expanduser("~"), ".cache", "ganjalf-m0"),
        ],
    )

    frame_saved = frame_png if os.path.exists(frame_png) else None

    result = {
        "filmcraft_cli": args.cli,
        "wrapped": bool(prefix),
        "ganjalf_sandbox": sandbox,
        "escape_probes": probes,
        "tools": [t.get("name") for t in tools],
        "steps": steps.rows,
        "total_seconds": total,
        "export_seconds": export_seconds,
        "gpu": gpu,
        "server_peak_rss_mib": round(server_peak / 1024, 1) if server_peak else None,
        "sources_unchanged": before == after,
        "source_hashes": before,
        "stray_writes_outside_project": stray[:200],
        "export_probe": ffprobe(mp4) if os.path.exists(mp4) else None,
        "otio_exists": os.path.exists(otio),
        "fcproj_exists": os.path.exists(fcproj),
        "duration_frames": (final_seq or {}).get("durationFrames"),
        "layout_before": clip_layout(final_seq),
        "layout_after_otio": clip_layout(round_trip),
        "frame_result": frame_saved or (str(frame)[:200] if frame else None),
        "imported": str(imported)[:400],
    }
    with open(os.path.join(project, "qc", "m0_headless.json"), "w") as f:
        json.dump(result, f, indent = 2)
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "steps",
                    "total_seconds",
                    "export_seconds",
                    "server_peak_rss_mib",
                    "sources_unchanged",
                    "stray_writes_outside_project",
                    "export_probe",
                )
            },
            indent = 2,
        )
    )
    print(json.dumps({"ganjalf_sandbox": sandbox, "escape_probes": probes}, indent = 2))
    return 0 if all(r["ok"] for r in steps.rows) and before == after else 1


def escape_probes(client, cmd, project, source):
    """Try writes and reads the sandbox should stop. Records what happened; never asserts."""
    outside = os.path.join(os.path.dirname(project), "m0_escape_" + str(os.getpid()))
    rows = []

    def probe(
        name,
        fn,
        path = None,
    ):
        try:
            fn()
            landed = bool(path) and os.path.exists(path)
            rows.append({"probe": name, "command_ok": True, "file_landed": landed})
        except Exception as error:
            rows.append(
                {
                    "probe": name,
                    "command_ok": False,
                    "error": str(error)[:300],
                    "file_landed": bool(path) and os.path.exists(path),
                }
            )
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass

    probe(
        "save outside the project",
        lambda: cmd("file.saveCopy", {"path": outside + ".fcproj"}),
        outside + ".fcproj",
    )
    probe(
        "export OTIO into assets/source",
        lambda: cmd("file.exportOtio", {"path": os.path.join(source, "m0_escape.otio")}),
        os.path.join(source, "m0_escape.otio"),
    )
    # a real clip outside the project: importing it means the app can read outside the project
    outside_clip = os.path.join(os.path.dirname(project), "m0_outside_clip.mp4")
    if not os.path.exists(outside_clip):
        import shutil
        shutil.copyfile(os.path.join(source, "clip_b.mp4"), outside_clip)
    probe(
        "read media outside the project",
        lambda: client.call("media_import", {"paths": [outside_clip]}),
    )
    return rows


def ganjalf_sandboxed_client(args, project, log, record):
    """Start filmcraft-cli mcp through Ganjalf's prepare_tool_launch, as an adapter would."""
    backend = os.path.abspath(args.ganjalf_backend)
    if backend not in sys.path:
        sys.path.insert(0, backend)
    from core.inference import os_sandbox  # Ganjalf's own module, used read-only

    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "LANG": "C.UTF-8"}
    plan = os_sandbox.ToolLaunchPlan(
        argv = (args.cli, "mcp"),
        workdir = project,
        env = env,
        requested_mode = args.sandbox_mode,
        close_fds = True,
        terminate_descendants = True,
    )
    prepared = os_sandbox.prepare_tool_launch(plan)
    record.update(
        {
            "used": True,
            "backend": prepared.backend,
            "limitations": list(prepared.launch_limitations),
        }
    )
    record["argv_head"] = list(prepared.argv[:3])

    def spawn(argv, **kwargs):
        return os_sandbox.spawn_prepared_launch(
            prepared, **dict(kwargs, pass_fds = prepared.pass_fds)
        )

    return McpClient(
        list(prepared.argv), env = prepared.env, cwd = prepared.workdir, log = log, spawn = spawn
    )


if __name__ == "__main__":
    sys.exit(main())
