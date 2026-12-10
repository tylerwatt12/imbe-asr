#!/usr/bin/env python3
"""Exercise a relocated portable bundle with synthetic frames and real inference.

The driver uses only the standard library. Model files must already be present
beside the executable; all child processes run with Hugging Face offline.
"""

import argparse
import json
import os
from pathlib import Path
import queue
import socket
import struct
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid


class SmokeFailure(RuntimeError):
    pass


def require(condition, message):
    if not condition:
        raise SmokeFailure(message)


def fixtures():
    rows = json.loads((Path(__file__).resolve().parents[1] /
                       "tests" / "imbe144-synthetic.json").read_text()) * 24
    call = {
        "version": 2, "protocol": "APCO25-PHASE1", "call_type": "GROUP",
        "to": "123", "encrypted": False,
        "frames": [{"time": index * 20, "hex": row["hex"]}
                   for index, row in enumerate(rows)],
    }
    stream = bytearray()
    for index, row in enumerate(rows):
        payload = struct.pack("<IIIQBBBB", 123, 456, 1, index * 20000, 0, 8, 0, 0)
        payload += struct.pack("<8I", *row["parameters"])
        stream += struct.pack("<2sBBI", b"SY", 2, 1, len(payload)) + payload
    return call, bytes(stream)


def isolated_environment(work):
    env = dict(os.environ)
    for name in list(env):
        if (name.startswith("PYTHON") or name.startswith("IMBE_ASR_") or
                name in {"VIRTUAL_ENV", "CONDA_PREFIX", "LD_LIBRARY_PATH",
                         "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH"}):
            env.pop(name, None)
    empty_path = work / "empty-bin"
    empty_path.mkdir()
    paths = [empty_path]
    if os.name == "nt":
        # Windows system DLLs remain available without permitting an installed
        # Python, virtual environment, compiler, or user Scripts directory.
        system_root = env.get("SystemRoot") or env.get("SYSTEMROOT")
        require(system_root, "SystemRoot is required for the Windows smoke check")
        paths.append(Path(system_root) / "System32")
    for path in paths:
        require(not any((path / name).exists() for name in ("python", "python3", "python.exe", "python3.exe")),
                "smoke-check PATH unexpectedly contains a Python executable: %s" % path)
    env.update(PATH=os.pathsep.join(map(str, paths)), HF_HUB_OFFLINE="1",
               HF_HUB_DISABLE_TELEMETRY="1", HF_HOME=str(work / "unused-hf-cache"))
    return env


def stop(process):
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def run(executable, args, work, env, timeout):
    try:
        result = subprocess.run([str(executable), *args], cwd=work, env=env,
                                text=True, encoding="utf-8", errors="replace", stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, timeout=timeout)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode(errors="replace")
        raise SmokeFailure("command exceeded %ss (%s):\n%s" % (timeout, args, output)) from None
    require(result.returncode == 0, "command failed (%s):\n%s" % (args, result.stdout))
    require("yielded no frames" not in result.stdout.lower(),
            "synthetic fixture was discarded instead of transcribed:\n%s" % result.stdout)
    return result.stdout


def remaining(deadline):
    seconds = deadline - time.monotonic()
    require(seconds > 0, "process smoke-check deadline expired")
    return seconds


def upload(url, filename, content, timeout):
    boundary = "imbe-smoke-" + uuid.uuid4().hex
    body = ("--%s\r\nContent-Disposition: form-data; name=\"file\"; "
            "filename=\"%s\"\r\nContent-Type: application/octet-stream\r\n\r\n" %
            (boundary, filename)).encode() + content + ("\r\n--%s--\r\n" % boundary).encode()
    request = urllib.request.Request(url, data=body, headers={
        "Content-Type": "multipart/form-data; boundary=" + boundary})
    try:
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request, timeout=timeout) as response:
            return response.status, json.load(response)
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


def server_check(executable, work, env, timeout, call, stream, expected):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = "http://127.0.0.1:%d" % port
    log_path = work / "server.log"
    with log_path.open("w") as log:
        process = subprocess.Popen([str(executable), "serve", "--port", str(port)],
                                   cwd=work, env=env, stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + timeout
            health = None
            while time.monotonic() < deadline:
                require(process.poll() is None, "server exited:\n" + log_path.read_text())
                try:
                    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                    with opener.open(url + "/health", timeout=min(1, remaining(deadline))) as response:
                        health = json.load(response)
                    if health.get("model_loaded"):
                        break
                except (OSError, ValueError):
                    pass
                time.sleep(0.2)
            require(health and health.get("model_loaded"), "server did not become ready:\n" + log_path.read_text())
            require(health.get("format") == "onnx", "server did not load the bundled ONNX model")
            results = {}
            for name, contents in (("synthetic.mbe", json.dumps(call).encode()),
                                   ("synthetic.dvcf", stream)):
                status, result = upload(url + "/v1/audio/transcriptions", name, contents, remaining(deadline))
                require(status == 200, "valid %s upload failed: %s %s\n%s" %
                        (name, status, result, log_path.read_text()))
                require(isinstance(result.get("text"), str) and result["text"] == expected,
                        "HTTP and CLI transcription disagree: %s" % result)
                require(isinstance(result.get("duration"), (int, float)) and result["duration"] > 0,
                        "server did not process voice frames: %s" % result)
                results[name] = result
            encrypted = dict(call, encrypted=True)
            for name, content in (("encrypted.mbe", json.dumps(encrypted).encode()),
                                  ("malformed.mbe", b"{")):
                status, result = upload(url + "/v1/audio/transcriptions", name, content, remaining(deadline))
                require(status == 422, "%s was not rejected: %s %s" % (name, status, result))
                results[name] = {"status": status, "detail": result.get("detail")}
            return {"health": health, "uploads": results}
        finally:
            stop(process)


class CapturedProcess:
    """Read launcher output through pipes on Windows, Linux, and macOS."""

    def __init__(self, executable, arguments, work, env):
        self.process = subprocess.Popen([str(executable), *arguments], cwd=work,
                                        env=env, stdin=subprocess.DEVNULL,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                        text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.output = ""
        self.lines = queue.Queue()
        self.reader = threading.Thread(target=self._read_output, daemon=True)
        self.reader.start()

    def _read_output(self):
        try:
            for line in self.process.stdout:
                self.lines.put(line.replace("\r", ""))
        finally:
            self.process.stdout.close()
            self.lines.put(None)

    def read(self, seconds):
        try:
            line = self.lines.get(timeout=max(0, seconds))
        except queue.Empty:
            return
        while True:
            if line is not None:
                self.output += line
            try:
                line = self.lines.get_nowait()
            except queue.Empty:
                return

    def until(self, text, timeout):
        deadline = time.monotonic() + timeout
        while text not in self.output and time.monotonic() < deadline:
            self.read(min(0.2, max(0, deadline - time.monotonic())))
            require(self.process.poll() is None, "watcher exited:\n" + self.output)
        require(text in self.output, "watcher did not report %r:\n%s" % (text, self.output))

    def close(self):
        stop(self.process)
        self.reader.join(timeout=5)


def watcher_check(executable, work, env, timeout, call, expected):
    watch = work / "watch with spaces"
    watch.mkdir()
    terminal = CapturedProcess(executable, ["transcribe", "--watch", str(watch)], work, env)
    deadline = time.monotonic() + timeout
    try:
        terminal.until("Watching ", remaining(deadline))
        # The upstream readiness print precedes its initial existing-file scan.
        # Let that scan finish so the fixture is a newly arriving recording.
        startup_deadline = time.monotonic() + 1.2
        while time.monotonic() < startup_deadline:
            terminal.read(min(0.2, startup_deadline - time.monotonic()))
        target = watch / "new-call.mbe"
        target.write_text("{")
        # Leave invalid JSON present through a polling pass before replacing it.
        partial_deadline = time.monotonic() + 1.5
        while time.monotonic() < partial_deadline:
            terminal.read(min(0.2, partial_deadline - time.monotonic()))
        require(terminal.process.poll() is None, "partial JSON stopped watcher:\n" + terminal.output)
        require("new-call.mbe:" not in terminal.output, "partial JSON was published as a transcript")
        (watch / "encrypted.mbe").write_text(json.dumps(dict(call, encrypted=True)))
        terminal.until("WARNING: encrypted.mbe:", remaining(deadline))
        temporary = watch / "new-call.tmp"
        temporary.write_text(json.dumps(call))
        temporary.replace(target)
        terminal.until("new-call.mbe: " + expected, remaining(deadline))
        require("Traceback" not in terminal.output, "watcher raised an unexpected exception:\n" + terminal.output)
        return {"partial_json_retried": True, "encrypted_input_survived": True,
                "transcript": expected}
    finally:
        terminal.close()


def smoke(bundle, timeout):
    executable = bundle / ("imbe-asr.exe" if os.name == "nt" else "imbe-asr")
    require(executable.is_file(), "bundle executable not found: %s" % executable)
    require((bundle / "models/base-512d-p25/model_int8.onnx").is_file(),
            "prepare the model beside the executable before running this offline smoke check")
    call, stream = fixtures()
    with tempfile.TemporaryDirectory(prefix="imbe-portable-smoke-") as directory:
        work = Path(directory).resolve()
        env = isolated_environment(work)
        print("Checking: relocated launcher help and version", flush=True)
        for flag in ("--help", "--version"):
            run(executable, [flag], work, env, timeout)
        mbe, dvcf = work / "synthetic.mbe", work / "synthetic.dvcf"
        mbe.write_text(json.dumps(call))
        dvcf.write_bytes(stream)
        print("Checking: real MBE and DVCF CLI inference", flush=True)
        output = run(executable, ["transcribe", str(mbe), str(dvcf)], work, env, timeout)
        transcripts = {}
        for path in (mbe, dvcf):
            prefix = path.name + ": "
            matches = [line[len(prefix):] for line in output.splitlines() if line.startswith(prefix)]
            require(len(matches) == 1 and matches[0].strip(),
                    "expected actual inference output for %s:\n%s" % (path.name, output))
            transcripts[path.name] = matches[0]
        require(transcripts[mbe.name] == transcripts[dvcf.name],
                "MBE and DVCF CLI output differ: %s" % transcripts)
        expected = transcripts[mbe.name]
        print("Passed: relocated launcher, real MBE/DVCF inference and matching output", flush=True)
        print("Checking: real HTTP server and uploads", flush=True)
        api = server_check(executable, work, env, timeout, call, stream, expected)
        print("Passed: HTTP health, real uploads, encrypted/malformed rejection", flush=True)
        print("Checking: real folder watcher and incomplete-file recovery", flush=True)
        watcher = watcher_check(executable, work, env, timeout, call, expected)
        print("Passed: watcher, partial JSON retry, atomic completion and invalid-input survival", flush=True)
        return {"bundle": str(bundle), "synthetic_frames": len(call["frames"]),
                "offline": True, "external_python_on_path": False,
                "cli": transcripts, "api": api, "watcher": watcher}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", required=True, type=Path)
    parser.add_argument("--timeout", type=int, default=180, help="Per-stage deadline in seconds (1-300)")
    parser.add_argument("--report", type=Path, help="Write successful smoke results as JSON")
    args = parser.parse_args()
    if not 1 <= args.timeout <= 300:
        parser.error("--timeout must be between 1 and 300")
    try:
        result = smoke(args.bundle.expanduser().resolve(), args.timeout)
    except (SmokeFailure, OSError, ValueError, subprocess.TimeoutExpired) as exc:
        parser.exit(1, "smoke check failed: %s\n" % exc)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
