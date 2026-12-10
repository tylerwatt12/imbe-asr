"""Launcher routing is tested without model downloads or inference dependencies."""

import contextlib
import importlib.util
import io
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import Mock, patch


SPEC = importlib.util.spec_from_file_location(
    "portable_launcher", Path(__file__).resolve().parents[1] / "packaging" / "launcher.py")
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)
SMOKE_SPEC = importlib.util.spec_from_file_location(
    "portable_smoke", Path(__file__).resolve().parents[1] / "packaging" / "smoke.py")
smoke = importlib.util.module_from_spec(SMOKE_SPEC)
SMOKE_SPEC.loader.exec_module(smoke)


class PortableLauncherTests(unittest.TestCase):
    def test_smoke_reads_piped_output_before_child_exits(self):
        with tempfile.TemporaryDirectory() as directory:
            process = smoke.CapturedProcess(
                sys.executable,
                ["-c", "import time; print('watcher ready', flush=True); time.sleep(10)"],
                directory, dict(os.environ),
            )
            try:
                process.until("watcher ready", timeout=5)
                self.assertIsNone(process.process.poll())
                self.assertIn("watcher ready", process.output)
            finally:
                process.close()
            self.assertIsNotNone(process.process.poll())
            self.assertFalse(process.reader.is_alive())

    def test_redirected_output_flushes_complete_lines(self):
        buffer = io.BytesIO()
        stream = io.TextIOWrapper(buffer, encoding="utf-8")
        try:
            with patch.object(sys, "stdout", stream), patch.object(sys, "stderr", io.StringIO()):
                launcher._configure_output()
                stream.write("watcher ready\n")
            self.assertEqual(buffer.getvalue().splitlines(), [b"watcher ready"])
            self.assertTrue(stream.line_buffering)
        finally:
            stream.close()

    def test_help_and_version_do_not_load_inference_dependencies(self):
        for arguments in (["--help"], ["--version"], ["transcribe", "--help"], ["serve", "--help"]):
            with self.subTest(arguments=arguments), patch.dict(sys.modules, {"torch": None, "numpy": None}):
                with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(SystemExit) as caught:
                    launcher.main(arguments)
                self.assertEqual(caught.exception.code, 0)

    def test_frozen_models_follow_the_executable(self):
        with patch.object(sys, "frozen", True, create=True), patch.object(sys, "executable", "/tmp/moved bundle/imbe-asr"):
            self.assertEqual(launcher.default_model_directory(), Path("/tmp/moved bundle/models/base-512d-p25").resolve())

    def test_transcription_delegates_and_restores_arguments(self):
        script = types.ModuleType("scripts.transcribe_p25")
        captured = []
        script.main = lambda: captured.append(sys.argv[:])
        scripts = types.ModuleType("scripts")
        scripts.transcribe_p25 = script
        with tempfile.TemporaryDirectory() as directory:
            recording = Path(directory) / "call with spaces.mbe"
            recording.write_text("{}")
            previous = sys.argv
            with patch.dict(sys.modules, {"scripts": scripts, "scripts.transcribe_p25": script}):
                self.assertEqual(launcher.main([str(recording), "--greedy", "--model-dir", directory]), 0)
            self.assertIs(sys.argv, previous)
            self.assertEqual(captured, [["imbe-asr", "--model-dir", str(Path(directory).resolve()), "--greedy", "--", str(recording)]])

    def test_invalid_input_is_reported_before_loading_models(self):
        for arguments in (["transcribe"], ["--watch", "/nonexistent/imbe-asr-watch"], ["/nonexistent/call.mbe"]):
            with self.subTest(arguments=arguments), contextlib.redirect_stderr(io.StringIO()):
                with patch.object(launcher, "_transcribe") as run, self.assertRaises(SystemExit) as caught:
                    launcher.main(arguments)
                self.assertEqual(caught.exception.code, 2)
                run.assert_not_called()

    def test_server_uses_bundle_model_and_clears_inherited_lm_in_greedy_mode(self):
        script = types.ModuleType("scripts.transcribe_p25")
        for name, value in {"MODEL_FILE": "model_int8.onnx", "STATS_FILE": "stats.npz",
                            "LM_FILE": "lm/3gram.bin", "UNIGRAMS_FILE": "lm/unigrams.txt",
                            "LM_ALPHA": 0.5, "LM_BETA": 1.0, "BEAM_WIDTH": 100}.items():
            setattr(script, name, value)
        script.download_model = Mock()
        scripts = types.ModuleType("scripts")
        scripts.transcribe_p25 = script
        uvicorn = types.ModuleType("uvicorn")
        uvicorn.run = Mock()
        server_app = types.ModuleType("server.app")
        server_app.app = object()
        modules = {"scripts": scripts, "scripts.transcribe_p25": script,
                   "uvicorn": uvicorn, "server.app": server_app}
        with tempfile.TemporaryDirectory() as directory:
            for greedy in (False, True):
                arguments = ["serve", "--model-dir", directory, "--port", "8123"]
                if greedy:
                    arguments.append("--greedy")
                with patch.dict(sys.modules, modules), patch.dict(os.environ, {"IMBE_ASR_LM_PATH": "old-lm"}, clear=True):
                    self.assertEqual(launcher.main(arguments), 0)
                    self.assertEqual(os.environ["IMBE_ASR_CHECKPOINT"], str(Path(directory).resolve() / script.MODEL_FILE))
                    self.assertEqual(os.environ["IMBE_ASR_DEVICE"], "cpu")
                    if greedy:
                        self.assertNotIn("IMBE_ASR_LM_PATH", os.environ)
                    else:
                        self.assertEqual(os.environ["IMBE_ASR_LM_PATH"], str(Path(directory).resolve() / script.LM_FILE))
                script.download_model.assert_called_with(str(Path(directory).resolve()), greedy=greedy)
                uvicorn.run.assert_called_with(server_app.app, host="127.0.0.1", port=8123, reload=False, workers=1)


if __name__ == "__main__":
    unittest.main()
