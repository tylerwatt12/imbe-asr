"""Beam initialization restores the caller's garbage-collection state."""

import contextlib
import gc
import io
import sys
import types
import unittest
from unittest.mock import patch

from src.decode import BeamDecoder


class BeamInitializationTests(unittest.TestCase):
    def setUp(self):
        self.original_gc_enabled = gc.isenabled()

    def tearDown(self):
        if self.original_gc_enabled:
            gc.enable()
        else:
            gc.disable()

    def construct(self, builder):
        module = types.ModuleType("pyctcdecode")
        module.build_ctcdecoder = builder
        with patch.dict(sys.modules, {"pyctcdecode": module}), contextlib.redirect_stdout(io.StringIO()):
            return BeamDecoder(lm_path="model.bin", alpha=0.7, beta=1.2)

    def test_success_restores_enabled_gc_and_preserves_built_decoder(self):
        gc.enable()
        decoder = object()

        def build(**options):
            self.assertFalse(gc.isenabled())
            self.assertEqual(options["kenlm_model_path"], "model.bin")
            self.assertEqual(options["alpha"], 0.7)
            self.assertEqual(options["beta"], 1.2)
            return decoder

        result = self.construct(build)
        self.assertTrue(gc.isenabled())
        self.assertIs(result.decoder, decoder)

    def test_failed_build_restores_enabled_gc_and_propagates_failure(self):
        gc.enable()
        failure = RuntimeError("model could not be loaded")

        def build(**options):
            self.assertFalse(gc.isenabled())
            raise failure

        with self.assertRaises(RuntimeError) as caught:
            self.construct(build)
        self.assertIs(caught.exception, failure)
        self.assertTrue(gc.isenabled())

    def test_initially_disabled_gc_stays_disabled_after_success_or_failure(self):
        gc.disable()
        for fails in (False, True):
            with self.subTest(fails=fails):
                def build(**options):
                    self.assertFalse(gc.isenabled())
                    if fails:
                        raise ValueError("invalid language model")
                    return object()

                if fails:
                    with self.assertRaises(ValueError):
                        self.construct(build)
                else:
                    self.construct(build)
                self.assertFalse(gc.isenabled())


if __name__ == "__main__":
    unittest.main()
