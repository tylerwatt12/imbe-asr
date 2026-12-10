"""The ONNX length input has one fixed dtype on every operating system."""

from types import SimpleNamespace
import unittest

import numpy as np

from src.inference import OnnxModel


class OnnxModelTests(unittest.TestCase):
    def test_windows_int32_lengths_follow_the_model_int64_contract(self):
        class Session:
            def get_inputs(self):
                return [SimpleNamespace(name="features"), SimpleNamespace(name="lengths")]

            def run(self, outputs, feeds):
                self.feeds = feeds
                if feeds["lengths"].dtype != np.int64:
                    raise TypeError("ONNX requires tensor(int64) lengths")
                return [np.zeros((1, 3, 40), np.float32), feeds["lengths"]]

        session = Session()
        features = np.zeros((1, 3, 170), np.float32)
        probabilities, lengths = OnnxModel(session)(features, np.array([3], dtype=np.int32))
        self.assertIs(session.feeds["features"], features)
        np.testing.assert_array_equal(lengths, np.array([3], dtype=np.int64))
        self.assertEqual(probabilities.shape, (1, 3, 40))


if __name__ == "__main__":
    unittest.main()
