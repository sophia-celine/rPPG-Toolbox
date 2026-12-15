import unittest

import torch

from neural_methods.model.DeepPhys import DeepPhys


class DeepPhysModelTests(unittest.TestCase):
    def test_forward_supports_channels_last_activations(self):
        model = DeepPhys(img_size=72).eval()
        inputs = torch.randn(2, 6, 72, 72).to(
            memory_format=torch.channels_last
        )

        with torch.no_grad():
            output = model(inputs)

        self.assertEqual(tuple(output.shape), (2, 1))


if __name__ == "__main__":
    unittest.main()
