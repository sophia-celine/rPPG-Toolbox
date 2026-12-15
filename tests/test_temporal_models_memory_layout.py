import unittest

import torch

from neural_methods.model.EfficientPhys import EfficientPhys
from neural_methods.model.PhysFormer import ViT_ST_ST_Compact3_TDC_gra_sharp
from neural_methods.model.TS_CAN import TSCAN


class TemporalModelMemoryLayoutTests(unittest.TestCase):
    def test_tscan_supports_channels_last_activations(self):
        model = TSCAN(frame_depth=10, img_size=72).eval()
        inputs = torch.randn(10, 6, 72, 72).to(
            memory_format=torch.channels_last
        )

        with torch.no_grad():
            output = model(inputs)

        self.assertEqual(tuple(output.shape), (10, 1))

    def test_efficientphys_supports_channels_last_activations(self):
        model = EfficientPhys(frame_depth=10, img_size=72).eval()
        inputs = torch.randn(11, 3, 72, 72).to(
            memory_format=torch.channels_last
        )

        with torch.no_grad():
            output = model(inputs)

        self.assertEqual(tuple(output.shape), (10, 1))

    def test_physformer_supports_channels_last_3d_activations(self):
        model = ViT_ST_ST_Compact3_TDC_gra_sharp(
            image_size=(16, 128, 128),
            patches=(4, 4, 4),
            dim=16,
            ff_dim=32,
            num_heads=4,
            num_layers=3,
            dropout_rate=0.0,
            theta=0.2,
        ).eval()
        inputs = torch.randn(1, 3, 16, 128, 128).to(
            memory_format=torch.channels_last_3d
        )

        with torch.no_grad():
            output, *_ = model(inputs, 2.0)

        self.assertEqual(tuple(output.shape), (1, 16))


if __name__ == "__main__":
    unittest.main()
