import unittest

import torch

from src.models.frontend.cnn_3d_2d import Conv3D2DFrontend


class TestConv3D2DFrontend(unittest.TestCase):
    def test_default_forward_and_backward_on_single_88x88_clip(self):
        frontend = Conv3D2DFrontend()
        videos = torch.randn(1, 1, 6, 88, 88, requires_grad=True)
        video_lens = torch.tensor([6], dtype=torch.long)

        feats, out_lens = frontend(videos, video_lens)

        self.assertEqual(feats.shape, (1, 6, 256))
        self.assertEqual(out_lens.shape, (1,))
        torch.testing.assert_close(out_lens, video_lens)
        self.assertTrue(torch.isfinite(feats).all().item())

        loss = feats.square().mean()
        loss.backward()

        for name, tensor in (
            ("input video", videos),
            ("stem3d conv", frontend.stem3d[0].weight),
            ("backbone2d first conv", frontend.backbone2d[0].conv1.weight),
            ("backbone2d last conv", frontend.backbone2d[-1].conv2.weight),
        ):
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)

    def test_padded_batch_zeros_padding_and_ignores_padded_input_values(self):
        frontend = Conv3D2DFrontend(
            stem_channels=8, stage_channels=(8, 16), out_dim=12
        ).eval()
        gen = torch.Generator().manual_seed(7)
        videos = torch.randn(2, 1, 6, 32, 32, generator=gen)
        video_lens = torch.tensor([6, 3], dtype=torch.long)

        altered = videos.clone()
        altered[1, :, 3:] = 999.0

        with torch.no_grad():
            feats, out_lens = frontend(videos, video_lens)
            altered_feats, _ = frontend(altered, video_lens)

        self.assertEqual(feats.shape, (2, 6, 12))
        torch.testing.assert_close(out_lens, video_lens)
        torch.testing.assert_close(feats[1, 3:], torch.zeros_like(feats[1, 3:]))
        torch.testing.assert_close(altered_feats[1, :3], feats[1, :3])

    def test_temporal_stride_and_alternate_spatial_sizes(self):
        frontend = Conv3D2DFrontend(
            stem_channels=8,
            stage_channels=(8, 16),
            out_dim=16,
            temporal_kernel=3,
            temporal_stride=2,
        ).eval()
        videos = torch.randn(2, 1, 7, 64, 64)
        video_lens = torch.tensor([7, 4], dtype=torch.long)

        with torch.no_grad():
            feats, out_lens = frontend(videos, video_lens)

        self.assertEqual(feats.shape, (2, 4, 16))
        torch.testing.assert_close(out_lens, torch.tensor([4, 2], dtype=torch.long))
        torch.testing.assert_close(feats[1, 2:], torch.zeros_like(feats[1, 2:]))

    def test_rejects_invalid_shapes_and_lengths(self):
        frontend = Conv3D2DFrontend(stem_channels=4, stage_channels=(4,), out_dim=4)
        with self.assertRaises(ValueError):
            frontend(torch.randn(1, 4, 32, 32), torch.tensor([4]))
        with self.assertRaises(ValueError):
            frontend(torch.randn(2, 1, 4, 32, 32), torch.tensor([4, 5]))
        with self.assertRaises(ValueError):
            frontend(torch.randn(1, 1, 4, 32, 32), torch.tensor([0]))

    def test_train_mode_excludes_padding_from_batchnorm_and_builds_resnet18(self):
        default_b0 = Conv3D2DFrontend()
        self.assertEqual(len(default_b0.backbone2d), 3)
        self.assertEqual(default_b0.norm_type, "batch")

        resnet18 = Conv3D2DFrontend(
            stage_channels=(64, 128, 256, 512),
            blocks_per_stage=(2, 2, 2, 2),
            norm_type="group",
        )
        self.assertEqual(len(resnet18.backbone2d), 8)

        frontend = Conv3D2DFrontend(
            stem_channels=8,
            stage_channels=(8, 16),
            blocks_per_stage=(2, 2),
            out_dim=12,
            norm_type="batch",
        ).train()
        gen = torch.Generator().manual_seed(17)
        videos = torch.randn(2, 1, 6, 32, 32, generator=gen)
        video_lens = torch.tensor([6, 3], dtype=torch.long)

        altered = videos.clone()
        altered[1, :, 3:] = 999.0

        with torch.no_grad():
            feats, _ = frontend(videos, video_lens)
            altered_feats, _ = frontend(altered, video_lens)

        torch.testing.assert_close(feats[1, 3:], torch.zeros_like(feats[1, 3:]))
        torch.testing.assert_close(altered_feats[1, :3], feats[1, :3])
        torch.testing.assert_close(altered_feats[0, :6], feats[0, :6])

    def test_eval_mode_is_invariant_to_batch_padding_for_all_norms(self):
        gen = torch.Generator().manual_seed(23)
        short_clip = torch.randn(1, 1, 5, 32, 32, generator=gen)
        long_clip = torch.randn(1, 1, 15, 32, 32, generator=gen)
        batched = torch.zeros(2, 1, 15, 32, 32)
        batched[0, :, :5] = short_clip[0]
        batched[1] = long_clip[0]

        for norm_type in ("group", "batch", "layer"):
            with self.subTest(norm_type=norm_type):
                frontend = Conv3D2DFrontend(
                    stem_channels=8,
                    stage_channels=(8, 16),
                    out_dim=12,
                    norm_type=norm_type,
                ).eval()
                with torch.no_grad():
                    single_out, _ = frontend(short_clip, torch.tensor([5], dtype=torch.long))
                    batch_out, _ = frontend(batched, torch.tensor([5, 15], dtype=torch.long))
                torch.testing.assert_close(
                    batch_out[0, :5], single_out[0, :5], atol=1e-5, rtol=1e-4
                )


if __name__ == "__main__":
    unittest.main()
