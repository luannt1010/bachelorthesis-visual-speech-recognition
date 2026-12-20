from pathlib import Path
import unittest

import torch
from torch import nn

from src.models.decoder.conformer_encoder import ConformerEncoder
from src.models.decoder.rnn_decoder import RNNDecoder
from src.models.frontend.video_vit import VideoViTFrontend
from src.models.vsr_seq2seq import VSRSeq2Seq, build_vsr_seq2seq
from src.train.config_io import load_yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 12


class TestVideoViTFrontend(unittest.TestCase):
    def test_default_forward_and_backward_on_single_88x88_clip(self):
        frontend = VideoViTFrontend(num_layers=2, dropout=0.0)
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
            ("tubelet_embed", frontend.tubelet_embed.weight),
            ("cls_token", frontend.cls_token),
            ("pos_embed", frontend.pos_embed),
            ("encoder layer0", frontend.encoder.layers[0].linear1.weight),
        ):
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)

    def test_padded_batch_zeros_padding_and_ignores_padded_input_values(self):
        frontend = VideoViTFrontend(
            img_size=32,
            patch_size=8,
            embed_dim=32,
            out_dim=24,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
        ).eval()
        gen = torch.Generator().manual_seed(13)
        videos = torch.randn(2, 1, 6, 32, 32, generator=gen)
        video_lens = torch.tensor([6, 3], dtype=torch.long)

        altered = videos.clone()
        altered[1, :, 3:] = 999.0

        with torch.no_grad():
            feats, out_lens = frontend(videos, video_lens)
            altered_feats, _ = frontend(altered, video_lens)

        self.assertEqual(feats.shape, (2, 6, 24))
        torch.testing.assert_close(out_lens, video_lens)
        torch.testing.assert_close(feats[1, 3:], torch.zeros_like(feats[1, 3:]))
        torch.testing.assert_close(altered_feats[1, :3], feats[1, :3])

    def test_mean_pool_temporal_stride_and_interpolated_spatial_sizes(self):
        frontend = VideoViTFrontend(
            img_size=88,
            patch_size=8,
            tubelet_size=3,
            temporal_stride=2,
            embed_dim=32,
            out_dim=16,
            num_layers=1,
            num_heads=4,
            dropout=0.0,
            pool="mean",
        ).eval()
        for spatial in ((64, 64), (96, 96), (50, 50)):
            with self.subTest(spatial=spatial):
                videos = torch.randn(2, 1, 7, spatial[0], spatial[1])
                video_lens = torch.tensor([7, 4], dtype=torch.long)
                with torch.no_grad():
                    feats, out_lens = frontend(videos, video_lens)
                self.assertEqual(feats.shape, (2, 4, 16))
                torch.testing.assert_close(
                    out_lens, torch.tensor([4, 2], dtype=torch.long)
                )
                torch.testing.assert_close(feats[1, 2:], torch.zeros_like(feats[1, 2:]))

    def test_rejects_invalid_args_and_inputs(self):
        with self.assertRaises(ValueError):
            VideoViTFrontend(tubelet_size=2)
        with self.assertRaises(ValueError):
            VideoViTFrontend(embed_dim=30, num_heads=4)
        with self.assertRaises(ValueError):
            VideoViTFrontend(pool="max")

        frontend = VideoViTFrontend(
            img_size=32, patch_size=8, embed_dim=16, out_dim=16, num_layers=1, num_heads=2
        )
        with self.assertRaises(ValueError):
            frontend(torch.randn(1, 4, 32, 32), torch.tensor([4]))
        with self.assertRaises(ValueError):
            frontend(torch.randn(1, 2, 4, 32, 32), torch.tensor([4]))
        with self.assertRaises(ValueError):
            frontend(torch.randn(2, 1, 4, 32, 32), torch.tensor([4, 5]))
        with self.assertRaises(ValueError):
            frontend(torch.randn(1, 1, 4, 32, 32), torch.tensor([0]))

    def test_p1_yaml_config_and_end_to_end_vsr_seq2seq(self):
        cfg = load_yaml(REPO_ROOT / "configs" / "p1_vit_conformer.yaml")
        model = build_vsr_seq2seq(
            cfg["model"],
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        self.assertIsInstance(model, VSRSeq2Seq)
        self.assertIsInstance(model.frontend, VideoViTFrontend)
        self.assertIsInstance(model.encoder, ConformerEncoder)
        self.assertIsInstance(model.decoder, RNNDecoder)

        # Dùng bản nhỏ để test forward/backward/greedy_decode nhanh trên CPU.
        small_cfg = {
            "frontend": {
                "type": "video_vit",
                "img_size": 32,
                "patch_size": 8,
                "tubelet_size": 3,
                "temporal_stride": 1,
                "embed_dim": 16,
                "out_dim": 16,
                "num_layers": 1,
                "num_heads": 2,
                "dropout": 0.0,
            },
            "encoder": {
                "type": "conformer",
                "d_model": 16,
                "num_layers": 1,
                "num_heads": 2,
                "dropout_rate": 0.0,
            },
            "decoder": {
                "type": "rnn",
                "cell_type": "gru",
                "hidden_dim": 16,
                "embed_dim": 8,
                "num_layers": 2,
                "decoder_dropout": 0.0,
            },
        }
        small_model = build_vsr_seq2seq(
            small_cfg,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        videos = torch.randn(2, 1, 5, 32, 32)
        video_lens = torch.tensor([5, 3], dtype=torch.long)
        tgt_in = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 7, PAD_ID, PAD_ID]])
        tgt_out = torch.tensor([[4, 5, 6, EOS_ID], [7, EOS_ID, PAD_ID, PAD_ID]])

        logits = small_model(videos, video_lens, tgt_in)
        self.assertEqual(logits.shape, (2, 4, VOCAB_SIZE))
        loss = nn.CrossEntropyLoss(ignore_index=PAD_ID)(
            logits.transpose(1, 2), tgt_out
        )
        loss.backward()

        for part_name, module in (
            ("frontend", small_model.frontend),
            ("encoder", small_model.encoder),
            ("decoder", small_model.decoder),
        ):
            with self.subTest(part=part_name):
                grads = [p.grad for p in module.parameters() if p.grad is not None]
                self.assertTrue(any(torch.count_nonzero(g).item() > 0 for g in grads))

        small_model.eval()
        pred_ids = small_model.greedy_decode(videos, video_lens, max_len=6)
        self.assertEqual(pred_ids.size(0), 2)
        self.assertGreaterEqual(pred_ids.size(1), 1)
        self.assertLessEqual(pred_ids.size(1), 6)

    def test_pretrained_load_and_gradual_unfreeze(self):
        from tempfile import TemporaryDirectory

        with self.assertRaises(ValueError):
            VideoViTFrontend(freeze_warmup_epochs=2)

        with TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "pretrained_vit.pt"
            fake_state = {
                "patch_embed.proj.weight": torch.randn(16, 3, 8, 8),
                "patch_embed.proj.bias": torch.randn(16),
                "pos_embed": torch.randn(1, 17, 16),  # 1 cls + 4x4 grid
            }
            for i in range(2):
                fake_state[f"blocks.{i}.norm1.weight"] = torch.ones(16)
                fake_state[f"blocks.{i}.norm1.bias"] = torch.zeros(16)
                fake_state[f"blocks.{i}.norm2.weight"] = torch.ones(16)
                fake_state[f"blocks.{i}.norm2.bias"] = torch.zeros(16)
                fake_state[f"blocks.{i}.attn.qkv.weight"] = torch.randn(48, 16)
                fake_state[f"blocks.{i}.attn.qkv.bias"] = torch.zeros(48)
                fake_state[f"blocks.{i}.attn.proj.weight"] = torch.randn(16, 16)
                fake_state[f"blocks.{i}.attn.proj.bias"] = torch.zeros(16)
                fake_state[f"blocks.{i}.mlp.fc1.weight"] = torch.randn(64, 16)
                fake_state[f"blocks.{i}.mlp.fc1.bias"] = torch.zeros(64)
                fake_state[f"blocks.{i}.mlp.fc2.weight"] = torch.randn(16, 64)
                fake_state[f"blocks.{i}.mlp.fc2.bias"] = torch.zeros(16)
            torch.save(fake_state, ckpt_path)

            bad_ckpt_path = Path(tmpdir) / "empty_encoder_vit.pt"
            torch.save(
                {"patch_embed.proj.weight": torch.randn(16, 3, 8, 8)}, bad_ckpt_path
            )
            with self.assertRaises(ValueError):
                VideoViTFrontend(
                    in_channels=1,
                    img_size=32,
                    patch_size=8,
                    tubelet_size=3,
                    embed_dim=16,
                    out_dim=12,
                    num_layers=2,
                    num_heads=2,
                    pretrained_path=str(bad_ckpt_path),
                )

            frontend = VideoViTFrontend(
                in_channels=1,
                img_size=32,
                patch_size=8,
                tubelet_size=3,
                embed_dim=16,
                out_dim=12,
                num_layers=2,
                num_heads=2,
                pretrained_path=str(ckpt_path),
                freeze_warmup_epochs=2,
                unfreeze_layers_per_epoch=1,
            )

            # Warmup epochs 1 & 2: backbone frozen, proj trainable
            for ep in (1, 2):
                frontend.configure_finetune_epoch(ep)
                self.assertFalse(frontend.tubelet_embed.weight.requires_grad)
                self.assertFalse(frontend.encoder.layers[0].linear1.weight.requires_grad)
                self.assertFalse(frontend.encoder.layers[1].linear1.weight.requires_grad)
                self.assertTrue(frontend.proj.weight.requires_grad)

            # Epoch 3: top 1 layer unfrozen
            frontend.configure_finetune_epoch(3)
            self.assertFalse(frontend.encoder.layers[0].linear1.weight.requires_grad)
            self.assertTrue(frontend.encoder.layers[1].linear1.weight.requires_grad)

            # Epoch 4: all layers + tubelet_embed unfrozen
            frontend.configure_finetune_epoch(4)
            self.assertTrue(frontend.encoder.layers[0].linear1.weight.requires_grad)
            self.assertTrue(frontend.tubelet_embed.weight.requires_grad)

    def test_adapt_patch_weight_preserves_output_magnitude(self):
        from src.models.frontend.video_vit import _adapt_patch_weight

        # RGB constant kernel 16x16 -> grayscale 8x8 with tubelet_size=1
        src = torch.full((4, 3, 16, 16), 0.25)
        adapted = _adapt_patch_weight(src, (4, 1, 1, 8, 8))
        self.assertIsNotNone(adapted)
        # Sum over RGB = 0.75 per pixel; sum over 16x16 = 0.75 * 256 = 192
        expected_sum = src.sum(dim=(1, 2, 3))
        actual_sum = adapted.sum(dim=(1, 2, 3, 4))
        torch.testing.assert_close(actual_sum, expected_sum, atol=1e-4, rtol=1e-4)

    def test_videomae_q_bias_v_bias_and_sincos_pos_embed(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmpdir:
            ckpt_path = Path(tmpdir) / "videomae_style.pt"
            q_b = torch.full((16,), 0.25)
            v_b = torch.full((16,), -0.5)
            fake_state = {
                "embeddings.patch_embeddings.projection.weight": torch.randn(16, 3, 3, 8, 8),
                "embeddings.patch_embeddings.projection.bias": torch.zeros(16),
                "encoder.layer.0.layernorm_before.weight": torch.ones(16),
                "encoder.layer.0.layernorm_before.bias": torch.zeros(16),
                "encoder.layer.0.layernorm_after.weight": torch.ones(16),
                "encoder.layer.0.layernorm_after.bias": torch.zeros(16),
                "encoder.layer.0.attention.attention.query.weight": torch.randn(16, 16),
                "encoder.layer.0.attention.attention.key.weight": torch.randn(16, 16),
                "encoder.layer.0.attention.attention.value.weight": torch.randn(16, 16),
                "encoder.layer.0.attention.attention.q_bias": q_b,
                "encoder.layer.0.attention.attention.v_bias": v_b,
                "encoder.layer.0.attention.output.dense.weight": torch.randn(16, 16),
                "encoder.layer.0.attention.output.dense.bias": torch.zeros(16),
                "encoder.layer.0.intermediate.dense.weight": torch.randn(64, 16),
                "encoder.layer.0.intermediate.dense.bias": torch.zeros(64),
                "encoder.layer.0.output.dense.weight": torch.randn(16, 64),
                "encoder.layer.0.output.dense.bias": torch.zeros(16),
            }
            torch.save(fake_state, ckpt_path)

            frontend = VideoViTFrontend(
                in_channels=1,
                img_size=32,
                patch_size=8,
                tubelet_size=3,
                embed_dim=16,
                out_dim=12,
                num_layers=1,
                num_heads=2,
            )
            info = frontend.load_pretrained_weights(pretrained_path=str(ckpt_path))
            self.assertEqual(info["pos_embed_source"], "sincos")
            in_proj_bias = frontend.encoder.layers[0].self_attn.in_proj_bias
            torch.testing.assert_close(in_proj_bias[:16], q_b)
            torch.testing.assert_close(in_proj_bias[16:32], torch.zeros(16))
            torch.testing.assert_close(in_proj_bias[32:], v_b)


if __name__ == "__main__":
    unittest.main()
