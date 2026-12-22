import unittest
from pathlib import Path

import torch
from torch import nn

from src.models.decoder.rnn_decoder import RNNDecoder
from src.models.encoder.bigru_encoder import BiGRUEncoder
from src.models.frontend.cnn_3d_2d import Conv3D2DFrontend
from src.models.vsr_seq2seq import VSRSeq2Seq, build_vsr_seq2seq
from src.train.config_io import load_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 12


def small_model_config(encoder_type: str, cell_type: str) -> dict:
    encoder_cfg = (
        {"type": "bigru", "hidden_size": 8, "num_layers": 2, "dropout": 0.0}
        if encoder_type == "bigru"
        else {
            "type": "conformer",
            "d_model": 16,
            "num_layers": 1,
            "num_heads": 2,
            "dropout_rate": 0.0,
        }
    )
    return {
        "frontend": {
            "type": "conv3d_2d",
            "in_channels": 1,
            "stem_channels": 8,
            "stage_channels": [8, 16],
            "out_dim": 16,
            "temporal_kernel": 3,
            "temporal_stride": 1,
        },
        "encoder": encoder_cfg,
        "decoder": {
            "type": "rnn",
            "cell_type": cell_type,
            "hidden_dim": 16,
            "embed_dim": 8,
            "num_layers": 2,
            "decoder_dropout": 0.0,
        },
    }


class TestVSRSeq2Seq(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(11)
        self.videos = torch.randn(2, 1, 5, 32, 32, generator=gen)
        self.video_lens = torch.tensor([5, 3], dtype=torch.long)
        self.tgt_in = torch.tensor([[BOS_ID, 4, 5, 6], [BOS_ID, 7, PAD_ID, PAD_ID]])
        self.tgt_out = torch.tensor([[4, 5, 6, EOS_ID], [7, EOS_ID, PAD_ID, PAD_ID]])

    def test_forward_backward_and_greedy_decode_for_b0_and_p0(self):
        combos = (
            ("bigru", "gru"),
            ("bigru", "lstm"),
            ("conformer", "gru"),
        )
        for enc_type, cell_type in combos:
            with self.subTest(encoder=enc_type, cell=cell_type):
                model = build_vsr_seq2seq(
                    small_model_config(enc_type, cell_type),
                    vocab_size=VOCAB_SIZE,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                )
                self.assertIsInstance(model, VSRSeq2Seq)
                self.assertIsInstance(model.frontend, Conv3D2DFrontend)
                self.assertIsInstance(model.decoder, RNNDecoder)
                self.assertGreater(model.count_parameters(), 0)

                logits = model(self.videos, self.video_lens, self.tgt_in)
                self.assertEqual(logits.shape, (2, 4, VOCAB_SIZE))
                self.assertTrue(torch.isfinite(logits).all().item())

                loss = nn.CrossEntropyLoss(ignore_index=PAD_ID)(
                    logits.transpose(1, 2), self.tgt_out
                )
                loss.backward()

                for part_name, module in (
                    ("frontend", model.frontend),
                    ("encoder", model.encoder),
                    ("decoder", model.decoder),
                ):
                    with self.subTest(part=part_name):
                        grads = [p.grad for p in module.parameters() if p.grad is not None]
                        self.assertGreater(len(grads), 0)
                        self.assertTrue(
                            any(torch.count_nonzero(g).item() > 0 for g in grads)
                        )

                model.eval()
                pred_ids = model.greedy_decode(
                    self.videos, self.video_lens, max_len=6
                )
                self.assertEqual(pred_ids.size(0), 2)
                self.assertGreaterEqual(pred_ids.size(1), 1)
                self.assertLessEqual(pred_ids.size(1), 6)
                self.assertTrue((pred_ids >= 0).all().item())
                self.assertTrue((pred_ids < VOCAB_SIZE).all().item())

    def test_builds_b0_gru_and_b0_lstm_from_repo_yaml_configs(self):
        for cfg_name, expected_rnn in (
            ("b0_gru.yaml", nn.GRU),
            ("b0_lstm.yaml", nn.LSTM),
        ):
            with self.subTest(config=cfg_name):
                cfg = load_yaml(REPO_ROOT / "configs" / cfg_name)
                model = build_vsr_seq2seq(
                    cfg["model"],
                    vocab_size=30,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                )
                self.assertIsInstance(model.frontend, Conv3D2DFrontend)
                self.assertEqual(model.frontend.norm_type, "batch")
                self.assertEqual(len(model.frontend.backbone2d), 3)
                self.assertIsNone(model.ctc_head)
                self.assertIsInstance(model.encoder, BiGRUEncoder)
                self.assertIsInstance(model.decoder, RNNDecoder)
                self.assertIsInstance(model.decoder.decoder, expected_rnn)
                self.assertEqual(model.encoder.out_dim, 256)
                self.assertEqual(model.decoder.decoder.hidden_size, 256)
                self.assertEqual(model.decoder.decoder.num_layers, 2)

        for cfg_name, expected_rnn in (
            ("p2_gru.yaml", nn.GRU),
            ("p2_lstm.yaml", nn.LSTM),
        ):
            with self.subTest(config=cfg_name):
                cfg = load_yaml(REPO_ROOT / "configs" / cfg_name)
                model = build_vsr_seq2seq(
                    cfg["model"],
                    vocab_size=30,
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                )
                self.assertIsInstance(model.frontend, Conv3D2DFrontend)
                self.assertEqual(model.frontend.norm_type, "group")
                self.assertEqual(len(model.frontend.backbone2d), 8)
                self.assertIsNotNone(model.ctc_head)
                self.assertIsInstance(model.decoder.decoder, expected_rnn)

    def test_hybrid_ctc_head_and_ctc_greedy_decode(self):
        model_cfg = small_model_config("bigru", "gru")
        model_cfg["use_ctc"] = True
        model = build_vsr_seq2seq(
            model_cfg,
            vocab_size=VOCAB_SIZE,
            pad_id=PAD_ID,
            bos_id=BOS_ID,
            eos_id=EOS_ID,
        )
        self.assertIsNotNone(model.ctc_head)
        attn_logits, ctc_logits, enc_mask = model.forward_with_ctc(
            self.videos, self.video_lens, self.tgt_in
        )
        self.assertEqual(attn_logits.shape, (2, 4, VOCAB_SIZE))
        self.assertEqual(ctc_logits.shape, (2, 5, VOCAB_SIZE))
        self.assertEqual(enc_mask.shape, (2, 5))

        loss = ctc_logits.square().mean() + attn_logits.square().mean()
        loss.backward()
        self.assertIsNotNone(model.ctc_head.weight.grad)

        model.eval()
        ctc_preds = model.ctc_greedy_decode(
            self.videos, self.video_lens, blank_id=PAD_ID, pad_id=PAD_ID, eos_id=EOS_ID, bos_id=BOS_ID
        )
        self.assertEqual(ctc_preds.size(0), 2)
        self.assertGreaterEqual(ctc_preds.size(1), 1)

        # Ensure bos_id and eos_id are never emitted mid-sequence by CTC greedy decode
        forced_logits = torch.full((1, 4, VOCAB_SIZE), -10.0)
        forced_logits[0, 0, BOS_ID] = 10.0
        forced_logits[0, 1, 5] = 10.0
        forced_logits[0, 2, EOS_ID] = 10.0
        forced_logits[0, 3, 6] = 10.0
        forced_mask = torch.ones((1, 4), dtype=torch.bool)
        decoded = VSRSeq2Seq.ctc_greedy_decode_from_logits(
            forced_logits, forced_mask, blank_id=PAD_ID, pad_id=PAD_ID, eos_id=EOS_ID, bos_id=BOS_ID
        )
        self.assertNotIn(BOS_ID, decoded[0].tolist())
        self.assertEqual(decoded[0, -1].item(), EOS_ID)


if __name__ == "__main__":
    unittest.main()


class TestBuildOptionsP2(unittest.TestCase):
    def test_new_decoder_and_conformer_options_are_read_from_config(self):
        from src.models.decoder.attention import (
            AdditiveAttention,
            LocationAwareAttention,
        )

        default = build_vsr_seq2seq(
            small_model_config("conformer", "gru"),
            vocab_size=VOCAB_SIZE, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID,
        )
        self.assertIsInstance(default.decoder.attention, LocationAwareAttention)
        self.assertEqual(default.decoder.fc.in_features, 16 + 16)
        self.assertAlmostEqual(default.decoder.max_len_ratio, 1.3)
        self.assertEqual(default.encoder.blocks[0].conv_module.depthwise_conv.kernel_size, (15,))

        cfg = small_model_config("conformer", "lstm")
        cfg["frontend"]["temporal_stride"] = 2
        cfg["encoder"]["conv_kernel_size"] = 31
        cfg["decoder"].update(
            attention_type="additive", concat_context=False, max_len_ratio=0.8, max_len_margin=2
        )
        model = build_vsr_seq2seq(
            cfg, vocab_size=VOCAB_SIZE, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID
        )
        self.assertIsInstance(model.decoder.attention, AdditiveAttention)
        self.assertEqual(model.decoder.fc.in_features, 16)
        # max_len_ratio tính theo frame video; frontend gộp 2 frame thành 1 bước.
        self.assertAlmostEqual(model.decoder.max_len_ratio, 1.6)
        self.assertEqual(model.decoder.max_len_margin, 2)
        self.assertEqual(model.encoder.blocks[0].conv_module.depthwise_conv.kernel_size, (31,))

    def test_existing_configs_pin_the_architecture_they_were_trained_with(self):
        from src.models.decoder.attention import AdditiveAttention

        for name in ("b0_gru", "b0_lstm", "p2_gru", "p2_lstm", "p1_vit_conformer"):
            with self.subTest(config=name):
                cfg = load_yaml(REPO_ROOT / "configs" / f"{name}.yaml")
                model = build_vsr_seq2seq(
                    cfg["model"], vocab_size=VOCAB_SIZE, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID
                )
                self.assertIsInstance(model.decoder.attention, AdditiveAttention)
                self.assertEqual(model.decoder.fc.in_features, 256)
                self.assertIsNone(model.decoder.max_len_ratio)
                if cfg["model"]["encoder"]["type"] == "conformer":
                    self.assertEqual(model.encoder.blocks[0].conv_module.depthwise_conv.kernel_size, (5,))

    def test_p0_and_its_baselines_differ_in_a_single_factor(self):
        def load(name):
            cfg = load_yaml(REPO_ROOT / "configs" / f"{name}.yaml")
            cfg["experiment"].pop("name")
            return cfg

        p0, location, p2 = load("p0_conformer"), load("p2_gru_location"), load("p2_gru")
        self.assertNotEqual(p0["model"].pop("encoder"), location["model"].pop("encoder"))
        self.assertEqual(p0, location)
        location = load("p2_gru_location")
        self.assertNotEqual(location["model"].pop("decoder"), p2["model"].pop("decoder"))
        self.assertEqual(location, p2)

    def test_p0_config_builds_conformer_between_cnn_frontend_and_rnn_decoder(self):
        cfg = load_yaml(REPO_ROOT / "configs" / "p0_conformer.yaml")
        model = build_vsr_seq2seq(
            cfg["model"], vocab_size=VOCAB_SIZE, pad_id=PAD_ID, bos_id=BOS_ID, eos_id=EOS_ID
        )
        self.assertIsInstance(model.frontend, Conv3D2DFrontend)
        self.assertEqual(type(model.encoder).__name__, "ConformerEncoder")
        self.assertIsInstance(model.decoder, RNNDecoder)
        kernel = model.encoder.blocks[0].conv_module.depthwise_conv.kernel_size[0]
        self.assertTrue(15 <= kernel <= 31)
