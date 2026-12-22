import math
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from src.models.encoder.conformer_encoder import (
    ConformerBlock,
    ConformerEncoder,
    ConvModule,
    FFN,
    MHA,
    MaskedBatchNorm1d,
)
from src.models.decoder.rnn_decoder import RNNDecoder


class TestConformerComponents(unittest.TestCase):
    def setUp(self):
        self.d_model = 8
        generator = torch.Generator().manual_seed(42)
        self.x = torch.randn(2, 5, self.d_model, generator=generator)
        self.enc_mask = torch.tensor(
            [[True, True, True, True, True], [True, True, True, False, False]]
        )

    def test_ffn_expands_to_four_times_model_dim_and_projects_back(self):
        ffn = FFN(d_model=self.d_model, dropout_rate=0.0).eval()

        normalized = ffn.layernorm(self.x)
        hidden = ffn.linear1(normalized)
        expected = ffn.linear2(hidden * torch.sigmoid(hidden))
        out = ffn(self.x)

        self.assertEqual(hidden.shape, (2, 5, 4 * self.d_model))
        self.assertEqual(out.shape, self.x.shape)
        torch.testing.assert_close(out, expected)

    def test_ffn_processes_each_time_step_independently(self):
        ffn = FFN(d_model=self.d_model, dropout_rate=0.0).eval()
        changed = self.x.clone()
        changed[:, 3] = -3 * changed[:, 3]

        other_steps = [0, 1, 2, 4]
        torch.testing.assert_close(
            ffn(changed)[:, other_steps], ffn(self.x)[:, other_steps]
        )

    def test_conv_matches_depthwise_reference_with_one_residual(self):
        conv = ConvModule(d_model=self.d_model, dropout_rate=0.0, kernel_size=5).eval()
        self.assertEqual(conv.depthwise_conv.groups, self.d_model)
        self.assertEqual(conv.depthwise_conv.kernel_size, (5,))

        channels_first = conv.layernorm(self.x).transpose(1, 2)
        a, b = conv.pointwise_conv1(channels_first).chunk(2, dim=1)
        gated = (a * torch.sigmoid(b)).masked_fill(~self.enc_mask[:, None, :], 0.0)
        filtered = conv.depthwise_conv(gated)
        # Eval dùng running stats; frame padding được đặt về 0 sau BatchNorm.
        normalized = conv.batch_norm(filtered).masked_fill(~self.enc_mask[:, None, :], 0.0)
        projected = conv.pointwise_conv2(F.silu(normalized))
        expected = self.x + projected.transpose(1, 2)

        out = conv(self.x, self.enc_mask)

        self.assertEqual(out.shape, self.x.shape)
        torch.testing.assert_close(out, expected)

    def test_conv_valid_steps_match_running_the_unpadded_clip(self):
        conv = ConvModule(d_model=self.d_model, dropout_rate=0.0).eval()
        with torch.no_grad():
            # Force padding to carry a signal after the pointwise projection.
            conv.pointwise_conv1.bias.fill_(1.0)
            conv.depthwise_conv.weight.fill_(0.25)
            padded = conv(self.x, self.enc_mask)
            cropped = conv(self.x[1:2, :3], self.enc_mask[1:2, :3])

        torch.testing.assert_close(padded[1:2, :3], cropped)

    def test_mha_with_one_valid_key_matches_its_projected_value_and_residual(self):
        attention = MHA(d_model=self.d_model, num_heads=2, dropout_rate=0.0).eval()
        x = self.x[:1]
        mask = torch.tensor([[False, True, False, False, False]])
        mha = attention.mha

        # With a single valid key, softmax assigns all weight to its value.
        valid = attention.layernorm(x[:, 1:2])
        value = F.linear(
            valid,
            mha.in_proj_weight[2 * self.d_model :],
            mha.in_proj_bias[2 * self.d_model :],
        )
        expected = x + mha.out_proj(value)

        out = attention(x, mask)

        self.assertEqual(out.shape, x.shape)
        torch.testing.assert_close(out[:, 1:2], expected[:, 1:2])

    def test_mha_valid_queries_ignore_changed_padding_keys(self):
        attention = MHA(d_model=self.d_model, num_heads=2, dropout_rate=0.0).eval()
        changed = self.x.clone()
        changed[~self.enc_mask] *= -10

        out = attention(self.x, self.enc_mask)
        changed_out = attention(changed, self.enc_mask)

        torch.testing.assert_close(changed_out[self.enc_mask], out[self.enc_mask])

    def test_block_uses_distinct_ffns_in_order_with_half_step_residuals(self):
        block = ConformerBlock(d_model=self.d_model, dropout_rate=0.0, num_head=2)
        self.assertIsNot(block.ffn1.linear1.weight, block.ffn2.linear1.weight)

        offsets = torch.arange(self.d_model, dtype=self.x.dtype)
        after_ffn1 = self.x + 0.5 * offsets
        after_mha = 2 * after_ffn1
        after_conv = after_mha.flip(-1)
        after_ffn2 = after_conv + 0.5 * after_conv.square()
        expected = block.layernorm(after_ffn2).masked_fill(~self.enc_mask[..., None], 0.0)

        with (
            patch.object(block.ffn1, "forward", return_value=offsets.expand_as(self.x)),
            patch.object(block.mha, "forward", side_effect=lambda x, mask: 2 * x),
            patch.object(block.conv_module, "forward", side_effect=lambda x, mask: x.flip(-1)),
            patch.object(block.ffn2, "forward", side_effect=torch.square),
        ):
            out = block(self.x, self.enc_mask)

        torch.testing.assert_close(out, expected)

    def test_block_forward_masks_padding_and_backward_reaches_each_branch(self):
        block = ConformerBlock(d_model=self.d_model, dropout_rate=0.0, num_head=2)
        x = self.x.clone().requires_grad_()

        out = block(x, self.enc_mask)

        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertEqual(torch.count_nonzero(out[~self.enc_mask]).item(), 0)

        out[..., 0][self.enc_mask].mean().backward()

        for name, tensor in (
            ("input", x),
            ("ffn1", block.ffn1.linear1.weight),
            ("attention", block.mha.mha.in_proj_weight),
            ("convolution", block.conv_module.depthwise_conv.weight),
            ("ffn2", block.ffn2.linear1.weight),
        ):
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(x.grad[~self.enc_mask]).item(), 0)


class TestConformerEncoder(unittest.TestCase):
    def setUp(self):
        self.d_model = 8
        self.d_vis = 6
        generator = torch.Generator().manual_seed(42)
        self.feats = torch.randn(3, 5, self.d_vis, generator=generator)
        self.out_lens = torch.tensor([5, 3, 1])
        self.expected_mask = torch.tensor(
            [
                [True, True, True, True, True],
                [True, True, True, False, False],
                [True, False, False, False, False],
            ]
        )
        self.encoder = ConformerEncoder(
            d_vis=self.d_vis,
            d_model=self.d_model,
            num_layers=2,
            num_heads=2,
            dropout_rate=0.0,
        )

    def test_forward_keeps_time_dimension_builds_boolean_mask_and_zeros_padding(self):
        enc_out, enc_mask = self.encoder(self.feats, self.out_lens)

        self.assertEqual(enc_out.shape, (3, 5, self.d_model))
        self.assertTrue(torch.isfinite(enc_out).all().item())
        self.assertEqual(enc_mask.dtype, torch.bool)
        torch.testing.assert_close(enc_mask, self.expected_mask)
        self.assertEqual(torch.count_nonzero(enc_out[~enc_mask]).item(), 0)

    def test_encoder_adds_sinusoidal_positions_to_projected_features(self):
        for d_model in (4, 5):
            with self.subTest(d_model=d_model):
                encoder = ConformerEncoder(d_vis=self.d_vis, d_model=d_model, num_heads=1)
                with torch.no_grad():
                    encoder.input_proj.weight.zero_()
                    encoder.input_proj.bias.fill_(0.25)

                # Pass through the block to inspect the projected, position-aware input.
                with patch.object(encoder.blocks[0], "forward", side_effect=lambda x, mask: x):
                    out, _ = encoder(self.feats[:2, :3], torch.tensor([3, 3]))

                expected = torch.empty(3, d_model)
                for step in range(3):
                    for channel in range(d_model):
                        pair = channel // 2
                        angle = step / 10000 ** (2 * pair / d_model)
                        trig = math.sin if channel % 2 == 0 else math.cos
                        expected[step, channel] = 0.25 + trig(angle)

                torch.testing.assert_close(out, expected.expand(2, -1, -1))

    def test_blocks_process_sequence_in_order_with_the_same_mask(self):
        self.assertEqual(len(self.encoder.blocks), 2)
        first, second = self.encoder.blocks
        self.assertIsNot(first.ffn1.linear1.weight, second.ffn1.linear1.weight)

        with (
            patch.object(first, "forward", side_effect=lambda x, mask: x + 1) as first_call,
            patch.object(second, "forward", side_effect=lambda x, mask: x * 2) as second_call,
        ):
            enc_out, enc_mask = self.encoder(self.feats, self.out_lens)

        first_call.assert_called_once()
        second_call.assert_called_once()
        first_input, first_mask = first_call.call_args.args
        second_input, second_mask = second_call.call_args.args
        self.assertIs(first_mask, enc_mask)
        self.assertIs(second_mask, enc_mask)
        torch.testing.assert_close(second_input, first_input + 1)
        torch.testing.assert_close(enc_out, second_input * 2)

    def test_eval_valid_outputs_match_each_unpadded_clip(self):
        self.encoder.eval()
        with torch.no_grad():
            batched, _ = self.encoder(self.feats, self.out_lens)
            for index, length in enumerate(self.out_lens.tolist()):
                with self.subTest(length=length):
                    clip = self.feats[index : index + 1, :length]
                    cropped, _ = self.encoder(clip, torch.tensor([length]))
                    torch.testing.assert_close(batched[index : index + 1, :length], cropped)

    def test_decoder_training_backpropagates_through_encoder_and_projection(self):
        decoder = RNNDecoder(
            pad_id=0,
            bos_id=1,
            eos_id=2,
            vocab_size=7,
            enc_dim=self.d_model,
            hidden_dim=8,
            embed_dim=4,
            num_layers=1,
            decoder_dropout=0.0,
        )
        feats = self.feats.clone().requires_grad_()
        tgt_in = torch.tensor([[1, 3, 4], [1, 4, 0], [1, 5, 0]])
        tgt_out = torch.tensor([[3, 4, 2], [4, 2, 0], [5, 2, 0]])

        enc_out, enc_mask = self.encoder(feats, self.out_lens)
        logits = decoder(enc_out, enc_mask, tgt_in)
        self.assertEqual(logits.shape, (3, 3, 7))
        self.assertTrue(torch.isfinite(logits).all().item())
        F.cross_entropy(logits.transpose(1, 2), tgt_out, ignore_index=0).backward()

        tensors = {
            "features": feats,
            "input projection": self.encoder.input_proj.weight,
            "decoder output": decoder.fc.weight,
        }
        for index, block in enumerate(self.encoder.blocks):
            tensors[f"block {index}"] = block.mha.mha.in_proj_weight
        for name, tensor in tensors.items():
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(feats.grad[~enc_mask]).item(), 0)


if __name__ == "__main__":
    unittest.main()


class TestConformerP2Fixes(unittest.TestCase):
    """Kernel cấu hình được và BatchNorm không tính frame padding (TASK_P2, TV3)."""

    def setUp(self):
        self.d_model = 6
        generator = torch.Generator().manual_seed(7)
        self.x = torch.randn(2, 6, self.d_model, generator=generator)
        self.enc_mask = torch.tensor(
            [[True, True, True, True, True, True], [True, True, True, False, False, False]]
        )

    def test_kernel_size_defaults_to_15_is_configurable_and_must_be_odd(self):
        self.assertEqual(ConvModule(d_model=4).depthwise_conv.kernel_size, (15,))
        for kernel in (15, 21, 31):
            with self.subTest(kernel=kernel):
                conv = ConvModule(d_model=4, kernel_size=kernel)
                self.assertEqual(conv.depthwise_conv.kernel_size, (kernel,))
                self.assertEqual(conv.depthwise_conv.padding, (kernel // 2,))
        encoder = ConformerEncoder(d_vis=3, d_model=4, num_layers=2, num_heads=1, conv_kernel_size=31)
        for block in encoder.blocks:
            self.assertEqual(block.conv_module.depthwise_conv.kernel_size, (31,))
        for bad in (0, 4, 16):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ConvModule(d_model=4, kernel_size=bad)

    def test_old_import_path_still_points_to_the_encoder_module(self):
        from src.models.decoder import conformer_encoder as old_module

        self.assertIs(old_module.ConformerEncoder, ConformerEncoder)
        self.assertIs(old_module.ConvModule, ConvModule)

    def test_masked_batch_norm_train_stats_use_only_valid_frames(self):
        masked = MaskedBatchNorm1d(self.d_model, momentum=0.5).train()
        reference = torch.nn.BatchNorm1d(self.d_model, momentum=0.5).train()
        x = self.x.transpose(1, 2).clone()  # (B, C, T)
        x[1, :, 3:] = 100.0  # padding rất lớn: BatchNorm thường sẽ lệch hẳn

        out = masked(x, self.enc_mask)
        valid_frames = x.transpose(1, 2)[self.enc_mask]  # (N_valid, C)
        expected = reference(valid_frames)

        torch.testing.assert_close(out.transpose(1, 2)[self.enc_mask], expected)
        self.assertEqual(torch.count_nonzero(out.transpose(1, 2)[~self.enc_mask]).item(), 0)
        torch.testing.assert_close(masked.running_mean, reference.running_mean)
        torch.testing.assert_close(masked.running_var, reference.running_var)
        self.assertEqual(masked.num_batches_tracked.item(), 1)

    def test_masked_batch_norm_without_mask_and_in_eval_matches_batch_norm(self):
        masked = MaskedBatchNorm1d(self.d_model)
        reference = torch.nn.BatchNorm1d(self.d_model)
        reference.load_state_dict(masked.state_dict())
        x = self.x.transpose(1, 2)
        torch.testing.assert_close(masked.train()(x), reference.train()(x))
        masked.eval(), reference.eval()
        expected = reference(x).masked_fill(~self.enc_mask[:, None, :], 0.0)
        torch.testing.assert_close(masked(x, self.enc_mask), expected)

    def test_train_mode_valid_outputs_do_not_depend_on_padding(self):
        torch.manual_seed(0)
        encoder = ConformerEncoder(
            d_vis=self.d_model, d_model=8, num_layers=2, num_heads=2,
            dropout_rate=0.0, conv_kernel_size=5,
        ).train()
        out_lens = torch.tensor([6, 3])
        feats = self.x.clone()
        more_padding = torch.cat((feats, torch.full((2, 4, self.d_model), 9.0)), dim=1)
        changed = feats.clone()
        changed[1, 3:] = -50.0

        base, mask = encoder(feats, out_lens)
        padded, padded_mask = encoder(more_padding, out_lens)
        changed_out, _ = encoder(changed, out_lens)

        torch.testing.assert_close(padded[:, :6][mask], base[mask])
        torch.testing.assert_close(changed_out[mask], base[mask])
        self.assertEqual(torch.count_nonzero(padded[~padded_mask]).item(), 0)
