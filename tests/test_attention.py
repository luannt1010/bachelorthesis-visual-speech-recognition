import math
import unittest

import torch

from src.models.decoder.attention import AdditiveAttention


class TestAdditiveAttention(unittest.TestCase):
    def test_default_b0_output_shapes(self):
        attention = AdditiveAttention()
        decoder_hidden = torch.zeros(2, 256)
        enc_out = torch.zeros(2, 5, 256)
        enc_mask = torch.ones(2, 5, dtype=torch.bool)

        weights, context = attention(decoder_hidden, enc_out, enc_mask)

        self.assertEqual(weights.shape, (2, 5))
        self.assertEqual(context.shape, (2, 256))
        torch.testing.assert_close(weights, torch.full_like(weights, 1 / 5))
        torch.testing.assert_close(context, torch.zeros_like(context))

    def test_padding_weights_are_zero_and_each_row_sums_to_one(self):
        attention = AdditiveAttention(dec_dim=3, enc_dim=4, attn_dim=2)
        decoder_hidden = torch.zeros(3, 3)
        enc_out = torch.zeros(3, 4, 4)
        enc_mask = torch.tensor(
            [
                [True, True, True, True],
                [True, True, False, False],
                [True, False, False, False],
            ]
        )

        weights, _ = attention(decoder_hidden, enc_out, enc_mask)

        self.assertEqual(torch.count_nonzero(weights[~enc_mask]).item(), 0)
        torch.testing.assert_close(weights.sum(dim=-1), torch.ones(3))
        expected_weights = torch.tensor(
            [[0.25, 0.25, 0.25, 0.25], [0.5, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]
        )
        torch.testing.assert_close(weights, expected_weights)

    def test_bahdanau_weights_and_context_match_reference(self):
        attention = AdditiveAttention(dec_dim=1, enc_dim=2, attn_dim=1)
        with torch.no_grad():
            attention.W_q.weight.fill_(1.0)
            attention.W_k.weight.copy_(torch.tensor([[1.0, 0.0]]))
            attention.v.weight.fill_(2.0)

        # Both examples see the same encoder outputs but use different queries.
        decoder_hidden = torch.tensor([[-1.0], [1.0]])
        frames = torch.tensor([[0.0, 4.0], [1.0, -2.0], [2.0, 7.0]])
        enc_out = frames.repeat(2, 1, 1)
        enc_mask = torch.ones(2, 3, dtype=torch.bool)

        weights, context = attention(decoder_hidden, enc_out, enc_mask)

        expected_rows = []
        for query in (-1.0, 1.0):
            exp_scores = [math.exp(2.0 * math.tanh(query + key)) for key in (0, 1, 2)]
            total = sum(exp_scores)
            expected_rows.append([score / total for score in exp_scores])
        expected_weights = torch.tensor(expected_rows)
        torch.testing.assert_close(weights, expected_weights)
        torch.testing.assert_close(context, expected_weights @ frames)

    def test_single_valid_position_returns_its_encoder_vector(self):
        attention = AdditiveAttention(dec_dim=2, enc_dim=3, attn_dim=2)
        decoder_hidden = torch.tensor([[0.5, -0.5]])
        enc_out = torch.tensor([[[10.0, 20.0, 30.0], [1.0, -2.0, 3.0], [7.0, 8.0, 9.0]]])
        enc_mask = torch.tensor([[False, True, False]])

        weights, context = attention(decoder_hidden, enc_out, enc_mask)

        torch.testing.assert_close(weights, torch.tensor([[0.0, 1.0, 0.0]]))
        torch.testing.assert_close(context, enc_out[:, 1, :])

    def test_changing_masked_encoder_values_does_not_change_outputs(self):
        attention = AdditiveAttention(dec_dim=1, enc_dim=2, attn_dim=1)
        with torch.no_grad():
            attention.W_q.weight.fill_(1.0)
            attention.W_k.weight.fill_(1.0)
            attention.v.weight.fill_(2.0)

        decoder_hidden = torch.tensor([[0.5]])
        enc_out = torch.tensor([[[0.0, 1.0], [-2.0, -2.0], [1.0, -1.0]]])
        enc_mask = torch.tensor([[True, False, True]])
        changed_enc_out = enc_out.clone()
        changed_enc_out[~enc_mask] = 100.0

        weights, context = attention(decoder_hidden, enc_out, enc_mask)
        changed_weights, changed_context = attention(decoder_hidden, changed_enc_out, enc_mask)

        torch.testing.assert_close(changed_weights, weights)
        torch.testing.assert_close(changed_context, context)

    def test_backward_reaches_inputs_and_attention_parameters(self):
        attention = AdditiveAttention(dec_dim=1, enc_dim=2, attn_dim=1)
        with torch.no_grad():
            attention.W_q.weight.fill_(1.0)
            attention.W_k.weight.copy_(torch.tensor([[1.0, 0.0]]))
            attention.v.weight.fill_(1.0)

        decoder_hidden = torch.tensor([[0.5]], requires_grad=True)
        enc_out = torch.tensor(
            [[[0.0, 1.0], [1.0, 2.0], [3.0, 4.0]]], requires_grad=True
        )
        enc_mask = torch.tensor([[True, True, False]])

        _, context = attention(decoder_hidden, enc_out, enc_mask)
        context.square().mean().backward()

        tensors = {
            "decoder_hidden": decoder_hidden,
            "enc_out": enc_out,
            **dict(attention.named_parameters()),
        }
        for name, tensor in tensors.items():
            with self.subTest(tensor=name):
                self.assertIsNotNone(tensor.grad)
                self.assertTrue(torch.isfinite(tensor.grad).all().item())
                self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)
        self.assertEqual(torch.count_nonzero(enc_out.grad[~enc_mask]).item(), 0)


class TestLocationAwareAttention(unittest.TestCase):
    def setUp(self):
        from src.models.decoder.attention import LocationAwareAttention

        torch.manual_seed(3)
        self.attention = LocationAwareAttention(
            dec_dim=3, enc_dim=4, attn_dim=5, location_channels=2, location_kernel=3
        )
        self.hidden = torch.randn(2, 3)
        self.enc_out = torch.randn(2, 4, 4)
        self.enc_mask = torch.tensor([[True, True, True, True], [True, True, False, False]])
        self.prev = torch.tensor([[0.1, 0.6, 0.2, 0.1], [0.3, 0.7, 0.0, 0.0]])
        self.cum = torch.tensor([[1.0, 0.9, 0.1, 0.0], [1.3, 0.7, 0.0, 0.0]])

    def test_matches_the_location_sensitive_formula(self):
        att = self.attention
        weights, context = att(self.hidden, self.enc_out, self.enc_mask, self.prev, self.cum)

        location = att.location_conv(torch.stack((self.prev, self.cum), dim=1)).transpose(1, 2)
        energy = torch.tanh(att.W_q(self.hidden)[:, None] + att.W_k(self.enc_out) + att.W_f(location))
        scores = att.v(energy).squeeze(-1).masked_fill(~self.enc_mask, float("-inf"))
        expected = torch.softmax(scores, dim=-1)

        torch.testing.assert_close(weights, expected)
        torch.testing.assert_close(context, (expected[..., None] * self.enc_out).sum(1))
        torch.testing.assert_close(weights.sum(-1), torch.ones(2))
        self.assertEqual(torch.count_nonzero(weights[~self.enc_mask]).item(), 0)

    def test_previous_alignment_changes_the_weights(self):
        weights, _ = self.attention(self.hidden, self.enc_out, self.enc_mask, self.prev, self.cum)
        zeros = torch.zeros_like(self.prev)
        no_history, _ = self.attention(self.hidden, self.enc_out, self.enc_mask, zeros, zeros)
        self.assertFalse(torch.allclose(weights, no_history))

    def test_precomputed_keys_give_the_same_result(self):
        keys = self.attention.project_keys(self.enc_out)
        direct = self.attention(self.hidden, self.enc_out, self.enc_mask, self.prev, self.cum)
        cached = self.attention(self.hidden, self.enc_out, self.enc_mask, self.prev, self.cum, keys=keys)
        for a, b in zip(direct, cached):
            torch.testing.assert_close(a, b)

    def test_rejects_an_even_location_kernel(self):
        from src.models.decoder.attention import LocationAwareAttention

        with self.assertRaises(ValueError):
            LocationAwareAttention(location_kernel=4)
