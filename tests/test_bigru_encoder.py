import unittest

import torch

from src.models.encoder.bigru_encoder import BiGRUEncoder


class TestBiGRUEncoder(unittest.TestCase):
    def test_default_b0_configuration(self):
        encoder = BiGRUEncoder(input_dim=256)

        self.assertEqual(encoder.gru.num_layers, 2)
        self.assertEqual(encoder.gru.hidden_size, 128)
        self.assertTrue(encoder.gru.bidirectional)
        self.assertEqual(encoder.out_dim, 256)

    def test_forward_mask_padding_isolation_and_backward(self):
        encoder = BiGRUEncoder(input_dim=16, hidden_size=12, num_layers=2, dropout=0.0)
        gen = torch.Generator().manual_seed(42)
        feats = torch.randn(2, 5, 16, generator=gen).requires_grad_()
        out_lens = torch.tensor([5, 2], dtype=torch.long)

        enc_out, enc_mask = encoder(feats, out_lens)

        self.assertEqual(enc_out.shape, (2, 5, 24))
        self.assertEqual(enc_mask.dtype, torch.bool)
        expected_mask = torch.tensor(
            [[True, True, True, True, True], [True, True, False, False, False]]
        )
        torch.testing.assert_close(enc_mask, expected_mask)
        torch.testing.assert_close(
            enc_out[~enc_mask], torch.zeros_like(enc_out[~enc_mask])
        )

        # Kiểm tra pack_padded_sequence: phần hợp lệ khớp khi chạy độc lập không pad.
        encoder.eval()
        with torch.no_grad():
            padded_out, _ = encoder(feats.detach(), out_lens)
            unpadded_clip1, _ = encoder(
                feats.detach()[1:2, :2], torch.tensor([2], dtype=torch.long)
            )
        torch.testing.assert_close(padded_out[1:2, :2], unpadded_clip1)

        # Kiểm tra backward không lan truyền gradient vào vị trí padding.
        encoder.train()
        enc_out_train, enc_mask_train = encoder(feats, out_lens)
        loss = enc_out_train[enc_mask_train].square().mean()
        loss.backward()

        self.assertIsNotNone(feats.grad)
        self.assertTrue(torch.isfinite(feats.grad).all().item())
        self.assertGreater(torch.count_nonzero(feats.grad[enc_mask_train]).item(), 0)
        self.assertEqual(torch.count_nonzero(feats.grad[~enc_mask_train]).item(), 0)
        self.assertGreater(
            torch.count_nonzero(encoder.gru.weight_ih_l0.grad).item(), 0
        )

    def test_preserves_total_length_when_padded_beyond_max_out_len(self):
        encoder = BiGRUEncoder(input_dim=8, hidden_size=6, num_layers=1, dropout=0.0)
        feats = torch.randn(2, 7, 8)
        out_lens = torch.tensor([4, 2], dtype=torch.long)

        enc_out, enc_mask = encoder(feats, out_lens)

        self.assertEqual(enc_out.shape, (2, 7, 12))
        self.assertEqual(enc_mask.shape, (2, 7))
        self.assertFalse(enc_mask[:, 4:].any().item())
        torch.testing.assert_close(enc_out[:, 4:], torch.zeros_like(enc_out[:, 4:]))

    def test_rejects_invalid_inputs(self):
        encoder = BiGRUEncoder(input_dim=8, hidden_size=4)
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 5, 9), torch.tensor([5, 3]))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 5, 8), torch.tensor([6, 3]))
        with self.assertRaises(ValueError):
            encoder(torch.randn(2, 5, 8), torch.tensor([0, 3]))


if __name__ == "__main__":
    unittest.main()
