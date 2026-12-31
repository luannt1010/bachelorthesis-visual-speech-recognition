import unittest

import torch

from scripts import check_ssl_ckpt


class TestCheckSSLCheckpoint(unittest.TestCase):
    def test_pretrain_checkpoint_is_accepted(self):
        state = {
            "feature_extractor_video.resnet.trunk.conv1.weight": torch.zeros(2, 2),
            "encoder.layers.0.fc1.weight": torch.zeros(3, 3),
            "label_embs_concat": torch.zeros(4, 2),
            "final_proj.weight": torch.zeros(2, 2),
        }
        info = check_ssl_ckpt.describe_state(state, {"_name": "av_hubert", "encoder_layers": 12})
        self.assertEqual(info["kind"], "SSL pretrain")
        self.assertEqual(info["encoder_layers"], 12)
        self.assertEqual(info["params"], 4 + 9 + 8 + 4)

    def test_finetuned_checkpoint_is_rejected(self):
        state = {"encoder.w2v_model.encoder.layers.0.fc1.weight": torch.zeros(2, 2),
                 "decoder.embed_tokens.weight": torch.zeros(5, 2)}
        info = check_ssl_ckpt.describe_state(state, {"_name": "av_hubert_seq2seq"})
        self.assertEqual(info["kind"], "fine-tuned")
        self.assertTrue(info["has_decoder"])
        self.assertEqual(info["encoder_params"], 4)

    def test_known_download_urls(self):
        self.assertEqual(
            check_ssl_ckpt.SSL_CHECKPOINTS["base_lrs3_iter5.pt"],
            "https://dl.fbaipublicfiles.com/avhubert/model/lrs3/clean-pretrain/base_lrs3_iter5.pt",
        )
        self.assertIn("/lrs3_vox/clean-pretrain/", check_ssl_ckpt.SSL_CHECKPOINTS["large_vox_iter5.pt"])

    def test_download_requires_license_acceptance(self):
        import io
        import sys
        from unittest.mock import patch

        with patch.object(sys, "stderr", new_callable=io.StringIO), self.assertRaises(SystemExit):
            check_ssl_ckpt.main(["--download", "base_lrs3_iter5.pt"])


if __name__ == "__main__":
    unittest.main()
