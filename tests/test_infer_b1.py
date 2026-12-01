import os
import sys
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest.mock import Mock, call, patch

import numpy as np
import torch

from src.models.b1_avhubert.infer_wrapper import InferAVHuBert, load_config


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "b1_pretrained.yaml"


class TestInferAVHuBert(unittest.TestCase):
    def setUp(self):
        self.config = load_config(CONFIG_PATH)
        self.model = Mock()
        self.model.to.return_value = self.model
        self.models = [self.model]
        self.dictionary = Mock()
        self.dictionary.pad.return_value = 1
        self.dictionary.string.return_value = "▁hello ▁world"
        self.tokenizer = Mock()
        self.tokenizer.decode.return_value = "  hello world  "
        self.generator = Namespace(symbols_to_strip_from_output={2})
        self.top_tokens = torch.tensor([7, 8, 2])
        self.task = Mock(
            cfg=Namespace(image_crop_size=88, image_mean=0.25, image_std=0.5),
            target_dictionary=self.dictionary,
            s2s_tokenizer=self.tokenizer,
        )
        self.task.build_generator.return_value = self.generator

        self.fairseq_calls = Mock()
        self.fairseq = ModuleType("fairseq")
        self.fairseq.utils = self.fairseq_calls.utils
        self.fairseq.checkpoint_utils = self.fairseq_calls.checkpoint_utils
        self.load_checkpoint = self.fairseq.checkpoint_utils.load_model_ensemble_and_task
        self.load_checkpoint.return_value = (self.models, None, self.task)

    def make_wrapper(self, device=None):
        with patch.dict(sys.modules, {"fairseq": self.fairseq}):
            return InferAVHuBert(CONFIG_PATH, device=device)

    def test_registers_avhubert_before_loading_checkpoint_and_builds_generator(self):
        wrapper = self.make_wrapper()

        user_dir = str((ROOT / self.config["avhubert_user_dir"]).resolve())
        self.assertEqual(
            self.fairseq_calls.mock_calls,
            [
                call.utils.import_user_module(Namespace(user_dir=user_dir)),
                call.checkpoint_utils.load_model_ensemble_and_task(
                    [self.config["checkpoint_path"]]
                ),
            ],
        )
        device = torch.device(self.config["device"])
        self.assertEqual(wrapper.device, device)
        self.assertEqual(self.model.mock_calls, [call.to(device), call.eval()])
        self.task.build_generator.assert_called_once_with(
            self.models, Namespace(**self.config["generation"])
        )
        self.assertIs(wrapper.dictionary, self.dictionary)
        self.assertIs(wrapper.tokenizer, self.tokenizer)

    def test_predicts_video_only_uses_checkpoint_transform_and_decodes_top_beam(self):
        wrapper = self.make_wrapper(device="cpu")
        self.model.to.assert_called_once_with(torch.device("cpu"))
        pixels = np.arange(3 * 96 * 96).reshape(3, 96, 96)
        roi = (pixels % 251).astype(np.uint8)

        def infer(generator, models, sample):
            self.assertFalse(torch.is_grad_enabled())
            self.assertIs(generator, self.generator)
            self.assertIs(models, self.models)
            self.assertNotIn("target", sample)
            return [[{"tokens": self.top_tokens}, {"tokens": torch.tensor([9, 2])}]]

        self.task.inference_step.side_effect = infer
        for size, offset in ((88, 4), (84, 6)):
            with self.subTest(crop_size=size):
                self.task.cfg.image_crop_size = size
                with torch.enable_grad():
                    transcript = wrapper.predict_roi(roi)

                self.assertEqual(transcript, "hello world")
                sample = self.task.inference_step.call_args.args[2]
                net_input = sample["net_input"]
                source = net_input["source"]
                self.assertIsNone(source["audio"])
                expected_crop = roi[:, offset:96 - offset, offset:96 - offset]
                expected = torch.from_numpy(expected_crop).float() / 255
                expected = (expected - 0.25) / 0.5
                torch.testing.assert_close(source["video"], expected[None, None])
                torch.testing.assert_close(
                    net_input["padding_mask"], torch.zeros((1, 3), dtype=torch.bool)
                )

                tokens = self.dictionary.string.call_args.args[0]
                torch.testing.assert_close(tokens, self.top_tokens)
                self.assertEqual(
                    self.dictionary.string.call_args.kwargs,
                    {"extra_symbols_to_ignore": {1, 2}},
                )
                self.assertEqual(self.tokenizer.decode.call_args, call("▁hello ▁world"))

        self.assertEqual(self.task.inference_step.call_count, 2)
        self.load_checkpoint.assert_called_once()
        self.task.build_generator.assert_called_once()

    def test_rejects_invalid_roi_before_inference(self):
        wrapper = self.make_wrapper(device="cpu")
        cases = (
            (np.zeros((96, 96), dtype=np.uint8), "Expected ROI shape"),
            (np.zeros((2, 88, 88), dtype=np.uint8), "Expected ROI shape"),
            (np.zeros((0, 96, 96), dtype=np.uint8), "non-empty uint8 ROI"),
            (np.zeros((2, 96, 96), dtype=np.float32), "non-empty uint8 ROI"),
        )
        for roi, message in cases:
            with self.subTest(shape=roi.shape, dtype=roi.dtype):
                with self.assertRaisesRegex(ValueError, message):
                    wrapper.predict_roi(roi)
        self.task.inference_step.assert_not_called()


class TestB1CheckpointSmoke(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("B1_TEST_ROI"), "Set B1_TEST_ROI to a real ROI .npy")
    def test_real_checkpoint_transcribes_roi(self):
        roi = np.load(os.environ["B1_TEST_ROI"], allow_pickle=False)
        wrapper = InferAVHuBert(CONFIG_PATH, device=os.environ.get("B1_TEST_DEVICE"))

        transcript = wrapper.predict_roi(roi)

        self.assertIsInstance(transcript, str)
        self.assertTrue(transcript.strip(), "B1 returned an empty transcript")
