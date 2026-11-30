import unittest
from unittest.mock import patch, sentinel

import torch
from torch import nn

from src.models.decoder.rnn_decoder import RNNDecoder


PAD_ID = 5
BOS_ID = 1
EOS_ID = 2
VOCAB_SIZE = 7
HIDDEN_DIM = 8
CELL_TYPES = ("gru", "lstm")


def make_decoder(cell_type):
    return RNNDecoder(
        pad_id=PAD_ID,
        bos_id=BOS_ID,
        eos_id=EOS_ID,
        vocab_size=VOCAB_SIZE,
        cell_type=cell_type,
        enc_dim=5,
        embed_dim=4,
        hidden_dim=HIDDEN_DIM,
        decoder_dropout=0.0,
    )


def logits_for(token_ids):
    return nn.functional.one_hot(torch.tensor(token_ids), num_classes=VOCAB_SIZE).float()


class TestRNNDecoder(unittest.TestCase):
    def setUp(self):
        self.enc_out = torch.linspace(-1.0, 1.0, steps=40).reshape(2, 4, 5)
        self.enc_mask = torch.tensor(
            [[True, True, True, True], [True, True, False, False]]
        )
        self.tgt_in = torch.tensor([[BOS_ID, 3, 4], [BOS_ID, 6, PAD_ID]])
        self.tgt_out = torch.tensor([[3, 4, EOS_ID], [6, EOS_ID, PAD_ID]])

    def test_default_b0_recurrent_configuration(self):
        for cell_type, rnn_class in (("gru", nn.GRU), ("lstm", nn.LSTM)):
            with self.subTest(cell_type=cell_type):
                model = RNNDecoder(
                    pad_id=PAD_ID,
                    bos_id=BOS_ID,
                    eos_id=EOS_ID,
                    vocab_size=VOCAB_SIZE,
                    cell_type=cell_type,
                )

                self.assertIsInstance(model.decoder, rnn_class)
                self.assertEqual(model.decoder.num_layers, 2)
                self.assertEqual(model.decoder.hidden_size, 256)
                self.assertFalse(model.decoder.bidirectional)

    def test_forward_and_backward_with_a_padded_batch(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type)
                enc_out = self.enc_out.clone().requires_grad_()

                logits = model(enc_out, self.enc_mask, self.tgt_in)

                self.assertEqual(logits.shape, (2, 3, VOCAB_SIZE))
                self.assertTrue(torch.isfinite(logits).all().item())
                loss = nn.CrossEntropyLoss(ignore_index=PAD_ID)(
                    logits.transpose(1, 2), self.tgt_out
                )
                loss.backward()

                for name, tensor in (
                    ("encoder features", enc_out),
                    ("embedding", model.embedding.weight),
                    ("attention", model.attention.W_k.weight),
                    ("recurrent layer", model.decoder.weight_ih_l0),
                    ("output layer", model.fc.weight),
                ):
                    with self.subTest(tensor=name):
                        self.assertIsNotNone(tensor.grad)
                        self.assertTrue(torch.isfinite(tensor.grad).all().item())
                        self.assertGreater(torch.count_nonzero(tensor.grad).item(), 0)
                self.assertEqual(torch.count_nonzero(enc_out.grad[~self.enc_mask]).item(), 0)

    def test_forward_feeds_the_ground_truth_tokens_in_order(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type)
                seen_tokens = []

                def record_tokens(_module, inputs):
                    seen_tokens.append(inputs[0])

                with model.embedding.register_forward_pre_hook(record_tokens):
                    model(self.enc_out, self.enc_mask, self.tgt_in)

                torch.testing.assert_close(torch.stack(seen_tokens, dim=1), self.tgt_in)

    def test_forward_carries_the_recurrent_state_between_steps(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type)
                received_states = []
                returned_states = []

                def record_states(_module, inputs, output):
                    received_states.append(inputs[1])
                    returned_states.append(output[1])

                with model.decoder.register_forward_hook(record_states):
                    model(self.enc_out, self.enc_mask, self.tgt_in)

                self.assertEqual(len(received_states), self.tgt_in.size(1))
                zeros = torch.zeros(2, self.enc_out.size(0), HIDDEN_DIM)
                initial_state = (zeros, zeros) if cell_type == "lstm" else zeros
                torch.testing.assert_close(received_states[0], initial_state)
                for received, previous_returned in zip(
                    received_states[1:], returned_states[:-1]
                ):
                    torch.testing.assert_close(received, previous_returned)

    def test_greedy_uses_bos_then_predictions_and_pads_finished_samples(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type)
                steps = [
                    (logits_for([3, 4]), sentinel.after_first),
                    (logits_for([EOS_ID, 6]), sentinel.after_second),
                    (logits_for([4, 3]), sentinel.after_third),
                    (logits_for([6, EOS_ID]), sentinel.after_fourth),
                ]

                with patch.object(model, "_step", side_effect=steps) as step:
                    predictions = model.greedy_decode(
                        self.enc_out, self.enc_mask, max_len=6
                    )

                expected = torch.tensor([[3, EOS_ID, PAD_ID, PAD_ID], [4, 6, 3, EOS_ID]])
                torch.testing.assert_close(predictions, expected)
                self.assertEqual(step.call_count, 4)
                calls = step.call_args_list
                torch.testing.assert_close(calls[0].args[0], torch.tensor([BOS_ID, BOS_ID]))
                torch.testing.assert_close(calls[1].args[0], torch.tensor([3, 4]))
                self.assertEqual(calls[2].args[0][1].item(), 6)
                self.assertEqual(calls[3].args[0][1].item(), 3)
                for call, (_, previous_state) in zip(calls[1:], steps[:-1]):
                    self.assertIs(call.args[1], previous_state)

    def test_greedy_keeps_eos_when_emitted_on_the_first_step(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type)
                with patch.object(
                    model, "_step", return_value=(logits_for([EOS_ID]), None)
                ) as step:
                    predictions = model.greedy_decode(
                        self.enc_out[:1], self.enc_mask[:1], max_len=4
                    )

                torch.testing.assert_close(predictions, torch.tensor([[EOS_ID]]))
                step.assert_called_once()

    def test_greedy_runs_the_real_decoder_and_stops_at_max_len(self):
        for cell_type in CELL_TYPES:
            with self.subTest(cell_type=cell_type):
                model = make_decoder(cell_type).eval()
                with torch.no_grad():
                    model.fc.weight.zero_()

                predictions = model.greedy_decode(
                    self.enc_out[:1], self.enc_mask[:1], max_len=3
                )

                # With all scores equal, argmax chooses the first token (ID 0).
                torch.testing.assert_close(predictions, torch.tensor([[0, 0, 0]]))

    def test_greedy_rejects_a_nonpositive_max_len(self):
        model = make_decoder("gru")
        for max_len in (0, -1):
            with self.subTest(max_len=max_len):
                with self.assertRaises(ValueError):
                    model.greedy_decode(self.enc_out, self.enc_mask, max_len)
