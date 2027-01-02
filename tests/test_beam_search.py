import itertools
import math
import unittest

import torch
from torch import nn

from src.models.decoder.beam_search import CTCPrefixScorer, beam_search
from src.models.decoder.rnn_decoder import RNNDecoder
from src.models.vsr_seq2seq import build_vsr_seq2seq

PAD, BOS, EOS, A, B = 0, 1, 2, 3, 4
VOCAB = 5


def _collapse(path, blank):
    out, prev = [], None
    for token in path:
        if token != prev and token != blank:
            out.append(token)
        prev = token
    return tuple(out)


def _brute_force(log_probs, blank):
    """Trả về {chuỗi nhãn: xác suất} bằng cách liệt kê mọi alignment."""
    probs = log_probs.double().exp()
    totals = {}
    T, V = probs.shape
    for path in itertools.product(range(V), repeat=T):
        p = math.prod(probs[t, k].item() for t, k in enumerate(path))
        label = _collapse(path, blank)
        totals[label] = totals.get(label, 0.0) + p
    return totals


class TestCTCPrefixScorer(unittest.TestCase):
    def setUp(self):
        gen = torch.Generator().manual_seed(5)
        self.blank = 0
        # float64 để mỗi hàng có tổng xác suất đúng bằng 1 như brute-force giả định.
        logits = torch.randn(4, 3, generator=gen, dtype=torch.float64)
        self.log_probs = torch.log_softmax(logits, dim=-1)
        self.totals = _brute_force(self.log_probs, self.blank)
        self.scorer = CTCPrefixScorer(self.log_probs, self.blank)

    def _prefix_prob(self, prefix):
        return sum(p for label, p in self.totals.items() if label[: len(prefix)] == prefix)

    def _state_of(self, prefix):
        r_n, r_b = self.scorer.initial_state()
        last = torch.tensor([-1])
        psi = torch.zeros(1, dtype=torch.float64)
        for token in prefix:
            new_r_n, new_r_b, new_psi = self.scorer.extend(r_n, r_b, last, torch.tensor([[token]]))
            r_n, r_b, psi = new_r_n[:, 0], new_r_b[:, 0], new_psi[:, 0]
            last = torch.tensor([token])
        return r_n, r_b, psi

    def test_prefix_and_full_scores_match_brute_force(self):
        prefixes = [(1,), (2,), (1, 1), (1, 2), (2, 1), (1, 2, 1), (2, 2, 2), (1, 1, 1, 1)]
        for prefix in prefixes:
            with self.subTest(prefix=prefix):
                r_n, r_b, psi = self._state_of(prefix)
                expected_prefix = self._prefix_prob(prefix)
                expected_full = self.totals.get(prefix, 0.0)
                self.assertAlmostEqual(math.exp(psi.item()), expected_prefix, places=10)
                full = CTCPrefixScorer.full_score(r_n, r_b).exp().item()
                self.assertAlmostEqual(full, expected_full, places=10)

    def test_empty_prefix_full_score_is_the_all_blank_path(self):
        r_n, r_b = self.scorer.initial_state()
        full = CTCPrefixScorer.full_score(r_n, r_b).exp().item()
        self.assertAlmostEqual(full, self.totals.get((), 0.0), places=10)

    def test_extend_scores_many_candidates_at_once_and_blocks_blank(self):
        r_n, r_b, _ = self._state_of((1,))
        _, _, psi = self.scorer.extend(r_n, r_b, torch.tensor([1]), torch.tensor([[0, 1, 2]]))
        self.assertTrue(psi[0, 0].isneginf())
        self.assertAlmostEqual(psi[0, 1].exp().item(), self._prefix_prob((1, 1)), places=10)
        self.assertAlmostEqual(psi[0, 2].exp().item(), self._prefix_prob((1, 2)), places=10)


class ScriptedDecoder(nn.Module):
    """Decoder giả: phân phối token chỉ phụ thuộc prefix đã sinh."""

    def __init__(self, table, default):
        super().__init__()
        self.pad_id, self.bos_id, self.eos_id, self.vocab_size = PAD, BOS, EOS, VOCAB
        self.table = table
        self.default = default

    def decode_limits(self, enc_mask, max_len):
        return torch.full((enc_mask.size(0),), max_len, dtype=torch.long)

    def precompute_keys(self, enc_out):
        return enc_out

    def _init_state(self, enc_out, enc_mask=None):
        return [()] * enc_out.size(0)

    def reorder_state(self, state, index):
        return [state[i] for i in index.tolist()]

    def _step(self, token_ids, state, enc_out, enc_mask, keys=None):
        new_state, rows = [], []
        for prefix, token in zip(state, token_ids.tolist()):
            prefix = prefix if token == BOS else prefix + (token,)
            new_state.append(prefix)
            probs = self.table.get(prefix, self.default)
            row = torch.full((VOCAB,), 1e-9)
            for tok, p in probs.items():
                row[tok] = p
            rows.append(row.log())
        return torch.stack(rows), new_state


def _run(decoder, enc_len=3, **kwargs):
    enc_out = torch.zeros(1, enc_len, 2)
    enc_mask = torch.ones(1, enc_len, dtype=torch.bool)
    return beam_search(decoder, enc_out, enc_mask, **kwargs)[0].tolist()


class TestBeamSearch(unittest.TestCase):
    def test_beam_finds_a_better_sequence_than_greedy(self):
        decoder = ScriptedDecoder(
            {(): {A: 0.6, B: 0.4}, (A,): {EOS: 0.4, A: 0.3, B: 0.3}, (B,): {EOS: 0.95, A: 0.05}},
            default={EOS: 1.0},
        )
        # beam=1 là greedy: a (0.6) rồi eos (0.4) -> 0.24.
        self.assertEqual(_run(decoder, max_len=5, beam_size=1, length_penalty=0.0), [A, EOS])
        # beam=2 thấy b, eos với xác suất 0.4 * 0.95 = 0.38.
        self.assertEqual(_run(decoder, max_len=5, beam_size=2, length_penalty=0.0), [B, EOS])

    def test_hypotheses_are_forced_to_end_at_the_length_limit(self):
        decoder = ScriptedDecoder({}, default={A: 0.9, EOS: 0.1})
        self.assertEqual(_run(decoder, max_len=4, beam_size=1), [A, A, A, EOS])

    def test_stops_after_beam_size_finished_hypotheses(self):
        decoder = ScriptedDecoder({}, default={A: 0.9, EOS: 0.1})
        hyp = _run(decoder, max_len=50, beam_size=3, length_penalty=1.0)
        self.assertEqual(hyp[-1], EOS)
        self.assertLessEqual(len(hyp), 4)

    def test_ctc_prefix_score_stops_a_repetition_loop(self):
        # Attention gần như luôn chọn "a" nên tự nó lặp tới giới hạn độ dài.
        decoder = ScriptedDecoder({}, default={A: 0.9, EOS: 0.05, B: 0.05})
        self.assertEqual(_run(decoder, max_len=8, beam_size=1), [A] * 7 + [EOS])

        # CTC: frame 0 chắc chắn là "a", hai frame sau là blank -> đúng một "a".
        ctc = torch.full((1, 3, VOCAB), 1e-4)
        ctc[0, 0, A] = 1.0
        ctc[0, 1:, PAD] = 1.0
        ctc_log_probs = torch.log(ctc / ctc.sum(-1, keepdim=True))
        for weight, beam in ((0.3, 1), (0.3, 3), (0.5, 3), (1.0, 3)):
            with self.subTest(ctc_weight=weight, beam_size=beam):
                hyp = _run(
                    decoder, max_len=8, beam_size=beam, length_penalty=1.0,
                    ctc_log_probs=ctc_log_probs, ctc_weight=weight,
                )
                self.assertEqual(hyp, [A, EOS])

        # ``ctc_pre_beam`` nhỏ: EOS nằm ngoài top-K của attention nhưng vẫn phải được chấm.
        for pre_beam in (1, 2, VOCAB - 1):
            with self.subTest(ctc_pre_beam=pre_beam):
                hyp = _run(
                    decoder, max_len=8, beam_size=3, length_penalty=1.0,
                    ctc_log_probs=ctc_log_probs, ctc_weight=0.3, ctc_pre_beam=pre_beam,
                )
                self.assertEqual(hyp, [A, EOS])

    def test_rejects_invalid_arguments(self):
        decoder = ScriptedDecoder({}, default={EOS: 1.0})
        for kwargs in ({"beam_size": 0}, {"ctc_weight": 1.5}, {"ctc_weight": 0.5}, {"length_penalty": -1},
                       {"ctc_pre_beam": 0}, {"ctc_pre_beam": -1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                _run(decoder, max_len=3, **kwargs)


class TestBeamSearchWithRealModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.decoder = RNNDecoder(
            pad_id=PAD, bos_id=BOS, eos_id=EOS, vocab_size=VOCAB,
            hidden_dim=8, enc_dim=6, embed_dim=4, decoder_dropout=0.0,
        ).eval()
        self.enc_out = torch.randn(2, 5, 6)
        self.enc_mask = torch.tensor([[True] * 5, [True, True, True, False, False]])

    def test_beam_size_one_matches_greedy_until_the_limit(self):
        greedy = self.decoder.greedy_decode(self.enc_out, self.enc_mask, max_len=6)
        beam = beam_search(self.decoder, self.enc_out, self.enc_mask, max_len=6, beam_size=1)
        limits = self.decoder.decode_limits(self.enc_mask, 6).tolist()
        for b, limit in enumerate(limits):
            g = greedy[b].tolist()
            g = g[: g.index(EOS) + 1] if EOS in g else g[:limit]
            hyp = beam[b].tolist()
            hyp = hyp[: hyp.index(EOS) + 1]
            if g[-1] == EOS:
                self.assertEqual(hyp, g)
            else:  # greedy chạm giới hạn: beam thay token cuối bằng EOS bắt buộc
                self.assertEqual(hyp[:-1], g[: limit - 1])

    def test_padded_batch_gives_the_same_result_as_each_clip_alone(self):
        batched = beam_search(self.decoder, self.enc_out, self.enc_mask, max_len=6, beam_size=3)
        for b in range(2):
            valid = int(self.enc_mask[b].sum())
            alone = beam_search(
                self.decoder, self.enc_out[b : b + 1, :valid], self.enc_mask[b : b + 1, :valid],
                max_len=6, beam_size=3,
            )
            row = batched[b].tolist()
            self.assertEqual(row[: row.index(EOS) + 1], alone[0].tolist())


class TestSeq2SeqBeamSearch(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        cfg = {
            "frontend": {"type": "conv3d_2d", "stem_channels": 4, "stage_channels": [4, 8],
                         "out_dim": 8, "temporal_kernel": 3},
            "encoder": {"type": "conformer", "d_model": 8, "num_layers": 1, "num_heads": 2,
                        "dropout_rate": 0.0, "conv_kernel_size": 3},
            "decoder": {"type": "rnn", "cell_type": "lstm", "hidden_dim": 8, "embed_dim": 4,
                        "num_layers": 1, "decoder_dropout": 0.0},
        }
        self.model = build_vsr_seq2seq(cfg, vocab_size=VOCAB, pad_id=PAD, bos_id=BOS, eos_id=EOS).eval()
        self.videos = torch.randn(2, 1, 6, 24, 24)
        self.video_lens = torch.tensor([6, 4])

    def test_beam_output_rows_end_with_eos_then_padding(self):
        if getattr(self.model, "ctc_head", None) is None:
            self.model.ctc_head = nn.Linear(8, VOCAB)  # giống ctc_head của nhánh Hybrid CTC
        for ctc_weight in (0.0, 0.3):
            with self.subTest(ctc_weight=ctc_weight):
                out = self.model.beam_search(
                    self.videos, self.video_lens, max_len=10, beam_size=3, ctc_weight=ctc_weight
                )
                self.assertEqual(out.size(0), 2)
                for row in out.tolist():
                    self.assertIn(EOS, row)
                    self.assertTrue(all(t == PAD for t in row[row.index(EOS) + 1 :]))
                    self.assertNotIn(BOS, row)

    def test_ctc_weight_needs_a_ctc_head(self):
        if getattr(self.model, "ctc_head", None) is not None:
            self.skipTest("model already has a ctc_head")
        with self.assertRaises(ValueError):
            self.model.beam_search(self.videos, self.video_lens, max_len=5, ctc_weight=0.3)


if __name__ == "__main__":
    unittest.main()
