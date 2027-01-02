"""Beam search cho ``RNNDecoder``, có thể kết hợp điểm CTC prefix.

Điểm của một giả thuyết ``g`` (chuỗi token chưa gồm BOS) là
``(1 - λ) * log P_att(g) + λ * log P_ctc_prefix(g)`` với ``λ = ctc_weight``
(hybrid CTC/attention one-pass, Watanabe et al. 2017). Khi ``g`` kết thúc bằng
EOS, phần CTC là xác suất toàn chuỗi ``log P_ctc(y = g)``.

Nhánh CTC chỉ cho điểm cao các chuỗi khớp số "đỉnh" ký tự trong video, nên
giả thuyết lặp từ (nguồn chính của Insertions) bị loại ngay khi đang tìm, thay
vì chỉ bị phạt sau khi đã sinh xong.

Điểm CTC prefix (``CTCPrefixScorer``) dùng công thức truy hồi của Graves (2012)
nhưng tính cả trục thời gian một lần bằng ``logcumsumexp``: truy hồi
``r_t = (r_{t-1} + phi_{t-1}) * x_t`` là tuyến tính bậc một nên
``log r_t = A_t + logcumsumexp_s(log phi_{s-1} - A_{s-1})`` với ``A = cumsum(log x)``.
Tính trong float64 để phép trừ ``A`` không mất độ chính xác.

``beam_search`` trả về tensor ``(B, L)`` giống ``greedy_decode``: mỗi hàng là
chuỗi token kết thúc bằng EOS, phần còn lại là PAD.
"""

import torch
import torch.nn.functional as F

NEG_INF = float("-inf")
# Chặn dưới log-prob trước khi cộng dồn: exp(-1e4) đã bằng 0, mà A vẫn đủ nhỏ để
# float64 giữ chính xác (|A| <= 1e4 * T).
_MIN_LOG_PROB = -1e4


class CTCPrefixScorer:
    """Điểm CTC prefix cho một mẫu.

    ``log_probs``: ``(T, V)`` log-softmax của nhánh CTC, chỉ gồm các bước hợp lệ.
    Trạng thái của mỗi giả thuyết là ``r_n, r_b`` shape ``(T,)``: log xác suất
    các frame ``0..t`` sinh ra đúng prefix và frame ``t`` là ký tự (``n``) hoặc
    blank (``b``).
    """

    def __init__(self, log_probs: torch.Tensor, blank_id: int):
        if log_probs.dim() != 2 or log_probs.size(0) < 1:
            raise ValueError("log_probs must have shape (T, V) with T >= 1")
        if not 0 <= blank_id < log_probs.size(1):
            raise ValueError(f"blank_id {blank_id} is outside the vocabulary")
        self.x = log_probs.double().clamp(min=_MIN_LOG_PROB)
        self.blank_id = int(blank_id)
        self.cum_blank = self.x[:, self.blank_id].cumsum(0)  # (T,)

    def initial_state(self):
        """Trạng thái của prefix rỗng: ``r_n = -inf``, ``r_b[t] = sum x[0..t, blank]``."""
        r_n = torch.full_like(self.cum_blank, NEG_INF)[None]
        return r_n, self.cum_blank[None].clone()

    @staticmethod
    def full_score(r_n: torch.Tensor, r_b: torch.Tensor) -> torch.Tensor:
        """``log P_ctc(y = g)`` cho từng giả thuyết, shape ``(n,)``."""
        return torch.logaddexp(r_n[:, -1], r_b[:, -1])

    def extend(self, r_n, r_b, last, cand):
        """Nối token ``cand`` vào từng giả thuyết.

        ``r_n, r_b``: ``(n, T)``; ``last``: ``(n,)`` token cuối của giả thuyết,
        ``-1`` nếu rỗng; ``cand``: ``(n, M)``. Trả về ``r_n, r_b`` mới
        ``(n, M, T)`` và log xác suất prefix ``psi`` ``(n, M)``. Token blank
        không phải nhãn nên có ``psi = -inf``.
        """
        x_c = self.x.t()[cand]  # (n, M, T)
        A = x_c.cumsum(-1)
        both = torch.logaddexp(r_n, r_b)
        # Lặp lại đúng ký tự cuối thì bắt buộc phải có blank xen giữa.
        same = cand.eq(last[:, None]).unsqueeze(-1)
        phi = torch.where(same, r_b[:, None, :], both[:, None, :])
        empty = last.lt(0)[:, None]
        init = torch.where(empty, x_c[..., 0], torch.full_like(x_c[..., 0], NEG_INF))

        e = torch.cat(((init - A[..., 0]).unsqueeze(-1), phi[..., :-1] - A[..., :-1]), dim=-1)
        new_r_n = A + torch.logcumsumexp(e, dim=-1)
        f = torch.cat(
            (
                torch.full_like(new_r_n[..., :1], NEG_INF),
                new_r_n[..., :-1] - self.cum_blank[:-1],
            ),
            dim=-1,
        )
        new_r_b = self.cum_blank + torch.logcumsumexp(f, dim=-1)
        psi = torch.logsumexp(
            torch.cat((init.unsqueeze(-1), phi[..., :-1] + x_c[..., 1:]), dim=-1), dim=-1
        )
        psi = psi.masked_fill(cand.eq(self.blank_id), NEG_INF)
        return new_r_n, new_r_b, psi


def _validate(beam_size, ctc_weight, length_penalty, ctc_pre_beam=None):
    if beam_size < 1:
        raise ValueError("beam_size must be positive")
    if not 0.0 <= ctc_weight <= 1.0:
        raise ValueError("ctc_weight must be in [0, 1]")
    if length_penalty < 0:
        raise ValueError("length_penalty must be non-negative")
    if ctc_pre_beam is not None and ctc_pre_beam < 1:
        raise ValueError("ctc_pre_beam must be None or >= 1")


def _beam_search_one(decoder, enc_out, enc_mask, limit, beam_size, scorer, ctc_weight,
                     length_penalty, ctc_pre_beam):
    """Beam search cho một mẫu; ``enc_out`` ``(1, T, D)`` không có padding."""
    device = enc_out.device
    eos, pad, bos = decoder.eos_id, decoder.pad_id, decoder.bos_id
    keys = decoder.precompute_keys(enc_out)
    state = decoder._init_state(enc_out, enc_mask)

    hyps = [[]]
    scores = torch.zeros(1, dtype=torch.float64, device=device)
    inputs = torch.full((1,), bos, dtype=torch.long, device=device)
    if scorer is not None:
        r_n, r_b = scorer.initial_state()
        psi = torch.zeros(1, dtype=torch.float64, device=device)
        last_label = torch.full((1,), -1, dtype=torch.long, device=device)
    finished = []  # (điểm đã chuẩn hóa độ dài, chuỗi token gồm EOS)

    for step in range(limit):
        n = len(hyps)
        logits, state = decoder._step(
            inputs,
            state,
            enc_out.expand(n, -1, -1),
            enc_mask.expand(n, -1),
            keys=keys.expand(n, -1, -1),
        )
        att = F.log_softmax(logits.double(), dim=-1)
        att[:, pad] = NEG_INF
        att[:, bos] = NEG_INF
        if step == limit - 1:
            # Hết độ dài cho phép: mọi giả thuyết phải kết thúc ở bước này.
            only_eos = torch.full_like(att, NEG_INF)
            only_eos[:, eos] = att[:, eos]
            att = only_eos
        vocab_size = att.size(1)

        if scorer is None:
            joint, cand = att.topk(min(beam_size, vocab_size), dim=-1)
        else:
            if ctc_pre_beam is None or ctc_pre_beam >= vocab_size:
                cand = torch.arange(vocab_size, device=device).expand(n, -1)
            else:
                # Luôn giữ EOS: decoder bị lặp có thể đẩy EOS khỏi top-K, khi đó CTC
                # không kết thúc câu sớm được.
                non_eos = att.clone()
                non_eos[:, eos] = NEG_INF
                cand = torch.cat(
                    (non_eos.topk(ctc_pre_beam, dim=-1).indices, torch.full((n, 1), eos, device=device)),
                    dim=-1,
                )
            att_c = att.gather(1, cand)
            cand_r_n, cand_r_b, ctc_c = scorer.extend(r_n, r_b, last_label, cand)
            eos_score = scorer.full_score(r_n, r_b)
            ctc_c = torch.where(cand.eq(eos), eos_score[:, None], ctc_c)
            blocked = att_c.isneginf()
            joint = (1.0 - ctc_weight) * att_c.masked_fill(blocked, 0.0)
            joint = joint + ctc_weight * (ctc_c - psi[:, None])
            joint = joint.masked_fill(blocked, NEG_INF)

        total = (scores[:, None] + joint).flatten()
        width = joint.size(1)
        next_hyps, origin, column, next_scores = [], [], [], []
        for rank, index in enumerate(total.argsort(descending=True).tolist()):
            score = total[index].item()
            if score == NEG_INF:
                break
            row, col = divmod(index, width)
            token = int(cand[row, col])
            if token == eos:
                # Như fairseq: chỉ chốt EOS nằm trong top-K ứng viên của bước này.
                if rank < beam_size:
                    seq = hyps[row] + [eos]
                    finished.append((score / (len(seq) ** length_penalty), seq))
                continue
            next_hyps.append(hyps[row] + [token])
            origin.append(row)
            column.append(col)
            next_scores.append(score)
            if len(next_hyps) == beam_size:
                break

        if len(finished) >= beam_size or not next_hyps:
            break
        rows = torch.tensor(origin, dtype=torch.long, device=device)
        state = decoder.reorder_state(state, rows)
        scores = torch.tensor(next_scores, dtype=torch.float64, device=device)
        inputs = torch.tensor([seq[-1] for seq in next_hyps], dtype=torch.long, device=device)
        if scorer is not None:
            cols = torch.tensor(column, dtype=torch.long, device=device)
            r_n = cand_r_n[rows, cols]
            r_b = cand_r_b[rows, cols]
            psi = ctc_c[rows, cols]
            last_label = inputs.clone()
        hyps = next_hyps

    if finished:
        return max(finished, key=lambda item: item[0])[1]
    # Chỉ xảy ra khi mọi ứng viên đều có điểm -inf (ví dụ CTC không cho phép chuỗi nào).
    return [eos]


@torch.no_grad()
def beam_search(
    decoder,
    enc_out,
    enc_mask,
    max_len,
    beam_size=5,
    ctc_log_probs=None,
    ctc_weight=0.0,
    blank_id=None,
    length_penalty=1.0,
    ctc_pre_beam=None,
):
    """Beam search cho cả batch, từng mẫu một.

    ``ctc_log_probs``: ``(B, T', V)`` log-softmax của nhánh CTC trên ``enc_out``,
    bắt buộc khi ``ctc_weight > 0``. ``blank_id`` mặc định là ``decoder.pad_id``
    (cùng quy ước ``nn.CTCLoss(blank=pad_id)`` của trainer). ``length_penalty``
    là số mũ ``α`` khi chuẩn hóa ``score / len^α``. ``ctc_pre_beam`` giới hạn số
    token (ngoài EOS) được tính điểm CTC ở mỗi bước, EOS luôn được tính thêm
    (mặc định cả từ điển).
    """
    _validate(beam_size, ctc_weight, length_penalty, ctc_pre_beam)
    use_ctc = ctc_weight > 0.0
    if use_ctc and ctc_log_probs is None:
        raise ValueError("ctc_weight > 0 requires ctc_log_probs")
    if blank_id is None:
        blank_id = decoder.pad_id

    limits = decoder.decode_limits(enc_mask, max_len).tolist()
    sequences = []
    for b, limit in enumerate(limits):
        valid = int(enc_mask[b].sum().item())
        if valid < 1:
            raise ValueError(f"sample {b} has no valid encoder step")
        # Cắt padding: attention đã che padding nên kết quả không đổi.
        sample_out = enc_out[b : b + 1, :valid]
        sample_mask = enc_mask[b : b + 1, :valid]
        scorer = CTCPrefixScorer(ctc_log_probs[b, :valid], blank_id) if use_ctc else None
        sequences.append(
            _beam_search_one(
                decoder, sample_out, sample_mask, int(limit), beam_size, scorer,
                float(ctc_weight), float(length_penalty), ctc_pre_beam,
            )
        )

    width = max(len(seq) for seq in sequences)
    out = torch.full((len(sequences), width), decoder.pad_id, dtype=torch.long, device=enc_out.device)
    for b, seq in enumerate(sequences):
        out[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=enc_out.device)
    return out
