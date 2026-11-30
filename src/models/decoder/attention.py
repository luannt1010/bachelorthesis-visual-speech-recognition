import torch
import torch.nn as nn
import torch.nn.functional as F

class AdditiveAttention(nn.Module):
    def __init__(self, dec_dim=256, enc_dim=256, attn_dim=128):
        super().__init__()
        self.W_q = nn.Linear(dec_dim, attn_dim, bias=False)
        self.W_k = nn.Linear(enc_dim, attn_dim, bias=False)
        self.v = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, decoder_hidden: torch.tensor, enc_out: torch.tensor, enc_mask: torch.tensor):
        """
        decoder_hidden: (B, 256) -> (B, 1, 128)
        enc_out: (B, T', 256) -> (B, T', 128)
        Formula: V.T * tanh(Q + K)
        """
        query_projected = self.W_q(decoder_hidden).unsqueeze(1)
        key_projected = self.W_k(enc_out)

        scores = self.v(torch.tanh(query_projected + key_projected)).squeeze(-1) # -> (B, T')
        scores = scores.masked_fill(~enc_mask, float("-inf"))
        attn_weights = F.softmax(scores, dim=-1)

        context = (attn_weights.unsqueeze(-1) * enc_out).sum(dim=1)

        return attn_weights, context