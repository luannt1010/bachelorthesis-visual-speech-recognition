"""Vị trí cũ của ConformerEncoder, giữ lại để code import đường dẫn cũ không gãy.

ConformerEncoder là encoder nên đã chuyển sang ``src/models/encoder/conformer_encoder.py``.
Code mới import từ đó.
"""

from src.models.encoder.conformer_encoder import (  # noqa: F401
    FFN,
    MHA,
    ConformerBlock,
    ConformerEncoder,
    ConvModule,
    MaskedBatchNorm1d,
)
