"""FP32 full-vocab certainty reductions on the sampler's unchanged logits."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _partial(logits, scratch, row_stride, col_stride,
             VOCAB: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    active = col < VOCAB
    x = tl.load(logits + row * row_stride + col * col_stride, mask=active, other=-float('inf')).to(tl.float32)
    high = tl.max(x, axis=0)
    relative_exp = tl.sum(tl.exp(x - high), axis=0)
    raw_sum = tl.sum(tl.where(active, x, 0.), axis=0)
    position = row * CHUNKS * 3 + part * 3
    tl.store(scratch + position, high)
    tl.store(scratch + position + 1, relative_exp)
    tl.store(scratch + position + 2, raw_sum)


@triton.jit
def _finish(scratch, out,
            VOCAB: tl.constexpr, LOG_VOCAB: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    position = row * CHUNKS * 3 + part * 3
    active = part < CHUNKS
    high = tl.load(scratch + position, mask=active, other=-float('inf'))
    rel = tl.load(scratch + position + 1, mask=active, other=0.)
    raw = tl.load(scratch + position + 2, mask=active, other=0.)
    peak = tl.max(high, axis=0)
    total = tl.sum(rel * tl.exp(high - peak), axis=0)
    cert = peak + tl.log(total) - tl.sum(raw, axis=0) / VOCAB - LOG_VOCAB
    tl.store(out + row, cert)


def read_full_vocabulary(logits):
    """Return KL(U||p) for each next-token row before temperature, penalties or top-p."""
    rows, vocab = logits.shape
    block = 4096
    chunks = triton.cdiv(vocab, block)
    scratch = torch.empty((rows, chunks, 3), dtype=torch.float32, device=logits.device)
    out = torch.empty(rows, dtype=torch.float32, device=logits.device)
    _partial[(rows, chunks)](logits, scratch, logits.stride(0), logits.stride(1),
                              VOCAB=vocab, CHUNKS=chunks, BLOCK=block)
    _finish[(rows,)](scratch, out, VOCAB=vocab, LOG_VOCAB=math.log(vocab),
                    CHUNKS=chunks, BLOCK=triton.next_power_of_2(chunks))
    return out
