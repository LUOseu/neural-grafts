"""Triton reductions on the raw full-vocabulary V0 sampler logits."""

import math

import torch
import triton
import triton.language as tl


@triton.jit
def _partials(logits, moments, top_logits, top_ids, row_stride, col_stride,
              VOCAB: tl.constexpr, CHUNKS: tl.constexpr, BLOCK: tl.constexpr, TOP: tl.constexpr):
    row, part = tl.program_id(0), tl.program_id(1)
    col = part * BLOCK + tl.arange(0, BLOCK)
    active = col < VOCAB
    scores = tl.load(logits + row * row_stride + col * col_stride, mask=active, other=-float('inf')).to(tl.float32)
    maximum = tl.max(scores, axis=0)
    centered = tl.where(active, scores - maximum, 0.)
    mass = tl.where(active, tl.exp(centered), 0.)
    off = (row * CHUNKS + part) * 4
    tl.store(moments + off, maximum)
    tl.store(moments + off + 1, tl.sum(mass, axis=0))
    tl.store(moments + off + 2, tl.sum(tl.where(active, scores, 0.), axis=0))
    tl.store(moments + off + 3, tl.sum(mass * centered, axis=0))
    remaining = active
    for rank in tl.static_range(0, TOP):
        candidate = tl.max(tl.where(remaining, scores, -float('inf')), axis=0)
        token = tl.min(tl.where(remaining & (scores == candidate), col, VOCAB), axis=0)
        tl.store(top_logits + (row * CHUNKS + part) * TOP + rank, candidate)
        tl.store(top_ids + (row * CHUNKS + part) * TOP + rank, token)
        remaining = remaining & (col != token)


@triton.jit
def _reduce(moments, top_logits, top_ids, values, tokens,
            VOCAB: tl.constexpr, LOGVOCAB: tl.constexpr, CHUNKS: tl.constexpr, TOP: tl.constexpr,
            BLOCK: tl.constexpr, TOPBLOCK: tl.constexpr):
    row = tl.program_id(0)
    part = tl.arange(0, BLOCK)
    off = (row * CHUNKS + part) * 4
    valid = part < CHUNKS
    high = tl.load(moments + off, mask=valid, other=-float('inf'))
    local_mass = tl.load(moments + off + 1, mask=valid, other=0.)
    raw_sum = tl.load(moments + off + 2, mask=valid, other=0.)
    weighted = tl.load(moments + off + 3, mask=valid, other=0.)
    maximum = tl.max(high, axis=0)
    shift = tl.where(valid, high - maximum, 0.)
    scale = tl.where(valid, tl.exp(shift), 0.)
    total = tl.sum(scale * local_mass, axis=0)
    logarithm = tl.log(total)
    entropy = logarithm - tl.sum(scale * (weighted + shift * local_mass), axis=0) / total
    cert = maximum + logarithm - tl.sum(raw_sum, axis=0) / VOCAB - LOGVOCAB
    tl.store(values + row * 3, entropy)
    tl.store(values + row * 3 + 1, cert)
    tl.store(values + row * 3 + 2, maximum + logarithm)
    if TOP:
        i = tl.arange(0, TOPBLOCK)
        wanted = i < CHUNKS * TOP
        ptr = row * CHUNKS * TOP + i
        x = tl.load(top_logits + ptr, mask=wanted, other=-float('inf'))
        ids = tl.load(top_ids + ptr, mask=wanted, other=VOCAB)
        for rank in tl.static_range(0, TOP):
            peak = tl.max(tl.where(wanted, x, -float('inf')), axis=0)
            token = tl.min(tl.where(wanted & (x == peak), ids, VOCAB), axis=0)
            tl.store(tokens + row * TOP + rank, token)
            wanted = wanted & (ids != token)


def project(logits, top_k):
    rows, vocab = logits.shape
    block = 4096
    chunks = triton.cdiv(vocab, block)
    if top_k not in (0, 2, 4) or vocab < top_k or not rows or not vocab:
        raise ValueError('Invalid telemetry vocabulary or top-k width')
    moments = torch.empty((rows, chunks, 4), dtype=torch.float32, device=logits.device)
    # Dummy pointer storage in the compile-time TOP=0 branch.
    top_logits = torch.empty((rows, chunks, max(top_k, 1)), dtype=torch.float32, device=logits.device)
    top_ids = torch.empty(top_logits.shape, dtype=torch.int32, device=logits.device)
    values = torch.empty((rows, 3), dtype=torch.float32, device=logits.device)
    tokens = torch.empty((rows, max(top_k, 1)), dtype=torch.int32, device=logits.device)
    _partials[(rows, chunks)](logits, moments, top_logits, top_ids, *logits.stride(),
                              VOCAB=vocab, CHUNKS=chunks, BLOCK=block, TOP=top_k)
    _reduce[(rows,)](moments, top_logits, top_ids, values, tokens,
                    VOCAB=vocab, LOGVOCAB=math.log(vocab), CHUNKS=chunks, TOP=top_k,
                    BLOCK=triton.next_power_of_2(chunks), TOPBLOCK=triton.next_power_of_2(max(1, chunks * top_k)))
    return values, tokens[:, :top_k]
