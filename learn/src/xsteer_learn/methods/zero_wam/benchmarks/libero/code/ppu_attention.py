"""Use the released training mask predicates with eager, unmasked PyTorch SDPA.

Tokens in a contiguous run of identical metadata have identical visibility. Evaluate
the release predicate once per run pair on CPU, then apply SDPA over all visible
keys in one softmax. Padding queries with no valid key have zero output.
"""
from itertools import accumulate

import torch
import torch.nn.functional as F


def compress(columns):
    rows = torch.stack(columns, dim=1).detach().cpu()
    unique, counts = torch.unique_consecutive(rows, dim=0, return_counts=True)
    bounds = [0, *accumulate(counts.tolist())]
    return unique.unbind(dim=1), list(zip(bounds, bounds[1:]))


def make_plan(predicate, queries, keys):
    q = torch.arange(len(queries))[:, None]
    k = torch.arange(len(keys))[None, :]
    visible = predicate(0, 0, q, k).tolist()
    plan = []
    for (start, end), row in zip(queries, visible):
        spans = []
        for keep, (left, right) in zip(row, keys):
            if keep:
                if spans and spans[-1][1] == left:
                    spans[-1] = (spans[-1][0], right)
                else:
                    spans.append((left, right))
        if plan and spans == plan[-1][2]:
            plan[-1] = (plan[-1][0], end, spans)
        else:
            plan.append((start, end, spans))
    return plan


def select(tensor, spans):
    if len(spans) == 1:
        start, end = spans[0]
        return tensor[:, :, start:end]
    return torch.cat([tensor[:, :, start:end] for start, end in spans], dim=2)


def attend(query, key, value, *, block_mask, cross_attention):
    dtype = value.dtype if value.dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    q, k, v = (x.transpose(1, 2).to(dtype) for x in (query, key, value))
    outputs = []
    for start, end, visible in block_mask:
        if not visible:
            outputs.append(q[:, :, start:end] * 0)
            continue
        keys, values = select(k, visible), select(v, visible)
        for offset in range(start, end, 256):
            sub = q[:, :, offset:min(offset + 256, end)]
            outputs.append(F.scaled_dot_product_attention(sub, keys, values, dropout_p=0.0))
    return torch.cat(outputs, dim=2).transpose(1, 2)


def install(module):
    backend = module.ICLAttentionBackend
    original_self = backend.build_training_self_mask.__func__
    original_cross = backend.build_cross_mask.__func__

    def get_predicate(predicate, *args, **kwargs):
        return predicate

    module._compiled_create_block_mask = get_predicate
    # The released *training* methods default to compile_mask=True. Force this
    # selector here to obtain their original predicate without any compilation.
    def build_self(cls, seq_ids, frame_ids, noise_ids, type_ids, icl_ids, window_size, device, compile_mask=True):
        columns, bounds = compress([seq_ids, frame_ids, noise_ids, type_ids, icl_ids])
        predicate = original_self(cls, *columns, window_size, 'cpu', True)
        cls.self_mask = make_plan(predicate, bounds, bounds)
        return cls.self_mask

    def build_cross(cls, query_seq_ids, encoder_seq_ids, device, compile_mask=True):
        (q,), queries = compress([query_seq_ids])
        (k,), keys = compress([encoder_seq_ids])
        predicate = original_cross(cls, q, k, 'cpu', True)
        cls.cross_mask = make_plan(predicate, queries, keys)
        return cls.cross_mask

    backend.build_training_self_mask = classmethod(build_self)
    backend.build_cross_mask = classmethod(build_cross)
    backend.apply = staticmethod(attend)
