"""Memoize only the released CPU visibility plans, with exact metadata keys."""
from collections import OrderedDict
import inspect
import torch


def metadata(columns):
    # compress() in the unmodified implementation also stacks these columns.
    rows = torch.stack(columns, dim=1).detach().cpu().contiguous()
    key = (tuple(str(x.dtype) for x in columns), tuple(rows.shape),
           rows.view(torch.uint8).numpy().tobytes())
    return key, rows.unbind(1)


def install_cached(module, validate_hits=False):
    cls = module.ICLAttentionBackend
    stores = {}
    signatures = {}
    for name, field in (("build_training_self_mask", "self_mask"), ("build_cross_mask", "cross_mask")):
        inherited = getattr(cls, name).__func__
        cache = OrderedDict()
        stores[field] = {"hits": 0, "misses": 0}

        def build(owner, *args, _field=field, _base=inherited, _cache=cache, **kwargs):
            # Match the original method signature for both positional and named callers.
            bound = signatures[_field].bind(owner, *args, **kwargs)
            bound.apply_defaults()
            values = bound.arguments
            if _field == "self_mask":
                names = ("seq_ids", "frame_ids", "noise_ids", "type_ids", "icl_ids")
                key, cpu = metadata([values[n] for n in names])
                key = (int(values["window_size"]), key)
                cpu_args = (*cpu, values["window_size"])
            else:
                qkey, qcpu = metadata([values["query_seq_ids"]])
                kkey, kcpu = metadata([values["encoder_seq_ids"]])
                key = (qkey, kkey)
                cpu_args = (*qcpu, *kcpu)
            def lookup():
                if key in _cache:
                    stores[_field]["hits"] += 1
                    _cache.move_to_end(key)
                    return _cache[key]
                plan = _base(owner, *cpu_args, device="cpu", compile_mask=values["compile_mask"])
                stores[_field]["misses"] += 1
                _cache[key] = plan
                if len(_cache) > 96:
                    _cache.popitem(last=False)
                return plan
            plan = lookup()
            if validate_hits and lookup() is not plan:
                raise AssertionError("Cache-hit path did not return the same plan")
            setattr(owner, _field, plan)
            return plan
        signatures[field] = inspect.signature(inherited)
        setattr(cls, name, classmethod(build))
    return stores
