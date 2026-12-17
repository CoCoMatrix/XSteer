"""Patch only the per-node disposable copy of the released trainer."""
import hashlib
import sys
from pathlib import Path

p = Path(sys.argv[1])
before = p.read_text()
old = "total_norm = torch.nn.utils.clip_grad_norm_("
new = "from sharded_clip import clip_global_grad_norm_\n            total_norm = clip_global_grad_norm_("
assert before.count(old) == 1
after = before.replace(old, new)
# Keep reduced shards across accumulation microsteps to avoid retaining full gradients.
assert after.count('set_requires_gradient_sync(False)')==1
after=after.replace('set_requires_gradient_sync(False)','set_requires_gradient_sync(True)')
compile(after, str(p), "exec")
p.write_text(after)
print("TRAINER_PATCH_SHA256", hashlib.sha256(after.encode()).hexdigest(), flush=True)
