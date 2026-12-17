"""Prefix attention mask and grid ids of the LingBot-VA executor (no GPU, no LingBot-VA)."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("einops")
pytest.importorskip("torch.nn.attention.flex_attention")

from xsteer_learn.methods.planexec.lingbot_va.model_patch import (  # noqa: E402
    PREFIX_NOISE_ID,
    prefix_grid_id,
    prefix_mask_mod,
    token_ids,
)

PATCH = (1, 2, 2)


def dense(latent_f=3, prefix_n=2, window=64, pad=5, chunk=1):
    shapes = ((1, 48, latent_f, 4, 4), (1, 30, latent_f, 16, 1), (1, 48, prefix_n, 4, 4))
    seq, frame, noise = token_ids(*shapes, pad, chunk, PATCH)
    mod = prefix_mask_mod(seq, frame, noise, window)
    n = len(seq)
    q = torch.arange(n)[:, None].expand(n, n)
    kv = torch.arange(n)[None, :].expand(n, n)
    zero = torch.zeros((), dtype=torch.long)
    return mod(zero, zero, q, kv), seq, frame, noise


def upstream_dense(latent_f=3, window=64, pad=5, chunk=1):
    """The same sequence without prefix tokens: must equal the upstream mask."""
    m, seq, frame, noise = dense(latent_f, 0, window, pad, chunk)
    return m


def test_every_token_sees_the_prefix_and_prefix_sees_only_itself():
    m, seq, frame, noise = dense(window=0)  # window 0: upstream rules see only own block
    pre = noise == PREFIX_NOISE_ID
    real = seq >= 0
    assert pre.sum() == 2 * 2 * 2  # 2 images of 2x2 patches
    assert m[real][:, pre].all()  # all real tokens -> prefix, even outside the window
    assert not m[pre][:, real & ~pre].any()  # prefix -> nothing but prefix
    assert not m[~real].any() and not m[:, ~real].any()  # padding isolated


def test_without_prefix_tokens_mask_is_unchanged():
    with_prefix, seq, frame, noise = dense()
    keep = noise != PREFIX_NOISE_ID
    assert torch.equal(with_prefix[keep][:, keep], upstream_dense())


def test_noisy_video_does_not_see_its_own_clean_frame():
    m, seq, frame, noise = dense(chunk=1)
    noisy0 = ((noise == 0) & (frame == 0)).nonzero()[0, 0]
    clean0 = ((noise == 1) & (frame == 0)).nonzero()[0, 0]
    assert not m[noisy0, clean0]


def test_prefix_grid_ids_precede_video_and_align_with_head_rows():
    g = prefix_grid_id(2, 16, 20, h_offset=4)
    assert g.shape == (4, 2 * 8 * 10)
    assert set(g[0].tolist()) == {-2.0, -1.0}
    assert g[1].min() == 4 and g[1].max() == 11
    assert g[3].abs().sum() == 0
