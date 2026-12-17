"""Training-time real-time chunking (RTC) for pi0.5.

Each training sample draws an inference delay d in [0, max_delay]. The first d actions of
the chunk are the already-committed actions at deployment: they enter the action expert
clean (flow time 0) and are excluded from the loss. Every other action token keeps the
sampled flow time. pi0.5 feeds flow time through adaRMSNorm, so the norm is swapped for
one that also takes a per-token condition. Parameter names are unchanged, so pi05_base
and existing checkpoints load as before, and sample_actions with a scalar time is exact.
"""

import jax
import jax.numpy as jnp


def install_training_time_rtc(max_delay):
    import flax.linen as nn
    from openpi.models import gemma, pi0
    from openpi.models import model as _model
    from openpi.shared import array_typing as at

    max_delay = int(max_delay)
    if getattr(pi0.Pi0.compute_loss, "_xsteer_rtc", None) == max_delay:
        return

    class RMSNorm(nn.Module):
        @nn.compact
        def __call__(self, x, cond):
            dtype = x.dtype
            var = jnp.mean(jnp.square(x.astype(jnp.float32)), axis=-1, keepdims=True)
            normed = jnp.asarray(x * jnp.reciprocal(jnp.sqrt(var + 1e-06)))
            if cond is None:
                scale = self.param("scale", nn.initializers.zeros_init(), (x.shape[-1]))
                return (normed * (1 + scale)).astype(dtype), None
            modulation = nn.Dense(x.shape[-1] * 3, kernel_init=nn.initializers.zeros, dtype=dtype)(
                cond
            )
            if modulation.ndim == 2:
                modulation = modulation[:, None, :]
            scale, shift, gate = jnp.split(modulation, 3, axis=-1)
            return (normed * (1 + scale) + shift).astype(dtype), gate

    gemma.RMSNorm = RMSNorm

    def token_time_cond(self, token_time):
        b, h = token_time.shape
        emb = pi0.posemb_sincos(
            token_time.reshape(-1),
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
        ).reshape(b, h, -1)
        emb = jax.nn.swish(self.time_mlp_in(emb))
        return jax.nn.swish(self.time_mlp_out(emb))

    def compute_loss(self, rng, observation, actions, *, train=False):
        if not self.pi05:
            raise ValueError("Training-time RTC is implemented for pi0.5 only")
        if not 0 < max_delay < self.action_horizon:
            raise ValueError("rtc_max_delay must be in [1, action_horizon)")
        # Same draws as upstream for noise and time, so delay 0 reproduces the upstream loss.
        preprocess_rng, noise_rng, time_rng = jax.random.split(rng, 3)
        delay_rng = jax.random.fold_in(rng, 0x5254)
        observation = _model.preprocess_observation(preprocess_rng, observation, train=train)
        b, h = actions.shape[:2]
        noise = jax.random.normal(noise_rng, actions.shape)
        time = jax.random.beta(time_rng, 1.5, 1, (b,)) * 0.999 + 0.001
        delay = jax.random.randint(delay_rng, (b,), 0, max_delay + 1)
        committed = jnp.arange(h)[None, :] < delay[:, None]
        token_time = jnp.where(committed, 0.0, time[:, None])
        x_t = token_time[..., None] * noise + (1 - token_time[..., None]) * actions
        u_t = noise - actions
        with at.disable_typechecking():
            prefix_tokens, prefix_mask, prefix_ar_mask = self.embed_prefix(observation)
            suffix_tokens, suffix_mask, suffix_ar_mask, _ = self.embed_suffix(
                observation, x_t, time
            )
            adarms_cond = token_time_cond(self, token_time)
            input_mask = jnp.concatenate([prefix_mask, suffix_mask], axis=1)
            ar_mask = jnp.concatenate([prefix_ar_mask, suffix_ar_mask], axis=0)
            attn_mask = pi0.make_attn_mask(input_mask, ar_mask)
            positions = jnp.cumsum(input_mask, axis=1) - 1
            (_, suffix_out), _ = self.PaliGemma.llm(
                [prefix_tokens, suffix_tokens],
                mask=attn_mask,
                positions=positions,
                adarms_cond=[None, adarms_cond],
            )
        v_t = self.action_out_proj(suffix_out[:, -self.action_horizon :])
        loss = jnp.mean(jnp.square(v_t - u_t), axis=-1)
        free = (~committed).astype(loss.dtype)
        # Rescale so the chunk mean upstream equals the mean over predicted actions only.
        return loss * free * (h / jnp.sum(free, axis=-1, keepdims=True))

    compute_loss._xsteer_rtc = max_delay
    pi0.Pi0.compute_loss = compute_loss
