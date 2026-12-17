"""Additional image tokens with exactly the same fixed canvas in train and serve."""

from dataclasses import dataclass

CANVAS_KEY = "canvas_0_rgb"


def install_canvas_model():
    from openpi.models import model
    from openpi.models.pi0_config import Pi0Config

    original = model.preprocess_observation
    if not getattr(original, "_xsteer_canvas", False):

        def preprocess(rng, observation, *, train=False, **kwargs):
            result = original(rng, observation, train=train, **kwargs)
            if CANVAS_KEY in observation.images:
                canvas = observation.images[CANVAS_KEY]
                if canvas.shape[-3:] != (224, 224, 3):
                    raise ValueError("Invalid canvas dimensions")
                result = result.replace(
                    images={**result.images, CANVAS_KEY: canvas},
                    image_masks={
                        **result.image_masks,
                        CANVAS_KEY: observation.image_masks[CANVAS_KEY],
                    },
                )
            return result

        preprocess._xsteer_canvas = True
        model.preprocess_observation = preprocess

    @dataclass(frozen=True)
    class CanvasPi05Config(Pi0Config):
        def inputs_spec(self, *, batch_size=1):
            obs, actions = super().inputs_spec(batch_size=batch_size)
            from openpi.shared import array_typing as at

            with at.disable_typechecking():
                return obs.replace(
                    images={**obs.images, CANVAS_KEY: obs.images["base_0_rgb"]},
                    image_masks={**obs.image_masks, CANVAS_KEY: obs.image_masks["base_0_rgb"]},
                ), actions

    return CanvasPi05Config
