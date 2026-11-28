"""Lighting presets (``Episode.lighting_preset``): light colors and the headlight, in code.

``default`` reproduces the values of the base scenes (MuJoCo light defaults, scene headlight), so
the nominal appearance is unchanged. Colors are linear RGB in [0, 1].
"""

from __future__ import annotations

from typing import Final, Literal

from pydantic import BaseModel, ConfigDict

__all__ = ["LIGHTING_PRESETS", "LightingPreset", "LightingPresetName"]

type LightingPresetName = Literal["default", "dim", "bright", "warm", "cool"]
type Rgb = tuple[float, float, float]


class LightingPreset(BaseModel):
    """Values applied to every scene light named in the robot descriptor and to the headlight."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    light_diffuse: Rgb
    light_specular: Rgb
    headlight_diffuse: Rgb
    headlight_ambient: Rgb
    headlight_specular: Rgb = (0.0, 0.0, 0.0)


LIGHTING_PRESETS: Final[dict[str, LightingPreset]] = {
    "default": LightingPreset(
        light_diffuse=(0.7, 0.7, 0.7),
        light_specular=(0.3, 0.3, 0.3),
        headlight_diffuse=(0.6, 0.6, 0.6),
        headlight_ambient=(0.3, 0.3, 0.3),
    ),
    "dim": LightingPreset(
        light_diffuse=(0.25, 0.25, 0.25),
        light_specular=(0.1, 0.1, 0.1),
        headlight_diffuse=(0.15, 0.15, 0.15),
        headlight_ambient=(0.08, 0.08, 0.08),
    ),
    "bright": LightingPreset(
        light_diffuse=(1.0, 1.0, 1.0),
        light_specular=(0.5, 0.5, 0.5),
        headlight_diffuse=(0.9, 0.9, 0.9),
        headlight_ambient=(0.5, 0.5, 0.5),
    ),
    "warm": LightingPreset(
        light_diffuse=(0.9, 0.7, 0.45),
        light_specular=(0.4, 0.3, 0.2),
        headlight_diffuse=(0.75, 0.58, 0.4),
        headlight_ambient=(0.38, 0.28, 0.18),
    ),
    "cool": LightingPreset(
        light_diffuse=(0.55, 0.72, 1.0),
        light_specular=(0.2, 0.3, 0.45),
        headlight_diffuse=(0.45, 0.58, 0.8),
        headlight_ambient=(0.18, 0.25, 0.38),
    ),
}
