"""Fills a typed dictionary configuration with its defaults."""

from collections.abc import Mapping
from typing import TypeVar, cast

Config = TypeVar("Config", bound=Mapping)


def fill_config(config: Config | None, defaults: Config) -> Config:
    """Returns a copy of ``defaults`` updated with ``config``; raises ``TypeError`` on an unknown key."""
    given = {} if config is None else config
    unknown = set(given) - set(defaults)
    if unknown:
        raise TypeError(f"Unknown config key(s) {sorted(unknown)}; expected some of {sorted(defaults)}")
    return cast(Config, {**defaults, **given})
