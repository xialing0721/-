from .base import GamePlugin
from .idle_wander import IdleWander
from .tag_game import TagGame

PLUGINS: list[type[GamePlugin]] = [TagGame, IdleWander]   # first match wins; IdleWander is the catch-all


def select_plugin(bb, instances: list[GamePlugin]) -> GamePlugin:
    for p in instances:
        if p.detect(bb):
            return p
    return instances[-1]
