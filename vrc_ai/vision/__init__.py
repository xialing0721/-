"""Screen-based perception: VRChat has no world-state API, so the AI reads the screen.

Pipeline:  ScreenCapture -> OcrBackend -> nameplates_to_entities -> EntityTracker -> Blackboard
"""
from .nameplates import NameplateConfig, TextBox, nameplates_to_entities
from .tracker import EntityTracker

__all__ = ["NameplateConfig", "TextBox", "nameplates_to_entities", "EntityTracker"]
