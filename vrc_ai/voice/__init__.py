"""Voice: hear other players (STT) and talk back (TTS) through virtual audio cables.

    VRChat audio out -> [CABLE-B] -> MicStream -> EnergyVAD -> STT -> bb.heard
    Chat reply       -> TTS -> Speaker -> [CABLE-A Input] -> VRChat microphone
"""
from .vad import EnergyVAD

__all__ = ["EnergyVAD"]
