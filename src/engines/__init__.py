from src.core_interfaces import BaseAccentEngine
from src.engines.rvc_native import RVCAccentEngine

def load_pipeline_engine(engine_name: str) -> BaseAccentEngine:
    """
    Factory selector to swap processing backbones dynamically 
    without breaking core hardware audio pipeline hooks.
    """
    if engine_name == "single_speaker_rvc":
        return RVCAccentEngine()
    else:
        raise ValueError(f"Engine profile archetype '{engine_name}' not recognized.")