from src.core_interfaces import BaseAccentEngine

def load_pipeline_engine(engine_name: str) -> BaseAccentEngine:
    """
    Factory selector that lazily imports processing engines 
    to prevent thread initialization and circular import errors.
    """
    if engine_name == "single_speaker_rvc":
        # Moving the import INSIDE the function fixes the initialization blockage
        from src.engines.rvc_native import RVCAccentEngine
        return RVCAccentEngine()
    else:
        raise ValueError(f"Engine profile archetype '{engine_name}' not recognized.")