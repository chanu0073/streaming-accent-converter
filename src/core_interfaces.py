from abc import ABC, abstractmethod
import numpy as np

class BaseAccentEngine(ABC):
    @abstractmethod
    def initialize_models(self, config_path: str = None) -> None:
        pass

    @abstractmethod
    def transform_frame(self, audio_context: np.ndarray) -> np.ndarray:
        pass