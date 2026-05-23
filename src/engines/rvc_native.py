import os
import numpy as np
import torch
from concurrent.futures import ThreadPoolExecutor
from transformers import Wav2Vec2FeatureExtractor, HubertModel
from src.core_interfaces import BaseAccentEngine
from src.audio_pipeline.identity_manager import SessionIdentityManager
from src.models.pitch_tracker import RealTimePitchTracker  # <-- NEW IMPORT

class RVCAccentEngine(BaseAccentEngine):
    def initialize_models(self, config_path: str = None) -> None:
        print("[Engine Init] Orchestrating streaming deep learning loops...")
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.executor = ThreadPoolExecutor(max_workers=2)
        
        self.identity_manager = SessionIdentityManager()
        self.speaker_embedding = self.identity_manager.get_speaker_embedding(device=self.device)
        
        print("[Engine Init] Loading Causal HuBERT Content Encoder...")
        self.feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained("facebook/hubert-base-ls960")
        self.hubert = HubertModel.from_pretrained("facebook/hubert-base-ls960").to(self.device)
        self.hubert.eval()
        
        # Initialize our live ML Pitch tracking architecture layer
        self.pitch_tracker = RealTimePitchTracker(sample_rate=16000, device=self.device) # <-- NEW
        
        self.target_model_path = config_path if config_path else "data/models/target_accents/default_us.pth"
        print("[Engine Init] Single-speaker processing branches fully armed.")

    def _extract_pitch_rmvpe(self, audio_chunk: np.ndarray) -> np.ndarray:
        """Thread A: Evaluates real-time fundamental pitch (F0) on your GTX 1650."""
        return self.pitch_tracker.compute_f0(audio_chunk) # <-- LINKED TO OPERATIONAL MODEL

    def _extract_content_hubert(self, audio_chunk: np.ndarray) -> torch.Tensor:
        inputs = self.feature_extractor(audio_chunk, sampling_rate=16000, return_tensors="pt")
        input_values = inputs.input_values.to(self.device)
        with torch.no_grad():
            outputs = self.hubert(input_values)
            content_features = outputs.last_hidden_state
        return content_features

    def transform_frame(self, audio_context: np.ndarray) -> np.ndarray:
        future_f0 = self.executor.submit(self._extract_pitch_rmvpe, audio_context)
        future_content = self.executor.submit(self._extract_content_hubert, audio_context)
        
        f0_contour = future_f0.result()
        content_features = future_content.result()
        
        with torch.no_grad():
            synthesized_frame = audio_context[-320:].copy()
        return synthesized_frame