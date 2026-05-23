import torch
import numpy as np
import torchcrepe

class RealTimePitchTracker:
    """
    Isolates the user's fundamental frequency (F0) contour in real time,
    preserving conversational inflections and emotional pacing.
    """
    def __init__(self, sample_rate: int = 16000, device: str = "cpu"):
        self.sample_rate = sample_rate
        self.device = device
        # Bounds for human vocal pitch tracking (Hz)
        self.f0_min = 50
        self.f0_max = 550

    def compute_f0(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Takes a raw numpy frame, converts it to a GPU tensor, and 
        calculates the exact microsecond pitch contours.
        """
        # 1. Convert incoming PCM audio to a clean normalized PyTorch tensor
        audio_tensor = torch.from_numpy(audio_chunk).float().unsqueeze(0).to(self.device)
        
        # 2. Avoid processing dead silence (spikes computation unnecessarily)
        rms = torch.sqrt(torch.mean(audio_tensor ** 2))
        if rms < 0.005:
            return np.zeros(audio_chunk.shape[0] // 2, dtype=np.float32)
            
        # 3. Calculate pitch contour via sub-frame windowing
        with torch.no_grad():
            # torchcrepe handles high-accuracy micro-segment pitch evaluations
            f0, pd = torchcrepe.predict(
                audio_tensor,
                self.sample_rate,
                hop_length=160, # Aligns with our 10ms frame stride rules
                fmin=self.f0_min,
                fmax=self.f0_max,
                model='tiny', # Optimized compact version to protect GTX 1650 VRAM
                device=self.device,
                return_periodicity=True
            )
            
            # 4. Clean out unvoiced/noise frames where confidence is low
            f0 = torchcrepe.threshold(f0, pd, threshold=.25)
            
            # Convert back to clean numpy vectors for downstream vocoder mapping
            f0_vector = f0.squeeze(0).cpu().numpy()
            
        # Replace NaN values with safe baseline zeros
        return np.nan_to_num(f0_vector)