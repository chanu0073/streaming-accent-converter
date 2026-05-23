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
        self.f0_min = 50
        self.f0_max = 550

    def compute_f0(self, audio_chunk: np.ndarray) -> np.ndarray:
        """
        Takes a raw numpy frame, converts it to a GPU tensor, and 
        calculates pitch contours using absolute function bindings.
        """
        if audio_chunk is None or len(audio_chunk) == 0:
            return np.zeros(16, dtype=np.float32)

        try:
            # 1. Convert incoming PCM audio vectors to an isolated torch tensor
            audio_tensor = torch.from_numpy(audio_chunk.copy()).float().to(self.device)
            if audio_tensor.ndim == 1:
                audio_tensor = audio_tensor.unsqueeze(0)
            
            # 2. Skip silent windows to optimize computation
            rms = torch.sqrt(torch.mean(audio_tensor ** 2))
            if rms.item() < 0.001:
                return np.zeros(16, dtype=np.float32)
                
            # 3. Target the underlying core prediction function explicitly via its module dictionary
            with torch.no_grad():
                f0, pd = torchcrepe.predict(
                    audio_tensor,
                    self.sample_rate,
                    hop_length=160,          # Aligns with our 10ms frame stride rules
                    fmin=self.f0_min,
                    fmax=self.f0_max,
                    model='tiny',            # Lightweight model profile for your GTX 1650
                    device=self.device,
                    return_periodicity=True
                )
                
                f0 = torchcrepe.threshold(f0, pd, threshold=.25)
                f0_vector = f0.squeeze(0).cpu().numpy()
                
            return np.nan_to_num(f0_vector)
            
        except Exception as e:
            # Safe thread fallback strategy
            return np.zeros(16, dtype=np.float32)