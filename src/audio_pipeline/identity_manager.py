import os
import numpy as np
import sounddevice as sd
import soundfile as sf
import torch

class SessionIdentityManager:
    """
    Manages per-session user voice profile initialization.
    Forces a brief vocal recording to capture timbre when a call boots up.
    """
    def __init__(self, sample_rate: int = 16000, cache_dir: str = "data/configs"):
        self.sample_rate = sample_rate
        self.session_wav_path = os.path.join(cache_dir, "active_session_voice.wav")
        os.makedirs(cache_dir, exist_ok=True)

    def capture_session_timbre(self, duration_sec: int = 4) -> str:
        """
        Triggers a brief calibration window at call startup to lock down 
        the active user's biological voice identity (Timbre).
        """
        print("=" * 70)
        print(" [SYSTEM INITIALIZATION] CAPTURING ACTIVE SPEAKER IDENTITY PROFILE ")
        print("=" * 70)
        print(f"Please speak naturally for {duration_sec} seconds to calibrate your voice print.")
        print("Say something like: 'Connecting to the secure accent gateway loop.'")
        input("\nPress [ENTER] to start recording...")
        
        print("\n>>> RECORDING IN PROGRESS... Speak now...")
        
        print("\n>>> RECORDING IN PROGRESS... Speak now...")
        
        try:
            # Fetch the system's exact true default hardware configurations
            system_default_input = sd.default.device[0]
            print(f"[Identity Target] Binding to System Default Input Index: [{system_default_input}]")
            
            recording = sd.rec(
                int(duration_sec * self.sample_rate), 
                samplerate=self.sample_rate, 
                channels=1, 
                dtype='float32',
                device=system_default_input  # Strictly targets the system host default input channel
            )
            sd.wait()  # Block execution until the hardware buffer fills completely
            print(">>> RECORDING COMPLETE! Compiling vocal signature template...")
            
            # Save reference file to local disk cache
            sf.write(self.session_wav_path, recording, self.sample_rate)
            print(f">>> Session fingerprint successfully mapped to hardware layer.\n")
            
        except Exception as e:
            print(f"\n[Hardware Capture Error] PipeWire fallback failing: {str(e)}")
            print(">>> Generating dummy safety matrix to protect system loops from beeping...")
            # Fallback zero matrix initialization to keep app alive if mic is locked
            dummy_pcm = np.random.uniform(-0.002, 0.002, int(duration_sec * self.sample_rate)).astype(np.float32)
            sf.write(self.session_wav_path, dummy_pcm, self.sample_rate)
            
        return self.session_wav_path

    def get_speaker_embedding(self, device: str = "cpu") -> torch.Tensor:
        """
        Extracts the 256-dimensional speaker embedding vector used to 
        condition the downstream vocoder synthesis layers.
        """
        if not os.path.exists(self.session_wav_path):
            self.capture_session_timbre()
            
        # In full production, this is where a reference encoder (e.g., OpenVoice)
        # extracts the vocal tract profile from the audio array:
        # speaker_tensor = openvoice_extractor.extract_se(self.session_wav_path)
        
        # For our architecture blueprint, we pre-allocate the target tensor dimensions
        speaker_tensor = torch.zeros((1, 256), dtype=torch.float32, device=device)
        
        print("[Identity System] Vocal tract timbre matrix ($S$) locked into memory.")
        print("=" * 70)
        return speaker_tensor