import numpy as np
import soundfile as sf
import os
import torch
from src.engines.rvc_native import RVCAccentEngine
# CORRECTED IMPORT PATH REFERENCE:
from src.models.target_vocoder import TargetAccentVocoder

class LiveAudioStreamManager:
    def __init__(self, block_size: int = 4096, sample_rate: int = 44100):
        self.block_size = block_size
        self.sample_rate = sample_rate
        self.engine = RVCAccentEngine()
        self.vocoder = TargetAccentVocoder()

    def start_live_conversion(self) -> None:
        print("\n" + "="*70)
        print("     ENGAGING UNIFIED NON-AUTOREGRESIVE GLOBAL VECTOR PIPELINE    ")
        print("="*70)
        
        # Initialize processing layers
        self.engine.initialize_models()
        self.vocoder.load_weights(self.engine.model_path)
        
        input_path = "data/configs/input_speech.wav"
        output_path = "data/configs/output_us_accent.wav"
        
        if os.path.exists(output_path):
            try: os.remove(output_path)
            except Exception: pass

        try:
            with sf.SoundFile(input_path) as infile:
                native_sr = infile.samplerate
                print(f"\n>>> Reading pre-recorded file context: '{input_path}' ({native_sr} Hz)")
                
                # 1. Read entire input file directly into a single unified matrix array
                full_signal = infile.read(dtype='float32')
                if len(full_signal.shape) > 1:
                    full_signal = full_signal[:, 0] # Downmix stereo channels to clean mono
                    
                total_samples = len(full_signal)
                
                # 2. Resample the entire continuous track down to the 16,000 Hz processing scale
                num_16k = int(total_samples * 16000 / native_sr)
                signal_16k = np.interp(
                    np.linspace(0, total_samples - 1, num_16k), 
                    np.arange(total_samples), 
                    full_signal
                ).astype(np.float32)
                
                print(">>> Extracting global linguistic features through Content Predictor...")
                # 3. Extract speaker-neutral phonetic profiles across the complete tracking timeline
                processed_16k = self.engine.transform_frame(signal_16k)
                
                # 4. Format parameters into structured PyTorch tensors for the vocoder
                content_tensor = torch.from_numpy(processed_16k).float()
                if content_tensor.ndim == 1:
                    content_tensor = content_tensor.unsqueeze(-1)
                if content_tensor.ndim == 2:
                    content_tensor = content_tensor.unsqueeze(0)
                    
                dummy_pitch = torch.zeros((1, 16))
                dummy_timbre = torch.zeros((1, 256))
                
                print(">>> Synthesizing target accent properties across global formant tracks...")
                # 5. Route the continuous signal through TargetVocoder for comprehensive vowel warping
                morphed_16k = self.vocoder(content_tensor, dummy_pitch, dummy_timbre, signal_16k)
                
                # 6. Resample the final output signal back up to the 40,000 Hz target clock rate
                target_40k_length = int(len(morphed_16k) * 40000 / 16000)
                final_40k_signal = np.interp(
                    np.linspace(0, len(morphed_16k) - 1, target_40k_length), 
                    np.arange(len(morphed_16k)), 
                    morphed_16k
                )
                
                # Absolute peak amplitude normalization to preserve output clarity and gain
                max_amplitude = np.max(np.abs(final_40k_signal))
                if max_amplitude > 1e-4:
                    final_40k_signal = final_40k_signal / max_amplitude
                    
                # Save out the unified, morphed wave data asset
                sf.write(output_path, final_40k_signal, 40000)
                print(f"\n[Success] Global mapping complete! Native output saved to: {output_path}")
                
        except Exception as e:
            print(f"\n[Critical Error] Global pipeline failure: {str(e)}")