import sys
import os

# Guarantee relative workspace lookups resolve properly
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from src.audio_pipeline.stream_manager import LiveAudioStreamManager

if __name__ == "__main__":

    streamer = LiveAudioStreamManager(block_size=8192, sample_rate=44100)
    
    # Fire up the live conversion workflow
    streamer.start_live_conversion()