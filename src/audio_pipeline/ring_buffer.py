import numpy as np

class AudioRingBuffer:
    """
    Maintains a lock-free rolling history window of raw float32 audio vectors,
    accepting small real-time blocks while outputting larger lookback windows.
    """
    def __init__(self, total_capacity: int = 2560, input_block_size: int = 320):
        self.total_capacity = total_capacity
        self.input_block_size = input_block_size
        
        # Initialize an isolated, zero-padded numpy stream memory array
        self.buffer = np.zeros(self.total_capacity, dtype=np.float32)

    def enqueue(self, incoming_frame: np.ndarray) -> None:
        """Slides the new micro-frame into memory, pushing the oldest samples out."""
        # Fix the assertion check to track the true hardware block stream size (320)
        assert incoming_frame.shape[0] == self.input_block_size, \
            f"Frame size mismatch. Expected {self.input_block_size}, got {incoming_frame.shape[0]}"
            
        # Left-shift the memory window by 320 slots to drop historical audio
        self.buffer = np.roll(self.buffer, -self.input_block_size)
        
        # Overwrite the newly cleared trailing slot with your active mic vector
        self.buffer[-self.input_block_size:] = incoming_frame

    def get_history(self) -> np.ndarray:
        """Returns the full 2560-sample lookback matrix context array for the ML engine."""
        return self.buffer.copy()