import numpy as np

class AudioRingBuffer:
    """
    A fixed-size circular/rolling buffer optimized for low-latency, 
    real-time streaming audio context management.
    """
    def __init__(self, block_size: int = 320, context_blocks: int = 8):
        self.block_size = block_size
        self.context_blocks = context_blocks
        self.buffer_size = block_size * context_blocks
        
        # Pre-allocate contiguous memory for performance speed (prevents GC spikes)
        self.buffer = np.zeros(self.buffer_size, dtype=np.float32)

    def enqueue(self, incoming_frame: np.ndarray) -> None:
        """
        Slides the history window backward and appends the latest 20ms frame 
        to the tail end of the contiguous array.
        """
        assert incoming_frame.shape[0] == self.block_size, \
            f"Frame size mismatch. Expected {self.block_size}, got {incoming_frame.shape[0]}"
        
        # Efficient in-place rolling operation
        self.buffer = np.roll(self.buffer, -self.block_size)
        self.buffer[-self.block_size:] = incoming_frame

    def get_context(self) -> np.ndarray:
        """Retrieves the full historical window for model inference context."""
        return self.buffer.copy()

    def get_latest_frame(self) -> np.ndarray:
        """Retrieves only the most recently appended 20ms window."""
        return self.buffer[-self.block_size:].copy()