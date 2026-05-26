import numpy as np  # <-- THIS WAS MISSING!

class OverlapAddCrossFader:
    """
    Dynamically blends audio blocks together to suppress edge clicking 
    artifacts across real-time hardware stream boundaries.
    """
    def __init__(self, block_size: int = 2048, overlap_size: int = 256):
        self.block_size = block_size
        self.overlap_size = overlap_size
        
        # Create a linear crossfade window matrix
        self.fade_in = np.linspace(0.0, 1.0, self.overlap_size, dtype=np.float32)
        self.fade_out = np.linspace(1.0, 0.0, self.overlap_size, dtype=np.float32)
        
        # Buffer to carry trailing audio into the next frame cycle
        self.overlap_buffer = np.zeros(self.overlap_size, dtype=np.float32)

    def process_output(self, current_frame: np.ndarray) -> np.ndarray:
        """
        Processes and windows incoming frames, dynamically adjusting to match 
        the stream manager sizes without crashing.
        """
        # Ensure data is clean, flat 1D numpy array
        if hasattr(current_frame, "cpu"):
            current_frame = current_frame.detach().cpu().numpy()
        current_frame = np.squeeze(np.asarray(current_frame, dtype=np.float32))

        # Dynamically adapt block size tracking to match the incoming frame shape
        in_size = current_frame.shape[0]
        if in_size != self.block_size:
            self.block_size = in_size
            self.overlap_size = min(256, in_size // 8)
            self.fade_in = np.linspace(0.0, 1.0, self.overlap_size, dtype=np.float32)
            self.fade_out = np.linspace(1.0, 0.0, self.overlap_size, dtype=np.float32)
            if self.overlap_buffer.shape[0] != self.overlap_size:
                self.overlap_buffer = np.zeros(self.overlap_size, dtype=np.float32)

        # Output payload construction sequence
        output_block = current_frame.copy()
        
        # Apply the overlap add lookback merge calculation
        output_block[:self.overlap_size] = (
            output_block[:self.overlap_size] * self.fade_in 
            + self.overlap_buffer * self.fade_out
        )
        
        # Save trailing samples into the structural history slot
        self.overlap_buffer = current_frame[-self.overlap_size:].copy()
        
        return output_block