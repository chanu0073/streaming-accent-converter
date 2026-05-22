import numpy as np

class OverlapAddCrossFader:
    """
    Implements a real-time Overlap-Add (OLA) process using a linear 
    cross-fader window to remove boundary artifacts between synthesized frames.
    """
    def __init__(self, block_size: int = 320, overlap_size: int = 64):
        self.block_size = block_size
        self.overlap_size = overlap_size
        
        # Maintain state memory of the trailing edge of the previous frame
        self.previous_overlap = np.zeros(self.overlap_size, dtype=np.float32)
        
        # Build linear cross-fade window coefficients
        self.fade_in = np.linspace(0.0, 1.0, self.overlap_size, dtype=np.float32)
        self.fade_out = np.linspace(1.0, 0.0, self.overlap_size, dtype=np.float32)

    def process_output(self, current_frame: np.ndarray) -> np.ndarray:
        """
        Applies window functions across overlapping frame boundaries 
        to return an artifact-free execution segment.
        """
        assert current_frame.shape[0] == self.block_size
        
        output_frame = current_frame.copy()
        
        # Cross-fade the leading edge of the current frame with the trailing edge of the last frame
        leading_edge = output_frame[:self.overlap_size]
        cross_faded_edge = (leading_edge * self.fade_in) + (self.previous_overlap * self.fade_out)
        output_frame[:self.overlap_size] = cross_faded_edge
        
        # Save the trailing edge of the current frame for the next execution frame
        self.previous_overlap = output_frame[-self.overlap_size:].copy()
        
        return output_frame