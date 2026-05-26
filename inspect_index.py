import os
import struct
import numpy as np

def diagnose_index_structure(index_path):
    print("=" * 70)
    print(f" DIAGNOSING LOCAL VECTOR DATABASE: {index_path}")
    print("=" * 70)
    
    if not os.path.exists(index_path):
        print(f"[Error] The index file was not found at: {index_path}")
        return

    file_size_bytes = os.path.getsize(index_path)
    print(f" -> Total File Size: {file_size_bytes} bytes ({file_size_bytes / (1024*1024):.2f} MB)")

    with open(index_path, "rb") as f:
        file_bytes = f.read()

    print("\n[Scanning Binary File Identifiers...]")
    # Search for standard vector database markers used by Faiss
    faiss_markers = [b"IxF2", b"Flat", b"IVF", b"added"]
    for marker in faiss_markers:
        pos = file_bytes.find(marker)
        if pos != -1:
            print(f" -> Found structural marker '{marker.decode('utf-8', errors='ignore')}' at byte position: {pos}")

    # Attempt dynamic layout reconstruction
    # Official RVC index layouts generally partition vector frames at the tail of the file stream
    print("\n[Evaluating Vector Space Alignment Metrics...]")
    for possible_dim in [768, 256]:
        element_size = 4 # Float32 takes 4 bytes
        row_stride_bytes = possible_dim * element_size
        
        # Test structural compatibility with different header offsets
        for test_offset in [0, 4, 8, 12, 16, 32, 42, 50]:
            remaining_bytes = file_size_bytes - test_offset
            if remaining_bytes % row_stride_bytes == 0 and remaining_bytes > 0:
                calculated_rows = remaining_bytes // row_stride_bytes
                print(f"🌟 MATCH FOUND: Offset Header = {test_offset} bytes | Feature Dimension = {possible_dim} | Total Database Frames = {calculated_rows}")
                
                # Verify trailing data array sanity
                try:
                    sample_array = np.frombuffer(file_bytes[test_offset:], dtype=np.float32)
                    print(f"    -> Data Extraction Verification: Successfully loaded {len(sample_array)} floating point tensors.")
                    return test_offset, possible_dim
                except Exception as e:
                    print(f"    -> Buffer allocation parse check failed: {str(e)}")

    print("\n[Warning] Could not find an even row multiple alignment using standard configurations.")
    print("Let's look at the raw bytes format directly:")
    print(f" -> First 64 bytes hex array trail: {file_bytes[:64].hex()}")
    return None, None

if __name__ == "__main__":
    target_index = "data/models/target_accents/default_us.index"
    diagnose_index_structure(target_index)