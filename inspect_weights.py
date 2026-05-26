import torch

model_path = "data/models/target_accents/default_us.pth"

try:
    print("\n" + "="*60)
    print(f" LOADING CHECKPOINT BUNDLE: {model_path}")
    print("="*60)
    
    # 1. Load the file dictionary wrapper
    checkpoint = torch.load(model_path, map_location="cpu")
    
    # 2. Extract the inner layer dictionary safely
    if isinstance(checkpoint, dict) and "weight" in checkpoint:
        print("\n[Parsing Status] Bundle wrapper detected. Extracting target 'weight' sub-key...")
        state_dict = checkpoint["weight"]
    else:
        print("\n[Parsing Status] Raw weights layout detected (No outer key wrappers).")
        state_dict = checkpoint

    # 3. Read and print metadata settings for the pipeline
    # (If the keys don't exist, checkpoint.get will fall back to safe defaults)
    model_sample_rate = checkpoint.get("sr", 40000) if isinstance(checkpoint, dict) else "Unknown"
    f0_pitch_enabled = checkpoint.get("f0", 1) if isinstance(checkpoint, dict) else "Unknown"
    rvc_version = checkpoint.get("version", "v2") if isinstance(checkpoint, dict) else "Unknown"

    print("\n" + "-"*40)
    print("TARGET MODEL METADATA EXTRACTION RESULTS:")
    print("-"*40)
    print(f" -> Model Internal Sample Rate: {model_sample_rate} Hz")
    print(f" -> Pitch tracking required:    {f0_pitch_enabled == 1 or f0_pitch_enabled == True}")
    print(f" -> RVC Architecture Version:   {rvc_version}")
    print(f" -> Total Layer Tensor Keys:    {len(state_dict.keys()) if hasattr(state_dict, 'keys') else 'N/A'}")
    print("-"*40)

except FileNotFoundError:
    print(f"\n[File Error] Could not find your model file at: {model_path}")
    print("Double check that your directories match your data/ folder wrapper layout!")
except Exception as e:
    print(f"\n[Execution Error] Failed to read weight file matrix structure: {str(e)}")