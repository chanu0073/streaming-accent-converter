import sounddevice as sd

print("=" * 75)
print("             DISCOVERING ACTIVE SYSTEM AUDIO HARDWARE PATHS             ")
print("=" * 75)

devices = sd.query_devices()
default_input = sd.query_devices(kind='input')
default_output = sd.query_devices(kind='output')

print(f">>> System Default Input Index:  [{devices.index(default_input)}]")
print(f">>> System Default Output Index: [{devices.index(default_output)}]\n")
print("-" * 75)

for idx, dev in enumerate(devices):
    max_in = dev['max_input_channels']
    max_out = dev['max_output_channels']
    
    # Highlight capture capable hardware units
    if max_in > 0 or max_out > 0:
        type_flag = ""
        if max_in > 0 and max_out > 0: type_flag = "DUPLEX"
        elif max_in > 0: type_flag = "INPUT (MIC)"
        else: type_flag = "OUTPUT (SPEAKER)"
        
        print(f"Index [{idx}]: {dev['name']}")
        print(f"          -> Type: {type_flag} | Sample Rate: {int(dev['default_samplerate'])}Hz")
        print(f"          -> Max In Channels: {max_in} | Max Out Channels: {max_out}")
        print("-" * 75)