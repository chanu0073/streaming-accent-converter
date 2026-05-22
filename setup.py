from setuptools import setup, find_packages

setup(
    name="streaming-accent-converter",
    version="0.1.0",
    author="Your Name",
    description="A production-grade, real-time Conformer-GAN Accent Converter",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        # Core dependencies are mirrored from requirements.txt
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        "torch>=2.1.0",
        "torchaudio>=2.1.0",
        "transformers>=4.30.0",
        "sounddevice>=0.4.6",
        "librosa>=0.10.0",
        "soundfile>=0.12.1",
        "onnx>=1.14.0",
        "onnxruntime>=1.15.0",
        "pyyaml>=6.0",
        "tqdm>=4.65.0",
    ],
)