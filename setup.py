from setuptools import setup, find_packages

setup(
    name="ditgan",
    version="0.1.0",
    description="Diffusion Transformer GAN for multi-modal flood inundation mapping",
    packages=find_packages(include=["src", "src.*"]),
    python_requires=">=3.9",
)
