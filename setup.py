from setuptools import find_packages, setup


setup(
    name="SDT",
    version="0.1.0",
    description="RNA base-pair class prediction with SDT-Core and SDT-RiNALMo.",
    packages=find_packages(where="src", include=["sdt", "sdt.*"]),
    package_dir={"": "src"},
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24,<2",
        "torch>=2.0",
    ],
    extras_require={
        "rinalmo": [
            "torch>=2.4",
            "multimolecule==0.0.8",
            "transformers==4.44.2",
            "tokenizers>=0.19,<0.20",
        ],
        "plots": ["matplotlib", "pandas", "seaborn"],
        "dev": ["pytest"],
    },
    entry_points={
        "console_scripts": [
            "sdt=sdt.cli:main",
            "sdt-convert-rnapdbee=sdt.converters.rnapdbee:main",
        ],
    },
)

