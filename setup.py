from setuptools import setup, find_packages

setup(
    name="kanade",
    version="2.0.0-dev5",
    packages=find_packages(),
    install_requires=[
        'anndata>=0.9.2',
        'torch>=1.11.0',
        'scikit-learn>=1.3.2',
        'numpy>=1.24.4',
        'scipy',
        'tqdm>=4.66.1'
    ]
)
