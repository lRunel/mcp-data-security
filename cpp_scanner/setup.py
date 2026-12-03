from pathlib import Path
from pybind11.setup_helpers import Pybind11Extension, build_ext
from setuptools import setup

HERE = Path(__file__).resolve().parent

ext_modules = [
    Pybind11Extension(
        "cpp_scanner._cpp_scanner",
        [str(HERE / "scanner.cpp")],
        include_dirs=[str(HERE)],
        cxx_std=17,
        extra_compile_args=["-O3", "-Wall", "-Wextra"],
    ),
]

setup(
    name="struct-guard-cpp-scanner",
    version="0.1.0",
    description="C++17 Fast-Path JSON Scanner and Statistical Feature Extractor",
    packages=["cpp_scanner"],
    package_dir={"cpp_scanner": str(HERE)},
    ext_modules=ext_modules,
    cmdclass={"build_ext": build_ext},
    zip_safe=False,
)
