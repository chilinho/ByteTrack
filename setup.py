#!/usr/bin/env python
# Copyright (c) Megvii, Inc. and its affiliates. All Rights Reserved

import glob
import re
import warnings
from os import path

import setuptools

_TORCH_EXTENSION_SUPPORT = None


def get_torch_extension_support():
    global _TORCH_EXTENSION_SUPPORT
    if _TORCH_EXTENSION_SUPPORT is not None:
        return _TORCH_EXTENSION_SUPPORT

    try:
        import torch
        from torch.utils.cpp_extension import BuildExtension, CppExtension
    except ImportError:
        warnings.warn(
            "PyTorch is not available during build; skipping the yolox._C "
            "extension. Install with `pip install -e . --no-build-isolation` "
            "after installing torch if you need the compiled extension.",
            RuntimeWarning,
        )
        _TORCH_EXTENSION_SUPPORT = (None, None, None)
        return _TORCH_EXTENSION_SUPPORT

    torch_ver = [int(x) for x in torch.__version__.split(".")[:2]]
    assert torch_ver >= [1, 3], "Requires PyTorch >= 1.3"
    _TORCH_EXTENSION_SUPPORT = (torch, BuildExtension, CppExtension)
    return _TORCH_EXTENSION_SUPPORT


def get_extensions():
    _, _, extension = get_torch_extension_support()
    if extension is None:
        return []

    this_dir = path.dirname(path.abspath(__file__))
    extensions_dir = path.join(this_dir, "yolox", "layers", "csrc")

    main_source = path.join(extensions_dir, "vision.cpp")
    sources = glob.glob(path.join(extensions_dir, "**", "*.cpp"))

    sources = [main_source] + sources

    extra_compile_args = {"cxx": ["-O3"]}
    define_macros = []

    include_dirs = [extensions_dir]

    ext_modules = [
        extension(
            "yolox._C",
            sources,
            include_dirs=include_dirs,
            define_macros=define_macros,
            extra_compile_args=extra_compile_args,
        )
    ]

    return ext_modules


def get_cmdclass():
    _, build_ext, _ = get_torch_extension_support()
    if build_ext is None:
        return {}
    return {"build_ext": build_ext}


with open("yolox/__init__.py", "r") as f:
    version = re.search(
        r'^__version__\s*=\s*[\'"]([^\'"]*)[\'"]',
        f.read(), re.MULTILINE
    ).group(1)


with open("README.md", "r") as f:
    long_description = f.read()


setuptools.setup(
    name="yolox",
    version=version,
    author="basedet team",
    python_requires=">=3.6",
    long_description=long_description,
    ext_modules=get_extensions(),
    classifiers=["Programming Language :: Python :: 3", "Operating System :: OS Independent"],
    cmdclass=get_cmdclass(),
    packages=setuptools.find_namespace_packages(),
)
