from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CppExtension
setup(name='iou3d_nms_cuda', ext_modules=[CppExtension('iou3d_nms_cuda', ['iou3d_cpu.cpp', 'bind.cpp'], extra_compile_args=['-D__device__=', '-O2'])],
      cmdclass={'build_ext': BuildExtension})
