"""sin and cos for Numba kernels that must match Python's math module bit for bit.

Given math.sin and math.cos of the same argument, LLVM merges them into one sincos call, and on
macOS (__sincos_stret) that can differ from libm's sin by an ulp. These call libm's sin and cos
as opaque functions, which LLVM leaves alone.
"""
from llvmlite import ir
from numba.core import cgutils, types
from numba.extending import intrinsic


def _libm(name):
    @intrinsic
    def call(typingctx, x):
        def codegen(context, builder, signature, args):
            fnty = ir.FunctionType(ir.DoubleType(), [ir.DoubleType()])
            return builder.call(cgutils.get_or_insert_function(builder.module, fnty, name), args)
        return types.float64(types.float64), codegen
    return call


sin = _libm("sin")
cos = _libm("cos")
