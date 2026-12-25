# SPDX-License-Identifier: BSD-3-Clause
# Copyright (C) 2026 the pocketfft-rvv authors
"""A plugin for pytest: of PyTorch's tests of all operators, only those of the FFT.

These tests (test_ops*.py) go through lists of operators with every type: gradients, conjugated and
non-contiguous arguments, out=, jit, fake tensors and more. This shortens the lists before the test
files read them.
"""

import torch.testing._internal.common_device_type as device_type
import torch.testing._internal.common_methods_invocations as methods

for operators in (methods.op_db, methods.python_ref_db, methods.ops_and_refs):
    operators[:] = [
        op for op in operators if "fft." in op.name or op.name.split(".")[-1] in ("stft", "istft")
    ]
kept = {(op.name, op.variant_test_name) for op in methods.op_db}

# A list that is empty by now is no mistake, and neither is an exception for an operator that is
# gone.
all_parameters, all_exceptions = device_type.ops._parametrize_test, methods.skipOps


def parameters(self, *arguments):
    try:
        yield from all_parameters(self, *arguments)
    except ValueError as e:
        if "empty op_list" not in str(e):
            raise


def exceptions_for_kept(case, name, exceptions):
    return all_exceptions(case, name, {x for x in exceptions if (x[0], x[1]) in kept})


device_type.ops._parametrize_test = parameters
methods.skipOps = exceptions_for_kept
