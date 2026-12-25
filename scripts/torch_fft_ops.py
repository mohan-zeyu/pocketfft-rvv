"""pytest plugin for scripts/torch_distro.sh ops. PyTorch's general tests (test_ops*.py) go through lists of all operators, with every type: gradients,
conjugated and non-contiguous arguments, out=, jit, fake tensors and more. This cuts the lists down to what uses the FFT, before the test files read them."""

import torch.testing._internal.common_device_type as device_type
import torch.testing._internal.common_methods_invocations as methods

for operators in (methods.op_db, methods.python_ref_db, methods.ops_and_refs):
    operators[:] = [
        op for op in operators if "fft." in op.name or op.name.split(".")[-1] in ("stft", "istft")
    ]
kept = {(op.name, op.variant_test_name) for op in methods.op_db}

# A list that is empty now is no mistake, and neither is an exception for an operator that is gone.
all_parameters, all_exceptions = device_type.ops._parametrize_test, methods.skipOps


def parameters(self, *arguments):
    try:
        yield from all_parameters(self, *arguments)
    except ValueError as e:
        if "empty op_list" not in str(e):
            raise


device_type.ops._parametrize_test = parameters
methods.skipOps = lambda case, name, exceptions: all_exceptions(
    case, name, {x for x in exceptions if (x[0], x[1]) in kept}
)
