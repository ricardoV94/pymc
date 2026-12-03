#   Copyright 2024 - present The PyMC Developers
#
#   Licensed under the Apache License, Version 2.0 (the "License");
#   you may not use this file except in compliance with the License.
#   You may obtain a copy of the License at
#
#       http://www.apache.org/licenses/LICENSE-2.0
#
#   Unless required by applicable law or agreed to in writing, software
#   distributed under the License is distributed on an "AS IS" BASIS,
#   WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
#   See the License for the specific language governing permissions and
#   limitations under the License.
import pytensor.tensor as pt

from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.tensor.math import _matmul

from pymc.logprob.abstract import (
    LogprobQuery,
    MeasurableBlockwise,
    MeasurableOp,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.conditioning import ConditioningRewriter
from pymc.logprob.rewriting import (
    inversion_rewrites_db,
    logprob_query_rewrites_db,
    measurable_ir_rewrites_db,
)
from pymc.logprob.utils import check_potential_measurability, filter_measurable_variables


def matmul_has_inverse_shape(matrix, inp, out):
    """Check that the coefficient can be square and the input is not broadcast."""
    rows, cols = matrix.type.shape[-2:]
    return (rows is None or cols is None or rows == cols) and (
        inp.type.broadcastable[:-2] == out.type.broadcastable[:-2]
    )


def inverse_matmul(matrix, value, *, invert_right):
    """Solve for the right or left operand given the matrix product."""
    if invert_right:
        return pt.linalg.solve(matrix, value)
    return pt.linalg.solve(matrix.mT, value.mT).mT


@node_rewriter([_matmul])
def invert_matmul(fgraph, node):
    [out] = node.outputs
    value = ConditioningRewriter.conditioning_value(fgraph, out)
    if value is None:
        return None

    left, right = node.inputs
    left_stochastic = ConditioningRewriter.has_stochastic_ancestor([left])
    right_stochastic = ConditioningRewriter.has_stochastic_ancestor([right])
    if left_stochastic == right_stochastic:
        return None

    matrix, inp = (left, right) if right_stochastic else (right, left)
    if (
        inp.dtype != value.dtype
        or not inp.dtype.startswith("float")
        or not matmul_has_inverse_shape(matrix, inp, out)
    ):
        return None

    return {inp: inverse_matmul(matrix, value, invert_right=right_stochastic)}


class MeasurableMatMul(MeasurableBlockwise):
    """Measurable matrix multiplication operation."""

    __props__ = (*MeasurableBlockwise.__props__, "right_measurable", "input_supp_axes", "supp_axes")
    measure_kind = MeasureKind.CONTINUOUS

    def __init__(self, *, right_measurable, input_supp_axes, supp_axes, **kwargs):
        super().__init__(**kwargs)
        self.right_measurable = right_measurable
        self.input_supp_axes = input_supp_axes
        self.supp_axes = supp_axes


@node_rewriter([LogprobQuery])
def measurable_matmul_query(fgraph, node):
    expr, y_value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableMatMul):
        return None

    y_value = pt.atleast_Nd(y_value, n=expr.ndim)
    batch_ndim = y_value.ndim - expr.ndim
    left, right = expr.owner.inputs
    if op.right_measurable:
        A, x = left, right
        repetitions = y_value.shape[-1]
    else:
        x, A = left, right
        repetitions = y_value.shape[-2]
    x_value = inverse_matmul(A, y_value, invert_right=op.right_measurable)

    query = node.op
    result_type = query.infer_result_type(expr, y_value, op.supp_axes)
    x_logp = LogprobQuery(result_type).with_inferred_result_type(x, x_value, op.input_supp_axes)
    result_axes = query.result_axes(x.ndim, op.input_supp_axes)
    reduce_axes = tuple(
        batch_ndim + i for i, axis in enumerate(result_axes) if axis in op.supp_axes
    )
    if reduce_axes:
        x_logp = x_logp.sum(axis=reduce_axes)

    _, log_abs_det = pt.linalg.slogdet(A)
    log_abs_jac_det = repetitions * log_abs_det
    batch_supp_axes = tuple(batch_ndim + axis for axis in op.supp_axes if axis < x.ndim - 2)
    if batch_supp_axes:
        log_abs_jac_det = pt.broadcast_to(log_abs_jac_det, y_value.shape[:-2]).sum(
            axis=batch_supp_axes
        )

    return [(x_logp - log_abs_jac_det).astype(result_type.dtype)]


@node_rewriter(tracks=[_matmul])
def find_measurable_matmul(fgraph, node):
    """Find measurable matrix-matrix multiplication operations."""
    if isinstance(node.op, MeasurableOp):
        return None

    [out] = node.outputs
    left, right = node.inputs

    measurable_inputs = filter_measurable_variables(node.inputs)
    if len(measurable_inputs) != 1:
        return None

    [measurable_input] = measurable_inputs
    input_supp_axes = get_support_axes(measurable_input)
    if input_supp_axes is None or get_measure_kind(measurable_input) is not MeasureKind.CONTINUOUS:
        return None

    right_measurable = measurable_input is right
    A = left if right_measurable else right

    if not matmul_has_inverse_shape(A, measurable_input, out):
        return None

    # Check the other input is not potentially measurable
    if check_potential_measurability([A]):
        return None

    supp_axes = tuple(sorted({*input_supp_axes, out.ndim - 2, out.ndim - 1}))
    measurable_matmul = MeasurableMatMul(
        right_measurable=right_measurable,
        input_supp_axes=input_supp_axes,
        supp_axes=supp_axes,
        **node.op._props_dict(),
    )
    return [measurable_matmul(left, right)]


measurable_ir_rewrites_db.register(
    find_measurable_matmul.__name__,
    find_measurable_matmul,
    "basic",
    "linalg",
)
logprob_query_rewrites_db.register(
    "measurable_matmul_query", measurable_matmul_query, "basic", "linalg"
)
inversion_rewrites_db.register("invert_matmul", invert_matmul, "basic", "linalg")
