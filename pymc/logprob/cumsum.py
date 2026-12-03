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
#
#   MIT License
#
#   Copyright (c) 2021-2022 aesara-devs
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.


import pytensor.tensor as pt

from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.tensor import TensorVariable
from pytensor.tensor.extra_ops import CumOp

from pymc.logprob.abstract import LogprobQuery, MeasurableOp, get_measure_kind, get_support_axes
from pymc.logprob.conditioning import ConditioningRewriter
from pymc.logprob.rewriting import (
    inversion_rewrites_db,
    logprob_query_rewrites_db,
    measurable_ir_rewrites_db,
)
from pymc.logprob.utils import filter_measurable_variables


def inverse_cumsum(value: TensorVariable, axis: int) -> TensorVariable:
    """Recover increments, including the initial value."""
    first = [slice(None)] * value.ndim
    first[axis] = slice(0, 1)
    return pt.concatenate([value[tuple(first)], pt.diff(value, axis=axis)], axis=axis)


@node_rewriter([CumOp])
def invert_cumsum(fgraph, node):
    value = ConditioningRewriter.conditioning_value(fgraph, node.outputs[0])
    axis = node.op.axis
    [out] = node.outputs
    [inp] = node.inputs
    if (
        value is None
        or node.op.mode != "add"
        or (axis is None and out.ndim != 1)
        or out.dtype != inp.dtype
        or out.ndim != inp.ndim
    ):
        return None
    return {inp: inverse_cumsum(value, axis or 0)}


class MeasurableCumsum(MeasurableOp, CumOp):
    """A placeholder used to specify a log-likelihood for a cumsum sub-graph."""

    __props__ = (*CumOp.__props__, "input_supp_axes", "supp_axes", "measure_kind")

    def __init__(self, axis, *, input_supp_axes, supp_axes, measure_kind):
        super().__init__(axis, mode="add")
        self.input_supp_axes = input_supp_axes
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([LogprobQuery])
def measurable_cumsum_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableCumsum() as op, base_rv:
            pass
        case _:
            return None

    # Left-padding fills omitted leading axes with singletons. Those axes must
    # be batch axes so we have the full path and each step's support coordinates.
    if any(axis < expr.ndim - value.ndim for axis in op.supp_axes):
        return None

    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    value_diff = inverse_cumsum(value, op.axis + batch_ndim)

    query = node.op
    logp = query.with_inferred_result_type(base_rv, value_diff, op.input_supp_axes)
    result_axes = query.result_axes(base_rv.ndim, op.input_supp_axes)
    if op.axis in result_axes:
        logp = logp.sum(axis=batch_ndim + result_axes.index(op.axis))
    return [logp]


@node_rewriter([CumOp])
def find_measurable_cumsums(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `Cumsums`\s for which a `logprob` can be computed."""
    if not (isinstance(node.op, CumOp) and node.op.mode == "add"):
        return None

    if isinstance(node.op, MeasurableCumsum):
        return None

    base_rv = node.inputs[0]

    # Check that cumsum does not mix dimensions
    if base_rv.ndim > 1 and node.op.axis is None:
        return None

    if not filter_measurable_variables(node.inputs):
        return None

    input_supp_axes = get_support_axes(base_rv)
    if input_supp_axes is None:
        return None

    axis = node.op.axis or 0
    new_op = MeasurableCumsum(
        axis=axis,
        input_supp_axes=input_supp_axes,
        supp_axes=tuple(sorted({axis, *input_supp_axes})),
        measure_kind=get_measure_kind(base_rv),
    )
    new_rv = new_op.make_node(base_rv).default_output()

    return [new_rv]


measurable_ir_rewrites_db.register(
    "find_measurable_cumsums",
    find_measurable_cumsums,
    "basic",
    "cumsum",
)

logprob_query_rewrites_db.register(
    "measurable_cumsum_query", measurable_cumsum_query, "basic", "cumsum"
)

inversion_rewrites_db.register("invert_cumsum", invert_cumsum, "basic", "cumsum")
