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
from typing import cast

import numpy as np
import pytensor.tensor as pt

from pytensor.graph.basic import Apply
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.scalar.basic import GE, GT, LE, LT, Invert
from pytensor.tensor import TensorVariable
from pytensor.tensor.math import ge, gt, invert, le, lt

from pymc.logprob.abstract import (
    LogCCDFQuery,
    LogCDFQuery,
    LogprobQuery,
    MeasurableElemwise,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.rewriting import logprob_query_rewrites_db, measurable_ir_rewrites_db
from pymc.logprob.utils import check_potential_measurability, filter_measurable_variables


class MeasurableComparison(MeasurableElemwise):
    """A placeholder used to specify a log-likelihood for a binary comparison RV sub-graph."""

    valid_scalar_types = (GT, LT, GE, LE)
    supp_axes = ()
    measure_kind = MeasureKind.DISCRETE


@node_rewriter(tracks=[gt, lt, ge, le])
def find_measurable_comparisons(fgraph: FunctionGraph, node: Apply) -> list[TensorVariable] | None:
    measurable_inputs = filter_measurable_variables(node.inputs)

    if len(measurable_inputs) != 1:
        return None

    # Make the measurable base_var always be the first input to the MeasurableComparison node
    [measurable_var] = measurable_inputs
    if get_support_axes(measurable_var) != ():
        return None
    measurable_var_idx = node.inputs.index(measurable_var)

    # deny broadcasting of the measurable input
    if measurable_var.type.broadcastable != node.outputs[0].type.broadcastable:
        return None

    # Check that the other input is not potentially measurable, in which case this rewrite
    # would be invalid
    const = cast(TensorVariable, node.inputs[(measurable_var_idx + 1) % 2])

    # check for potential measurability of const
    if check_potential_measurability([const]):
        return None

    node_scalar_op = node.op.scalar_op

    # Change the Op if the base_var is the second input in node.inputs. e.g. pt.lt(const, dist) -> pt.gt(dist, const)
    if measurable_var_idx == 1:
        if isinstance(node_scalar_op, LT):
            node_scalar_op = GT()
        elif isinstance(node_scalar_op, GT):
            node_scalar_op = LT()
        elif isinstance(node_scalar_op, GE):
            node_scalar_op = LE()
        elif isinstance(node_scalar_op, LE):
            node_scalar_op = GE()

    compared_op = MeasurableComparison(node_scalar_op)
    compared_rv = compared_op.make_node(measurable_var, const).default_output()
    return [compared_rv]


measurable_ir_rewrites_db.register(
    "find_measurable_comparisons",
    find_measurable_comparisons,
    "basic",
    "comparison",
)


@node_rewriter([LogprobQuery])
def measurable_comparison_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableComparison):
        return None

    base_rv, operand = expr.owner.inputs
    measure_kind = get_measure_kind(base_rv)
    strict_lower_tail = isinstance(op.scalar_op, LT | GE)
    if strict_lower_tail and measure_kind not in (MeasureKind.CONTINUOUS, MeasureKind.DISCRETE):
        return None

    operand, value = pt.broadcast_arrays(operand, value)
    result_type = node.op.infer_result_type(expr, value, op.supp_axes)

    def child_query(query_type, threshold):
        return query_type(result_type).with_inferred_result_type(base_rv, threshold, ())

    upper_tail = child_query(LogCCDFQuery, operand)
    if strict_lower_tail and measure_kind is MeasureKind.DISCRETE:
        lower_tail = child_query(LogCDFQuery, operand - 1)
        upper_tail = pt.logaddexp(upper_tail, child_query(LogprobQuery, operand))
    else:
        lower_tail = child_query(LogCDFQuery, operand)

    condition = pt.eq(value, np.array(True))
    if isinstance(op.scalar_op, GT | GE):
        return [pt.switch(condition, upper_tail, lower_tail)]
    return [pt.switch(condition, lower_tail, upper_tail)]


logprob_query_rewrites_db.register(
    "measurable_comparison_query", measurable_comparison_query, "basic", "comparison"
)


class MeasurableBitwise(MeasurableElemwise):
    """A placeholder used to specify a log-likelihood for a bitwise operation RV sub-graph."""

    valid_scalar_types = (Invert,)
    __props__ = (*MeasurableElemwise.__props__, "supp_axes")
    measure_kind = MeasureKind.DISCRETE

    def __init__(self, scalar_op, *, supp_axes):
        super().__init__(scalar_op)
        self.supp_axes = supp_axes


@node_rewriter(tracks=[invert])
def find_measurable_bitwise(fgraph: FunctionGraph, node: Apply) -> list[TensorVariable] | None:
    base_var = cast(TensorVariable, node.inputs[0])

    if not base_var.dtype.startswith("bool"):
        return None

    if not filter_measurable_variables([base_var]):
        return None

    supp_axes = get_support_axes(base_var)
    if supp_axes is None:
        return None

    bitwise_op = MeasurableBitwise(node.op.scalar_op, supp_axes=supp_axes)
    bitwise_rv = bitwise_op.make_node(base_var).default_output()
    return [bitwise_rv]


measurable_ir_rewrites_db.register(
    "find_measurable_bitwise",
    find_measurable_bitwise,
    "basic",
    "bitwise",
)


@node_rewriter([LogprobQuery])
def measurable_bitwise_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableBitwise):
        return None

    [base_rv] = expr.owner.inputs
    return [node.op.with_inferred_result_type(base_rv, invert(value), op.supp_axes)]


logprob_query_rewrites_db.register(
    "measurable_bitwise_query", measurable_bitwise_query, "basic", "bitwise"
)
