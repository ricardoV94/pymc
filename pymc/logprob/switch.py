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

"""Measurable switch-based transforms."""

import numpy as np
import pytensor.tensor as pt

from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.graph.traversal import toposort
from pytensor.scalar import Switch
from pytensor.scalar import switch as scalar_switch
from pytensor.scalar.basic import GE, GT, LE, LT
from pytensor.tensor.basic import switch as tensor_switch
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.exceptions import NotScalarConstantError

from pymc.logprob.abstract import (
    LogprobQuery,
    MeasurableElemwise,
    MeasurableOp,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.rewriting import logprob_query_rewrites_db, measurable_ir_rewrites_db
from pymc.logprob.tensor import MeasurableDimShuffle, MeasurableSpecifyAssumptions
from pymc.logprob.transforms import (
    AbsTransform,
    CoshTransform,
    MeasurableTransform,
    PowerTransform,
    ScaleTransform,
)
from pymc.logprob.utils import CheckParameterValue


class MeasurableSwitchNonOverlapping(MeasurableElemwise):
    """Piecewise transform of one measurable input."""

    valid_scalar_types = (Switch,)
    __props__ = (*MeasurableElemwise.__props__, "measure_kind")
    supp_axes = ()

    def __init__(self, measure_kind):
        super().__init__(scalar_switch)
        self.measure_kind = measure_kind


def _switch_branch_chain(branch):
    """Find the branch's base, shape mapping and inverse steps."""
    order = tuple(range(branch.ndim))
    steps = []
    while True:
        op = branch.owner_op
        if isinstance(op, MeasurableTransform):
            params = list(branch.owner.inputs)
            base = params.pop(op.measurable_input_idx)
            transform = op.transform_elemwise
            if (
                base.type.broadcastable != branch.type.broadcastable
                or isinstance(transform, AbsTransform | CoshTransform)
                or (isinstance(transform, PowerTransform) and transform.power % 2 == 0)
            ):
                return None
            steps.append((op, params))
        elif isinstance(op, MeasurableDimShuffle):
            [base] = branch.owner.inputs
            order = tuple(op.new_order[axis] if axis != "x" else "x" for axis in order)
            steps.append((op, branch.ndim))
        elif isinstance(op, MeasurableSpecifyAssumptions):
            [base] = branch.owner.inputs
        else:
            return branch, order, steps
        branch = base


@node_rewriter([tensor_switch])
def find_measurable_switch_non_overlapping(fgraph, node):
    if isinstance(node.op, MeasurableOp):
        return None

    cond, true_branch, false_branch = node.inputs
    if get_support_axes(true_branch) != () or get_support_axes(false_branch) != ():
        return None
    if any(
        branch.type.broadcastable != node.outputs[0].type.broadcastable
        for branch in node.inputs[1:]
    ):
        return None

    def condition_uses_layout(cond, base, order):
        """Check that the predicate reads the same base element selected by either branch."""
        layouts = {base: tuple(range(base.ndim))}
        for node in toposort([cond], blockers=[base]):
            input_layouts = {layouts[var] for var in node.inputs if var in layouts}
            if not input_layouts:
                if isinstance(node.op, MeasurableOp):
                    return False
                continue
            if len(input_layouts) != 1:
                return False
            (layout,) = input_layouts
            if isinstance(node.op, DimShuffle):
                layout = tuple(layout[axis] if axis != "x" else "x" for axis in node.op.new_order)
            elif not isinstance(node.op, Elemwise | MeasurableSpecifyAssumptions):
                return False
            layouts.update(dict.fromkeys(node.outputs, layout))
        return layouts.get(cond) == order

    true = _switch_branch_chain(true_branch)
    false = _switch_branch_chain(false_branch)
    if true is None or false is None:
        return None
    base, order, _ = true
    false_base, false_order, _ = false
    if (
        base is not false_base
        or order != false_order
        or not condition_uses_layout(cond, base, order)
    ):
        return None

    kinds = get_measure_kind(true_branch), get_measure_kind(false_branch)
    if None in kinds:
        return None
    kind = (
        MeasureKind.CONTINUOUS
        if all(k is MeasureKind.CONTINUOUS for k in kinds)
        else MeasureKind.MIXED
    )
    return [MeasurableSwitchNonOverlapping(kind)(cond, true_branch, false_branch)]


@node_rewriter([LogprobQuery])
def measurable_switch_non_overlapping_query(fgraph, node):
    expr, value = node.inputs
    if not isinstance(expr.owner_op, MeasurableSwitchNonOverlapping):
        return None

    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim

    def batch_order(order):
        return (*range(batch_ndim), *("x" if axis == "x" else batch_ndim + axis for axis in order))

    def invert_switch_branch(steps, value):
        valid = pt.ones_like(value, dtype="bool")
        scales = []
        for op, params in steps:
            if isinstance(op, MeasurableDimShuffle):
                inverse = DimShuffle(
                    input_ndim=batch_ndim + params, new_order=batch_order(op.value_order)
                )
                value, valid = inverse(value), inverse(valid)
            else:
                transform = op.transform_elemwise
                inverse = transform.backward(value, *params)
                valid = valid & pt.isfinite(inverse)
                value = inverse
                if isinstance(transform, ScaleTransform):
                    scales.extend(params)
        return value, valid, scales

    def switch_condition_at_inverse(cond, base, value):
        evaluated = {base: value}
        for node in toposort([cond], blockers=[base]):
            if not any(var in evaluated for var in node.inputs):
                continue
            inputs = [evaluated.get(var, var) for var in node.inputs]
            op = node.op
            if isinstance(op, Elemwise):
                op = Elemwise(op.scalar_op)
            elif isinstance(op, DimShuffle):
                op = DimShuffle(input_ndim=inputs[0].ndim, new_order=batch_order(op.new_order))
            else:  # SpecifyAssumptions is a value identity.
                evaluated[node.outputs[0]] = inputs[0]
                continue
            outputs = op.make_node(*inputs).outputs
            evaluated.update(zip(node.outputs, outputs, strict=True))
        return evaluated[cond]

    def positive_threshold(cond, base):
        if not isinstance(cond.owner_op, Elemwise):
            return False
        scalar_op = cond.owner_op.scalar_op
        if not isinstance(scalar_op, GT | GE | LT | LE):
            return False
        left, right = cond.owner.inputs
        if left is base and isinstance(scalar_op, GT | GE):
            threshold = right
        elif right is base and isinstance(scalar_op, LT | LE):
            threshold = left
        else:
            return False
        try:
            return pt.get_underlying_scalar_constant_value(threshold) == 0
        except NotScalarConstantError:
            return False

    cond, true_branch, false_branch = expr.owner.inputs
    base, order, true_steps = _switch_branch_chain(true_branch)
    _, _, false_steps = _switch_branch_chain(false_branch)
    true_value, true_valid, true_scales = invert_switch_branch(true_steps, value)
    false_value, false_valid, false_scales = invert_switch_branch(false_steps, value)

    # Replace the base only in the predicate evaluated at each inverse.
    # Its occurrences elsewhere in the graph retain their original meaning.
    order = batch_order(order)
    true_active = pt.neq(
        switch_condition_at_inverse(cond, base, true_value), 0
    ) & true_valid.dimshuffle(order)
    false_active = pt.eq(
        switch_condition_at_inverse(cond, base, false_value), 0
    ) & false_valid.dimshuffle(order)
    query = node.op
    true_logp = query.with_inferred_result_type(true_branch, value, ())
    false_logp = query.with_inferred_result_type(false_branch, value, ())
    result = pt.switch(true_active, true_logp, pt.switch(false_active, false_logp, -np.inf))

    # A zero-threshold leaky ReLU has a global non-overlap condition on its scale.
    if (
        true_branch is base
        and len(false_steps) == len(false_scales) == 1
        and positive_threshold(cond, base)
    ):
        return [
            CheckParameterValue("switch non-overlapping scale > 0")(
                result, pt.all(false_scales[0] > 0)
            )
        ]

    checks = [pt.all(~(true_active & false_active))]
    checks.extend(pt.all(pt.neq(scale, 0)) for scale in (*true_scales, *false_scales))
    return [
        CheckParameterValue("switch branches are invertible and non-overlapping")(result, *checks)
    ]


measurable_ir_rewrites_db.register(
    "find_measurable_switch_non_overlapping",
    find_measurable_switch_non_overlapping,
    "basic",
    "transform",
)
logprob_query_rewrites_db.register(
    "measurable_switch_non_overlapping_query",
    measurable_switch_non_overlapping_query,
    "basic",
    "transform",
)
