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
from typing import cast

import pytensor.tensor as pt

from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.raise_op import CheckAndRaise
from pytensor.tensor import TensorVariable
from pytensor.tensor.shape import SpecifyShape

from pymc.logprob.abstract import (
    AbstractLogprobQuery,
    ICDFQuery,
    LogprobQuery,
    MeasurableOp,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.rewriting import logprob_query_rewrites_db, measurable_ir_rewrites_db
from pymc.logprob.utils import filter_measurable_variables, replace_rvs_by_values


class MeasurableSpecifyShape(MeasurableOp, SpecifyShape):
    """A placeholder used to specify a log-likelihood for a specify-shape sub-graph."""

    __props__ = (*SpecifyShape.__props__, "supp_axes", "measure_kind")

    def __init__(self, *, supp_axes, measure_kind):
        super().__init__()
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([SpecifyShape])
def find_measurable_specify_shapes(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `SpecifyShapeOp`\s for which a `logprob` can be computed."""
    if isinstance(node.op, MeasurableSpecifyShape):
        return None  # pragma: no cover

    base_rv, *shape = node.inputs

    if not filter_measurable_variables([base_rv]):
        return None

    new_op = MeasurableSpecifyShape(
        supp_axes=get_support_axes(base_rv), measure_kind=get_measure_kind(base_rv)
    )
    new_rv = cast(TensorVariable, new_op(base_rv, *shape))

    return [new_rv]


measurable_ir_rewrites_db.register(
    "find_measurable_specify_shapes",
    find_measurable_specify_shapes,
    "basic",
    "specify_shape",
)


class MeasurableCheckAndRaise(MeasurableOp, CheckAndRaise):
    """A placeholder used to specify a log-likelihood for an assert sub-graph."""

    __props__ = (*CheckAndRaise.__props__, "supp_axes", "measure_kind")

    def __init__(self, exc_type, msg, *, supp_axes, measure_kind):
        super().__init__(exc_type, msg)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([CheckAndRaise])
def find_measurable_check_and_raise(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `AssertOp`\s for which a `logprob` can be computed."""
    if isinstance(node.op, MeasurableCheckAndRaise):
        return None  # pragma: no cover

    base_rv, *conds = node.inputs

    if not filter_measurable_variables([base_rv]):
        return None

    op = node.op
    new_op = MeasurableCheckAndRaise(
        exc_type=op.exc_type,
        msg=op.msg,
        supp_axes=get_support_axes(base_rv),
        measure_kind=get_measure_kind(base_rv),
    )
    new_rv = new_op.make_node(base_rv, *conds).default_output()

    return [new_rv]


measurable_ir_rewrites_db.register(
    "find_measurable_check_and_raise",
    find_measurable_check_and_raise,
    "basic",
    "assert",
)


@node_rewriter([AbstractLogprobQuery])
def measurable_check_query(fgraph, node):
    expr, value = node.inputs
    query = node.op
    match expr.owner_op_and_inputs:
        case MeasurableSpecifyShape() as op, base_rv, *shape:
            batch_ndim = max(value.ndim - expr.ndim, 0)
            shape = (None,) * batch_ndim + tuple(shape)
            if isinstance(query, ICDFQuery):
                quantile = query.with_inferred_result_type(base_rv, value, op.supp_axes or ())
                return [pt.specify_shape(quantile, shape)]
            value = pt.specify_shape(value, shape)
        case MeasurableCheckAndRaise() as op, base_rv, *conditions if isinstance(
            query, LogprobQuery
        ):
            # We substitute the queried value into the original predicate graph.
            # Its indexing and reductions still refer to axes of the original RV.
            if value.ndim != expr.ndim:
                return None
            conditions = replace_rvs_by_values(conditions, rvs_to_values={base_rv: value})
            value = CheckAndRaise(op.exc_type, op.msg)(value, *conditions)
        case _:
            return None

    return [query(base_rv, value)]


logprob_query_rewrites_db.register(
    "measurable_check_query", measurable_check_query, "basic", "checks"
)
