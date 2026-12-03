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

import numpy as np

from pytensor import tensor as pt
from pytensor.assumptions.specify import SpecifyAssumptions
from pytensor.compile.ops import DeepCopyOp
from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.scalar.basic import Cast
from pytensor.tensor import TensorVariable
from pytensor.tensor.basic import Alloc, Join, MakeVector, ScalarFromTensor, Split
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.random.rewriting import (
    local_dimshuffle_rv_lift,
)
from pytensor.tensor.reshape import JoinDims, SplitDims, join_dims, split_dims
from pytensor.tensor.rewriting.basic import elemwise_of
from pytensor.tensor.shape import Reshape
from pytensor.tensor.type import discrete_dtypes

from pymc.logprob.abstract import (
    AbstractLogprobQuery,
    ICDFQuery,
    LogCCDFQuery,
    LogCDFQuery,
    LogprobQuery,
    MeasurableElemwise,
    MeasurableOp,
    MeasureKind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.censoring import MeasurableRound
from pymc.logprob.conditioning import ConditioningRewriter
from pymc.logprob.rewriting import (
    inversion_rewrites_db,
    logprob_query_rewrites_db,
    measurable_ir_rewrites_db,
)
from pymc.logprob.utils import (
    check_potential_measurability,
    filter_measurable_variables,
    has_shared_measurable_ancestors,
    wrap_deterministic_components,
)
from pymc.pytensorf import get_symbolic_rv_shapes, resolve_shapes


def split_joined_value(op: Join | MakeVector, components, value, *, broadcast_axis=False):
    """Partition a joined or stacked value into its components."""
    if isinstance(op, MakeVector):
        singleton = value.type.shape[-1] == 1
        return [value[..., 0 if singleton else i] for i in range(len(components))]
    if len(components) == 1:
        return [value]

    sizes = [component.type.shape[op.axis] for component in components]
    if None in sizes:
        sizes = resolve_shapes([component.shape[op.axis] for component in components])
    axis = value.ndim - components[0].ndim + op.axis
    if broadcast_axis and value.type.shape[axis] == 1:
        value = pt.broadcast_to(value, (*value.shape[:axis], sum(sizes), *value.shape[axis + 1 :]))
    return pt.split(value, sizes, n_splits=len(components), axis=axis)


@node_rewriter([Join, MakeVector])
def invert_join(fgraph, node):
    value = ConditioningRewriter.conditioning_value(fgraph, node.outputs[0])
    inputs = node.inputs
    if value is None or len(set(inputs)) != len(inputs):
        return None

    parts = split_joined_value(node.op, inputs, value)
    if ConditioningRewriter.has_stochastic_ancestor(parts):
        return None
    return dict(zip(inputs, parts, strict=True))


class MeasurableMakeVector(MeasurableOp, MakeVector):
    """A MakeVector with measurable scalar components."""

    __props__ = (*MakeVector.__props__, "measure_kind")
    supp_axes = ()

    def __init__(self, dtype, *, measure_kind):
        super().__init__(dtype)
        self.measure_kind = measure_kind


class MeasurableJoin(MeasurableOp, Join):
    """A Join with measurable components."""

    __props__ = (*Join.__props__, "supp_axes", "measure_kind")

    def __init__(self, axis, *, supp_axes, measure_kind):
        super().__init__(axis)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([Join, MakeVector])
def find_measurable_stacks(fgraph, node):
    if isinstance(node.op, MeasurableOp):
        return None

    components = wrap_deterministic_components(node.inputs)
    if components is None or has_shared_measurable_ancestors(node.inputs):
        return None

    kinds = {get_measure_kind(var) for var in components}
    if len(kinds) == 1:
        (measure_kind,) = kinds
    else:
        measure_kind = None if None in kinds else MeasureKind.MIXED

    if isinstance(node.op, MakeVector):
        return [MeasurableMakeVector(node.op.dtype, measure_kind=measure_kind)(*components)]

    input_supp_axes = {get_support_axes(var) for var in components}
    if len(input_supp_axes) != 1 or None in input_supp_axes:
        return None
    (supp_axes,) = input_supp_axes
    return [
        MeasurableJoin(node.op.axis, supp_axes=supp_axes, measure_kind=measure_kind)(*components)
    ]


@node_rewriter([LogprobQuery, LogCDFQuery])
def measurable_stack_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableJoin | MeasurableMakeVector):
        return None

    components = expr.owner.inputs
    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    broadcast_axis = isinstance(op, MeasurableJoin) and op.axis not in op.supp_axes
    values = split_joined_value(op, components, value, broadcast_axis=broadcast_axis)

    query = node.op
    results = [
        query.with_inferred_result_type(component, part, op.supp_axes)
        for component, part in zip(components, values, strict=True)
    ]
    if isinstance(op, MeasurableMakeVector):
        return [pt.stack(results, axis=-1)]

    result_axes = query.result_axes(expr.ndim, op.supp_axes)
    if op.axis in result_axes:
        return [pt.concatenate(results, axis=batch_ndim + result_axes.index(op.axis))]
    return [pt.add(*results)]


@node_rewriter([Split])
def invert_split(fgraph, node):
    parts = [ConditioningRewriter.conditioning_value(fgraph, out) for out in node.outputs]
    if any(part is None for part in parts):
        return None
    inp, sizes = node.inputs
    (sizes,) = resolve_shapes([sizes])
    if ConditioningRewriter.has_stochastic_ancestor([sizes]):
        return None
    axis = node.op.axis
    for i, part in enumerate(parts):
        shape = [None] * part.ndim
        shape[axis] = sizes[i]
        parts[i] = pt.specify_shape(part, shape)
    return {inp: pt.join(axis, *parts)}


class MeasurableSplit(MeasurableOp, Split):
    """A placeholder used to specify a log-likelihood for a split sub-graph."""

    __props__ = (*Split.__props__, "supp_axes", "measure_kind")
    __str__ = Split.__str__

    def __init__(self, len_splits, axis, supp_axes, *, measure_kind):
        super().__init__(len_splits, axis)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([Split])
def find_measurable_splits(fgraph, node) -> list[TensorVariable] | None:
    if isinstance(node.op, MeasurableOp):
        return None

    x, splits = node.inputs
    if not filter_measurable_variables([x]):
        return None

    supp_axes = get_support_axes(x)
    axis = node.op.axis
    if supp_axes is None:
        return None

    return (
        MeasurableSplit(
            node.op.len_splits,
            axis,
            supp_axes,
            measure_kind=get_measure_kind(x),
        )
        .make_node(x, splits)
        .outputs
    )


@node_rewriter([AbstractLogprobQuery])
def measurable_split(fgraph, node):
    expr, _ = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableSplit(supp_axes=()) as op, x, splits_size:
            pass
        case MeasurableSplit() as op, x, splits_size if isinstance(node.op, LogprobQuery):
            pass
        case _:
            return None

    client_queries = []
    for split_output in expr.owner.outputs:
        queries = [
            client
            for client, idx in fgraph.clients[split_output]
            if idx == 0 and type(client.op) is type(node.op)
        ]
        if len(queries) != 1:
            return None
        client_queries.extend(queries)

    values = [client.inputs[1] for client in client_queries]
    batch_ndim = values[0].ndim - expr.ndim
    # We join the supplied pieces into one value for the original tensor. Every
    # piece must include the Split output's axes and have the same number of
    # extra leading batch axes.
    if batch_ndim < 0 or any(value.ndim != values[0].ndim for value in values):
        return None
    joined_values = pt.join(batch_ndim + op.axis, *values)
    joined_query = node.op.with_inferred_result_type(x, joined_values, op.supp_axes)
    result_axes = node.op.result_axes(x.ndim, op.supp_axes)

    if op.axis not in result_axes:
        # A complete support-axis split contributes one joint factor. Assign
        # each value a share so summing the factors gives the joint logp.
        weights = splits_size / splits_size.sum()
        split_queries = [joined_query * weights[i] for i in range(len(client_queries))]
    else:
        split_queries = pt.split(
            joined_query,
            splits_size,
            n_splits=op.len_splits,
            axis=batch_ndim + result_axes.index(op.axis),
        )
    return {
        client_query.outputs[0]: split_query
        for client_query, split_query in zip(client_queries, split_queries)
    }


def inverse_dimshuffle(op: DimShuffle, value, *, expanded_axes=()):
    """Undo a dimension shuffle on its value."""
    batch_ndim = value.ndim - len(op.new_order)
    order = (
        *range(batch_ndim),
        *(batch_ndim + axis for axis in expanded_axes),
        *(
            batch_ndim + op.new_order.index(axis) if axis in op.new_order else "x"
            for axis in range(op.input_ndim)
        ),
    )
    return DimShuffle(input_ndim=value.ndim, new_order=order)(value)


@node_rewriter([DimShuffle])
def invert_dimshuffle(fgraph, node):
    value = ConditioningRewriter.conditioning_value(fgraph, node.outputs[0])
    if value is None:
        return None
    [inp] = node.inputs
    return {inp: inverse_dimshuffle(node.op, value)}


@node_rewriter([Reshape])
def invert_reshape(fgraph, node):
    value = ConditioningRewriter.conditioning_value(fgraph, node.outputs[0])
    if value is None:
        return None
    inp = node.inputs[0]
    [out] = node.outputs
    input_shape, output_shape = resolve_shapes([inp.shape, out.shape])
    if ConditioningRewriter.has_stochastic_ancestor([input_shape, output_shape]):
        return None
    value = pt.specify_shape(value, tuple(output_shape))
    return {inp: value.reshape(input_shape, ndim=inp.ndim)}


class MeasurableDimShuffle(MeasurableOp, DimShuffle):
    """A placeholder used to specify a log-likelihood for a dimshuffle sub-graph."""

    __props__ = (
        *DimShuffle.__props__,
        "input_supp_axes",
        "supp_axes",
        "measure_kind",
    )

    def __init__(self, *, input_ndim, new_order, input_supp_axes, supp_axes, measure_kind):
        super().__init__(input_ndim=input_ndim, new_order=new_order)
        self.input_supp_axes = input_supp_axes
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind

    def __str__(self):
        return f"Measurable{super().__str__()}"


def make_measurable_dimshuffle(
    op: DimShuffle, base_var: TensorVariable, input_supp_axes: tuple[int, ...]
) -> TensorVariable:
    new_order = op.new_order
    measurable_var = MeasurableDimShuffle(
        input_ndim=op.input_ndim,
        new_order=new_order,
        input_supp_axes=input_supp_axes,
        supp_axes=tuple(i for i, axis in enumerate(new_order) if axis in input_supp_axes),
        measure_kind=get_measure_kind(base_var),
    )(base_var)
    assert isinstance(measurable_var, TensorVariable)
    return measurable_var


@node_rewriter([AbstractLogprobQuery])
def measurable_dimshuffle_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableDimShuffle() as op, base_var:
            pass
        case _:
            return None

    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    batch_axes = tuple(range(batch_ndim))
    # A query can broadcast across axes inserted by the DimShuffle. Preserve
    # those evaluations as extra batch axes in the child query.
    expanded_axes = [
        i
        for i, axis in enumerate(op.new_order)
        if axis == "x" and not value.type.broadcastable[batch_ndim + i]
    ]
    expanded_result_axes = {axis: batch_ndim + i for i, axis in enumerate(expanded_axes)}
    value = inverse_dimshuffle(op, value, expanded_axes=expanded_axes)
    child_batch_ndim = batch_ndim + len(expanded_axes)
    result_axes = node.op.result_axes(base_var.ndim, op.input_supp_axes)
    result_order = batch_axes + tuple(
        expanded_result_axes.get(i, "x")
        if axis == "x"
        else child_batch_ndim + result_axes.index(axis)
        for i, axis in enumerate(op.new_order)
        if axis == "x" or axis in result_axes
    )
    child_query = node.op.with_inferred_result_type(base_var, value, op.input_supp_axes)
    return [child_query.dimshuffle(result_order)]


@node_rewriter([DimShuffle])
def find_measurable_dimshuffles(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `Dimshuffle`\s for which a `logprob` can be computed."""
    if isinstance(node.op, MeasurableOp):
        return None

    if not filter_measurable_variables(node.inputs):
        return None

    [base_var] = node.inputs
    supp_axes = get_support_axes(base_var)
    if supp_axes is None or any(base_var.type.shape[axis] != 1 for axis in node.op.drop):
        return None

    return [make_measurable_dimshuffle(node.op, base_var, supp_axes)]


class MeasurableBroadcast(MeasurableOp, Alloc):
    """A placeholder used to specify a log-likelihood for a broadcast sub-graph."""

    __props__ = (*Alloc.__props__, "broadcast_axes", "supp_axes", "measure_kind")

    def __init__(self, *, broadcast_axes, supp_axes, measure_kind):
        super().__init__()
        self.broadcast_axes = broadcast_axes
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([LogprobQuery])
def measurable_broadcast_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableBroadcast):
        return None

    rv, *shape = expr.owner.inputs
    offset = expr.ndim - rv.ndim
    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    indices = (slice(None),) * batch_ndim + tuple(
        0 if axis in op.broadcast_axes else slice(None) for axis in range(expr.ndim)
    )
    # Keep the original singleton axes when passing values back to the base RV.
    input_broadcast_axes = tuple(axis - offset for axis in op.broadcast_axes if axis >= offset)
    rv_value = pt.expand_dims(
        value[indices], axis=tuple(batch_ndim + i for i in input_broadcast_axes)
    )

    query = node.op
    input_supp_axes = get_support_axes(rv)
    logp = query.with_inferred_result_type(rv, rv_value, input_supp_axes)
    result_axes = query.result_axes(rv.ndim, input_supp_axes)
    squeeze_axes = tuple(
        batch_ndim + i for i, axis in enumerate(result_axes) if axis in input_broadcast_axes
    )
    if squeeze_axes:
        logp = pt.squeeze(logp, axis=squeeze_axes)

    restored_value = pt.expand_dims(rv_value, axis=tuple(range(batch_ndim, batch_ndim + offset)))
    valid_value = pt.broadcast_to(restored_value, (*value.shape[:batch_ndim], *shape))
    check = pt.all(pt.eq(value, valid_value), axis=tuple(batch_ndim + i for i in op.supp_axes))
    return [pt.switch(check, logp, -np.inf)]


@node_rewriter([Alloc])
def find_measurable_broadcast(fgraph, node):
    r"""Find measurable broadcasts ``broadcast_to(rv, shape)``."""
    if isinstance(node.op, MeasurableOp):
        return None

    rv, *shape = node.inputs
    if not filter_measurable_variables([rv]) or check_potential_measurability(shape):
        return None

    # Transforms of repeated draws would need a Jacobian per original entry.
    [out] = node.outputs
    if not any(isinstance(client.op, LogprobQuery) and i == 0 for client, i in fgraph.clients[out]):
        return None

    input_supp_axes = get_support_axes(rv)
    if input_supp_axes is None:
        return None

    offset = out.ndim - rv.ndim
    broadcast_axes = (
        *range(offset),
        *(
            axis
            for axis, (input_length, output_length) in enumerate(
                zip(rv.type.shape, out.type.shape[offset:], strict=True), start=offset
            )
            if input_length == 1 and output_length != 1
        ),
    )
    supp_axes = tuple(sorted(set(broadcast_axes) | {offset + axis for axis in input_supp_axes}))
    op = MeasurableBroadcast(
        broadcast_axes=broadcast_axes, supp_axes=supp_axes, measure_kind=get_measure_kind(rv)
    )
    return [op(rv, *shape)]


class MeasurableCast(MeasurableElemwise):
    """A placeholder used to specify a log-likelihood for a cast sub-graph."""

    valid_scalar_types = (Cast,)
    __props__ = (*MeasurableElemwise.__props__, "measure_kind", "supp_axes")

    def __init__(self, scalar_op, *, measure_kind, supp_axes):
        self.measure_kind = measure_kind
        self.supp_axes = supp_axes
        super().__init__(scalar_op)


@node_rewriter([elemwise_of(Cast)])
def find_measurable_casts(fgraph, node) -> list[TensorVariable] | None:
    r"""Find measurable casts that do not discretize the base variable."""
    if isinstance(node.op, MeasurableOp):
        return None

    [base_var] = node.inputs
    if not filter_measurable_variables([base_var]):
        return None

    [out] = node.outputs
    # bool < integer < float; casting to a lower kind discretizes the base variable,
    # which is not a measure-preserving identity
    kind_order = {"b": 0, "u": 1, "i": 1, "f": 2}
    in_dtype = np.dtype(base_var.type.dtype)
    out_dtype = np.dtype(out.type.dtype)
    in_kind = kind_order.get(in_dtype.kind)
    out_kind = kind_order.get(out_dtype.kind)
    if in_kind is None or out_kind is None:
        # Kinds we can't order, such as complex
        return None
    if out_kind < in_kind:
        # A float -> signed int cast rounds towards zero, so it is a `trunc` composed
        # with a cast that merely relabels the dtype. Introduce the `trunc` explicitly
        # and let `find_measurable_roundings` claim it; the relabelling cast is then
        # measure-preserving and claimed on a later pass.
        # The other narrowing casts are not truncations: unsigned ints wrap around for
        # negative values (-2.7 -> 254 for uint8), and bool tests `x != 0`, which
        # collapses the support onto two points instead of partitioning it.
        if in_dtype.kind != "f" or out_dtype.kind != "i":
            return None
        # Rewriting to the `trunc` the user could have written themselves leaves the
        # judgement of whether the base may be truncated to `find_measurable_roundings`,
        # which declines the bases whose support it cannot establish, rather than
        # duplicating that reasoning here. Once the `trunc` is in place the cast only
        # relabels the dtype and is claimed as measure-preserving below; skipping it for
        # an already rounded base is what brings the rewrite to a fixpoint.
        if not isinstance(base_var.owner.op, MeasurableRound):
            return [pt.cast(pt.trunc(base_var), out_dtype.name)]

    cast_op = MeasurableCast(
        node.op.scalar_op,
        measure_kind=get_measure_kind(base_var),
        supp_axes=get_support_axes(base_var),
    )
    return [cast_op(base_var)]  # type: ignore[list-item]


@node_rewriter([AbstractLogprobQuery])
def measurable_cast_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableCast() as op, base_var:
            pass
        case _:
            return None

    query = node.op
    supp_axes = op.supp_axes
    if isinstance(query, ICDFQuery):
        quantile = query.with_inferred_result_type(base_var, value, supp_axes or ())
        return [pt.cast(quantile, expr.dtype)]

    if query.result_type is None and supp_axes is not None:
        query = type(query)(query.infer_result_type(expr, value, supp_axes))

    if isinstance(query, LogCDFQuery | LogCCDFQuery) and base_var.dtype in discrete_dtypes:
        # An integer input guarantees an integer lattice. Inner casts handle it in a chain.
        value = pt.floor(value)

    return [query(base_var, value)]


class MeasurableScalarFromTensor(MeasurableOp, ScalarFromTensor):
    """ScalarFromTensor of a measurable variable."""

    __props__ = (*ScalarFromTensor.__props__, "supp_axes", "measure_kind")

    def __init__(self, *, supp_axes, measure_kind):
        super().__init__()
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


class MeasurableSpecifyAssumptions(MeasurableOp, SpecifyAssumptions):
    """SpecifyAssumptions of a measurable variable."""

    __props__ = (*SpecifyAssumptions.__props__, "supp_axes", "measure_kind")

    def __init__(self, assumptions, *, supp_axes, measure_kind):
        super().__init__(assumptions)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([ScalarFromTensor, SpecifyAssumptions, DeepCopyOp])
def find_measurable_identity_ops(fgraph, node) -> list | None:
    r"""Find identity-like operations that leave the value of a measurable variable untouched."""
    if isinstance(node.op, MeasurableOp):
        return None

    if not filter_measurable_variables(node.inputs):
        return None

    [base_var] = node.inputs
    if isinstance(node.op, DeepCopyOp):
        return [base_var]

    metadata = {
        "supp_axes": get_support_axes(base_var),
        "measure_kind": get_measure_kind(base_var),
    }
    new_op: MeasurableOp
    if isinstance(node.op, ScalarFromTensor):
        new_op = MeasurableScalarFromTensor(**metadata)
    else:
        new_op = MeasurableSpecifyAssumptions(dict(node.op.assumptions), **metadata)
    return [new_op(base_var)]


@node_rewriter([AbstractLogprobQuery])
def measurable_identity_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case ((MeasurableScalarFromTensor() | MeasurableSpecifyAssumptions()), base_var):
            pass
        case _:
            return None

    # The operation does not change the value, so the measure passes through.
    # Note that the assumptions of a SpecifyAssumptions are NOT stamped onto the value:
    # the value is an arbitrary query point (e.g., a sampler proposal), and a density
    # rewritten under trusted assumptions could return a finite logp where the honest
    # density would return -inf, just like a skipped support check.
    return [node.op(base_var, pt.as_tensor_variable(value))]


def inverse_join_split_dims(expr: TensorVariable, value: TensorVariable) -> TensorVariable:
    """Undo a join or split of tensor dimensions."""
    op, base_var, *_ = expr.owner_op_and_inputs
    batch_ndim = value.ndim - expr.ndim
    if isinstance(op, JoinDims):
        [base_shape] = get_symbolic_rv_shapes([base_var])
        unjoined_shape = [base_shape[i] for i in op.axis_range]
        return split_dims(value, shape=unjoined_shape, axis=batch_ndim + op.start_axis)

    n_axes = expr.ndim - base_var.ndim + 1
    return join_dims(value, start_axis=batch_ndim + op.axis, n_axes=n_axes)


@node_rewriter([JoinDims, SplitDims])
def invert_join_split_dims(fgraph, node):
    [out] = node.outputs
    value = ConditioningRewriter.conditioning_value(fgraph, out)
    if value is None:
        return None

    if isinstance(node.op, SplitDims):
        [shape] = resolve_shapes([out.shape])
        value = pt.specify_shape(value, tuple(shape))

    inverse = inverse_join_split_dims(out, value)
    if ConditioningRewriter.has_stochastic_ancestor([inverse]):
        return None
    return {node.inputs[0]: inverse}


class MeasurableJoinDims(MeasurableOp, JoinDims):
    """Join dimensions, absorbing any merged batch axes into the support if needed."""

    __props__ = (*JoinDims.__props__, "input_supp_axes", "supp_axes", "measure_kind")

    def __init__(self, start_axis, n_axes, *, input_supp_axes, supp_axes, measure_kind):
        super().__init__(start_axis, n_axes)
        self.input_supp_axes = input_supp_axes
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


class MeasurableSplitDims(MeasurableOp, SplitDims):
    """Split a dimension into axes of the same kind as the original axis."""

    __props__ = (*SplitDims.__props__, "input_supp_axes", "supp_axes", "measure_kind")

    def __init__(self, axis, *, input_supp_axes, supp_axes, measure_kind):
        super().__init__(axis)
        self.input_supp_axes = input_supp_axes
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@node_rewriter([JoinDims, SplitDims])
def find_measurable_join_split_dims(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `JoinDims` and `SplitDims` for which a `logprob` can be computed."""
    if isinstance(node.op, MeasurableOp):
        return None

    base_var, *other_inputs = node.inputs

    if not filter_measurable_variables([base_var]):
        return None

    if check_potential_measurability(other_inputs):
        return None

    input_supp_axes = get_support_axes(base_var)
    if input_supp_axes is None:
        return None
    measure_kind = get_measure_kind(base_var)
    op = node.op
    if isinstance(op, JoinDims):
        start_axis, n_axes = op.start_axis, op.n_axes
        joined_supp = (
            (start_axis,) if any(axis in op.axis_range for axis in input_supp_axes) else ()
        )
        supp_axes = (
            *(axis for axis in input_supp_axes if axis < start_axis),
            *joined_supp,
            *(axis - n_axes + 1 for axis in input_supp_axes if axis >= start_axis + n_axes),
        )
        measurable_op = MeasurableJoinDims(
            start_axis,
            n_axes,
            input_supp_axes=input_supp_axes,
            supp_axes=supp_axes,
            measure_kind=measure_kind,
        )
    else:
        axis = op.axis
        n_axes = node.outputs[0].ndim - base_var.ndim + 1
        split_supp = range(axis, axis + n_axes) if axis in input_supp_axes else ()
        supp_axes = (
            *(i for i in input_supp_axes if i < axis),
            *split_supp,
            *(i + n_axes - 1 for i in input_supp_axes if i > axis),
        )
        measurable_op = MeasurableSplitDims(
            axis,
            input_supp_axes=input_supp_axes,
            supp_axes=supp_axes,
            measure_kind=measure_kind,
        )

    return [measurable_op(base_var, *other_inputs)]


@node_rewriter([AbstractLogprobQuery])
def measurable_join_dims_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableJoinDims):
        return None

    query = node.op
    straddles_support = op.start_axis in op.supp_axes and any(
        axis not in op.input_supp_axes for axis in op.axis_range
    )
    if straddles_support and isinstance(query, LogCCDFQuery | ICDFQuery):
        return None

    [base_var] = expr.owner.inputs
    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    unjoined_value = inverse_join_split_dims(expr, value)
    result = query.with_inferred_result_type(base_var, unjoined_value, op.input_supp_axes)

    result_axes = query.result_axes(base_var.ndim, op.input_supp_axes)
    joined_axes = tuple(
        batch_ndim + i for i, axis in enumerate(result_axes) if axis in op.axis_range
    )
    output_axes = query.result_axes(expr.ndim, op.supp_axes)
    if op.start_axis in output_axes:
        return [join_dims(result, batch_ndim + output_axes.index(op.start_axis), len(joined_axes))]
    if joined_axes:
        result = result.sum(axis=joined_axes)
    return [result]


@node_rewriter([AbstractLogprobQuery])
def measurable_split_dims_query(fgraph, node):
    expr, value = node.inputs
    op = expr.owner_op
    if not isinstance(op, MeasurableSplitDims):
        return None

    base_var, shape = expr.owner.inputs
    value = pt.atleast_Nd(value, n=expr.ndim)
    batch_ndim = value.ndim - expr.ndim
    joined_value = inverse_join_split_dims(expr, value)
    query = node.op
    result = query.with_inferred_result_type(base_var, joined_value, op.input_supp_axes)
    result_axes = query.result_axes(base_var.ndim, op.input_supp_axes)
    if op.axis in result_axes:
        result = split_dims(result, shape=shape, axis=batch_ndim + result_axes.index(op.axis))
    return [result]


measurable_ir_rewrites_db.register(
    "find_measurable_casts", find_measurable_casts, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_cast_query", measurable_cast_query, "basic", "tensor"
)

# Note: pymc-extras (<0.5) registers an equivalent rewrite under the name
# "find_measurable_value_identities"; the names must not collide
measurable_ir_rewrites_db.register(
    "find_measurable_identity_ops", find_measurable_identity_ops, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_identity_query", measurable_identity_query, "basic", "tensor"
)

measurable_ir_rewrites_db.register(
    "find_measurable_join_split_dims", find_measurable_join_split_dims, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_join_dims_query", measurable_join_dims_query, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_split_dims_query", measurable_split_dims_query, "basic", "tensor"
)


measurable_ir_rewrites_db.register("dimshuffle_lift", local_dimshuffle_rv_lift, "basic", "tensor")


# We register this later than `dimshuffle_lift` so that it is only applied as a fallback
measurable_ir_rewrites_db.register(
    "find_measurable_dimshuffles", find_measurable_dimshuffles, "basic", "tensor"
)

logprob_query_rewrites_db.register(
    "measurable_dimshuffle_query", measurable_dimshuffle_query, "basic", "tensor"
)

measurable_ir_rewrites_db.register(
    "find_measurable_stacks", find_measurable_stacks, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_stack_query", measurable_stack_query, "basic", "tensor"
)

measurable_ir_rewrites_db.register(
    "find_measurable_splits",
    find_measurable_splits,
    "basic",
    "tensor",
)

logprob_query_rewrites_db.register(
    "measurable_split",
    measurable_split,
    "basic",
    "tensor",
)

measurable_ir_rewrites_db.register(
    "find_measurable_broadcast",
    find_measurable_broadcast,
    "basic",
    "tensor",
)
logprob_query_rewrites_db.register(
    "measurable_broadcast_query", measurable_broadcast_query, "basic", "tensor"
)

inversion_rewrites_db.register("invert_join", invert_join, "basic", "tensor")
inversion_rewrites_db.register("invert_split", invert_split, "basic", "tensor")
inversion_rewrites_db.register("invert_dimshuffle", invert_dimshuffle, "basic", "tensor")
inversion_rewrites_db.register("invert_reshape", invert_reshape, "basic", "tensor")
inversion_rewrites_db.register("invert_join_split_dims", invert_join_split_dims, "basic", "tensor")
