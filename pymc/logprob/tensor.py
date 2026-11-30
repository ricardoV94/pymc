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
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.replace import graph_replace
from pytensor.graph.rewriting.basic import node_rewriter
from pytensor.graph.traversal import ancestors, toposort
from pytensor.scalar.basic import Cast
from pytensor.tensor import TensorVariable
from pytensor.tensor.basic import Alloc, Join, MakeVector, ScalarFromTensor, Split
from pytensor.tensor.elemwise import DimShuffle
from pytensor.tensor.random.op import RandomVariable
from pytensor.tensor.random.rewriting import (
    local_dimshuffle_rv_lift,
)
from pytensor.tensor.reshape import JoinDims, SplitDims, join_dims, split_dims
from pytensor.tensor.rewriting.basic import elemwise_of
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
    PromisedValuedRV,
    _logprob,
    _logprob_helper,
    get_measure_kind,
    get_support_axes,
    promised_valued_rv,
)
from pymc.logprob.censoring import MeasurableRound
from pymc.logprob.rewriting import (
    early_measurable_ir_rewrites_db,
    logprob_query_rewrites_db,
    measurable_ir_rewrites_db,
    remove_promised_valued_rvs,
)
from pymc.logprob.utils import (
    check_potential_measurability,
    dirac_delta,
    filter_measurable_variables,
    get_related_valued_nodes,
    replace_rvs_by_values,
)
from pymc.pytensorf import get_symbolic_rv_shapes, resolve_shapes


class MeasurableMakeVector(MeasurableOp, MakeVector):
    """A placeholder used to specify a log-likelihood for a make_vector sub-graph."""


@_logprob.register(MeasurableMakeVector)
def logprob_make_vector(op, values, *base_rvs, **kwargs):
    """Compute the log-likelihood graph for a `MeasurableMakeVector`."""
    # TODO: Sort out this circular dependency issue

    (value,) = values

    base_rvs = remove_promised_valued_rvs(base_rvs)

    base_rvs_to_values = {base_rv: value[i] for i, base_rv in enumerate(base_rvs)}
    for i, (base_rv, value) in enumerate(base_rvs_to_values.items()):
        base_rv.name = f"base_rv[{i}]"
        value.name = f"value[{i}]"

    logps = [_logprob_helper(base_rv, value) for base_rv, value in base_rvs_to_values.items()]

    # If the stacked variables depend on each other, we have to replace them by the respective values
    logps = replace_rvs_by_values(logps, rvs_to_values=base_rvs_to_values)

    return pt.stack(logps)


class JoinWithPromisedValues(Join):
    """A Join whose components can depend on the promised values of siblings."""


@node_rewriter([Join])
def promise_join_values(fgraph, node):
    """Treat direct sibling values as fixed inside the components of this Join."""
    if type(node.op) is not Join:
        return None

    components = set(node.inputs)
    conditioned = {}
    for producer in toposort(node.inputs):
        for component in producer.outputs:
            if component not in components:
                continue
            replacements = {
                var: promised_valued_rv(conditioned[var])
                for var in ancestors([component], blockers=conditioned)
                if var in conditioned
            }
            conditioned[component] = (
                graph_replace(component, replacements) if replacements else component
            )

    inputs = [conditioned.get(var, var) for var in node.inputs]
    if any(old is not new for old, new in zip(node.inputs, inputs, strict=True)):
        return [JoinWithPromisedValues(node.op.axis)(*inputs)]


class MeasurableJoin(MeasurableOp, Join):
    """A Join with measurable components."""

    __props__ = (*Join.__props__, "input_supp_axes", "measure_kind")

    def __init__(self, axis, *, input_supp_axes, measure_kind):
        super().__init__(axis)
        self.input_supp_axes = input_supp_axes
        self.measure_kind = measure_kind
        first_axes = input_supp_axes[0]
        if len(set(input_supp_axes)) == 1 and axis not in first_axes:
            self.supp_axes = first_axes


@node_rewriter([Join])
def find_measurable_joins(fgraph, node):
    if isinstance(node.op, MeasurableOp):
        return None

    components = node.inputs
    if len(filter_measurable_variables(components)) != len(components):
        return None

    input_supp_axes = tuple(get_support_axes(var) for var in components)
    if None in input_supp_axes:
        return None
    kinds = {get_measure_kind(var.owner_op) for var in components}
    if len(kinds) == 1:
        (measure_kind,) = kinds
    else:
        measure_kind = None if None in kinds else MeasureKind.MIXED

    return [
        MeasurableJoin(node.op.axis, input_supp_axes=input_supp_axes, measure_kind=measure_kind)(
            *components
        )
    ]


@node_rewriter([LogprobQuery])
def measurable_join_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableJoin() as op, *components:
            pass
        case _:
            return None

    if len(set(components)) != len(components):
        return None

    if len({len(axes) for axes in op.input_supp_axes}) != 1:
        raise ValueError(
            "Joined logps have different number of dimensions, this can happen when "
            "joining univariate and multivariate distributions",
        )
    if len(set(op.input_supp_axes)) != 1:
        return None

    supp_axes = op.input_supp_axes[0]
    axis = op.axis
    sizes = resolve_shapes([component.shape[axis] for component in components])
    values = pt.split(value, sizes, n_splits=len(components), axis=axis)
    replacements = {
        client.outputs[0]: pt.cast(part, component.dtype)
        for component, part in zip(components, values, strict=True)
        for client, _ in fgraph.clients[component]
        if isinstance(client.op, PromisedValuedRV)
    }
    if replacements:
        components = graph_replace(components, replacements, strict=False)

    query = node.op
    logps = [
        query.with_inferred_result_type(component, part, supp_axes)
        for component, part in zip(components, values, strict=True)
    ]
    result_axes = query.result_axes(expr.ndim, supp_axes)
    if axis in result_axes:
        axis = result_axes.index(axis)
    else:
        # Preserve the factor layout of direct logp queries for joins along a support axis.
        axis = min(axis, len(result_axes) - 1)
        logps = [pt.atleast_1d(logp) for logp in logps]
    return [pt.concatenate(logps, axis=axis)]


@node_rewriter([MakeVector])
def find_measurable_stacks(fgraph, node) -> list[TensorVariable] | None:
    """Find `MakeVector` operations for which a logprob can be computed."""
    from pymc.pytensorf import toposort_replace

    if isinstance(node.op, MeasurableOp):
        return None

    base_vars = node.inputs

    # Allow mixing potentially measurable inputs with deterministic ones.
    new_base_vars: list[TensorVariable] = []
    has_measurable = False
    for base_var in base_vars:
        if check_potential_measurability([base_var]):
            has_measurable = True
            new_base_vars.append(base_var)
        else:
            # `Op.__call__` is typed as returning `Variable | list[Variable]`, so mypy can't infer this is a TensorVariable
            new_base_vars.append(dirac_delta(base_var))  # type: ignore[arg-type]
    if not has_measurable:
        return None
    base_vars = new_base_vars
    if not all(var.owner and isinstance(var.owner.op, MeasurableOp) for var in base_vars):
        return None

    # Each base var will be "valued" by the logprob method, so other rewrites shouldn't mess with it
    # and potentially break interdependencies. For this reason, this rewrite should be applied early in
    # the IR construction
    replacements = [(base_var, promised_valued_rv(base_var)) for base_var in base_vars]
    temp_fgraph = FunctionGraph(outputs=base_vars, clone=False)
    toposort_replace(temp_fgraph, replacements)  # type: ignore[arg-type]
    new_base_vars = temp_fgraph.outputs  # type: ignore[assignment]

    measurable_stack = MeasurableMakeVector(node.op.dtype)(*new_base_vars)
    assert isinstance(measurable_stack, TensorVariable)

    return [measurable_stack]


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
            measure_kind=get_measure_kind(x.owner_op),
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

    joined_values = pt.join(op.axis, *(client.inputs[1] for client in client_queries))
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
            axis=result_axes.index(op.axis),
        )
    return {
        client_query.outputs[0]: split_query
        for client_query, split_query in zip(client_queries, split_queries)
    }


class MeasurableDimShuffle(MeasurableOp, DimShuffle):
    """A placeholder used to specify a log-likelihood for a dimshuffle sub-graph."""

    __props__ = (*DimShuffle.__props__, "input_supp_axes", "measure_kind")

    def __init__(self, *, input_ndim, new_order, input_supp_axes, measure_kind):
        super().__init__(input_ndim=input_ndim, new_order=new_order)
        self.input_supp_axes = input_supp_axes
        self.measure_kind = measure_kind
        self.supp_axes = tuple(
            i for i, axis in enumerate(self.new_order) if axis in input_supp_axes
        )
        self.value_order = tuple(
            self.new_order.index(axis) if axis in self.new_order else "x"
            for axis in range(input_ndim)
        )

    def __str__(self):
        return f"Measurable{super().__str__()}"


@node_rewriter([AbstractLogprobQuery])
def measurable_dimshuffle_query(fgraph, node):
    expr, value = node.inputs
    match expr.owner_op_and_inputs:
        case MeasurableDimShuffle() as op, base_var:
            pass
        case _:
            return None

    value = DimShuffle(input_ndim=expr.ndim, new_order=op.value_order)(value)
    result_axes = node.op.result_axes(base_var.ndim, op.input_supp_axes)
    result_order = tuple(
        "x" if axis == "x" else result_axes.index(axis)
        for axis in op.new_order
        if axis == "x" or axis in result_axes
    )
    child_query = node.op.with_inferred_result_type(base_var, value, op.input_supp_axes)
    return [child_query.dimshuffle(result_order)]


def _elemwise_root(var: TensorVariable) -> TensorVariable | None:
    """Walk through dimension-preserving measurable operations to the root variable."""
    from pymc.distributions.distribution import SymbolicRandomVariable
    from pymc.logprob.transforms import MeasurableTransform

    if isinstance(var.owner.op, RandomVariable | SymbolicRandomVariable):
        return var
    elif isinstance(var.owner.op, MeasurableTransform):
        return _elemwise_root(var.owner.inputs[var.owner.op.measurable_input_idx])
    else:
        return None


@node_rewriter([DimShuffle])
def find_measurable_dimshuffles(fgraph, node) -> list[TensorVariable] | None:
    r"""Find `Dimshuffle`\s for which a `logprob` can be computed."""
    if isinstance(node.op, MeasurableOp):
        return None

    if not filter_measurable_variables(node.inputs):
        return None

    [base_var] = node.inputs
    supp_axes = get_support_axes(base_var)
    if supp_axes is None or any(
        axis in supp_axes or base_var.type.shape[axis] != 1 for axis in node.op.drop
    ):
        return None

    measurable_dimshuffle = MeasurableDimShuffle(
        input_ndim=node.op.input_ndim,
        new_order=node.op.new_order,
        input_supp_axes=supp_axes,
        measure_kind=get_measure_kind(base_var.owner_op),
    )(base_var)
    assert isinstance(measurable_dimshuffle, TensorVariable)

    return [measurable_dimshuffle]


class MeasurableBroadcast(MeasurableOp, Alloc):
    """A placeholder used to specify a log-likelihood for a broadcast sub-graph."""


@_logprob.register(MeasurableBroadcast)
def broadcast_logprob(op, values, rv, *shape, **kwargs):
    """Log-probability expression for (statically-)broadcasted RV.

    The probability is the same as the base RV, if no broadcasting had happened.
    The broadcast dimensions are degenerate copies of the base entries, so they are
    consumed like support dimensions and disappear from the logp:

    ``logp(broadcast_to(normal(size=(3, 1)), (2, 3, 4)), zeros((2, 3, 4))) == logp(normal(size=(3,)), zeros((3,)))``

    And zero if the value couldn't have possibly originated via broadcasting:

    ``logp(broadcast_to(normal(size=(1,)), (3,)), [1, 2, 3]) == -np.inf``

    The consistency check is elementwise over the base variable's batch dimensions,
    so entries that were not broadcast from each other keep their own logp.
    """
    [value] = values

    n_new_dims = len(shape) - rv.ndim
    assert n_new_dims >= 0

    # Enumerate broadcasted dims
    expanded_dims = tuple(range(n_new_dims))
    broadcast_dims = tuple(
        i + n_new_dims
        for i, (v_bcast, rv_bcast) in enumerate(
            zip(value.broadcastable[n_new_dims:], rv.broadcastable)
        )
        if (not v_bcast) and rv_bcast
    )

    # "Unbroadcast" value via indexing.
    # All entries in the broadcasted dimensions should be the same, so we simply select
    # the first of each. Broadcast dims are re-inserted with expand_dims (rather than
    # sliced with `0:1`) so they are statically known to be broadcastable.
    indices = []
    for i in range(value.ndim):
        # Remove expanded and broadcasted (but not expanded) dims
        if i in expanded_dims or i in broadcast_dims:
            indices.append(0)
        else:
            indices.append(slice(None))

    unbroadcast_value = value[tuple(indices)]
    # The base variable still carries the broadcast dims (with length 1); they are
    # re-inserted with expand_dims so they are statically known to be broadcastable
    rv_value = unbroadcast_value
    if broadcast_dims:
        rv_value = pt.expand_dims(rv_value, tuple(d - n_new_dims for d in broadcast_dims))
    logp = _logprob_helper(rv, rv_value)

    # The broadcast dims are consumed like support dims and disappear from the logp
    core_ndim = rv_value.ndim - logp.ndim
    squeeze_axes = tuple(d - n_new_dims for d in broadcast_dims if (d - n_new_dims) < logp.ndim)
    if squeeze_axes:
        logp = pt.squeeze(logp, axis=squeeze_axes)

    # Check that dependent values were indeed identical, by comparing with a re-broadcasted value.
    # The check is reduced only over the expanded/broadcast dimensions (and any support
    # dimensions consumed by the base logp), so unrelated batch entries do not
    # contaminate each other.
    # Note: This could fail due to float-precision issues.
    # If that proves to be a problem we should switch to `pt.allclose`
    valid_value = pt.broadcast_to(rv_value, shape)
    core_dims = tuple(range(value.ndim - core_ndim, value.ndim))
    reduced_dims = tuple(sorted({*expanded_dims, *broadcast_dims, *core_dims}))
    check = pt.all(pt.eq(value, valid_value), axis=reduced_dims)

    return pt.switch(check, logp, -np.inf)


@node_rewriter([Alloc])
def find_measurable_broadcast(fgraph, node):
    r"""Find measurable broadcasts ``broadcast_to(rv, shape)``."""
    if isinstance(node.op, MeasurableOp):
        return None

    base_rv, *shape = node.inputs

    if not filter_measurable_variables([base_rv]):
        return None

    if check_potential_measurability(shape):
        return None

    # The broadcast dimensions are degenerate copies of the base variable's entries.
    # Without meta information about the support axes, other rewrites would treat the
    # copies as independent entries (e.g., counting the jacobian of a transform once
    # per copy), so the broadcast is only claimed when directly valued, where no other
    # rewrite needs to reason about the returned logp.
    # TODO: When we include the support axis as meta information in each intermediate
    #  MeasurableVariable, we can lift this restriction (see https://github.com/pymc-devs/pymc/issues/6360)
    if not any(get_related_valued_nodes(fgraph, node)):
        return None

    return [MeasurableBroadcast()(base_rv, *shape)]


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
        measure_kind=get_measure_kind(base_var.owner_op),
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
        "measure_kind": get_measure_kind(base_var.owner_op),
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


class MeasurableJoinDims(MeasurableOp, JoinDims):
    """A placeholder used to specify a log-likelihood for a join_dims sub-graph."""


class MeasurableSplitDims(MeasurableOp, SplitDims):
    """A placeholder used to specify a log-likelihood for a split_dims sub-graph."""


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

    if isinstance(node.op, JoinDims):
        # A join that straddles the batch/support boundary merges batch and support
        # axes into a single one, breaking the assumption that support axes are the
        # rightmost positions, which other rewrites rely on. Such joins are only valid
        # when directly valued. Joins contained in the batch axes (or in the support
        # axes, which simply become fewer rightmost axes) preserve the assumption and
        # need no restriction; splitting never straddles, since it only inflates a
        # single axis.
        # TODO: When we include the support axis as meta information in each intermediate
        #  MeasurableVariable, the root walk becomes unnecessary (see https://github.com/pymc-devs/pymc/issues/6360)
        start_axis, n_axes = node.op.start_axis, node.op.n_axes
        root = _elemwise_root(base_var)
        if root is None:
            straddles = True
        else:
            batch_ndim = base_var.type.ndim - root.owner.op.ndim_supp
            straddles = start_axis < batch_ndim < start_axis + n_axes
        if straddles and not any(get_related_valued_nodes(fgraph, node)):
            return None
        measurable_op: MeasurableOp = MeasurableJoinDims(start_axis, n_axes)
    else:
        measurable_op = MeasurableSplitDims(node.op.axis)

    return [measurable_op(base_var, *other_inputs)]  # type: ignore[operator]


@_logprob.register(MeasurableJoinDims)
def logprob_join_dims(op, values, base_var, **kwargs):
    """Compute the log-likelihood graph for a `MeasurableJoinDims`."""
    (value,) = values

    [base_shape] = get_symbolic_rv_shapes([base_var])
    unjoined_shape = [base_shape[i] for i in op.axis_range]
    unjoined_value = split_dims(value, shape=unjoined_shape, axis=op.start_axis)

    raw_logp = _logprob_helper(base_var, unjoined_value)

    # Re-join the value dimensions, ignoring any support dimensions consumed by the
    # logprob function (assumed to be the rightmost positions). A join lying entirely
    # within consumed support dimensions leaves nothing to re-join, but a length-zero
    # join (expand_dims) of remaining dimensions is still re-applied.
    if op.start_axis > raw_logp.ndim or (op.n_axes > 0 and op.start_axis >= raw_logp.ndim):
        return raw_logp
    return join_dims(raw_logp, op.start_axis, min(op.n_axes, raw_logp.ndim - op.start_axis))


@_logprob.register(MeasurableSplitDims)
def logprob_split_dims(op, values, base_var, shape, **kwargs):
    """Compute the log-likelihood graph for a `MeasurableSplitDims`."""
    (value,) = values

    n_axes = value.type.ndim - base_var.type.ndim + 1
    joined_value = join_dims(value, start_axis=op.axis, n_axes=n_axes)

    raw_logp = _logprob_helper(base_var, joined_value)

    # Re-split the value dimensions, unless the split dimension was a support dimension
    # consumed by the logprob function (assumed to be the rightmost positions)
    if op.axis >= raw_logp.ndim:
        return raw_logp
    return split_dims(raw_logp, shape=shape, axis=op.axis)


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


measurable_ir_rewrites_db.register("dimshuffle_lift", local_dimshuffle_rv_lift, "basic", "tensor")


# We register this later than `dimshuffle_lift` so that it is only applied as a fallback
measurable_ir_rewrites_db.register(
    "find_measurable_dimshuffles", find_measurable_dimshuffles, "basic", "tensor"
)

logprob_query_rewrites_db.register(
    "measurable_dimshuffle_query", measurable_dimshuffle_query, "basic", "tensor"
)

early_measurable_ir_rewrites_db.register(
    "find_measurable_stacks",
    find_measurable_stacks,
    "basic",
    "tensor",
)

early_measurable_ir_rewrites_db.register(
    "promise_join_values", promise_join_values, "basic", "tensor"
)
measurable_ir_rewrites_db.register(
    "find_measurable_joins", find_measurable_joins, "basic", "tensor"
)
logprob_query_rewrites_db.register(
    "measurable_join_query", measurable_join_query, "basic", "tensor"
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
