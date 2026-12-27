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

from pytensor.conditional import IfElse, ifelse
from pytensor.graph.basic import Apply, Variable
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.op import Op
from pytensor.graph.rewriting.basic import EquilibriumGraphRewriter, node_rewriter
from pytensor.scalar import Switch
from pytensor.scalar import switch as scalar_switch
from pytensor.tensor.basic import Join, MakeVector, switch
from pytensor.tensor.random.rewriting import (
    local_dimshuffle_rv_lift,
    local_rv_size_lift,
    local_subtensor_rv_lift,
)
from pytensor.tensor.rewriting.shape import ShapeFeature
from pytensor.tensor.shape import shape_tuple
from pytensor.tensor.subtensor import (
    AdvancedSubtensor,
    as_index_literal,
    get_canonical_form_slice,
    unflatten_index_variables,
)
from pytensor.tensor.type import TensorType
from pytensor.tensor.variable import TensorVariable

from pymc.logprob.abstract import (
    AbstractLogprobQuery,
    LogprobQuery,
    MeasurableElemwise,
    MeasurableOp,
    MeasureKind,
    get_combined_measure_kind,
    get_measure_kind,
    get_support_axes,
)
from pymc.logprob.conditioning import bindings, bound_value, has_stochastic_ancestor
from pymc.logprob.rewriting import (
    local_lift_DiracDelta,
    query_rewriter,
    register_algebraic,
    register_logprob_query,
    register_measurable_ir,
    rewrite_logprob_queries,
    subtensor_ops,
)
from pymc.logprob.utils import (
    DiracDelta,
    check_potential_measurability,
    filter_measurable_variables,
    has_shared_measurable_ancestors,
    measurable_inputs,
    wrap_deterministic_components,
)


def expand_indices(
    indices: tuple[Variable | slice, ...],
    shape: tuple[TensorVariable],
) -> tuple[TensorVariable]:
    """Convert basic and/or advanced indices into a single, broadcasted advanced indexing operation.

    Parameters
    ----------
    indices
        The indices to convert.
    shape
        The shape of the array being indexed.

    """
    # Make implicit slice(None) explicit
    full_indices = list(indices) + [slice(None)] * (len(shape) - len(indices))

    # When a slice separates advanced indices, the advanced dimensions move
    # to the front of the output.
    # NOTE: Scalar integers are classified as "advanced" here even though they may be basic
    # in a pure-basic-indexing context. This is safe because when all non-slice indices are
    # scalars, n_subspace_dims=0 and the moved_subspace logic becomes a no-op.
    is_basic_idx = [isinstance(idx, slice) for idx in full_indices]

    first_adv_idx = len(shape)
    try:
        first_adv_idx = is_basic_idx.index(False)
        first_bsc_after_adv_idx = is_basic_idx.index(True, first_adv_idx)
        # If this fails, we get to the except branch
        is_basic_idx.index(False, first_bsc_after_adv_idx)
        moved_subspace = True
    except ValueError:
        moved_subspace = False

    n_basic_indices = sum(is_basic_idx)

    # The number of dimensions in the subspace created by the advanced indices
    n_subspace_dims = max(
        (
            getattr(idx, "ndim", 0)
            for idx, is_basic in zip(full_indices, is_basic_idx)
            if not is_basic
        ),
        default=0,
    )

    # The number of dimensions for each expanded index
    n_output_dims = n_subspace_dims + n_basic_indices

    adv_indices = []
    n_preceding_basics = 0
    for d, idx in enumerate(full_indices):
        if isinstance(idx, slice):
            idx_slice, _ = get_canonical_form_slice(as_index_literal(idx), shape[d])
            idx = pt.arange(idx_slice.start, idx_slice.stop, idx_slice.step)
            # Slices after the advanced subspace also need padding for its axes.
            pad_left = n_preceding_basics
            if moved_subspace or d > first_adv_idx:
                pad_left += n_subspace_dims
            pad_right = n_output_dims - pad_left - 1
            n_preceding_basics += 1
        else:
            idx = pt.as_tensor(idx)
            pad_left = 0 if moved_subspace else n_preceding_basics
            pad_right = n_basic_indices - pad_left

        expanded_idx = pt.shape_padright(pt.shape_padleft(idx, pad_left), pad_right)
        assert expanded_idx.ndim <= n_output_dims

        adv_indices.append(expanded_idx)

    return cast(tuple[TensorVariable], tuple(pt.broadcast_arrays(*adv_indices)))


def rv_pull_down(x: TensorVariable) -> TensorVariable:
    """Pull a ``RandomVariable`` ``Op`` down through a graph, when possible."""
    fgraph = FunctionGraph(outputs=[x], clone=False, features=[ShapeFeature()])
    rewrites = [
        local_rv_size_lift,
        local_dimshuffle_rv_lift,
        local_subtensor_rv_lift,
        local_lift_DiracDelta,
    ]
    EquilibriumGraphRewriter(rewrites, max_use_ratio=100).rewrite(fgraph)
    return fgraph.outputs[0]


class MixtureRV(MeasurableOp, Op):
    """A placeholder used to specify a log-likelihood for a mixture sub-graph."""

    __props__ = (
        "join_axis",
        "indices_end_idx",
        "out_type",
        "idx_list",
        "supp_axes",
        "measure_kind",
    )

    def __init__(self, join_axis, indices_end_idx, out_type, idx_list, *, supp_axes, measure_kind):
        super().__init__()
        # `None` when the components were stacked via `MakeVector`
        self.join_axis = join_axis
        self.indices_end_idx = indices_end_idx
        self.out_type = out_type
        self.idx_list = tuple(idx_list)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind

    def make_node(self, *inputs):
        return Apply(self, list(inputs), [self.out_type()])

    def perform(self, node, inputs, outputs):
        raise NotImplementedError("This is a stand-in Op.")  # pragma: no cover


def get_stack_mixture_vars(
    node: Apply,
) -> tuple[list[TensorVariable] | None, int | None]:
    r"""Extract the mixture terms from a `*Subtensor*` applied to stacked `MeasurableVariable`\s."""
    assert isinstance(node.op, subtensor_ops)

    joined_rvs = node.inputs[0]

    # First, make sure that it's some sort of concatenation
    if not (joined_rvs.owner and isinstance(joined_rvs.owner.op, MakeVector | Join)):
        return None, None

    if isinstance(joined_rvs.owner.op, MakeVector):
        join_axis = None
        mixture_rvs = joined_rvs.owner.inputs

    elif isinstance(joined_rvs.owner.op, Join):
        join_axis = joined_rvs.owner.op.axis
        mixture_rvs = joined_rvs.owner.inputs

    return mixture_rvs, join_axis


@register_measurable_ir("mixture")
@node_rewriter(subtensor_ops)
def find_measurable_index_mixture(fgraph, node):
    r"""Identify mixture sub-graphs and replace them with a place-holder `Op`.

    The basic idea is to find ``stack(mixture_comps)[I_rv]``, where
    ``mixture_comps`` is a ``list`` of `MeasurableVariable`\s and ``I_rv`` is a
    `MeasurableVariable` with a discrete and finite support.
    From these terms, new terms ``Z_rv[i] = mixture_comps[i][i == I_rv]`` are
    created for each ``i`` in ``enumerate(mixture_comps)``.
    """
    mixing_indices = node.inputs[1:]
    idx_list = node.op.idx_list

    # TODO: Add check / test case for Advanced Boolean indexing
    if isinstance(node.op, AdvancedSubtensor):
        # We don't support (non-scalar) integer array indexing as it can pick repeated values,
        # but the Mixture logprob assumes all mixture values are independent
        if any(
            isinstance(indices, TensorVariable)
            and indices.dtype.startswith("int")
            and not all(indices.type.broadcastable)
            for indices in mixing_indices
        ):
            return None

    old_mixture_rv = node.default_output()
    mixture_rvs, join_axis = get_stack_mixture_vars(node)

    if mixture_rvs is None:
        return None

    mixture_rvs = wrap_deterministic_components(mixture_rvs)
    if mixture_rvs is None:
        return None

    branch_axes = tuple(map(get_support_axes, mixture_rvs))
    if None in branch_axes:
        return None
    component_supp_axes = set().union(*branch_axes)
    if join_axis is not None:
        join_axis %= mixture_rvs[0].ndim
        if any(rv.type.shape[join_axis] != 1 for rv in mixture_rvs):
            return None
    axis = 0 if join_axis is None else join_axis
    if axis >= len(idx_list) or not isinstance(idx_list[axis], int):
        return None
    if axis in component_supp_axes:
        return None
    if component_supp_axes and (len(mixing_indices) != 1 or mixing_indices[0].ndim != 0):
        return None
    supp_axes = tuple(sorted(a - (a > axis) for a in component_supp_axes))

    # Replace this sub-graph with a `MixtureRV`
    mix_op = MixtureRV(
        join_axis,
        len(mixing_indices),
        old_mixture_rv.type,
        idx_list=idx_list,
        supp_axes=supp_axes,
        measure_kind=get_combined_measure_kind(mixture_rvs),
    )
    new_mixture_rv = mix_op(*mixing_indices, *mixture_rvs)

    return [new_mixture_rv]


@register_logprob_query("mixture")
@query_rewriter(MixtureRV, LogprobQuery)
def measurable_index_mixture_query(query, expr, value):
    op, *inputs = expr.owner_op_and_inputs
    join_axis = op.join_axis
    flat_indices = inputs[: op.indices_end_idx]
    comp_rvs = inputs[op.indices_end_idx :]

    query = LogprobQuery(query.infer_result_type(expr, value, op.supp_axes))

    # Use flat_indices (tensor variables only) for the scalar vs advanced check.
    # Slices in idx_list don't indicate advanced indexing.
    if len(flat_indices) > 1 or flat_indices[0].ndim > 0:
        if join_axis is None:
            # `join_axis` is `None` if the "join" was a `MakeVector`
            # (i.e. scalar measurable variables were combined to make a vector).
            # Since some form of advanced indexing is necessarily occurring, we
            # need to reformat the MakeVector arguments so that they fit the
            # `Join` format expected by the logic below.
            join_axis_val = 0
            comp_rvs = [comp[None] for comp in comp_rvs]
            original_shape = (len(comp_rvs),)
        else:
            join_axis_val = join_axis
            original_shape = shape_tuple(comp_rvs[0])

        # Reconstruct full indices
        full_indices = unflatten_index_variables(list(flat_indices), op.idx_list)
        bcast_indices = expand_indices(full_indices, original_shape)

        batch_ndim = max(value.ndim - expr.ndim, 0)
        shape = (*value.shape[:batch_ndim], *bcast_indices[0].shape)
        value = pt.broadcast_to(value, shape)
        logp_val = pt.empty(shape, dtype=query.result_type.dtype)

        for m, rv in enumerate(comp_rvs):
            idx_m_on_axis = pt.nonzero(pt.eq(bcast_indices[join_axis_val], m))
            m_indices = tuple(
                v[idx_m_on_axis] for i, v in enumerate(bcast_indices) if i != join_axis_val
            )
            # Drop superfluous join dimension
            rv = rv[(slice(None),) * join_axis_val + (0,)]
            # TODO: Do we really need to do this now?
            # Could we construct this form earlier and
            # do the lifting for everything at once, instead of
            # this intentional one-off?
            rv_m = rv_pull_down(rv[m_indices] if m_indices else rv)
            value_indices = (slice(None),) * batch_ndim + idx_m_on_axis
            val_m = value[value_indices]
            # Masked indexing gives one batch entry per selected observation.
            logp_m = LogprobQuery(TensorType(query.result_type.dtype, shape=val_m.type.shape))(
                rv_m, val_m
            )
            logp_val = pt.set_subtensor(logp_val[value_indices], logp_m)

    else:
        # If the stacking operation expands the component RVs, we have
        # to expand the value and later squeeze the logprob for everything
        # to work correctly
        component_supp_axes = op.supp_axes
        squeeze_axis = None
        if join_axis is not None:
            value = pt.atleast_Nd(value, n=expr.ndim)
            batch_ndim = value.ndim - expr.ndim
            value = pt.expand_dims(value, axis=batch_ndim + join_axis)
            component_supp_axes = tuple(axis + (axis >= join_axis) for axis in op.supp_axes)
            result_axes = query.result_axes(expr.ndim + 1, component_supp_axes)
            squeeze_axis = batch_ndim + result_axes.index(join_axis)

        logp_val = 0.0
        for i, comp_rv in enumerate(comp_rvs):
            comp_logp = _mixture_branch_query(query, comp_rv, value, component_supp_axes)
            if squeeze_axis is not None:
                comp_logp = pt.squeeze(comp_logp, axis=squeeze_axis)
            logp_val += ifelse(
                pt.eq(flat_indices[0], i),
                comp_logp,
                pt.zeros_like(comp_logp),
            )

    return logp_val


def _mixture_branch_query(query, branch, value, output_supp_axes):
    supp_axes = get_support_axes(branch)
    result = query.with_inferred_result_type(branch, value, supp_axes)

    batch_ndim = max(value.ndim - branch.ndim, 0)
    extra_axes = tuple(
        batch_ndim + i
        for i, axis in enumerate(query.result_axes(branch.ndim, supp_axes))
        if axis in output_supp_axes
    )
    if extra_axes:
        result = result.sum(axis=extra_axes)
    return result


class MeasurableSwitchMixture(MeasurableElemwise):
    valid_scalar_types = (Switch,)
    __props__ = (*MeasurableElemwise.__props__, "supp_axes", "measure_kind")

    def __init__(self, *, supp_axes, measure_kind):
        super().__init__(scalar_switch)
        self.supp_axes = supp_axes
        self.measure_kind = measure_kind


@register_measurable_ir("mixture")
@node_rewriter([switch])
def find_measurable_switch_mixture(fgraph, node):
    if isinstance(node.op, MeasurableOp):
        return None

    cond, *branches = node.inputs
    if check_potential_measurability([cond]):
        return None
    branches = wrap_deterministic_components(branches)
    if branches is None:
        return None

    # Elemwise has already padded the input ranks to the output rank.
    output_broadcastable = node.outputs[0].type.broadcastable
    if any(
        branch.type.broadcastable != output_broadcastable
        for branch in branches
        if not isinstance(branch.owner_op, DiracDelta)
    ):
        return None

    true_axes, false_axes = map(get_support_axes, branches)
    if true_axes is None or false_axes is None:
        return None
    supp_axes = tuple(sorted(set(true_axes) | set(false_axes)))
    if any(cond.type.shape[axis] != 1 for axis in supp_axes):
        return None
    true_kind, false_kind = map(get_measure_kind, branches)
    measure_kind = true_kind if true_kind == false_kind else MeasureKind.MIXED
    op = MeasurableSwitchMixture(supp_axes=supp_axes, measure_kind=measure_kind)
    return [op(cond, *branches)]


@register_algebraic("mixture")
@node_rewriter([IfElse])
def invert_ifelse(fgraph, node):
    """Recover the same draws in both arms of an observed conditional."""
    cond, *branches = node.inputs
    if any(bound_value(fgraph, out) is None for out in node.outputs) or has_stochastic_ancestor(
        [cond]
    ):
        return None

    draws = list(measurable_inputs(node.outputs))
    if not draws:
        return None
    # Include equations on these draws, such as X + Y alongside ifelse(g, X, Y).
    # Leave downstream distributions and equations involving other draws outside.
    known = {
        rv: value
        for rv, value in bindings(fgraph)
        if (inputs := set(measurable_inputs([rv]))) and inputs.issubset(draws)
    }
    if not all(out in known for out in node.outputs):
        return None
    queries = [
        q
        for rv in (*known, *draws)
        for q, i in fgraph.clients[rv]
        if i == 0 and isinstance(q.op, AbstractLogprobQuery)
    ]

    def solve(branch):
        selected = dict(zip(node.outputs, branch, strict=True))
        values = {selected.get(rv, rv): value for rv, value in known.items()}
        if len(values) != len(known) or not set(draws).issubset(measurable_inputs(values)):
            return None
        requests = []
        for query in queries:
            rv, value = query.inputs
            requests.append(query.op(selected.get(rv, rv), value))
        # Bare outputs let the ordinary conditioning pass return recovered values.
        return rewrite_logprob_queries([*draws, *requests], values, **fgraph.logprob_kwargs)

    try:
        left = solve(branches[: node.op.n_outs])
        right = solve(branches[node.op.n_outs :])
    except NotImplementedError:
        return None
    if left is None or right is None or has_stochastic_ancestor([*left, *right]):
        return None
    targets = [*draws, *(q.outputs[0] for q in queries)]
    return dict(zip(targets, ifelse(cond, left, right), strict=True))


class MeasurableIfElse(MeasurableOp, IfElse):
    """IfElse with separate measure metadata for each output."""

    __props__ = (*IfElse.__props__, "output_supp_axes", "output_measure_kinds")

    def __init__(self, output_supp_axes, output_measure_kinds, **kwargs):
        super().__init__(n_outs=len(output_supp_axes), **kwargs)
        self.output_supp_axes = output_supp_axes
        self.output_measure_kinds = output_measure_kinds


@register_measurable_ir("mixture")
@node_rewriter([IfElse])
def find_measurable_ifelse_mixture(fgraph, node):
    if isinstance(node.op, MeasurableOp):
        return None

    cond, *branches = node.inputs
    if check_potential_measurability([cond]) or not all(
        isinstance(branch, TensorVariable) for branch in branches
    ):
        return None
    if len(filter_measurable_variables(branches)) != len(branches):
        return None

    n_outs = node.op.n_outs
    if has_shared_measurable_ancestors(branches[:n_outs]) or has_shared_measurable_ancestors(
        branches[n_outs:]
    ):
        return None

    branch_axes = tuple(map(get_support_axes, branches))
    if None in branch_axes:
        return None
    output_supp_axes = tuple(
        tuple(sorted(set(true) | set(false)))
        for true, false in zip(branch_axes[:n_outs], branch_axes[n_outs:], strict=True)
    )
    branch_kinds = tuple(map(get_measure_kind, branches))
    output_measure_kinds = tuple(
        true if true == false else MeasureKind.MIXED
        for true, false in zip(branch_kinds[:n_outs], branch_kinds[n_outs:], strict=True)
    )
    op = MeasurableIfElse(output_supp_axes, output_measure_kinds, name=node.op.name)
    return op(cond, *branches, return_list=True)


@register_logprob_query("mixture")
@query_rewriter(MeasurableSwitchMixture | MeasurableIfElse)
def measurable_conditional_mixture_query(query, expr, value):
    op, cond, *branches = expr.owner_op_and_inputs
    supp_axes = get_support_axes(expr)
    if supp_axes and not isinstance(query, LogprobQuery):
        return None

    if isinstance(op, MeasurableIfElse):
        index = expr.owner.outputs.index(expr)
        true_branch, false_branch = branches[index], branches[index + op.n_outs]
    else:
        true_branch, false_branch = branches

    query = type(query)(query.infer_result_type(expr, value, supp_axes))
    true_result = _mixture_branch_query(query, true_branch, value, supp_axes)
    false_result = _mixture_branch_query(query, false_branch, value, supp_axes)
    if isinstance(op, MeasurableIfElse):
        result = ifelse(cond, true_result, false_result)
    else:
        result = switch(pt.squeeze(cond, axis=supp_axes), true_result, false_result)
    if isinstance(query, LogprobQuery) and (name := expr.name or value.name):
        result.name = f"{name}_logprob"
    return result
