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

from collections.abc import Sequence
from functools import partial, wraps

import numpy as np
import pytensor.tensor as pt

from pytensor.compile.mode import optdb
from pytensor.graph.basic import AtomicVariable, Variable, equal_computations
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import (
    GraphRewriter,
    SequentialGraphRewriter,
    node_rewriter,
    out2in,
)
from pytensor.graph.rewriting.db import (
    EquilibriumDB,
    LocalGroupDB,
    RewriteDatabaseQuery,
    SequenceDB,
    TopoDB,
)
from pytensor.graph.traversal import ancestors
from pytensor.tensor.basic import Alloc
from pytensor.tensor.elemwise import DimShuffle, Elemwise
from pytensor.tensor.random.rewriting import local_subtensor_rv_lift
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.rewriting.basic import register_canonicalize
from pytensor.tensor.rewriting.math import local_exp_over_1_plus_exp
from pytensor.tensor.rewriting.shape import ShapeOptimizer
from pytensor.tensor.subtensor import (
    AdvancedIncSubtensor,
    AdvancedSubtensor,
    IncSubtensor,
    Subtensor,
)
from pytensor.tensor.type import TensorType

from pymc.logprob.abstract import (
    AbstractLogprobQuery,
    ICDFQuery,
    LogCCDFQuery,
    LogCDFQuery,
    LogprobQuery,
    MeasurableOp,
    _icdf_helper,
    _logccdf_helper,
    _logcdf_helper,
    _logprob_helper,
)
from pymc.logprob.conditioning import ConditioningRewriter, valued_rv
from pymc.logprob.utils import DiracDelta

inc_subtensor_ops = (IncSubtensor, AdvancedIncSubtensor)
subtensor_ops = (AdvancedSubtensor, Subtensor)


def _register_logprob_rewrite(db, *tags, name=None):
    def register(rewrite):
        db.register(name or rewrite.__name__, rewrite, "basic", *tags)
        return rewrite

    return register


@register_canonicalize
@node_rewriter((Elemwise, Alloc, DimShuffle, *subtensor_ops))
def local_lift_DiracDelta(fgraph, node):
    r"""Lift basic `Op`\s through `DiracDelta`\s."""
    if len(node.outputs) > 1:
        return

    # Only handle scalar `Elemwise` `Op`s
    if isinstance(node.op, Elemwise) and len(node.inputs) != 1:
        return

    dd_inp = node.inputs[0]

    if dd_inp.owner is None or not isinstance(dd_inp.owner.op, DiracDelta):
        return

    dd_val = dd_inp.owner.inputs[0]

    new_value_node = node.op.make_node(dd_val, *node.inputs[1:])
    new_node = dd_inp.owner.op.make_node(new_value_node.outputs[0])
    return new_node.outputs


logprob_rewrites_basic_query = RewriteDatabaseQuery(include=["basic"])
logprob_rewrites_cleanup_query = RewriteDatabaseQuery(include=["cleanup"])


def is_query_target(edge):
    client, idx = edge
    return idx == 0 and isinstance(client.op, AbstractLogprobQuery)


def logprob_rewrite_failure(exc, pipeline, rewriter):
    """Propagate conditioning errors from the rewrite sequence."""
    if isinstance(rewriter, ConditioningRewriter):
        raise exc
    SequentialGraphRewriter.warn(exc, pipeline, rewriter)


logprob_rewrites_db = SequenceDB(failure_callback=logprob_rewrite_failure)
logprob_rewrites_db.name = "logprob_rewrites_db"

early_measurable_ir_rewrites_db = LocalGroupDB()
early_measurable_ir_rewrites_db.name = "early_measurable_rewrites_db"
logprob_rewrites_db.register(
    "early_ir_rewrites",
    TopoDB(
        early_measurable_ir_rewrites_db,
        order="in_to_out",
        ignore_newtrees=False,
        failure_callback=None,
    ),
    "basic",
    position=0,
)

# Attach ShapeFeature after `pre_lower_xtensor` (registered at position 0.1 in
# `pymc/dims/__init__.py`) so it never tracks shapes through xtensor wrappers,
# which would leak references to the underlying `RandomVariable`s into shape
# sub-graphs that no `lower_xtensor` round-trip can cancel.
logprob_rewrites_db.register(
    "ShapeOpt",
    ShapeOptimizer(),
    "basic",
    position=0.11,
)

# Introduce sigmoid. We do it before canonicalization so that useless mul are removed next
logprob_rewrites_db.register(
    "local_exp_over_1_plus_exp",
    out2in(local_exp_over_1_plus_exp),
    "basic",
    position=0.9,
)
# local_join_dims/local_split_dims are excluded so that JoinDims/SplitDims survive
# until the measurable rewrites (and their measurable subclasses survive after);
# non-measurable ones are still lowered to Reshape when the logp graph is compiled
CANONICALIZE_IR_QUERY_ARGS = (
    "+canonicalize",
    "-local_eager_useless_unbatched_blockwise",
    "-local_join_dims",
    "-local_split_dims",
)

logprob_rewrites_db.register(
    "pre-canonicalize",
    optdb.query(*CANONICALIZE_IR_QUERY_ARGS),
    "basic",
    position=1,
)

algebraic_rewrites_db = EquilibriumDB()
logprob_rewrites_db.register("algebraic_rewrites", algebraic_rewrites_db, "basic", position=1.1)
register_algebraic = partial(_register_logprob_rewrite, algebraic_rewrites_db)

inversion_rewrites_db = EquilibriumDB(
    eq_rewriter_class=partial(ConditioningRewriter, is_protected_edge=is_query_target)
)
logprob_rewrites_db.register("conditioning_inversion", inversion_rewrites_db, "basic", position=1.2)
register_inversion = partial(_register_logprob_rewrite, inversion_rewrites_db)

# These rewrites convert un-measurable variables into their measurable forms,
# but they need to be reapplied, because some of the measurable forms require
# their inputs to be measurable.
measurable_ir_rewrites_db = EquilibriumDB()
measurable_ir_rewrites_db.name = "measurable_ir_rewrites_db"
register_measurable_ir = partial(_register_logprob_rewrite, measurable_ir_rewrites_db)

logprob_rewrites_db.register(
    "measurable_ir_rewrites",
    measurable_ir_rewrites_db,
    "basic",
    position=2,
)

# These rewrites push random/measurable variables "down", making them closer to
# (or eventually) the graph outputs.  Often this is done by lifting other `Op`s
# "up" through the random/measurable variables and into their inputs.
measurable_ir_rewrites_db.register("subtensor_lift", local_subtensor_rv_lift, "basic")

# These rewrites are used to introduce specialized operations with better logprob graphs
specialization_ir_rewrites_db = EquilibriumDB()
specialization_ir_rewrites_db.name = "specialization_ir_rewrites_db"
logprob_rewrites_db.register(
    "specialization_ir_rewrites_db",
    specialization_ir_rewrites_db,
    "basic",
    position=3,
)


logprob_rewrites_db.register(
    "post-canonicalize",
    optdb.query(*CANONICALIZE_IR_QUERY_ARGS),
    "basic",
    position=4,
)

logprob_query_rewrites_db = EquilibriumDB()
logprob_rewrites_db.register("logprob_queries", logprob_query_rewrites_db, "basic", position=4.5)
register_logprob_query = partial(_register_logprob_rewrite, logprob_query_rewrites_db)


def query_rewriter(op_type, *query_types):
    """Match a probability query by the Op that produced its expression.

    The rule takes (query, expr, value) and returns a replacement variable or
    None. Omitting query types applies the rule to all probability queries.
    Use node_rewriter directly for rules that need the full graph.
    """

    def decorate(rule):
        @node_rewriter(query_types or (AbstractLogprobQuery,))
        @wraps(rule)
        def rewrite(fgraph, node):
            expr, value = node.inputs
            if not isinstance(expr.owner_op, op_type):
                return None
            result = rule(node.op, expr, value)
            return None if result is None else [result]

        return rewrite

    return decorate


@register_logprob_query()
@query_rewriter(DiracDelta, LogprobQuery)
def dirac_delta_logprob_query(query, expr, value):
    """Resolve point-mass queries before the final pass removes their wrappers."""
    op, point = expr.owner_op_and_inputs
    value, point = pt.broadcast_arrays(value, point)
    logp = pt.switch(pt.isclose(value, point, rtol=op.rtol, atol=op.atol), 0.0, -np.inf)
    if (result_type := query.result_type) is not None:
        logp = result_type.filter_variable(logp.astype(result_type.dtype))
    return logp


# Rewrites that materialize queries and remove IR Ops
final_ir_rewrites_db = LocalGroupDB()
final_ir_rewrites_db.name = "final_ir_rewrites_db"
register_final_ir = partial(_register_logprob_rewrite, final_ir_rewrites_db)
logprob_rewrites_db.register(
    "final_ir_rewrites",
    TopoDB(final_ir_rewrites_db, order="in_to_out", ignore_newtrees=True, failure_callback=None),
    "basic",
    "cleanup",
    position=5,
)


def _joint_logprob(fgraph, outputs):
    """Call the joint logp once per point and select the requested factors."""
    clients = [
        [
            client
            for client, index in fgraph.clients[out]
            if index == 0 and isinstance(client.op, LogprobQuery)
        ]
        for out in outputs
    ]
    # One query per output can define a joint point even if the queries
    # reached the producer through different rewrites. Never pair multiple
    # inverse branches by their order in the client lists.
    if all(len(queries) == 1 for queries in clients):
        values = [query.inputs[1] for [query] in clients]
    else:
        values = [None] * len(outputs)

    for i, out in enumerate(outputs):
        binding = ConditioningRewriter.conditioning_binding(fgraph, out)
        if binding is None:
            continue
        known = binding.inputs[1]
        # Inversion and the query rewrite can independently build log(u)
        # for the same observation exp(x) = u.
        if values[i] is None or (
            values[i] is not known and not equal_computations([values[i]], [known])
        ):
            values[i] = known

    point = tuple(values)
    groups = {}
    for i, queries in enumerate(clients):
        for query in queries:
            # A request overrides its own coordinate only.
            value = query.inputs[1]
            at = point if value is point[i] else (*point[:i], value, *point[i + 1 :])
            if None in at:
                return None
            groups.setdefault(at, []).append((i, query))

    terms = {}
    for point, requests in groups.items():
        factors = _logprob_helper(outputs[0], *point, **fgraph.logprob_kwargs)
        if not isinstance(factors, tuple | list) or len(factors) != len(outputs):
            return None
        for i, query in requests:
            terms[query] = factors[i]
    return terms


@register_final_ir()
@node_rewriter([AbstractLogprobQuery])
def materialize_rv_queries(fgraph, node):
    rv, value = node.inputs
    if not isinstance(rv.owner_op, MeasurableOp):
        return None

    try:
        match node.op:
            case LogprobQuery():
                outputs = [out for out in rv.owner.outputs if not isinstance(out.type, RandomType)]
                if len(outputs) > 1:
                    terms = _joint_logprob(fgraph, outputs)
                    if terms is None:
                        return None
                else:
                    terms = {node: _logprob_helper(rv, value, **fgraph.logprob_kwargs)}
            case LogCDFQuery():
                terms = {node: _logcdf_helper(rv, value)}
            case LogCCDFQuery():
                terms = {node: _logccdf_helper(rv, value)}
            case ICDFQuery():
                terms = {node: _icdf_helper(rv, value)}
            case _:
                return None
    except NotImplementedError:
        return None

    replacements = {}
    for query, term in terms.items():
        if isinstance(term, tuple | list):
            return None
        [output] = query.outputs
        if isinstance(query.op.result_type, TensorType):
            term = output.type.filter_variable(term.astype(output.dtype))
        elif not output.type.is_super(term.type):
            return None
        replacements[output] = term
    return replacements


@register_final_ir("cleanup")
@node_rewriter([DiracDelta])
def remove_DiracDelta(fgraph, node):
    r"""Remove `DiracDelta`\s."""
    dd_val = node.inputs[0]
    return [dd_val]


def rewrite_logprob_queries(
    queries: Sequence[Variable],
    rv_values: dict[Variable, Variable],
    ir_rewriter: GraphRewriter | None = None,
    raise_unsolved_queries: bool = True,
    **kwargs,
) -> list[Variable]:
    """Rewrite probability queries and restore their supplied value graphs."""
    query_nodes = [var.owner for var in queries if isinstance(var.owner_op, AbstractLogprobQuery)]
    # Temporary outputs carry each observation through normalization and inversion.
    outputs = [*queries, *(valued_rv(rv, value) for rv, value in rv_values.items())]
    cloned_values = {}
    for value in rv_values.values():
        if value in cloned_values:
            raise ValueError(
                f"Multiple random variables are bound to the same value variable {value}"
            )
        cloned_values[value] = value.clone()
    for node in query_nodes:
        value = node.inputs[1]
        if value not in cloned_values:
            cloned_values[value] = value.clone()
    memo = cloned_values.copy()
    inputs = [
        var
        for var in ancestors(outputs, blockers=cloned_values)
        if not isinstance(var, AtomicVariable) and (var.owner is None or var in cloned_values)
    ]
    fgraph = FunctionGraph(inputs, outputs, copy_inputs=False, copy_orphans=False, memo=memo)
    fgraph.logprob_kwargs = kwargs
    if ir_rewriter is None:
        ir_rewriter = logprob_rewrites_db.query(logprob_rewrites_basic_query)

    if rv_values:
        ConditioningRewriter.seed_conditioning(fgraph, is_query_target)
    ir_rewriter.rewrite(fgraph)
    if rv_values:
        # Drop joint values and any bindings left by a custom rewriter.
        ConditioningRewriter.discard_bindings(fgraph)

    if raise_unsolved_queries:
        for node in fgraph.toposort():
            if not isinstance(node.op, AbstractLogprobQuery):
                continue
            rv, value = node.inputs
            if isinstance(node.op, LogprobQuery):
                raise NotImplementedError(
                    f"Logprob method not implemented for {rv.owner_op}. "
                    f"The logprob terms of the following value variables could not be derived: {{{value}}}"
                )
            measure = (
                "Inverse CDF"
                if isinstance(node.op, ICDFQuery)
                else type(node.op).__name__.removesuffix("Query")
            )
            raise NotImplementedError(f"{measure} method not implemented for {rv.owner_op}")

    fgraph.replace_all(
        ((clone, value) for value, clone in cloned_values.items()), import_missing=True
    )
    return fgraph.outputs


def cleanup_ir(vars: Sequence[Variable]) -> Sequence[Variable]:
    fgraph = FunctionGraph(outputs=vars, clone=False)
    ir_rewriter = logprob_rewrites_db.query(logprob_rewrites_cleanup_query)
    ir_rewriter.rewrite(fgraph)
    return fgraph.outputs
