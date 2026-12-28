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
from pytensor.graph.basic import Variable
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.replace import graph_replace, vectorize_graph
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
    logprob_query,
)
from pymc.logprob.conditioning import (
    ConditioningRewriter,
    binding,
    bound_value,
    discard_bindings,
    seed_conditioning,
)
from pymc.logprob.utils import DiracDelta
from pymc.pytensorf import get_symbolic_rv_shapes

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

inversion_rewrites_db = EquilibriumDB(eq_rewriter_class=ConditioningRewriter)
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


def joint_query_input(fgraph, rv, node):
    """Return a value for this RV and the queries answered at that value."""
    target, value = node.inputs
    if isinstance(node.op, LogprobQuery):
        if rv is target:
            return value, [node]
        known = bound_value(fgraph, rv)
        if known is None or value is not bound_value(fgraph, target):
            return known, []
        # Queries at the same bound point can share one density calculation.
        return known, [
            q
            for q, i in fgraph.clients[rv]
            if i == 0 and isinstance(q.op, LogprobQuery) and q.inputs[1] is known
        ]

    # Split can join complete sets of CDF thresholds or quantile probabilities.
    queries = [q for q, i in fgraph.clients[rv] if i == 0 and type(q.op) is type(node.op)]
    if len(queries) != 1:
        return None, []
    return queries[0].inputs[1], queries


def joint_query_terms(fgraph, node, rule, **kwargs):
    """Call a probability rule with all the values it needs, in RV order."""
    rv, value = node.inputs
    rvs = [out for out in rv.owner.outputs if not isinstance(out.type, RandomType)]
    if len(rvs) == 1:
        term = rule(rv, value, **kwargs)
        return None if term is None else {node: term}

    requests = {}
    values = []
    for i, out in enumerate(rvs):
        point, queries = joint_query_input(fgraph, out, node)
        if point is None:
            return None
        values.append(point)
        requests.update(dict.fromkeys(queries, i))

    factors = rule(rvs[0], *values, **kwargs)
    if not isinstance(factors, tuple | list) or len(factors) != len(rvs):
        return None
    return {query: factors[i] for query, i in requests.items()}


@register_final_ir()
@node_rewriter([AbstractLogprobQuery])
def materialize_rv_queries(fgraph, node):
    rv, value = node.inputs
    if not isinstance(rv.owner_op, MeasurableOp):
        return None

    try:
        match node.op:
            case LogprobQuery():
                terms = joint_query_terms(fgraph, node, _logprob_helper, **fgraph.logprob_kwargs)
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

    return query_replacements(terms)


def query_replacements(terms):
    """Match the type promised by each query before replacing its result."""
    if terms is None:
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
    # Keep even constant observations symbolic, without replacing other uses
    # of the same variable in the distribution's parameters.
    value_inputs = {}
    for value in rv_values.values():
        if value in value_inputs:
            raise ValueError(
                f"Multiple random variables are bound to the same value variable {value}"
            )
        value_inputs[value] = value.type(name=value.name)

    outputs = list(queries)
    evaluations = []
    for i, query in enumerate(queries):
        if not isinstance(query.owner_op, AbstractLogprobQuery):
            continue
        op, rv, point = query.owner_op_and_inputs
        value = rv_values.get(rv, point) if isinstance(op, LogprobQuery) else point
        if value not in value_inputs:
            value_inputs[value] = value.type(name=value.name)
        if point is not value:
            # Derive the density with the same input used by inversion.
            point = pt.atleast_Nd(point, n=value.ndim)
            batch_ndim = point.ndim - value.ndim
            if point.type.broadcastable[batch_ndim:] != value.type.broadcastable:
                [shape] = get_symbolic_rv_shapes([rv])
                point = pt.broadcast_to(point, (*point.shape[:batch_ndim], *shape))
            evaluations.append((i, value_inputs[value], point))
            op = logprob_query
        outputs[i] = op(rv, value_inputs[value])
    outputs.extend(binding(rv, value_inputs[value]) for rv, value in rv_values.items())
    fgraph = FunctionGraph(outputs=outputs, copy_inputs=False, copy_orphans=False)
    fgraph.logprob_kwargs = kwargs
    if ir_rewriter is None:
        ir_rewriter = logprob_rewrites_db.query(logprob_rewrites_basic_query)

    seed_conditioning(fgraph)
    ir_rewriter.rewrite(fgraph)
    discard_bindings(fgraph)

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

    # Only the requested term sees the new point. All other consumers keep
    # using the observation, including those reached through an inverse.
    if evaluations:
        terms = list(fgraph.outputs)
        for i, value_input, point in evaluations:
            if point.ndim > value_input.ndim:
                terms[i] = vectorize_graph(terms[i], {value_input: point})
            else:
                terms[i] = graph_replace(terms[i], {value_input: point}, strict=False)
        fgraph = FunctionGraph(outputs=terms, clone=False)
    fgraph.replace_all(((inp, value) for value, inp in value_inputs.items()), import_missing=True)
    return fgraph.outputs


def cleanup_ir(vars: Sequence[Variable]) -> Sequence[Variable]:
    fgraph = FunctionGraph(outputs=vars, clone=False)
    ir_rewriter = logprob_rewrites_db.query(logprob_rewrites_cleanup_query)
    ir_rewriter.rewrite(fgraph)
    return fgraph.outputs
