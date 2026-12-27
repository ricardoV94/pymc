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
"""Recover conditioning values on the ordinary tensor graph."""

from collections.abc import Iterable
from functools import wraps

from pytensor.graph import Apply, Op, Variable
from pytensor.graph.rewriting.basic import EquilibriumGraphRewriter, node_rewriter
from pytensor.graph.traversal import ancestors, walk
from pytensor.scan.op import Scan
from pytensor.tensor import TensorVariable
from pytensor.tensor.random.op import RNGConsumerOp
from pytensor.tensor.random.type import RandomType
from pytensor.tensor.subtensor import Subtensor
from pytensor.tensor.type_other import none_type_t

from pymc.logprob.abstract import AbstractLogprobQuery, MeasurableOp
from pymc.logprob.utils import measurable_inputs
from pymc.pytensorf import expand_inner_graph


def has_stochastic_ancestor(inputs: Iterable[Variable]) -> bool:
    return any(
        isinstance(var.owner_op, MeasurableOp | RNGConsumerOp)
        for var in walk(inputs, expand_inner_graph, bfs=False)
    )


def compatible_value(var, value):
    """Allow refining the static shape without changing rank or dtype."""
    if value is None or var.type.is_super(value.type):
        return value
    if isinstance(var, TensorVariable):
        if (
            not isinstance(value, TensorVariable)
            or var.dtype != value.dtype
            or var.ndim != value.ndim
        ):
            return None
        if any(
            a is not None and b is not None and a != b
            for a, b in zip(var.type.shape, value.type.shape, strict=True)
        ):
            return None
    return var.type.convert_variable(value)


class Binding(Op):
    """Pair an expression with its known value as a temporary graph output."""

    def make_node(self, rv, value):
        return Apply(self, [rv, value], [none_type_t()])

    def perform(self, node, inputs, outputs):
        raise NotImplementedError("Bindings must be removed before evaluation")


binding = Binding()


def bindings(fgraph):
    return (out.owner.inputs for out in fgraph.outputs if isinstance(out.owner_op, Binding))


def bindings_for_draws(fgraph, draws):
    """Include equations on these draws and leave downstream distributions outside."""
    return {
        rv: value
        for rv, value in bindings(fgraph)
        if (inputs := set(measurable_inputs([rv]))) and inputs.issubset(draws)
    }


def bound_value(fgraph, var):
    value = None
    for client, i in fgraph.clients.get(var, ()):
        if i == 0 and isinstance(client.op, Binding):
            if value is not None and value is not client.inputs[1]:
                raise NotImplementedError(f"Overlapping conditioning values determine {var}")
            value = client.inputs[1]
    return value


def discard_bindings(fgraph, *, keep_joint=False):
    for i in reversed(range(len(fgraph.outputs))):
        out = fgraph.outputs[i]
        if not isinstance(out.owner_op, Binding):
            continue
        rv, _ = out.owner.inputs
        if keep_joint and rv.owner:
            if any(x is not rv and not isinstance(x.type, RandomType) for x in rv.owner.outputs):
                continue
            # Recurrent Scan sequences are usually bound after slicing off the initial state.
            if isinstance(rv.owner_op, Subtensor) and isinstance(rv.owner.inputs[0].owner_op, Scan):
                continue
        fgraph.remove_output(i)


def substitute(fgraph, var, value, *, reason, source=None):
    """Leave the draw reachable from queries and the Op we just inverted."""
    if var in ancestors([value]):
        return False
    for client, i in list(fgraph.clients[var]):
        if client is source:
            continue
        if i == 0 and isinstance(client.op, Binding | AbstractLogprobQuery):
            continue
        fgraph.change_node_input(client, i, value, reason=reason, import_missing=True)
    return True


def seed_conditioning(fgraph):
    for var, value in bindings(fgraph):
        value = compatible_value(var, value)
        if value is not None:
            substitute(fgraph, var, value, reason="seed_conditioning")


def inversion_rewriter(ops):
    """Match an Op with known outputs and recover the values of its inputs."""

    def decorate(rule):
        @node_rewriter(ops)
        @wraps(rule)
        def rewrite(fgraph, node):
            values = [compatible_value(out, bound_value(fgraph, out)) for out in node.outputs]
            if None in values:
                return None
            return rule(node, *values)

        return rewrite

    return decorate


class ConditioningRewriter(EquilibriumGraphRewriter):
    """Apply local inverses until no more inputs can be recovered."""

    def process_node(self, fgraph, node, node_rewriter, enforce_tracks=True):
        inverses = node_rewriter.transform(fgraph, node, enforce_tracks=enforce_tracks)
        if not inverses:
            return False

        candidates = [
            (inp, inverse)
            for inp, inverse in inverses.items()
            if bound_value(fgraph, inp) is None and has_stochastic_ancestor([inp])
        ]
        changed = False
        for inp, inverse in candidates:
            value = compatible_value(inp, inverse)
            if value is not None and substitute(
                fgraph, inp, value, reason=node_rewriter, source=node
            ):
                fgraph.add_output(binding(inp, value), reason=node_rewriter)
                changed = True
        return changed

    def apply(self, fgraph, start_from=None):
        observed = [var for var, _ in bindings(fgraph)]
        if not observed:
            return None
        profile = None
        if any(self.node_tracker.get_trackers(var.owner_op) for var in observed if var.owner):
            stochastic = [var for var in observed if has_stochastic_ancestor([var])]
            profile = super().apply(fgraph, start_from=start_from)
            recovered = [var for var, _ in bindings(fgraph)][len(observed) :]
            if recovered:
                for var in (*stochastic, *recovered):
                    if not has_stochastic_ancestor([var]):
                        raise NotImplementedError(
                            f"Overlapping conditioning values determine {var}"
                        )

        discard_bindings(fgraph, keep_joint=True)
        return profile
