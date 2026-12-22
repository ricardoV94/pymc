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

from collections.abc import Callable, Iterable

from pytensor.graph import Apply, Op, Variable
from pytensor.graph.fg import FunctionGraph
from pytensor.graph.rewriting.basic import EquilibriumGraphRewriter
from pytensor.graph.traversal import ancestors, walk
from pytensor.tensor import TensorVariable
from pytensor.tensor.random.op import RNGConsumerOp
from pytensor.tensor.random.type import RandomType

from pymc.logprob.abstract import MeasurableOp
from pymc.pytensorf import expand_inner_graph


class ValuedRV(Op):
    """Keep an expression paired with its conditioning value during rewriting."""

    def make_node(self, rv, value):
        return Apply(self, [rv, value], [rv.type(name=rv.name)])

    def perform(self, node, inputs, outputs):
        raise NotImplementedError("Conditioning bindings must be removed before evaluation")

    def infer_shape(self, fgraph, node, input_shapes):
        return input_shapes[:1]


valued_rv = ValuedRV()


class ConditioningRewriter(EquilibriumGraphRewriter):
    """Derive graph bindings and substitute their values at consumer edges."""

    def __init__(
        self,
        *args,
        is_protected_edge: Callable[[tuple[Apply, int]], bool] | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.is_protected_edge = is_protected_edge

    @staticmethod
    def has_stochastic_ancestor(inputs: Iterable[Variable]) -> bool:
        return any(
            isinstance(var.owner_op, MeasurableOp | RNGConsumerOp)
            for var in walk(inputs, expand_inner_graph, bfs=False)
        )

    @staticmethod
    def compatible_value(var: Variable, value: Variable | None) -> TensorVariable | None:
        """Allow refining the static shape without changing rank or dtype."""
        if not isinstance(var, TensorVariable) or not isinstance(value, TensorVariable):
            return None
        if var.dtype != value.dtype or var.ndim != value.ndim:
            return None
        if any(
            a is not None and b is not None and a != b
            for a, b in zip(var.type.shape, value.type.shape, strict=True)
        ):
            return None
        return var.type.convert_variable(value)

    @staticmethod
    def is_binding_edge(edge):
        client, idx = edge
        return idx == 0 and isinstance(client.op, ValuedRV)

    @classmethod
    def conditioning_binding(cls, fgraph, var):
        """Find the graph output that pairs a conditioned expression with its value."""
        bindings = [edge[0] for edge in fgraph.clients.get(var, ()) if cls.is_binding_edge(edge)]
        if not bindings:
            return None
        binding, *aliases = bindings
        if any(alias.inputs[1] is not binding.inputs[1] for alias in aliases):
            raise NotImplementedError(f"Overlapping conditioning values determine {var}")
        return binding

    @classmethod
    def conditioning_value(cls, fgraph, var):
        """Return the known value for a tensor with a compatible shape and dtype."""
        binding = cls.conditioning_binding(fgraph, var)
        if binding is not None:
            return cls.compatible_value(var, binding.inputs[1])

    @classmethod
    def substitute_conditioned_value(
        cls, fgraph, var, value, *, is_protected_edge, reason, defining_edge=None
    ):
        if var in ancestors([value]):
            return False

        for edge in list(fgraph.clients.get(var, ())):
            if (
                edge != defining_edge
                and (is_protected_edge is None or not is_protected_edge(edge))
                and not cls.is_binding_edge(edge)
            ):
                client, idx = edge
                fgraph.change_node_input(client, idx, value, reason=reason, import_missing=True)
        return True

    @staticmethod
    def conditioning_bindings(fgraph):
        """Yield the binding nodes kept as temporary graph outputs."""
        return (out.owner for out in fgraph.outputs if isinstance(out.owner_op, ValuedRV))

    @classmethod
    def seed_conditioning(cls, fgraph, is_protected_edge):
        """Install each observed value in consumers of its expression."""
        for binding in cls.conditioning_bindings(fgraph):
            var, value = binding.inputs
            if not var.type.is_super(value.type):
                value = (
                    cls.compatible_value(var, value)
                    if isinstance(var, TensorVariable)
                    else var.type.convert_variable(value)
                )
            if value is not None and var.type.is_super(value.type):
                cls.substitute_conditioned_value(
                    fgraph,
                    var,
                    value,
                    is_protected_edge=is_protected_edge,
                    reason="seed_conditioning",
                )

    @staticmethod
    def discard_bindings(fgraph, *, keep_joint=False):
        for i in reversed(range(len(fgraph.outputs))):
            binding = fgraph.outputs[i]
            if not isinstance(binding.owner_op, ValuedRV):
                continue
            rv, _ = binding.owner.inputs
            # A joint distribution may need a sibling's value even when
            # the caller didn't request its logp factor.
            if keep_joint and isinstance(rv.owner_op, MeasurableOp):
                siblings = (out for out in rv.owner.outputs if out is not rv)
                if any(not isinstance(out.type, RandomType) for out in siblings):
                    continue
            fgraph.remove_output(i)

    def process_node(self, fgraph, node, node_rewriter, enforce_tracks=True):
        inverses = node_rewriter.transform(fgraph, node, enforce_tracks=enforce_tracks)
        if not inverses:
            return False

        candidates = [
            (inp, inverse)
            for inp, inverse in inverses.items()
            if self.conditioning_binding(fgraph, inp) is None
            and self.has_stochastic_ancestor([inp])
        ]
        changed = False
        for inp, inverse in candidates:
            compatible = self.compatible_value(inp, inverse)
            if compatible is None:
                continue
            if self.substitute_conditioned_value(
                fgraph,
                inp,
                compatible,
                is_protected_edge=self.is_protected_edge,
                reason=node_rewriter,
                defining_edge=(node, node.inputs.index(inp)),
            ):
                fgraph.add_output(valued_rv(inp, compatible), reason=node_rewriter)
                changed = True
        return changed

    def apply(self, fgraph: FunctionGraph, start_from=None):
        """Recover values and retain only bindings needed for joint dispatch."""
        bindings = list(self.conditioning_bindings(fgraph))
        if not bindings:
            return None

        try:
            if not any(
                self.node_tracker.get_trackers(var.owner_op)
                for var, _ in (binding.inputs for binding in bindings)
                if var.owner is not None
            ):
                return None

            retained = [
                var
                for var, _ in (binding.inputs for binding in bindings)
                if self.has_stochastic_ancestor([var])
            ]
            output_count = len(fgraph.outputs)
            profile = super().apply(fgraph, start_from=start_from)
            recovered = [out.owner.inputs[0] for out in fgraph.outputs[output_count:]]
            if recovered:
                for var in (*retained, *recovered):
                    if not self.has_stochastic_ancestor([var]):
                        raise NotImplementedError(
                            f"Overlapping conditioning values determine {var}"
                        )
            return profile
        finally:
            self.discard_bindings(fgraph, keep_joint=True)
