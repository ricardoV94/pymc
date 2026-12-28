# What a logprob rewrite has to know

Start with `S = stack([X + Z, X])`. Scoring `S` at `[3, 1]` requires using
`X = 1` inside the calculation. Whether a separate `Normal(X, 1)` should also
see that 1 depends on **why we supplied the value**.

This is a set of design cases for PyMC. The examples describe the desired
probability calculation, including cases a rewrite should decline. The
[implementation guide](docs/source/contributing/logprob.md) describes the pipeline.

| Case | What makes it hard |
|---|---|
| [Join and MakeVector](#join-and-makevector) | One evaluation can require several values to be known together. Another evaluation needs its own values. |
| [Dependence on an inverse](#dependence-on-an-inverse) | A known value must reach other consumers while its own density remains derivable. |
| [Split and partial observation](#split-and-partial-observation) | Several expressions determine one draw. Knowing the draw leaves a choice about how to return its score. |
| [IfElse](#ifelse) | A binding outside the conditional can help solve both branches. A value recovered in only one branch has limited scope. |
| [Many-to-one transforms](#many-to-one-transforms) | `abs`, square and `cosh` leave one unknown sign shared by all children of the original draw. |
| [Scan](#scan) | Values at one step can become inputs at later steps. |
| [Other cases](#other-cases) | Repeated draws, event dimensions, mixed measures, selection and marginalization. |

## What is given and what is asked

A **binding** says which value an expression has in this calculation.
A **query** asks for a log density, log mass, log CDF, log survival probability
or quantile.

Consider two pieces `L, R` of a single event. Suppose the distribution
requires both pieces to score it.

| Given | Asked | Required behavior |
|---|---|---|
| `L = l, R = r` | Just the term for `L` | Evaluate at `(l, r)` and select that term. |
| Same bindings | Probe `L` at `u` and `R` at `v` independently | Use `(u, r)` and `(l, v)`. Other consumers still see `l, r`. |
| Only `L = l` | The term for `L`, plus a probe of `R` at `v` | The probe supplies no missing binding. Decline the first request if it needs `r`. |
| Only `L = l` | The marginal density of `L` | Derive the marginal law or integrate out `R`. This is a different request. |

Adding, removing or reordering independent queries should leave an existing
answer unchanged. Other observations can legitimately change it.

## Join and MakeVector

Here `stack` covers scalar `MakeVector` and tensor stacks built with `Join`.
Assume independent continuous draws unless a dependency is shown.
Write `lp(X, x)` for the log density of `X` at `x`.

### Who gets to use the inverse?

```python
S = stack([X + Z, X])
C = Normal(X, 1)
D = Normal(Z, 1)
```

The second entry of `S` determines `X`, which lets us recover `Z` from the
first. We use this inverse for two different purposes.

**Inverting for a query.** To score `S` at `[s, t]`, use `X = t` and
`Z = s - t` within that calculation. The absolute Jacobian determinant is
one, so the stack has one joint logp, `lp(Z, s - t) + lp(X, t)`. We can
derive this expression symbolically before anyone supplies a point.

**Inverting for consumers of the recovered draws.** Observing `S = [3, 1]`
gives `X = 1` and `Z = 2`. Neither `C` nor `D` takes `S` as an input, yet
both need the recovered values, even if nobody asks for the logp of `S`.

| Observation | Logp query on `S` | Draws used to score `S` | Means of `C` and `D` |
|---|---|---|---|
| None | At `[2, 4]` | `X = 4, Z = -2` | Both unknown |
| `[3, 1]` | None | No score requested | `1, 2` |
| `[3, 1]` | At `[3, 1]` | `X = 1, Z = 2` | `1, 2` |
| `[3, 1]` | At `[2, 4]` | `X = 4, Z = -2` | `1, 2` |

The subtlety is that `X + Z` and `C` both consume `X`. In the last row,
the first entry of the stack needs `X = 4` to score `Z`, while `C` needs
`X = 1`. Substituting either value everywhere breaks one calculation.
Scoring at the observed point hides that distinction.

### How much work belongs inside the stack?

On `main` at `4ad59ad26`, `assume_valued_outputs` already runs an inner rewrite
with dummy values. `find_measurable_stacks` protects the resulting components
with `PromisedValuedRV`. The logp methods later substitute component values
in the derived terms.

On this branch, [`rewrite_logprob_queries`](pymc/logprob/rewriting.py)
gives the binding and the logp query the same fresh symbolic input.
For example, if we observe `T = exp(S)` at `t`, inversion expresses
`X` as `log(t_)[1]` in terms of that input `t_`. To score `T` at `u`,
we substitute `u` for `t_` in the finished logp of `T` alone. The logp
of `C` still uses `t`. This works even when the query for `S` only
appears after inversion.

### Where did the conditioning value come from?

After inversion these two stacks can both look like independent draws.
The source of the recovered value determines which queries are valid.

| Stack | What determines `X`? | Logp | Componentwise logCDF |
|---|---|---|---|
| `stack([X + Y, X + Z])` | A separate observation `exp(X) = w` | Two terms given `X = log(w)` | Valid |
| `stack([X + Z, X])` | The second entry of the stack | One joint term | Declined |

The stack keeps its binding through recognition. If an entry uses the
stack's value through another entry, the stack axis belongs to the event,
as it does for a cumulative sum. A nested stack may use its own slice
without coupling it to the other entries.

When the entries still depend on each other, the stack itself tells them
that all their values will be available together. For example, `X + Z`
can be scored once the second entry supplies `X`. The stack can make this
assumption before it knows whether a query will arrive through `exp`, a
branch of `IfElse`, or directly.

[`find_dependent_stacks`](pymc/logprob/tensor.py) checks this with a
symbolic binding in a temporary graph. It keeps the original calculation
in a PyTensor `OpFromGraph` with the draws as explicit inputs. That lets
other expressions see which draws they share. A logp query runs the
local calculation at the requested point. Only an observation can supply
values to consumers outside the stack.

Consider observing `exp(W) = w` alongside the stack. If `X ~ Normal(W, 1)`,
the mean should stay connected to the outer `W` so it can become `log(w)`.
If instead the stack is `[X + Z + W, X]`, the equation for `W` is needed
inside the temporary graph to recover `Z = s - t - log(w)`. Both cases
should work at every evaluation point.

These are further design cases, including some the prototype cannot solve.

| Expression | Demand |
|---|---|
| `stack([X, Y])`, with `Y ~ Normal(X, 1)` | Use the supplied value of `X` in the mean of `Y`, in either stack order. |
| `stack([X, 0, Z])` | Check the deterministic entry. An inconsistent point has logp `-inf`. |
| `stack([X, X])` or `stack([X, exp(X)])` | The joint lives on a lower-dimensional set. Counting two ordinary densities double-counts the draw. |
| `stack([X + Z, X - Z])` | Neither equation alone starts a local inversion. Together they give `X = (s+t)/2`, `Z = (s-t)/2` and a log Jacobian of `-log(2)`. A block solve would be needed. |
| `join([L, R])` with pieces of one multivariate draw | Preserve their common producer. Rejoining in the original order should recover the original joint score. |
| Concatenate along a batch axis versus an event axis | Preserve the batch axis in the terms. Combine contributions along an event axis removed by the density. Keep extra evaluation axes in front. |

A stacked **CDF** raises a different question. For this example the joint
event is `X + Z <= s, X <= t`. Plugging in `X = t` would change the event.
Distinguish componentwise CDFs, sequential conditional CDFs and a joint CDF.

## Dependence on an inverse

```python
A = exp(X)
B = Normal(A, 1)
C = Normal(X, 1)
```

Given `A = a > 0`, the means of `B` and `C` are `a` and `log(a)`.
This holds even if we only ask for the term for `C`. The term for `A` is
`lp(X, log(a)) - log(a)`. Only that term gets the Jacobian. Replacing
the input to the defining exponential would erase the distribution needed
to score it.

For `A = X**3`, the real cube root also recovers a unique `X`, even for
negative values.
[Conditioning](pymc/logprob/conditioning.py) and [density rewrites](pymc/logprob/transforms.py)
can use the same inverse formula.

For a sequential quantile calculation, `x = icdf(X, u)` can explicitly
supply the mean of `Normal(x, 1)`. The probability `u` cannot. Substitution
must leave the expression that computes `x` intact to avoid a cycle.

## Split and partial observation

```python
U = Normal(0, 1, size=5)
X = 2 * U + 1
L, R = split(X, [2, 3])
A = exp(L)
B = sinh(2 * R + 1)
C = Normal(X, 1)
D = Normal(R, 1)
E = Normal(U, 1)
```

Given `A = a` and `B = b`, recover `l = log(a)` and
`r = (asinh(b) - 1) / 2`. Then `x = join([l, r])` and `u = (x - 1) / 2`.
The three downstream means must be the same whether we ask for those
terms alone or also score `A` and `B`. The two inverse chains can reach
the split at different times. The sizes and piece order come from the split.

**Which term gets the score?** Independent scalar draws let us split the
elementwise logps. Splitting one Dirichlet vector still gives one joint
logp. The [prototype](pymc/logprob/tensor.py) allocates that score in
proportion to piece lengths. [PartialObservedRV](pymc/distributions/distribution.py)
uses another convention for a mask cutting through an event. It returns
the full score on the observed side and an empty term on the missing side.
Both conventions preserve the sum. They give different meanings to a
request for a single term.

**What if a piece is missing?** Independent batch entries may permit
slicing the distribution. A correlated event requires a marginal law
unless another observation determines the missing part. Even a partially
observed event can determine some inputs through support constraints,
such as the last entry of a simplex.

## IfElse

Take a scalar selector `g` whose value is known at evaluation time.

```python
A = ifelse(g, X, Y)
B = X + Y
D = Y + Z
C = Normal(Z, 1)
```

| Observations | True branch | False branch |
|---|---|---|
| `A = a` | `X = a` | `Y = a` |
| Also `B = b` | `Y = b - a` | `X = b - a` |
| Also `D = d` | `Z = d - (b - a)` | `Z = d - a` |

The equation for `B` lives outside the conditional but helps solve each
branch. Once both branches have determined `Y`, the outer graph can use
`ifelse(g, b - a, a)`. It can handle `D` and `C` once. The terms for `A`
and `B` must also follow their respective branches.

The [prototype](pymc/logprob/mixture.py) runs ordinary rewrites in two
temporary graphs. It takes along bindings involving only the draws it finds
in the conditional. It currently requires both arms to recover all those
draws. Two cases distinguish possible extensions.

* **Partial recovery.** Observe `ifelse(g, stack([X, Y]), stack([Z, X]))`
  at `[a, b]`. Both arms determine `X`, so a child of `X` could use
  `ifelse(g, a, b)`. Each of `Y` and `Z` is known in only one arm.
* **A missing distribution.** Observe `ifelse(g, X, W) = a` with independent
  standard normals and ask for the density of `C ~ Normal(X, 1)` given
  only `a, g`. The true arm gives `Normal(a, 1)`. The false arm needs
  `Normal(0, sqrt(2))` after integrating over `X`. A conditional graph
  allowed to retain `X` has a weaker contract.

### Join, Split and IfElse together

Let `L, R` be the two scalar entries of a draw `X`. Observe this pair at
`[a, b]` and ask for the mean of a child of `X`.

```python
A = ifelse(g, stack([exp(L), L + R]), stack([R + 2*L, sinh(L)]))
```

| Branch | Recovered `L` | Recovered `R` | Log Jacobian if scoring `A` |
|---|---|---|---|
| True, for `a > 0` | `log(a)` | `b - L` | `-log(a)` |
| False | `asinh(b)` | `a - 2*L` | `-log(1 + b**2) / 2` |

The second branch solves the second entry first. Both rejoin in `[L, R]`
order. A value from an inactive branch must never complete a different
joint density. For example, if `L, R` are pieces of a Dirichlet draw and
`A = ifelse(g, L, W)`, an observation of independent `W` on the false
arm provides no information about `L` for scoring `R`.

## Many-to-one transforms

For a continuous scalar `X` that can take either sign, observing `A = a`
in each example below determines `r = abs(X)`. Both `X = r` and `X = -r`
can give the same observation. Squaring or taking `cosh` of the magnitude
changes the density calculation but leaves the same sign ambiguity.

| Expression | Observation | Recovered magnitude `r` | Log Jacobian `log_jac` for either branch |
|---|---|---|---|
| `A = abs(X)` | `a > 0` | `a` | `0` |
| `A = X**2` | `a > 0` | `sqrt(a)` | `-log(2 * r)` |
| `A = cosh(X)` | `a > 1` | `arccosh(a)` | `-log(sinh(r))` |

A child of `A` simply uses `a`. Now add two conditionally independent
children of **X**.

```python
B = Normal(X, 1)
C = Normal(X, 1)

def branch(x):
    return lp(X, x) + lp(Normal(x, 1), b) + lp(Normal(x, 1), c)

joint = logaddexp(branch(r), branch(-r)) + log_jac
```

There is **one sign for both children**. Mixing each child separately
would admit impossible combinations of signs. For the conditional density
of the children given `a`, subtract `logaddexp(lp(X, r), lp(X, -r)) + log_jac`.
Returning separate terms for the children would require a factorization,
for example updating the sign weights after observing the first child.

A known selector chooses a branch. A hidden sign requires summing over
branches. For a vector, independent signs can be handled elementwise only
when the relevant law and downstream likelihoods factorize accordingly.
The prototype handles the scalar density change of variables. Joint
elimination of hidden signs is open.

## Scan

```python
X[t] = Normal(rho * X[t-1], 1)
Y[t] = Normal(X[t], sigma)
```

With a known initial state and both paths supplied, scoring only `Y`
still requires `X[t]` at every step. Scoring `X` also requires the
previous value. A supplied history buffer and a path with the initial
steps sliced off must agree on which steps contribute densities.

[Scan](pymc/logprob/scan.py) has a real recurrence. The inner graph handles
the dependencies within one step. The outer rewrite aligns sequences,
initial taps and carried state, and keeps only requested terms. A latent
path with only `Y` observed would require filtering or another marginal
calculation. A batch of independent candidate paths adds a separate axis
that must stay distinct from time.

## Other cases

| Case | What a rewrite has to preserve |
|---|---|
| [Indexing and mixtures](pymc/logprob/mixture.py) | A known index selects a component. An unknown random index can require a mixture. Repeating an index can select the same draw twice. |
| [Broadcast and repetition](pymc/logprob/tensor.py) | Broadcasting one scalar draw to five entries requires agreement and one score. Five independent draws with a shared mean give five scores. |
| [Clip, rounding and comparisons](pymc/logprob/censoring.py) | An interior clipped value identifies the input. An endpoint gives a tail event. Two clips of one draw constrain the same input. Rounding gives an interval. A CDF threshold binds nothing. |
| [Truncation](pymc/distributions/truncated.py) | For inclusive bounds the normalizer is `P(X <= U) - P(X < L)`. A float cast of an integer draw can still have mass at `L`. |
| [Switch on the draw](pymc/logprob/switch.py) | For `switch(X > 0, X, k*X)`, check the predicate at each candidate inverse. Positive `k` separates the ranges. Negative `k` makes them overlap. |
| [Sum](pymc/logprob/arithmetic.py) and [order statistics](pymc/logprob/order.py) | The sum of independent normals has a known law. So does the maximum of iid draws with a known CDF. Neither generally recovers all inputs. A joint request involving one input must preserve its dependence. |
| [Matrix products](pymc/logprob/linalg.py) and [cumulative sums](pymc/logprob/cumsum.py) | An invertible left multiplier contributes one inverse log determinant per column. A cumulative sum recovers increments with unit determinant. Both can turn batch axes into event axes. |
| [Reshape, dimension shuffle](pymc/logprob/tensor.py) and [named dimensions](pymc/dims/distributions/core.py) | Track which axes belong to one event through permutations, grouping and name alignment. Resolving sizes must avoid evaluating random draws. |
| [Checks](pymc/logprob/checks.py) and [value transforms](pymc/logprob/basic.py) | Preserve shape and parameter checks. Keep Jacobians from the generative graph separate from the optional Jacobians of sampler transforms. |

## Questions for a proposed rewrite

1. Which values can it recover if the caller requests **no** density for this expression?
2. Which of those values can leave the local calculation? What happens at a second evaluation point?
3. Can it score a subset with all values supplied? What changes if a value is genuinely missing?
4. Which axes and which Jacobians belong to each returned term? Does their sum score each draw once?
5. When the rule cannot justify a result, can it decline before it changes the meaning of another request?
