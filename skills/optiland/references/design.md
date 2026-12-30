# From requirements to a lens

Every snippet in this file runs in order, top to bottom.

Use this when the user states what a lens must achieve (focal length, F-number,
field, MTF, spot size, length) and wants a lens that does it, or wants to know
whether a lens does. All names here are experimental.

## Write the requirements down

```python
from optiland.design import LensSpec, metric_registry

spec = LensSpec(efl=52, fno=5.2, hfov=20, max_ttl=70)  # mm, -, degrees, mm
spec.require("rms_spot_um", max=30)

for metric in metric_registry:
    print(metric.name, f"[{metric.unit}]", metric.description)
```

- `hfov` is the **half** field of view. A metric's name ends in its unit, if it has one.
- `require("mtf", min=0.3, frequency=50)` needs a frequency in cycles/mm. MTF
  is monochromatic: `wavelength="all"` makes every wavelength pass on its own.
- Do not invent requirements. If the user did not give a limit, ask, or say
  which one you assumed.

## Judge a lens

```python
from optiland.samples.objectives import CookeTriplet

lens = CookeTriplet()
report = spec.evaluate(lens)  # does not change the lens
print(report)

print(report.passed)
print(report.worst.requirement.metric, report.worst.margin, report.worst.unit)
```

`report.passed` is the verdict. A negative margin is a violation. A result with
status `ERROR` could not be measured, and the lens has then not passed.

The aperture, fields and wavelengths of the lens count. Set them before you
judge a lens; no optimizer changes them.

## Optimize towards the requirements

```python
import copy

from optiland.optimization import minimize

better = copy.deepcopy(lens)
result = minimize(spec.problem(better), maxiter=80)
print(result.stop_reason)

report = spec.evaluate(better)
print(report)
```

- This is a local search over radii and thicknesses. Glasses stay.
- `spec.problem` warns about requirements that it cannot optimize. They are
  still judged.
- A low merit is not a verdict. Always evaluate afterwards.
- MTF requirements are slow to optimize. Reach a small spot first, then add
  them.

## Search for a lens

`explore` generates lenses with the optional `protolens` package
(`pip install "optiland[design]"`), optimizes and ranks them. With `starts` it
uses lenses you have, and needs no extra package.

```python
from optiland.design import ExploreOptions, explore

found = explore(spec, ExploreOptions(maxiter=30), starts=[better])
print(found.passed)
print(found.summary())
print(found.best.report)
```

**Often no candidate meets a demanding spec.** That is a normal result and not
an error: `found.passed` is False, and the best report shows what is missing.
Tell the user so. Then try more candidates (`n`), more elements
(`n_elements`), or ask which requirement may be relaxed.

## Check it as built

`as_built(spec, tolerancing)` estimates which fraction of built lenses meets the
spec. Set up the `Tolerancing` as in `references/tolerancing.md`; the operands come
from the spec. Report `not_tested` with the yield: it lists the requirements that the
yield says nothing about.

## With the MCP server

The same steps are tools: `list_metrics`, `load_lens`, `evaluate_spec`,
`optimize`, `explore`, `render`, `save_lens`. The spec is the JSON form,
`spec.to_dict()`:

```python
import json

print(json.dumps(spec.to_dict(), indent=2))
```

- Every tool that changes a lens returns a new handle. The old lens stays, so
  compare the two and go back if the new one is worse.
- Read `passed` and `message` of the result. A finished call is not a lens that
  meets the spec.
- `stopped_by` names a limit that ended the search. Call `optimize` again on the
  new handle to continue.
- Save the result with `save_lens`, or it is gone when the server stops.

## Report to the user

Say whether the lens meets the spec, and give each failed requirement with its
value and limit. Never call a lens finished because an optimizer converged.
