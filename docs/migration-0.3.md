# Migrating to plutil 0.3

Import helper modules and qualify calls, for example `equivalence.check_implicit(...)`.
The previous paths still work. A renamed module warns on import and a renamed
function in a retained module or at the package root warns on call.

`from plutil import award_partial_credit, rule` remains supported. The
module-qualified forms are `credit.award(...)` and `credit.rule(...)`.

| Previous path | Preferred path |
| --- | --- |
| `equivalence.check_implicit_equivalence` | `equivalence.check_implicit` |
| `equivalence.grade_implicit_equivalence` | `equivalence.grade_implicit` |
| `equivalence.validate_implicit_expression_input` | `equivalence.validate_implicit` |
| `equivalence.validate_implicit_polynomial_input` | `equivalence.validate_implicit_polynomial` |
| `equivalence.equivalent` | `equivalence.check_numeric` |
| `equivalence.equal_or_equivalent` | `equivalence.check_with_numeric_fallback` |
| `equivalence.equivalent_and_equal` | `equivalence.check_numeric_then_symbolic` |
| `diffeq.check_implicit_solution`, `diffeq.check_explicit_solution` | `ode.check_implicit`, `ode.check_explicit` |
| `diffeq.d_f`, `diffeq.diffeq_latex` | `ode.derivative`, `ode.latex` |
| `diffeq.OdeCheckResult` | `ode.OdeCheckResult` |
| `diffeq.implicit_diff` | `calculus.implicit_derivative` |
| `partial_credit.award_partial_credit` | `credit.award` |
| `partial_credit.award_interval_clusivity_credit` | `credit.award_interval_clusivity` |
| `partial_credit.rule` and its rule and scheme types | The same names in `credit` |
| `calculus.award_missing_constant_credit` | `credit.award_missing_constant` |
| `lenses.set_group_rich_score` | `credit.set_group_score` |
| `calculus.missing_constant` | `feedback.missing_constant` |
| `common.give_triviality_feedback` | `feedback.set_if_trivial` |
| `common.count_in_latex` | `fmt.count_in_latex` |
| `common.function_names` | `functions.names` |
| `functions.rearrange_eqn` | `functions.rearrange` |
| `sets.reject_non_sympy_set_input` | `sets.reject_non_set` |
| `sets.reject_set_outside_domain` | `sets.reject_outside_domain` |
| `sets.grade_sympy_set` | `sets.grade_finite` |
| `vectors.are_equivalent_parametric_lines` | `vectors.same_parametric_line` |
| `calculus.approximate_area` | `calculus.reimann_sum` |
| `calculus.mean_value_theorem` | `calculus.mvt` |
| `calculus.tangent_of`, `calculus.tangent_of_`, `calculus.tangent_line_of` | `calculus.tangent`, `calculus.tangent_`, `calculus.tangent` |
| `calculus.secant_of`, `calculus.secant_of_`, `calculus.arc_length_of` | `calculus.secant`, `calculus.secant_`, `calculus.arc_length` |
| `symbolic_decimals.parse_symbolic_decimals` | `symbolic_decimals.parse` |

If you used a package-root helper such as `plutil.check_implicit_equivalence`,
use the same replacement shown for the old module-level helper. The rule also
applies to direct imports such as `from plutil import parse_symbolic_decimals`.

`feedback.INTERVAL_CLUSIVITY` is the stock message used by
`credit.award_interval_clusivity`. For formatted numbers and JSON, continue
using `fmt`, `defmt.parse`, and `defmt.json`.
