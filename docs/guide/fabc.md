# Undefined-function symbols

Full API reference: {py:mod}`plutil.fabc`.

`plutil.fabc` mirrors `sympy.abc` with undefined functions instead of symbols
and also provides uppercase Greek names:

```python
from sympy.abc import x

from plutil import fabc, fmt

f_x = fabc.f(x)
assert fmt.latex(fabc.Omega(x)) == r"\Omega{\left(x \right)}"
```
