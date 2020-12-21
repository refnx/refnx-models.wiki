## Efficient calculation

The Abeles matrix transfer method is an efficient way of calculating reflectivity. In an efficient calculation there are a few aspects that dominate calculation time:

1. `sqrt` of complex numbers to calculate wavevectors
2. `exp` of complex numbers to implement Nevot Croce smearing, and in calculation of characteristic matrices
3. matrix multiplication of the 2x2 characteristic matrices.

There are typically many datapoints measured (`NQ`), and potentially hundreds of layers (`NL`). Calculation over all these would typically require a nested loop in C (outer loop over NQ, then inner loop over NL), so thought should be given to how much calculation can be lifted out of those loops, and how to make the innermost loops efficient as possible. In Python (or Cython) those nested loops can be completely removed by using numpy vectorisation. However, in my experience this still isn't as fast as straight C. In Julia it's better to follow the C route of nested loops.

There are some language specific ways of performing quick matrix multiplication, it's typically faster to hardcode the matrix multiplication for each of the entries (but less clear as to what's being done).

