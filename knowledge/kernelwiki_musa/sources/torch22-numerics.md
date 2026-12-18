---
id: torch22-numerics
title: PyTorch 2.2 floating point order limitations
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch v2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/docs/source/notes/numerical_accuracy.rst
snapshot: evidence/batch2/public/torch-numerical-accuracy.rst
sha256: 4ab241bf07e6a481dbcca0ea87ff45b3da7fb464888020c585ec64e708416c83
line_ranges:
- - 6
  - 20
---

Source revision: PyTorch v2.2.0. Origin: public_documentation.

Lines 6-20:
```text
6: In modern computers, floating point numbers are represented using IEEE 754 standard.
7: For more details on floating point arithmetics and IEEE 754 standard, please see
8: `Floating point arithmetic <https://en.wikipedia.org/wiki/Floating-point_arithmetic>`_
9: In particular, note that floating point provides limited accuracy (about 7 decimal digits
10: for single precision floating point numbers, about 16 decimal digits for double precision
11: floating point numbers) and that floating point addition and multiplication are not
12: associative, so the order of the operations affects the results.
13: Because of this, PyTorch is not guaranteed
14: to produce bitwise identical results for floating point computations that are
15: mathematically identical. Similarly, bitwise identical results are not guaranteed across
16: PyTorch releases, individual commits, or different platforms. In particular, CPU and GPU
17: results can be different even for bitwise-identical inputs and even after controlling for
18: the sources of randomness.
19: 
20: Batched computations or slice computations
```
