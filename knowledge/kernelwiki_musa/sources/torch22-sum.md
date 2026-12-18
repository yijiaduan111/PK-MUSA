---
id: torch22-sum
title: Installed torch.sum API documentation
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_api_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch 2.2.0
url: null
snapshot: evidence/batch2/installed/docstrings/torch-sum.txt
sha256: 7a9d5a0d2ae2bacc0eed67cbebf15d015d40d67eb59e6b5e15c2d41cf3cfa17d
line_ranges:
- - 2
  - 12
- - 27
  - 48
---

Source revision: PyTorch 2.2.0. Origin: installed_vendor_api_documentation.

Lines 2-12:
```text
2: sum(input, *, dtype=None) -> Tensor
3: 
4: Returns the sum of all elements in the :attr:`input` tensor.
5: 
6: Args:
7:     input (Tensor): the input tensor.
8: 
9: Keyword args:
10:     dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.
11:         If specified, the input tensor is casted to :attr:`dtype` before the operation
12:         is performed. This is useful for preventing data type overflows. Default: None.
```

Lines 27-48:
```text
27: reduce over all of them.
28: 
29: 
30: If :attr:`keepdim` is ``True``, the output tensor is of the same size
31: as :attr:`input` except in the dimension(s) :attr:`dim` where it is of size 1.
32: Otherwise, :attr:`dim` is squeezed (see :func:`torch.squeeze`), resulting in the
33: output tensor having 1 (or ``len(dim)``) fewer dimension(s).
34: 
35: 
36: Args:
37:     input (Tensor): the input tensor.
38:     
39:     dim (int or tuple of ints, optional): the dimension or dimensions to reduce.
40:         If ``None``, all dimensions are reduced.
41: 
42:     keepdim (bool): whether the output tensor has :attr:`dim` retained or not.
43: 
44: Keyword args:
45:     dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.
46:         If specified, the input tensor is casted to :attr:`dtype` before the operation
47:         is performed. This is useful for preventing data type overflows. Default: None.
48: 
```
