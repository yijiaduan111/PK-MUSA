---
id: torch22-views
title: PyTorch 2.2 tensor views
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch v2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/docs/source/tensor_view.rst
snapshot: evidence/batch2/public/torch-tensor-view.rst
sha256: 2ba65ea4a5e3cce8144c2557c4d9d0aa04c888e511ce9846e03cbdfe7df8bfeb
line_ranges:
- - 8
  - 10
- - 29
  - 46
- - 92
  - 100
---

Source revision: PyTorch v2.2.0. Origin: public_documentation.

Lines 8-10:
```text
8: PyTorch allows a tensor to be a ``View`` of an existing tensor. View tensor shares the same underlying data
9: with its base tensor. Supporting ``View`` avoids explicit data copy, thus allows us to do fast and memory efficient
10: reshaping, slicing and element-wise operations.
```

Lines 29-46:
```text
29: But in case of view ops, outputs are views of input tensors to avoid unnecessary data copy.
30: No data movement occurs when creating a view, view tensor just changes the way
31: it interprets the same data. Taking a view of contiguous tensor could potentially produce a non-contiguous tensor.
32: Users should pay additional attention as contiguity might have implicit performance impact.
33: :meth:`~torch.Tensor.transpose` is a common example.
34: 
35: ::
36: 
37:     >>> base = torch.tensor([[0, 1],[2, 3]])
38:     >>> base.is_contiguous()
39:     True
40:     >>> t = base.transpose(0, 1)  # `t` is a view of `base`. No data movement happened here.
41:     # View tensors might be non-contiguous.
42:     >>> t.is_contiguous()
43:     False
44:     # To get a contiguous tensor, call `.contiguous()` to enforce
45:     # copying data when `t` is not contiguous.
46:     >>> c = t.contiguous()
```

Lines 92-100:
```text
92:    `Numpy indexing documentation <https://docs.scipy.org/doc/numpy/reference/arrays.indexing.html>`_.
93: 
94: It's also worth mentioning a few ops with special behaviors:
95: 
96: - :meth:`~torch.Tensor.reshape`, :meth:`~torch.Tensor.reshape_as` and :meth:`~torch.Tensor.flatten` can return either a view or new tensor, user code shouldn't rely on whether it's view or not.
97: - :meth:`~torch.Tensor.contiguous` returns **itself** if input tensor is already contiguous, otherwise it returns a new contiguous tensor by copying data.
98: 
99: For a more detailed walk-through of PyTorch internal implementation,
100: please refer to `ezyang's blogpost about PyTorch Internals <http://blog.ezyang.com/2019/05/pytorch-internals/>`_.
```
