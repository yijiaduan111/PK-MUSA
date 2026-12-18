---
id: torch22-expand
title: Installed Tensor.expand API documentation
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: installed_vendor_api_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch 2.2.0
url: null
snapshot: evidence/batch2/installed/docstrings/tensor-expand.txt
sha256: 3242bb764cca85b9419bcf007259be47f9233182823df6646416e44a0f064183
line_ranges:
- - 2
  - 23
---

Source revision: PyTorch 2.2.0. Origin: installed_vendor_api_documentation.

Lines 2-23:
```text
2: expand(*sizes) -> Tensor
3: 
4: Returns a new view of the :attr:`self` tensor with singleton dimensions expanded
5: to a larger size.
6: 
7: Passing -1 as the size for a dimension means not changing the size of
8: that dimension.
9: 
10: Tensor can be also expanded to a larger number of dimensions, and the
11: new ones will be appended at the front. For the new dimensions, the
12: size cannot be set to -1.
13: 
14: Expanding a tensor does not allocate new memory, but only creates a
15: new view on the existing tensor where a dimension of size one is
16: expanded to a larger size by setting the ``stride`` to 0. Any dimension
17: of size 1 can be expanded to an arbitrary value without allocating new
18: memory.
19: 
20: Args:
21:     *sizes (torch.Size or int...): the desired expanded size
22: 
23: .. warning::
```
