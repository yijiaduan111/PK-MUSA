---
id: torch22-broadcast
title: PyTorch 2.2 broadcast semantics
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch v2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/docs/source/notes/broadcasting.rst
snapshot: evidence/batch2/public/torch-broadcasting.rst
sha256: e9825eb3086962b6a65ccab1ed4adc6f15fafbc4f9567d9f0095a8ae64faddd2
line_ranges:
- - 15
  - 20
- - 46
  - 66
---

Source revision: PyTorch v2.2.0. Origin: public_documentation.

Lines 15-20:
```text
15: 
16: - Each tensor has at least one dimension.
17: - When iterating over the dimension sizes, starting at the trailing dimension,
18:   the dimension sizes must either be equal, one of them is 1, or one of them
19:   does not exist.
20: 
```

Lines 46-66:
```text
46: is calculated as follows:
47: 
48: - If the number of dimensions of :attr:`x` and :attr:`y` are not equal, prepend 1
49:   to the dimensions of the tensor with fewer dimensions to make them equal length.
50: - Then, for each dimension size, the resulting dimension size is the max of the sizes of
51:   :attr:`x` and :attr:`y` along that dimension.
52: 
53: For Example::
54: 
55:     # can line up trailing dimensions to make reading easier
56:     >>> x=torch.empty(5,1,4,1)
57:     >>> y=torch.empty(  3,1,1)
58:     >>> (x+y).size()
59:     torch.Size([5, 3, 4, 1])
60: 
61:     # but not necessary:
62:     >>> x=torch.empty(1)
63:     >>> y=torch.empty(3,1,7)
64:     >>> (x+y).size()
65:     torch.Size([3, 1, 7])
66: 
```
