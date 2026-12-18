---
id: torch22-softmax
title: PyTorch 2.2 softmax API
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
revision: PyTorch v2.2.0
url: https://github.com/pytorch/pytorch/blob/v2.2.0/torch/nn/functional.py
snapshot: evidence/batch2/public/torch-nn-functional.py
sha256: d6ffe10a874e60b477f8e9b82353fede70457e370e31fe54be37ba9169d8f954
line_ranges:
- - 1828
  - 1855
---

Source revision: PyTorch v2.2.0. Origin: public_documentation.

Lines 1828-1855:
```text
1828: def softmax(input: Tensor, dim: Optional[int] = None, _stacklevel: int = 3, dtype: Optional[DType] = None) -> Tensor:
1829:     r"""Apply a softmax function.
1830: 
1831:     Softmax is defined as:
1832: 
1833:     :math:`\text{Softmax}(x_{i}) = \frac{\exp(x_i)}{\sum_j \exp(x_j)}`
1834: 
1835:     It is applied to all slices along dim, and will re-scale them so that the elements
1836:     lie in the range `[0, 1]` and sum to 1.
1837: 
1838:     See :class:`~torch.nn.Softmax` for more details.
1839: 
1840:     Args:
1841:         input (Tensor): input
1842:         dim (int): A dimension along which softmax will be computed.
1843:         dtype (:class:`torch.dtype`, optional): the desired data type of returned tensor.
1844:           If specified, the input tensor is casted to :attr:`dtype` before the operation
1845:           is performed. This is useful for preventing data type overflows. Default: None.
1846: 
1847:     .. note::
1848:         This function doesn't work directly with NLLLoss,
1849:         which expects the Log to be computed between the Softmax and itself.
1850:         Use log_softmax instead (it's faster and has better numerical properties).
1851: 
1852:     """
1853:     if has_torch_function_unary(input):
1854:         return handle_torch_function(softmax, (input,), input, dim=dim, _stacklevel=_stacklevel, dtype=dtype)
1855:     if dim is None:
```
