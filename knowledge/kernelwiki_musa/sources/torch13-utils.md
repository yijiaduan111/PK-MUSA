---
id: torch13-utils
title: torch_musa 1.3.0 extension user documentation
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
url: https://github.com/MooreThreads/torch_musa/blob/73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9/torch_musa/utils/README.md
revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9
snapshot: evidence/sources/github/torch_musa/utils/README.md
sha256: 2345e0bd5cb927fb598df0b78aff3f4f62464db3e09556f954bbeae06efc2b14
line_ranges:
- - 22
  - 25
- - 70
  - 95
---

Source revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9. Origin: public_documentation.

Lines 22-25:
```text
22: ## MUSAExtension
23: MUSAExtension is a function that helps third-party libraries build MUSA extensions. It keeps the
24: consistent interface with CUDAExtension. We should take care of the different parts that the `extra_compile_args` introduces `mcc` key instead of `nvcc`,
25: and `cmdclass` should be passed by `BuildExtension` which is imported from `torch_musa.utils.musa_extension`
```

Lines 70-95:
```text
70: ### (Optional) MUSAExtension with half dtype in *.cpp files
71: If the `*.cpp` codes include `half` (aka float16) dtype, like these defined in `musa_fp16.h`, `cxx` compiler would throw an error that
72: `half` dtype is unrecognized. It's caused as the headers of `half` is different from CUDA's,
73: some macros are missded when applying `cxx` to compile these headers.
74: 
75: So it's kind different from `CUDAExtension` that we should introduce an argument
76: named `force_mcc` in `extra_compile_args`'s `cxx` entry, for example:
77: ```python
78: c_flags = {
79:     "cxx": ["force_mcc", ...],
80:     "mcc": [...],
81: }
82: ext_modules=[
83:     MUSAExtension(
84:         name="xxx",
85:         sources=[...],
86:         extra_compile_args=c_flags,
87:     ),
88:     ...
89: ]
90: ```
91: and we would compile these cpp files with mcc compiler.
92: 
93: ## LOGGER
94: ```
95: from torch_musa.utils.logger_util import LOGGER
```
