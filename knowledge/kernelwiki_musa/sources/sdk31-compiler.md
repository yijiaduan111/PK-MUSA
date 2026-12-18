---
id: sdk31-compiler
title: MCC 3.1.0 compiler manual
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
url: https://docs.mthreads.com/musa-sdk/version-3.1.0/api/mcc_um
revision: SDK 3.1.0
snapshot: evidence/sources/sdk31-mcc.txt
sha256: 3146505daa93952bc27f338c84d73d04772ab7eceb3dce0374266a45144be46c
line_ranges:
- - 170
  - 194
---

Source revision: SDK 3.1.0. Origin: public_documentation.

Lines 170-194:
```text
170: This command may be specified more than once to enable multi-arch compilation, e.g.
171: mcc -o axpy axpy.mu -lmusart --offload-arch=mp_21 --offload-arch=mp_22
172: , this command includes two pairs of options
173: that specify arch mp_21 and mp_22 to enable compiler to build both binaries of mp_21 and mp_22 into a
174: single fat-binary.
175: Compiler will build mp_21 and mp_22 by default without any offload arch specifying option added to the
176: command.
177: MUSA offloading target ID: mp_10, mp_21, mp_22.
178: - mtgpu
179: ​
180: mcc recognizes MUSA source code by suffix
181: .mu
182: , needs to be hinted to control the compilation compile the
183: source to MTGPU target by this option. While mcc accepts source files with suffix
184: .cu
185: , in which case mcc
186: needs option
187: -mtgpu
188: to recognize the source file with suffix
189: .cu
190: as MUSA language source file.
191: - cuda_wrapper
192: ​
193: mcc can work in CUDA wrapper mode, supporting developers to use CUDA APIs instead of MUSA's.
194: More compiler options can be referred to from Clang 14.0.0 document.
```
