---
id: sdk43-block-sync
title: SDK 4.3.x official block synchronization semantics
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
revision: SDK documentation 4.3.x
url: https://docs.mthreads.com/musa-sdk/version-4.3.x/programming_guide/Chapter05#525-同步函数
snapshot: evidence/block_synchronization_excerpt.txt
sha256: ff932a65951ebbcd1ad584e1a34d2a57cf5a7c1c29f3219205afddf7089421b2
original_snapshot: evidence/sdk43-chapter05.html
original_sha256: 8a5f44f3f68a04dd8f497011b01a2aaabd072d8aacd947138336eb109ee75e13
---

Source: SDK 4.3.x documentation; only the basic block barrier excerpt is included.



void __syncthreads ( ) ;



在线程块中的所有线程都达到这一点，并且这些线程在 __syncthreads() 之前进行的所有全局和共享内存访问对块中的所有线程都可见之前等待。



__syncthreads() 用于协调同一块的线程之间的通信。当块中的某些线程访问共享内存或全局内存中的相同地址时，其中一些内存访问可能存在写后读、读后写或写后写风险。可以通过在这些访问之间同步线程来避免这些访存风险。



__syncthreads() 在条件代码中是允许的，但前提是条件在整个线程块中的计算方式相同，否则代码执行可能会挂起或产生意外的副作用。
