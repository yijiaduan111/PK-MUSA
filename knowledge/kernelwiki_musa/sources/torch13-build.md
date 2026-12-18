---
id: torch13-build
title: torch_musa 1.3.0 extension compiler implementation
type: source
status: active
knowledge_scope: version_scoped_vendor
origin: public_documentation
confidence: source-reported
reproducibility: documentation
url: https://github.com/MooreThreads/torch_musa/blob/73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9/torch_musa/utils/musa_extension.py
revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9
snapshot: evidence/sources/github/torch_musa/utils/musa_extension.py
sha256: 10827ea4d421ca92b9b4ec5d45e71888fd6bfaad51060e091e7b1c08376465c6
line_ranges:
- - 129
  - 135
- - 330
  - 349
- - 378
  - 395
- - 610
  - 632
---

Source revision: 73c9f5ba21dc6a0dc0ed07ef027c804dc53644a9. Origin: public_documentation.

Lines 129-135:
```text
129:     if force_mcc:
130:         compile_rule.append(
131:             "  command = $mcc -x musa -MMD -MF $out.d $musa_cflags -c $in -o $out $musa_post_cflags"
132:         )
133:     else:
134:         compile_rule.append(
135:             "  command = $cxx -MMD -MF $out.d $cflags -c $in -o $out $post_cflags"
```

Lines 330-349:
```text
330: # pylint: disable=C0103, C0116
331: def MUSAExtension(name, sources, *args, **kwargs):
332:     library_dirs = kwargs.get("library_dirs", [])
333:     library_dirs += library_paths(musa=True)
334:     kwargs["library_dirs"] = library_dirs
335: 
336:     libraries = kwargs.get("libraries", [])
337:     libraries.append("c10")
338:     libraries.append("torch")
339:     libraries.append("torch_cpu")
340:     libraries.append("torch_python")
341:     libraries.append("musa_python")
342:     kwargs["libraries"] = libraries
343: 
344:     include_dirs = kwargs.get("include_dirs", [])
345: 
346:     include_dirs += include_paths(musa=True)
347:     kwargs["include_dirs"] = include_dirs
348: 
349:     kwargs["language"] = "c++"
```

Lines 378-395:
```text
378:     user_define_macros = kwargs.get("define_macros", [])
379:     user_define_macros += [("TORCH_MUSA_ARCH", str(_get_musa_arch() * 10))]
380:     kwargs["define_macros"] = user_define_macros
381: 
382:     if "extra_compile_args" in kwargs:
383:         mcc_user_extra_compile_args = kwargs["extra_compile_args"].get("mcc", [])
384:         mcc_user_extra_compile_args += ["--cuda-gpu-arch=mp_" + str(_get_musa_arch())]
385:         kwargs["extra_compile_args"]["mcc"] = mcc_user_extra_compile_args
386:     else:
387:         kwargs["extra_compile_args"] = {}
388:         kwargs["extra_compile_args"]["mcc"] = [
389:             "--cuda-gpu-arch=mp_" + str(_get_musa_arch())
390:         ]
391:     if "cxx" not in kwargs["extra_compile_args"]:
392:         kwargs["extra_compile_args"]["cxx"] = []
393:     kwargs["extra_compile_args"]["mcc"].append("-march=native")
394:     kwargs["extra_compile_args"]["cxx"].append("-march=native")
395:     return setuptools.Extension(name, sources, *args, **kwargs)
```

Lines 610-632:
```text
610:             # extra_postargs can be either:
611:             # - a dict mapping cxx/mcc to extra flags
612:             # - a list of extra flags.
613:             if isinstance(extra_postargs, dict):
614:                 post_cflags = extra_postargs["cxx"]
615:             else:
616:                 post_cflags = list(extra_postargs)
617:             append_std17_if_no_std_present(post_cflags)
618:             force_mcc = False
619:             if "force_mcc" in post_cflags:
620:                 force_mcc = True
621:                 with_musa = True
622:                 post_cflags.remove("force_mcc")
623: 
624:             musa_post_cflags = None
625:             musa_cflags = None
626:             if with_musa:
627:                 musa_cflags = common_cflags
628:                 if isinstance(extra_postargs, dict):
629:                     musa_post_cflags = extra_postargs["mcc"]
630:                 else:
631:                     musa_post_cflags = list(extra_postargs)
632: 
```
