# MUSA task experience journal

The existing KernelWeaver task-experience journal can be shared by MUSA STARK searches. It is separate from the curated operator Wiki and does not store candidate source code. At the end of each search it records compact summaries of up to two correct and two failed non-root candidates. At search startup it ranks prior entries by backend, operator type and keyword overlap, then supplies up to `long_term_memory_top_k` entries to the plan, code and debug contexts. These are unverified hints; correctness and applicability must be judged using the current task and evaluator. Full-source editing remains available. The deliberation stage does not receive this journal.

## Sharing across tasks

Add the following option to each `run-kb-musa` invocation in the same experiment:

```text
--experience-journal /path/to/experiment-memory/shared.json
```

Use a separate output directory per task, and put the shared journal outside every task output directory. The option enables the journal and requires a STARK LLM search; it cannot be combined with `--candidate`. The chosen path is persisted in the run configuration. Existing profile behavior is retained: `musa_main` uses the `main_memory_longterm` profile and, without this option, the journal defaults to the individual output directory. The `main_memory_on` profile does not itself enable the cross-task journal. A configured exploration ratio may reserve some attempts without historical hints.

In two-phase search, phase one writes its experience when it ends, and phase two reads the journal at its own startup, so it can see phase-one entries for the same task. Concurrent Linux workers use a file lock and atomic replacement to prevent lost updates and partial reads; their reads are snapshots at search startup, so a running search does not automatically see later writes. Windows has no cross-process file lock in this implementation. Invalid journal contents raise an error instead of being overwritten.

Backend-specific entries are not transferred between backends; generic entries can be. The journal does not distinguish GPU models or software versions within the same backend. Use separate files for different hardware/software environments and experiments. The ranking is based on simple metadata and keywords, not verified semantic similarity.

## Experimental interpretation

Keep a copy of the starting journal, explicitly decide whether online writes are enabled, and give comparison groups equivalent starting information. Parallel scheduling changes which earlier experiences are available, and two-phase intra-task sharing is itself a treatment variable. Archive the journal with experiment metadata outside Git. Do not mix assessment tasks and prior knowledge without reporting the setup.

The integration is tested with simulated searches and concurrent writers. Its effect on compile rate, correctness and speedup has not yet been measured. Wiki integration is outside this change.
