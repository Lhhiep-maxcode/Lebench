# Rule Recall: label-level harness solvability

This deterministic diagnostic checks whether each gold citation can pass the
existing search, get, and submit tools. It does **not** call a chat model.
It reads `input/rule_recall.jsonl` without changing it. The current input has
544 samples and 8,408 citation occurrences, including 33 whole-document labels.

The local document corpus must contain `manifest.json`, `index.faiss`,
`id_map.jsonl`, and `data/train-*.jsonl.gz`. The embedding API used to build
that corpus must be available for query embeddings. If the corpus is absent,
download it first, as described in the repository's main README.

```bash
python3 -u -m experiment.solvability \
  --dataset input/rule_recall.jsonl \
  --corpus-dir input/vietnamese-legal-corpus \
  --embedding-base-url http://127.0.0.1:8001/v1 \
  --embedding-model nvidia/Nemotron-3-Embed-8B-BF16 \
  --output-dir output/solvability \
  --search-ks 1 5 10 \
  --progress
```

The embedding model defaults to `manifest.json` when `--embedding-model` is
omitted. For an interrupted run, repeat the same command with `--resume`.
Completed sample rows are checkpointed in `solvability_results.jsonl` after
each sample. A torn final line is discarded and recomputed. Resume checks the
dataset, corpus settings, and verifier/scorer code hashes before continuing.
If the embedding server or corpus fails, the run stops; it does not count
that unresolved label as infeasible. Fix the service and resume.

Outputs in `--output-dir`:

- `solvability_results.jsonl`: one sample per line, with a result for every
  original citation index, all three tool checks, and failure reasons.
- `solvability_failed_labels.jsonl`: one infeasible citation occurrence per
  line, with `sample_id`, original `index`, `citation`, full `search`, `get`,
  and `submit` records, `feasible_at`, `failed_at`, and `failure_reasons`.
  It contains labels failing **@1**; `failed_at` shows which other configured
  cutoffs also fail. It is regenerated from the completed checkpoint at the
  end of a run, so resume cannot duplicate labels.
- `solvability_summary.json`: citation-level rates, tool counts, failure
  reasons, and feasible/infeasible occurrence lists.
- `solvability_checkpoint_meta.json`: fingerprints used to validate resume.
- `solvability_number_index.json`: cached mapping from gold document numbers
  (`docs.number`) to IDs in the local corpus.

To extract failed labels from an **existing** results file without the corpus
or embedding server, use:

```bash
python3 -m experiment.solvability \
  --from-results output/solvability/solvability_results.jsonl \
  --output-dir output/solvability
```

The offline command uses the pass/fail decisions already stored in that file;
it does not apply newer scoring rules or infer @5/@10 from old @1-only results.

## Keep only fully solvable samples

Use the filtering script to make a separate JSONL subset for every available
cutoff. A sample is kept at @K only when **every** citation in that sample has
`feasible_at[str(K)] == 1`. This is a sample-level filter; the solvability
rates above are label-level metrics.

```bash
python3 -m experiment.filter_solvable \
  --results output/solvability/solvability_results.jsonl \
  --dataset input/rule_recall.jsonl \
  --output-dir output/solvability_filtered
```

The `--dataset` file must be the **exact task JSONL used for that solvability
run**. The script validates IDs and expected answers before writing and keeps
all original task fields. It writes `solvable_samples_at1.jsonl`,
`solvable_samples_at5.jsonl`, and so on, plus
`solvability_filter_summary.json` with kept/removed counts and removed IDs.
Use `--ks 1 5` to export selected cutoffs. If `--dataset` is omitted, the
output subsets contain saved solvability result rows instead of original
benchmark tasks.

A malformed JSONL line is an error by default. For an interrupted copy with
only a torn final line, `--allow-truncated-tail` exports the complete prefix
and marks the summary as `partial: true`; those subsets do not represent the
full benchmark. The current file at `C:\Users\admin\Downloads\solvability_results.jsonl`
has such a torn line at 477 and does not match the current local
`input/rule_recall.jsonl`, so use its original matching task file for a
full original-task export.

For each citation, search uses the gold document title and requests the
largest configured `top_k` once (10 by default). A hit
passes when its corpus `so_ky_hieu` equals gold `document[i].location.docs.number`
after normalizing case, spacing and Vietnamese diacritics. This accepts
different title wording for the **same numbered document** while rejecting a
different edition or an amending document that only mentions the gold number
in its title. The verifier first checks numbered titles already loaded from
`id_map.jsonl` against the actual corpus metadata. It scans the data shards
only for numbers missing from those titles, with a progress bar. The resulting
number index is reused on resume.

Get independently maps gold `docs.number` to the corpus's document ID before
calling `get_legal_rule`; it does not use the ID returned by search or the old
`docs.lawId` from the source dataset. If one number maps to multiple corpus
rows, the verifier uses the gold title only when one candidate is clearly
closer (similarity at least 0.55 and a gap of at least 0.08); otherwise it
reports `ambiguous_document_number`. Article labels
require a complete article heading at the start of a line.
Whole-document labels require a nonempty document with the correct ID.
Submit sends that citation alone through `submit_rules` and scores the
singleton against the repository's existing scorer. Search queries and
document retrievals are cached within each run; repeated labels still count
separately in the metrics.

With `M` gold citation occurrences:

| Metric | Meaning |
| --- | --- |
| `LDR@K` | Fraction whose numbered gold document occurs within the first K search results |
| `RAR` | Fraction whose gold document is retrievable and contains the required heading |
| `SCR` | Fraction whose singleton submission has precision = recall = F1 = 1 |
| `HSR@K` | Fraction passing search@K, get, and submit |

The default summary reports `LDR@1`, `LDR@5`, `LDR@10`, `HSR@1`, `HSR@5`,
and `HSR@10`. Per-citation results include the ranked hits,
`search.first_match_rank`, `search.success_at`, and `feasible_at`. The legacy
`search.success`, `feasible`, failure statistics, and failed-label file refer
to **@1**. Use `--search-ks 1 3 20` to choose other increasing cutoffs;
cutoff 1 is required and the tool allows at most 20. Changing cutoffs or
upgrading from an @1-only checkpoint requires a new output directory.

These values describe **harness feasibility under this exact verification
protocol**, not the quality of an agent's legal reasoning. Search and get
remain independent checks: search evaluates ranked returned document numbers;
get resolves the gold number directly in the corpus.

After upgrading from the earlier exact-title/`lawId` verifier, use a **new
output directory**. Checkpoints made by the old implementation are deliberately
incompatible with this scorer.
