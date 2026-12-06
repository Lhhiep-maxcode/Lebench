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
  and `submit` records, and `failure_reasons`. It is regenerated from the
  completed checkpoint at the end of a run, so resume cannot duplicate labels.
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
it does not apply newer scoring rules to old results.

For each citation, search uses the gold document title with `top_k=1`. A hit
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
| `LDR@1` | Fraction whose title is the top search result |
| `RAR` | Fraction whose gold document is retrievable and contains the required heading |
| `SCR` | Fraction whose singleton submission has precision = recall = F1 = 1 |
| `HSR@1` | Fraction passing all three checks |

These values describe **harness feasibility under this exact verification
protocol**, not the quality of an agent's legal reasoning. Search and get
remain independent checks: search evaluates its top returned document number;
get resolves the gold number directly in the corpus.

After upgrading from the earlier exact-title/`lawId` verifier, use a **new
output directory**. Checkpoints made by the old implementation are deliberately
incompatible with this scorer.
