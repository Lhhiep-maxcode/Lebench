# Vietnamese legal reasoning harness

This package runs two benchmarks: **rule recall** and **end-to-end judicial
conclusion**. Both use the local Vietnamese legal corpus for optional retrieval.

## Rule recall

The agent's rule recall instructions are in
[`legal_reasoning_harness/skills/skill_rule_recall.md`](legal_reasoning_harness/skills/skill_rule_recall.md).

The benchmark reads `input/rule_recall.jsonl` and a **local snapshot** of
[`Hiepppp/vietnamese-legal-corpus`](https://huggingface.co/datasets/Hiepppp/vietnamese-legal-corpus).
It does not download data during a run. The corpus contains 170,824 documents,
their original fields in compressed JSONL shards, title vectors in `index.faiss`,
and the row order in `id_map.jsonl`.

## 1. Download the dataset once

If `input/vietnamese-legal-corpus` already contains `manifest.json`,
`index.faiss`, `id_map.jsonl`, and `data/train-*.jsonl.gz`, skip this step.
Otherwise, run:

```bash
python3 -m pip install huggingface_hub
hf download Hiepppp/vietnamese-legal-corpus --repo-type dataset \
  --local-dir input/vietnamese-legal-corpus
```

The runner checks for these files and prints this download command if any are
missing. The FAISS index is about 2.8 GB; allow additional RAM for loading it.
Install the benchmark dependencies with
`python3 -m pip install -r requirements-legal-reasoning-harness.txt`.

## 2. Run

Host the **same embedding model** used to build the corpus,
`nvidia/Nemotron-3-Embed-8B-BF16`, at an OpenAI-compatible `/v1/embeddings`
endpoint. Host a chat model with OpenAI-compatible tool calls separately.

```bash
python3 -u -m legal_reasoning_harness run-recall \
  --corpus-dir input/vietnamese-legal-corpus \
  --tasks input/rule_recall.jsonl \
  --output-folder output/rule_recall_run \
  --embedding-base-url http://127.0.0.1:8001/v1 \
  --embedding-model nvidia/Nemotron-3-Embed-8B-BF16 \
  --base-url http://127.0.0.1:8000/v1 \
  --model YOUR_CHAT_MODEL \
  --workers 4 --max-steps 24 --max-tokens 4096 --progress
```

`--workers 4` runs up to four judgments at the same time in separate processes.
Each judgment still follows its own sequential LLM/tool loop. A separate local
corpus process loads the FAISS index once and serves retrieval requests from
the workers, so the index is not copied into every worker. The default is
`--workers 1` (sequential). Start with a worker count your chat and embedding
servers can handle; `--search-threads` controls FAISS threads in the corpus
process, not the number of judgments. In multiprocess mode, result and
conversation lines are written as judgments finish, so their order can differ
from the input. Match rows by `id`.

`--progress` displays a tqdm bar with completed judgments, total judgments,
throughput, ETA, and counts by status. It counts nonblank task rows once before
starting; the bar advances after each result is saved. Use `--verbosity 1` as
well if you need detailed chat and tool logs, although those logs can interrupt
the bar display.

`--output-folder` (default: `output/`) contains these files automatically:

- `rule_recall_results.jsonl`: one compact row per judgment, without `trace`.
- `rule_recall_conversations.jsonl`: one OpenAI-format conversation per judgment.
- `rule_recall_trajectories.jsonl.gz`: one compressed JSONL row **before each**
  agent, document-chunk scorer, or compaction model request. Rows share the
  sample `id` and include `kind`, `step`, `messages`, exact `wire_messages`,
  `tools`, output-token limit, exact server-reported `prompt_tokens`, and
  `token_count_source`. Read with Python's
  `gzip.open(path, 'rt', encoding='utf-8')`.
- `rule_recall_summary.jsonl`: one row of aggregate metrics and status counts,
  written after the run completes.

Task note files are stored under `rule_workspaces/` in the same folder.

### Long documents and context

`--context-window` is the chat model's total token capacity (default 131072).
The runner uses the smaller of that value and `max_model_len` reported by the
chat server's `/tokenize` endpoint. Before each model request, it sends the
messages, tool definitions (when used), and chat-template settings to that
endpoint to count the rendered prompt tokens. It reserves `--max-tokens` for
the next agent response and keeps an additional safety margin. UTF-8 length
is used only to propose initial document chunk boundaries; the endpoint count
determines whether each proposed prompt fits. The runner stops with a clear
error if the token-count endpoint is unavailable. Keep `--max-tokens` well
below the model's context capacity; for example, 128000 output tokens with a
131072-token context leaves almost no room for the case, skill, and tools.

By default the tokenizer URL is derived from `--base-url`: for
`http://127.0.0.1:8000/v1` it is `http://127.0.0.1:8000/tokenize`.
If the chat gateway does not route `/tokenize`, pass the direct vLLM URL,
for example `--token-count-url http://127.0.0.1:8000/tokenize`. The tokenizer
must serve the same model and chat template as the chat endpoint. Token counts
add HTTP requests and may slow long runs.

When a `get_legal_rule` result would cross 80% of the usable input budget, the runner splits
the document into overlapping chunks. Each chunk uses up to 80% of the space
left after the frozen agent history and output reserve. The **same chat model**
scores every chunk from 0 to 10 and explains its score. Each scorer call sees
previous chunk scores and explanations while they fit; otherwise it sees the
highest previous score and explanation. Scorer calls have no tools and are not
added to the agent's working conversation. The highest-scored chunk is returned
as one `get_legal_rule` observation with `partial_document: true`, its chunk
index, character span, and score. Scores for every chunk are saved under
`document_scoring` in the conversation file.
If the server rejects a chunk for context length, the runner splits that chunk
again; a malformed score gets one JSON-format retry. These attempts appear in
the trajectory file.

At 80% of the usable input budget, the runner asks the same model to summarize
older completed tool exchanges, retains the original task and most recent
exchanges, and continues. The conversation file preserves the full original
agent/tool transcript; `compactions` holds summaries and before/after sizes.
`context_error` means a request could not fit; `auxiliary_error` means the
scoring or compaction model failed; `token_count_error` means exact counting
failed during a task. Inspect the sample's `error` rather than
treating either status as a retrieval failure. With `--verbosity 1`, the runner
prints each chunk score and compaction as it happens.
`--chunk-score-max-tokens` and `--compaction-max-tokens` control the output
allowance for those auxiliary calls (both default to 2048).

`--embedding-base-url` selects the embedding server. `--embedding-model` sets
the model ID sent in its `/v1/embeddings` requests; if omitted, the runner uses
`embedding_model` from the corpus `manifest.json`. An override is useful when
your server exposes the same embedding weights under a different name. The
query model must still match the model used to build `index.faiss` for the
similarity scores to be meaningful.

### Model-specific thinking mode

Use `--extra-body` (alias `--chat-extra-body`) to add a JSON object to every
chat completion request. The runner does not set a thinking mode by default.
For a server that accepts `chat_template_kwargs.thinking`, append one of:

```bash
--extra-body '{"chat_template_kwargs":{"thinking":true}}'
--extra-body '{"chat_template_kwargs":{"thinking":false}}'
```

Use the key and value format supported by your chat model and server; other
models may use different fields. The JSON is merged into the request body, not
sent as a literal `extra_body` field. It cannot override `model`, `messages`,
`tools`, `tool_choice`, `max_tokens`, or `stream`. `--model` still selects the
chat model, and `--max-tokens` limits its generated tokens, including reasoning
tokens when the server counts them.

JSON booleans are lowercase: use `true` or `false`, not Python's `True` or
`False`. For DeepSeek-V4.1-Flash, the [vLLM Ascend model guide](https://docs.vllm.ai/projects/ascend/en/latest/tutorials/models/DeepSeek-V4.1-Flash.html)
shows a numeric effort from 1 to 100, for example:

```bash
--extra-body '{"chat_template_kwargs":{"reasoning_effort":50}}'
```

The runner saves reasoning returned as either `message.reasoning` or
`message.reasoning_content` into `reasoning_content` in the conversation file.
An empty field alone does not establish whether the server generated hidden
reasoning. If it remains empty, inspect a direct chat response and check that
the model server has a compatible reasoning parser enabled. With `--verbosity 2`,
each `llm_response` trace also lists which reasoning fields the server returned.

`run-python` and `run-dsh` are aliases for `run-recall`. The default corpus and tasks paths are
the two paths above, so those flags may be omitted. The benchmark requires no
Hugging Face connection after the snapshot is downloaded. It loads the FAISS
index once and sends only `sample["input"]` to the model; `expected_answer` is
kept private for scoring. The system prompt loads
`legal_reasoning_harness/skills/skill_rule_recall.md` once per process, followed
by the harness-specific citation and tool-use requirements.

The tool descriptions are defined once in `TOOL_SPECS` in
`legal_reasoning_harness/harness.py`. `rule_recall_runner.py` converts them to native
OpenAI function schemas; `mcp_server.py` uses the same descriptions.

`--verbosity 0` prints completed tasks; `1` shows each chat and tool step;
`2` also prints LLM text, arguments, and observations. Use `--debug` to include
chat error tracebacks. The conversation file has OpenAI-format `messages` and
`tools`.

## Tools and scoring

- `search_legal_rules(query, top_k)` embeds `query: ` plus the query, searches
  the stored title vectors by cosine similarity, and returns **only `id` and
  `title`** for each hit.
- `get_legal_rule(rule_id)` returns the document's `full_content`.
- `check_validity(rule_id, start, end)` accepts ISO `YYYY-MM-DD` query dates
  and reads source dates from `ngay_co_hieu_luc` and `ngay_het_hieu_luc`
  (normally `DD/MM/YYYY`). The expiration day is treated as the first invalid
  day; a missing date may produce `unknown`.
- `check_relationship(rule_id)` returns the source `relationships` list.
- `create_file`, `read_file`, `append_file`, and the four arithmetic tools are
  available inside each task's private workspace.
- `submit_rules(rule_ids)` ends the task. Each string should be an article
  citation such as `Điều 114 Luật Tố tụng hành chính 2010`. The year is the
  **citation year used in the benchmark label**, which need not be the first
  effective year in `ngay_co_hieu_luc`.

Article scoring always compares normalized document names. It compares the article and
trailing citation year only when those fields appear in the gold answer. For
example, gold `Nghị quyết 326/2016/UBTVQH14` matches submitted
`Điều 23 Nghị quyết 326/2016/UBTVQH14 2016` by document name; the year inside
the document number remains part of that name. Points and clauses are collapsed
to their parent article. Duplicate citations count once, and each submission
can match at most one gold answer. Only gold entries without a document name are
ignored; a task with no usable gold entries is unscored. Invalid submitted
citations count as false positives. Results report precision,
recall, F1, and tool-call counts. Each result JSONL row also includes the raw
`expected_answer`, plus `correct_answers` and `incorrect_answers` containing
submitted citations classified against the usable gold citations. Equivalent
citations are shown once in those two lists, matching the scoring counts. These
fields are saved after the interaction and are never sent to the model.

Each submission also receives `document_metrics`: precision, recall, F1,
counts, and correct/incorrect citations at the **document level**. This score
ignores article numbers and counts multiple submitted articles of the same
document and year once. It compares the document and the trailing citation
year when the gold label provides a year; a missing gold year is ignored for
matching. The summary keeps the existing top-level article metrics and adds
aggregate document metrics under `document_metrics`, including macro and micro
precision, recall, and F1. Detailed model and tool interactions remain in
`rule_recall_conversations.jsonl`.

### Recalculate an old run offline

An old results file with `expected_answer` and `submitted_rule_ids` can be
rescored without loading FAISS or contacting either model server:

```bash
python3 -m legal_reasoning_harness rescore-recall \
  --results output/rule_recall_run/rule_recall_results.jsonl
```

This rewrites the results file in place with article and document scores,
removes `trace`, and creates `rule_recall_summary.jsonl` in the same folder.
The rewrite uses a temporary file so an invalid input row leaves the old
results intact. To write the compact results and summary to another folder,
add `--output-folder output/rescored_run`; the original results file is then
preserved. The conversation file is left as it was.

Macro precision is the average precision across scored judgments, giving each
judgment equal weight. Micro precision is total correct citations divided by
total submitted citations across scored judgments. For example, if one judgment
has 1 correct out of 1 submission and another has 4 out of 8, macro precision
is `(1 + 0.5) / 2 = 0.75`, while micro precision is `(1 + 4) / (1 + 8) ≈ 0.56`.
Recall uses the same distinction: macro averages per-judgment recall, while
micro divides total correct citations by total gold citations.

The benchmark runs entirely through this repository's Python tool loop; it
does not install the DeepSeek Harness SDK or require its MCP runtime.

## End-to-end judicial conclusion benchmark

`run-conclusion` uses `input/rule_conclusion.jsonl`. The evaluated agent sees
only `input.facts_clean` and the optional legal tools. It uses
`legal_reasoning_harness/skills/skill_judicial_conclusion_e2e.md` as its system
instructions and finishes with a Vietnamese judicial conclusion. The
`submit_rules` tool is excluded because this task ends with a written answer.
The judge receives the full `input` object, `expected_answer`,
`rubrics.criteria`, and the agent's final answer. Its system prompt comes from
`prompt/judge_conclusion_prompt.txt`. The gold answer and rubric are never in
the evaluated agent's messages.

Run a small subset first:

```bash
python3 -u -m legal_reasoning_harness run-conclusion \
  --tasks input/rule_conclusion.jsonl \
  --corpus-dir input/vietnamese-legal-corpus \
  --output-folder output/rule_conclusion_run \
  --embedding-base-url http://127.0.0.1:8001/v1 \
  --embedding-model nvidia/Nemotron-3-Embed-8B-BF16 \
  --base-url http://127.0.0.1:8000/v1 --model YOUR_AGENT_MODEL \
  --judge-base-url http://127.0.0.1:8002/v1 --judge-model YOUR_JUDGE_MODEL \
  --workers 4 --limit 10 --progress
```

Remove `--limit 10` for the full file. `--workers` processes independent
judgments in parallel and loads the corpus once in a shared process. The
agent may use any available legal or note-taking tool, or answer directly.
`--max-steps` includes the final answer turn; the last turn is sent without
tools so the agent can finish. Use `--extra-body` and `--judge-extra-body`
independently for model-specific reasoning settings. Credentials come from
`VLLM_API_KEY`, `JUDGE_API_KEY`, and `EMBEDDING_API_KEY` by default; the
corresponding `--*-api-key-env` flags change those variable names.

The output folder contains:

- `rule_conclusion_results.jsonl`: one conclusion, rubric scores, status,
  tool counts, and optional error per sample.
- `rule_conclusion_conversations.jsonl`: one OpenAI-format agent conversation
  with `messages` and `tools` per sample, without the gold answer or rubric.
- `rule_conclusion_summary.jsonl`: one aggregate row with the mean Conclusion
  Score, category means, status counts, and score completeness.

Each rubric criterion gets 0, 1, or 2 points. A sample's Conclusion Score is
`sum(criterion points) / (2 * criterion count)`. If the judge returns `null`
for a criterion because of a reference problem, that sample is marked
`needs_review` and omitted from the mean; `complete_score` becomes false.
The CLI exits nonzero if any selected sample lacks a score. This follows the
criterion scoring and aggregate definition in
[LegalConclusion](https://github.com/nhatminz/LegalConclusion).

### Rejudge saved conclusions

If the judge produced invalid JSON, rerun only those `judge_error` cases from
their saved conclusions. This calls only the judge model; it does not load the
legal corpus, call the embedding server, or rerun the conclusion agent.
Provide the **same complete task file** used for the original run, because
the rubric is read from that file. Use a new output folder to preserve the
original results:

```bash
python3 -u -m legal_reasoning_harness rejudge-conclusion \
  --tasks input/rule_conclusion.jsonl \
  --results output/rule_conclusion_run/rule_conclusion_results.jsonl \
  --output-folder output/rule_conclusion_rejudged \
  --judge-base-url http://127.0.0.1:8002/v1 \
  --judge-model YOUR_JUDGE_MODEL \
  --judge-max-tokens 8192 --workers 4 --progress
```

Previously scored rows are copied unchanged. The new folder receives
`rule_conclusion_results.jsonl` and `rule_conclusion_summary.jsonl` for all
saved samples. If the original `rule_conclusion_conversations.jsonl` exists
beside `--results`, it is copied unchanged too; use `--conversation-source`
to specify another path. The summary's `rejudge` field counts attempted,
recovered, and still unscored cases. Invalid judge text from this run is saved
under `judge_response` for diagnosis. Use `--rejudge-all` to score every saved
nonempty conclusion again, for example when changing judge models; this may
change scores that were already valid. The command exits nonzero if any sample
still lacks a score. If your judge endpoint supports JSON mode, you may pass
`--judge-extra-body '{"response_format":{"type":"json_object"}}'`.
