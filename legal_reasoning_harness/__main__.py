"""Run Vietnamese legal reasoning benchmarks against a local document corpus."""

import argparse
import json
import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent


def json_object(value):
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(
            f'expected JSON object (use lowercase true/false/null): {exc.msg}') from exc
    if not isinstance(parsed, dict):
        raise argparse.ArgumentTypeError('expected JSON object')
    return parsed


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    run = commands.add_parser('run-recall', aliases=['run-python', 'run-dsh'],
                              help='Run the rule recall tool loop')
    run.add_argument('--corpus-dir', type=Path,
                     default=ROOT / 'input' / 'vietnamese-legal-corpus')
    run.add_argument('--tasks', type=Path, default=ROOT / 'input' / 'rule_recall.jsonl')
    run.add_argument('--output-folder', type=Path, default=ROOT / 'output',
                     help='Directory for results, conversations, summary, and task notes')
    run.add_argument('--base-url', required=True, help='OpenAI-compatible chat API ending in /v1')
    run.add_argument('--token-count-url',
                     help='vLLM chat tokenizer endpoint (default: /tokenize on chat host)')
    run.add_argument('--model', required=True)
    run.add_argument('--extra-body', '--chat-extra-body', dest='chat_extra_body',
                     type=json_object, default=None,
                     help='JSON object of model-specific fields added to each chat request')
    run.add_argument('--api-key-env', default='VLLM_API_KEY')
    run.add_argument('--embedding-base-url', required=True,
                     help='OpenAI-compatible embedding API ending in /v1')
    run.add_argument('--embedding-model',
                     help='Embedding model served at that URL (default: corpus manifest)')
    run.add_argument('--embedding-api-key-env', default='EMBEDDING_API_KEY')
    run.add_argument('--search-threads', type=int, default=1)
    run.add_argument('--workers', type=int, default=1,
                     help='Number of judgments to process concurrently in separate processes')
    run.add_argument('--max-steps', type=int, default=24)
    run.add_argument('--max-tokens', type=int, default=4096)
    run.add_argument('--context-window', type=int, default=131072)
    run.add_argument('--chunk-score-max-tokens', type=int, default=2048,
                     help='Maximum generated tokens in each document-chunk scoring call')
    run.add_argument('--compaction-max-tokens', type=int, default=2048,
                     help='Maximum generated tokens in each history-compaction call')
    run.add_argument('--request-timeout', '--startup-timeout', dest='request_timeout',
                     type=int, default=600)
    run.add_argument('--debug', action='store_true')
    run.add_argument('--verbosity', type=int, choices=(0, 1, 2), default=0)
    run.add_argument('--progress', action='store_true',
                     help='Show completed judgments, total judgments, rate, and ETA')
    rescore = commands.add_parser('rescore-recall', aliases=['rescore-results'],
                                  help='Recompute rule recall scores and compact old results offline')
    rescore.add_argument('--results', type=Path, required=True,
                         help='Existing per-sample results JSONL with expected_answer and submitted_rule_ids')
    rescore.add_argument('--output-folder', type=Path,
                         help='Destination folder (default: parent folder of --results)')
    conclusion = commands.add_parser('run-conclusion',
                                     help='Predict a judicial conclusion, optionally use legal tools, and judge it by rubric')
    conclusion.add_argument('--tasks', type=Path, default=ROOT / 'input' / 'rule_conclusion.jsonl')
    conclusion.add_argument('--corpus-dir', type=Path,
                            default=ROOT / 'input' / 'vietnamese-legal-corpus')
    conclusion.add_argument('--output-folder', type=Path,
                            default=ROOT / 'output' / 'rule_conclusion_run')
    conclusion.add_argument('--base-url', required=True)
    conclusion.add_argument('--model', required=True)
    conclusion.add_argument('--judge-base-url', required=True)
    conclusion.add_argument('--judge-model', required=True)
    conclusion.add_argument('--embedding-base-url', required=True)
    conclusion.add_argument('--embedding-model', help='Default: model in corpus manifest')
    conclusion.add_argument('--api-key-env', default='VLLM_API_KEY')
    conclusion.add_argument('--judge-api-key-env', default='JUDGE_API_KEY')
    conclusion.add_argument('--embedding-api-key-env', default='EMBEDDING_API_KEY')
    conclusion.add_argument('--extra-body', type=json_object)
    conclusion.add_argument('--judge-extra-body', type=json_object)
    conclusion.add_argument('--max-steps', type=int, default=24)
    conclusion.add_argument('--max-tokens', type=int, default=4096)
    conclusion.add_argument('--judge-max-tokens', type=int, default=4096)
    conclusion.add_argument('--request-timeout', type=int, default=600)
    conclusion.add_argument('--workers', type=int, default=1)
    conclusion.add_argument('--search-threads', type=int, default=1)
    conclusion.add_argument('--limit', type=int, help='Evaluate only the first N tasks')
    conclusion.add_argument('--skill-path', type=Path,
                            default=ROOT / 'legal_reasoning_harness' / 'skills' / 'skill_judicial_conclusion_e2e.md')
    conclusion.add_argument('--judge-prompt', type=Path,
                            default=ROOT / 'prompt' / 'judge_conclusion_prompt.txt')
    conclusion.add_argument('--progress', action='store_true')
    conclusion.add_argument('--verbosity', type=int, choices=(0, 1), default=0)
    rejudge = commands.add_parser('rejudge-conclusion',
                                  help='Judge saved conclusions again without running the agent or loading the corpus')
    rejudge.add_argument('--tasks', type=Path, default=ROOT / 'input' / 'rule_conclusion.jsonl')
    rejudge.add_argument('--results', type=Path, required=True,
                         help='Existing rule_conclusion_results.jsonl')
    rejudge.add_argument('--output-folder', type=Path, required=True,
                         help='New folder for rejudged results and summary')
    rejudge.add_argument('--judge-base-url', required=True)
    rejudge.add_argument('--judge-model', required=True)
    rejudge.add_argument('--judge-api-key-env', default='JUDGE_API_KEY')
    rejudge.add_argument('--judge-extra-body', type=json_object)
    rejudge.add_argument('--judge-max-tokens', type=int, default=4096)
    rejudge.add_argument('--judge-retries', type=int, default=1)
    rejudge.add_argument('--request-timeout', type=int, default=600)
    rejudge.add_argument('--workers', type=int, default=1)
    rejudge.add_argument('--judge-prompt', type=Path,
                         default=ROOT / 'prompt' / 'judge_conclusion_prompt.txt')
    rejudge.add_argument('--rejudge-all', action='store_true',
                         help='Rejudge all nonempty conclusions, including previously scored ones')
    rejudge.add_argument('--conversation-source', type=Path,
                         help='Existing agent conversations to copy (default: sibling of --results)')
    rejudge.add_argument('--progress', action='store_true')
    args = parser.parse_args(argv)

    if args.command in ('rescore-recall', 'rescore-results'):
        from .rescore import rescore_results
        try:
            summary = rescore_results(args.results, args.output_folder)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        folder = args.output_folder or args.results.parent
        print(f'Rescored {summary["tasks"]} samples; compact results and summary saved in {folder}')
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if args.command == 'rejudge-conclusion':
        from .rejudge_conclusion import rejudge_results

        try:
            summary = rejudge_results(
                args.tasks, args.results, args.output_folder,
                judge_base_url=args.judge_base_url, judge_model=args.judge_model,
                judge_api_key=os.getenv(args.judge_api_key_env, 'dummy'),
                judge_extra_body=args.judge_extra_body,
                judge_max_tokens=args.judge_max_tokens,
                judge_retries=args.judge_retries,
                request_timeout=args.request_timeout, workers=args.workers,
                judge_prompt_path=args.judge_prompt,
                rejudge_all=args.rejudge_all,
                conversation_source=args.conversation_source,
                show_progress=args.progress)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        print('Conclusion summary:', json.dumps(summary, ensure_ascii=False), flush=True)
        return 0 if summary['complete_score'] else 1

    if args.command == 'run-conclusion':
        if not 1 <= args.workers <= 64 or not 1 <= args.search_threads <= 8:
            parser.error('--workers must be 1..64 and --search-threads must be 1..8')
        if args.limit is not None and args.limit < 1:
            parser.error('--limit must be positive')
        if min(args.max_steps, args.max_tokens, args.judge_max_tokens, args.request_timeout) < 1:
            parser.error('step, token, and timeout limits must be positive')
        for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
            os.environ[name] = str(args.search_threads)
        from .conclusion_runner import run_benchmark as run_conclusion
        try:
            summary = run_conclusion(
                args.tasks, args.output_folder, corpus_dir=args.corpus_dir,
                base_url=args.base_url, model=args.model,
                judge_base_url=args.judge_base_url, judge_model=args.judge_model,
                embedding_base_url=args.embedding_base_url,
                embedding_model=args.embedding_model,
                api_key=os.getenv(args.api_key_env, 'dummy'),
                judge_api_key=os.getenv(args.judge_api_key_env, 'dummy'),
                embedding_api_key=os.getenv(args.embedding_api_key_env, 'dummy'),
                max_steps=args.max_steps, max_tokens=args.max_tokens,
                judge_max_tokens=args.judge_max_tokens,
                extra_body=args.extra_body, judge_extra_body=args.judge_extra_body,
                request_timeout=args.request_timeout, workers=args.workers,
                search_threads=args.search_threads, limit=args.limit,
                show_progress=args.progress, verbosity=args.verbosity,
                skill_path=args.skill_path, judge_prompt_path=args.judge_prompt)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        return 0 if summary['complete_score'] else 1

    if not 1 <= args.search_threads <= 8:
        parser.error('--search-threads must be between 1 and 8')
    if not 1 <= args.workers <= 64:
        parser.error('--workers must be between 1 and 64')
    if (args.max_steps < 1 or args.max_tokens < 1 or args.context_window < 4096 or
            args.chunk_score_max_tokens < 1 or args.compaction_max_tokens < 1):
        parser.error('--max-steps and --max-tokens must be positive; --context-window >= 4096')
    if args.max_tokens >= args.context_window:
        parser.error('--max-tokens must be smaller than --context-window')
    if (args.context_window - args.max_tokens -
            max(512, int(args.context_window * 0.02)) < 512):
        parser.error('--max-tokens leaves no usable prompt space; reduce it or increase --context-window')
    if not 1 <= args.request_timeout <= 3600:
        parser.error('--request-timeout must be between 1 and 3600 seconds')
    if not args.tasks.is_file():
        parser.error(f'Tasks file missing: {args.tasks}')

    # Set native thread limits before importing FAISS/NumPy through the runner.
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(args.search_threads)

    from .hf_database import require_corpus
    from .rule_recall_runner import run_benchmark

    try:
        require_corpus(args.corpus_dir)
    except FileNotFoundError as exc:
        parser.error(str(exc))
    corpus = args.corpus_dir.resolve()
    folder = args.output_folder.resolve()
    if folder.is_relative_to(corpus):
        parser.error('--output-folder must be outside the corpus directory')
    if args.tasks.resolve() in {folder / name for name in
                                ('rule_recall_results.jsonl',
                                 'rule_recall_conversations.jsonl',
                                 'rule_recall_trajectories.jsonl.gz',
                                 'rule_recall_summary.jsonl')}:
        parser.error('--output-folder would overwrite the tasks file')

    summary = run_benchmark(
        args.tasks, args.output_folder, corpus_dir=args.corpus_dir,
        base_url=args.base_url, model=args.model,
        api_key=os.getenv(args.api_key_env, 'dummy'),
        embedding_base_url=args.embedding_base_url,
        embedding_model=args.embedding_model,
        embedding_api_key=os.getenv(args.embedding_api_key_env, 'dummy'),
        max_steps=args.max_steps, max_tokens=args.max_tokens,
        context_window=args.context_window,
        score_max_tokens=args.chunk_score_max_tokens,
        compact_max_tokens=args.compaction_max_tokens,
        chat_extra_body=args.chat_extra_body,
        token_count_url=args.token_count_url,
        request_timeout=args.request_timeout, debug=args.debug,
        verbosity=args.verbosity, search_threads=args.search_threads,
        workers=args.workers, show_progress=args.progress)
    return 1 if any(summary['statuses'].get(status, 0) for status in
                    ('llm_error', 'runtime_error', 'context_error', 'auxiliary_error',
                     'token_count_error', 'error',
                     'no_finish_reason')) else 0


if __name__ == '__main__':
    raise SystemExit(main())
