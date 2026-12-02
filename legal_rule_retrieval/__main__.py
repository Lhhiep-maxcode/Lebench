"""Run document-level legal retrieval against a downloaded Hugging Face corpus."""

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
    run = commands.add_parser('run-python', aliases=['run-dsh'],
                              help='Run the document-level legal tool loop in Python')
    run.add_argument('--corpus-dir', type=Path,
                     default=ROOT / 'input' / 'vietnamese-legal-corpus')
    run.add_argument('--tasks', type=Path, default=ROOT / 'input' / 'rule_recall.jsonl')
    run.add_argument('--output-folder', type=Path, default=ROOT / 'output',
                     help='Directory for results, conversations, summary, and task notes')
    run.add_argument('--base-url', required=True, help='OpenAI-compatible chat API ending in /v1')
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
    run.add_argument('--request-timeout', '--startup-timeout', dest='request_timeout',
                     type=int, default=600)
    run.add_argument('--debug', action='store_true')
    run.add_argument('--verbosity', type=int, choices=(0, 1, 2), default=0)
    run.add_argument('--progress', action='store_true',
                     help='Show completed judgments, total judgments, rate, and ETA')
    rescore = commands.add_parser('rescore-results',
                                  help='Recompute scores and compact an old results JSONL offline')
    rescore.add_argument('--results', type=Path, required=True,
                         help='Existing per-sample results JSONL with expected_answer and submitted_rule_ids')
    rescore.add_argument('--output-folder', type=Path,
                         help='Destination folder (default: parent folder of --results)')
    args = parser.parse_args(argv)

    if args.command == 'rescore-results':
        from .rescore import rescore_results
        try:
            summary = rescore_results(args.results, args.output_folder)
        except (FileNotFoundError, ValueError) as exc:
            parser.error(str(exc))
        folder = args.output_folder or args.results.parent
        print(f'Rescored {summary["tasks"]} samples; compact results and summary saved in {folder}')
        print(json.dumps(summary, ensure_ascii=False))
        return 0

    if not 1 <= args.search_threads <= 8:
        parser.error('--search-threads must be between 1 and 8')
    if not 1 <= args.workers <= 64:
        parser.error('--workers must be between 1 and 64')
    if args.max_steps < 1 or args.max_tokens < 1 or args.context_window < 4096:
        parser.error('--max-steps and --max-tokens must be positive; --context-window >= 4096')
    if args.max_tokens >= args.context_window:
        parser.error('--max-tokens must be smaller than --context-window')
    if not 1 <= args.request_timeout <= 3600:
        parser.error('--request-timeout must be between 1 and 3600 seconds')
    if not args.tasks.is_file():
        parser.error(f'Tasks file missing: {args.tasks}')

    # Set native thread limits before importing FAISS/NumPy through the runner.
    for name in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[name] = str(args.search_threads)

    from .hf_database import require_corpus
    from .python_runner import run_benchmark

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
        chat_extra_body=args.chat_extra_body,
        request_timeout=args.request_timeout, debug=args.debug,
        verbosity=args.verbosity, search_threads=args.search_threads,
        workers=args.workers, show_progress=args.progress)
    return 1 if any(summary['statuses'].get(status, 0) for status in
                    ('llm_error', 'runtime_error', 'error', 'no_finish_reason')) else 0


if __name__ == '__main__':
    raise SystemExit(main())
