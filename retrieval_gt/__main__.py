"""Command line: ``python -m retrieval_gt <command> [options]``. See README-retrieval-gt.md."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

from .config import ROLES, Paths, env, llm_settings, load_env


def _print(value):
    print(json.dumps(value, ensure_ascii=False, indent=2, default=str))


def _workers():
    return int(env('RGT_WORKERS', str(min(16, os.cpu_count() or 4))))


def cmd_show_config(args, paths):
    info = {'paths': {k: str(v) for k, v in paths.__dict__.items() if k != 'benchmark_files'},
            'benchmark_files': [str(p) for p in paths.benchmark_files], 'llm': {}}
    for role in ROLES:
        try:
            info['llm'][role] = llm_settings(role).describe()
        except ValueError as exc:
            info['llm'][role] = {'error': str(exc)}
    _print(info)


def cmd_check_llm(args, paths):
    from .llm import LLMClient, LLMError
    roles = ROLES if args.role == 'all' else (args.role,)
    failed = False
    for role in roles:
        settings = llm_settings(role)
        messages = [{'role': 'system', 'content': 'Trả lời bằng JSON.'},
                    {'role': 'user', 'content': 'Trả về đúng JSON {"ok": true, "model_language": "vi"}.'}]
        try:
            reply, usage = LLMClient(settings).complete_json(messages, task='check')
            print(f'[{role}] OK provider={settings.provider} model={settings.model} reply={reply} '
                  f'usage={usage.as_dict()}')
        except (LLMError, ValueError) as exc:
            failed = True
            print(f'[{role}] FAILED provider={settings.provider} model={settings.model}: {exc}', file=sys.stderr)
    return 1 if failed else 0


def cmd_build_corpus(args, paths):
    from .law_corpus import build_corpus
    exclude = () if args.include_translations else ('Bản dịch văn bản',)
    _print(build_corpus(paths, workers=args.workers, exclude_types=exclude, max_shards=args.max_shards,
                        progress=args.progress))


def cmd_mine(args, paths):
    from .mine import DEFAULT_CATEGORY_RATES, parse_rates, run_mine
    rates = dict(DEFAULT_CATEGORY_RATES)
    rates.update(parse_rates(args.category_rates))
    _print(run_mine(paths, target=args.target, sample_rate=args.sample_rate, category_rates=rates,
                    per_unit_cap=args.per_unit_cap, per_judgment_cap=args.per_judgment_cap,
                    max_judgments_per_file=args.max_judgments_per_file, max_files=args.max_files,
                    workers=args.workers, seed=args.seed, ambiguity_days=args.ambiguity_days,
                    keep_procedural=args.keep_procedural, max_provisions=args.max_provisions,
                    context_chars=args.context_chars, facts_chars=args.facts_chars,
                    chain_exclusion=not args.no_chain_exclusion, save_pool=args.save_pool,
                    progress=args.progress))


def _stage_result(summary):
    _print(summary)
    return 2 if summary.get('stopped') == 'fatal_error' else 0


def cmd_rewrite(args, paths):
    from .stages import run_rewrite
    return _stage_result(run_rewrite(paths, llm_settings('rewrite'), limit=args.limit, max_cost=args.max_cost,
                                     max_common_run=args.max_common_run, leak_retries=args.leak_retries,
                                     progress=args.progress))


def cmd_verify(args, paths):
    from .stages import run_verify
    return _stage_result(run_verify(paths, llm_settings('verify'), neighbours=args.neighbours,
                                    min_grade=args.min_grade, max_article_chars=args.max_article_chars,
                                    seed=args.seed, limit=args.limit, max_cost=args.max_cost,
                                    progress=args.progress))


def cmd_export(args, paths):
    from .export import run_export
    _print(run_export(paths, dev_fraction=args.dev_fraction, min_grade=args.min_grade, seed=args.seed,
                      skip_corpus=args.skip_corpus, progress=args.progress))


def cmd_bm25_run(args, paths):
    from .bm25 import run_bm25
    queries = Path(args.queries) if args.queries else None
    _print(run_bm25(paths, queries_path=queries, top_k=args.top_k, name=args.name, workers=args.workers,
                    progress=args.progress))


def cmd_judge_pool(args, paths):
    from .stages import run_judge
    runs = [Path(r) for r in args.runs] if args.runs else sorted((paths.work_dir / 'runs').glob('*.trec'))
    if not runs:
        print('no runs: pass --runs or put TREC run files in <work>/runs/', file=sys.stderr)
        return 1
    return _stage_result(run_judge(paths, llm_settings('judge'), runs, depth=args.depth,
                                   batch_size=args.batch_size, max_article_chars=args.max_article_chars,
                                   split=args.split, max_queries=args.max_queries, limit=args.limit,
                                   max_cost=args.max_cost, seed=args.seed, progress=args.progress))


def cmd_evaluate(args, paths):
    from .audit import evaluate_run
    qrels = Path(args.qrels) if args.qrels else paths.work_dir / 'export' / 'qrels' / f'{args.split}.tsv'
    _print(evaluate_run(args.run, qrels, min_grade=args.min_grade))


def cmd_audit_export(args, paths):
    from .audit import run_audit_export
    _print(run_audit_export(paths, n=args.n, split=args.split, extra_per_query=args.extra_per_query,
                            seed=args.seed))


def cmd_audit_score(args, paths):
    from .audit import run_audit_score
    _print(run_audit_score(args.file, min_grade=args.min_grade))


def build_parser():
    parser = argparse.ArgumentParser(prog='python -m retrieval_gt',
                                     description='Build retrieval ground truth for Vietnamese statute retrieval.')
    parser.add_argument('--env-file', help='.env file to load (default: $RGT_ENV_FILE or <repo>/.env)')
    parser.add_argument('--work-dir', help='override RGT_WORK_DIR for this command')
    parser.add_argument('-v', '--verbose', action='store_true')
    sub = parser.add_subparsers(dest='command', required=True)

    def add(name, func, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(func=func)
        p.add_argument('--progress', action='store_true', help='show a progress bar')
        return p

    add('show-config', cmd_show_config, 'print resolved paths and LLM settings (no secrets)')
    p = add('check-llm', cmd_check_llm, 'send one tiny request per LLM role')
    p.add_argument('--role', choices=('all',) + ROLES, default='all')

    p = add('build-corpus', cmd_build_corpus, 'S0: article-level corpus + law version index')
    p.add_argument('--workers', type=int, default=_workers())
    p.add_argument('--max-shards', type=int, help='only the first N shards (tests)')
    p.add_argument('--include-translations', action='store_true', help='keep "Bản dịch văn bản" documents')

    p = add('mine', cmd_mine, 'S1: mine citation contexts from judgments')
    p.add_argument('--target', type=int, default=10000, help='candidates to select')
    p.add_argument('--sample-rate', type=float, default=0.05, help='share of judgments read (other categories)')
    p.add_argument('--category-rates', default='', help='e.g. "Labor=1.0,Commercial=0.5" (merged into defaults)')
    p.add_argument('--per-unit-cap', type=int, default=5)
    p.add_argument('--per-judgment-cap', type=int, default=2)
    p.add_argument('--max-judgments-per-file', type=int)
    p.add_argument('--max-files', type=int)
    p.add_argument('--workers', type=int, default=_workers())
    p.add_argument('--seed', type=int, default=13)
    p.add_argument('--ambiguity-days', type=int, default=730)
    p.add_argument('--keep-procedural', action='store_true')
    p.add_argument('--max-provisions', type=int, default=6, help='skip paragraphs citing more articles')
    p.add_argument('--context-chars', type=int, default=1500)
    p.add_argument('--facts-chars', type=int, default=800)
    p.add_argument('--no-chain-exclusion', action='store_true',
                   help='only drop benchmark judgments themselves, not judgments sharing their case numbers')
    p.add_argument('--save-pool', action='store_true', help='also write every mined candidate to pool.jsonl')

    for name, func, help_text in (('rewrite', cmd_rewrite, 'S2: LLM writes queries from masked contexts'),
                                  ('verify', cmd_verify, 'S3: LLM grades cited article and neighbours')):
        p = add(name, func, help_text)
        p.add_argument('--limit', type=int, help='send at most N pending items in this call')
        p.add_argument('--max-cost', type=float, help='stop after this estimated USD (needs RGT_LLM_PRICE_*)')
        if name == 'rewrite':
            p.add_argument('--max-common-run', type=int, default=8,
                           help='reject a query sharing this many consecutive tokens with the gold article')
            p.add_argument('--leak-retries', type=int, default=1)
        else:
            p.add_argument('--seed', type=int, default=13, help='seed of the label shuffling')
            p.add_argument('--neighbours', type=int, default=2)
            p.add_argument('--min-grade', type=int, default=2)
            p.add_argument('--max-article-chars', type=int, default=3500)

    p = add('export', cmd_export, 'S6: BEIR corpus, queries, qrels')
    p.add_argument('--dev-fraction', type=float, default=0.25)
    p.add_argument('--min-grade', type=int, default=2)
    p.add_argument('--seed', type=int, default=13)
    p.add_argument('--skip-corpus', action='store_true', help='do not rewrite the large corpus.jsonl')

    p = add('bm25-run', cmd_bm25_run, 'BM25 TREC run over exported queries (pool source / baseline)')
    p.add_argument('--queries', help='queries.jsonl (default: export/queries.jsonl)')
    p.add_argument('--top-k', type=int, default=100)
    p.add_argument('--name', default='bm25')
    p.add_argument('--workers', type=int, default=_workers())

    p = add('judge-pool', cmd_judge_pool, 'S4: LLM judges pooled top-k of retrieval runs')
    p.add_argument('--runs', nargs='*', help='TREC run files (default: <work>/runs/*.trec)')
    p.add_argument('--depth', type=int, default=10)
    p.add_argument('--batch-size', type=int, default=10)
    p.add_argument('--max-article-chars', type=int, default=3500)
    p.add_argument('--split', choices=('test', 'dev'))
    p.add_argument('--max-queries', type=int)
    p.add_argument('--limit', type=int, help='send at most N judging calls in this call')
    p.add_argument('--max-cost', type=float)
    p.add_argument('--seed', type=int, default=13)

    p = add('evaluate', cmd_evaluate, 'Recall@k / nDCG@10 / MRR@10 of a TREC run')
    p.add_argument('--run', required=True)
    p.add_argument('--qrels')
    p.add_argument('--split', default='test', choices=('test', 'dev'))
    p.add_argument('--min-grade', type=int, default=2)

    p = add('audit-export', cmd_audit_export, 'S5: human audit sheet (CSV)')
    p.add_argument('--n', type=int, default=300)
    p.add_argument('--split', default='test')
    p.add_argument('--extra-per-query', type=int, default=1)
    p.add_argument('--seed', type=int, default=13)

    p = add('audit-score', cmd_audit_score, 'S5: LLM-human agreement of a filled audit sheet')
    p.add_argument('--file', required=True)
    p.add_argument('--min-grade', type=int, default=2)
    return parser


def main(argv=None):
    # Load the .env first so its values (e.g. RGT_WORKERS) can serve as option defaults.
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument('--env-file')
    pre.add_argument('--work-dir')
    known, _ = pre.parse_known_args(argv)
    load_env(known.env_file)
    if known.work_dir:
        os.environ['RGT_WORK_DIR'] = known.work_dir
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    logging.getLogger('httpx').setLevel(logging.WARNING)
    logging.getLogger('LiteLLM').setLevel(logging.WARNING)
    paths = Paths.from_env()
    try:
        return args.func(args, paths) or 0
    except (FileNotFoundError, ValueError) as exc:
        print(f'error: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
