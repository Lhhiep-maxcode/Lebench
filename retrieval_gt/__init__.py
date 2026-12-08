"""Build a retrieval ground truth (queries + graded qrels) for Vietnamese statute retrieval.

Stages (see README-retrieval-gt.md):
  S0 build-corpus  article-level corpus from the legal corpus snapshot
  S1 mine          citation contexts from court judgments
  S2 rewrite       LLM turns masked contexts into standalone queries
  S3 verify        LLM grades the cited article (and its neighbours)
  S6 export        BEIR-format corpus / queries / qrels
     bm25-run      lexical run used for pooling (and as a baseline)
  S4 judge-pool    LLM judges pooled top-k results of retrieval runs
  S5 audit-export / audit-score   human audit and LLM-human agreement
"""

__version__ = '1.0.0'
