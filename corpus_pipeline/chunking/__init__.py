"""Local-model chunking stage: boundaries, contextualization, judge, export.

Modules land incrementally: ``embedder`` (sentence-transformers policy) first,
then sentence segmentation, the structure+semantic chunker, contextualization,
the standalone judge, the Qdrant export contract, and the stage runner.
"""