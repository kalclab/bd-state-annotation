"""Period-level mood trend detection trained on LLM-annotated (silver) periods.

Every 14-day period of a user is labelled with a trend_direction and a
dominant_state. Two model families are trained on the pseudo-labels and
evaluated against them (author-grouped cross-validation) and against the
psychiatrist-reviewed periods:

* ``train.py``: a frozen sentence encoder embeds every post and a lightweight
  temporal head (GRU / small Transformer / mean pool) reads the post sequence;
* ``finetune.py``: a long-context model is fine-tuned on the whole period
  text (ModernBERT end-to-end, or a decoder LLM such as Qwen3-4B with LoRA);
  ``sft.py`` is the generative chain-of-thought variant.

``two_stage.py`` and ``zeroshot.py`` are reference baselines.

``learning_curve.py`` summarises runs made with ``--train-frac`` (performance
against the amount of silver training data); ``report.py`` re-scores saved
out-of-fold predictions. Entry point: ``python -m src.trend_model.train --help``
"""
