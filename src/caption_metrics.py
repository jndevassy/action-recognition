"""
Caption evaluation metrics for video captioning.

Computes BLEU-1 through BLEU-4 and METEOR scores using nltk, replacing the
original COCOScorer/cocoeval dependency with a cleaner, pure-Python approach.

Usage:
    scorer = CaptionScorer()
    scorer.add(video_id="clip_01", prediction="player shoots the ball",
               references=["player takes a jump shot", "player shoots the basketball"])
    results = scorer.compute()
    print(results)
    # {'BLEU-1': 0.45, 'BLEU-2': 0.32, 'BLEU-3': 0.21, 'BLEU-4': 0.14, 'METEOR': 0.38}
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import nltk
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score as single_meteor

logger = logging.getLogger(__name__)


def _ensure_nltk_data() -> None:
    """Download required nltk resources if not already present."""
    for resource in ("punkt", "punkt_tab", "wordnet", "omw-1.4"):
        try:
            nltk.data.find(f"tokenizers/{resource}" if "punkt" in resource else f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)


@dataclass
class _Sample:
    video_id: str
    prediction: str
    references: list[str]


@dataclass
class CaptionScorer:
    """
    Accumulates (prediction, references) pairs and computes corpus-level
    BLEU-1..4 and average METEOR scores.

    Improvement over the original COCOScorer wrapper:
    - Pure Python (no Java subprocess for METEOR)
    - No stdout/stderr suppression hacks
    - Supports per-sample and corpus-level reporting
    - Uses nltk smoothing to handle short captions gracefully
    """

    samples: list[_Sample] = field(default_factory=list)

    def add(self, video_id: str, prediction: str, references: list[str]) -> None:
        """Add a single prediction with one or more reference captions."""
        self.samples.append(_Sample(video_id, prediction, references))

    def compute(self) -> dict[str, float]:
        """
        Compute corpus-level metrics over all added samples.

        Returns:
            Dict with keys 'BLEU-1', 'BLEU-2', 'BLEU-3', 'BLEU-4', 'METEOR'.
        """
        if not self.samples:
            logger.warning("No samples to evaluate.")
            return {"BLEU-1": 0.0, "BLEU-2": 0.0, "BLEU-3": 0.0, "BLEU-4": 0.0, "METEOR": 0.0}

        _ensure_nltk_data()
        smoothing = SmoothingFunction().method1

        all_refs: list[list[list[str]]] = []
        all_hyps: list[list[str]] = []
        meteor_scores: list[float] = []

        for s in self.samples:
            hyp_tokens = s.prediction.lower().split()
            ref_token_lists = [r.lower().split() for r in s.references]

            all_hyps.append(hyp_tokens)
            all_refs.append(ref_token_lists)

            meteor = single_meteor(ref_token_lists, hyp_tokens)
            meteor_scores.append(meteor)

        bleu_results: dict[str, float] = {}
        for n in range(1, 5):
            weights = tuple(1.0 / n if i < n else 0.0 for i in range(4))
            score = corpus_bleu(all_refs, all_hyps, weights=weights, smoothing_function=smoothing)
            bleu_results[f"BLEU-{n}"] = round(score, 4)

        avg_meteor = sum(meteor_scores) / len(meteor_scores) if meteor_scores else 0.0
        bleu_results["METEOR"] = round(avg_meteor, 4)

        return bleu_results

    def compute_per_sample(self) -> list[dict[str, float | str]]:
        """Compute per-sample METEOR scores (useful for debugging)."""
        _ensure_nltk_data()
        results = []
        for s in self.samples:
            hyp_tokens = s.prediction.lower().split()
            ref_token_lists = [r.lower().split() for r in s.references]
            meteor = single_meteor(ref_token_lists, hyp_tokens)
            results.append({
                "video_id": s.video_id,
                "prediction": s.prediction,
                "METEOR": round(meteor, 4),
            })
        return results

    def reset(self) -> None:
        """Clear all accumulated samples."""
        self.samples.clear()
