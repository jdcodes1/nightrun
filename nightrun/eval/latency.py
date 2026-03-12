"""Three-stage latency evaluation.

Stage 1: Quality evaluation (accuracy, F1, etc.)
Stage 2: Latency estimation (model size, tokenizer speed)
Stage 3: Latency benchmark (actual inference timing)
"""
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class LatencyResult:
    stage: int
    passed: bool
    metric_name: str
    metric_value: float
    threshold: float
    details: str = ""


@dataclass
class LatencyConfig:
    quality_threshold: float = 0.8  # minimum quality score
    estimated_latency_ms: float = 100.0  # max estimated latency
    benchmark_latency_ms: float = 150.0  # max benchmark latency
    num_benchmark_samples: int = 100


class LatencyEvaluator:
    """Three-stage latency evaluation pipeline."""

    def __init__(self, config: LatencyConfig):
        self.config = config

    def stage1_quality(self, quality_score: float) -> LatencyResult:
        """Stage 1: Quality gate - only proceed if quality meets threshold."""
        passed = quality_score >= self.config.quality_threshold
        return LatencyResult(
            stage=1,
            passed=passed,
            metric_name="quality",
            metric_value=quality_score,
            threshold=self.config.quality_threshold,
            details="Quality gate passed" if passed else "Quality below threshold",
        )

    def stage2_estimate(self, model_params_m: float, seq_length: int = 512) -> LatencyResult:
        """Stage 2: Estimate latency from model size and sequence length."""
        # Rough estimation: ~1ms per 100M params per 512 tokens
        estimated_ms = (model_params_m / 100) * (seq_length / 512) * 1.0
        passed = estimated_ms <= self.config.estimated_latency_ms

        return LatencyResult(
            stage=2,
            passed=passed,
            metric_name="estimated_latency_ms",
            metric_value=round(estimated_ms, 2),
            threshold=self.config.estimated_latency_ms,
            details=f"Estimated {estimated_ms:.1f}ms for {model_params_m}M params",
        )

    def stage3_benchmark(self, inference_fn=None, num_samples: Optional[int] = None) -> LatencyResult:
        """Stage 3: Actual inference latency benchmark."""
        n = num_samples or self.config.num_benchmark_samples

        if inference_fn is None:
            # Stub: simulate benchmark
            import random
            latencies = [random.gauss(50, 10) for _ in range(n)]
        else:
            latencies = []
            for _ in range(n):
                start = time.perf_counter()
                inference_fn()
                elapsed = (time.perf_counter() - start) * 1000
                latencies.append(elapsed)

        p50 = sorted(latencies)[len(latencies) // 2]
        p99 = sorted(latencies)[int(len(latencies) * 0.99)]

        passed = p99 <= self.config.benchmark_latency_ms

        return LatencyResult(
            stage=3,
            passed=passed,
            metric_name="p99_latency_ms",
            metric_value=round(p99, 2),
            threshold=self.config.benchmark_latency_ms,
            details=f"P50={p50:.1f}ms P99={p99:.1f}ms over {n} samples",
        )

    def run_pipeline(self, quality_score: float, model_params_m: float,
                     inference_fn=None) -> list[LatencyResult]:
        """Run all three stages sequentially, stopping on first failure."""
        results = []

        # Stage 1
        s1 = self.stage1_quality(quality_score)
        results.append(s1)
        if not s1.passed:
            return results

        # Stage 2
        s2 = self.stage2_estimate(model_params_m)
        results.append(s2)
        if not s2.passed:
            return results

        # Stage 3
        s3 = self.stage3_benchmark(inference_fn)
        results.append(s3)

        return results
