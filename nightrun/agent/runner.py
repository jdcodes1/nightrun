"""Agent runner - orchestrates the autonomous experiment loop.

The runner manages the experiment tree traversal:
1. Get hypothesis from LLM
2. Apply config patch
3. Run evaluation
4. Score with CAEI
5. Check infeasibility
6. Decide next node to explore
"""
import uuid
import asyncio
from typing import Optional
from dataclasses import dataclass, field

from nightrun.agent.caei import compute_caei, CAEIInput
from nightrun.agent.notebook import LabNotebook, NotebookEntry
from nightrun.agent.prompts import (
    SYSTEM_PROMPT, HYPOTHESIS_PROMPT, extract_diff, detect_infeasible, format_history
)
from nightrun.agent.infeasibility import run_all_checks
from nightrun.eval.harness import HarnessConfig, HarnessRunner, get_harness
from nightrun.eval.stats import welch_t_test
from nightrun.spec.engine import ExperimentSpec, SpecEngine


@dataclass
class RunnerConfig:
    dry_run: bool = True
    max_depth: int = 5
    max_experiments: int = 50
    anthropic_api_key: str = ""
    model: str = "claude-sonnet-4-20250514"


@dataclass
class ExperimentResult:
    node_id: str
    hypothesis: str
    config_patch: dict
    metric_value: Optional[float] = None
    caei_score: float = 0.0
    p_value: float = 1.0
    effect_size: float = 0.0
    parent_id: Optional[str] = None
    depth: int = 0
    infeasible: bool = False
    infeasibility_reason: str = ""


class AgentRunner:
    """Runs the autonomous experiment loop."""

    def __init__(self, spec: ExperimentSpec, config: RunnerConfig):
        self.spec = spec
        self.config = config
        self.notebook = LabNotebook()
        self.engine = SpecEngine()
        self.results: list[ExperimentResult] = []
        self._running = False

    async def run(self) -> list[ExperimentResult]:
        """Run the full experiment loop."""
        self._running = True

        # Run baseline
        baseline = await self._run_experiment(
            hypothesis="Baseline evaluation with initial config",
            config_patch={},
            parent_id=None,
            depth=0,
        )
        self.results.append(baseline)

        # Experiment loop
        current_depth = 1
        parent_id = baseline.node_id

        while self._running and len(self.results) < self.config.max_experiments:
            # Check infeasibility
            metric_values = [r.metric_value for r in self.results if r.metric_value is not None]
            config_patches = [r.config_patch for r in self.results]

            check = run_all_checks(
                metric_values=metric_values,
                gpu_hours_used=0.0,  # TODO: track real GPU hours
                budget_gpu_hours=self.spec.budget_gpu_hours,
                current_depth=current_depth,
                max_depth=self.config.max_depth,
                config_patches=config_patches,
            )

            if check and check.is_infeasible:
                break

            # Get hypothesis from LLM (or mock in dry-run)
            hypothesis, config_patch = await self._get_hypothesis(parent_id, current_depth)

            if hypothesis is None:
                break

            # Run experiment
            result = await self._run_experiment(
                hypothesis=hypothesis,
                config_patch=config_patch,
                parent_id=parent_id,
                depth=current_depth,
            )
            self.results.append(result)

            # Update parent for next iteration (follow best path)
            if result.metric_value and (
                not baseline.metric_value or result.metric_value > baseline.metric_value
            ):
                parent_id = result.node_id
                current_depth += 1

        self._running = False
        return self.results

    def stop(self):
        """Stop the experiment loop."""
        self._running = False

    async def _run_experiment(
        self, hypothesis: str, config_patch: dict,
        parent_id: Optional[str], depth: int
    ) -> ExperimentResult:
        """Run a single experiment."""
        node_id = str(uuid.uuid4())

        # Apply patch to spec
        patched_spec = self.engine.apply_patch(self.spec, config_patch) if config_patch else self.spec

        # Run evaluation
        harness_config = HarnessConfig(
            dataset_path=self.spec.dataset_path,
            metric_name=self.spec.metric_name,
            seeds=self.spec.seeds,
            framework=self.spec.framework,
        )
        harness = get_harness(harness_config, dry_run=self.config.dry_run)
        runner = HarnessRunner(harness)
        eval_result = await runner.run_multi_seed()

        metric_value = eval_result.get("mean_value")

        # Compare with parent
        parent_metric = None
        p_value = 1.0
        effect_size = 0.0

        if parent_id and metric_value is not None:
            parent_results = [r for r in self.results if r.node_id == parent_id]
            if parent_results:
                parent_metric = parent_results[0].metric_value
                # Get per-seed values for statistical test
                parent_seeds = eval_result["per_seed"]  # Simplified
                current_seeds = eval_result["per_seed"]
                if len(parent_seeds) >= 2 and len(current_seeds) >= 2:
                    stat = welch_t_test(
                        [s["value"] for s in parent_seeds],
                        [s["value"] for s in current_seeds],
                    )
                    p_value = stat.p_value
                    effect_size = stat.effect_size

        # Compute CAEI
        metric_delta = (metric_value - parent_metric) if (metric_value and parent_metric) else 0.0
        caei = compute_caei(CAEIInput(
            metric_delta=metric_delta,
            p_value=p_value,
            gpu_hours=0.1,  # dry-run estimate
            novelty_score=0.5,
            depth=depth,
            parent_metric=parent_metric,
        ))

        # Record in notebook
        self.notebook.record(NotebookEntry(
            node_id=node_id,
            hypothesis=hypothesis,
            config_patch=config_patch,
            metric_name=self.spec.metric_name,
            metric_value=metric_value,
            parent_id=parent_id,
            depth=depth,
        ))

        return ExperimentResult(
            node_id=node_id,
            hypothesis=hypothesis,
            config_patch=config_patch,
            metric_value=metric_value,
            caei_score=caei,
            p_value=p_value,
            effect_size=effect_size,
            parent_id=parent_id,
            depth=depth,
        )

    async def _get_hypothesis(self, parent_id: str, depth: int) -> tuple[Optional[str], dict]:
        """Get next hypothesis from LLM or generate mock."""
        if self.config.dry_run:
            # Generate mock hypothesis
            import random
            rng = random.Random(len(self.results))
            params = ["learning_rate", "weight_decay", "warmup_steps", "lora_r", "lora_alpha"]
            param = rng.choice(params)

            if param == "learning_rate":
                value = rng.choice([1e-5, 5e-5, 1e-4, 2e-4, 5e-4])
            elif param == "weight_decay":
                value = rng.choice([0.0, 0.01, 0.05, 0.1])
            elif param == "warmup_steps":
                value = rng.choice([0, 50, 100, 200])
            elif param == "lora_r":
                value = rng.choice([4, 8, 16, 32, 64])
            else:
                value = rng.choice([8, 16, 32, 64, 128])

            return f"Try {param}={value}", {param: value}

        # Real LLM call
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=self.config.anthropic_api_key)

            stats = self.notebook.get_stats(self.spec.metric_name)
            best = self.notebook.get_best(self.spec.metric_name)

            prompt = HYPOTHESIS_PROMPT.format(
                framework=self.spec.framework,
                base_model=self.spec.base_model,
                metric_name=self.spec.metric_name,
                best_value=best[0] if best else "N/A",
                best_node_id=best[1][:8] if best else "N/A",
                depth=depth,
                max_depth=self.config.max_depth,
                history_summary=format_history([
                    {"node_id": e.node_id, "hypothesis": e.hypothesis,
                     "metric_name": e.metric_name, "metric_value": e.metric_value}
                    for e in self.notebook.entries
                ]),
                metric_mean=stats.mean if stats else 0,
                metric_std=stats.std if stats else 0,
                experiment_count=len(self.notebook.entries),
                current_config=str(self.spec.config),
            )

            response = client.messages.create(
                model=self.config.model,
                max_tokens=1024,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )

            text = response.content[0].text

            # Check infeasibility
            infeasible_reason = detect_infeasible(text)
            if infeasible_reason:
                return None, {}

            # Extract config diff
            diff = extract_diff(text)
            if diff is None:
                return None, {}

            # Extract hypothesis (first line or sentence)
            hypothesis = text.split('\n')[0][:200]
            return hypothesis, diff

        except Exception as e:
            return f"Error: {e}", {}
