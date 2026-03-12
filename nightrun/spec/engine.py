"""Spec engine - validates and processes experiment specifications.

Parses user-provided configs, validates them against framework schemas,
and produces executable experiment specs.
"""
from dataclasses import dataclass, field
from typing import Optional, Any
from nightrun.spec.param_mapping import to_framework, to_canonical, validate_params
from nightrun.spec.config_extractor import extract_config, merge_configs


@dataclass
class ExperimentSpec:
    """Fully resolved experiment specification."""
    framework: str
    base_model: str
    dataset_path: str
    config: dict
    metric_name: str = "accuracy"
    seeds: list[int] = field(default_factory=lambda: [42])
    max_depth: int = 5
    budget_gpu_hours: Optional[float] = None

    def to_framework_config(self) -> dict:
        """Convert canonical config to framework-specific."""
        return to_framework(self.config, self.framework)


@dataclass
class SpecValidation:
    """Result of spec validation."""
    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


REQUIRED_FIELDS = {"framework", "base_model", "dataset_path"}
SUPPORTED_FRAMEWORKS = {"trl", "axolotl", "unsloth", "llama_factory"}
SUPPORTED_METRICS = {"accuracy", "f1", "loss", "perplexity", "bleu", "rouge", "custom"}


class SpecEngine:
    """Validates and processes experiment specifications."""

    def validate(self, spec: dict) -> SpecValidation:
        """Validate an experiment specification."""
        errors = []
        warnings = []

        # Check required fields
        for field_name in REQUIRED_FIELDS:
            if field_name not in spec:
                errors.append(f"Missing required field: {field_name}")

        # Validate framework
        framework = spec.get("framework", "")
        if framework and framework not in SUPPORTED_FRAMEWORKS:
            errors.append(f"Unsupported framework: {framework}. Use: {SUPPORTED_FRAMEWORKS}")

        # Validate metric
        metric = spec.get("metric_name", "accuracy")
        if metric not in SUPPORTED_METRICS:
            warnings.append(f"Non-standard metric: {metric}")

        # Validate config params
        config = spec.get("config", {})
        if config:
            canonical = to_canonical(config, framework) if framework else config
            param_errors = validate_params(canonical)
            errors.extend(param_errors)

        # Validate seeds
        seeds = spec.get("seeds", [42])
        if not seeds:
            errors.append("At least one seed is required")

        # Validate max_depth
        max_depth = spec.get("max_depth", 5)
        if max_depth < 1 or max_depth > 20:
            errors.append(f"max_depth must be 1-20, got {max_depth}")

        return SpecValidation(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
        )

    def build_spec(self, raw: dict) -> ExperimentSpec:
        """Build a validated ExperimentSpec from raw input."""
        validation = self.validate(raw)
        if not validation.valid:
            raise ValueError(f"Invalid spec: {validation.errors}")

        config = raw.get("config", {})
        framework = raw["framework"]

        return ExperimentSpec(
            framework=framework,
            base_model=raw["base_model"],
            dataset_path=raw["dataset_path"],
            config=to_canonical(config, framework),
            metric_name=raw.get("metric_name", "accuracy"),
            seeds=raw.get("seeds", [42]),
            max_depth=raw.get("max_depth", 5),
            budget_gpu_hours=raw.get("budget_gpu_hours"),
        )

    def apply_patch(self, spec: ExperimentSpec, patch: dict) -> ExperimentSpec:
        """Apply a config patch to create a new spec."""
        canonical_patch = to_canonical(patch, spec.framework)
        new_config = merge_configs(spec.config, canonical_patch)

        return ExperimentSpec(
            framework=spec.framework,
            base_model=spec.base_model,
            dataset_path=spec.dataset_path,
            config=new_config,
            metric_name=spec.metric_name,
            seeds=spec.seeds,
            max_depth=spec.max_depth,
            budget_gpu_hours=spec.budget_gpu_hours,
        )


def parse_axolotl_yaml(content: str) -> dict:
    """Parse Axolotl YAML config to canonical form."""
    raw = extract_config("config.yaml", content)
    return to_canonical(raw, "axolotl")


def parse_trl_config(content: str) -> dict:
    """Parse trl Python config to canonical form."""
    raw = extract_config("config.py", content)
    return to_canonical(raw, "trl")
