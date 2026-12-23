"""Independent best states, selected from a single validation report."""
import json
import math
import re
from pathlib import Path
from tempfile import TemporaryDirectory

from ..checkpoint import load_checkpoint, save_checkpoint


def validate_criteria(criteria, metrics):
    if not isinstance(criteria, dict) or not criteria:
        raise ValueError("criteria must be a nonempty mapping")
    for name, rule in criteria.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", name):
            raise ValueError("Criterion names must be safe directory names")
        if not isinstance(rule, dict) or set(rule) != {"metric", "mode", "test"}:
            raise ValueError("Each criterion requires exactly metric, mode, test")
        if rule["metric"] not in metrics or rule["mode"] not in ("min", "max") or type(rule["test"]) is not bool:
            raise ValueError("Invalid selection criterion")


class BestSelection:
    def __init__(self, criteria, weights=None, *, separate=False):
        self.weights = weights
        self.subdir = Path(weights) if separate else Path()
        self.criteria = criteria
        self.best = {}

    def should_stop(self, completed_epochs, patience):
        return patience is not None and all(
            name in self.best and completed_epochs - self.best[name]["epoch"] > patience
            for name in self.criteria
        )

    def update(self, summary, step, epoch, *, report=None):
        values = {name: summary["restoration"][rule["metric"]]["mean"]
                  for name, rule in self.criteria.items()}
        if any(not math.isfinite(value) for value in values.values()):
            raise FloatingPointError("Nonfinite selection metric")
        improved = []
        for name, rule in self.criteria.items():
            value, old = values[name], self.best.get(name)
            better = old is None or (value < old["value"] if rule["mode"] == "min" else value > old["value"])
            if better:
                self.best[name] = {"value": value, "step": step, "epoch": epoch}
                if report is not None:
                    self.best[name]["report"] = report
                improved.append(name)
        return improved

    def publish(self, output, state, *, resume=False):
        """Publish winners after last.pt, repairing interrupted writes on resume."""
        if self.weights is not None:
            state = {**state, "selected_weights": self.weights}
        for name, winner in self.best.items():
            current = winner["step"] == state["step"]
            if not current and not resume:
                continue
            directory = output / "best" / self.subdir / name
            checkpoint = directory / "checkpoint.pt"
            if resume:
                if "report" not in winner:
                    raise ValueError(f"Missing validation report path in checkpoint for {name}")
                report = output / winner["report"]
                if not all((report / file).is_file()
                           for file in ("protocol.json", "summary.json", "per_image.jsonl")):
                    raise ValueError(f"Missing historical validation report: {report}")
                saved_step = load_checkpoint(checkpoint)["step"] if checkpoint.is_file() else None
                if saved_step != winner["step"]:
                    if not current or (saved_step is not None and saved_step > state["step"]):
                        raise ValueError(f"Missing or mismatched historical best checkpoint for {name}")
                    save_checkpoint(checkpoint, state)
            else:
                save_checkpoint(checkpoint, state)
            with TemporaryDirectory(dir=directory) as staging:
                link = directory / "validation.json"
                temporary = Path(staging) / link.name
                temporary.write_text(json.dumps(winner, indent=2, allow_nan=False), encoding="utf-8")
                temporary.replace(link)


class WeightSelection:
    """Keep the original paths and checkpoint schema for single-weight runs."""

    def __init__(self, criteria, weights):
        self.criteria = criteria
        self.variants = {w: BestSelection(criteria, w, separate=len(weights) > 1) for w in weights}

    def pack(self, records):
        return next(iter(records.values())) if len(self.variants) == 1 else records

    @property
    def best(self):
        return self.pack({w: selection.best for w, selection in self.variants.items()})

    def should_stop(self, completed_epochs, patience):
        return all(s.should_stop(completed_epochs, patience) for s in self.variants.values())

    def publish(self, output, state):
        for selection in self.variants.values():
            selection.publish(output, state)

    def restore(self, output, state, records):
        for weights, selection in self.variants.items():
            selection.best = records if len(self.variants) == 1 else records.get(weights, {})
            selection.publish(output, state, resume=True)
