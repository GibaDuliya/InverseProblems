"""Train an on-policy SOC student and select it by validation reward."""
from copy import deepcopy
from dataclasses import asdict
from itertools import islice
import hashlib
import json
from pathlib import Path

import torch

from bridge_restore.rng import capture_rng_state, restore_rng_state
from bridge_restore.checkpoint import recover_training_log, save_checkpoint
from bridge_restore.data.build import training_iterator
from bridge_restore.evaluation.report import safe
from bridge_restore.evaluation.config import normalize_weights
from bridge_restore.evaluation.selection import WeightSelection
from bridge_restore.training import EMA

from .adjoint_matching import adjoint_matching_loss
from .checkpoint import load_soc_checkpoint, student_parameters
from .evaluation import build_evaluator, evaluate_model, evaluation_ids, to_device


class SOCTrainer:
    def __init__(self, teacher, student, sampler, reward, data, config, provenance):
        self.teacher = teacher.requires_grad_(False).eval()
        self.student = student.eval()
        self.ema = EMA(student, config.training.ema_decay)
        self.evaluation_model = deepcopy(student).requires_grad_(False)
        self.sampler, self.reward, self.data = sampler, reward, data
        self.config, self.provenance = config, provenance
        self.interpolation_generator = None
        if config.training.adjoint_interpolation == "brownian_bridge":
            self.interpolation_generator = torch.Generator(device=config.training.device)
            self.interpolation_generator.manual_seed((config.seed + 3) % 2**32)
        self.output = Path(config.output_dir)
        self.optimizer = torch.optim.Adam(student.parameters(), lr=config.training.lr)
        self.step = self.samples_seen = 0
        self.data_position = (0, 0)
        self.last_validation_step = None
        self.best = None
        criteria = config.evaluation.get("criteria", {
            "reward": {"metric": "reward", "mode": "max", "test": True}})
        self.selection = WeightSelection(criteria, config.evaluation["weights"])
        self.train_ids = []
        self.evaluator = None
        self.resumed = False
        self._last_saved = False
        self.migrate_validation = False
        self.evaluation_samples = {
            split: evaluation_ids(loader.dataset, config, split)
            for split, loader in (("val", data.val_loader), ("test", data.test_loader))
        }

    def train_step(self, batches):
        sizes = [len(batch["xT"]) for batch in batches]
        samples = sum(sizes)
        self.optimizer.zero_grad(set_to_none=True)
        loss = reward = 0.0
        for batch, size in zip(batches, sizes):
            result = adjoint_matching_loss(
                self.teacher, self.student, self.sampler, self.reward,
                to_device(batch, self.config.training.device),
                beta=self.config.training.beta, reward_input=self.config.reward.input,
                adjoint_solver=self.config.training.adjoint_solver,
                adjoint_interpolation=self.config.training.adjoint_interpolation,
                interpolation_generator=self.interpolation_generator,
            )
            if not torch.isfinite(result.loss):
                raise FloatingPointError("Nonfinite AM loss")
            weight = size / samples
            (result.loss * weight).backward()
            loss += result.loss.item() * weight
            reward += result.reward_values.mean().item() * weight
        self.optimizer.step()
        self.ema.update(self.student)
        self._last_saved = False
        self.step += 1
        self.samples_seen += samples
        self.train_ids.extend(key for batch in batches for key in batch["sample_id"])
        epoch, offset = self.data_position
        if offset + len(batches) == len(self.data.train_loader):
            self.data_position = (epoch + 1, 0)
        else:
            self.data_position = (epoch, offset + len(batches))
        return {"loss": loss, "reward": reward}

    def _log(self, values):
        record = json.dumps(safe({"step": self.step, "samples_seen": self.samples_seen,
                                  "data_position": list(self.data_position), **values}), allow_nan=False)
        with (self.output / "metrics.jsonl").open("a", encoding="utf-8") as file:
            print(record, file=file)
        print(record, flush=True)

    @property
    def last_path(self):
        return self.output / "checkpoints" / "last.pt"

    def best_path(self, weights):
        return self.output / "best" / self.selection.variants[weights].subdir / "reward" / "checkpoint.pt"

    def _validation_path(self, step):
        return self.output / "validation" / f"step_{step:08d}"

    def _state(self):
        state = {
            "format_version": 1, "kind": "bridge_soc", "soc_protocol_version": 1,
            **self.provenance, "config": asdict(self.config),
            "student": self.student.state_dict(), "optimizer": self.optimizer.state_dict(),
            "ema": self.ema.state_dict(),
            "step": self.step, "samples_seen": self.samples_seen, "data_position": self.data_position,
            "rng": capture_rng_state(),
            "best": self.best, "last_validation_step": self.last_validation_step,
            "best_by_criterion": self.selection.best, "train_ids": self.train_ids,
            "train_ids_sha256": hashlib.sha256(json.dumps(self.train_ids).encode()).hexdigest(),
            "evaluation_samples": self.evaluation_samples,
        }
        if self.interpolation_generator is not None:
            state["interpolation_rng"] = self.interpolation_generator.get_state()
        return state

    def _save_last(self):
        state = self._state()
        save_checkpoint(self.last_path, state)
        self._last_saved = True
        return state

    def _report(self, evaluator, split, step, weights):
        report = evaluate_model(evaluator, self.evaluation_model, self.reward, self.config,
                                self.provenance, weights=weights)
        ids = self.evaluation_samples[split]
        if (report.protocol["sample_ids"] != ids["sample_ids"]
                or report.protocol["visual_sample_ids"] != ids["visual_ids"]):
            raise ValueError(f"SOC {split} evaluation samples changed")
        report.protocol.update(step=step, criterion="reward", training_reward_input=self.config.reward.input)
        return report

    def validate(self):
        if self.evaluator is None:
            self.evaluator = build_evaluator(self.data, self.sampler, self.config, "val")
        summaries, winners = {}, {}
        for weights, selection in self.selection.variants.items():
            if weights == "ema":
                self.ema.copy_to(self.evaluation_model)
            else:
                self.evaluation_model.load_state_dict(self.student.state_dict())
            report = self._report(self.evaluator, "val", self.step, weights)
            report_path = self._validation_path(self.step) / selection.subdir
            report.save(report_path)
            selection.update(report.summary, self.step, self.data_position[0],
                             report=report_path.relative_to(self.output).as_posix())
            summaries[weights] = report.summary
            winners[weights] = {key: selection.best["reward"][key] for key in ("step", "value")}
        self.last_validation_step = self.step
        self.best = self.selection.pack(winners)
        self._log({"validation": self.selection.pack(summaries), "best": self.selection.best})
        state = self._save_last()
        self.selection.publish(self.output, state)

    def test_best(self):
        self.evaluator = None
        evaluator = build_evaluator(self.data, self.sampler, self.config, "test")
        for weights, selection in self.selection.variants.items():
            state = load_soc_checkpoint(self.best_path(weights))
            step = state["step"]
            if step != selection.best["reward"]["step"] or state.get("selected_weights", weights) != weights:
                raise ValueError(f"Mismatched best SOC checkpoint for {weights}")
            self.evaluation_model.load_state_dict(student_parameters(state, weights))
            del state
            report = self._report(evaluator, "test", step, weights)
            report.protocol["selection"] = {k: selection.best["reward"][k] for k in ("step", "value")}
            report.save(self.output / "test" / selection.subdir / "reward")

    def resume(self, path):
        state = load_soc_checkpoint(path)
        for key, expected in self.provenance.items():
            if state[key] != expected:
                raise ValueError(f"SOC resume mismatch for {key}")
        original, current = state["config"], asdict(self.config)
        if "ema" in state:
            self.ema.load_state_dict(state["ema"])
        elif "ema_decay" in original["training"]:
            raise ValueError("Missing SOC EMA state")
        for key in ("seed", "reward"):
            if original[key] != current[key]:
                raise ValueError(f"SOC resume mismatch for {key}")
        for key in ("beta", "lr", "batch_size", "device", "grad_accum_steps"):
            if original["training"].get(key, 1) != current["training"][key]:
                raise ValueError(f"SOC resume mismatch for training.{key}")
        if original["training"].get("adjoint_solver", "euler") != current["training"]["adjoint_solver"]:
            raise ValueError("SOC resume mismatch for training.adjoint_solver")
        if original["training"].get("adjoint_interpolation", "linear") != self.config.training.adjoint_interpolation:
            raise ValueError("SOC resume mismatch for training.adjoint_interpolation")
        if self.interpolation_generator is not None:
            if "interpolation_rng" not in state:
                raise ValueError("Missing SOC interpolation RNG state")
            self.interpolation_generator.set_state(state["interpolation_rng"])
        self.step = state["step"]
        self.data_position = tuple(state["data_position"])
        if self.step > self.config.training.max_steps:
            raise ValueError("max_steps precedes the checkpoint")
        loader = self.data.train_loader
        epoch, offset = self.data_position
        accumulation = self.config.training.grad_accum_steps
        steps_per_pass = (len(loader) + accumulation - 1) // accumulation
        if (epoch < 0 or not 0 <= offset < len(loader) or offset % accumulation
                or epoch * steps_per_pass + offset // accumulation != self.step):
            raise ValueError("SOC resume mismatch for data position")
        self.samples_seen = epoch * len(loader.dataset) + offset * loader.batch_size
        self.train_ids = state.get("train_ids", [])
        if not self.train_ids and self.samples_seen:
            # Older runs only recorded IDs when a teacher baseline was configured.
            for index in range(epoch + 1):
                loader.sampler.set_epoch(index)
                count = len(loader.dataset) if index < epoch else offset * loader.batch_size
                self.train_ids.extend(loader.dataset.sample_ids[i] for i in islice(loader.sampler, count))
        if len(self.train_ids) != self.samples_seen:
            raise ValueError("SOC resume mismatch for training IDs")
        if state.get("soc_protocol_version"):
            current_evaluation = current["evaluation"]
            previous_evaluation = dict(original["evaluation"])
            fallback = ["ema"] if "ema" in state else current_evaluation["weights"]
            previous_evaluation["weights"] = normalize_weights(previous_evaluation.get("weights", fallback))
            if (original["training"]["validation_interval"] != current["training"]["validation_interval"]
                    or previous_evaluation != current_evaluation
                    or state["evaluation_samples"] != self.evaluation_samples):
                raise ValueError("SOC resume mismatch for evaluation protocol")
            if state["samples_seen"] != self.samples_seen:
                raise ValueError("SOC resume mismatch for samples_seen")
            self.last_validation_step = state["last_validation_step"]
        # A legacy raw winner cannot serve as the best EMA checkpoint.
        if state.get("soc_protocol_version") and ("ema" in state or current["evaluation"]["weights"] == ["raw"]):
            self.best = state["best"]
            records = state.get("best_by_criterion") or (
                {"reward": {**self.best, "epoch": epoch}} if self.best else {})
            self.selection.restore(self.output, state, records)
        else:
            self.migrate_validation = True
        self.student.load_state_dict(state["student"])
        if "ema" not in state:
            self.ema = EMA(self.student, self.config.training.ema_decay)
        self.optimizer.load_state_dict(state["optimizer"])
        restore_rng_state(state["rng"])
        self._last_saved = Path(path).resolve() == self.last_path.resolve()
        self.resumed = True

    def fit(self, *, final_test=True):
        loader = self.data.train_loader
        cfg = self.config.training
        if self.resumed:
            recover_training_log(self.output, self.step, self.last_validation_step)
        if self.migrate_validation:
            self.validate()
        while self.step < cfg.max_steps:
            epoch, offset = self.data_position
            batches = training_iterator(loader, self.config.seed, epoch, offset)
            while self.step < cfg.max_steps:
                group = list(islice(batches, cfg.grad_accum_steps))
                if not group:
                    break
                metrics = self.train_step(group)
                if self.step == 1 or self.step % cfg.log_interval == 0:
                    self._log(metrics)
                if self.step % cfg.validation_interval == 0 or self.step == cfg.max_steps:
                    self.validate()
                elif cfg.checkpoint_interval and self.step % cfg.checkpoint_interval == 0:
                    self._save_last()
        if self.last_validation_step != self.step:
            self.validate()
        if not self._last_saved:
            self._save_last()
        if final_test:
            self.test_best()
