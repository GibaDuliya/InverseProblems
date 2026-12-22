"""Single-device training. Dataset and degradation internals are not inspected."""
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
import json
import time
import copy
import math
import shutil
from tqdm.auto import tqdm
from .evaluation.selection import BestSelection
from dataclasses import replace
from .evaluation import RestorationEvaluator
from .sampling import SDESampler
import torch
from .rng import capture_rng_state, restore_rng_state, isolated_rng, resolve_evaluation_seed
from .checkpoint import save_checkpoint, load_checkpoint, recover_training_log
from .data.build import training_iterator


class EMA:
    def __init__(self, model, decay):
        self.decay = decay
        self.averaged_parameters = {k: v.detach().clone() for k, v in model.state_dict().items()}

    @torch.no_grad()
    def update(self, model):
        for key, value in model.state_dict().items():
            target = self.averaged_parameters[key]
            if target.is_floating_point():
                target.lerp_(value.detach(), 1 - self.decay)
            else:
                target.copy_(value)

    def copy_to(self, model):
        model.load_state_dict(self.averaged_parameters)

    def state_dict(self):
        return {"decay": self.decay, "parameters": self.averaged_parameters}

    def load_state_dict(self, state):
        if state["decay"] != self.decay:
            raise ValueError("EMA decay mismatch")
        for key, value in state["parameters"].items():
            self.averaged_parameters[key].copy_(value)


class Trainer:
    """step counts successful optimizer updates. Accumulation weights by sample count.

    Validation reports raw-model weighted denoising loss using fixed noise/time
    draws; it is not a restoration metric. Test data are never passed here.
    Exact data-order resume uses EpochSampler and deterministic datasets.
    """
    def __init__(self, model, bridge, train_loader, val_loader, config,
                 split_checksum, corruption_description, data_bundle=None):
        self.config = config
        self.device = torch.device(config.training.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable; use training.device: cpu")
        if config.training.precision == "bfloat16" and not torch.cuda.is_bf16_supported():
            raise RuntimeError("Requested CUDA bfloat16 is unsupported")
        self.model = model.to(self.device)
        self.bridge = bridge
        self.train_loader = train_loader
        self.val_loader = val_loader
        if len(train_loader) == 0 or len(val_loader) == 0:
            raise ValueError("Training and validation loaders must be nonempty")
        self.optimizer = torch.optim.AdamW(model.parameters(), lr=config.training.lr,
                                           weight_decay=config.training.weight_decay)
        self.ema = EMA(model, config.training.ema_decay)
        self.scaler = torch.amp.GradScaler("cuda", enabled=config.training.precision == "float16")
        self.step = 0
        self.data_position = {"epoch": 0, "batch": 0}
        self._iterator = None
        self.split_checksum = split_checksum
        self.corruption_description = corruption_description
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.best_value = None
        self.selection = BestSelection(config.evaluation.resolved_criteria())
        self.last_validation_step = -1
        self.consecutive_overflows = 0
        self._last_saved = False
        self.resumed = False
        self.samples_seen = 0
        self.validation_seed = resolve_evaluation_seed(config.seed, config.evaluation.seed, "val")
        self.evaluator = None
        self.data_bundle = data_bundle
        if config.evaluation.enabled:
            if data_bundle is None: raise ValueError("Evaluation requires DataBundle")
            self.evaluation_model = copy.deepcopy(self.model).eval().requires_grad_(False) if config.evaluation.weights == "ema" else self.model
            self.evaluator = RestorationEvaluator(val_loader.dataset, data_bundle.corruption,
                SDESampler(bridge, **asdict(config.sampling)), config.evaluation, self.device, seed=self.validation_seed)


    def _autocast(self):
        precision = self.config.training.precision
        if precision == "float32":
            return nullcontext()
        dtype = torch.float16 if precision == "float16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def _next_batch(self):
        if self.data_position["batch"] == len(self.train_loader):
            self.data_position = {"epoch": self.data_position["epoch"] + 1, "batch": 0}
            self._iterator = None
        if self._iterator is None:
            self._iterator = training_iterator(self.train_loader, self.config.seed,
                                               self.data_position["epoch"], self.data_position["batch"])
        batch = next(self._iterator)
        self.data_position["batch"] += 1
        return batch

    def train_step(self):
        self.model.train()
        remaining = len(self.train_loader) - self.data_position["batch"]
        if remaining == 0: remaining = len(self.train_loader)
        batches = [self._next_batch() for _ in range(min(self.config.training.grad_accum_steps, remaining))]
        count = sum(batch["x0"].shape[0] for batch in batches)
        self.optimizer.zero_grad(set_to_none=True)
        total = torch.zeros((), device=self.device)
        for batch in batches:
            x0 = batch["x0"].to(self.device, non_blocking=True)
            xT = batch["xT"].to(self.device, non_blocking=True)
            with self._autocast():
                losses = self.bridge.training_loss(self.model, x0, xT)
                loss = losses.sum() / count
            self.scaler.scale(loss).backward()
            total += loss.detach()
        # Transfer loss once per optimizer update, not once per microbatch.
        # Nonfinite losses/gradients must be rejected before optimizer/EMA update.
        total = total.item()
        if not math.isfinite(total):
            raise FloatingPointError("Nonfinite training loss")
        self.scaler.unscale_(self.optimizer)
        if not self.scaler.is_enabled():
            # Keep all reductions on-device: Python bool per parameter would
            # synchronize CUDA hundreds of times on every optimizer update.
            finite = [torch.isfinite(p.grad).all() for p in self.model.parameters()
                      if p.grad is not None]
            if finite and not torch.stack(finite).all().item():
                raise FloatingPointError("Nonfinite gradients")
        previous_scale = self.scaler.get_scale()
        self.scaler.step(self.optimizer)
        self.scaler.update()
        updated = self.scaler.get_scale() >= previous_scale
        self._last_saved = False
        self.consecutive_overflows = 0 if updated else self.consecutive_overflows + 1
        if self.consecutive_overflows >= 20:
            raise FloatingPointError("20 consecutive AMP overflows")
        if updated:
            self.step += 1
            self.ema.update(self.model)
            self.samples_seen += count
        return {"loss": total, "batch_samples": count, "updated": updated,
                "lr": self.optimizer.param_groups[0]["lr"]}

    @torch.no_grad()
    def validate(self):
        with isolated_rng(self.validation_seed):
            return self._validation_loss()

    def _validation_loss(self):
        was_training = self.model.training
        self.model.eval()
        generator = torch.Generator(device=self.device).manual_seed(self.validation_seed)
        total, count = 0., 0
        try:
            for index, batch in enumerate(tqdm(self.val_loader, desc="Validation loss", unit="batch", leave=False)):
                if index >= self.config.training.validation_batches:
                    break
                with self._autocast():
                    losses = self.bridge.training_loss(self.model, batch["x0"].to(self.device),
                                                       batch["xT"].to(self.device), generator)
                total += losses.sum().item()
                count += len(losses)
            if not torch.isfinite(torch.tensor(total)):
                raise FloatingPointError("Nonfinite validation loss")
            return {"validation_loss": total / count, "validation_samples": count}
        finally:
            self.model.train(was_training)

    def _log(self, values):
        record = {"step": self.step, **values}
        with (self.output_dir / "metrics.jsonl").open("a") as f:
            f.write(json.dumps(record) + "\n")
        tqdm.write(json.dumps(record))

    @property
    def completed_epochs(self):
        return self.data_position["epoch"] + int(self.data_position["batch"] == len(self.train_loader))

    def fit(self):
        cfg = self.config.training
        start = time.monotonic()
        if self.resumed:
            recover_training_log(self.output_dir, self.step, self.last_validation_step)
        stopped_early = False
        def active():
            return (not stopped_early and
                    (cfg.max_steps is None or self.step < cfg.max_steps) and
                    (cfg.max_epochs is None or self.completed_epochs < cfg.max_epochs))
        while active():
            # train_step advances the epoch only when fetching its first batch.
            at_end = self.data_position["batch"] == len(self.train_loader)
            epoch = self.data_position["epoch"] + 1 + int(at_end)
            initial = 0 if at_end else self.data_position["batch"]
            with tqdm(total=len(self.train_loader), initial=initial,
                      desc=f"Train epoch {epoch}", unit="batch") as progress:
                while active():
                    previous = 0 if self.data_position["batch"] == len(self.train_loader) else self.data_position["batch"]
                    metrics = self.train_step()
                    progress.update(self.data_position["batch"] - previous)
                    progress.set_postfix(loss=f"{metrics['loss']:.4f}", step=self.step)
                    if metrics["updated"] and (self.step == 1 or self.step % cfg.log_interval == 0):
                        self._log({**metrics, "epoch": epoch, "elapsed_seconds": time.monotonic() - start})
                    end_epoch = self.data_position["batch"] == len(self.train_loader)
                    if self.evaluator is not None:
                        ec = self.config.evaluation
                        due = (metrics["updated"] and self.step % ec.interval == 0 if ec.unit == "step"
                               else end_epoch and epoch % ec.interval == 0)
                        if due and self.last_validation_step != self.step:
                            self.evaluate_restoration()
                            stopped_early = self.selection.should_stop(
                                self.completed_epochs, cfg.early_stopping_patience)
                            if stopped_early:
                                self._log({"early_stopping": True, "completed_epochs": self.completed_epochs,
                                           "patience": cfg.early_stopping_patience,
                                           "best_epochs": {name: record["epoch"]
                                                           for name, record in self.selection.best.items()}})
                    elif metrics["updated"] and self.step % cfg.validation_interval == 0:
                        self._log(self.validate())
                        self.last_validation_step = self.step
                        self._save_last()
                    if (active() and not self._last_saved and metrics["updated"]
                            and cfg.checkpoint_interval and self.step % cfg.checkpoint_interval == 0):
                        self._save_last()
                    if end_epoch:
                        break
        if self.evaluator is not None and self.last_validation_step != self.step:
            self.evaluate_restoration()
        if not self._last_saved:
            self._save_last()
        if self.evaluator is not None:
            self.test_best()

    def evaluate_restoration(self):
        ec = self.config.evaluation
        if ec.weights == "ema": self.ema.copy_to(self.evaluation_model)
        report = self.evaluator.evaluate(self.evaluation_model)
        report.protocol.update({"step": self.step, "epoch": self.completed_epochs,
                                "split": "val", "split_checksum": self.split_checksum,
                                "corruption": self.corruption_description, "experiment": asdict(self.config)})
        directory = (f"epoch_{self.completed_epochs:04d}" if self.data_position["batch"] == len(self.train_loader)
                     else f"step_{self.step:08d}")
        report.save(self.output_dir / "validation" / directory)
        self.last_validation_step = self.step
        self._log({"validation": report.summary, "completed_epochs": self.completed_epochs,
                   "samples_seen": self.samples_seen})
        improved = self.selection.update(report.summary, self.step, self.completed_epochs)
        # All criteria have been updated before any checkpoint serializes them.
        state = self._save_last()
        for name in improved:
            path = self.output_dir / "best" / name
            report.protocol["criterion"] = name
            report.save(path)
            save_checkpoint(path / "checkpoint.pt", state)

    def test_best(self):
        ec = self.config.evaluation
        selected = [name for name, rule in self.selection.criteria.items() if rule["test"]]
        if not selected:
            return
        test_config = replace(ec, visual_samples_path=ec.test_visual_samples_path,
            subset_size=ec.test_subset_size, metrics=ec.test_metrics or ec.metrics,
            criteria={}, selection_metric=next(iter(ec.test_metrics or ec.metrics)))
        # Release validation metric networks before loading test metrics.
        self.evaluator = None
        evaluator = RestorationEvaluator(self.data_bundle.test_loader.dataset, self.data_bundle.corruption,
            SDESampler(self.bridge, **asdict(self.config.sampling)), test_config, self.device,
            split="test", seed=resolve_evaluation_seed(self.config.seed, ec.seed, "test"))
        model = self.evaluation_model if ec.weights == "ema" else copy.deepcopy(self.model)
        tested = {}
        for name in selected:
            checkpoint = self.output_dir / "best" / name / "checkpoint.pt"
            state = load_checkpoint(checkpoint)
            key = (state["step"], ec.weights)
            if key in tested:
                report = tested[key]
            else:
                model.load_state_dict(state["ema"]["parameters"] if ec.weights == "ema" else state["model"])
                report = evaluator.evaluate(model)
                tested[key] = report
            report.protocol.update({"checkpoint_step": state["step"], "epoch": state["data_position"]["epoch"] +
                int(state["data_position"]["batch"] == len(self.train_loader)), "checkpoint": str(checkpoint),
                "criterion": name, "split": "test", "split_checksum": self.split_checksum})
            report.save(self.output_dir / "test" / name)

    @property
    def last_path(self):
        return self.output_dir / "checkpoints" / "last.pt"

    def _state(self):
        return {
            "consecutive_overflows": self.consecutive_overflows,
            "format_version": 1, "model": self.model.state_dict(), "ema": self.ema.state_dict(),
            "optimizer": self.optimizer.state_dict(), "scaler": self.scaler.state_dict(),
            "step": self.step, "data_position": self.data_position,
            "best_value": self.best_value, "best_by_criterion": self.selection.best, "last_validation_step": self.last_validation_step, "samples_seen": self.samples_seen,
            "config": asdict(self.config), "split_checksum": self.split_checksum,
            "corruption_description": self.corruption_description, "rng": capture_rng_state()}

    def save(self, path):
        save_checkpoint(path, self._state())

    def _save_last(self):
        state = self._state()
        save_checkpoint(self.last_path, state)
        self._last_saved = True
        return state

    def resume(self, path):
        state = load_checkpoint(path)
        old, new = state["config"], asdict(self.config)
        if asdict(type(self.config.evaluation)(**old.get("evaluation", new["evaluation"]))) != new["evaluation"]: raise ValueError("Resume evaluation configuration mismatch")
        self.best_value = state.get("best_value")
        self.selection.best = state.get("best_by_criterion", {})
        self.last_validation_step = state.get("last_validation_step", -1)
        self.samples_seen = state.get("samples_seen", 0)
        self.consecutive_overflows = state.get("consecutive_overflows", 0)
        if self.evaluator is not None and not self.selection.best:
            self.last_validation_step = -1  # legacy checkpoint: select under the new layout
        # Only operational changes and sampling settings may change on resume.
        for key in ("seed", "model", "bridge", "corruption"):
            if old[key] != new[key]:
                raise ValueError(f"Resume configuration mismatch: {key}")
        old_data, new_data = dict(old["data"]), dict(new["data"])
        old_data.pop("num_workers"); new_data.pop("num_workers")
        if old_data != new_data:
            raise ValueError("Resume data configuration mismatch")
        for key in ("batch_size", "grad_accum_steps", "lr", "weight_decay", "precision", "ema_decay"):
            if old["training"][key] != new["training"][key]:
                raise ValueError(f"Resume training configuration mismatch: {key}")
        if state["split_checksum"] != self.split_checksum or state["corruption_description"] != self.corruption_description:
            raise ValueError("Resume split/corruption mismatch")
        position = state["data_position"]
        epoch, offset = position["epoch"], position["batch"]
        if (epoch < 0 or not 0 <= offset <= len(self.train_loader)
                or (offset < len(self.train_loader) and offset % self.config.training.grad_accum_steps)):
            raise ValueError("Resume data position mismatch")
        completed = epoch + int(offset == len(self.train_loader))
        for name, record in self.selection.best.items():
            best_path = self.output_dir / "best" / name / "checkpoint.pt"
            saved_step = load_checkpoint(best_path)["step"] if best_path.exists() else None
            if saved_step == record["step"]:
                continue
            if record["step"] != state["step"] or (saved_step is not None and saved_step > state["step"]):
                raise ValueError(f"Missing or mismatched historical best checkpoint for {name}")
            # last.pt was committed before this winner could be published.
            directory = f"epoch_{completed:04d}" if offset == len(self.train_loader) else f"step_{state['step']:08d}"
            report = self.output_dir / "validation" / directory
            if report.is_dir():
                shutil.copytree(report, best_path.parent, dirs_exist_ok=True)
                protocol_path = best_path.parent / "protocol.json"
                protocol = json.loads(protocol_path.read_text())
                protocol["criterion"] = name
                protocol_path.write_text(json.dumps(protocol, indent=2))
            save_checkpoint(best_path, state)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.ema.load_state_dict(state["ema"])
        self.scaler.load_state_dict(state["scaler"])
        self.step = state["step"]
        self.data_position = dict(state["data_position"])
        self._iterator = None
        self._last_saved = Path(path).resolve() == self.last_path.resolve()
        self.resumed = True
        restore_rng_state(state["rng"])
