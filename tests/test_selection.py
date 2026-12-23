from dataclasses import asdict
from types import SimpleNamespace
import math
import json
import pytest
import torch
from bridge_restore.evaluation.selection import BestSelection
from bridge_restore.evaluation import EvaluationConfig
from bridge_restore.evaluation.report import EvaluationReport
from bridge_restore.bridge import VEBridge
from bridge_restore.models import build_model
from bridge_restore.training import Trainer
from bridge_restore.checkpoint import load_checkpoint
from bridge_restore.config import config_from_dict


def test_independent_selection_ties_and_nonfinite():
    selector = BestSelection({'a': {'metric':'psnr', 'mode':'max', 'test':True},
                              'b': {'metric':'lpips','mode':'min','test':False}})
    def update(p,l,step): return selector.update({'restoration': {'psnr':{'mean':p},'lpips':{'mean':l}}},step,step)
    assert update(10,.5,1) == ['a','b']
    assert update(9,.4,2) == ['b']
    assert update(10,.4,3) == []
    assert selector.best['a']['step'] == 1
    with pytest.raises(FloatingPointError): update(20,math.nan,4)
    assert selector.best['a']['step'] == 1  # atomic comparison, no partial changes


@pytest.mark.parametrize('name', ['../bad','a/b',''])
def test_invalid_criterion_names(name):
    with pytest.raises(ValueError):
        EvaluationConfig(criteria={name: {'metric':'psnr','mode':'max','test':True}})


@pytest.mark.parametrize('weights',['ema','raw'])
def test_epoch_fit_multicriteria_and_test_flags(tiny_config, loaders, monkeypatch, weights):
    import bridge_restore.training as module
    calls=[]
    class Evaluator:
        def __init__(self, dataset, corruption, sampler, config, device, split='val', *, seed):
            self.split=split
            self.n=0
        def evaluate(self, model):
            self.n+=1
            calls.append(self.split)
            return EvaluationReport({'restoration':{'psnr':{'mean':10-self.n},'mae':{'mean':1/self.n}}},
                [{'sample_id':'x'}], {'config':{'weights':weights}}, {})
    monkeypatch.setattr(module,'RestorationEvaluator',Evaluator)
    tiny_config.training.max_steps=None
    tiny_config.training.max_epochs=2
    tiny_config.training.grad_accum_steps=2
    tiny_config.evaluation=EvaluationConfig(enabled=True,weights=weights,unit='epoch',interval=1,
        metrics={'psnr':{},'mae':{}},criteria={
        'p':{'metric':'psnr','mode':'max','test':True},
        'm':{'metric':'mae','mode':'min','test':True},
        'skip':{'metric':'mae','mode':'min','test':False}})
    bridge=VEBridge(**asdict(tiny_config.bridge))
    model=build_model(tiny_config.model,bridge,8)
    trainer=Trainer(model,bridge,*loaders[:2],tiny_config,'split',{},SimpleNamespace(corruption=None,test_loader=loaders[2]))
    trainer.fit()
    assert trainer.completed_epochs==2 and trainer.step==4
    assert trainer.samples_seen==12
    assert calls==['val','val','test','test']
    last = load_checkpoint(trainer.last_path)
    assert last["step"] == last["last_validation_step"] == 4
    assert last["best_by_criterion"] == trainer.selection.best
    assert (trainer.output_dir/'validation/epoch_0002/summary.json').exists()
    assert not (trainer.output_dir/'test/skip').exists()
    assert trainer.model.training
    assert load_checkpoint(trainer.output_dir/'best/p/checkpoint.pt')['step']==2
    assert load_checkpoint(trainer.output_dir/'best/m/checkpoint.pt')['step']==4
    for name, epoch in (("p", 1), ("m", 2), ("skip", 2)):
        best = trainer.output_dir / "best" / name
        assert {file.name for file in best.iterdir()} == {"checkpoint.pt", "validation.json"}
        link = json.loads((best / "validation.json").read_text())
        assert link == last["best_by_criterion"][name]
        assert link["report"] == f"validation/epoch_{epoch:04d}"
        assert (trainer.output_dir / link["report"] / "protocol.json").is_file()


def test_identical_test_checkpoints_reuse_generation(tiny_config, loaders, monkeypatch):
    import bridge_restore.training as module
    calls=[]
    class Evaluator:
        def __init__(self,*args,split='val',**kwargs): self.split=split
        def evaluate(self,model):
            calls.append(self.split)
            return EvaluationReport({'restoration':{'psnr':{'mean':10}}},[],{})
    monkeypatch.setattr(module,'RestorationEvaluator',Evaluator)
    tiny_config.training.max_steps=1
    tiny_config.evaluation=EvaluationConfig(enabled=True,criteria={
        name:{'metric':'psnr','mode':'max','test':True} for name in ['a','b']})
    bridge=VEBridge(**asdict(tiny_config.bridge))
    trainer=Trainer(build_model(tiny_config.model,bridge,8),bridge,*loaders[:2],tiny_config,'split',{},
                    SimpleNamespace(corruption=None,test_loader=loaders[2]))
    trainer.fit()
    assert calls == ["val", "val", "test", "test"]
    for weights in ("ema", "raw"):
        root = trainer.output_dir / "test" / weights
        assert (root / "a/summary.json").read_text() == (root / "b/summary.json").read_text()


def test_early_stopping_waits_for_every_criterion(tiny_config, loaders, monkeypatch):
    import bridge_restore.training as module

    values = iter([(10, 1.0), (9, 1.0), (8, .5), (8, .5), (8, .5)])
    calls = []

    class Evaluator:
        def __init__(self, *args, split="val", **kwargs):
            self.split = split

        def evaluate(self, model):
            calls.append(self.split)
            psnr, mae = next(values) if self.split == "val" else (0, 0)
            return EvaluationReport({"restoration": {"psnr": {"mean": psnr}, "mae": {"mean": mae}}}, [], {})

    monkeypatch.setattr(module, "RestorationEvaluator", Evaluator)
    tiny_config.training.max_steps = None
    tiny_config.training.max_epochs = 10
    tiny_config.training.early_stopping_patience = 1
    tiny_config.evaluation = EvaluationConfig(
        enabled=True, weights="ema", unit="epoch", interval=1, metrics={"psnr": {}, "mae": {}},
        criteria={"p": {"metric": "psnr", "mode": "max", "test": True},
                  "m": {"metric": "mae", "mode": "min", "test": False}},
    )
    bridge = VEBridge(**asdict(tiny_config.bridge))
    trainer = Trainer(build_model(tiny_config.model, bridge, 8), bridge, *loaders[:2],
                      tiny_config, "split", {}, SimpleNamespace(corruption=None, test_loader=loaders[2]))
    trainer.fit()

    assert trainer.completed_epochs == 5
    assert load_checkpoint(trainer.last_path)["step"] == trainer.step
    assert trainer.selection.best["p"]["epoch"] == 1
    assert trainer.selection.best["m"]["epoch"] == 3
    assert calls == ["val"] * 5 + ["test"]

    values = iter([(8, .5), (8, .5)])
    calls.clear()
    resumed = Trainer(build_model(tiny_config.model, bridge, 8), bridge, *loaders[:2],
                      tiny_config, "split", {}, trainer.data_bundle)
    resumed.resume(trainer.output_dir / "best/m/checkpoint.pt")
    resumed.fit()
    assert resumed.completed_epochs == 5
    assert calls == ["val", "val", "test"]


def test_epoch_config():
    config_from_dict({'training':{'max_epochs':2,'max_steps':None}})
    with pytest.raises(ValueError): config_from_dict({'training':{'max_epochs':None,'max_steps':None}})


@pytest.mark.parametrize("weights", [[], ["ema", "ema"], ["raw", "bad"], None, "both"])
def test_invalid_weight_variants(weights):
    with pytest.raises(ValueError, match="evaluation.weights"):
        EvaluationConfig(weights=weights)


def test_dual_winners_and_early_stopping(tiny_config, loaders, monkeypatch):
    from bridge_soc.initialization import load_teacher
    from bridge_soc.config import ControlConfig

    tiny_config.training.max_steps = None
    tiny_config.training.max_epochs = 5
    tiny_config.training.early_stopping_patience = 0
    tiny_config.evaluation = EvaluationConfig(enabled=True, unit="epoch", interval=1,
                                              subset_size=2, final_test=True)
    bridge = VEBridge(**asdict(tiny_config.bridge))
    trainer = Trainer(build_model(tiny_config.model, bridge, 8), bridge, *loaders[:2],
                      tiny_config, "split", {}, SimpleNamespace(corruption=None, test_loader=loaders[2]))
    evaluate = trainer.evaluator.evaluate
    scores = iter([10, 8, 9, 9, 8, 8])

    def controlled(model):
        report = evaluate(model)
        report.summary["restoration"]["psnr"]["mean"] = next(scores)
        return report

    monkeypatch.setattr(trainer.evaluator, "evaluate", controlled)
    trainer.fit()
    assert trainer.completed_epochs == 3
    last = load_checkpoint(trainer.last_path)
    assert "selected_weights" not in last
    for weights, epoch in (("ema", 1), ("raw", 2)):
        best = trainer.output_dir / "best" / weights / "psnr"
        link = json.loads((best / "validation.json").read_text())
        assert link == last["best_by_criterion"][weights]["psnr"]
        assert link["report"] == f"validation/epoch_{epoch:04d}/{weights}"
        path = best / "checkpoint.pt"
        state = load_checkpoint(path)
        assert state["selected_weights"] == weights
        teacher = load_teacher(ControlConfig(str(path)))
        expected = state["ema"]["parameters"] if weights == "ema" else state["model"]
        torch.testing.assert_close(teacher.state_dict(), expected, rtol=0, atol=0)
        protocol = json.loads((trainer.output_dir / "test" / weights / "psnr/protocol.json").read_text())
        assert protocol["epoch"] == epoch
        assert protocol["weights"] == protocol["config"]["weights"] == weights
