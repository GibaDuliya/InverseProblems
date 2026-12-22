"""Evaluate the teacher independently using the SOC sampling protocol."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from .config import load_soc_config
from .evaluation import build_evaluator, evaluate_model
from .train import prepare


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--validation-only", action="store_true")
    args = parser.parse_args(argv)
    config = load_soc_config(args.config)
    output = args.output
    if output.exists():
        raise FileExistsError(f"Teacher output already exists: {output}")
    teacher, sampler, reward, data, config, provenance = prepare(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".teacher-") as temporary:
        staging = Path(temporary) / "shared"
        protocols = {}
        for split in (("val",) if args.validation_only else ("val", "test")):
            evaluator = build_evaluator(data, sampler, config, split)
            report = evaluate_model(evaluator, teacher, reward, config, provenance,
                                    weights=config.control.teacher_weights)
            protocols[split] = report.protocol
            del evaluator
            report.save(staging / "teacher" / split, separate_images=True,
                        references=staging / "references" / split)
            print(f"Teacher {split}: {report.summary}", flush=True)
        (staging / "protocol.json").write_text(json.dumps(protocols, indent=2, allow_nan=False))
        staging.rename(output)


if __name__ == "__main__":
    main()
