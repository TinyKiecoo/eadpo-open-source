from pathlib import Path
from typing import cast
from os import PathLike
import torch
import argparse
from metrics import ap, auc
import tomllib
from ModuleBuilder import ModuleBuilder
import time_series_models as tsm
from utils import print_hyperparameters, set_working_directory, set_seed
from signals import Signal, Transform


def hyperparamters() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs", type=str, default="exp/pretraining/AnomalyPerceptionPolicy/WADI"
    )
    args = parser.parse_args()
    return args


def prepare_data(
    signal: str,
    distribution_shift: bool,
    root: PathLike | str = "datasets",
) -> tuple[Signal, Signal]:
    root = Path(root)
    train = Signal(
        signal, root=root, distribution_shift=distribution_shift, split="train"
    )
    test = Signal(
        signal, root=root, distribution_shift=distribution_shift, split="test"
    )
    return train, test


def build_model(module: str, hyperparameters: dict = None) -> tsm.TimeSeriesModule:
    if hyperparameters is None:
        hyperparameters = {}
    model = ModuleBuilder.build_module(module, **hyperparameters)
    return cast(tsm.TimeSeriesModule, model)


def train(
    model: tsm.TimeSeriesModule,
    signals: tuple[Signal, Signal],
    train_transform: dict,
    eval_transform: dict,
    test_transform: dict,
    lr: float,
    max_epochs: int,
    checkpoint_dir: PathLike | str,
    es_patience: int,
    lr_patience: int,
    device: torch.device | str | int | None = None,
) -> None:
    train, test = signals
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train_loader = Transform(
        train_transform["transform"], **train_transform["hyperparameters"]
    )(train)
    eval_loader = Transform(
        eval_transform["transform"], **eval_transform["hyperparameters"]
    )(train)
    test_loader = Transform(
        test_transform["transform"], **test_transform["hyperparameters"]
    )(test)
    tsm.train(
        model,
        train_loader,
        eval_loader,
        test_loader,
        optimizer=optimizer,
        max_epochs=max_epochs,
        checkpoint_dir=checkpoint_dir,
        es_patience=es_patience,
        lr_patience=lr_patience,
        device=device,
    )


def evaluate(
    model: tsm.TimeSeriesModule,
    signals: tuple[Signal, Signal],
    train_transform: dict,
    test_transform: dict,
    checkpoint: PathLike | str,
    device: torch.device | str | int | None = None,
) -> dict[str, float]:
    checkpoint = Path(checkpoint)
    model.load_state_dict(torch.load(checkpoint, weights_only=True))
    train, test = signals
    train_loader = Transform(
        train_transform["transform"], **train_transform["hyperparameters"]
    )(train)
    test_loader = Transform(
        test_transform["transform"], **test_transform["hyperparameters"]
    )(test)
    _, test_scores, test_targets = tsm.score_anomalies(
        model, train_loader, test_loader, device=device
    )
    return {"ap": ap(test_scores, test_targets), "auc": auc(test_scores, test_targets)}


def main():
    set_working_directory()
    args = hyperparamters()
    configs_path = Path(args.configs)
    if configs_path.is_file() and configs_path.name == "config.toml":
        configs_path = [configs_path]
    else:
        configs_path = list(configs_path.rglob("config.toml"))
    for config_path in configs_path:
        with open(config_path, "rb") as f:
            config = tomllib.load(f)
        print_hyperparameters(config)
        set_seed(config["seed"])
        data = prepare_data(**config["data"])
        model = build_model(**config["model"])
        if config.get("train", None):
            train(model, data, **config["train"], checkpoint_dir=config_path.parent)
        metrics = evaluate(
            model,
            data,
            **config["evaluate"],
            checkpoint=config_path.parent / "checkpoint.pt",
        )
        f = open(config_path.parent / "results.txt", "w")
        for metric, value in metrics.items():
            print(f"{metric}: {value}")
            f.write(f'{metric}: {value}\n')
        f.close()


if __name__ == '__main__':
    main()
