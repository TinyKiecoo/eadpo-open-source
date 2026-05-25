from pathlib import Path
from os import PathLike
import argparse
import torch
from detectors import Detector
from metrics import f1_score, FAR, FNR, precision, recall, ADR
import tomllib
from utils import print_hyperparameters, set_working_directory, set_seed
from signals import SupervisedSignal, SignalBase


def hyperparamters() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--configs",
        type=str,
        default="exp/detect/AnomalyPerceptionPolicy/EADPODetector/WADI",
    )
    args = parser.parse_args()
    return args


def prepare_data(
    signal: str,
    distribution_shift: bool,
    root: PathLike | str = "datasets",
    test_size: float = 0.5,
) -> tuple[SignalBase, SignalBase]:
    root = Path(root)
    train = SupervisedSignal(
        signal,
        root=root,
        distribution_shift=distribution_shift,
        split="train",
        test_size=test_size,
    )
    test = SupervisedSignal(
        signal,
        root=root,
        distribution_shift=distribution_shift,
        split="test",
        test_size=test_size,
    )
    return train, test


def build_detector(detector: str, hyperparameters: dict = None) -> Detector:
    if hyperparameters is None:
        hyperparameters = {}
    detector = Detector(detector, **hyperparameters)
    return detector


def process_config(config_path: PathLike | str):
    config_path = Path(config_path)
    with open(config_path, "rb") as f:
        config = tomllib.load(f)
    print_hyperparameters(config)
    set_seed(config["seed"])
    fit_signal, evalute_signal = prepare_data(**config["data"])
    detector = build_detector(**config["detector"])
    device = config["device"]
    if config.get("fit", False):
        detector.fit(fit_signal, device, config_path.parent / "checkpoint.pkl")
    else:
        detector.load(config_path.parent / "checkpoint.pkl")
    scores, pred, targets = detector.find_anomalies(evalute_signal, device)
    import numpy as np

    np.save("scores.npy", scores)
    np.save("preds.npy", pred)
    np.save("targets.npy", targets)
    metrics = {
        "precision": precision(pred, targets),
        "recall": recall(pred, targets),
        "f1_score": f1_score(pred, targets),
        "FAR": FAR(pred, targets),
        "FNR": FNR(pred, targets),
        "ADR": ADR(pred, targets),
    }
    f = open(config_path.parent / "results.txt", "w")
    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")
        f.write(f"{metric}: {value:.4f}\n")
    f.close()
    torch.cuda.empty_cache()


def main():
    set_working_directory()
    args = hyperparamters()
    configs_path = Path(args.configs)
    if configs_path.is_file() and configs_path.name == "config.toml":
        configs_path = [configs_path]
    else:
        configs_path = configs_path.rglob("config.toml")
    for config_path in configs_path:
        process_config(config_path)


if __name__ == '__main__':
    main()
