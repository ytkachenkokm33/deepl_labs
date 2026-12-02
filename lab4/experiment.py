"""Експорт, квантизація, якість і вимірювання часу на CPU."""

from collections import Counter
from itertools import chain
from math import log2, sqrt
from time import perf_counter

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quant_pre_process,
    quantize_static,
)
from sklearn.metrics import f1_score
from torchvision.models import resnet18

from data import CLASSES, read_image, test_batches


THREADS = 1
LATENCY_ROUNDS = 3
WARMUP_CALLS = 20
TIMED_CALLS = 100
MAX_EXPORT_ERROR = 1e-3


def load_model(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if tuple(checkpoint["classes"]) != CLASSES or checkpoint["img_size"] != 160:
        raise ValueError("Checkpoint ЛР3 має містити шість класів у заданому порядку й img_size=160.")
    model = resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval(), {key: checkpoint[key] for key in ("regime", "seed", "img_size")}


def export_fp32(model, img_size, path):
    # PyTorch 2.2 на Intel Mac має лише класичний експорт через TorchScript.
    legacy_args = {} if torch.__version__.split(".")[:2] == ["2", "2"] else {"dynamo": False}
    example = torch.zeros(1, 3, img_size, img_size, dtype=torch.float32)
    started = perf_counter()
    torch.onnx.export(
        model, example, str(path), opset_version=17,
        input_names=["input"], output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        **legacy_args,
    )
    elapsed = perf_counter() - started
    graph_model = onnx.load(path)
    onnx.checker.check_model(graph_model)
    node_counts = Counter(node.op_type for node in graph_model.graph.node)
    if node_counts["Conv"] != 20 or node_counts["BatchNormalization"]:
        raise ValueError(f"Неочікуваний граф експортованої ResNet-18: {dict(node_counts)}.")
    return graph_model.graph, {
        "seconds": elapsed,
        "opset": 17,
        "conv_nodes": node_counts["Conv"],
        "batch_normalization_nodes": node_counts["BatchNormalization"],
        "explicit_dynamo_false": bool(legacy_args),
    }


def weight_ranges(graph):
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    convolutions = []
    for node in graph.node:
        if node.op_type == "Conv":
            weights = numpy_helper.to_array(initializers[node.input[1]])
            alpha = np.abs(weights).max(axis=(1, 2, 3))
            median, maximum = float(np.median(alpha)), float(alpha.max())
            if median <= 0 or not np.isfinite(maximum):
                raise ValueError(f"Неможливо обчислити скінченне r для {node.name}.")
            convolutions.append({
                "name": node.name, "alpha_median": median, "alpha_max": maximum,
                "ratio": maximum / median, "lost_bits": log2(maximum / median),
            })
    convolutions.sort(key=lambda conv: conv["ratio"], reverse=True)
    median_ratio = float(np.median([conv["ratio"] for conv in convolutions]))
    return {"layers": convolutions, "median_ratio": median_ratio, "median_lost_bits": log2(median_ratio)}


class Reader(CalibrationDataReader):
    def __init__(self, samples, transform):
        self.samples = samples
        self.transform = transform
        self.rewind()

    def get_next(self):
        sample = next(self.iterator, None)
        if sample is None:
            return None
        return {"input": read_image(sample, self.transform).unsqueeze(0).numpy()}

    def rewind(self):
        self.iterator = iter(self.samples)


def prepare_quantization(fp32_path, prep_path):
    started = perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    return perf_counter() - started


def quantize(prep_path, path, reader, per_channel):
    reader.rewind()
    started = perf_counter()
    quantize_static(
        str(prep_path), str(path), reader,
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return perf_counter() - started


def cpu_session(path):
    options = ort.SessionOptions()
    options.intra_op_num_threads = THREADS
    options.inter_op_num_threads = THREADS
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


def macro_f1(labels, predictions):
    return float(f1_score(labels, predictions, labels=range(len(CLASSES)), average="macro", zero_division=0))


def evaluate_fp32(model, session, samples, transform):
    labels, torch_predictions, fp32_predictions = [], [], []
    max_diff = 0.0
    with torch.no_grad():
        for inputs, targets in test_batches(samples, transform):
            pytorch = model(inputs).numpy()
            fp32 = session.run(["logits"], {"input": inputs.numpy()})[0]
            if not (np.isfinite(pytorch).all() and np.isfinite(fp32).all()):
                raise ValueError("PyTorch або FP32 повернула нескінченні логіти.")
            max_diff = max(max_diff, float(np.max(np.abs(fp32 - pytorch))))
            torch_predictions.append(pytorch.argmax(axis=1))
            fp32_predictions.append(fp32.argmax(axis=1))
            labels.append(targets)
    labels = np.concatenate(labels)
    pytorch = np.concatenate(torch_predictions)
    fp32 = np.concatenate(fp32_predictions)
    agreement = float(np.mean(fp32 == pytorch))
    result = {
        "test_count": len(labels),
        "max_abs_logit_diff": max_diff,
        "max_allowed_abs_logit_diff": MAX_EXPORT_ERROR,
        "argmax_agreement": agreement,
        "pytorch_macro_f1": macro_f1(labels, pytorch),
        "fp32_macro_f1": macro_f1(labels, fp32),
    }
    if max_diff >= MAX_EXPORT_ERROR or agreement != 1:
        raise ValueError(f"ONNX FP32 не пройшла перевірку експорту: {result}.")
    return labels, fp32, result


def evaluate_int8(sessions, samples, transform):
    predictions = {variant: [] for variant in sessions}
    for inputs, _ in test_batches(samples, transform):
        feed = {"input": inputs.numpy()}
        for variant, session in sessions.items():
            logits = session.run(["logits"], feed)[0]
            if not np.isfinite(logits).all():
                raise ValueError(f"{variant} повернула нескінченні логіти.")
            predictions[variant].append(logits.argmax(axis=1))
    return {variant: np.concatenate(batches) for variant, batches in predictions.items()}


def quality_metrics(labels, predictions, fp32):
    correct, fp32_correct = predictions == labels, fp32 == labels
    b = int(np.count_nonzero(correct & ~fp32_correct))
    c = int(np.count_nonzero(fp32_correct & ~correct))
    n = len(labels)
    accuracy = float(correct.mean())
    exceeds_noise = abs(b - c) > 2 * sqrt(b + c)
    return {
        "macro_f1": macro_f1(labels, predictions),
        "accuracy": accuracy,
        "agreement_fp32": float(np.mean(predictions == fp32)),
        "b": b, "c": c,
        "delta_accuracy": (b - c) / n,
        "paired_se": sqrt(b + c) / n,
        "single_se": sqrt(accuracy * (1 - accuracy) / n),
        "exceeds_noise": exceeds_noise,
        "direction": ("improvement" if b > c else "decline") if exceeds_noise else "within_noise",
    }


def measure_latency(sessions, input_array):
    feed = {"input": input_array}
    output_names = ["logits"]
    samples = {variant: [] for variant in sessions}
    for _ in range(LATENCY_ROUNDS):
        for variant, session in sessions.items():
            for _ in range(WARMUP_CALLS):
                session.run(output_names, feed)
            seconds = []
            for _ in range(TIMED_CALLS):
                start = perf_counter()
                session.run(output_names, feed)
                end = perf_counter()
                seconds.append(end - start)
            samples[variant].append([value * 1000 for value in seconds])
    results = {}
    for variant, rounds in samples.items():
        round_p50 = [float(np.percentile(values, 50)) for values in rounds]
        p50, p95 = np.percentile(list(chain.from_iterable(rounds)), [50, 95])
        results[variant] = {
            "p50_ms": float(p50), "p95_ms": float(p95),
            "round_p50_ms": round_p50, "round_samples_ms": rounds,
        }
    return results
