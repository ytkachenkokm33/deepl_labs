"""Запускає лабораторну роботу та записує результати в JSON без зміни README."""

import argparse
import hashlib
import json
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import sklearn
import torch
import torchvision
from PIL import __version__ as pillow_version

from data import QUALITY_BATCH_SIZE, calibration_samples, image_transform, load_split, read_image
from experiment import (
    LATENCY_ROUNDS, THREADS, TIMED_CALLS, WARMUP_CALLS, Reader, cpu_session,
    evaluate_fp32, evaluate_int8, export_fp32, load_model, measure_latency,
    prepare_quantization, quality_metrics, quantize, weight_ranges,
)
from report import read_forecast, write_text


def sysctl(key):
    response = subprocess.run(
        ["sysctl", "-n", key], capture_output=True, text=True, check=False,
    )
    return response.stdout.strip() if response.returncode == 0 else ""


def cpu_model():
    if platform.system() == "Darwin":
        return sysctl("machdep.cpu.brand_string") or platform.processor() or platform.machine()
    if platform.system() == "Windows":
        import winreg

        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    if platform.system() == "Linux":
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition(":")
            if name.strip() == "model name":
                return value.strip()
    return platform.processor() or platform.machine()


def environment():
    # Маска NumPy фіксує доступність ISA для процесу. Вибір ядра робить ONNX Runtime.
    features = np.core._multiarray_umath.__cpu_features__
    return {
        "cpu": cpu_model(),
        "arch": platform.machine(),
        "os": f"macOS {platform.mac_ver()[0]}" if platform.system() == "Darwin" else platform.platform(),
        "cpu_features": {
            name: bool(features.get(name, False))
            for name in ("AVX2", "AVX512VNNI", "AVX512_CLX", "ASIMDDP")
        },
        "apple_dotprod": sysctl("hw.optional.arm.FEAT_DotProd") == "1" if platform.system() == "Darwin" else None,
        "versions": {
            "Python": platform.python_version(), "PyTorch": torch.__version__,
            "torchvision": torchvision.__version__, "ONNX": onnx.__version__,
            "ONNX Runtime": ort.__version__, "NumPy": np.__version__,
            "scikit-learn": sklearn.__version__, "Pillow": pillow_version,
        },
        "provider": "CPUExecutionProvider",
        "intra_op_num_threads": THREADS,
        "inter_op_num_threads": THREADS,
        "quality_batch_size": QUALITY_BATCH_SIZE,
        "latency_batch_size": 1,
    }


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def latency_comparison(latency):
    fp32, int8 = latency["FP32"], latency["INT8 per-channel"]
    a, b = fp32["round_p50_ms"], int8["round_p50_ms"]
    direction = "faster" if max(b) < min(a) else "slower" if max(a) < min(b) else "overlap"
    return {
        "p50_ratio": fp32["p50_ms"] / int8["p50_ms"],
        "p95_ratio": fp32["p95_ms"] / int8["p95_ms"],
        "measurement": direction,
    }


def run(args):
    split, split_control = load_split(args.split, args.dataset)
    selected, cal_control = calibration_samples(split["train"])
    for sample in [*selected, *split["test"]]:
        if not sample.path.is_file():
            raise FileNotFoundError(f"У наборі бракує зображення {sample.path}.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_hash = sha256(args.model)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(THREADS)
    model, metadata = load_model(args.model)
    transform = image_transform(metadata["img_size"])
    paths = {
        "FP32": args.output_dir / "lab4_fp32.onnx",
        "INT8 per-channel": args.output_dir / "lab4_int8.onnx",
        "INT8 per-tensor": args.output_dir / "lab4_int8_per_tensor.onnx",
    }

    print("Контроль split.csv і калібрування пройдено. Експорт FP32.", flush=True)
    graph, export = export_fp32(model, metadata["img_size"], paths["FP32"])
    ranges = weight_ranges(graph)
    del graph
    readme = args.output_dir / "README.md"
    forecast = read_forecast(readme, checkpoint_hash)
    fp32_session = cpu_session(paths["FP32"])
    print("Перевірка відповідності PyTorch і ONNX на test.", flush=True)
    labels, fp32, equivalence = evaluate_fp32(model, fp32_session, split["test"], transform)
    del model

    reader = Reader(selected, transform)
    timings = {}
    print("Починається калібрування INT8.", flush=True)
    with tempfile.TemporaryDirectory(prefix="lab4-prep-") as temporary:
        prep = Path(temporary) / "lab4_prep.onnx"
        timings["preprocess_seconds"] = prepare_quantization(paths["FP32"], prep)
        timings["per_channel_seconds"] = quantize(prep, paths["INT8 per-channel"], reader, per_channel=True)
        timings["per_tensor_seconds"] = quantize(prep, paths["INT8 per-tensor"], reader, per_channel=False)

    print("Оцінювання обох INT8-моделей на test.", flush=True)
    sessions = {variant: cpu_session(paths[variant]) for variant in ("INT8 per-channel", "INT8 per-tensor")}
    predictions = {"FP32": fp32, **evaluate_int8(sessions, split["test"], transform)}
    quality = {variant: quality_metrics(labels, values, fp32) for variant, values in predictions.items()}
    del sessions["INT8 per-tensor"]

    sample = split["test"][0]
    latency_input = read_image(sample, transform).unsqueeze(0).numpy()
    print("Затримка на CPU: 3 раунди, FP32 → INT8.", flush=True)
    latency = measure_latency({"FP32": fp32_session, **sessions}, latency_input)
    files = {variant: {"bytes": path.stat().st_size} for variant, path in paths.items()}
    for values in files.values():
        values["mb"] = values["bytes"] / 1_000_000
    results = {
        "model": {**metadata, "checkpoint_sha256": checkpoint_hash, "split_sha256": sha256(args.split)},
        "environment": environment(),
        "split": split_control,
        "calibration": {**cal_control, "seed": 0, "batch_size": 1,
                        "filenames": [sample.filename for sample in selected]},
        "export": {**export, **equivalence},
        "quantization": {"format": "QDQ", "activation": "QUInt8", "weight": "QInt8",
                         "calibration_method": "MinMax", "skip_symbolic_shape": True, **timings},
        "weight_ranges": ranges,
        "forecast": forecast,
        "quality": quality,
        "latency": {
            "protocol": {"rounds": LATENCY_ROUNDS, "warmup_per_round": WARMUP_CALLS,
                         "timed_per_round": TIMED_CALLS, "input_file": sample.filename,
                         "input_class": sample.class_name, "input_shape": list(latency_input.shape)},
            "variants": latency,
            **latency_comparison(latency),
        },
        "files": files,
        "size_ratio": files["FP32"]["bytes"] / files["INT8 per-channel"]["bytes"],
    }
    result_path = args.output_dir / "lab4_results.json"
    write_text(result_path, json.dumps(results, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    print(f"Готово: {result_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="Ваги lab3_model.pt")
    parser.add_argument("--split", type=Path, required=True, help="Поділ split.csv із ЛР3")
    parser.add_argument("--dataset", type=Path, required=True, help="Корінь набору із seg_train і seg_test")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent,
                        help="Тека результатів (типово тека lab4)")
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Помилка: {error}\n")


if __name__ == "__main__":
    main()
