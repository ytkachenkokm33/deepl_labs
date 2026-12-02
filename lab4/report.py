"""Формує таблиці лише з JSON-результатів і зберігає попередній прогноз."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


FORECAST_START = "<!-- lab4:forecast:start -->"
FORECAST_END = "<!-- lab4:forecast:end -->"
RESULTS_START = "<!-- lab4:results:start -->"
RESULTS_END = "<!-- lab4:results:end -->"
FORECAST_DATA = "<!-- lab4:forecast:data "


def write_text(path, content):
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=path.parent, delete=False,
    ) as stream:
        pending = Path(stream.name)
        stream.write(content)
    try:
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def readme_text(path):
    source = path if path.exists() else Path(__file__).with_name("README.md")
    return source.read_text(encoding="utf-8")


def replace_block(text, start, end, content):
    before, _, remaining = text.partition(start)
    _, _, after = remaining.partition(end)
    if start not in text or end not in remaining:
        raise ValueError("У README бракує маркерів для звіту.")
    return f"{before}{start}\n\n{content}\n\n{end}{after}"


def read_forecast(path, checkpoint_hash):
    """Читає збережений прогноз, не створюючи й не змінюючи README."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    if path.exists() and FORECAST_DATA in text:
        payload = text.split(FORECAST_DATA, 1)[1].split(" -->", 1)[0]
        forecast = json.loads(payload)
        if forecast["checkpoint_sha256"] != checkpoint_hash:
            raise ValueError("У README вже є прогноз для інших ваг. Вкажіть іншу --output-dir.")
        return forecast

    return {
        "checkpoint_sha256": checkpoint_hash,
        "lower_agreement_than_per_channel": True,
        "per_tensor_accuracy_exceeds_noise_vs_fp32": False,
    }


def verdict(metrics):
    return {
        "within_noise": "у межах шуму",
        "improvement": "покращення понад шум",
        "decline": "погіршення понад шум",
    }[metrics["direction"]]


def write_report(path, results):
    env, check = results["environment"], results["export"]
    cal, quant = results["calibration"], results["quantization"]
    quality, latency = results["quality"], results["latency"]
    reference, channel, tensor = (quality[key] for key in ("FP32", "INT8 per-channel", "INT8 per-tensor"))
    ranges = results["weight_ranges"]
    model = results["model"]
    variants = latency["variants"]
    protocol = latency["protocol"]
    se_comparison = (
        f"Одиночна похибка у {reference['single_se'] / channel['paired_se']:.2f} раза більша. "
        if 0 < channel["paired_se"] < reference["single_se"] else ""
    )
    sections = [
        "## 1. Контроль поділу та експорту",
        f"Модель ЛР3: режим `{model['regime']}`, seed {model['seed']}, вхід {model['img_size']} × {model['img_size']}.",
        "| Частина | Кількість | Сума числових імен |\n|---|---:|---:|\n"
        + "\n".join(f"| {part} | {row['count']} | {row['filename_sum']:,} |" for part, row in results["split"].items()),
        "| Перевірка на test | Результат |\n|---|---:|\n"
        f"| Кількість зображень | {check['test_count']} |\n"
        f"| Максимум абсолютної різниці логітів | {check['max_abs_logit_diff']:.8g} |\n"
        f"| Згода argmax PyTorch та ONNX FP32 | {check['argmax_agreement']:.4f} |\n"
        f"| macro-F1 PyTorch | {check['pytorch_macro_f1']:.6f} |\n"
        f"| macro-F1 ONNX FP32 | {check['fp32_macro_f1']:.6f} |\n"
        f"| Conv / BatchNormalization | {check['conv_nodes']} / {check['batch_normalization_nodes']} |",
        "У режимі `eval()` експортер зливає пакетну нормалізацію зі згортками.",
        "## 2. Калібрування й квантизація",
        f"Після лексикографічного сортування train за іменами взято {cal['count']} індексів із "
        f"`default_rng(0).permutation(1200)`. Сума числових імен становить {cal['filename_sum']:,}. "
        "Для MinMax подається одне зображення за виклик. Діапазони активацій оцінено на train, "
        "тому оцінка на test лишається незалежною від калібрування.",
        "| Клас | Зображень |\n|---|---:|\n" + "\n".join(f"| {name} | {n} |" for name, n in cal["classes"].items()),
        "| Етап | Час, с |\n|---|---:|\n"
        f"| Експорт FP32 | {check['seconds']:.3f} |\n"
        f"| Підготовка графа | {quant['preprocess_seconds']:.3f} |\n"
        f"| Калібрування й квантизація per-channel | {quant['per_channel_seconds']:.3f} |\n"
        f"| Калібрування й квантизація per-tensor | {quant['per_tensor_seconds']:.3f} |",
        "## 3. Якість",
        "| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE | Оцінка за правилом 2σ |\n"
        "|---|---:|---:|---:|---:|---:|---:|---|\n" + "\n".join(
            f"| {variant} | {row['macro_f1']:.6f} | {row['accuracy']:.6f} | {row['agreement_fp32']:.6f} | "
            f"{row['b']} | {row['c']} | {row['delta_accuracy']:+.6f} ± {row['paired_se']:.6f} | "
            f"{'база' if variant == 'FP32' else verdict(row)} |"
            for variant, row in quality.items()
        ),
        f"Похибка accuracy однієї FP32-моделі за формулою ЛР3 становить {reference['single_se']:.6f}. "
        f"Парна похибка поканального INT8 становить {channel['paired_se']:.6f}. "
        f"{se_comparison}Для Δacc важливі {channel['b'] + channel['c']} із {check['test_count']} пар, "
        "у яких правильність відповідей різна. Спільні правильні відповіді та спільні помилки виключаються з різниці.",
        "## 4. Потензорна квантизація",
        "| Згортка | Медіана α | Максимум α | r | log₂(r), біт |\n|---|---:|---:|---:|---:|\n"
        + "\n".join(
            f"| `{row['name']}` | {row['alpha_median']:.6f} | {row['alpha_max']:.6f} | "
            f"{row['ratio']:.3f} | {row['lost_bits']:.3f} |" for row in ranges["layers"][:3]
        ),
        f"Медіана r за всіма згортками становить {ranges['median_ratio']:.3f}, що відповідає "
        f"{ranges['median_lost_bits']:.3f} біта для медіанного каналу.",
        tensor_summary(channel, tensor, reference),
        "Згода враховує кожну зміну класу, зокрема заміну однієї помилки іншою. "
        "Macro-F1 агрегує помилки за класами, тому зміни можуть компенсуватися. "
        "Перехід від помилки до правильної відповіді додає одиницю до b, а протилежний перехід додає одиницю до c.",
        "## 5. Затримка",
        f"CPU **{env['cpu']}** (`{env['arch']}`), ОС **{env['os']}**. "
        + ", ".join(f"{name} {version}" for name, version in env["versions"].items()) + ".",
        f"`{env['provider']}`, внутрішньоопераційні та міжопераційні потоки по 1. "
        f"Перший тестовий файл `{protocol['input_class']}/{protocol['input_file']}`, "
        f"вхід float32 форми `{protocol['input_shape']}`. У кожному з трьох раундів FP32 і INT8 "
        "в цьому порядку проходять 20 прогрівальних викликів і по 100 вимірів.",
        "| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |\n|---|---:|---:|---:|---|\n"
        + "\n".join(
            f"| {key} | {results['files'][key]['mb']:.3f} | {row['p50_ms']:.3f} | {row['p95_ms']:.3f} | "
            + ", ".join(f"{p50:.3f}" for p50 in row["round_p50_ms"]) + " |" for key, row in variants.items()
        ),
        "Бенчмарк охоплює один `sess.run` на вимір. p50 описує типовий виклик, p95 показує "
        "затримку біля верхнього краю розподілу. JSON містить усі виміри.",
        "## 6. Висновок",
        conclusion(results, channel),
    ]
    if not check["explicit_dynamo_false"]:
        sections.insert(4, "На Intel Mac PyTorch 2.2.2 використовує класичний експортер без аргументу `dynamo`.")
    write_text(path, replace_block(readme_text(path), RESULTS_START, RESULTS_END, "\n\n".join(sections)))


def tensor_summary(channel, tensor, fp32):
    agreement_result = "справдився" if tensor["agreement_fp32"] < channel["agreement_fp32"] else "не справдився"
    noise_result = "не справдився" if tensor["exceeds_noise"] else "справдився"
    return (
        f"Прогноз щодо нижчої згоди {agreement_result} "
        f"({channel['agreement_fp32']:.6f} → {tensor['agreement_fp32']:.6f}). "
        f"Зміна macro-F1 щодо FP32 становить {tensor['macro_f1'] - fp32['macro_f1']:+.6f}. "
        f"Прогноз щодо парного шуму {noise_result}: для accuracy отримано "
        f"{tensor['delta_accuracy']:+.6f} ± {tensor['paired_se']:.6f}, {verdict(tensor)}. "
        "Правило з b і c перевіряє зміну accuracy."
    )


def conclusion(results, channel):
    latency, env = results["latency"], results["environment"]
    speed = {
        "faster": "INT8 швидший і відрізки p50 за раундами не перетинаються",
        "slower": "INT8 повільніший і відрізки p50 за раундами не перетинаються",
        "overlap": "відрізки p50 за раундами перетинаються, тому зміну затримки не підтверджено",
    }[latency["measurement"]]
    features = env["cpu_features"]
    if features["AVX512VNNI"] or features["AVX512_CLX"] or features["ASIMDDP"] or env["apple_dotprod"]:
        instruction = "Процес підтримує апаратний dot product для низькорозрядних цілих операндів."
    elif features["AVX2"]:
        instruction = (
            "Процес має AVX2 без виявленого VNNI. ONNX Runtime може виконувати U8S8 через "
            "AVX2, де проміжні 16-бітні суми можуть насичуватися."
        )
    else:
        instruction = "Доступність спеціалізованої інструкції INT8 для процесу не підтверджено."
    relation = "менше" if latency["p50_ratio"] < 4 else "більше" if latency["p50_ratio"] > 4 else "на рівні"
    if channel["direction"] == "decline":
        suitability = (
            "Поканальна INT8 не підходить для застосування, де потрібно зберегти якість FP32. "
            "Її можна розглянути, якщо важливіший розмір файлу й прийнятна виміряна втрата accuracy."
        )
    elif latency["measurement"] == "faster":
        suitability = "INT8 придатна як компактніша й швидша модель за виміряної зміни якості."
    elif latency["measurement"] == "slower":
        suitability = "INT8 придатна для економії диска, якщо більша затримка прийнятна."
    else:
        suitability = "INT8 придатна для економії диска. Виграш у затримці за цим протоколом не встановлено."
    return (
        f"На {env['cpu']} з ONNX Runtime {env['versions']['ONNX Runtime']} "
        f"відношення FP32/INT8 становлять {results['size_ratio']:.3f}× для файлу, "
        f"{latency['p50_ratio']:.3f}× для p50 і {latency['p95_ratio']:.3f}× для p95. "
        f"За критерієм раундів {speed}. Згода з FP32 становить {channel['agreement_fp32']:.6f}, "
        f"зміна accuracy {channel['delta_accuracy']:+.6f} ± {channel['paired_se']:.6f} "
        f"({verdict(channel)}).\n\n"
        f"Коефіцієнт прискорення p50 {relation} чотирикратного скорочення байтів ваг. За моделлю даху "
        "скорочення обсягу ваг допомагає операціям, обмеженим пропускною здатністю пам’яті. "
        "В обчислювально обмежених шарах час залежить від продуктивності ядер CPU. "
        "Активації, перетворення Q/DQ і накладні витрати ONNX Runtime також впливають на p50. "
        f"{instruction}\n\n{suitability}"
    )
