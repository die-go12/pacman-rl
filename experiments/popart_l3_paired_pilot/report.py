"""Validate and report frozen, paired L3 continuations without policy inference."""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import zipfile

ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ("seed", "game", "life", "stratum", "offset", "replica", "arm",
           "reached_l4", "steps", "discounted_return", "stop")
OFFSETS = (0, 5, 15)
ARMS = ("original", "alternative")
STRATA = ("immediate_alt", "no_immediate_alt")
STOPS = ("death", "cut", "terminal", "horizon")
REPLICAS = 32
HORIZON = 1000
CASE_KEYS = ("seed", "game", "life", "stratum")


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def case_key(row):
    return tuple(row[key] for key in CASE_KEYS)


def validate_selection(selection):
    cases = selection.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("Selection must contain at least one predeclared death case.")
    protocol = selection.get("protocol", {})
    for key, expected in (("gamma", .99), ("training_reward_scale", .1), ("paired_replicas", REPLICAS),
                          ("horizon", HORIZON), ("offsets", list(OFFSETS))):
        if key in protocol and protocol[key] != expected:
            raise ValueError("The predeclared continuation protocol changed.")
    seen, games, deaths = set(), set(), set()
    for case in cases:
        key = case_key(case)
        if (type(case["seed"]) is not int or case["seed"] not in (0, 1, 2)
                or type(case["game"]) is not int or not 0 <= case["game"] < 64
                or type(case["life"]) is not int or case["life"] not in (1, 2, 3)
                or case["stratum"] not in STRATA):
            raise ValueError("Invalid predeclared seed/game/lost-life/stratum identity.")
        game = (case["seed"], case["game"], case["stratum"])
        death = (case["seed"], case["game"], case["life"])
        if key in seen or game in games or death in deaths:
            raise ValueError("Selection duplicates a case or game within a model/stratum.")
        seen.add(key)
        games.add(game)
        deaths.add(death)
        snapshots = case.get("offsets", [])
        if len(snapshots) != 3 or {row["offset"] for row in snapshots} != set(OFFSETS):
            raise ValueError("Each case requires the predeclared offsets 0/5/15 exactly once.")
        fatal = next(row for row in snapshots if row["offset"] == 0)
        for snapshot in snapshots:
            if type(snapshot["offset"]) is not int:
                raise ValueError("Offsets must be integer transition counts.")
            legal, probabilities = snapshot["legal"], snapshot["probabilities"]
            original, alternative = snapshot["original_action"], snapshot["alternative_action"]
            if (len(legal) != 4 or any(type(value) is not bool for value in legal)
                    or sum(legal) < 2 or len(probabilities) != 4
                    or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities)
                    or not math.isclose(sum(probabilities), 1., abs_tol=1e-5)):
                raise ValueError("Selection must preserve four legal flags and actual policy probabilities.")
            if type(original) is not int or original not in range(4) or not legal[original]:
                raise ValueError("The recorded original first action must be legal.")
            expected = min((action for action in range(4) if legal[action] and action != original),
                           key=lambda action: (-probabilities[action], action))
            if type(alternative) is not int or alternative != expected:
                raise ValueError("Alternative must be highest-probability other legal action, lowest-index tie.")
            if (snapshot["level"] != 3 or snapshot["lives"] != fatal["lives"]
                    or not 1 <= snapshot["lives"] <= 3
                    or fatal["step"] - snapshot["step"] != snapshot["offset"]):
                raise ValueError("Offsets must remain in the same recorded life/L3 window.")
    return cases


def validate_pairs(selection, outcomes):
    cases = validate_selection(selection)
    expected = {(case_key(case), offset, replica, arm)
                for case in cases for offset in OFFSETS for replica in range(REPLICAS) for arm in ARMS}
    actual = set()
    for row in outcomes:
        key = (case_key(row), row["offset"], row["replica"], row["arm"])
        if key not in expected or key in actual:
            raise ValueError("Outcome has an unexpected/duplicate case, offset, paired replica or arm.")
        actual.add(key)
        if (type(row["reached_l4"]) is not int or row["reached_l4"] not in (0, 1)
                or type(row["steps"]) is not int or not 1 <= row["steps"] <= HORIZON
                or not math.isfinite(row["discounted_return"]) or row["stop"] not in STOPS):
            raise ValueError("Outcome has an invalid success, observed length, finite restricted return or stop.")
        if row["stop"] == "horizon" and row["steps"] != HORIZON:
            raise ValueError("A horizon-censored continuation must contain 1000 executed transitions.")
    if actual != expected:
        raise ValueError("Every selected case/offset needs 32 complete paired original/alternative outcomes.")


def verify_hash_tables(document):
    for field in ("input_sha256", "source_sha256"):
        for name, expected in document.get(field, {}).items():
            if "://" in name:
                raise ValueError("Report inputs must be local; remote access is not authorized.")
            path = Path(name)
            if len(name) > 2 and name[1] == ":":
                path = Path("/mnt/" + name[0].lower() + "/" + name[3:].replace("\\", "/"))
            path = path if path.is_absolute() else ROOT / path
            if not path.is_file() or digest(path) != expected:
                raise ValueError(f"A pinned local input/source changed: {name}")


def load_study(output):
    output = Path(output)
    receipt = read_json(output / "collection.json")
    if receipt.get("passed") is not True:
        raise ValueError("A passed simulation collection is required before reporting.")
    for key, name in (("selection_sha256", "selection.json"), ("outcomes_sha256", "outcomes.csv")):
        if receipt.get(key) != digest(output / name):
            raise ValueError("Selection/outcomes identity differs from the completed collection.")
    selection = read_json(output / "selection.json")
    with (output / "outcomes.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("The fixed outcome CSV column contract changed.")
        outcomes = []
        for source in reader:
            row = dict(source)
            for key in ("seed", "game", "life", "offset", "replica", "reached_l4", "steps"):
                row[key] = int(source[key])
            row["discounted_return"] = float(source["discounted_return"])
            outcomes.append(row)
    validate_pairs(selection, outcomes)
    for key, value in (("rows", len(outcomes)), ("expected_rows", len(outcomes)),
                       ("paired_replicas", REPLICAS), ("horizon", HORIZON)):
        if key in receipt and receipt[key] != value:
            raise ValueError("Collection counts or paired/horizon protocol disagree with raw outcomes.")
    verify_hash_tables(selection)
    verify_hash_tables(receipt)
    return dict(selection=selection, outcomes=outcomes, collection=receipt)


def arm_summary(rows):
    counts = Counter(row["stop"] for row in rows)
    return dict(l4_rate=statistics.mean(row["reached_l4"] for row in rows),
                steps=statistics.mean(row["steps"] for row in rows),
                discounted_return=statistics.mean(row["discounted_return"] for row in rows),
                replicas=len(rows), stops={stop: counts[stop] for stop in STOPS})


def aggregate(records, keys):
    groups = defaultdict(list)
    for row in records:
        groups[tuple(row[key] for key in keys)].append(row)
    result = []
    for group, selected in sorted(groups.items()):
        per_case = defaultdict(list)
        for row in selected:
            per_case[case_key(row)].append(row)
        case_means = []
        for snapshots in per_case.values():
            case_means.append({arm: {metric: statistics.mean(row[arm][metric] for row in snapshots)
                                    for metric in ("l4_rate", "steps", "discounted_return")}
                               for arm in ARMS})
        row = dict(zip(keys, group))
        row.update(cases=len(per_case), snapshots=len(selected),
                   represented_models=len({item["seed"] for item in selected}),
                   weighting_unit="selected_death_case", offsets_averaged=sorted({item["offset"] for item in selected}))
        for arm in ARMS:
            row[arm] = {metric: statistics.mean(case[arm][metric] for case in case_means)
                        for metric in ("l4_rate", "steps", "discounted_return")}
            row[arm]["stops"] = {stop: sum(item[arm]["stops"][stop] for item in selected) for stop in STOPS}
        row["paired_delta"] = {metric: row["alternative"][metric] - row["original"][metric]
                               for metric in ("l4_rate", "steps", "discounted_return")}
        signs = [sum(item["alternative"]["l4_rate"] - item["original"]["l4_rate"] for item in snapshots)
                 for snapshots in per_case.values()]
        row.update(l4_positive_cases=sum(value > 0 for value in signs), l4_tied_cases=sum(value == 0 for value in signs),
                   l4_negative_cases=sum(value < 0 for value in signs))
        result.append(row)
    return result


def summarize(data):
    buckets = defaultdict(list)
    for row in data["outcomes"]:
        buckets[(case_key(row), row["offset"], row["arm"])].append(row)
    records = []
    for case in data["selection"]["cases"]:
        for offset in OFFSETS:
            row = {key: case[key] for key in CASE_KEYS}
            row["offset"] = offset
            for arm in ARMS:
                row[arm] = arm_summary(buckets[(case_key(case), offset, arm)])
            row["paired_delta"] = {metric: row["alternative"][metric] - row["original"][metric]
                                   for metric in ("l4_rate", "steps", "discounted_return")}
            records.append(row)
    return dict(selected_cases=len(data["selection"]["cases"]), snapshots=len(records), raw_continuations=len(data["outcomes"]),
                paired_replicas_per_snapshot=REPLICAS, horizon=HORIZON, gamma=.99, reward_scale=.1,
                case_offsets=records, by_case=aggregate(records, CASE_KEYS),
                by_stratum_offset=aggregate(records, ("stratum", "offset")),
                by_model_stratum_offset=aggregate(records, ("seed", "stratum", "offset")),
                by_model_stratum=aggregate(records, ("seed", "stratum")), by_stratum=aggregate(records, ("stratum",)),
                pools=data["selection"].get("pools", []),
                weighting="Each selected death case has equal weight; offsets within a case are averaged only in explicit cross-offset summaries.",
                no_population_prevalence_or_independent_training_replication_claim=True,
                survival_scope="Observed transitions including forced first and final death transition; no extrapolation past cuts/horizon.",
                return_scope="Restricted discounted training return on observed prefix; not an uncensored lifetime value.")


def draw_figures(summary, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    titles = {"immediate_alt": "Alternativa inmediata no letal en el registro",
              "no_immediate_alt": "Sin alternativa inmediata no letal en el registro"}
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 8), layout="constrained")
    metrics = (("l4_rate", "Llegan a L4 antes de perder la vida (%)", 100.),
               ("steps", "Transiciones observadas hasta el stop", 1.),
               ("discounted_return", "Retorno descontado restringido", 1.))
    maximum_steps = max(row[arm]["steps"] for row in summary["by_stratum_offset"] for arm in ARMS)
    returns = [row[arm]["discounted_return"] for row in summary["by_stratum_offset"] for arm in ARMS]
    for stratum, row_axes in zip(STRATA, axes):
        groups = {row["offset"]: row for row in summary["by_stratum_offset"] if row["stratum"] == stratum}
        for ax, (metric, title, scale) in zip(row_axes, metrics):
            if groups:
                for arm, label, color in (("original", "Original", "#697fa5"),
                                          ("alternative", "Alternativa predeclarada", "#008675")):
                    ax.plot((0, 1, 2), [scale * groups[offset][arm][metric] for offset in (15, 5, 0)],
                            marker="s" if arm == "original" else "o", markersize=7 if arm == "original" else 4,
                            linestyle="--" if arm == "original" else "-", color=color, label=label)
                ax.set_title(f"{title}\nn={groups[0]['cases']} casos; media con peso igual por caso", fontsize=10)
            else:
                ax.text(.5, .5, "Sin casos seleccionados\nNo estimable", transform=ax.transAxes, ha="center")
            ax.set(xticks=(0, 1, 2), xticklabels=("15 antes", "5 antes", "0: referencia"))
            ax.grid(alpha=.18)
            if metric == "l4_rate":
                ax.set_ylim(0, 105)
            elif metric == "steps":
                ax.set_ylim(0, max(1, maximum_steps) * 1.1)
            else:
                ax.set_ylim(min(0, min(returns)) * 1.1, max(1, max(returns)) * 1.1)
            if ax is row_axes[0]:
                ax.set_ylabel(titles[stratum], fontsize=9)
    if any(row["stratum"] == STRATA[0] for row in summary["by_stratum_offset"]):
        axes[0, 0].legend(fontsize=8)
    fig.suptitle("PPO congelado: dos primeras acciones, misma continuación greedy y azar emparejado\n"
                 "Casos elegidos por muerte en L3; estratos separados. No es rendimiento poblacional ni nuevo entrenamiento.", fontsize=12)
    fig.savefig(folder / "paired_continuations.png", dpi=155)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.9), layout="constrained")
    for ax, stratum in zip(axes, STRATA):
        groups = {row["offset"]: row for row in summary["by_stratum_offset"] if row["stratum"] == stratum}
        bottom = [0, 0, 0]
        for field, label, color in (("l4_positive_cases", "Más L4", "#008675"), ("l4_tied_cases", "Igual L4", "#8793a3"),
                                    ("l4_negative_cases", "Menos L4", "#bc7042")):
            heights = [groups[offset][field] if groups else 0 for offset in (15, 5, 0)]
            ax.bar((0, 1, 2), heights, bottom=bottom, color=color, label=label)
            bottom = [a + b for a, b in zip(bottom, heights)]
        ax.set(title=titles[stratum], xticks=(0, 1, 2), xticklabels=("15 antes", "5 antes", "0: referencia"),
               ylabel="Casos: signo de alternativa − original en L4", ylim=(0, max(1, max(bottom)) + .5))
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
        if not groups:
            ax.text(.5, .5, "Sin casos seleccionados", transform=ax.transAxes, ha="center")
    axes[0].legend(fontsize=8)
    fig.suptitle("Contraste L4 por caso: positivo / empatado / negativo\n32 pares por estado no son32 semillas de entrenamiento; no se elige la mejor alternativa por resultados", fontsize=11)
    fig.savefig(folder / "paired_case_signs.png", dpi=155)
    plt.close(fig)


def write_report(summary, folder):
    lines = ["# Continuaciones emparejadas antes de muertes en L3", "",
             "**No es una estimación poblacional ni un nuevo benchmark.** Se estudian estados de desarrollo elegidos por muerte, "
             "con dos estratos deliberados; no se mezclan para estimar prevalencia.", "",
             f"Se seleccionaron **{summary['selected_cases']} casos**, tres offsets por caso (0/5/15), "
             f"32 pares por estado y {summary['raw_continuations']} continuaciones. Cada caso pesa igual en los resúmenes; "
             "las tablas entre offsets primero promedian dentro del caso. Los casos pueden estar correlacionados dentro de un mismo juego/modelo.", "",
             "## Resultado primario: llegar a L4 antes de perder esa vida", "",
             "La acción original y la alternativa de mayor probabilidad entre las otras legales se fijan antes de simular; "
             "empates por menor índice. Ambas continúan con el mismo PPO greedy congelado y 32 claves ambientales frescas emparejadas. "
             "No se reutiliza el azar de la muerte conocida. El offset0 es una referencia descriptiva, no una decisión elegida por mejora.", "",
             "| Estrato | Offset | Casos | L4 original | L4 alternativa | Δ L4 (pp) | Casos + / = / − |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["by_stratum_offset"]:
        lines.append(f"| {row['stratum']} | {row['offset']} | {row['cases']} | {100*row['original']['l4_rate']:.2f}% | "
                     f"{100*row['alternative']['l4_rate']:.2f}% | {100*row['paired_delta']['l4_rate']:+.2f} | "
                     f"{row['l4_positive_cases']} / {row['l4_tied_cases']} / {row['l4_negative_cases']} |")
    lines += ["", "## Supervivencia observada, retorno y censura", "",
              "Los pasos incluyen el movimiento forzado y la transición final de muerte. Se detiene en la primera pérdida de vida, "
              "corte, terminal o 1000 transiciones; **no** se detiene al entrar a L4. Por eso `reached_l4=1` junto con `stop=death` es válido: "
              "llegó antes y murió después.", "",
              "`horizon` indica censura derecha a 1000. Los cortes ambientales y terminales se cuentan aparte: no se inventa su duración futura. "
              "El retorno usa gamma 0,99 y recompensa de entrenamiento escalada 0,1 sobre el prefijo observado; es restringido, no valor completo de toda la vida. "
              "Más pasos sin mayor L4 sólo describe demora observada; no prueba que inevitablemente habría muerto ni que después habría completado el tablero.", "",
              "| Estrato | Offset | Δ pasos observados | Δ retorno restringido | Cortes O/A | Horizonte O/A | Terminal O/A |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for row in summary["by_stratum_offset"]:
        a, b = row["original"]["stops"], row["alternative"]["stops"]
        lines.append(f"| {row['stratum']} | {row['offset']} | {row['paired_delta']['steps']:+.2f} | "
                     f"{row['paired_delta']['discounted_return']:+.4f} | {a['cut']}/{b['cut']} | "
                     f"{a['horizon']}/{b['horizon']} | {a['terminal']}/{b['terminal']} |")
    lines += ["", "## Cohorte, exclusiones y shortfall", "",
              "Los tamaños de pool, exclusiones y faltantes de selección se conservan sin reemplazos por resultados:", "",
              "```json", json.dumps(summary["pools"], ensure_ascii=False, indent=2), "```", "",
              "## Alcance y archivos", "",
              "Las 32 réplicas describen azar condicional a un estado; no son 32 entrenamientos. "
              "Las semillas de entrenamiento/modelos son la unidad de replicación del entrenamiento y aquí permanecen congeladas. "
              "No se infiere causalidad general, calibración global del crítico ni optimalidad de la alternativa; no se cambia recompensa, entorno o política.", "",
              "`summary.json` contiene resultados por caso/offset, caso, modelo/estrato y estrato; "
              "los estratos nunca se presentan como prevalencia poblacional. Los conteos de stops son continuaciones, no casos independientes.", "",
              "No se genera metraje nuevo ni se presenta una simulación como grabación original. El vídeo original L3 del estudio se mantiene sin cambios fuera de este reporte.", "",
              "El ZIP conserva selección, resultados brutos, recibo de colección, fuentes y figuras. Su manifiesto SHA256 y CRC se verifican; no incluye pesos."]
    with (folder / "report.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def create_archive(output, folder, archive):
    paths = {name: output / name for name in ("selection.json", "outcomes.csv", "collection.json")}
    for path in sorted(folder.iterdir()):
        if path.is_file():
            paths["presentation/" + path.name] = path
    for path in sorted(Path(__file__).parent.iterdir()):
        if path.is_file() and path.suffix in (".py", ".md"):
            paths["sources/" + path.name] = path
    hashes = {name: digest(path) for name, path in paths.items()}
    archive.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for name, path in paths.items():
            zipped.write(path, name)
        zipped.writestr("ARCHIVE_MANIFEST.json", json.dumps(dict(files_sha256=hashes, models_included=False), indent=2))
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:
            raise ValueError("ZIP CRC verification failed.")
        for name, expected in hashes.items():
            value = hashlib.sha256()
            with zipped.open(name) as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    value.update(chunk)
            if value.hexdigest() != expected:
                raise ValueError("ZIP entry SHA256 verification failed.")
    return dict(archive=str(archive), sha256=digest(archive), entries=len(hashes), verified="all entries CRC+SHA256", models_included=False)


def generate(output, archive):
    output, archive = Path(output).resolve(), Path(archive).resolve()
    folder = output / "presentation"
    if folder.exists() or archive.exists():
        raise FileExistsError("Refusing to overwrite a presentation or archive; use a fresh study output.")
    data = load_study(output)
    identity = {name: digest(output / name) for name in ("selection.json", "outcomes.csv", "collection.json")}
    summary = summarize(data)
    summary["input_files_sha256"] = identity
    folder.mkdir(exist_ok=False)
    write_json(folder / "summary.json", summary)
    draw_figures(summary, folder)
    write_report(summary, folder)
    # Verify source outcomes again after rendering, before accepting a compact bundle.
    load_study(output)
    if any(digest(output / name) != expected for name, expected in identity.items()):
        raise ValueError("Completed input bytes changed during reporting; refusing a mismatched archive.")
    receipt = create_archive(output, folder, archive)
    write_json(folder / "archive_receipt.json", receipt)
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Completed simulator output containing selection/outcomes/collection.")
    parser.add_argument("--archive", type=Path, required=True, help="Fresh local compact ZIP; existing files are never overwritten.")
    args = parser.parse_args()
    try:
        receipt = generate(args.output, args.archive)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(2, f"Report error: {error}\n")
    print(json.dumps(receipt, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
