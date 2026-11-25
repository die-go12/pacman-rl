"""Report a completed prospective L3 cohort; no model loading or inference.

python -m experiments.popart_l3_prospective.report --output EXISTING --archive NEW
"""
import argparse
import ast
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import struct
import zipfile

from experiments.popart_l3_paired_pilot import report as shared

digest = shared.digest
read_json = shared.read_json
write_json = shared.write_json
ROOT = Path(__file__).resolve().parents[2]
COLUMNS = ("seed", "game", "replica", "arm", "reached_l4", "steps", "discounted_return", "stop")
SEEDS = (0, 1, 2)
ARMS = ("original", "alternative")
METRICS = ("l4_rate", "steps", "discounted_return")
STOPS = shared.STOPS
REPLICAS, HORIZON = 32, 1000
RAW_FILES = ("protocol.json", "selection.json", "states.npz", "outcomes.csv", "collection.json")


def target_for_game(game):
    payload = f"prospective-l3-v1/824307159/{game}".encode("utf-8")
    return 1 + int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % 128


def validate_protocol(protocol):
    expected = dict(reset_root=824307159, branching_root=461903277, episodes=64, prefix_cap=10000,
                    target_limit=128, targets=[target_for_game(game) for game in range(64)])
    if any(protocol.get(key) != value for key, value in expected.items()):
        raise ValueError("The prospective reset/branching roots, caps or predeclared targets changed.")
    keys = protocol.get("reset_keys", [])
    if (len(keys) != 64 or any(len(key) != 2 or any(type(value) is not int or not 0 <= value < 2**32 for value in key) for key in keys)
            or len({tuple(key) for key in keys}) != 64):
        raise ValueError("The protocol must preserve 64 unique reset keys shared across all three models.")
    for key, value in (("gamma", .99), ("training_reward_scale", .1), ("paired_replicas", REPLICAS), ("horizon", HORIZON)):
        if key in protocol and protocol[key] != value:
            raise ValueError("The frozen continuation protocol changed.")


def validate_selection(selection, protocol):
    validate_protocol(protocol)
    games = selection.get("games", [])
    expected = {(seed, game) for seed in SEEDS for game in range(64)}
    identities = [(row["seed"], row["game"]) for row in games]
    if len(games) != 192 or set(identities) != expected:
        raise ValueError("All 192 model-game prefixes with the same 64 game IDs must remain in the cohort.")
    by_game = {}
    for row in games:
        if (type(row["seed"]) is not int or type(row["game"]) is not int
                or row["target"] != target_for_game(row["game"])
                or type(row["entered_l3"]) is not bool or type(row["selected"]) is not bool
                or row["reason"] not in ("captured", "gameover", "cut", "passed_l3", "cap")
                or row["selected"] != (row["reason"] == "captured")
                or (row["selected"] and not row["entered_l3"])):
            raise ValueError("Prospective per-game target/entry/selection metadata is inconsistent.")
        by_game[(row["seed"], row["game"])] = row
    cases = selection.get("cases", [])
    actual = set()
    state_rows = []
    for case in cases:
        key = (case["seed"], case["game"])
        if (type(case["seed"]) is not int or type(case["game"]) is not int
                or key in actual or key not in expected or not by_game[key]["selected"]):
            raise ValueError("A case is duplicated, cross-model, or not selected in the prospective cohort.")
        actual.add(key)
        if type(case["state_row"]) is not int:
            raise ValueError("Frozen-state row IDs must be integers.")
        state_rows.append(case["state_row"])
        if (type(case["lives"]) is not int or case["lives"] not in (1, 2, 3) or case["level"] != 3
                or type(case["step"]) is not int or not 0 <= case["step"] < 10000
                or type(case["eligible_count"]) is not int or case["eligible_count"] != target_for_game(case["game"])):
            raise ValueError("Capture must be the predeclared eligible L3 decision, not a death-conditioned state.")
        legal, probabilities = case["legal"], case["probabilities"]
        original, alternative = case["original_action"], case["alternative_action"]
        if (len(legal) != 4 or any(type(flag) is not bool for flag in legal) or sum(legal) < 2
                or len(probabilities) != 4 or any(not math.isfinite(value) or not 0 <= value <= 1 for value in probabilities)
                or not math.isclose(sum(probabilities), 1., abs_tol=1e-5)
                or type(original) is not int or original not in range(4) or not legal[original]):
            raise ValueError("Prospective cases must preserve legal actions and actual policy probabilities.")
        chosen = min((action for action in range(4) if legal[action] and action != original),
                     key=lambda action: (-probabilities[action], action))
        if type(alternative) is not int or alternative != chosen:
            raise ValueError("Alternative must be predeclared highest-probability other legal action, lower-index tie.")
    if actual != {key for key, row in by_game.items() if row["selected"]} or state_rows != list(range(len(cases))):
        raise ValueError("Cases must cover all selected games in the exact frozen-state row order.")


def validate_pairs(selection, outcomes):
    expected = {(case["seed"], case["game"], replica, arm)
                for case in selection["cases"] for replica in range(REPLICAS) for arm in ARMS}
    seen = set()
    for row in outcomes:
        key = (row["seed"], row["game"], row["replica"], row["arm"])
        if key in seen or key not in expected:
            raise ValueError("Unexpected/duplicate paired arm, replica or model-game identity.")
        seen.add(key)
        if (type(row["reached_l4"]) is not int or row["reached_l4"] not in (0, 1)
                or type(row["steps"]) is not int or not 1 <= row["steps"] <= HORIZON
                or not math.isfinite(row["discounted_return"]) or row["stop"] not in STOPS
                or (row["stop"] == "horizon" and row["steps"] != HORIZON)):
            raise ValueError("Invalid success, restricted steps/return or stop/censoring marker.")
    if seen != expected:
        raise ValueError("Each selected model-game requires 32 complete, same-state paired continuations.")


def validate_states(path, cases):
    """Check NPZ CRC and numeric NPY row shapes without loading state payloads/JAX."""
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None or not archive.namelist():
            raise ValueError("Frozen state archive is empty or corrupt.")
        for name in archive.namelist():
            with archive.open(name) as stream:
                magic = stream.read(8)
                if not name.endswith(".npy") or magic[:6] != b"\x93NUMPY" or magic[6] not in (1, 2, 3):
                    raise ValueError("Expected numeric NPY frozen state arrays.")
                size = struct.unpack("<H" if magic[6] == 1 else "<I", stream.read(2 if magic[6] == 1 else 4))[0]
                if size > 65536:
                    raise ValueError("Unexpected frozen-state array header.")
                header = ast.literal_eval(stream.read(size).decode("utf-8" if magic[6] == 3 else "latin1"))
                shape = header.get("shape", ())
                dtype = header.get("descr", "")
                if (not shape or shape[0] != cases or not isinstance(dtype, str)
                        or len(dtype) < 2 or dtype.lstrip("<>=|")[:1] not in ("b", "i", "u", "f", "c", "?")):
                    raise ValueError("Frozen states must have exactly one aligned numeric row per selected case.")


def load_study(output):
    output = Path(output)
    receipt = read_json(output / "collection.json")
    if receipt.get("passed") is not True:
        raise ValueError("A passed prospective collection is required.")
    for stem, filename in (("protocol", "protocol.json"), ("selection", "selection.json"),
                           ("states", "states.npz"), ("outcomes", "outcomes.csv")):
        if receipt.get(stem + "_sha256") != digest(output / filename):
            raise ValueError("Collection hash mismatch for prospective protocol, cohort, states or outcomes.")
    if "selection_frozen_sha256" in receipt:
        path = output / "selection_frozen.json"
        if digest(path) != receipt["selection_frozen_sha256"]:
            raise ValueError("The attested prebranch selection receipt changed.")
        frozen = read_json(path)
        if frozen.get("passed") is not True or frozen.get("before_branch_outcomes") is not True:
            raise ValueError("The selection receipt must attest freezing before branch outcomes.")
        if any(frozen.get(stem + "_sha256") != receipt[stem + "_sha256"] for stem in ("protocol", "selection", "states")):
            raise ValueError("The prebranch fingerprints differ from the completed collection.")
    protocol, selection = read_json(output / "protocol.json"), read_json(output / "selection.json")
    validate_selection(selection, protocol)
    validate_states(output / "states.npz", len(selection["cases"]))
    with (output / "outcomes.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Prospective outcome columns differ from the fixed contract; no death offsets/strata here.")
        outcomes = []
        for source in reader:
            row = dict(source)
            for key in ("seed", "game", "replica", "reached_l4", "steps"):
                row[key] = int(source[key])
            row["discounted_return"] = float(source["discounted_return"])
            outcomes.append(row)
    validate_pairs(selection, outcomes)
    for key, value in (("rows", len(outcomes)), ("expected_rows", len(outcomes)), ("paired_replicas", REPLICAS), ("horizon", HORIZON)):
        if key in receipt and receipt[key] != value:
            raise ValueError("Collection counts or fixed continuation protocol disagree with raw outcomes.")
    shared.verify_hash_tables({"source_sha256": protocol.get("source_sha256", {})})
    shared.verify_hash_tables(selection)
    shared.verify_hash_tables(receipt)
    return dict(protocol=protocol, selection=selection, outcomes=outcomes, collection=receipt)


def raw_files(data):
    return RAW_FILES + (("selection_frozen.json",) if "selection_frozen_sha256" in data["collection"] else ())


def aggregate(cases):
    result = dict(cases=len(cases), weighting_unit="selected_model_game_case", represented_models=len({case["seed"] for case in cases}))
    for arm in ARMS:
        result[arm] = {metric: sum(case[arm][metric] for case in cases) / len(cases) if cases else None for metric in METRICS}
        result[arm]["stops"] = {stop: sum(case[arm]["stops"][stop] for case in cases) for stop in STOPS}
    result["paired_delta"] = {metric: sum(case["paired_delta"][metric] for case in cases) / len(cases) if cases else None for metric in METRICS}
    result["signs"] = {metric: dict(win=sum(case["paired_delta"][metric] > 0 for case in cases),
                                  tie=sum(case["paired_delta"][metric] == 0 for case in cases),
                                  loss=sum(case["paired_delta"][metric] < 0 for case in cases)) for metric in METRICS}
    return result


def summarize(data):
    buckets = defaultdict(list)
    for row in data["outcomes"]:
        buckets[(row["seed"], row["game"], row["arm"])].append(row)
    cases = []
    for selected in data["selection"]["cases"]:
        case = {key: selected[key] for key in ("seed", "game", "lives", "step", "state_row", "eligible_count")}
        for arm in ARMS:
            case[arm] = shared.arm_summary(buckets[(case["seed"], case["game"], arm)])
        case["paired_delta"] = {metric: case["alternative"][metric] - case["original"][metric] for metric in METRICS}
        case["comparison_sign"] = {metric: "win" if value > 0 else "loss" if value < 0 else "tie"
                                   for metric, value in case["paired_delta"].items()}
        cases.append(case)
    models = []
    for seed in SEEDS:
        games = [row for row in data["selection"]["games"] if row["seed"] == seed]
        models.append(dict(seed=seed, **aggregate([case for case in cases if case["seed"] == seed]),
            cohort=dict(model_game_prefixes=64, entered_l3=sum(row["entered_l3"] for row in games),
                selected=sum(row["selected"] for row in games), reasons=dict(Counter(row["reason"] for row in games)))))
    return dict(design="prospective_l3_eligible_choice_cohort", unique_reset_keys=64, model_game_runs=192,
        reset_root=824307159, branching_root=461903277, targets=[target_for_game(game) for game in range(64)],
        first_eligible_choice_limit=128, case_summaries=cases, per_seed=models, overall=aggregate(cases),
        raw_continuations=len(data["outcomes"]), paired_replicas=REPLICAS, horizon=HORIZON,
        gamma=.99, training_reward_scale=.1, policy_unchanged=True, new_training=False,
        collection_elapsed_seconds=data.get("collection", {}).get("elapsed_seconds"),
        not_192_independent_resets=True, monte_carlo_replicas_are_not_training_seeds=True,
        population_inference=False, prior_death_selected_study_pooled=False)


def draw_figure(summary, folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13.6, 8), layout="constrained")
    groups = summary["per_seed"] + [summary["overall"]]
    labels = [f"S{seed}\nn={summary['per_seed'][seed]['cases']}" for seed in SEEDS] + [f"Global por caso\nn={summary['overall']['cases']}"]
    for ax, metric, title, scale in zip(axes[0], METRICS, ("L4 antes de perder esta vida (%)", "Transiciones observadas hasta el stop", "Retorno descontado restringido"), (100., 1., 1.)):
        for arm, shift, color, label in (("original", -.1, "#697fa5", "Original"), ("alternative", .1, "#008675", "Alternativa predeclarada")):
            values = [scale * group[arm][metric] if group[arm][metric] is not None else math.nan for group in groups]
            ax.scatter([index + shift for index in range(4)], values, color=color, label=label, s=55)
        ax.set(title=title, xticks=range(4), xticklabels=labels)
        ax.grid(axis="y", alpha=.18)
        if metric == "l4_rate":
            ax.set_ylim(0, 105)
        if not summary["overall"]["cases"]:
            ax.text(.5, .5, "Sin casos seleccionados\nNo estimable", transform=ax.transAxes, ha="center")
    axes[0, 0].legend(fontsize=8)
    bottom = [0] * 4
    for sign, label, color in (("win", "Más L4", "#008675"), ("tie", "Igual L4", "#8793a3"), ("loss", "Menos L4", "#bc7042")):
        values = [group["signs"]["l4_rate"][sign] for group in groups]
        axes[1, 0].bar(range(4), values, bottom=bottom, color=color, label=label)
        bottom = [a + b for a, b in zip(bottom, values)]
    axes[1, 0].set(title="Signo del contraste L4 por caso", xticks=range(4), xticklabels=labels, ylabel="Casos, no réplicas independientes")
    axes[1, 0].legend(fontsize=8); axes[1, 0].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    bottom = [0] * 3
    for label, values, color in (("No entran L3", [64-r["cohort"]["entered_l3"] for r in summary["per_seed"]], "#c5cbd3"),
                                ("Entran, no seleccionados", [r["cohort"]["entered_l3"]-r["cases"] for r in summary["per_seed"]], "#ca9a4f"),
                                ("Seleccionados", [r["cases"] for r in summary["per_seed"]], "#008675")):
        axes[1, 1].bar(SEEDS, values, bottom=bottom, label=label, color=color)
        bottom = [a+b for a,b in zip(bottom,values)]
    axes[1, 1].set(title="Denominador prospectivo: 64 por modelo", xticks=SEEDS, xticklabels=("S0", "S1", "S2"), ylim=(0,64))
    axes[1, 1].legend(fontsize=8)
    bottom = [0, 0]
    for stop, color in zip(STOPS, ("#8793a3", "#ca9a4f", "#697fa5", "#008675")):
        values = [summary["overall"][arm]["stops"][stop] for arm in ARMS]
        axes[1, 2].bar((0,1), values, bottom=bottom, label=stop, color=color)
        bottom = [a+b for a,b in zip(bottom,values)]
    axes[1, 2].set(title="Stops de continuaciones (censura explícita)", xticks=(0,1), xticklabels=("Original", "Alternativa"), ylabel="Rollouts, no entrenamientos")
    axes[1, 2].legend(fontsize=8)
    fig.suptitle("PPO congelado: decisiones L3 seleccionadas prospectivamente en partidas nuevas\n"
                 "64 inicios compartidos × 3 modelos; selección entre las primeras 128 decisiones elegibles, sin observar el futuro", fontsize=12)
    fig.savefig(folder/"prospective_continuations.png", dpi=150)
    plt.close(fig)


def number(value, digits=3):
    return "NA (sin casos)" if value is None else f"{value:.{digits}f}"


def write_report(summary, folder):
    lines = ["# PPO congelado: decisiones L3 prospectivas en partidas nuevas", "",
        "**No es una estimación poblacional ni un nuevo benchmark de partidas completas.** No se mezclan los resultados con el estudio anterior condicionado a muertes.", "",
        "## De dónde salen los casos", "",
        "Se fijaron 64 claves de reinicio compartidas por los tres modelos: 192 recorridos modelo-partida, **no 192 reinicios independientes**. "
        "La raíz de juegos es 824307159 y la de continuaciones 461903277. Para cada ID 0–63 se fija por SHA256 un objetivo 1–128, igual entre modelos.", "",
        "Se captura el estado inmediatamente ANTES de la decisión L3 elegible objetivo (al menos dos acciones legales), sin saber si después habrá muerte o victoria. "
        "Un caso como máximo por modelo-partida, todos los que califican, sin sustitución. Es una selección entre las primeras 128 decisiones elegibles de juegos que califican, no una muestra uniforme del tablero.", "",
        "| Modelo | Prefijos | Entran L3 | Seleccionados | Razones de detención del prefijo |", "|---|---:|---:|---:|---|"]
    for group in summary["per_seed"]:
        cohort=group["cohort"]
        lines.append(f"| S{group['seed']} |64| {cohort['entered_l3']} | {cohort['selected']} | {json.dumps(cohort['reasons'],ensure_ascii=False)} |")
    elapsed = summary["collection_elapsed_seconds"]
    lines += ["", "Duración real de colección y continuaciones: " + (f"{elapsed:.2f} segundos." if elapsed is not None else "no incluida en el recibo.")]
    lines += ["", "## Continuaciones emparejadas", "",
        "La acción original y la alternativa de mayor probabilidad entre las otras legales se fijan antes de las continuaciones; empate por menor índice. "
        "Después de un primer movimiento forzado, ambas usan el mismo PPO greedy congelado, sin cambiar parámetros, recompensa o entorno. "
        "Cada estado tiene 32 réplicas de azar ambiental fresco compartido por los brazos; no son 32 semillas de entrenamiento.", "",
        "Primario: llegar a L4 antes de perder esta vida. Se continúa hasta perderla, corte, terminal u horizonte 1000; no se detiene por entrar en L4. "
        "Por eso llegar a L4 y morir después es válido. Los pasos incluyen la primera acción y la transición de muerte. "
        "El retorno restringido usa gamma 0,99 y recompensa escalada 0,1, sin bootstrap.", "",
        "Cada caso pesa igual en el global; éste no equilibra artificialmente los modelos con distintos números de casos. "
        "Se informa cada modelo aparte. Los casos y sus réplicas no son entrenamientos independientes.", "",
        "| Modelo / global | Casos | L4 O/A | Δ L4 (pp) | Pasos O/A | Δ pasos | Retorno O/A | Δ retorno |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, group in [(f"S{row['seed']}",row) for row in summary["per_seed"]]+[("Global por caso",summary["overall"])]:
        a,b,d=group["original"],group["alternative"],group["paired_delta"]
        percent=lambda value:number(100*value if value is not None else None,2)
        lines.append(f"| {label} | {group['cases']} | {percent(a['l4_rate'])}/{percent(b['l4_rate'])} | {percent(d['l4_rate'])} | "
            f"{number(a['steps'])}/{number(b['steps'])} | {number(d['steps'])} | {number(a['discounted_return'])}/{number(b['discounted_return'])} | {number(d['discounted_return'])} |")
    if not summary["overall"]["cases"]:
        lines += ["", "**Sin casos seleccionados: los contrastes no son estimables; no se reemplazan juegos ni se imputan efectos cero.**"]
    lines += ["", "## Casos favorables / empatados / desfavorables", "",
        "Se clasifica el signo de alternativa−original de cada media condicional; no es significancia estadística.", "",
        "| Grupo | Métrica | Más / igual / menos |", "|---|---|---|"]
    for label,group in [(f"S{row['seed']}",row) for row in summary["per_seed"]]+[("Global por caso",summary["overall"])]:
        for metric in METRICS:
            sign=group["signs"][metric]
            lines.append(f"| {label} | {metric} | {sign['win']} / {sign['tie']} / {sign['loss']} |")
    lines += ["", "## Stops, censura y límites", "",
        "`horizon` es censura derecha a 1000 transiciones. Los cortes y terminales se cuentan aparte. "
        "No se extrapola duración ni retorno después del stop: más pasos sin más L4 sólo describe demora observada, no muerte o éxito futuros.", "",
        "| Grupo | Brazo | Muerte | Corte | Terminal | Horizonte |", "|---|---|---:|---:|---:|---:|"]
    for label,group in [(f"S{row['seed']}",row) for row in summary["per_seed"]]+[("Global por caso",summary["overall"])]:
        for arm in ARMS:
            stops=group[arm]["stops"]
            lines.append(f"| {label} | {arm} | {stops['death']} | {stops['cut']} | {stops['terminal']} | {stops['horizon']} |")
    lines += ["", "`summary.json` conserva las medias, diferencias y stops de cada caso, modelo y global. "
        "No se concluye generalización, prevalencia poblacional u optimalidad de la alternativa. La comparación con el estudio previo es sólo cualitativa: "
        "aquél seleccionó muertes retrospectivamente; éste fija decisiones sin observar su futuro.", "",
        "No se inventa vídeo ni se usa metraje anterior como si correspondiera a estas continuaciones. El ZIP contiene protocolo, cohorte completa, "
        "snapshots congelados reiniciables, outcomes, recibo, figuras y fuentes; sin pesos. Cada payload tiene SHA256 y CRC verificados."]
    with (folder/"report.md").open("x",encoding="utf-8") as stream:
        stream.write("\n".join(lines)+"\n")


def create_archive(output, folder, archive, data):
    paths={name:output/name for name in raw_files(data)}
    paths.update({"presentation/"+path.name:path for path in folder.iterdir() if path.is_file()})
    source_paths={Path(__file__),Path(shared.__file__)}
    source_paths.update(path for path in Path(__file__).parent.iterdir() if path.is_file() and path.suffix in (".py",".md"))
    for document in (data["protocol"],data["selection"],data["collection"]):
        for name in document.get("source_sha256",{}):
            path=Path(name);path=path if path.is_absolute() else ROOT/path
            if path.suffix in (".py",".md") and path.is_relative_to(ROOT):source_paths.add(path)
    for path in sorted(source_paths):
        paths["sources/"+path.relative_to(ROOT).as_posix()]=path
    hashes={name:digest(path) for name,path in paths.items()}
    archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as zipped:
        for name,path in paths.items():zipped.write(path,name)
        zipped.writestr("ARCHIVE_MANIFEST.json",json.dumps(dict(files_sha256=hashes,models_included=False),indent=2))
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:raise ValueError("ZIP CRC verification failed.")
        for name,expected in hashes.items():
            value=hashlib.sha256()
            with zipped.open(name) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b""):value.update(chunk)
            if value.hexdigest()!=expected:raise ValueError("ZIP payload SHA256 verification failed.")
    return dict(archive=str(archive),sha256=digest(archive),entries=len(hashes),verified="all entries CRC+SHA256",models_included=False)


def generate(output, archive):
    output,archive=Path(output).resolve(),Path(archive).resolve();folder=output/"presentation"
    if folder.exists() or archive.exists():raise FileExistsError("Refusing to overwrite a presentation or archive.")
    data=load_study(output);identity={name:digest(output/name) for name in raw_files(data)};summary=summarize(data)
    summary["input_files_sha256"]=identity
    folder.mkdir(exist_ok=False);write_json(folder/"summary.json",summary)
    draw_figure(summary,folder);write_report(summary,folder)
    load_study(output)
    if any(digest(output/name)!=expected for name,expected in identity.items()):raise ValueError("Prospective inputs changed during reporting.")
    receipt=create_archive(output,folder,archive,data);write_json(folder/"archive_receipt.json",receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True,help="Existing completed prospective study directory.")
    parser.add_argument("--archive",type=Path,required=True,help="Fresh local compact ZIP, never overwritten.")
    args=parser.parse_args()
    try:receipt=generate(args.output,args.archive)
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as error:parser.exit(2,f"Report error: {error}\n")
    print(json.dumps(receipt,ensure_ascii=False),flush=True)


if __name__=="__main__":main()
