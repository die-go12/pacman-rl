"""Analyze one frozen ghost-distance rule; never collect games or train.

python -m experiments.popart_l3_ghost_rule.analyze --bank PATH --output SAME --archive NEW
The output must be the completed feature directory, never the source bank.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import zipfile

from experiments.popart_l3_prospective import report as prospective

digest = prospective.digest
read_json = prospective.read_json
write_json = prospective.write_json
ROOT = Path(__file__).resolve().parents[2]
METRICS = prospective.METRICS
GROUPS = ("triggered", "nontriggered", "hybrid_all")
FEATURE_FILES = ("protocol.json", "features.csv", "features_receipt.json")
RULE = dict(predicate="d_original < d_current < d_alternative", distance="native_pacman_graph_shortest_path",
            normal_status=1, require_all_three_finite=True, distance_cutoff=None, power_pellet_filter=False, ghost_motion_simulated=False)
GATE = dict(overall_triggered_mean_l4_delta_strictly_positive=True, min_positive_seeds=2, min_triggered_cases_per_seed=5,
            seed_mean_l4_delta_strictly_positive=True, pilot_only=True)


def compute_trigger(current, original, alternative):
    return all(value is not None for value in (current, original, alternative)) and original < current < alternative


def distance(value):
    if not value.strip():
        return None
    parsed = float(value)
    if not math.isfinite(parsed) or parsed < 0 or not parsed.is_integer():
        raise ValueError("Distances must be finite nonnegative graph integers or empty when inapplicable.")
    return int(parsed)


def load_inputs(bank, output):
    bank, output = Path(bank), Path(output)
    receipt = read_json(output/"features_receipt.json")
    if receipt.get("passed") is not True or receipt.get("before_outcomes") is not True:
        raise ValueError("A passed feature receipt frozen before outcomes is required.")
    for field, path in (("features_sha256", output/"features.csv"), ("protocol_sha256", output/"protocol.json"),
                        ("selection_sha256", bank/"selection.json"), ("states_sha256", bank/"states.npz")):
        if receipt.get(field) != digest(path):
            raise ValueError("Feature, protocol or bank selection/state fingerprint changed.")
    if "collection_sha256" in receipt and receipt["collection_sha256"] != digest(bank/"collection.json"):
        raise ValueError("The source outcomes collection identity changed after features were frozen.")
    protocol = read_json(output/"protocol.json")
    if protocol.get("before_outcomes") is not True or protocol.get("rule") != RULE or protocol.get("advancement_gate") != GATE:
        raise ValueError("The predeclared geometry rule or strict advancement gate changed.")
    selection = read_json(bank/"selection.json")
    selected = {(case["seed"], case["game"]): case for case in selection["cases"]}
    if len(selected) != len(selection["cases"]):
        raise ValueError("Duplicate source model-game case.")
    features = {}
    with (output/"features.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"seed", "game", "trigger", "d_current", "d_original", "d_alternative"}
        if not required.issubset(reader.fieldnames or ()) or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate feature column.")
        for source in reader:
            key = (int(source["seed"]), int(source["game"]))
            if key not in selected or key in features:
                raise ValueError("Features must cover each frozen model-game exactly once.")
            flag = int(source["trigger"])
            values = {field: distance(source[field]) for field in ("d_current", "d_original", "d_alternative")}
            expected = compute_trigger(values["d_current"], values["d_original"], values["d_alternative"])
            if flag not in (0, 1) or bool(flag) != expected:
                raise ValueError("Trigger does not reconstruct the strict finite-distance inequality.")
            for field in ("original_action", "alternative_action", "state_row"):
                if field in source and int(source[field]) != selected[key][field]:
                    raise ValueError("Feature action/state identity differs from the frozen case.")
            features[key] = dict(trigger=bool(flag), **values)
    if set(features) != set(selected):
        raise ValueError("A selected case is missing from the feature table.")
    if receipt.get("rows",len(features)) != len(features) or protocol.get("source_case_count",len(features)) != len(features):
        raise ValueError("The predeclared feature denominator changed.")
    for document in (protocol, receipt):
        prospective.shared.verify_hash_tables(document)
    # The only outcomes reader is invoked after every feature/receipt check above.
    study = prospective.load_study(bank)
    cases = prospective.summarize(study)["case_summaries"]
    for case in cases:
        case.update(features[(case["seed"], case["game"])])
        case["hybrid"] = dict(case["alternative"] if case["trigger"] else case["original"])
        case["hybrid_delta"] = {metric: case["paired_delta"][metric] if case["trigger"] else 0. for metric in METRICS}
    return dict(cases=cases, study=study, feature_protocol=protocol, features_receipt=receipt)


def advance_gate(cases):
    selected = [case for case in cases if case["trigger"]]
    mean = sum(case["paired_delta"]["l4_rate"] for case in selected)/len(selected) if selected else None
    models = []
    for seed in (0, 1, 2):
        rows = [case for case in selected if case["seed"] == seed]
        delta = sum(case["paired_delta"]["l4_rate"] for case in rows)/len(rows) if rows else None
        models.append(dict(seed=seed, triggered_cases=len(rows), mean_l4_delta=delta,
                           qualifies=len(rows) >= 5 and delta is not None and delta > 0))
    positive = [row["seed"] for row in models if row["qualifies"]]
    return dict(advance_to_confirmation=mean is not None and mean > 0 and len(positive) >= 2,
                pooled_triggered_l4_delta=mean, qualifying_seeds=positive, per_seed=models, rule=GATE,
                significance_test=False, adoption_authorized=False)


def cluster_interval(cases, repetitions=1000, seed=20261126):
    """Conditional percentile band, resampling all model cases of a shared game together."""
    grouped = defaultdict(list)
    for case in sorted(cases, key=lambda row: (row["game"], row["seed"])):
        grouped[case["game"]].append(case["paired_delta"]["l4_rate"])
    clusters = [(sum(values), len(values)) for _, values in sorted(grouped.items())]
    result = dict(clusters=len(clusters), sampling_unit="shared_game_id", repetitions=repetitions, seed=seed,
                  lower=None, upper=None, scope="descriptive_for_these_frozen_models_not_population_or_training_seed_ci")
    if len(clusters) < 2:
        return result
    if repetitions < 2:
        raise ValueError("At least two cluster bootstrap repetitions are required.")
    rng, draws = random.Random(seed), []
    for _ in range(repetitions):
        sampled = [clusters[rng.randrange(len(clusters))] for _ in clusters]
        draws.append(sum(row[0] for row in sampled)/sum(row[1] for row in sampled))
    draws.sort()
    def percentile(fraction):
        index = (len(draws)-1)*fraction
        low = int(index)
        return draws[low] + (draws[min(low+1,len(draws)-1)]-draws[low])*(index-low)
    result.update(lower=percentile(.025), upper=percentile(.975))
    return result


def group_summary(cases):
    result = prospective.aggregate(cases)
    result["l4_cluster_interval"] = cluster_interval(cases)
    return result


def summarize(data):
    cases = data["cases"]
    hybrid = [dict(case, alternative=case["hybrid"], paired_delta=case["hybrid_delta"]) for case in cases]
    def groups(rows, hybrids):
        return dict(triggered=group_summary([row for row in rows if row["trigger"]]),
                    nontriggered=group_summary([row for row in rows if not row["trigger"]]), hybrid_all=group_summary(hybrids))
    gate = advance_gate(cases)
    return dict(groups=groups(cases, hybrid), per_seed={str(seed): groups([row for row in cases if row["seed"] == seed],
                [row for row in hybrid if row["seed"] == seed]) for seed in (0, 1, 2)},
                case_summaries=cases, advance_to_confirmation=gate["advance_to_confirmation"], gate=gate,
                cases=len(cases), triggered_cases=sum(case["trigger"] for case in cases),
                abstentions=sum(not case["trigger"] for case in cases), rule=RULE,
                source="same_frozen_prospective_cases_and32_paired_futures_per_arm_not_new_games",
                case_weighting=True, shared_game_cluster_uncertainty=True, training=False, confirmation_run=False,
                no_population_or_policy_superiority_claim=True, single_intervention_hybrid_not_full_game_policy_test=True)


def write_case_csv(path, cases):
    fields = ["seed", "game", "trigger", "d_current", "d_original", "d_alternative"]
    fields += [prefix+metric for metric in METRICS for prefix in ("original_", "alternative_", "delta_", "hybrid_", "hybrid_delta_")]
    fields += [f"{arm}_stop_{stop}" for arm in ("original", "alternative", "hybrid") for stop in prospective.STOPS]
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for case in cases:
            row = {key: case[key] for key in fields[:6]}
            for metric in METRICS:
                row.update({prefix+metric: case[source][metric] for prefix,source in
                            (("original_","original"),("alternative_","alternative"),("delta_","paired_delta"),
                             ("hybrid_","hybrid"),("hybrid_delta_","hybrid_delta"))})
            row.update({f"{arm}_stop_{stop}": case[arm]["stops"][stop] for arm in ("original","alternative","hybrid") for stop in prospective.STOPS})
            writer.writerow(row)


def draw_figure(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(13.7, 8), layout="constrained")
    groups = [summary["groups"][name] for name in GROUPS]
    labels = [f"Activa\nn={groups[0]['cases']}", f"No activa\nn={groups[1]['cases']}", f"Híbrido ALL\nn={groups[2]['cases']}"]
    for ax,metric,title,scale in zip(axes[0],METRICS,("L4 antes de perder esta vida (%)","Pasos observados hasta el stop","Retorno descontado restringido"),(100.,1.,1.)):
        for arm,shift,color,label in (("original",-.1,"#697fa5","Original"),("alternative",.1,"#008675","Alternativa / híbrido según grupo")):
            values=[scale*row[arm][metric] if row[arm][metric] is not None else math.nan for row in groups]
            ax.scatter([index+shift for index in range(3)],values,color=color,label=label,s=55)
        ax.set(title=title,xticks=range(3),xticklabels=labels);ax.grid(axis="y",alpha=.18)
        if metric=="l4_rate":ax.set_ylim(0,105)
        if not summary["cases"]:ax.text(.5,.5,"Sin casos estimables",transform=ax.transAxes,ha="center")
    axes[0,0].legend(fontsize=8)
    for index,row in enumerate(groups):
        interval=row["l4_cluster_interval"]
        if interval["lower"] is not None:
            axes[1,0].plot([index,index],[100*interval["lower"],100*interval["upper"]],color="#8793a3",linewidth=3)
        if row["paired_delta"]["l4_rate"] is not None:
            axes[1,0].scatter(index,100*row["paired_delta"]["l4_rate"],color="#008675",zorder=3)
    axes[1,0].axhline(0,color="#8793a3",linewidth=.8)
    axes[1,0].set(title="Δ L4 absoluto: banda por ID de partida",xticks=range(3),xticklabels=labels,ylabel="Puntos porcentuales (descriptivo)")
    for row in summary["gate"]["per_seed"]:
        if row["mean_l4_delta"] is not None:
            axes[1,1].scatter(row["seed"],100*row["mean_l4_delta"],color="#008675" if row["qualifies"] else "#bc7042",s=60)
    axes[1,1].axhline(0,color="#8793a3",linewidth=.8)
    axes[1,1].set(title="Activa: contraste por semilla",xticks=(0,1,2),
                  xticklabels=[f"S{row['seed']}\nn={row['triggered_cases']}" for row in summary["gate"]["per_seed"]],ylabel="Δ L4 (pp); verde: n≥5 y Δ>0")
    bottom=[0,0,0]
    for sign,label,color in (("win","Más L4","#008675"),("tie","Igual L4","#8793a3"),("loss","Menos L4","#bc7042")):
        values=[row["signs"]["l4_rate"][sign] for row in groups]
        axes[1,2].bar(range(3),values,bottom=bottom,color=color,label=label);bottom=[a+b for a,b in zip(bottom,values)]
    axes[1,2].set(title="Signo del contraste por caso",xticks=range(3),xticklabels=labels,ylabel="Casos, no réplicas independientes")
    axes[1,2].legend(fontsize=8);axes[1,2].yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    fig.suptitle("Regla estática predeclarada: d(original) < d(actual) < d(alternativa)\n"
                 f"Paso piloto a confirmación: {'SÍ' if summary['advance_to_confirmation'] else 'NO'} · no implica incorporación, significancia ni superioridad poblacional",fontsize=12)
    fig.savefig(path,dpi=150);plt.close(fig)


def number(value, scale=1):
    return "NA" if value is None else f"{scale*value:+.3f}"


def write_report(summary, path):
    gate=summary["gate"]
    lines=["# PPO: regla estática de alejamiento de fantasmas", "",
        f"**La regla {'cumple' if summary['advance_to_confirmation'] else 'no cumple'} el umbral piloto para abrir confirmación.** "
        "Esto no es una prueba de significancia ni autorización de incorporación. Esta etapa no ejecuta partidas nuevas.", "",
        "## Regla y reconstrucción", "",
        "Se usan los mismos estados prospectivos y 32 futuros por brazo, unidos exactamente por (semilla, partida, réplica). "
        "Las distancias por pasillos usan el grafo legal nativo, incluido túnel, sin paredes/puertas, al fantasma NORMAL alcanzable más cercano; "
        "se excluyen los de casa o asustados. Sólo activa d(original)<d(actual)<d(alternativa). Sin fantasma alcanzable hay abstención. "
        "No hay cutoff, filtro de píldora, margen adicional ni simulación de movimiento del fantasma. Es geometría estática, no riesgo letal demostrado.", "",
        "Los 32 futuros ya estaban emparejados; no se entrena, cambia PPO, ajusta la regla ni se escoge otra alternativa por resultados. "
        "En los grupos activa/no activa se contrasta la alternativa con el original. El híbrido ALL usa alternativa sólo al activar y original en abstención: "
        "su diferencia es exactamente cero en casos no activados, conservados en el denominador total.", "",
        "Los outcomes ya existían: la etapa de features se congeló antes de abrirlos en esta extracción, pero este reanálisis exploratorio "
        "no es una confirmación ciega en un banco nuevo.", "",
        "El híbrido es una intervención en el estado capturado por caso; no equivale a jugar partidas completas con múltiples intervenciones.", "",
        "| Grupo | Casos | Δ L4 (pp) | Δ pasos | Δ retorno | Casos L4 + / = / − |", "|---|---:|---:|---:|---:|---:|"]
    for label,key in (("Activa","triggered"),("No activa","nontriggered"),("Híbrido ALL","hybrid_all")):
        row=summary["groups"][key];sign=row["signs"]["l4_rate"]
        lines.append(f"| {label} | {row['cases']} | {number(row['paired_delta']['l4_rate'],100)} | {number(row['paired_delta']['steps'])} | "
                     f"{number(row['paired_delta']['discounted_return'])} | {sign['win']} / {sign['tie']} / {sign['loss']} |")
    lines += ["", "### Medias originales frente a alternativa / híbrido", "",
        "| Grupo | L4 original / efectiva (%) | Pasos original / efectiva | Retorno original / efectiva |",
        "|---|---:|---:|---:|"]
    for key in GROUPS:
        a,b=summary["groups"][key]["original"],summary["groups"][key]["alternative"]
        lines.append(f"| {key} | {number(a['l4_rate'],100)} / {number(b['l4_rate'],100)} | "
                     f"{number(a['steps'])} / {number(b['steps'])} | {number(a['discounted_return'])} / {number(b['discounted_return'])} |")
    lines += ["", "### Desglose por semilla", "",
        "| Semilla | Grupo | Casos | L4 original / efectiva (%) | Δ L4 (pp) | Δ pasos | Δ retorno |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for seed,groups in summary["per_seed"].items():
        for key in GROUPS:
            row=groups[key];a,b,d=row["original"],row["alternative"],row["paired_delta"]
            lines.append(f"| S{seed} | {key} | {row['cases']} | {number(a['l4_rate'],100)} / {number(b['l4_rate'],100)} | "
                         f"{number(d['l4_rate'],100)} | {number(d['steps'])} | {number(d['discounted_return'])} |")
    lines += ["", "## Puerta de confirmación predeclarada", "",
        "Se exige Δ L4 medio agrupado en los casos activados ESTRICTAMENTE positivo y al menos dos semillas de entrenamiento, "
        "cada una con al menos cinco casos activados y Δ L4 medio ESTRICTAMENTE positivo. Empates y ausencia de casos no cumplen. "
        "El criterio usa medias puntuales; la banda de incertidumbre no cambia ni añade condiciones al umbral.", "",
        "| Semilla | Casos activados | Δ L4 (pp) | Cumple n≥5 y Δ>0 |", "|---|---:|---:|---|"]
    for row in gate["per_seed"]:
        lines.append(f"| S{row['seed']} | {row['triggered_cases']} | {number(row['mean_l4_delta'],100)} | {'Sí' if row['qualifies'] else 'No'} |")
    lines += ["", f"Δ L4 agrupado activo: {number(gate['pooled_triggered_l4_delta'],100)} pp. Semillas que cumplen: {gate['qualifying_seeds']}.", "",
        "## Incertidumbre y censura", "",
        "La banda percentil 2,5–97,5% usa 1000 remuestreos de IDs de partida compartidos: todas las observaciones de modelos del mismo ID viajan juntas. "
        "No remuestrea trayectorias como si fueran entrenamientos. Describe estos modelos y casos; no es un intervalo de efecto poblacional ni de variación entre nuevos entrenamientos. "
        "No propaga por separado el error Monte Carlo de los 32 futuros. Con menos de dos IDs la banda no es estimable.", "",
        "| Grupo | IDs compartidos | Banda Δ L4 (pp), descriptiva |", "|---|---:|---:|"]
    for key in GROUPS:
        interval=summary["groups"][key]["l4_cluster_interval"]
        lines.append(f"| {key} | {interval['clusters']} | {number(interval['lower'],100)} a {number(interval['upper'],100)} |")
    lines += ["", "Cada caso pesa igual. Son 64 claves iniciales compartidas, no 192 reinicios independientes ni 32 semillas nuevas por caso. "
        "Primario: L4 antes de perder esta vida. Los pasos incluyen el movimiento forzado y la transición final; horizonte 1000 es censura derecha. "
        "El retorno restringido usa gamma 0,99 y escala 0,1, sin extrapolar más allá de muerte/corte/terminal/horizonte. "
        "Sobrevivir más sin más L4 no basta para incorporar la regla ni demuestra un desenlace futuro.", "",
        "| Grupo | Brazo | Muerte | Corte | Terminal | Horizonte |", "|---|---|---:|---:|---:|---:|"]
    for key in GROUPS:
        for arm in prospective.ARMS:
            stops=summary["groups"][key][arm]["stops"]
            label="hybrid" if key=="hybrid_all" and arm=="alternative" else arm
            lines.append(f"| {key} | {label} | {stops['death']} | {stops['cut']} | {stops['terminal']} | {stops['horizon']} |")
    lines += ["", "`summary.json` y `case_summary.csv` conservan medias originales/alternativas/híbridas, diferencias, signos y stops "
        "por caso y semilla; los datos sin resultados estimables quedan NA, nunca cero imputado. La confirmación condicional, si corresponde, "
        "la ejecuta el orquestador en un banco nuevo; aquí no se despliega ninguna política ni se fabrica vídeo.", "",
        "El ZIP conserva banco, snapshots, resultados brutos, protocolos, atestaciones, features, programa y fuentes/referencias auditables. "
        "Los pesos se mantienen locales y no se incluyen. Cada payload se verifica mediante SHA256 y CRC."]
    with path.open("x",encoding="utf-8") as stream:stream.write("\n".join(lines)+"\n")


def identities(bank, output, data):
    return {**{"bank/"+name:digest(bank/name) for name in prospective.raw_files(data["study"])},
            **{name:digest(output/name) for name in FEATURE_FILES}}


def create_archive(bank, output, archive, data, artifacts):
    paths={"bank/"+name:bank/name for name in prospective.raw_files(data["study"])}
    paths.update({name:output/name for name in FEATURE_FILES+tuple(artifacts)})
    sources={Path(__file__),Path(prospective.__file__),Path(prospective.shared.__file__)}
    sources.update(path for path in Path(__file__).parent.iterdir() if path.is_file() and path.suffix in (".py",".md"))
    for document in (data["feature_protocol"],data["features_receipt"],data["study"]["protocol"],data["study"]["selection"],data["study"]["collection"]):
        for name in document.get("source_sha256",{}):
            path=Path(name);path=path if path.is_absolute() else ROOT/path
            if path.suffix in (".py",".md") and path.is_relative_to(ROOT):sources.add(path)
    paths.update({"sources/"+path.relative_to(ROOT).as_posix():path for path in sources})
    hashes={name:digest(path) for name,path in paths.items()};archive.parent.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive,"x",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as zipped:
        for name,path in sorted(paths.items()):zipped.write(path,name)
        zipped.writestr("ARCHIVE_MANIFEST.json",json.dumps(dict(files_sha256=hashes,models_included=False),indent=2))
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:raise ValueError("ZIP CRC verification failed.")
        for name,expected in hashes.items():
            value=hashlib.sha256()
            with zipped.open(name) as stream:
                for chunk in iter(lambda:stream.read(1024*1024),b""):value.update(chunk)
            if value.hexdigest()!=expected:raise ValueError("ZIP payload SHA256 verification failed.")
    return dict(archive=str(archive),sha256=digest(archive),entries=len(hashes),verified="all entries CRC+SHA256",models_included=False)


def generate(bank, output, archive):
    bank,output,archive=(Path(path).resolve() for path in (bank,output,archive))
    if output==bank or output.is_relative_to(bank) or archive.is_relative_to(bank):raise ValueError("Do not write inside the immutable source bank.")
    artifacts=("summary.json","report.md","ghost_rule.png","case_summary.csv")
    if archive.exists() or any((output/name).exists() for name in artifacts+("analysis_receipt.json",)):
        raise FileExistsError("Refusing to overwrite analysis evidence or archive.")
    data=load_inputs(bank,output);before=identities(bank,output,data);summary=summarize(data);summary["input_files_sha256"]=before
    write_json(output/"summary.json",summary);write_case_csv(output/"case_summary.csv",data["cases"])
    draw_figure(summary,output/"ghost_rule.png");write_report(summary,output/"report.md")
    after=load_inputs(bank,output)
    if identities(bank,output,after)!=before:raise ValueError("Frozen analysis inputs changed during reporting.")
    receipt=create_archive(bank,output,archive,data,artifacts);receipt["advance_to_confirmation"]=summary["advance_to_confirmation"]
    write_json(output/"analysis_receipt.json",receipt)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank",type=Path,required=True,help="Immutable prospective study with existing paired outcomes.")
    parser.add_argument("--output",type=Path,required=True,help="Existing completed feature directory; no analysis files overwritten.")
    parser.add_argument("--archive",type=Path,required=True,help="New local data ZIP; models are excluded.")
    args=parser.parse_args()
    try:receipt=generate(args.bank,args.output,args.archive)
    except (OSError,ValueError,KeyError,TypeError,zipfile.BadZipFile) as error:parser.exit(2,f"Analysis error: {error}\n")
    print(json.dumps(receipt),flush=True)


if __name__=="__main__":main()
