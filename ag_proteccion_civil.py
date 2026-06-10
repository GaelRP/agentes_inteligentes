"""
Algoritmo Genético para priorización de municipios en protección civil
Región occidente de México — Jalisco, Michoacán, Nayarit y Colima
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# rutas de los archivos del proyecto
BASE_DIR    = Path(__file__).parent
CSV_PATH    = BASE_DIR / "municipios_occidente_riesgo_CENAPRED.csv"
RESULTS_DIR = BASE_DIR / "resultados"
RESULTS_DIR.mkdir(exist_ok=True)

# parámetros principales del AG
POP_SIZE     = 100       # individuos por generación
N_GEN        = 200       # número de generaciones
PC           = 0.85      # probabilidad de cruzamiento
TOURNAMENT_K = 3         # tamaño del torneo de selección
BUDGET       = 10_000_000  # presupuesto en pesos MXN
N_RUNS       = 5         # corridas por configuración

# pesos de cada variable en la función de fitness
W_SISMICA    = 0.30
W_INUNDACION = 0.30
W_VULNERAB   = 0.25
W_ARM        = 0.15

# conversión de categorías del CSV a valores numéricos
SISMICA_MAP = {"B": 1, "C": 2, "D": 3}
INUNDACION_MAP = {
    "Muy bajo": 1, "Bajo": 2, "Medio": 3, "Alto": 4, "Muy alto": 5
}
VULNERAB_MAP = {
    "Muy bajo": 1, "Bajo": 2, "Medio": 3, "Alto": 4, "Muy alto": 5
}


def load_data() -> pd.DataFrame:
    # leemos el CSV y convertimos cada variable a su escala numérica
    df = pd.read_csv(CSV_PATH)

    df["S"]   = df["zona_sismica_CFE"].map(SISMICA_MAP)
    df["F"]   = df["grado_peligro_inundacion_CENAPRED"].map(INUNDACION_MAP)
    df["V"]   = df["grado_vulnerabilidad_social_CENAPRED"].map(VULNERAB_MAP)
    # si el municipio NO tiene ARM vale 1 (más prioritario), si sí tiene ARM vale 0
    df["ARM"] = df["tiene_ARM"].apply(lambda x: 0 if str(x).strip() == "Sí" else 1)

    # puntuación de riesgo compuesta que usamos en el fitness
    df["score"] = (
        W_SISMICA    * df["S"] +
        W_INUNDACION * df["F"] +
        W_VULNERAB   * df["V"] +
        W_ARM        * df["ARM"]
    )

    # normalizamos el riesgo a [0, 1] para calcular el costo diferenciado
    s_min, s_max = df["score"].min(), df["score"].max()
    df["riesgo_norm"] = (df["score"] - s_min) / (s_max - s_min)

    # municipios con mayor riesgo tienen un costo de intervención más alto
    costo_base = BUDGET / len(df)
    df["costo"] = costo_base * (1.0 + 0.5 * df["riesgo_norm"])

    return df


def evaluate(population: np.ndarray, scores: np.ndarray, costs: np.ndarray) -> np.ndarray:
    # evaluamos toda la población de golpe con multiplicación matricial
    total_scores = population @ scores
    total_costs  = population @ costs
    # penalización dura: si se pasa del presupuesto el fitness es 0
    feasible = total_costs <= BUDGET
    return np.where(feasible, total_scores, 0.0)


def tournament_selection(
    population: np.ndarray,
    fit_vals: np.ndarray,
    k: int,
    rng: np.random.Generator,
) -> np.ndarray:
    # se eligen k individuos al azar y el que tenga mejor fitness gana
    n = len(population)
    selected = np.empty_like(population)
    for i in range(n):
        contestants = rng.choice(n, size=k, replace=False)
        winner = contestants[np.argmax(fit_vals[contestants])]
        selected[i] = population[winner]
    return selected


def one_point_crossover(
    parents: np.ndarray,
    pc: float,
    rng: np.random.Generator,
) -> np.ndarray:
    # se elige un punto de corte aleatorio y se intercambian los segmentos entre padres
    n, length = parents.shape
    offspring = parents.copy()
    for i in range(0, n - 1, 2):
        if rng.random() < pc:
            point = rng.integers(1, length)
            offspring[i, point:]     = parents[i + 1, point:]
            offspring[i + 1, point:] = parents[i, point:]
    return offspring


def bit_flip_mutation(
    offspring: np.ndarray,
    pm: float,
    rng: np.random.Generator,
) -> np.ndarray:
    # cada bit se invierte de forma independiente con probabilidad pm
    mask = rng.random(offspring.shape) < pm
    return np.where(mask, 1 - offspring, offspring)


def run_ga(
    scores: np.ndarray,
    costs: np.ndarray,
    pm: float,
    seed: int,
) -> dict:
    rng = np.random.default_rng(seed)
    n   = len(scores)

    # población inicial aleatoria
    population = rng.integers(0, 2, size=(POP_SIZE, n))

    history_max  = []
    history_mean = []

    for _ in range(N_GEN):
        fit_vals = evaluate(population, scores, costs)
        history_max.append(float(fit_vals.max()))
        history_mean.append(float(fit_vals.mean()))

        # selección → cruzamiento → mutación
        parents   = tournament_selection(population, fit_vals, TOURNAMENT_K, rng)
        offspring = one_point_crossover(parents, PC, rng)
        offspring = bit_flip_mutation(offspring, pm, rng)
        population = offspring

    # evaluación de la generación final para obtener la mejor solución
    fit_vals   = evaluate(population, scores, costs)
    best_idx   = int(np.argmax(fit_vals))
    best_chrom = population[best_idx]

    return {
        "seed":                     seed,
        "fitness_max":              float(fit_vals.max()),
        "fitness_mean_final":       float(fit_vals.mean()),
        "municipios_seleccionados": int(best_chrom.sum()),
        "presupuesto_utilizado":    float((best_chrom * costs).sum()),
        "history_max":              history_max,
        "history_mean":             history_mean,
    }


def plot_convergence(runs: list[dict], pm_label: str, out_path: Path) -> None:
    # promediamos las curvas de las 5 corridas y graficamos la banda de desviación estándar
    histories  = np.array([r["history_mean"] for r in runs])
    mean_curve = histories.mean(axis=0)
    std_curve  = histories.std(axis=0)
    gens = np.arange(1, N_GEN + 1)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(gens, mean_curve, color="#1f77b4", linewidth=2, label="Fitness promedio")
    ax.fill_between(
        gens,
        mean_curve - std_curve,
        mean_curve + std_curve,
        alpha=0.25,
        color="#1f77b4",
        label="± 1 desv. estándar",
    )
    ax.set_title(
        f"Convergencia del AG — pm = {pm_label}  ({N_RUNS} corridas independientes)",
        fontsize=13,
    )
    ax.set_xlabel("Generación")
    ax.set_ylabel("Fitness promedio de la población")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Gráfica guardada: {out_path}")


def print_table(all_results: dict) -> None:
    sep = "=" * 60
    print(f"\n{sep}")
    print("TABLA COMPARATIVA DE CONFIGURACIONES")
    print(sep)
    header = f"{'Config':<12} {'Mejor':>8} {'Prom+-s':>18} {'Munic.':>8} {'Presup. (MXN)':>18}"
    print(header)
    print("-" * 60)
    for config, runs in all_results.items():
        bests = [r["fitness_max"] for r in runs]
        munis = [r["municipios_seleccionados"] for r in runs]
        press = [r["presupuesto_utilizado"] for r in runs]
        row = (
            f"{config:<12} "
            f"{max(bests):>8.4f} "
            f"{np.mean(bests):>8.4f}+-{np.std(bests):<8.4f} "
            f"{np.mean(munis):>8.1f} "
            f"${np.mean(press):>14,.0f}"
        )
        print(row)
    print(sep)


def main() -> None:
    df     = load_data()
    scores = df["score"].to_numpy()
    costs  = df["costo"].to_numpy()

    print(f"Municipios cargados : {len(df)}")
    print(f"Presupuesto total   : ${BUDGET:,} MXN")
    print(f"Costo base/municipio: ${BUDGET/len(df):,.0f} MXN")
    print(f"Rango de costos     : ${costs.min():,.0f} - ${costs.max():,.0f} MXN")

    # semillas fijas para poder reproducir exactamente los mismos resultados
    seeds_001 = [42,  137, 255, 512, 999]
    seeds_005 = [17,   88, 314, 701, 1001]

    configs = [
        (0.01, "0.01", "convergencia_pm001.png", seeds_001),
        (0.05, "0.05", "convergencia_pm005.png", seeds_005),
    ]

    all_results: dict[str, list[dict]] = {}

    for pm, label, img_name, seeds in configs:
        print(f"\nConfiguracion pm = {label}  ({N_RUNS} corridas x {N_GEN} generaciones)")
        print("-" * 50)
        runs = []
        for i, seed in enumerate(seeds):
            result = run_ga(scores, costs, pm, seed)
            runs.append(result)
            print(
                f"  Corrida {i+1} | seed={seed:<5} | "
                f"fitness_max={result['fitness_max']:.4f} | "
                f"municipios={result['municipios_seleccionados']:>3} | "
                f"presupuesto=${result['presupuesto_utilizado']:>13,.0f}"
            )
        plot_convergence(runs, label, RESULTS_DIR / img_name)
        all_results[f"pm_{label.replace('.', '')}"] = runs

    # guardamos las métricas en JSON sin los historiales completos para no hacer el archivo enorme
    summary = {
        config: [
            {k: v for k, v in r.items() if k not in ("history_max", "history_mean")}
            for r in runs
        ]
        for config, runs in all_results.items()
    }
    json_path = RESULTS_DIR / "resultados.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"\n  Metricas guardadas: {json_path}")

    print_table(all_results)
    print(f"\nResultados en: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
