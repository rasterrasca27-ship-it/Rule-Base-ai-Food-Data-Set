import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report


DATASET_FILENAME = "food_dataset_sample.csv"
DATASET_COLUMNS = ["calories", "protein", "fat", "carbs", "sugar", "fiber", "sodium"]


# 1. GENERATE & LOAD STANDARDISED FOOD DATASET (150 RECORDS PER 100g SERVING)
def load_food_dataset(seed: int = 42) -> pd.DataFrame:
    """
    Loads the saved standardised Food Dataset (per 100g serving).
    Generates and saves the dataset only when the CSV does not already exist.
    """
    csv_path = Path(__file__).resolve().parent / DATASET_FILENAME
    if csv_path.exists():
        clean_df = pd.read_csv(csv_path)
        missing_columns = set(DATASET_COLUMNS + ["Health_Tier"]) - set(clean_df.columns)
        if missing_columns:
            raise ValueError(
                f"CSV '{csv_path}' is missing required columns: {sorted(missing_columns)}"
            )
        if clean_df.empty:
            raise ValueError(f"CSV '{csv_path}' contains no records")
        if clean_df.isna().any().any():
            raise ValueError(f"CSV '{csv_path}' contains missing values")
        for column in DATASET_COLUMNS:
            clean_df[column] = pd.to_numeric(clean_df[column], errors="raise")
        return clean_df

    rng = np.random.default_rng(seed)

    # Profile A: Nutrient-dense whole foods (e.g., vegetables, lean proteins, legumes, nuts/fish)
    healthy_n = 45
    healthy_df = pd.DataFrame({
        "calories": rng.uniform(55, 240, healthy_n),
        "protein": rng.uniform(8.0, 26.0, healthy_n),
        "fat": rng.uniform(1.0, 14.5, healthy_n),       # Includes whole foods with healthy fats
        "carbs": rng.uniform(2.0, 28.0, healthy_n),
        "sugar": rng.uniform(0.2, 6.5, healthy_n),
        "fiber": rng.uniform(3.0, 11.0, healthy_n),
        "sodium": rng.uniform(15, 280, healthy_n),
    })

    # Profile B: Balanced / borderline everyday foods (e.g., wholegrain bread, dairy, mixed meals)
    moderate_n = 65
    moderate_df = pd.DataFrame({
        "calories": rng.uniform(140, 340, moderate_n),
        "protein": rng.uniform(4.0, 14.0, moderate_n),
        "fat": rng.uniform(4.0, 18.0, moderate_n),
        "carbs": rng.uniform(15.0, 52.0, moderate_n),
        "sugar": rng.uniform(4.0, 14.5, moderate_n),
        "fiber": rng.uniform(1.0, 4.5, moderate_n),
        "sodium": rng.uniform(180, 580, moderate_n),
    })

    # Profile C: Energy-dense / ultra-processed foods (e.g., pastries, fast food, high-sodium snacks)
    unhealthy_n = 40
    unhealthy_df = pd.DataFrame({
        "calories": rng.uniform(320, 560, unhealthy_n),
        "protein": rng.uniform(1.5, 9.0, unhealthy_n),
        "fat": rng.uniform(16.0, 38.0, unhealthy_n),
        "carbs": rng.uniform(35.0, 75.0, unhealthy_n),
        "sugar": rng.uniform(14.0, 48.0, unhealthy_n),
        "fiber": rng.uniform(0.0, 2.2, unhealthy_n),
        "sodium": rng.uniform(450, 1450, unhealthy_n),
    })

    clean_df = pd.concat([healthy_df, moderate_df, unhealthy_df], ignore_index=True).round(2)

    # Derive Ground-Truth Dietary Tier using Drewnowski-inspired composite nutrient density index
    nutrient_index = (
        (clean_df["protein"] * 2.0)
        + (clean_df["fiber"] * 3.0)
        - (clean_df["sugar"] * 1.5)
        - (clean_df["fat"] * 0.8)
        - (clean_df["sodium"] * 0.01)
    )

    clean_df["Health_Tier"] = pd.cut(
        nutrient_index,
        bins=[-np.inf, -5.0, 15.0, np.inf],
        labels=["Unhealthy", "Moderate", "Healthy"],
    ).astype(str)

    # Save sample dataset CSV for GitHub repository submission
    clean_df.to_csv(csv_path, index=False)
    return clean_df


# 2. ALGORITHM 1: DETERMINISTIC CRISP FORWARD-CHAINING ENGINE (CFCE)
class CrispForwardChainingEngine:
    """
    Deterministic Rule-Based System using priority-ordered IF-THEN production rules
    with specificity-first conflict resolution (matching Section 3.2 of the paper).
    """

    def __init__(self):
        self.rules = [
            ("R1_HighSugarRisk", lambda r: r["sugar"] > 15.0, "Unhealthy"),
            ("R2_HighSodiumRisk", lambda r: r["sodium"] > 600.0, "Unhealthy"),
            ("R3_HighFatEnergy", lambda r: r["fat"] > 20.0 and r["calories"] > 350.0, "Unhealthy"),
            (
                "R4_NutrientDense",
                lambda r: r["sugar"] <= 5.0 and r["fat"] <= 10.0 and (r["protein"] >= 8.0 or r["fiber"] >= 3.0),
                "Healthy",
            ),
            (
                "R5_LowCalorieClean",
                lambda r: r["calories"] <= 120.0 and r["sugar"] <= 8.0 and r["fat"] <= 3.0,
                "Healthy",
            ),
            ("R6_DefaultFallback", lambda r: True, "Moderate"),
        ]

    def infer_single(self, row: pd.Series) -> str:
        for _, condition, conclusion in self.rules:
            if condition(row):
                return conclusion
        return "Moderate"

    def predict(self, df: pd.DataFrame) -> list:
        return [self.infer_single(row) for _, row in df.iterrows()]


# 3. ALGORITHM 2: MAMDANI FUZZY INFERENCE SYSTEM (MFIS)
class MamdaniFuzzyInferenceSystem:
    """
    Fuzzy Rule-Based System implementing fuzzification via triangular/trapezoidal
    membership functions, min/max rule evaluation, aggregation, and 201-point
    centroid defuzzification (matching Section 3.3 of the paper).
    """

    @staticmethod
    def trapmf(x: float, a: float, b: float, c: float, d: float) -> float:
        if x <= a or x >= d:
            return 0.0
        if b <= x <= c:
            return 1.0
        if a < x < b:
            return (x - a) / (b - a)
        return (d - x) / (d - c)

    @staticmethod
    def trimf(x: float, a: float, b: float, c: float) -> float:
        if x <= a or x >= c:
            return 0.0
        if x == b:
            return 1.0
        if a < x < b:
            return (x - a) / (b - a)
        return (c - x) / (c - b)

    def fuzzify(self, row: pd.Series) -> dict:
        return {
            "sugar_low": self.trapmf(row["sugar"], -1, 0, 4, 10),
            "sugar_med": self.trimf(row["sugar"], 5, 12, 20),
            "sugar_high": self.trapmf(row["sugar"], 14, 22, 100, 101),
            "fat_low": self.trapmf(row["fat"], -1, 0, 4, 12),
            "fat_med": self.trimf(row["fat"], 6, 15, 25),
            "fat_high": self.trapmf(row["fat"], 18, 28, 100, 101),
            "protein_low": self.trapmf(row["protein"], -1, 0, 3, 8),
            "protein_high": self.trapmf(row["protein"], 6, 14, 100, 101),
            "fiber_low": self.trapmf(row["fiber"], -1, 0, 1.5, 3.5),
            "fiber_high": self.trapmf(row["fiber"], 2.5, 5.0, 100, 101),
            "sodium_high": self.trapmf(row["sodium"], 400, 800, 5000, 5001),
        }

    def infer_single(self, row: pd.Series) -> str:
        m = self.fuzzify(row)

        # 9 Fuzzy IF-THEN Rules (min = AND, max = OR)
        r_unhealthy_1 = max(m["sugar_high"], m["sodium_high"])
        r_unhealthy_2 = min(m["fat_high"], m["sugar_med"])
        r_unhealthy_3 = min(m["fat_high"], m["protein_low"])

        r_healthy_1 = min(m["sugar_low"], m["fat_low"], max(m["protein_high"], m["fiber_high"]))
        r_healthy_2 = min(m["sugar_low"], m["fiber_high"])
        r_healthy_3 = min(m["sugar_low"], m["fat_low"])

        r_moderate_1 = min(m["fat_med"], m["protein_high"])  # Compensatory whole-food rule
        r_moderate_2 = min(m["sugar_med"], m["sugar_low"])
        r_moderate_3 = max(m["fat_med"], m["protein_low"])

        # Aggregation strengths
        strength_unhealthy = max(r_unhealthy_1, r_unhealthy_2, r_unhealthy_3)
        strength_moderate = max(r_moderate_1, r_moderate_2, r_moderate_3, 0.15)
        strength_healthy = max(r_healthy_1, r_healthy_2, r_healthy_3)

        # 201-point Centroid Defuzzification over Nutritional_Score [0, 100]
        universe = np.linspace(0, 100, 201)
        agg_curve = np.zeros_like(universe)

        for idx, z in enumerate(universe):
            mu_unh = min(strength_unhealthy, self.trapmf(z, 0, 0, 25, 45))
            mu_mod = min(strength_moderate, self.trimf(z, 30, 50, 70))
            mu_hea = min(strength_healthy, self.trapmf(z, 55, 75, 100, 100))
            agg_curve[idx] = max(mu_unh, mu_mod, mu_hea)

        crisp_score = np.sum(universe * agg_curve) / np.sum(agg_curve)

        if crisp_score < 42.0:
            return "Unhealthy"
        elif crisp_score < 62.0:
            return "Moderate"
        else:
            return "Healthy"

    def predict(self, df: pd.DataFrame) -> list:
        return [self.infer_single(row) for _, row in df.iterrows()]


# 4. EXPERIMENTAL BENCHMARKING & METRICS OUTPUT
def run_experiment():
    df = load_food_dataset()
    print(f"Loaded 'food_dataset_sample.csv': {len(df)} records")
    print("\nOverall Class Distribution:")
    print(df["Health_Tier"].value_counts(), "\n")

    # 30% calibration / 70% unseen evaluation split (105 records)
    _, eval_df = train_test_split(df, test_size=0.70, random_state=42, stratify=df["Health_Tier"])
    y_true = eval_df["Health_Tier"].tolist()
    print(f"Unseen Evaluation Subset (70%): {len(eval_df)} records\n")

    models = {
        "Algorithm 1: Crisp Forward-Chaining (CFCE)": CrispForwardChainingEngine(),
        "Algorithm 2: Mamdani Fuzzy System (MFIS)": MamdaniFuzzyInferenceSystem(),
    }

    labels = ["Healthy", "Moderate", "Unhealthy"]

    for name, model in models.items():
        start_time = time.perf_counter()
        y_pred = model.predict(eval_df)
        elapsed_ms = (time.perf_counter() - start_time) * 1000.0
        ms_per_1000 = (elapsed_ms / len(eval_df)) * 1000.0

        acc = accuracy_score(y_true, y_pred) * 100
        prec, rec, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="macro", zero_division=0
        )

        print("=" * 68)
        print(name)
        print("=" * 68)
        print(f"Overall Accuracy       : {acc:.2f}%")
        print(f"Macro Precision        : {prec * 100:.2f}%")
        print(f"Macro Recall           : {rec * 100:.2f}%")
        print(f"Macro F1-Score         : {f1 * 100:.2f}%")
        print(f"Time per 1,000 rows    : {ms_per_1000:.2f} ms")
        print("\nPer-Class Classification Report:")
        print(classification_report(y_true, y_pred, labels=labels, zero_division=0))


if __name__ == "__main__":
    run_experiment()