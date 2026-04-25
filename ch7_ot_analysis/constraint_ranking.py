import pandas as pd
import random
from itertools import permutations, combinations

# --- Load your data ---
df = pd.read_csv("data-csv.csv", encoding="ISO-8859-1")

# --- Convert yes/no to binary ---
binary_map = {"yes": 1, "no": 0}
for col in ["accent_shift", "syncope_nom", "syncope_gen", "root_vowel_alt"]:
    df[col] = df[col].map(binary_map)

# --- Add constraint violations ---
df["viol_UniformAccent"] = df["accent_shift"]
df["viol_AntifaithAccent"] = df["accent_shift"].apply(lambda x: 0 if x == 1 else 1)
df["viol_AlignLeft_NOM"] = df["nom_accent_pos"].apply(lambda x: 0 if x == "first" else 1)
df["viol_AlignLeft_GEN"] = df["gen_accent_pos"].apply(lambda x: 0 if x == "first" else 1)
df["viol_SyncopeNom"] = df.apply(lambda r: 1 if r["syncope_nom"] == 1 and r["nom_accent_pos"] == "first" else 0, axis=1)
df["viol_SyncopeGen"] = df.apply(lambda r: 1 if r["syncope_gen"] == 1 and r["gen_accent_pos"] == "first" else 0, axis=1)
df["viol_IdentRootVowel"] = df["root_vowel_alt"]

# --- All available constraints ---
all_constraints = [
    "viol_UniformAccent",
    "viol_AntifaithAccent",
    "viol_AlignLeft_NOM",
    "viol_AlignLeft_GEN",
    "viol_SyncopeNom",
    "viol_SyncopeGen",
    "viol_IdentRootVowel"
]

# --- Ranking score function ---
def score_ranking(df, ranking):
    score = 0
    for i, row in df.iterrows():
        this_viol = [row[c] for c in ranking]
        is_optimal = True
        for j, other in df.iterrows():
            if i == j:
                continue
            other_viol = [other[c] for c in ranking]
            if other_viol < this_viol:
                is_optimal = False
                break
        if is_optimal:
            score += 1
    return score

# --- Main loop over subsets with progress ---
print("🔁 Starting constraint subset evaluation...\n")

best_overall_score = 0
best_overall_info = None
total_checked = 0
subset_counter = 0

for size in range(3, 7):  # Subsets of size 3 to 6
    subsets = list(combinations(all_constraints, size))
    for subset in subsets:
        all_perms = list(permutations(subset))
        sampled_rankings = random.sample(all_perms, min(25, len(all_perms)))
        for ranking in sampled_rankings:
            score = score_ranking(df, ranking)
            total_checked += 1
            if score > best_overall_score:
                best_overall_score = score
                best_overall_info = (ranking, score)
        subset_counter += 1
        if subset_counter % 5 == 0:
            print(f"✔ Checked {subset_counter} subsets | Best score so far: {best_overall_score}")

# --- Final output ---
print("\n🏁 Done! Best constraint ranking and score:")
print(" ≫ ".join(best_overall_info[0]))
print(f"→ {best_overall_info[1]} forms correctly predicted")
