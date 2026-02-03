# ============================================
# Credit Card Sampling Assignment
# ============================================

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from imblearn.under_sampling import RandomUnderSampler, NearMiss

# ============================================
# 1. Load Dataset
# ============================================

url = "https://github.com/AnjulaMehto/Sampling_Assignment/raw/main/Creditcard_data.csv"
data = pd.read_csv(url)

print("\nOriginal Class Distribution:")
print(data["Class"].value_counts())

X = data.drop("Class", axis=1)
y = data["Class"]

# ============================================
# 2. Define Sampling Techniques
# ============================================

sampling_methods = {
    "Sampling1": RandomOverSampler(random_state=42),
    "Sampling2": RandomUnderSampler(random_state=42),
    "Sampling3": SMOTE(random_state=42),
    "Sampling4": ADASYN(random_state=42),
    "Sampling5": NearMiss()
}

# ============================================
# 3. Define ML Models
# ============================================

models = {
    "M1": LogisticRegression(max_iter=1000),
    "M2": DecisionTreeClassifier(),
    "M3": RandomForestClassifier(),
    "M4": SVC(),
    "M5": KNeighborsClassifier()
}

# ============================================
# 4. Apply Sampling + Train Models
# ============================================

results = pd.DataFrame(index=models.keys(), columns=sampling_methods.keys())

for s_name, sampler in sampling_methods.items():
    X_sampled, y_sampled = sampler.fit_resample(X, y)

    X_train, X_test, y_train, y_test = train_test_split(
        X_sampled, y_sampled, test_size=0.2, random_state=42
    )

    for m_name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        results.loc[m_name, s_name] = round(acc * 100, 2)

# ============================================
# 5. Display Results
# ============================================

print("\nAccuracy Table (in %):\n")
print(results)

print("\nBest Sampling Technique for Each Model:")
best_sampling = results.astype(float).idxmax(axis=1)
print(best_sampling)

# ============================================
# 6. Save Results to File
# ============================================

with open("results_discussion.md", "w") as f:
    f.write("# Sampling Techniques vs ML Models\n\n")
    f.write("## Accuracy Table\n\n")
    f.write(results.to_markdown())
    f.write("\n\n## Best Sampling Technique for Each Model\n\n")
    f.write(best_sampling.to_string())

print("\nResults saved to results_discussion.md")
