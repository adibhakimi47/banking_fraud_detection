import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from imblearn.over_sampling import SMOTE
from sklearn.metrics import confusion_matrix, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

# =========================================================
# FILE PATH
# =========================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "Fraud Detection Dataset.csv"
RESULTS_PATH = BASE_DIR / "manual_experiment_results.csv"

# =========================================================
# LOAD DATA
# =========================================================
df = pd.read_csv(DATA_PATH)

print("\n--- df.info() ---")
df.info()

print("\n--- df.shape ---")
print(f"Dataset Shape: {df.shape}")

print("\n--- Missing Values Per Column ---")
print(df.isnull().sum())
print(f"Total missing values: {df.isnull().sum().sum()}")

# Drop ID columns
print("\n--- Dropping ID columns (if present) ---")
print("Columns before dropping:", df.columns.tolist())
df = df.drop(columns=["Transaction_ID", "User_ID"], errors="ignore")
print("Columns after dropping:", df.columns.tolist())

print("\nFraudulent counts (full dataset) BEFORE processing:")
print(df["Fraudulent"].value_counts())

# Make target numeric
df["Fraudulent"] = pd.to_numeric(df["Fraudulent"], errors="coerce")

# =========================================================
# FIX DATA TYPES (Upgraded to satisfy PDF guidelines)
# =========================================================
# Make target numeric
df["Fraudulent"] = pd.to_numeric(df["Fraudulent"], errors="coerce")

num_cols_to_fix = [
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H"
]

for col in num_cols_to_fix:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        
print("\n--- Data Types AFTER Fixing ---")
df.info()

# =========================================================
# HANDLE MISSING VALUES
# =========================================================
print("\n--- Handling Missing Values (fill numeric with mean, categorical with mode) ---")

numeric_cols = df.select_dtypes(include=["number"]).columns
df[numeric_cols] = df[numeric_cols].fillna(df[numeric_cols].mean())

categorical_cols = df.select_dtypes(include=["object", "string"]).columns
for col in categorical_cols:
    if df[col].isnull().sum() > 0:
        mode_val = df[col].mode()[0]
        # THE FIX: Use direct assignment instead of inplace=True
        df[col] = df[col].fillna(mode_val)
        print(f"  Filled '{col}' missing values with mode: '{mode_val}'")

print("\n--- Missing Values Per Column AFTER fillna ---")
print(df.isnull().sum())
print(f"Total missing values after fill: {df.isnull().sum().sum()}")

# =========================================================
# FEATURES / TARGET
# =========================================================
X_df = df.drop("Fraudulent", axis=1)
T = df["Fraudulent"].astype(int).to_numpy().reshape(-1, 1)

print("\nBinary target counts (after processing):")
print(pd.Series(T.flatten()).value_counts())

# =========================================================
# OUTLIER DETECTION & REMOVAL (IQR METHOD)
# =========================================================
outlier_cols = [
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H"
]

print("\n--- OUTLIER CHECK: BEFORE CLEANING ---")
print(f"Dataset shape BEFORE outlier removal: {df.shape}")

# Count outliers per column
for col in outlier_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    count = ((df[col] < lower) | (df[col] > upper)).sum()
    print(f"  {col}: {count} outliers  (lower={lower:.2f}, upper={upper:.2f})")

# Plot BEFORE
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
df[outlier_cols].boxplot(ax=axes[0])
axes[0].set_title("BEFORE Outlier Removal")
axes[0].tick_params(axis='x', rotation=45)

# Remove outliers — preserve fraud cases
print("\n--- Removing Outliers (Preserving Fraud Cases) ---")
df_before = df.copy()
for col in outlier_cols:
    Q1    = df[col].quantile(0.25)
    Q3    = df[col].quantile(0.75)
    IQR   = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    safe  = ((df[col] >= lower) & (df[col] <= upper)) | (df["Fraudulent"] == 1)
    df    = df[safe]

print(f"Rows removed                      : {len(df_before) - len(df)}")
print(f"Dataset shape AFTER outlier removal: {df.shape}")
print(f"Fraud cases preserved             : {df['Fraudulent'].sum()}")

# Plot AFTER
df[outlier_cols].boxplot(ax=axes[1])
axes[1].set_title("AFTER Outlier Removal")
axes[1].tick_params(axis='x', rotation=45)

plt.suptitle("Outlier Detection — Before vs After (IQR Method)", fontsize=12)
plt.tight_layout()
plt.savefig("outlier_comparison.png")
plt.show()
print("Outlier comparison plot saved.")

# =========================================================
# PREPROCESSING
# =========================================================
num_cols = [
    "Transaction_Amount",
    "Time_of_Transaction",
    "Previous_Fraudulent_Transactions",
    "Account_Age",
    "Number_of_Transactions_Last_24H",
]
cat_cols = [c for c in X_df.columns if c not in num_cols]

print("\n--- Numerical Columns ---")
print(num_cols)
print("\n--- Categorical Columns ---")
print(cat_cols)

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
])

print("\n--- Before Standardisation (sample of numerical columns) ---")
print(X_df[num_cols].describe().round(4))

# =========================================================
# SPLIT 80/20
# =========================================================
TEST_SPLIT = 0.20

X_train_df, X_test_df, T_train, T_test = train_test_split(
    X_df, T, test_size=TEST_SPLIT, random_state=42, stratify=T
)

X_train = pre.fit_transform(X_train_df)
X_test = pre.transform(X_test_df)

if hasattr(X_train, "toarray"):
    X_train = X_train.toarray()
    X_test = X_test.toarray()

print("\n--- After Standardisation (Train set, numerical cols) ---")
print(pd.DataFrame(X_train[:, :len(num_cols)], columns=num_cols).describe().round(4))

print("\n--- Class Distribution After Split (Before SMOTE) ---")
print(f"Train set — Legit: {np.sum(T_train==0)}, Fraud: {np.sum(T_train==1)}")
print(f"Test set  — Legit: {np.sum(T_test==0)}, Fraud: {np.sum(T_test==1)}")

# =========================================================
# SMOTE ON TRAIN ONLY
# =========================================================
print("\n--- Applying SMOTE to Training Set Only ---")
sm = SMOTE(random_state=42)
X_train_res, T_train_res = sm.fit_resample(X_train, T_train.ravel())
T_train_res = T_train_res.reshape(-1, 1)

print("\n--- After SMOTE (Train set only) ---")
print(f"Legit: {np.sum(T_train_res==0)}, Fraud: {np.sum(T_train_res==1)}")

weight_for_fraud = 1.0
MAX_ERROR = 0.01

# =========================================================
# ACTIVATIONS
# =========================================================
def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -20, 20)))

def sigmoid_deriv_from_output(y):
    return y * (1 - y)

def tanh(x):
    return np.tanh(x)

def tanh_deriv_from_output(y):
    return 1 - y**2

def relu(x):
    return np.maximum(0, x)

def relu_deriv_from_net(z_in):
    return (z_in > 0).astype(float)

# =========================================================
# MANUAL BPNN
# =========================================================
class ManualBPNN:
    def __init__(self, n_inputs, n_hidden, alpha, max_epochs,
                 hidden_activation="sigmoid",
                 weight_range=(-0.5, 0.5),
                 seed=42):

        self.n_inputs = n_inputs
        self.n_hidden = n_hidden
        self.alpha = alpha
        self.max_epochs = max_epochs
        self.hidden_activation = hidden_activation

        rng = np.random.default_rng(seed)

        scale_V = np.sqrt(2.0 / (n_inputs + n_hidden))
        self.V = rng.normal(0, scale_V, size=(n_inputs, n_hidden))
        self.v0 = np.zeros(n_hidden)

        scale_W = np.sqrt(2.0 / n_hidden)
        self.W = rng.normal(0, scale_W, size=(n_hidden, 1))
        self.w0 = 0.0

    def forward_one(self, x):
        z_in = self.v0 + x @ self.V

        if self.hidden_activation == "sigmoid":
            z = sigmoid(z_in)
        elif self.hidden_activation == "tanh":
            z = tanh(z_in)
        else:
            z = relu(z_in)

        y_in = self.w0 + z @ self.W
        y = sigmoid(y_in)
        return z_in, z, float(np.asarray(y).item())

    def fit(self, X_train, T_train, verbose=True, batch_size=32):
        n = X_train.shape[0]
        best_acc = -1.0
        best_params = None
        best_epoch = 0

        sse_history = []
        train_acc_history = []

        for epoch in range(1, self.max_epochs + 1):
            idx = np.random.permutation(n)
            Xs = X_train[idx]
            Ts = T_train[idx]

            sse = 0.0
            correct = 0

            for start in range(0, n, batch_size):
                end = min(start + batch_size, n)

                dW_batch = np.zeros_like(self.W)
                dw0_batch = 0.0
                dV_batch = np.zeros_like(self.V)
                dv0_batch = np.zeros_like(self.v0)

                for i in range(start, end):
                    x = Xs[i]
                    t = Ts[i]
                    target = float(t[0])

                    z_in, z, y = self.forward_one(x)

                    err_raw = target - y
                    sse += 0.5 * (err_raw ** 2)

                    err = err_raw * (weight_for_fraud if target == 1 else 1.0)

                    pred = 1 if y >= 0.5 else 0
                    correct += (pred == int(target))

                    delta_out = err * sigmoid_deriv_from_output(y)
                    dW_batch += delta_out * z.reshape(-1, 1)
                    dw0_batch += delta_out

                    delta_in = delta_out * self.W.flatten()
                    if self.hidden_activation == "sigmoid":
                        delta_h = delta_in * sigmoid_deriv_from_output(z)
                    elif self.hidden_activation == "tanh":
                        delta_h = delta_in * tanh_deriv_from_output(z)
                    else:
                        delta_h = delta_in * relu_deriv_from_net(z_in)

                    dV_batch += np.outer(x, delta_h)
                    dv0_batch += delta_h

                lr = self.alpha / (end - start)
                self.W += lr * dW_batch
                self.w0 += lr * dw0_batch
                self.V += lr * dV_batch
                self.v0 += lr * dv0_batch

            sse_avg = sse / n
            train_acc = correct / n
            sse_history.append(sse_avg)
            train_acc_history.append(train_acc)

            if verbose and (epoch == 1 or epoch % 10 == 0):
                print(f"Epoch {epoch:3d} | SSE_avg={sse_avg:.6f} | Train Acc={train_acc:.4f}")

            if train_acc > best_acc:
                best_acc = train_acc
                best_epoch = epoch
                best_params = (self.V.copy(), self.v0.copy(), self.W.copy(), self.w0)

            if sse_avg <= MAX_ERROR:
                print(f"Stopped early due to SSE threshold at epoch {epoch}")
                break

        if best_params is not None:
            self.V, self.v0, self.W, self.w0 = best_params

        final_sse_avg = sse_history[-1] if len(sse_history) > 0 else None
        return best_epoch, best_acc, final_sse_avg, sse_history, train_acc_history

    def evaluate(self, X, T):
        correct = 0
        for x, t in zip(X, T):
            _, _, y = self.forward_one(x)
            pred = 1 if y >= 0.5 else 0
            correct += (pred == int(t[0]))
        return correct / len(T)

    def predict(self, X):
        preds = []
        for x in X:
            _, _, y = self.forward_one(x)
            preds.append(1 if y >= 0.5 else 0)
        return np.array(preds)

# =========================================================
# HYPERPARAMETERS - CHANGE MANUALLY EACH RUN
# =========================================================
N_HIDDEN1 = 32    # change to: 8 | 32 | 64 | 100
N_HIDDEN2 = 16   # change to: 4 | 16 | 32 | 50
LEARNING_RATE = 0.01
MAX_EPOCHS = 100
HIDDEN_ACTIVATION = "relu"
BATCH_SIZE = 128
WEIGHT_RANGE = (-0.5, 0.5)

def print_experiment_config():
    print("\n================ EXPERIMENT CONFIGURATION ================")
    print(f"Train / Test Split : 80% / 20%")
    print(f"Input Features     : {X_train_res.shape[1]}")
    print(f"Hidden Neurons     : {f"({N_HIDDEN1}, {N_HIDDEN2})"}")
    print(f"Hidden Activation  : {HIDDEN_ACTIVATION}")
    print(f"Learning Rate      : {LEARNING_RATE}")
    print(f"Batch Size         : {BATCH_SIZE}")
    print(f"Max Epochs         : {MAX_EPOCHS}")
    print(f"Weight Range       : {WEIGHT_RANGE}")
    print(f"SMOTE              : Yes")
    print("==========================================================\n")

# =========================================================
# TRAIN MODEL
# =========================================================
print_experiment_config()

model = ManualBPNN(
    n_inputs=X_train_res.shape[1],
    n_hidden=N_HIDDEN1,
    alpha=LEARNING_RATE,
    max_epochs=MAX_EPOCHS,
    hidden_activation=HIDDEN_ACTIVATION,
    weight_range=WEIGHT_RANGE
)

best_epoch, best_train_metric, final_sse_avg, sse_history, train_acc_history = model.fit(
    X_train_res, T_train_res,
    verbose=True,
    batch_size=BATCH_SIZE
)

train_acc = model.evaluate(X_train_res, T_train_res)
test_acc = model.evaluate(X_test, T_test)

print("\n=== Final Results ===")
print(f"Train Accuracy : {train_acc:.4f}")
print(f"Test Accuracy  : {test_acc:.4f}")
print(f"Best Epoch     : {best_epoch}")
print(f"Final SSE Avg  : {final_sse_avg:.6f}" if final_sse_avg is not None else "Final SSE Avg  : N/A")

# =========================================================
# MODEL NUMBER + RESULTS SAVE
# =========================================================
if os.path.exists(RESULTS_PATH):
    old_df = pd.read_csv(RESULTS_PATH)
    MODEL_NUMBER = len(old_df) + 1
else:
    MODEL_NUMBER = 1

# Get precision, recall, f1 from classification report
y_pred_test = model.predict(X_test)
report_dict = classification_report(
    T_test, y_pred_test,
    target_names=["Legit", "Fraud"],
    output_dict=True,
    zero_division=0
)

row = pd.DataFrame([{
    "model_number":      MODEL_NUMBER,
    "n_hidden":          f"({N_HIDDEN1}, {N_HIDDEN2})",
    "learning_rate":     LEARNING_RATE,
    "max_epochs":        MAX_EPOCHS,
    "activation":        HIDDEN_ACTIVATION,
    "batch_size":        BATCH_SIZE,
    "final_sse_avg":     final_sse_avg,
    "train_acc":         train_acc,
    "test_acc":          test_acc,
    "best_epoch":        best_epoch,
    "precision_legit":   round(report_dict["Legit"]["precision"], 4),
    "recall_legit":      round(report_dict["Legit"]["recall"],    4),
    "f1_legit":          round(report_dict["Legit"]["f1-score"],  4),
    "precision_fraud":   round(report_dict["Fraud"]["precision"], 4),
    "recall_fraud":      round(report_dict["Fraud"]["recall"],    4),
    "f1_fraud":          round(report_dict["Fraud"]["f1-score"],  4),
}])

if os.path.exists(RESULTS_PATH):
    row.to_csv(RESULTS_PATH, mode="a", header=False, index=False)
else:
    row.to_csv(RESULTS_PATH, index=False)

print(f"\nSaved result as model number {MODEL_NUMBER} to {RESULTS_PATH}")

# =========================================================
# CONFUSION MATRIX + CLASSIFICATION REPORT
# =========================================================
print("\nClassification Report (Test Set):")
print(classification_report(T_test, y_pred_test, target_names=["Legit", "Fraud"], zero_division=0))

cm = confusion_matrix(T_test, y_pred_test)
plt.figure()
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=["Legit", "Fraud"],
            yticklabels=["Legit", "Fraud"])
plt.title(f"Confusion Matrix — M{MODEL_NUMBER} "
          f"(H={N_HIDDEN1},{N_HIDDEN2} LR={LEARNING_RATE} "
          f"B={BATCH_SIZE} E={MAX_EPOCHS} {HIDDEN_ACTIVATION})\n")
plt.ylabel("Actual")
plt.xlabel("Predicted")
plt.tight_layout()
plt.savefig(BASE_DIR / f"confusion_matrix_M{MODEL_NUMBER}.png")
plt.show()

# =========================================================
# TRAINING CURVES (SSE + Accuracy)
# =========================================================
epochs_range = list(range(1, len(sse_history) + 1))

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

axes[0].plot(epochs_range, train_acc_history, label="Train Acc", color="blue")
axes[0].set_title(f"Train Accuracy — M{MODEL_NUMBER}")
axes[0].set_xlabel("Epoch")
axes[0].set_ylabel("Accuracy")
axes[0].legend()

axes[1].plot(epochs_range, sse_history, label="SSE Loss", color="red")
axes[1].set_title(f"SSE Loss — M{MODEL_NUMBER}")
axes[1].set_xlabel("Epoch")
axes[1].set_ylabel("SSE")
axes[1].legend()

plt.tight_layout()
plt.savefig(BASE_DIR / f"curves_M{MODEL_NUMBER}.png")
plt.show()

# =========================================================
# BPNN ARCHITECTURE DIAGRAM
# =========================================================
fig, ax = plt.subplots(figsize=(11, 6))

n_h2_actual    = max(N_HIDDEN1 // 2, 1)
display_inputs = min(X_train_res.shape[1], 6)
layer_sizes    = [display_inputs, N_HIDDEN1, n_h2_actual, 1]
layer_labels   = [
    f"Input Layer\n({X_train_res.shape[1]} nodes)",
    f"Hidden Layer 1\n({N_HIDDEN1} nodes)\n[{HIDDEN_ACTIVATION}]",
    f"Hidden Layer 2\n({n_h2_actual} nodes)\n[{HIDDEN_ACTIVATION}]",
    "Output Layer\n(1 node)\n[sigmoid]\n0=Legit / 1=Fraud"
]
layer_colors = ["#AED6F1", "#A9DFBF", "#F9E79F", "#F1948A"]
x_positions  = [1, 3, 5, 7]

node_coords = []
for li, (size, xp) in enumerate(zip(layer_sizes, x_positions)):
    coords      = []
    max_display = min(size, 8)
    for ni in range(max_display):
        y = ni - (max_display - 1) / 2
        ax.scatter(xp, y, s=500, color=layer_colors[li],
                   zorder=3, edgecolors="gray", linewidths=0.8)
        coords.append((xp, y))

    if li == 0 and X_train_res.shape[1] > 6:
        ax.text(xp, -(max_display - 1) / 2 - 0.9,
                f"... ({X_train_res.shape[1]} total)",
                ha="center", fontsize=7, color="gray")

    ax.text(xp, -(max_display - 1) / 2 - 1.8,
            layer_labels[li], ha="center", fontsize=8)
    node_coords.append(coords)

for li in range(len(node_coords) - 1):
    for (x1, y1) in node_coords[li]:
        for (x2, y2) in node_coords[li + 1]:
            ax.plot([x1, x2], [y1, y2], "gray", alpha=0.2, linewidth=0.5)

ax.set_xlim(0, 8)
ax.axis("off")
ax.set_title(
    f"BPNN Architecture — M{MODEL_NUMBER}  "
    f"({X_train_res.shape[1]} → {N_HIDDEN1} → {n_h2_actual} → 1)",
    fontsize=11
)
plt.tight_layout()
plt.savefig(BASE_DIR / f"architecture_M{MODEL_NUMBER}.png")
plt.show()

print(f"\nFiles saved for M{MODEL_NUMBER}:")
print(f"  confusion_matrix_M{MODEL_NUMBER}.png")
print(f"  curves_M{MODEL_NUMBER}.png")
print(f"  architecture_M{MODEL_NUMBER}.png")
print(f"  manual_experiment_results.csv")
print(f"  outlier_comparison.png")