"""Educational oxygen saturation risk demo. Synthetic data; not for clinical use."""
import csv
import os
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score

BASE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE, "oxygen_training_data.csv")
FEATURES = ["spo2", "heart_rate", "respiratory_rate", "age", "temperature"]
TARGET = "low_oxygen_risk"


def make_dataset(path=DATA_PATH, n=5000, seed=17):
    """Create demo-only synthetic data. Never overwrite an existing file implicitly."""
    if os.path.exists(path):
        raise FileExistsError(f"لن يتم استبدال ملف موجود تلقائياً: {path}")
    rng = np.random.default_rng(seed)
    age = rng.integers(18, 91, n)
    spo2 = np.clip(rng.normal(95.5 - 0.025 * (age - 50), 3.0, n), 75, 100)
    hr = np.clip(rng.normal(82, 17, n), 40, 160)
    rr = np.clip(rng.normal(18, 5, n), 8, 40)
    temp = np.clip(rng.normal(37.0, 0.8, n), 34, 41)
    # Synthetic rule with noise; labels are not clinical ground truth.
    score = (96.0 - spo2) * 1.05 + np.maximum(rr - 22, 0) * .16 + np.maximum(hr - 105, 0) * .025 + np.maximum(temp - 38, 0) * .12
    probability = 1 / (1 + np.exp(-score))
    risk = (rng.random(n) < probability).astype(int)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(FEATURES + ["low_oxygen_risk"])
        writer.writerows(zip(spo2.round(1), hr.round(0).astype(int), rr.round(0).astype(int), age, temp.round(1), risk))


def load_data(path=DATA_PATH):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"ملف البيانات غير موجود: {path}")
    data = np.genfromtxt(path, delimiter=",", names=True, dtype=None, encoding="utf-8")
    if data.size == 0 or data.dtype.names is None:
        raise ValueError("ملف البيانات فارغ أو ترويساته غير صالحة.")
    missing = [c for c in FEATURES + [TARGET] if c not in data.dtype.names]
    if missing:
        raise ValueError("أعمدة ناقصة في ملف البيانات: " + ", ".join(missing))
    X = np.column_stack([np.atleast_1d(data[k]) for k in FEATURES]).astype(float)
    y = np.atleast_1d(data[TARGET]).astype(int)
    if len(X) < 20 or len(X) != len(y) or not np.isfinite(X).all() or not set(np.unique(y)).issubset({0, 1}):
        raise ValueError("البيانات غير مكتملة أو تحتوي قيماً غير صالحة؛ يلزم 20 سجلاً على الأقل.")
    return X, y


def train_model():
    X, y = load_data()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=.2, random_state=42, stratify=y)
    model = RandomForestClassifier(n_estimators=180, max_depth=9, class_weight="balanced", random_state=42, n_jobs=-1)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    metrics = {
        "accuracy": accuracy_score(yte, pred),
        "balanced_accuracy": balanced_accuracy_score(yte, pred),
        "precision": precision_score(yte, pred, zero_division=0),
        "recall": recall_score(yte, pred, zero_division=0),
        "f1": f1_score(yte, pred, zero_division=0),
        "n": len(y), "test_n": len(yte),
    }
    return model, metrics


def run_gui(model, metrics):
    try:
        import tkinter as tk
        from tkinter import ttk, messagebox
    except ImportError as exc:
        raise SystemExit("Tkinter غير مثبت. على Ubuntu ثبّت python3-tk، وعلى Windows استخدم إصدار Python الرسمي.") from exc

    class App(tk.Tk):
        def __init__(self):
            super().__init__()
            self.title("نظام تعليمي للتنبؤ بانخفاض الأكسجين")
            self.geometry("700x620")
            self.minsize(640, 570)
            self.configure(bg="#f3f7fb")
            self.model, self.metrics = model, metrics
            self._build()
    
        def _build(self):
            style = ttk.Style(self)
            style.theme_use("clam")
            style.configure("TLabel", background="#f3f7fb", font=("Arial", 12))
            style.configure("TButton", font=("Arial", 12, "bold"), padding=8)
            style.configure("Title.TLabel", font=("Arial", 19, "bold"), foreground="#123b5d")
            ttk.Label(self, text="التنبؤ باحتمالية انخفاض مستوى الأكسجين", style="Title.TLabel").pack(pady=(20, 5))
            ttk.Label(self, text="نموذج تعليمي — أدخل المؤشرات ثم اضغط تحليل").pack(pady=(0, 15))
            panel = ttk.Frame(self, padding=18)
            panel.pack(fill="x", padx=32)
            fields = [
                ("تشبع الأكسجين SpO₂ (%)", "spo2", "95"),
                ("معدل نبض القلب (نبضة/دقيقة)", "heart_rate", "80"),
                ("معدل التنفس (نفس/دقيقة)", "respiratory_rate", "18"),
                ("العمر (سنة)", "age", "45"),
                ("درجة الحرارة (°C)", "temperature", "37.0"),
            ]
            self.entries = {}
            for label, key, default in fields:
                row = ttk.Frame(panel)
                row.pack(fill="x", pady=6)
                ttk.Label(row, text=label, width=32, anchor="e").pack(side="right", padx=8)
                e = ttk.Entry(row, width=18, justify="center")
                e.insert(0, default)
                e.pack(side="right")
                self.entries[key] = e
            ttk.Button(self, text="تحليل الحالة", command=self.predict).pack(pady=15)
            self.result = tk.Label(self, text="أدخل القيم واضغط تحليل", bg="#e5eef6", fg="#24445d",
                                   font=("Arial", 14, "bold"), padx=16, pady=18, wraplength=580)
            self.result.pack(fill="x", padx=32, pady=5)
            metric_text = (f"البيانات: {metrics['n']:,} سجل اصطناعي | الاختبار: {metrics['test_n']:,} | "
                           f"Accuracy: {metrics['accuracy']:.1%} | Balanced accuracy: {metrics['balanced_accuracy']:.1%}")
            tk.Label(self, text=metric_text, bg="#f3f7fb", fg="#445", font=("Arial", 10), wraplength=650).pack(pady=8)
            disclaimer = ("تنبيه مهم: هذا مشروع تعليمي ببيانات اصطناعية، وليس جهازاً طبياً أو أداة تشخيص.\n"
                          "لا تعتمد على نتيجته لاتخاذ قرارات علاجية. عند ضيق التنفس أو انخفاض قراءة الأكسجين، "
                          "اطلب المساعدة الطبية فوراً.")
            tk.Label(self, text=disclaimer, bg="#fff1dc", fg="#6b4719", font=("Arial", 10),
                     padx=12, pady=12, wraplength=620, justify="center").pack(fill="x", padx=24, pady=(12, 18))
    
        def predict(self):
            try:
                vals = [float(self.entries[k].get()) for k in FEATURES]
                if not np.isfinite(vals).all():
                    raise ValueError("أدخل أرقاماً محدودة وصحيحة.")
                spo2, hr, rr, age, temp = vals
                if not (70 <= spo2 <= 100 and 30 <= hr <= 220 and 4 <= rr <= 60 and 1 <= age <= 120 and 30 <= temp <= 45):
                    raise ValueError("تأكد من أن القيم ضمن نطاقات الإدخال المعقولة.")
            except ValueError as exc:
                messagebox.showerror("إدخال غير صالح", str(exc) or "أدخل أرقاماً صحيحة في جميع الحقول.")
                return
            prob = float(self.model.predict_proba([vals])[0][1])
            if prob >= .65:
                label, color, fg = "احتمالية مرتفعة وفق النموذج التجريبي", "#fde2e2", "#8b2020"
            elif prob >= .35:
                label, color, fg = "احتمالية متوسطة وفق النموذج التجريبي", "#fff0cf", "#765500"
            else:
                label, color, fg = "احتمالية منخفضة وفق النموذج التجريبي", "#e0f2e8", "#205c38"
            self.result.config(text=f"{label}\nالاحتمال الذي أخرجه النموذج: {prob:.1%}\nهذه النسبة لا تعبّر عن احتمال طبي حقيقي.", bg=color, fg=fg)


if __name__ == "__main__":
    try:
        trained_model, results = train_model()
        run_gui(trained_model, results)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"تعذّر بدء التطبيق: {exc}") from exc
