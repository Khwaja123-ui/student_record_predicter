import tkinter as tk
from tkinter import messagebox
import numpy as np
from sklearn.neural_network import MLPClassifier

# =========================
# Training Dataset
# =========================

# Features:
# [Study Hours, Attendance, Assignment Marks]

X = np.array([
    [1, 40, 30],
    [2, 45, 35],
    [3, 50, 40],
    [4, 55, 45],
    [5, 60, 50],
    [6, 65, 55],
    [7, 70, 60],
    [8, 75, 65],
    [9, 80, 70],
    [10, 85, 75],
    [11, 90, 80],
    [12, 95, 85]
])

# Output:
# 0 = FAIL
# 1 = PASS

y = np.array([
    0,
    0,
    0,
    0,
    0,
    1,
    1,
    1,
    1,
    1,
    1,
    1
])

# =========================
# Create ANN Model
# =========================

model = MLPClassifier(
    hidden_layer_sizes=(10, 10),
    max_iter=5000,
    random_state=1
)

# Train Model
model.fit(X, y)

# =========================
# Prediction Function
# =========================

def predict_result():
    try:
        study_hours = float(entry_study.get())
        attendance = float(entry_attendance.get())
        assignment = float(entry_assignment.get())

        # Input Data
        data = [[study_hours, attendance, assignment]]

        # Prediction
        prediction = model.predict(data)

        # Probability
        probability = model.predict_proba(data)

        confidence = max(probability[0]) * 100

        if prediction[0] == 1:
            result = "PASS"
            color = "green"
        else:
            result = "FAIL"
            color = "red"

        result_label.config(
            text=f"Prediction: {result}\nConfidence: {confidence:.2f}%",
            fg=color
        )

    except:
        messagebox.showerror(
            "Invalid Input",
            "Please enter valid numeric values."
        )

# =========================
# GUI Window
# =========================

root = tk.Tk()
root.title("Student Result Predictor - ANN")
root.geometry("500x500")
root.configure(bg="#f0f4f7")

# =========================
# Heading
# =========================

heading = tk.Label(
    root,
    text="Student Result Predictor",
    font=("Arial", 22, "bold"),
    bg="#f0f4f7",
    fg="#1a237e"
)

heading.pack(pady=20)

# =========================
# Study Hours
# =========================

label_study = tk.Label(
    root,
    text="Study Hours:",
    font=("Arial", 14),
    bg="#f0f4f7"
)

label_study.pack()

entry_study = tk.Entry(
    root,
    font=("Arial", 14),
    width=25
)

entry_study.pack(pady=10)

# =========================
# Attendance
# =========================

label_attendance = tk.Label(
    root,
    text="Attendance (%):",
    font=("Arial", 14),
    bg="#f0f4f7"
)

label_attendance.pack()

entry_attendance = tk.Entry(
    root,
    font=("Arial", 14),
    width=25
)

entry_attendance.pack(pady=10)

# =========================
# Assignment Marks
# =========================

label_assignment = tk.Label(
    root,
    text="Assignment Marks:",
    font=("Arial", 14),
    bg="#f0f4f7"
)

label_assignment.pack()

entry_assignment = tk.Entry(
    root,
    font=("Arial", 14),
    width=25
)

entry_assignment.pack(pady=10)

# =========================
# Predict Button
# =========================

predict_button = tk.Button(
    root,
    text="Predict Result",
    font=("Arial", 14, "bold"),
    bg="#3949ab",
    fg="white",
    padx=20,
    pady=10,
    command=predict_result
)

predict_button.pack(pady=20)

# =========================
# Result Label
# =========================

result_label = tk.Label(
    root,
    text="",
    font=("Arial", 18, "bold"),
    bg="#f0f4f7"
)

result_label.pack(pady=20)

# =========================
# Footer
# =========================

footer = tk.Label(
    root,
    text="AI Project using Artificial Neural Network (ANN)",
    font=("Arial", 10),
    bg="#f0f4f7",
    fg="gray"
)

footer.pack(side="bottom", pady=10)

# =========================
# Run Application
# =========================

root.mainloop()