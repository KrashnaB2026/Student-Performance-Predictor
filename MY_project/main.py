

import tkinter as tk
from tkinter import ttk, messagebox
import csv
import os
import random

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import matplotlib.pyplot as plt


# =====================================
# 1. FILE SETUP
# =====================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILE = os.path.join(BASE_DIR, "student_predictions.csv")

FIELDS = [
    "Name",
    "Study Hours",
    "Attendance",
    "Previous Marks",
    "Assignment Score",
    "Predicted Marks"
]


# =====================================
# 2. CREATE DEMO DATASET
# =====================================

def create_dataset():

    random.seed(42)

    X = []
    y = []

    for _ in range(200):

        study = random.uniform(1, 10)
        attendance = random.uniform(40, 100)
        previous = random.uniform(30, 95)
        assignment = random.uniform(30, 100)

        marks = (
            study * 4
            + attendance * 0.15
            + previous * 0.25
            + assignment * 0.15
            + random.uniform(-5, 5)
        )

        marks = max(0, min(100, marks))

        X.append([study, attendance, previous, assignment])
        y.append(marks)

    return np.array(X), np.array(y)


X, y = create_dataset()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

test_predictions = model.predict(X_test)

mae = mean_absolute_error(y_test, test_predictions)
r2 = r2_score(y_test, test_predictions)


# =====================================
# 3. CSV FUNCTIONS
# =====================================

def load_records():

    if not os.path.exists(CSV_FILE):
        return []

    try:
        with open(CSV_FILE, "r", newline="", encoding="utf-8") as file:
            return list(csv.DictReader(file))

    except (OSError, csv.Error):
        return []


def save_record(name, study, attendance,
                previous, assignment, result):

    file_exists = os.path.exists(CSV_FILE)

    with open(CSV_FILE, "a", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(file, fieldnames=FIELDS)

        if not file_exists or os.path.getsize(CSV_FILE) == 0:
            writer.writeheader()

        writer.writerow({
            "Name": name,
            "Study Hours": study,
            "Attendance": attendance,
            "Previous Marks": previous,
            "Assignment Score": assignment,
            "Predicted Marks": round(result, 2)
        })


# =====================================
# 4. PERFORMANCE CATEGORY
# =====================================

def get_category(marks):

    if marks >= 75:
        return "Excellent"

    elif marks >= 60:
        return "Good"

    elif marks >= 40:
        return "Average"

    return "Needs Improvement"


# =====================================
# 5. MAIN WINDOW
# =====================================

root = tk.Tk()

root.title("Student Performance Predictor")
root.geometry("1000x720")
root.minsize(850, 650)
root.configure(bg="#f1f5f9")

style = ttk.Style()
style.theme_use("clam")

style.configure(
    "TNotebook.Tab",
    padding=[18, 10],
    font=("Arial", 10, "bold")
)

style.configure(
    "Treeview",
    rowheight=30,
    font=("Arial", 10)
)

style.configure(
    "Treeview.Heading",
    font=("Arial", 10, "bold")
)


# =====================================
# 6. HEADER
# =====================================

header = tk.Frame(root, bg="#19376d", height=90)
header.pack(fill="x")

tk.Label(
    header,
    text="STUDENT PERFORMANCE PREDICTOR",
    font=("Arial", 21, "bold"),
    bg="#19376d",
    fg="white"
).pack(pady=(15, 3))

tk.Label(
    header,
    text="Machine Learning Based Academic Analysis",
    font=("Arial", 10),
    bg="#19376d",
    fg="#dbeafe"
).pack()


# =====================================
# 7. NOTEBOOK / TABS
# =====================================

notebook = ttk.Notebook(root)
notebook.pack(fill="both", expand=True, padx=18, pady=18)

predict_tab = tk.Frame(notebook, bg="#f1f5f9")
dashboard_tab = tk.Frame(notebook, bg="#f1f5f9")
history_tab = tk.Frame(notebook, bg="#f1f5f9")

notebook.add(predict_tab, text="  Predict  ")
notebook.add(dashboard_tab, text="  Dashboard  ")
notebook.add(history_tab, text="  Student History  ")


# =====================================
# 8. PREDICTION TAB
# =====================================

tk.Label(
    predict_tab,
    text="Enter Student Details",
    font=("Arial", 19, "bold"),
    bg="#f1f5f9",
    fg="#19376d"
).pack(pady=20)


form = tk.Frame(predict_tab, bg="white", padx=30, pady=20)
form.pack(padx=40, pady=5)

def create_input(parent, label):

    tk.Label(
        parent,
        text=label,
        font=("Arial", 11, "bold"),
        bg="white",
        fg="#334155"
    ).pack(anchor="w", pady=(8, 3))

    entry = tk.Entry(
        parent,
        font=("Arial", 12),
        width=35,
        relief="solid",
        bd=1
    )

    entry.pack(pady=3, ipady=5)

    return entry


name_entry = create_input(form, "Student Name")

study_entry = create_input(form, "Study Hours Per Day (0-24)")

attendance_entry = create_input(form, "Attendance (0-100)")

previous_entry = create_input(form, "Previous Marks (0-100)")

assignment_entry = create_input(form, "Assignment Score (0-100)")


result_label = tk.Label(
    predict_tab,
    text="Enter details and click Predict",
    font=("Arial", 14, "bold"),
    bg="#f1f5f9",
    fg="#19376d"
)

result_label.pack(pady=15)


# =====================================
# 9. DASHBOARD STATISTICS
# =====================================

stat_labels = {}


def create_stat_card(parent, title, key):

    card = tk.Frame(
        parent,
        bg="white",
        padx=20,
        pady=22,
        highlightbackground="#dbe3ef",
        highlightthickness=1
    )

    card.pack(side="left", expand=True, fill="both", padx=7)

    tk.Label(
        card,
        text=title,
        font=("Arial", 10, "bold"),
        bg="white",
        fg="#64748b"
    ).pack()

    value_label = tk.Label(
        card,
        text="0",
        font=("Arial", 23, "bold"),
        bg="white",
        fg="#19376d"
    )

    value_label.pack(pady=8)

    stat_labels[key] = value_label


tk.Label(
    dashboard_tab,
    text="Student Analytics Dashboard",
    font=("Arial", 20, "bold"),
    bg="#f1f5f9",
    fg="#19376d"
).pack(pady=25)

cards_frame = tk.Frame(dashboard_tab, bg="#f1f5f9")
cards_frame.pack(fill="x", padx=15)

create_stat_card(cards_frame, "Total Students", "total")
create_stat_card(cards_frame, "Average Marks", "average")
create_stat_card(cards_frame, "Top Student", "top")


top_detail = tk.Label(
    dashboard_tab,
    text="No student records available",
    font=("Arial", 12),
    bg="#f1f5f9",
    fg="#334155"
)

top_detail.pack(pady=30)


model_info = tk.Label(
    dashboard_tab,
    text=(
        f"Demo Model MAE: {mae:.2f}    |    "
        f"Demo Model R2 Score: {r2:.2f}"
    ),
    font=("Arial", 11, "bold"),
    bg="#e2e8f0",
    fg="#19376d",
    padx=20,
    pady=15
)

model_info.pack(pady=15)


# =====================================
# 10. STUDENT HISTORY TAB
# =====================================

tk.Label(
    history_tab,
    text="Student Records",
    font=("Arial", 20, "bold"),
    bg="#f1f5f9",
    fg="#19376d"
).pack(pady=18)

search_frame = tk.Frame(history_tab, bg="#f1f5f9")
search_frame.pack(fill="x", padx=15, pady=5)

tk.Label(
    search_frame,
    text="Search Student:",
    font=("Arial", 11, "bold"),
    bg="#f1f5f9"
).pack(side="left", padx=5)

search_var = tk.StringVar()

search_entry = tk.Entry(
    search_frame,
    textvariable=search_var,
    font=("Arial", 11),
    width=30
)

search_entry.pack(side="left", padx=8, ipady=5)


columns = (
    "Name",
    "Study",
    "Attendance",
    "Previous",
    "Assignment",
    "Predicted"
)

tree = ttk.Treeview(
    history_tab,
    columns=columns,
    show="headings",
    height=13
)

for col in columns:

    tree.heading(col, text=col)

    tree.column(
        col,
        width=125,
        anchor="center"
    )

tree.pack(fill="both", expand=True, padx=15, pady=15)


# =====================================
# 11. REFRESH HISTORY
# =====================================

def refresh_history():

    for item in tree.get_children():
        tree.delete(item)

    records = load_records()

    search_text = search_var.get().strip().lower()

    for record in records:

        if search_text not in record.get("Name", "").lower():
            continue

        values = (
            record.get("Name", ""),
            record.get("Study Hours", ""),
            record.get("Attendance", ""),
            record.get("Previous Marks", ""),
            record.get("Assignment Score", ""),
            record.get("Predicted Marks", "")
        )

        tree.insert("", "end", values=values)


# =====================================
# 12. REFRESH DASHBOARD
# =====================================

def refresh_dashboard():

    records = load_records()

    total = len(records)

    stat_labels["total"].config(text=str(total))

    if total == 0:

        stat_labels["average"].config(text="0")
        stat_labels["top"].config(text="N/A")

        top_detail.config(
            text="No student records available"
        )

        return

    try:

        marks = [
            float(record["Predicted Marks"])
            for record in records
        ]

        average = sum(marks) / total

        top_index = marks.index(max(marks))
        top_record = records[top_index]

        stat_labels["average"].config(
            text=f"{average:.2f}"
        )

        stat_labels["top"].config(
            text=top_record["Name"][:12]
        )

        top_detail.config(
            text=(
                f"Top Student: {top_record['Name']}  |  "
                f"Predicted Marks: {marks[top_index]:.2f}/100"
            )
        )

    except (ValueError, KeyError):
        top_detail.config(text="Some records could not be analyzed.")


# =====================================
# 13. PREDICTION FUNCTION
# =====================================

def predict_performance():

    try:

        name = name_entry.get().strip()

        if not name:
            raise ValueError("Please enter student name.")

        study = float(study_entry.get())
        attendance = float(attendance_entry.get())
        previous = float(previous_entry.get())
        assignment = float(assignment_entry.get())

        if not 0 <= study <= 24:
            raise ValueError("Study hours must be between 0 and 24.")

        for value in [attendance, previous, assignment]:

            if not 0 <= value <= 100:
                raise ValueError("Marks and attendance must be between 0 and 100.")

        input_data = np.array([[
            study,
            attendance,
            previous,
            assignment
        ]])

        result = float(model.predict(input_data)[0])

        result = max(0, min(100, result))

        category = get_category(result)

        save_record(
            name,
            study,
            attendance,
            previous,
            assignment,
            result
        )

        result_label.config(
            text=(
                f"Predicted Marks: {result:.2f}/100\n"
                f"Performance: {category}"
            ),
            fg="#198754"
        )

        refresh_history()
        refresh_dashboard()

        messagebox.showinfo(
            "Prediction Successful",
            f"Student: {name}\n"
            f"Predicted Marks: {result:.2f}\n"
            f"Performance: {category}\n\n"
            "Record saved successfully!"
        )

        name_entry.delete(0, tk.END)
        study_entry.delete(0, tk.END)
        attendance_entry.delete(0, tk.END)
        previous_entry.delete(0, tk.END)
        assignment_entry.delete(0, tk.END)

    except ValueError as error:

        messagebox.showerror(
            "Input Error",
            str(error)
        )


# =====================================
# 14. GRAPH FUNCTION
# =====================================

def show_graph():

    records = load_records()

    if not records:

        messagebox.showwarning(
            "No Data",
            "Please predict at least one student first."
        )

        return

    try:

        names = [r["Name"] for r in records]

        marks = [
            float(r["Predicted Marks"])
            for r in records
        ]

        plt.figure(figsize=(9, 5))

        plt.bar(names, marks)

        plt.xlabel("Students")
        plt.ylabel("Predicted Marks")
        plt.title("Student Performance Comparison")

        plt.ylim(0, 100)
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

    except (ValueError, KeyError):
        messagebox.showerror(
            "Error",
            "Unable to display the graph."
        )


# =====================================
# 15. BUTTONS
# =====================================

predict_button = tk.Button(
    predict_tab,
    text="PREDICT PERFORMANCE",
    font=("Arial", 12, "bold"),
    bg="#19376d",
    fg="white",
    activebackground="#274c91",
    activeforeground="white",
    width=27,
    pady=10,
    command=predict_performance
)

predict_button.pack(pady=5)


graph_button = tk.Button(
    dashboard_tab,
    text="View Student Performance Graph",
    font=("Arial", 11, "bold"),
    bg="#198754",
    fg="white",
    padx=15,
    pady=9,
    command=show_graph
)

graph_button.pack(pady=20)


def on_search(*args):
    refresh_history()


search_var.trace_add("write", on_search)


# =====================================
# 16. START APPLICATION
# =====================================

refresh_history()
refresh_dashboard()

root.mainloop()
