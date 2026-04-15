import pandas as pd

df = pd.read_csv("data.csv")
classes = df["Result"].unique()
prior = {c: len(df[df["Result"] == c]) / len(df) for c in classes}

def likelihood(feature, value, class_label):
    feature_values = df[feature].unique()
    k = len(feature_values)
    class_data = df[df["Result"] == class_label]
    count = len(class_data[class_data[feature] == value])
    N = len(class_data)
    return (count + 1) / (N + k)

def predict(study_hours, attendance):
    probabilities = {}
    for c in classes:
        p_class = prior[c]
        p_hours = likelihood("StudyHours", study_hours, c)
        p_att = likelihood("Attendance", attendance, c)
        probabilities[c] = p_class * p_hours * p_att
    return probabilities

print("Posterior Probabilites:", predict("Medium", "Good"))
