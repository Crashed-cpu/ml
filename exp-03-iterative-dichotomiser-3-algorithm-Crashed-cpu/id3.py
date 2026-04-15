import csv, math

def entropy(data):
    yes = sum(1 for row in data if row[-1] == "Yes")
    no = len(data) - yes
    if yes == 0 or no == 0:
        return 0
    total = yes + no
    return -(yes/total)*math.log2(yes/total) - (no/total)*math.log2(no/total)

def info_gain(data, col):
    total_entropy = entropy(data)
    values = set(row[col] for row in data)
    new_entropy = 0
    for value in values:
        subset = [row for row in data if row[col] == values]
        new_entropy += (len(subset)/len(data)) * entropy(subset)
    return total_entropy - new_entropy

def id3(data, header):
    labels = [row[-1] for row in data]
    if labels.count(labels[0]) == len(labels):
        return labels[0]
    if len(header) == 1:
        return labels[0]
    gains = [info_gain(data, i) for i in range(len(header)-1)]
    best_index = gains.index(max(gains))
    best_attribute = header[best_index]
    tree = {best_attribute: {}}
    values = set(row[best_index] for row in data)
    for value in values:
        subset = [row[:best_index] + row[best_index+1:] for row in data if row[best_index] == value]
        new_header = header[:best_index] + header[best_index+1:]
        tree[best_attribute][value] = id3(subset, new_header)
    return tree

with open("data.csv", "r") as file:
    data = list(csv.reader(file))
    header = data[0]
    rows = data[1:]

tree = id3(rows, header)
print("Decision Tree:", tree)