import csv

with open("data.csv", "r") as file:
    data = list(csv.reader(file))
    header = data[0]
    examples = data[1:]

num_attr = len(header) - 1
S = ['0'] * num_attr
G = [['?'] * num_attr]

for row in examples:
    attributes = row[:-1]
    label = row[-1]

    if label == "Yes":
        for i in range(num_attr):
            if S[i] == '0':
                S[i] == attributes[i]
            elif S[i] != attributes[i]:
                S[i] = '?'
        G = [g for g in G if all (g[i] == '?' or g[i] == attributes[i] for i in range(num_attr))]
    else:
        new_G = []
        for g in G:
            for i in range(num_attr):
                if g[i] == '?' and S[i] != '?' and S[i] != attributes[i]:
                    specialized = g.copy()
                    specialized[i] = S[i]
                    if specialized not in new_G:
                        new_G.append(specialized)
        G = new_G

print("Final Specific Boundary (S):\n",S)
print("Final General Boundary (G): ")
for i in G:
    print(i)
    