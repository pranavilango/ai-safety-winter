# %%
def parse_number(text):
    try:
        return float(text)
    except ValueError:
        return None

parse_number("2")
# %%
import json

def save_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f)

def load_json(path, default=None):
    try:
        with open(path) as f:
            return json.load(f)
    except FileNotFoundError:
        return default

data = {"a": 1, "b": [1, 2]}
save_json("test.json", data)
print(load_json("test.json") == data)     # True
print(load_json("nope.json"))             # None
print(load_json("nope.json", default=[])) # []
# %%
def normalise(text):
    if text is None:
        return None
    else:
        return text.strip(". ,!?\n").lower()

def label(item):
    model_answer = item.get("model_answer")
    if model_answer is None:
        return "missing"
    elif normalise(item["answer"]) == normalise(model_answer):
        return "correct"
    else:
        return "wrong"

print(label({"answer": "Paris", "model_answer": "paris.\n"}))   # correct
print(label({"answer": "Jupiter", "model_answer": "Saturn"}))   # wrong
print(label({"answer": "water"}))                               # missing
print(label({"answer": "water", "model_answer": None}))         # missing
# %%
rows = []
for element in load_json("/Users/pranavilango/Brown University/ARENA_materials/chapter0_fundamentals/exercises/practice/answers.json"):
    rows.append({'question': element.get("question"), 'answer': element.get("model_answer"), 'label': label(element)})
counts = {}
for dic in rows:
    counts[dic.get("label")] = counts.get(dic.get("label"), 0) + 1

for row in rows:
    print(f"{row.get('question'):<22}{str(row.get('answer')):<15}{row.get('label'):<8}")

correct = counts.get('correct', 0)
total = counts.get('correct', 0) + counts.get('missing', 0) + counts.get('wrong', 0)
total_answered = counts.get('correct', 0) + counts.get('wrong', 0)


total_accuracy = correct / total if total else None
total_answered_accuracy = correct / total_answered if total_answered else None
if total_accuracy is not None:
    print(f"{(total_accuracy):.1%}")
if total_answered_accuracy is not None:
    print(f"{(total_answered_accuracy):.1%}")

final_data = {'rows': rows, 'counts': counts, 'total_accuracy': total_accuracy, 'total_answered_accuracy': total_answered_accuracy}

save_json("/Users/pranavilango/Brown University/ARENA_materials/chapter0_fundamentals/exercises/practice/results.json", final_data)

# %%
