import random
import math
from collections import Counter

# =============================
# YOUR ALPHABET (CRITICAL)
# =============================
ALPHABET = [' ', '#', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
            'А', 'Б', 'В', 'Г', 'Д', 'Е', 'Ж', 'З', 'И', 'Й', 'К', 'Л',
            'М', 'Н', 'О', 'П', 'Р', 'С', 'Т', 'У', 'Ф', 'Х', 'Ц', 'Ч',
            'Ш', 'Щ', 'Ъ', 'Ы', 'Ь', 'Э', 'Ю', 'Я']

# =============================
# SIMPLE LANGUAGE MODEL (CHAR N-GRAM)
# (лучше заменить на wiki corpus)
# =============================
def build_model(text):
    model = Counter()
    for i in range(len(text)-2):
        tri = text[i:i+3]
        model[tri] += 1

    total = sum(model.values())
    for k in model:
        model[k] /= total
    return model

# =============================
# SCORE FUNCTION
# =============================
def score(text, model):
    s = 0.0
    for i in range(len(text)-2):
        tri = text[i:i+3]
        s += math.log(model.get(tri, 1e-12))
    return s

# =============================
# RANDOM KEY
# =============================
def random_key():
    sh = ALPHABET.copy()
    random.shuffle(sh)
    return dict(zip(ALPHABET, sh))

# =============================
# APPLY KEY
# =============================
def decode(text, key):
    return "".join(key.get(c, c) for c in text)

# =============================
# MUTATE KEY
# =============================
def mutate(key):
    a, b = random.sample(ALPHABET, 2)
    new = key.copy()
    new[a], new[b] = new[b], new[a]
    return new

# =============================
# MAIN SOLVER
# =============================
def solve(ciphertext, model, steps=150000):
    key = random_key()

    best_key = key
    best_text = decode(ciphertext, key)
    best_score = score(best_text, model)

    cur_key = key
    cur_text = best_text
    cur_score = best_score

    T = 5.0

    for i in range(steps):

        cand_key = mutate(cur_key)
        cand_text = decode(ciphertext, cand_key)
        cand_score = score(cand_text, model)

        delta = cand_score - cur_score

        if delta > 0 or random.random() < math.exp(delta / T):
            cur_key = cand_key
            cur_score = cand_score

            if cand_score > best_score:
                best_score = cand_score
                best_text = cand_text
                best_key = cand_key

        T *= 0.9995

        if i % 10000 == 0:
            print(f"[{i}] score={best_score}")
            print(best_text[:150])
            print("-"*60)

    return best_text, best_key


# =============================
# INPUT
# =============================
ciphertext = """
ДАМИНАМТ ДОТИ РСЫСАМЦИ
ИЛ ЬСВЕДТКЧВНТИ ЯМДМЫМЮНЯМЦ ЮТИЫМ ЬТКТЧМЫН ДТЫМРГЗ ЕПИГ
АНХ ВСОЕГЬ Р ВКТДАМИ НКШМДНИ ГЕКНЖТА
ИЛ ДАСДП ЬСОЕМУНТИ ИГВКСОЕП ЬКСХЫСУС ХНУ ЮН ХНУСИ
ТОЫМ ДЛ ОЫЛХВЕТ ##ЕС ЬУОЫНАМТ ЕС СЕРЫМРАМЕТОП
"""

# =============================
# MODEL
# =============================
model = build_model(ciphertext)

# =============================
# RUN
# =============================
text, key = solve(ciphertext, model)

print("\n=== FINAL RESULT ===\n")
print(text)