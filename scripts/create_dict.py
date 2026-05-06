import os

ipa_folder = "data/hindi/ipa"
dict_file = "hindi_dict.txt"

vocab = set()

for file in os.listdir(ipa_folder):
    with open(os.path.join(ipa_folder, file)) as f:
        ipa = f.read().strip()
        for word in ipa.split():
            vocab.add(word)

with open(dict_file, "w") as f:
    for word in vocab:
        phones = " ".join(list(word))
        f.write(f"{word} {phones}\n")