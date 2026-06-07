from hyperparams import Hyperparams as hp
import codecs
import os
import regex
from collections import Counter


# =========================
# CLEAN TEXT
# =========================
def clean_text(text):
    # يدعم Arabic + English + إزالة الرموز
    text = regex.sub(r"[^\p{L}\s']", "", text)
    return text.lower().strip()


# =========================
# MAKE VOCAB
# =========================
def make_vocab(fpath, fname):

    print(f"Building vocab for: {fpath}")

    text = codecs.open(fpath, "r", "utf-8").read()
    text = clean_text(text)

    words = text.split()
    word2cnt = Counter(words)

    os.makedirs("preprocessed", exist_ok=True)

    with codecs.open(f"preprocessed/{fname}", "w", "utf-8") as fout:

        # special tokens
        fout.write("<PAD>\t1000000000\n")
        fout.write("<UNK>\t1000000000\n")
        fout.write("<S>\t1000000000\n")
        fout.write("</S>\t1000000000\n")

        for word, cnt in word2cnt.most_common():
            fout.write(f"{word}\t{cnt}\n")

    print(f"Saved vocab → preprocessed/{fname}")


# =========================
# MAIN
# =========================
if __name__ == "__main__":

    print("Starting preprocessing...")

    make_vocab(hp.source_train, "ar.txt.vocab.tsv")
    make_vocab(hp.target_train, "en.txt.vocab.tsv")

    print("DONE ✔ Preprocessing finished")