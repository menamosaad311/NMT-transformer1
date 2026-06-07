from hyperparams import Hyperparams as hp

import numpy as np
import codecs
import regex
import random


# =========================
# LOAD VOCAB
# =========================
def load_vocab(language):
    assert language in ["ar", "en"]

    vocab = [
        line.split()[0]
        for line in codecs.open(
            "preprocessed/{}.txt.vocab.tsv".format(language),
            "r",
            "utf-8"
        ).read().splitlines()
        if int(line.split()[1]) >= hp.min_cnt
    ]

    word2idx = {word: idx for idx, word in enumerate(vocab)}
    idx2word = {idx: word for idx, word in enumerate(vocab)}

    return word2idx, idx2word


# =========================
# VOCAB WRAPPERS
# =========================
def load_ar_vocab():
    return load_vocab("ar")


def load_en_vocab():
    return load_vocab("en")


# =========================
# CREATE DATA (ENCODING)
# =========================
def create_data(source_sents, target_sents):

    ar2idx, idx2ar = load_ar_vocab()
    en2idx, idx2en = load_en_vocab()

    x_list, y_list, Sources, Targets = [], [], [], []

    for source_sent, target_sent in zip(source_sents, target_sents):

        # Arabic → English encoding
        x = [
            ar2idx.get(word, 1)
            for word in (source_sent + " </S>").split()
        ]

        y = [
            en2idx.get(word, 1)
            for word in (target_sent + " </S>").split()
        ]

        # filter long sentences
        if max(len(x), len(y)) <= hp.maxlen:
            x_list.append(np.array(x))
            y_list.append(np.array(y))
            Sources.append(source_sent)
            Targets.append(target_sent)

    # =========================
    # PADDING
    # =========================
    X = np.zeros([len(x_list), hp.maxlen], np.int32)
    Y = np.zeros([len(y_list), hp.maxlen], np.int32)

    for i, (x, y) in enumerate(zip(x_list, y_list)):
        X[i] = np.pad(
          x,
         (0, hp.maxlen - len(x)),
          mode="constant",
          constant_values=0
         )

        Y[i] = np.pad(
          y,
         (0, hp.maxlen - len(y)),
         mode="constant",
         constant_values=0
         ) 
        

    return X, Y, Sources, Targets


# =========================
# LOAD DATA
# =========================
def load_data(data_type):

    if data_type == "train":
        source, target = hp.source_train, hp.target_train
    elif data_type == "test":
        source, target = hp.source_test, hp.target_test
    else:
        raise ValueError("data_type must be 'train' or 'test'")

    # Arabic sentences
    ar_sents = [
        regex.sub(r"[^\s\p{L}']", "", line)
        for line in codecs.open(source, "r", "utf-8").read().split("\n")
        if line and line[0] != "<"
    ]

    # English sentences
    en_sents = [
        regex.sub(r"[^\s\p{L}']", "", line)
        for line in codecs.open(target, "r", "utf-8").read().split("\n")
        if line and line[0] != "<"
    ]

    X, Y, Sources, Targets = create_data(ar_sents, en_sents)

    return X, Y, Sources, Targets


# =========================
# TRAIN / TEST WRAPPERS
# =========================
def load_train_data():
    X, Y, _, _ = load_data("train")
    return X, Y


def load_test_data():
    X, Y, Sources, Targets = load_data("test")
    return X, Y, Sources, Targets


# =========================
# BATCH GENERATOR
# =========================
def get_batch_indices(total_length, batch_size):

    assert batch_size <= total_length, \
        "Batch size is larger than dataset size."

    indexs = list(range(total_length))
    random.shuffle(indexs)

    current_index = 0

    while True:
        if current_index + batch_size >= total_length:
            break

        current_index += batch_size

        yield indexs[current_index: current_index + batch_size], current_index