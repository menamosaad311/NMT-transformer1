import os
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import torch.optim as optim
from tensorboardX import SummaryWriter
from terminaltables import AsciiTable

from AttModel import AttModel
from bleu import bleu
from data_load import (
    get_batch_indices,
    load_ar_vocab,
    load_en_vocab,
    load_test_data,
    load_train_data,
)
from hyperparams import Hyperparams as hp
from util import get_logger


# =========================
# DEVICE
# =========================
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print("Device:", device)


# =========================
# LOGGING
# =========================
if not os.path.exists("log"):
    os.mkdir("log")

log_path = os.path.join(
    "log", "log-" + time.strftime("%Y-%m-%d-%H-%M-%S", time.localtime()) + ".txt"
)
logger = get_logger(log_path)


# =========================
# BLEU SCRIPT
# =========================
def bleu_script(f):

    ref_stem = hp.target_test

    cmd = "{eval_script} {refs} {hyp}".format(
        eval_script=hp.eval_script, refs=ref_stem, hyp=f
    )

    p = subprocess.Popen(cmd.split(), stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = p.communicate()

    if p.returncode > 0:
        sys.stderr.write(err.decode())
        sys.exit(1)

    return float(out)


# =========================
# TRAIN
# =========================
def train():

    # =========================
    # VOCAB (FIXED)
    # =========================
    ar2idx, idx2ar = load_ar_vocab()
    en2idx, idx2en = load_en_vocab()

    enc_voc = len(ar2idx)
    dec_voc = len(en2idx)

    # =========================
    # DATA
    # =========================
    X, Y = load_train_data()

    num_batch = len(X) // hp.batch_size

    model = AttModel(hp, enc_voc, dec_voc).to(device)
    model.train()

    optimizer = optim.Adam(model.parameters(), lr=hp.lr)

    writer = SummaryWriter()

    # =========================
    # TRAIN LOOP
    # =========================
    for epoch in range(1, hp.num_epochs + 1):

        print("\n" + "=" * 50)
        print(f"🚀 Epoch {epoch}/{hp.num_epochs}")
        print("=" * 50)

        current_batches = 0

        for index, _ in get_batch_indices(len(X), hp.batch_size):

            x_batch = torch.LongTensor(X[index]).to(device)
            y_batch = torch.LongTensor(Y[index]).to(device)

            optimizer.zero_grad()

            loss, _, acc = model(x_batch, y_batch)

            loss.backward()
            optimizer.step()

            current_batches += 1

            writer.add_scalar("loss", loss.item(), current_batches)
            writer.add_scalar("acc", acc.item(), current_batches)

            if current_batches % 10 == 0:
                print(
                    f"Epoch {epoch} | Batch {current_batches}/{num_batch} | "
                    f"Loss: {loss.item():.4f} | Acc: {acc.item():.4f}"
                )

        # =========================
        # SAVE MODEL
        # =========================
        os.makedirs(hp.model_dir, exist_ok=True)
        torch.save(model.state_dict(), f"{hp.model_dir}/model_epoch_{epoch}.pth")

        # =========================
        # EVALUATION
        # =========================
        score_list = evaluate(model, epoch, writer)

    writer.close()


# =========================
# EVALUATION
# =========================
def evaluate(model, epoch, writer):

    model.eval()

    X, Sources, Targets, *_ = load_test_data()

    ar2idx, idx2ar = load_ar_vocab()
    en2idx, idx2en = load_en_vocab()

    hypotheses = []
    references = []

    with torch.no_grad():

        for i in range(len(X)):

            x = torch.LongTensor(X[i:i+1]).to(device)
            y = torch.zeros((1, hp.maxlen), dtype=torch.long).to(device)

            _, preds, _ = model(x, y)

            pred_sentence = " ".join(
                idx2en[idx] for idx in preds[0].cpu().numpy()
            ).split("</S>")[0].strip()

            ref_sentence = Targets[i]

            hypotheses.append(pred_sentence.split())
            references.append([ref_sentence.split()])

    # =========================
    # BLEU
    # =========================
    bleu_score = bleu(hypotheses, references, smoothing=True)

    writer.add_scalar("BLEU/test", bleu_score, epoch)

    print("\n📊 Epoch Summary")
    print(f"BLEU Score: {bleu_score:.4f}")

    model.train()

    return bleu_score


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    train()