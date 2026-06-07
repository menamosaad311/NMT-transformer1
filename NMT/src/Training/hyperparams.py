class Hyperparams:
    """Hyperparameters for Arabic-English NMT (Transformer)"""

    # ======================
    # DATA (UPDATED)
    # ======================
    source_train = "corpora/ar.txt"
    target_train = "corpora/en.txt"

    source_test = "corpora/ar.test.txt"
    target_test = "corpora/en.test.txt"

    # ======================
    # TRAINING
    # ======================
    batch_size = 32
    batch_size_valid = 32
    lr = 0.0001

    logdir = "logdir"
    model_dir = "./models/"

    # ======================
    # MODEL
    # ======================
    maxlen = 50
    min_cnt = 1

    hidden_units = 512
    num_blocks = 6          # أقل شوية عشان Colab ما يهنجش
    num_epochs =  10       # بدل 50 (واقعي للتجربة)
    num_heads = 8
    dropout_rate = 0.3

    sinusoid = True         # الأفضل في Transformer
    eval_epoch = 1
    check_frequency = 1