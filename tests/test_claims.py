"""Jede Zahl aus README.md und App wird hier aus den echten Auswertungsfunktionen
neu berechnet, mit denselben Presets/Einstellungen wie im README zitiert."""
import numpy as np

import cnn_constants as C
import cnn_evaluation as ev
import cnn_model as m
import cnn_scenario as sc


def test_claim_param_counts_f16_k10():
    counts = ev.param_counts(filters=16, k=10)
    assert counts["cnn"] == 211
    assert counts["mlp"] == 1667
    assert round(counts["factor"], 1) == 7.9


def test_claim_param_counts_f4_k10():
    counts = ev.param_counts(filters=4, k=10)
    assert counts["cnn"] == 55
    assert counts["mlp"] == 419


def test_claim_gradient_check_below_1e_minus_8():
    assert ev.gradient_check() < 1e-8


def test_claim_reduction_check_is_exact():
    assert ev.reduction_check()["identical"]


def test_claim_preset_zentriert_accuracies():
    p = C.PRESETS["zentriert"]
    settings = ev.Settings(p["training_mode"], p["n_per_class"], p["filters"], p["eta"],
                           p["epochs"], p["noise"], p["k"], p["seed"])
    out = ev.analyse(settings)
    assert out["cnn_acc_center"] == 1.0
    assert round(out["cnn_acc_shifted"], 2) == 0.95
    assert round(out["mlp_acc_center"], 2) == 0.87
    assert round(out["mlp_acc_shifted"], 2) == 0.34


def test_claim_preset_ueberall_closes_gap():
    p = C.PRESETS["ueberall"]
    settings = ev.Settings(p["training_mode"], p["n_per_class"], p["filters"], p["eta"],
                           p["epochs"], p["noise"], p["k"], p["seed"])
    out = ev.analyse(settings)
    assert out["cnn_acc_center"] == 1.0
    assert out["cnn_acc_shifted"] == 1.0
    assert round(out["mlp_acc_center"], 2) == 0.45
    assert round(out["mlp_acc_shifted"], 2) == 0.46
    assert abs(out["mlp_acc_center"] - out["mlp_acc_shifted"]) < 0.05


def _sets(p, seed, exclude):
    """Die Datensaetze von ev.analyse, ohne beide Netze zu trainieren."""
    k, n_test = p["k"], max(10, p["n_per_class"] // 2)
    train_range = sc.center_anchor_range(k) if exclude else sc.full_anchor_range(k)
    train = sc.make_dataset(p["n_per_class"], seed, k, train_range, p["noise"])
    center = sc.make_dataset(n_test, seed + 1000, k, sc.center_anchor_range(k), p["noise"])
    second = sc.make_dataset(n_test, seed + 2000, k, sc.full_anchor_range(k), p["noise"],
                             exclude_range=sc.center_anchor_range(k) if exclude else None)
    return train, center, second


def test_claim_cnn_errors_sit_at_the_border():
    p = C.PRESETS["zentriert"]
    k = p["k"]
    errors = border_errors = padded_errors = padded1_errors = 0
    for seed in range(10):
        train, _, second = _sets(p, seed, exclude=True)
        cnn = m.CNN(n_filters=p["filters"], kernel_size=C.STAMP, k=k, seed=seed)
        m.train(cnn, m.Adam(p["eta"]), train.X, train.y, p["epochs"])
        wide = {pad: m.CNN(n_filters=p["filters"], kernel_size=C.STAMP, k=k + 2 * pad) for pad in (1, 2)}
        for net in wide.values():
            net.params = cnn.params
        # Lage der Form aus dem Bild: Stelle mit der hoechsten Uebereinstimmung mit dem Stempel
        for img, label in zip(second.X, second.y):
            if cnn.predict(img) != label:
                errors += 1
                windows = np.lib.stride_tricks.sliding_window_view(img, (C.STAMP, C.STAMP))
                shape = sc.SHAPES[int(label)]
                score = (windows * (shape - shape.mean())).sum(axis=(2, 3))
                i, j = np.unravel_index(np.argmax(score), score.shape)
                border_errors += i in (0, sc.max_anchor(k)) or j in (0, sc.max_anchor(k))
            padded_errors += wide[2].predict(np.pad(img, 2)) != label
            padded1_errors += wide[1].predict(np.pad(img, 1)) != label
    assert (errors, border_errors, padded_errors, padded1_errors) == (82, 80, 0, 5)


def test_claim_control_group_gap_over_ten_seeds():
    p = C.PRESETS["ueberall"]
    gaps, center_acc, second_acc = [], [], []
    for seed in range(10):
        train, center, second = _sets(p, seed, exclude=False)
        mlp = m.MLP(n_hidden=p["filters"], k=p["k"], seed=seed)
        m.train(mlp, m.Adam(p["eta"]), train.X, train.y, p["epochs"])
        center_acc.append(m.accuracy(mlp, center.X, center.y) * 100)
        second_acc.append(m.accuracy(mlp, second.X, second.y) * 100)
        gaps.append(abs(second_acc[-1] - center_acc[-1]))
    assert (round(float(min(gaps)), 1), round(float(max(gaps)), 1)) == (0.7, 12.0)
    assert (round(float(np.mean(center_acc)), 1), round(float(np.mean(second_acc)), 1)) == (47.7, 50.3)
