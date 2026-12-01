import contextlib
import random

import numpy as np
import pandas as pd
import pytest
import torch

from hiring_bias_xai.train import training
from hiring_bias_xai.train.models import DebertaModel
from hiring_bias_xai.train.training import seed_everything, train

# Two separable occupations: nurse bios say alpha, surgeon bios say gamma.
NURSE, SURGEON = "nurse", "surgeon"


def _bios(n_per_class):
    texts = ["alpha alpha alpha"] * n_per_class + ["gamma gamma gamma"] * n_per_class
    return texts, [NURSE] * n_per_class + [SURGEON] * n_per_class


@pytest.fixture
def model(tiny_network, tiny_tokenizer):
    return DebertaModel(tiny_network(), tiny_tokenizer(64))


def test_training_on_a_separable_task_brings_the_dev_loss_far_below_chance(model):
    # A random 28-way classifier has a loss near ln 28 = 3.33 and a macro-F1 below 1; a model
    # that has learned two separable classes gets every dev bio right.
    train_texts, train_labels = _bios(16)
    dev_texts, dev_labels = _bios(4)
    rows = train(
        model,
        train_texts,
        train_labels,
        dev_texts,
        dev_labels,
        learning_rate=3e-3,
        epochs=30,
        batch_size=4,
        eval_every=10,
    )
    assert rows[0]["dev_loss"] > rows[-1]["dev_loss"]
    assert rows[-1]["dev_loss"] < 0.1
    assert rows[-1]["dev_macro_f1"] == 1.0


def test_the_learning_rate_warms_up_over_six_percent_of_the_steps_then_decays_linearly_to_zero(
    model,
):
    # 40 bios, batches of 4 and 5 epochs make 50 steps; six percent of 50 is 3 warm-up steps.
    # The rate after step k is base * k / 3 while warming up, then base * (50 - k) / (50 - 3).
    texts, labels = _bios(20)
    rows = train(
        model,
        texts,
        labels,
        texts[:4],
        labels[:4],
        learning_rate=1e-3,
        epochs=5,
        batch_size=4,
        eval_every=1,
    )
    rate = {row["step"]: row["learning_rate"] for row in rows}
    assert len(rows) == 50
    expected = {1: 1e-3 / 3, 2: 2e-3 / 3, 3: 1e-3, 26: 1e-3 * 24 / 47, 50: 0.0}
    for step, value in expected.items():
        assert rate[step] == pytest.approx(value)


def test_each_evaluation_gets_a_row_and_the_last_step_is_always_evaluated(model):
    # 32 bios in batches of 8 give 4 steps per epoch, 8 in two epochs. Evaluating every 3 steps
    # gives steps 3 and 6, plus the final step 8.
    texts, labels = _bios(16)
    rows = train(
        model,
        texts,
        labels,
        texts[:4],
        labels[:4],
        learning_rate=1e-3,
        epochs=2,
        batch_size=8,
        eval_every=3,
    )
    assert [(row["step"], row["epoch"]) for row in rows] == [(3, 1), (6, 2), (8, 2)]
    assert set(rows[0]) == {
        "step",
        "epoch",
        "train_loss",
        "learning_rate",
        "dev_loss",
        "dev_macro_f1",
    }


def _plateau_run(model):
    """Learn the task, then train 10 more epochs on a dev set whose F1 cannot rise.

    One nurse dev bio carries the surgeon label, so the F1 of a model that has learned the
    task is flat (below 1) while its dev loss keeps moving.
    """
    texts, labels = _bios(16)
    dev_texts, dev_labels = _bios(4)
    dev_labels[0] = SURGEON
    args = (model, texts, labels, dev_texts, dev_labels)
    train(*args, learning_rate=3e-3, epochs=30, batch_size=4, eval_every=240)
    rows = train(*args, learning_rate=1e-4, epochs=10, batch_size=4, eval_every=10)
    return rows, dev_texts, dev_labels


def test_training_leaves_the_model_at_the_evaluation_with_the_best_dev_macro_f1(model):
    rows, dev_texts, dev_labels = _plateau_run(model)
    scores = [row["dev_macro_f1"] for row in rows]
    # The learned model labels the 8 dev bios N N N N S S S S against S N N N S S S S: nurse has
    # 3 hits, 4 predicted, 3 true (F1 6/7); surgeon 4 hits, 4 predicted, 5 true (F1 8/9).
    assert scores[0] == pytest.approx((6 / 7 + 8 / 9) / 2)
    assert len(rows) == 8  # all 10 epochs run: 80 steps, one evaluation every 10
    best = rows[scores.index(max(scores))]
    assert rows[-1]["dev_loss"] != pytest.approx(best["dev_loss"])  # the last step is not the best
    logits = torch.from_numpy(model.logits(dev_texts))
    targets = torch.tensor([model.labels.index(label) for label in dev_labels])
    restored = torch.nn.functional.cross_entropy(logits, targets)
    assert float(restored) == pytest.approx(best["dev_loss"], rel=1e-4)


def test_gradient_accumulation_gives_the_same_updates_as_the_batch_it_adds_up_to(
    tiny_network, tiny_tokenizer
):
    # Two micro-batches of 4 bios are one batch of 8: the same weights after every step. The
    # networks have no dropout, which would draw different random numbers in the two runs.
    texts, labels = _bios(16)

    def run(**sizes):
        model = DebertaModel(tiny_network(dropout=0.0), tiny_tokenizer(64))
        torch.manual_seed(1)
        return train(
            model, texts, labels, texts[::4], labels[::4],
            learning_rate=1e-3, epochs=2, eval_every=1, **sizes,
        )  # fmt: skip

    whole = run(batch_size=8)
    split = run(batch_size=4, accumulation=2)
    assert [row["step"] for row in split] == [1, 2, 3, 4, 5, 6, 7, 8]
    assert [row["dev_loss"] for row in split] == pytest.approx(
        [row["dev_loss"] for row in whole], rel=1e-4
    )


def test_training_seeds_the_global_generators_so_two_runs_give_the_same_log(
    tiny_network, tiny_tokenizer
):
    texts, labels = _bios(8)

    def run(outside_seed):
        model = DebertaModel(tiny_network(), tiny_tokenizer(64))
        torch.manual_seed(outside_seed)
        return train(
            model, texts, labels, texts, labels, learning_rate=1e-3, epochs=2, batch_size=4,
            eval_every=1,
        )  # fmt: skip

    assert run(outside_seed=5) == run(outside_seed=99)


def test_each_evaluation_row_is_handed_to_the_callback_as_it_is_logged(model):
    texts, labels = _bios(8)
    seen = []
    rows = train(
        model, texts, labels, texts, labels, learning_rate=1e-3, epochs=2, batch_size=4,
        eval_every=3, on_evaluation=seen.append,
    )  # fmt: skip
    assert seen == rows
    assert len(rows) == 3  # steps 3, 6 and the last, 8


def test_seed_everything_seeds_python_numpy_and_torch_with_42():
    random.random(), np.random.rand(), torch.rand(1)  # move all three generators
    seed_everything()
    assert random.random() == random.Random(42).random()
    assert np.random.rand() == np.random.RandomState(42).rand()
    assert torch.rand(1).item() == torch.rand(1, generator=torch.Generator().manual_seed(42)).item()


def test_every_training_forward_pass_runs_in_training_mode_and_every_dev_pass_in_eval_mode(model):
    # Dropout must be on while learning and off while scoring. 16 bios in batches of 4 make
    # 4 steps; evaluating after steps 2 and 4 scores the 16 dev bios in one batch each time.
    modes = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: modes.append(module.training), with_kwargs=True
    )
    texts, labels = _bios(8)
    train(
        model, texts, labels, texts, labels, learning_rate=1e-3, epochs=1, batch_size=4,
        eval_every=2,
    )  # fmt: skip
    assert modes == [True, True, False, True, True, False]


def test_train_loss_is_the_mean_loss_of_the_steps_since_the_last_evaluation(
    tiny_network, tiny_tokenizer
):
    # Without dropout the two runs follow the same path, so the loss logged every 2 steps is
    # the mean of the losses logged every step.
    texts, labels = _bios(8)

    def run(eval_every):
        model = DebertaModel(tiny_network(dropout=0.0), tiny_tokenizer(64))
        return train(
            model, texts, labels, texts, labels, learning_rate=1e-3, epochs=2, batch_size=4,
            eval_every=eval_every,
        )  # fmt: skip

    every_step = [row["train_loss"] for row in run(1)]
    every_two = [row["train_loss"] for row in run(2)]
    assert every_two == pytest.approx(
        [(a + b) / 2 for a, b in zip(every_step[::2], every_step[1::2], strict=True)], rel=1e-4
    )


def test_the_bios_that_do_not_fill_a_whole_step_are_left_out_of_each_epoch(model):
    # 18 bios in batches of 4 fill 4 steps (16 bios); the other 2 wait for the next shuffle.
    texts, labels = _bios(9)
    rows = train(
        model, texts, labels, texts[:4], labels[:4], learning_rate=1e-3, epochs=2, batch_size=4,
        eval_every=100,
    )  # fmt: skip
    assert [row["step"] for row in rows] == [8]


def test_training_cuts_the_bios_to_the_tokenizer_max_length(tiny_network, tiny_tokenizer):
    # max_length 5 leaves 3 words; the 6-word bios must reach the network with 5 tokens.
    model = DebertaModel(tiny_network(), tiny_tokenizer(5))
    widths = []
    model.network.register_forward_pre_hook(
        lambda module, args, kwargs: widths.append(kwargs["input_ids"].shape[1]), with_kwargs=True
    )
    texts, labels = ["alpha " * 6] * 4 + ["gamma " * 6] * 4, [NURSE] * 4 + [SURGEON] * 4
    train(
        model, texts, labels, texts[:1], labels[:1], learning_rate=1e-3, epochs=1, batch_size=4,
        eval_every=100,
    )  # fmt: skip
    assert set(widths) == {5}


def _frame(n_per_class, name):
    texts, labels = _bios(n_per_class)
    return pd.DataFrame({"id": [f"{name}-{i}" for i in range(len(texts))], "text": texts}).assign(
        occupation=labels
    )


@pytest.fixture
def fit(monkeypatch, tiny_network, tiny_tokenizer):
    """fit(**settings): `fit_deberta` on a tiny network; the arguments `pretrained` got are kept."""
    calls = []

    def pretrained(cls, max_length, batch_size=32):
        calls.append((max_length, batch_size, torch.rand(1).item()))
        return cls(tiny_network(), tiny_tokenizer(max_length), batch_size)

    monkeypatch.setattr(DebertaModel, "pretrained", classmethod(pretrained))
    settings = {
        "device": "cpu",
        "max_length": 64,
        "eval_batch_size": 8,
        "epochs": 30,
        "batch_size": 4,
        "accumulation": 1,
        "eval_every": 40,
    }

    def run(learning_rate=3e-3, **changes):
        return training.fit_deberta(
            learning_rate, _frame(16, "train"), _frame(4, "dev"), **(settings | changes)
        )

    run.calls = calls
    return run


def test_fit_returns_the_model_with_the_best_dev_weights_the_run_rows_and_the_seconds(fit):
    # 32 train bios in batches of 4 make 8 steps per epoch, 240 in 30 epochs: 6 evaluations.
    model, rows, seconds = fit()
    assert [row["step"] for row in rows] == [40, 80, 120, 160, 200, 240]
    assert max(row["dev_macro_f1"] for row in rows) == 1.0
    assert model.predict(["alpha alpha alpha", "gamma gamma gamma"]) == [NURSE, SURGEON]
    assert 0 < seconds < 600


def test_fit_builds_the_model_with_the_given_lengths_after_seeding_the_generators(fit):
    fit(max_length=48, eval_batch_size=3, epochs=1)
    expected = torch.rand(1, generator=torch.Generator().manual_seed(42)).item()
    assert fit.calls == [(48, 3, expected)]


def test_fit_reports_each_evaluation_as_it_is_logged(fit):
    seen = []
    fit(epochs=1, eval_every=4, on_evaluation=seen.append)
    assert [row["step"] for row in seen] == [4, 8]


def test_the_progress_line_gives_the_label_the_step_the_epoch_and_the_losses(capsys):
    row = {"step": 375, "epoch": 2, "train_loss": 0.1234, "dev_loss": 0.5, "dev_macro_f1": 0.7777}
    training.progress_printer("lr=3e-05")(row)
    assert capsys.readouterr().out == (
        "lr=3e-05 step=375 epoch=2 train_loss=0.1234 dev_loss=0.5000 dev_macro_f1=0.7777\n"
    )


def test_fit_moves_the_network_to_the_device_it_is_given(monkeypatch, tiny_network, tiny_tokenizer):
    moved = []

    def pretrained(cls, max_length, batch_size=32):
        network = tiny_network()
        network.to = lambda device: moved.append(device) or network
        return cls(network, tiny_tokenizer(max_length), batch_size)

    monkeypatch.setattr(DebertaModel, "pretrained", classmethod(pretrained))
    training.fit_deberta(
        3e-3,
        _frame(2, "train"),
        _frame(2, "dev"),
        device="cuda:0",
        max_length=64,
        eval_batch_size=8,
        epochs=1,
        batch_size=4,
        accumulation=1,
        eval_every=40,
    )
    assert moved == ["cuda:0"]


def test_the_recipe_constants_are_five_epochs_and_batches_of_4_by_8():
    assert (training.EPOCHS, training.BATCH_SIZE, training.ACCUMULATION) == (5, 4, 8)  # 4 x 8 = 32
    assert (training.EVAL_BATCH_SIZE, training.EVAL_EVERY, training.MAX_LENGTH) == (4, 375, 256)


def test_fit_hands_the_rate_epochs_batches_and_evaluation_interval_to_train(fit, monkeypatch):
    seen = {}
    real = training.train

    def spy(*args, **kwargs):
        seen.update(kwargs)
        return real(*args, **kwargs)

    monkeypatch.setattr(training, "train", spy)
    fit(learning_rate=2e-3, epochs=1, batch_size=2, accumulation=3, eval_every=5)
    assert (seen["learning_rate"], seen["epochs"], seen["batch_size"]) == (2e-3, 1, 2)
    assert (seen["accumulation"], seen["eval_every"]) == (3, 5)


def test_the_progress_line_is_flushed_at_once():
    class Out:
        flushes = 0

        def write(self, text):
            return len(text)

        def flush(self):
            self.flushes += 1

    out = Out()
    row = {"step": 1, "epoch": 1, "train_loss": 0.1, "dev_loss": 0.2, "dev_macro_f1": 0.3}
    with contextlib.redirect_stdout(out):
        training.progress_printer("x")(row)
    assert out.flushes == 1
