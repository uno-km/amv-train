"""The command line must not report a training that did not use the data of the user."""

import sys

import pytest

from amv_train import cli
from amv_train.runtime.runner import run_session


def _cli(monkeypatch, capsys, *args):
    monkeypatch.setattr(sys, "argv", ["amv-train", *args])
    code = 0
    try:
        cli.main()
    except SystemExit as exc:
        code = exc.code
    out = capsys.readouterr()
    return code, out.out, out.err


def test_missing_dataset_is_an_error(monkeypatch, capsys):
    code, out, err = _cli(monkeypatch, capsys, "train", "--epochs", "1", "--data", "no-such-file.txt")
    assert code == 1 and "no-such-file.txt" in err and "__DONE__" not in out


def test_run_without_data_says_random_numbers(capsys):
    run_session({"modelType": "mlp", "dim": 4, "epochs": 1, "batchSize": 2, "backend": "numpy"})
    assert "random numbers" in capsys.readouterr().err


def test_options_without_effect_are_named(capsys):
    run_session({"modelType": "mlp", "dim": 4, "epochs": 1, "batchSize": 2, "stream_layers": 2, "virtual_ram_pool": True})
    err = capsys.readouterr().err
    assert "--stream-layers" in err and "--virtual-ram-pool" in err and "--chunk-layers" not in err


@pytest.mark.parametrize("command", ["train", "peft", "rl"])
def test_unusable_backend_is_one_message(monkeypatch, capsys, command):
    code, _, err = _cli(monkeypatch, capsys, command, "--epochs", "1", "--backend", "nosuch")
    assert code == 1 and "nosuch" in err and "Traceback" not in err


@pytest.mark.parametrize("args", [("rl", "--method", "dpo", "--beta", "1.0"), ("rl", "--method", "ppo"), ("peft",), ("peft", "--type", "dora")])
def test_synthetic_runs_learn_and_say_so(monkeypatch, capsys, args):
    code, out, _ = _cli(monkeypatch, capsys, *args, "--epochs", "30", "--lr", "0.05")
    assert code == 0 and "synthetic" in out and "converged" not in out
    first, last = out.split("loss ")[-1].split(" on synthetic")[0].split(" -> ")
    assert float(last) < float(first)


@pytest.mark.parametrize("args", [("demo", "4"), ("score",)])
def test_commands_of_the_checkout_fail_without_their_files(monkeypatch, capsys, tmp_path, args):
    monkeypatch.setattr(cli, "__file__", str(tmp_path / "amv_train" / "cli.py"))
    code, _, err = _cli(monkeypatch, capsys, *args)
    assert code == 1 and "not part of the installed package" in err
