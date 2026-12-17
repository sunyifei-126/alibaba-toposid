import json
from runpy import run_path

import pytest

from toposid.cli import main
from toposid.data import read


def test_amazon_fixture(tmp_path, examples):
    mod = run_path(str(examples / "amazon_m2.py"))
    assert mod["previous_items"]("['aa' 'bb'\n 'cc']") == ["aa", "bb", "cc"]
    assert mod["previous_items"]('["a", "b"]') == ["a", "b"]
    products = tmp_path / "products.csv"
    sessions = tmp_path / "sessions.csv"
    products.write_text(
        "id,locale,title,brand,price\na,DE,Other,B,1\na,UK,First,A,5\nb,UK,Next,B,8\nc,UK,Last,C,3\n"
    )
    sessions.write_text("prev_items,next_item,locale\n['a' 'b'],c,UK\n")
    mod["convert"](products, sessions, tmp_path)
    catalog = read(tmp_path / "catalog.jsonl")
    assert catalog[0]["attributes"] == {"locale": "UK", "brand": "A", "price_level": "2"}
    assert len(catalog[0]["vector"]) == 64
    assert read(tmp_path / "sessions.jsonl") == [{"items": ["a", "b", "c"]}]
    with pytest.raises(ValueError):
        mod["convert"](products, sessions, tmp_path, locale="DE")


def test_all_commands(tmp_path, examples, capsys):
    def run(*args):
        main(list(map(str, args)))
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    catalog = examples / "catalog.jsonl"
    train = tmp_path / "train.jsonl"
    sid = tmp_path / "sids.jsonl"
    tok = tmp_path / "tok.pt"
    ckpt = tmp_path / "rec.pt"
    run("split", "--data", examples / "sessions.jsonl", "--out", tmp_path)
    pair = run("pair", "--catalog", catalog, "--train", train, "tea-bag", "coffee-bag")[0]
    assert pair["attributes"]["raw"][0] == pytest.approx(1 / 9)
    log = run(
        "fit",
        "--catalog",
        catalog,
        "--train",
        train,
        "--tokenizer",
        tok,
        "--sids",
        sid,
        "--epochs",
        2,
    )
    assert log[0]["diagnostics"]["items"] == 16
    check = run(
        "pair", "--catalog", catalog, "--train", train, "--tokenizer", tok, "tea-bag", "tea-bag"
    )[0]
    assert check["sid_cosine"] == pytest.approx(1.0)
    assert check["sids"][0] == check["sids"][1]
    run("encode", "--catalog", catalog, "--tokenizer", tok, "--sids", tmp_path / "copy.jsonl")
    assert sid.read_bytes() == (tmp_path / "copy.jsonl").read_bytes()
    run("train", "--train", train, "--tokenizer", tok, "--checkpoint", ckpt, "--epochs", 2)
    out = run("predict", "--checkpoint", ckpt, "--data", examples / "queries.jsonl", "--k", 3)
    assert len(out) == 3 and all(len(row["results"]) == 3 for row in out)
    metrics = run("evaluate", "--checkpoint", ckpt, "--data", tmp_path / "test.jsonl")[0]
    assert metrics["requests"] == 20
    assert 0 <= metrics["recall@5"] <= metrics["recall@10"] <= 1
