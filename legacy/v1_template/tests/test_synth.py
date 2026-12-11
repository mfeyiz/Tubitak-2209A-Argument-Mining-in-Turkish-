"""Sentetik veri hattı testleri (ağ gerektirmez; mock arka uç)."""
import json
import os
import sys

import pandas as pd
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.synth.augment import connective_dropout  # noqa: E402
from src.synth.dedup import NearDupIndex  # noqa: E402
from src.synth.llm import parse_json  # noqa: E402
from src.synth.pipeline import build_parser, run  # noqa: E402
from src.synth.lexicon import BANNED_PHRASES  # noqa: E402
from src.synth.records import validate_record_graph  # noqa: E402
from src.synth.skeleton import sample_skeleton  # noqa: E402
from src.synth.validate import check_graph, norm  # noqa: E402


@pytest.mark.parametrize("seed", range(300))
def test_skeleton_invariants(seed):
    sk = sample_skeleton("t", seed)
    ids = [u.id for u in sk.units]
    assert len(ids) == len(set(ids))
    labels = {u.id: u.label for u in sk.units}
    assert sum(u.is_major for u in sk.units) == 1 and labels["c1"] == "claim"
    assert check_graph(labels, sk.relations) == []
    for i, u in enumerate(sk.units):
        if u.connective_mode == "suffix":
            assert u.joins_next and sk.units[i + 1].id == u.target


def test_skeleton_structure_is_diverse():
    shapes = {(sum(u.label == "claim" for u in s.units), sum(u.label == "evidence" for u in s.units))
              for s in (sample_skeleton("t", k) for k in range(300))}
    assert len(shapes) >= 10  # eski veride tek bir şekil vardı: (1, 4)


def test_check_graph_detects_violations():
    labels = {"c1": "claim", "c2": "claim", "e1": "evidence", "o1": "other"}
    assert check_graph(labels, [("e1", "o1", "support")])          # hedef iddia değil
    assert check_graph(labels, [("o1", "c1", "attack")])           # kaynak 'Diğer'
    assert check_graph(labels, [("c1", "c2", "support"), ("c2", "c1", "attack")])  # döngü
    assert check_graph(labels, [("c1", "c1", "support")])          # kendine ilişki


def test_near_dup_index():
    idx = NearDupIndex(threshold=0.75)
    idx.add("Belediye verileri bekleme sürelerinin yüzde yirmi kısaldığını gösteriyor.", "a")
    j, src = idx.check("Belediye verileri, bekleme sürelerinin yüzde yirmi kısaldığını gösteriyor!")
    assert j > 0.9 and src == "a"
    j2, _ = idx.check("Küçük esnaf artan kira yüzünden dükkânlarını kapatmak zorunda kalıyor.")
    assert j2 < 0.3


def test_parse_json_tolerant():
    assert parse_json('Tabii:\n```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('ön metin {"units": [{"id": "c1", "text": "x } y"}]} son') == \
        {"units": [{"id": "c1", "text": "x } y"}]}


def test_turkish_norm():
    assert norm("İstanbul'da IŞIK") == "istanbul da ışık"


def _run(tmp_path, n=15, extra=()):
    out = tmp_path / "run"
    args = build_parser().parse_args(
        ["--backend", "mock", "--n", str(n), "--out", str(out), "--raw-dir", str(tmp_path / "yok"),
         "--extra-dedup-dirs", "--verify", "--augment", "dropout,counterfactual",
         "--dropout-rate", "1.0", "--cf-rate", "0.5", "--workers", "2", *extra])
    stats = run(args)
    return out, stats


def test_pipeline_end_to_end(tmp_path):
    out, stats = _run(tmp_path)
    for f in ("accepted.jsonl", "augmented.jsonl", "rejected.jsonl", "synthetic.json", "manifest.json", "stats.json"):
        assert (out / f).exists(), f
    recs = json.load(open(out / "synthetic.json", encoding="utf-8"))
    base = [r for r in recs if not r["data"]["synthetic"]["augmentation"]]
    assert len(base) == 15 and stats["kayit"]["temel"] == 15
    kinds = {r["data"]["synthetic"]["augmentation"] for r in recs}
    assert "connective_dropout" in kinds and "counterfactual" in kinds
    for r in recs:
        d = r["data"]
        assert validate_record_graph(r) == []
        assert d["text"] == " ".join(e["text"] for e in sorted(d["edus"], key=lambda e: e["order"]))
        assert not any(norm(b) in norm(d["text"]) for b in BANNED_PHRASES)
    # counterfactual: ilişki gerçekten tersine dönmüş olmalı
    for r in recs:
        f = r["data"]["synthetic"].get("flipped")
        if f:
            assert {"from": f["from"], "to": f["to"]} in r["data"][f["new"]]
            assert {"from": f["from"], "to": f["to"]} not in r["data"][f["old"]]


def test_pipeline_resume(tmp_path):
    out, _ = _run(tmp_path, n=10)
    _, stats = _run(tmp_path, n=14)
    assert stats["kayit"]["temel"] == 14
    ids = [json.loads(ln)["id"] for ln in open(out / "accepted.jsonl", encoding="utf-8")]
    assert len(ids) == len(set(ids)) == 14


def test_connective_dropout():
    rec = {"id": "x", "data": {
        "text": "", "claim": [{"id": "c1", "text": "Bu karar yanlış.", "label": "claim"}],
        "Evidence": [{"id": "e1", "text": "Ancak iki yıldır şikâyetler artıyor.", "label": "evidence"}],
        "other": [], "support": [], "attack": [{"from": "e1", "to": "c1"}],
        "edus": [{"id": "c1", "text": "Bu karar yanlış.", "label": "claim", "order": 0, "connective_mode": "none", "connective": None},
                 {"id": "e1", "text": "Ancak iki yıldır şikâyetler artıyor.", "label": "evidence", "order": 1,
                  "connective_mode": "explicit", "connective": "ancak"}],
        "synthetic": {}}}
    new = connective_dropout(rec, "x-nd")
    assert new["data"]["Evidence"][0]["text"] == "İki yıldır şikâyetler artıyor."
    assert new["data"]["text"] == "Bu karar yanlış. İki yıldır şikâyetler artıyor."
    assert rec["data"]["Evidence"][0]["text"].startswith("Ancak")  # ebeveyn değişmemeli


def test_data_utils_synthetic_train_only(tmp_path):
    from src import data_utils
    out, _ = _run(tmp_path, n=12)
    syn = data_utils.load_synthetic(str(tmp_path))
    assert syn
    syn_df = data_utils.build_component_dataset(syn)
    leak = syn_df.iloc[0]["text"]
    val = pd.DataFrame({"text": [leak], "label": [0], "source_id": [1]})
    test = pd.DataFrame({"text": ["başka bir cümle"], "label": [0], "source_id": [2]})
    train = pd.DataFrame({"text": ["gerçek cümle"], "label": [1], "source_id": [3]})
    merged = data_utils.inject_synthetic(train, val, test, syn_df, ["text"])
    assert leak not in merged[merged["is_synthetic"]]["text"].tolist()
    assert merged["is_synthetic"].sum() == len(syn_df) - (syn_df["text"] == leak).sum()
    assert not merged[~merged["is_synthetic"]].empty
