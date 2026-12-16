import gzip
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import qwen4_kernel_profile as prof


def _noyau(nom, ts, dur, ph="X", cat="kernel"):
    return {"name": nom, "ts": ts, "dur": dur, "ph": ph, "cat": cat}


def test_family_of_noms_imposes():
    assert prof.family_of("_qsa_sparse_paged_gqa_splitk_kernel") == "qsa_attention"
    assert prof.family_of("_qsa_merge_splitk_kernel") == "qsa_attention"
    assert prof.family_of("_qsa_mqa_paged_uniform_kernel") == "qsa_indexer"
    assert prof.family_of("_qsa_prepare_kernel") == "qsa_prepare"
    assert prof.family_of("persistent_topk") == "indexer_topk"
    assert (
        prof.family_of("fused_recurrent_gated_delta_rule_fwd_kernel")
        == "linear_attention"
    )
    assert prof.family_of("ampere_bf16_s16816gemm_bf16_128x64") == "dense_gemm"
    assert prof.family_of("zzz_unknown") == "other"


def test_family_of_premiere_correspondance_gagnante():
    assert prof.family_of("qsa_sparse_gemm") == "qsa_attention"


def test_family_of_routage_moe_pas_indexer_topk():
    famille = prof.family_of("topkGatingSoftmax")
    assert famille == "sampling_routing"
    assert famille != "indexer_topk"


def test_load_events_dict(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": [_noyau("a", 1, 2)]}))
    assert prof.load_events(trace) == [_noyau("a", 1, 2)]


def test_load_events_liste_nue(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps([_noyau("a", 1, 2)]))
    assert prof.load_events(trace) == [_noyau("a", 1, 2)]


def test_load_events_gzip(tmp_path):
    trace = tmp_path / "trace.json.gz"
    contenu = json.dumps({"traceEvents": [_noyau("a", 1, 2)]}).encode("utf-8")
    trace.write_bytes(gzip.compress(contenu))
    assert prof.load_events(trace) == [_noyau("a", 1, 2)]


def test_load_events_trace_events_non_liste(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"traceEvents": {}}))
    with pytest.raises(TypeError):
        prof.load_events(trace)


def test_summarise_filtre_et_valeurs_directes():
    events = [
        _noyau("_qsa_prepare_kernel", 1000, 100),
        {"name": "cpu", "ts": 0, "dur": 10, "ph": "X", "cat": "cpu_op"},
        {"name": "begin", "ts": 2000, "dur": 10, "ph": "B", "cat": "kernel"},
    ]
    summary = prof.summarise(events, top=10)
    assert summary.kernels == 1
    assert summary.total_us == 100
    assert summary.span_us == 100
    assert summary.families[0].name == "qsa_prepare"
    assert summary.top[0].name == "_qsa_prepare_kernel"
    assert summary.families[0].share == 1.0
    assert summary.top[0].share == 1.0


def test_summarise_span_us_ts_non_nuls():
    events = [
        _noyau("_qsa_prepare_kernel", 1000, 100),
        _noyau("ampere_bf16_s16816gemm_bf16_128x64", 2000, 50),
    ]
    summary = prof.summarise(events, top=10)
    assert summary.span_us == 1050  # 2000 + 50 - 1000


def test_summarise_tri_et_part_des_familles():
    events = [
        _noyau("_qsa_prepare_kernel", 1000, 100),
        _noyau("ampere_bf16_s16816gemm_bf16_128x64", 2000, 10),
    ]
    summary = prof.summarise(events, top=10)
    assert [b.name for b in summary.families] == ["qsa_prepare", "dense_gemm"]
    assert [b.name for b in summary.top] == [
        "_qsa_prepare_kernel",
        "ampere_bf16_s16816gemm_bf16_128x64",
    ]
    assert sum(b.share for b in summary.families) == pytest.approx(1.0, abs=1e-9)
    assert summary.families[0].share == pytest.approx(100 / 110)
    assert summary.families[1].share == pytest.approx(10 / 110)


def test_summarise_appels_agreges_par_nom():
    events = [
        _noyau("zzz_unknown", 1000, 10),
        _noyau("zzz_unknown", 2000, 20),
    ]
    summary = prof.summarise(events, top=10)
    assert summary.kernels == 2
    assert len(summary.top) == 1
    assert summary.top[0].calls == 2
    assert summary.top[0].family == "other"
    assert summary.families[0].calls == 2
    assert summary.families[0].share == 1.0


def test_summarise_top_tronque():
    events = [
        _noyau("_qsa_prepare_kernel", 1000, 100),
        _noyau("ampere_bf16_s16816gemm_bf16_128x64", 2000, 10),
        _noyau("zzz_unknown", 3000, 1),
    ]
    summary = prof.summarise(events, top=2)
    assert len(summary.top) == 2
    assert summary.top[0].name == "_qsa_prepare_kernel"
    assert summary.top[1].name == "ampere_bf16_s16816gemm_bf16_128x64"


def test_summarise_sans_noyau():
    summary = prof.summarise([], top=10)
    assert summary.kernels == 0
    assert summary.total_us == 0
    assert summary.span_us == 0
    assert summary.families == []
    assert summary.top == []


def test_main_trace_valide_et_json(tmp_path, capsys):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps({"traceEvents": [_noyau("_qsa_prepare_kernel", 1000, 100)]})
    )
    sortie = tmp_path / "summary.json"
    code = prof.main([str(trace), "--json", str(sortie)])
    assert code == 0
    captured = capsys.readouterr()
    assert "GPU kernel time" in captured.out
    assert "qsa_prepare" in captured.out
    data = json.loads(sortie.read_text())
    assert {"total_us", "kernels", "span_us", "families", "top"} <= set(data)
    assert data["kernels"] == 1
    assert data["total_us"] == 100
    assert data["span_us"] == 100
    assert data["families"][0]["name"] == "qsa_prepare"
    assert data["top"][0]["name"] == "_qsa_prepare_kernel"


def test_main_sans_noyau(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "traceEvents": [
                    {"name": "cpu", "ts": 1, "dur": 1, "ph": "X", "cat": "cpu_op"}
                ]
            }
        )
    )
    assert prof.main([str(trace)]) == 1


def test_main_fichier_absent(tmp_path):
    assert prof.main([str(tmp_path / "absent.json")]) == 2
