"""Tests for E6 hash_control, bench_replay, job parsing, gen_charts, and plot_all."""

from __future__ import annotations

import http.server
import json
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from moe_ep import bench_replay, capture_text, generate, hash_control
from moe_ep.costs import CostModel


def test_parse_jobs_in_generate_and_capture():
    assert generate.parse_jobs(None, None, ["a.jsonl:out_a.jsonl", "b.jsonl:out_b.jsonl"]) == [
        (["a.jsonl"], "out_a.jsonl"),
        (["b.jsonl"], "out_b.jsonl"),
    ]
    assert capture_text.parse_jobs(None, None, ["a.jsonl:traces/a"]) == [
        ("a.jsonl", "traces/a")
    ]
    with pytest.raises(ValueError):
        generate.parse_jobs(None, None, ["no_colon"])
    with pytest.raises(ValueError):
        capture_text.parse_jobs(None, None, None)


def test_hash_control_zipf_exceeds_null_and_roundtrips_npy(tmp_path):
    table = hash_control.build_hash_table(
        vocab_size=256, num_layers=2, num_experts=16, top_k=2, seed=0
    )
    assert table.shape == (256, 2, 2)
    npy = tmp_path / "tid2eid.npy"
    np.save(npy, table)
    loaded = hash_control.load_table(npy)
    assert np.array_equal(loaded, table)

    rng = np.random.default_rng(0)
    # Zipfian token stream -> strong token-frequency skew under deterministic hashing
    tokens = np.clip(rng.zipf(1.6, 800) - 1, 0, 255).astype(np.int32)
    meta = pd.DataFrame({"sample_id": np.repeat(np.arange(16), 50)})
    tr = hash_control.route_tokens(tokens, loaded, meta, num_experts=16)
    res = hash_control.evaluate_hash_traces(
        {"chat": tr}, gpus=2, cost=CostModel(0.0, 0.0, 1.0), tokens_per_step=100
    )
    assert res["skew"][0]["skew_median"] > res["skew"][0]["null_mean"]
    assert res["stability"][0]["spearman"] > 0.7


def test_bench_replay_against_mock_sse_server(tmp_path):
    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(length)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            chunks = [
                {"choices": [{"delta": {"content": "hello"}}]},
                {"choices": [{"delta": {"content": " world"}}]},
                {"choices": [], "usage": {"completion_tokens": 2}},
            ]
            for c in chunks:
                self.wfile.write(f"data: {json.dumps(c)}\n\n".encode("utf-8"))
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def log_message(self, *args):
            pass

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        samples = tmp_path / "s.jsonl"
        samples.write_text(
            "\n".join(json.dumps({"prompt": f"q{i}"}) for i in range(4)) + "\n"
        )
        prompts = bench_replay.load_prompts(samples, 4)
        stats = bench_replay.run_replay(
            f"http://127.0.0.1:{port}/v1/chat/completions",
            "qwen36",
            prompts,
            max_tokens=8,
            max_concurrency=2,
        )
        assert stats["succeeded"] == 4
        assert stats["errors"] == 0
        assert stats["output_token_throughput"] > 0
        rep = bench_replay.format_report(stats)
        assert "Output token throughput" in rep
        assert "Mean TPOT" in rep
    finally:
        srv.shutdown()
        srv.server_close()


def test_gen_charts_includes_dense_heatmap_and_plot_all(tmp_path):
    repo = Path(__file__).resolve().parent.parent
    # 1. gen_charts: 1 per type -> 4 images (line, bar, scatter, heatmap)
    vis_dir = tmp_path / "vis"
    subprocess.run(
        [sys.executable, str(repo / "scripts/gen_charts.py"), "--out", str(vis_dir), "--per-type", "1"],
        check=True,
    )
    csv_df = pd.read_csv(vis_dir / "charts.csv")
    assert set(csv_df["chart_type"]) == {"line", "bar", "scatter", "heatmap"}
    assert len(csv_df) == 4
    for p in csv_df["path"]:
        assert Path(p).exists()

    # 2. plot_all on minimal synthetic analysis outputs
    an_dir = tmp_path / "analysis"
    an_dir.mkdir()
    pd.DataFrame(
        [{"domain": "chat", "subset": "all", "skew_median": 2.1, "skew_ci_lo": 1.9, "skew_ci_hi": 2.3, "null_mean": 1.05, "null_p99": 1.06}]
    ).to_csv(an_dir / "e1_skew.csv", index=False)
    pd.DataFrame(
        [{"fit": "chat", "eval": "chat", "recovery_mean": 0.42}]
    ).to_csv(an_dir / "e3_transfer.csv", index=False)
    pd.DataFrame(
        [
            {"tokens_per_step": 1, "linear": 2.4, "fitted": 2.3, "null_mean": 2.3},
            {"tokens_per_step": 2048, "linear": 1.25, "fitted": 1.12, "null_mean": 1.08},
        ]
    ).to_csv(an_dir / "e4_regimes.csv", index=False)
    pd.DataFrame(
        [{"link": "nvlink_400gbps", "breakeven_steps": 18.0}, {"link": "pcie4_32gbps", "breakeven_steps": 180.0}]
    ).to_csv(an_dir / "e5_breakeven.csv", index=False)
    (an_dir / "analysis.json").write_text(
        json.dumps(
            {
                "e8": {
                    "text_skew_median": 1.9,
                    "image_skew_median": 3.2,
                    "within_image_skew_median": 9.4,
                    "by_chart_type": {
                        "line": {"within_image_skew_median": 10.1},
                        "heatmap": {"within_image_skew_median": 7.8},
                    },
                }
            }
        )
    )
    fig_dir = tmp_path / "figs"
    subprocess.run(
        [sys.executable, str(repo / "scripts/plot_all.py"), "--analysis", str(an_dir), "--out", str(fig_dir)],
        check=True,
    )
    for name in (
        "e1_skew_vs_null.png",
        "e3_transfer_matrix.png",
        "e4_imbalance_vs_batch.png",
        "e5_breakeven.png",
        "e8_within_vs_across.png",
    ):
        f = fig_dir / name
        assert f.exists() and f.stat().st_size > 1000
