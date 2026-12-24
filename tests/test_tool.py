import json
import signal
import socket
import subprocess
import sys
import time
import tomllib
from pathlib import Path

import pytest

from kvdrift import report
from kvdrift.cli import DEFAULTS, main
from kvdrift.client import first_token_probability, score
from kvdrift.prompts import questions
from kvdrift.server import cause, evidence

STUB = Path(__file__).with_name("stub_server.py")


def make(**kw):
    args = dict(seed=0, length=4096, facts=30, filler=30, docs=2, per_doc=3,
                tasks=("one", "list"))
    return questions(**(args | kw))


def test_prompts_are_reproducible_and_seeded():
    assert make() == make()
    assert make()[0].digest != make(seed=1)[0].digest


def test_each_answer_is_in_its_document_once():
    for q in make():
        document = q.prompt.split("Question:")[0]
        for key, answer in zip(q.keys, q.answers):
            assert document.count(f"number for {key} is {answer}.") == 1


def test_questions_share_the_document_prefix():
    a, b = [q.prompt.split("Question:")[0] for q in make() if q.doc == 0][:2]
    assert a == b


def test_scoring():
    one = make(tasks=("one",))[0]
    n = one.answers[0]
    assert score(one, f" {n}.") == [True]
    assert score(one, f" {int(n):,}") == [True]
    assert score(one, f" {n}0") == [False]
    assert score(one, " unknown") == [False]
    many = make(tasks=("list",))[0]
    k, v = many.keys, many.answers
    text = f" {v[0]}.\nThe magic number for {k[1]} is {v[2]}.\nThe magic number for {k[2]} is {v[2]}."
    assert score(many, text) == [True, False, True, False, False]


def test_first_token_probability_reads_both_log_formats():
    openai = {"logprobs": {"tokens": [" ", "48"],
                           "top_logprobs": [{" ": 0.0}, {"48": -0.7, "9": -1.0}]}}
    llama = {"logprobs": {"content": [
        {"token": " 4", "top_logprobs": [{"token": " 4", "logprob": -0.7}]}]}}
    assert first_token_probability("4821", openai) == pytest.approx(0.4966, abs=1e-3)
    assert first_token_probability("4821", llama) == pytest.approx(0.4966, abs=1e-3)
    assert first_token_probability("4821", {}) is None


@pytest.fixture
def port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def config(tmp_path, port, *variants, lengths=(4096,)):
    text = (f'lengths = {list(lengths)}\ndocs = 12\nper_doc = 6\n[server]\n'
            f'base_url = "http://127.0.0.1:{port}"\nstartup_timeout = 20\n')
    for name, *extra in variants:
        command = [sys.executable, str(STUB), "--port", str(port), *extra]
        text += f"[[variant]]\nname = {json.dumps(name)}\ncommand = {json.dumps(command)}\n"
    path = tmp_path / "c.toml"
    path.write_text(text)
    return ["sweep", str(path), "-o", str(tmp_path / "out")]


def test_sweep_flags_a_bad_server_and_passes_a_good_one(tmp_path, port):
    code = main(config(tmp_path, port, ("base",), ("same",), ("bad", "--error-rate", "0.4")))
    assert code == 1
    result = json.loads((tmp_path / "out/report.json").read_text())
    assert {r["verdict"] for r in result["bad"]} == {"REGRESSION"}
    assert all(r["drop"] == 0 for r in result["same"])
    text = (tmp_path / "out/report.md").read_text()
    assert "attention backend: STUB" in text
    assert "decode_backend=STUB" in text  # logged only once questions arrive


def test_truncating_server_is_an_error(tmp_path, port):
    assert main(config(tmp_path, port, ("base", "--truncate", "2500"), ("b",))) == 3


def test_refuses_a_port_already_in_use(tmp_path, port, capsys):
    other = subprocess.Popen([sys.executable, str(STUB), "--port", str(port)],
                             stdout=subprocess.PIPE, text=True)
    try:
        other.stdout.readline()
        time.sleep(0.5)
        assert main(config(tmp_path, port, ("a",), ("b",))) == 3
        assert "already answers" in capsys.readouterr().err
        assert other.poll() is None, "must not stop a server it did not start"
    finally:
        other.kill()


def test_server_that_dies_is_reported(tmp_path, port, capsys):
    assert main(config(tmp_path, port, ("a", "--nonsense"), ("b",))) == 3
    assert "exited with code" in capsys.readouterr().err


def test_compare_rejects_different_prompts():
    q = {"id": "one/1/0/0", "task": "one", "length": 1, "doc": 0, "digest": "x"}
    with pytest.raises(ValueError, match="differs"):
        report.compare([q], [q | {"digest": "y"}], max_drop=0.05, min_baseline=0.3,
                       confidence=0.95)


def test_evidence_keeps_the_relevant_part_of_long_lines(tmp_path):
    log = tmp_path / "s.log"
    log.write_text("x" * 5000 + " kv_cache_dtype=fp8, " + "y" * 5000 + "\nunrelated\n")
    (line,) = evidence(log)
    assert "kv_cache_dtype=fp8" in line and len(line) <= 240


def test_one_failed_variant_keeps_the_other_results(tmp_path, port):
    args = config(tmp_path, port, ("base",), ("broken", "--nonsense"), ("same",))
    assert main(args) == 3
    assert list(json.loads((tmp_path / "out/report.json").read_text())) == ["same"]
    assert "broken: FAILED, not tested" in (tmp_path / "out/report.md").read_text()


def test_quick_checks_startup_without_judging(tmp_path, port):
    assert main([*config(tmp_path, port, ("a",), ("b", "--error-rate", "1")), "--quick"]) == 0
    assert main([*config(tmp_path, port, ("a",), ("b", "--nonsense")), "--quick"]) == 3


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signals")
@pytest.mark.parametrize("how", ["ctrl-c", "timeout"])
def test_giving_up_while_starting_stops_the_server(tmp_path, port, how):
    slow = tmp_path / "slow.py"
    slow.write_text("import time; print('loading weights', flush=True); time.sleep(99)")
    command = json.dumps([sys.executable, str(slow)])
    (tmp_path / "c.toml").write_text(
        f'[server]\nbase_url = "http://127.0.0.1:{port}"\n'
        f'startup_timeout = {60 if how == "ctrl-c" else 3}\n'
        + "".join(f'[[variant]]\nname = "{n}"\ncommand = {command}\n' for n in "ab"))
    tool = subprocess.Popen(
        [sys.executable, "-m", "kvdrift", "sweep", str(tmp_path / "c.toml"),
         "-o", str(tmp_path / "out")], stderr=subprocess.PIPE, text=True)
    if how == "ctrl-c":
        time.sleep(3)
        tool.send_signal(signal.SIGINT)
    err = tool.communicate(timeout=30)[1]
    assert "still starting" in err
    assert ("cancelled" if how == "ctrl-c" else "not ready after 3s") in err
    assert tool.returncode == (130 if how == "ctrl-c" else 3)
    assert subprocess.run(["pgrep", "-f", str(slow)], check=False).returncode == 1


def test_cause_skips_the_errors_that_only_point_elsewhere(tmp_path):
    log = tmp_path / "s.log"
    log.write_text(
        "(APIServer pid=1) WARNING 12-23 16:05:39 [a.py:1] errors like `OSError: x`\n"
        "(Worker pid=3) ERROR 12-23 16:06:12 [b.py:2] Traceback (most recent call last):\n"
        "(Worker pid=3) ERROR 12-23 16:06:12 [b.py:2] ValueError: Free memory is too low\n"
        "ValueError: Free memory is too low\n"
        "(EngineCore pid=2) ERROR 12-23 16:06:13 [c.py:3] Exception: WorkerProc failed. "
        "See stack trace for root cause.\n"
        "RuntimeError: Engine core initialization failed. See root cause above.\n")
    assert cause(log) == "ValueError: Free memory is too low"
    log.write_text("ValidationError: 1 error\n  Value error, KV space too small\n\nbye\n")
    assert cause(log) == "ValidationError: 1 error\n  Value error, KV space too small"
    log.write_text("no exception here\nSegmentation fault\n")
    assert "Segmentation fault" in cause(log)


def test_tuning_picks_the_hardest_setting_the_baseline_can_do(tmp_path, port):
    limits = ("--max-facts", "60", "--max-tokens", "9000")
    args = config(tmp_path, port, ("base", *limits), ("same", *limits),
                  ("bad", *limits, "--error-rate", "0.5"), lengths=(4096, 8192, 16384))
    assert main(args) == 1
    header, records = report.load(tmp_path / "out/base.jsonl")
    plan = header["plan"]
    assert plan["facts"] == {"4096": 50, "8192": 50}
    assert plan["too_hard"] == [16384]
    assert {r["length"] for r in records} == {4096, 8192}
    # Longer documents get more filler, not more facts, and fill the length.
    for r in records:
        assert 0.9 * (r["length"] - 236) <= r["prompt_tokens"] <= r["length"]
    text = (tmp_path / "out/report.md").read_text()
    assert "50 at 4096 tokens, 50 at 8192 tokens" in text
    assert "Not tested, because the uncompressed model already fails there: 16384" in text
    rows = json.loads((tmp_path / "out/report.json").read_text())
    assert {r["verdict"] for r in rows["bad"]} == {"REGRESSION"}


def test_a_length_left_out_is_not_a_pass(tmp_path, port):
    limits = ("--max-tokens", "5000")
    args = config(tmp_path, port, ("base", *limits), ("same", *limits), lengths=(4096, 8192))
    path = tmp_path / "c.toml"
    path.write_text(path.read_text().replace("docs = 12\nper_doc = 6", "docs = 20\nper_doc = 12"))
    assert main(args) == 2
    rows = json.loads((tmp_path / "out/report.json").read_text())["same"]
    assert [r["length"] for r in rows] == [4096, 4096]


def test_a_hopeless_model_stops_early(tmp_path, port, capsys):
    args = config(tmp_path, port, ("base", "--max-tokens", "1"), ("same",))
    assert main(args) == 3
    assert "cannot do the test" in capsys.readouterr().err


def test_tuning_uses_other_documents_than_the_test():
    real = {q.digest for q in make()}
    assert real.isdisjoint(q.digest for q in make(seed=1_000_003))


def test_fixed_facts_that_do_not_fit_are_an_error(tmp_path, port, capsys):
    args = config(tmp_path, port, ("a",), ("b",))
    path = tmp_path / "c.toml"
    path.write_text("facts = 900\n" + path.read_text())
    assert main(args) == 3
    assert "do not fit" in capsys.readouterr().err


def test_a_weak_but_usable_baseline_is_still_tested(tmp_path, port, capsys):
    weak = ("--error-rate", "0.42")
    args = config(tmp_path, port, ("base", *weak), ("same", *weak),
                  ("bad", "--error-rate", "0.85"), lengths=(4096,))
    assert main([*args, "--lengths", "8192"]) == 1
    assert "weak baseline, using" in capsys.readouterr().err
    plan = report.load(tmp_path / "out/base.jsonl")[0]["plan"]
    assert list(plan["facts"]) == ["8192"] and plan["too_hard"] == []
    rows = json.loads((tmp_path / "out/report.json").read_text())
    assert "REGRESSION" in {r["verdict"] for r in rows["bad"]}
    assert all(r["drop"] == 0 for r in rows["same"])


def test_facts_are_not_repeated_until_all_were_asked():
    qs = [q for q in make(docs=1, per_doc=12, facts=12) if q.task == "one"]
    assert len({q.keys for q in qs}) == 12
    lists = [q for q in make(docs=1, per_doc=2, facts=12) if q.task == "list"]
    assert len({k for q in lists for k in q.keys}) == 10


def rows_for(loss, docs=30, per_doc=10):
    """Two lengths; the candidate loses a share of answers and some certainty."""
    base, cand = [], []
    for length in (1000, 2000):
        for doc in range(docs):
            for i in range(per_doc):
                r = {"id": f"one/{length}/{doc}/{i}", "task": "one", "length": length,
                     "doc": doc, "digest": "x", "text": "", "correct": [True],
                     "p_first": 0.8 + 0.001 * doc}
                wrong = (doc * 7 + i * 3 + length) % 100 < loss * 100
                base.append(r)
                cand.append(r | {"correct": [not wrong],
                                 "p_first": r["p_first"] - (0.02 + 0.0005 * (doc % 5) if loss else 0)})
    return report.compare(base, cand, max_drop=0.05, min_baseline=0.3, confidence=0.95)


def test_all_lengths_row_pools_documents():
    rows = {r["length"]: r for r in rows_for(0.03)}
    assert set(rows) == {1000, 2000, "all"}
    assert rows["all"]["docs"] == 60 and rows["all"]["n"] == 600
    assert rows["all"]["high"] - rows["all"]["low"] < rows[1000]["high"] - rows[1000]["low"]
    point, low, high = rows["all"]["p_drop"]
    assert 0.015 < low < point < high < 0.03


def test_a_small_real_loss_is_named_but_passes():
    (row,) = [r for r in rows_for(0.03, docs=100) if r["length"] == "all"]
    assert row["verdict"] == "SMALL LOSS" and row["low"] > 0
    assert report.exit_code([row["verdict"], "OK"]) == 0
    assert "SMALL LOSS" in report.table([row])


def test_shared_keeps_only_identical_questions():
    q = {"id": "one/1/0/0", "digest": "x"}
    other = {"id": "one/1/0/1", "digest": "y"}
    a, b = report.shared([q, other], [q, other | {"digest": "z"}])
    assert a == b == [q]
    with pytest.raises(ValueError, match="no question in common"):
        report.shared([q], [other])


@pytest.mark.parametrize("path", sorted(Path(__file__).parents[1].glob("configs/*.toml")),
                         ids=lambda p: p.stem)
def test_published_configs_are_valid(path):
    config = tomllib.loads(path.read_text(encoding="utf-8"))
    names = [v["name"] for v in config.pop("variant")]
    assert len(names) >= 2 and len(set(names)) == len(names)
    assert config.pop("server")["base_url"].startswith("http://127.0.0.1:")
    config.pop("model", None)
    assert set(config) <= set(DEFAULTS)
