"""Config loading and checks: limits, A > B, unknown names, YAML rules, the protocol files, configs as values."""
import math
import re

import pytest
import yaml

from dscgen import MUTATORS, Config, ConfigError, load
from dscgen import config as config_module
from dscgen._bench import PROTOCOL
from dscgen.config import protocol_files, protocol_text, read_yaml
from dscgen.mutator import Mutator, check_columns
from dscgen.params import Choice, FloatRange, IntRange, Subset, Words

from .helpers import with_test_mutators


def test_registry_and_mutator_filenames():
    assert [m.number for m in MUTATORS.values()] == list(range(1, 124))
    stems = {f"{m.number:03d}-{key}" for key, m in MUTATORS.items()}
    for folder, suffix in (("docs", ".md"), ("protocol", ".yaml")):
        directory = PROTOCOL.parent.parent / folder / "mutators"
        assert {p.name for p in directory.iterdir() if p.is_file()} == {stem + suffix for stem in stems}


def test_protocol_files_list_every_mutator_off():
    files = protocol_files()
    assert [m.key for m, _ in files] == list(MUTATORS)
    for m, path in files:
        assert path.name == f"{m.number:03d}-{m.key}.yaml"
        (key, section), = read_yaml(path).items()
        assert key == m.key and section["on"] is False and section["p"] == 1
        assert set(section) == {"on", "p", *m.params}
    assert set(read_yaml(PROTOCOL)) == {"base", "words"}
    assert load().on_keys() == []


def test_protocol_text_is_the_loaded_protocol():
    text = protocol_text()
    assert Config.from_dict(yaml.load(text, Loader=config_module._Loader)).to_dict() == load().to_dict()
    for _, path in protocol_files():  # comments, which give the sources, are kept
        first_comment = next(line for line in path.read_text(encoding="utf-8").splitlines() if "#" in line)
        assert first_comment.strip() in text


def test_a_misnamed_protocol_file_is_rejected(tmp_path, monkeypatch):
    for m, path in protocol_files():
        (tmp_path / path.name).write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    before = load().to_dict()
    monkeypatch.setattr(config_module, "PROTOCOL_MUTATORS", tmp_path)
    assert load().to_dict() == before  # the copies load as the protocol
    (tmp_path / "999-no-such-item.yaml").write_text("no-such-item:\n  on: false\n  p: 1\n", encoding="utf-8")
    with pytest.raises(ConfigError, match="expected NNN-key.yaml"):
        load()


@pytest.mark.parametrize("param, value, message", [
    (FloatRange(lo=0, hi=1, lo_open=True, hi_open=True), [0, 0.5], "below the limit"),
    (FloatRange(lo=0, hi=1, lo_open=True, hi_open=True), [0.5, 1], "above the limit"),
    (FloatRange(lo=0, hi=1), [0.7, 0.2], "A = 0.7 > B = 0.2"),
    (FloatRange(lo=0), ["a", 1], "not a finite number"),
    (FloatRange(), [float("nan"), 1], "not a finite number"),
    (FloatRange(), [0, float("inf")], "not a finite number"),
    (FloatRange(), float("-inf"), "not a finite number"),
    (FloatRange(lo=0), [1, 2, 3], "expected [A, B]"),
    (IntRange(lo=1, hi=100), [0, 50], "below the limit"),
    (IntRange(lo=1, hi=100), [5, 101], "above the limit"),
    (IntRange(lo=1, hi=100), [5, 7.5], "not an integer"),
    (IntRange(lo=1, hi=100), [9, 3], "A = 9 > B = 3"),
    (IntRange(lo=0, check=lambda a, b: None if b >= 1 else "B must be at least 1"), [0, 0], "B must be at least 1"),
    (Choice(("a", "b")), ["c"], "not among the options"),
    (Choice(("a", "b")), [], "non-empty list"),
    (Choice((0, 1)), [True], "not options"),
    (Subset(("a", "b")), ["a", "z"], "not among the options"),
    (Subset(("a", "b")), [False], "not options"),
    (Words(min_len=3), ["x", "y"], "at least 3 words"),
    (Words(), ["x", "x"], "repeats a word"),
])
def test_bad_values_are_rejected(param, value, message):
    with pytest.raises(ConfigError, match=message.replace("[", r"\[")):
        param.validate(value, "item.param")


def test_good_values_are_normalized():
    assert FloatRange(lo=0).validate(2, "w") == [2.0, 2.0]
    assert IntRange(lo=0).validate([1, 3], "w") == [1, 3]
    assert Choice(("a", "b", "c")).validate(["c", "a"], "w") == ["a", "c"]  # the item's order
    assert Choice(("a", "b")).validate("b", "w") == ["b"]


def test_yaml_numbers_and_booleans(tmp_path):
    f = tmp_path / "x.yaml"
    f.write_text("a: 010\nb: 0x10\nc: 1:30\nd: 1_000\ne: 2.5e-3\nf: .inf\ng: on\nh: no\ni: true\nj: -7\nk: .5\n",
                 encoding="utf-8")
    d = read_yaml(f)
    assert d == {"a": 10, "b": "0x10", "c": "1:30", "d": "1_000", "e": 0.0025, "f": math.inf, "g": "on", "h": "no",
                 "i": True, "j": -7, "k": 0.5}
    assert type(d["a"]) is int and type(d["e"]) is float
    with with_test_mutators() as cfg:
        with pytest.raises(ConfigError, match="not an integer"):
            cfg.set("test-int", k=["0x10", 20])


def test_mutator_settings_are_checked():
    with with_test_mutators() as cfg:
        with pytest.raises(ConfigError, match=r"test-int.k: B = 120 is above the limit"):
            cfg.set("test-int", k=[1, 120])
        with pytest.raises(ConfigError, match="A = 0.6 > B = 0.3"):
            cfg.set("test-float", x=[0.6, 0.3])
        with pytest.raises(ConfigError, match="unknown settings"):
            cfg.set("test-int", quality=[1, 2])
        with pytest.raises(ConfigError, match="expected true or false"):
            cfg.set("test-int", on="yes")
        with pytest.raises(ConfigError, match="share from 0 to 1"):
            cfg.set("test-int", p=1.5)
        with pytest.raises(ConfigError, match="unknown mutator"):
            cfg.set("no-such-item", on=True)
        with pytest.raises(ConfigError, match="not in this config"):
            cfg.only(["no-such-item"])
        with pytest.raises(ConfigError, match="expected a mapping"):
            cfg.update({"mutators": ["test-int"]})
        with pytest.raises(ConfigError, match="expected a mapping"):
            cfg.update({"base": ["noise"]})
        with pytest.raises(ConfigError, match="expected a mapping"):
            cfg.update(["base"])
        with pytest.raises(ConfigError, match="expected a mapping"):
            cfg.update({"mutators": {"test-int": [1, 2]}})


def test_configs_are_values():
    with with_test_mutators() as cfg:
        before = cfg.to_dict()
        on = cfg.only(["test-int"])
        tuned = on.set("test-int", k=[3, 4], p=0.5)
        assert cfg.to_dict() == before and on.mutators["test-int"]["k"] == [1, 50]
        assert tuned.on_keys() == ["test-int"] and tuned.mutators["test-int"] == {"on": True, "p": 0.5, "k": [3, 4]}
        with pytest.raises(ConfigError):
            cfg.update({"mutators": {"test-int": {"k": [2, 3]}, "test-float": {"x": [2, 3]}}})
        assert cfg.to_dict() == before
        assert cfg.set("test-int", k=[5, 6]).on_keys() == []  # setting a parameter does not turn the mutator on


def test_get_and_check():
    with with_test_mutators() as cfg:
        got = cfg.get("test-int")
        assert got["on"] is False and got["params"]["k"] == {"value": [1, 50], "domain": IntRange(lo=1, hi=100)
                                                             .describe()}
        assert cfg.get("base")["style"]["value"] == ["plain", "printout", "report"]
        text = cfg.only(["test-int"]).set("test-int", p=0).check()
        assert "9002 test-int (image), p = 0  NEVER APPLIED" in text and "k = [1, 50]" in text
        assert "the base plot" in cfg.check()
        assert "WARNING: k up to 95" in cfg.only(["test-int"]).set("test-int", k=[1, 95]).check()
        assert "WARNING" not in cfg.only(["test-int"]).check()


def test_check_ignores_zero_probability_rules_and_dependencies():
    cfg = load().only(["event-number", "event-gap"]).set("event-number", count=8, p=0.25)
    cfg = cfg.set("event-gap", share=0.9, p=0.1)
    text = cfg.check()
    assert text.count("WARNING:") == 2 and "seven or more events" in text and "cannot overlap" in text
    for key in cfg.on_keys():
        assert "WARNING:" not in cfg.set(key, p=0).check()

    # A disabled width leaves the base 100 K window available, never the configured 400 K window.
    cfg = cfg.only(["range-place", "range-width"]).set("range-width", width=400, p=0)
    assert "WARNING:" not in cfg.set("range-place", middle=-150).check()
    assert "windows up to 100 K wide" in cfg.set("range-place", middle=-250).check()
    assert "windows up to 400 K wide" in cfg.set("range-place", middle=-150).set("range-width", p=0.1).check()


def test_check_counts_only_possible_event_marks_and_preserves_settings():
    marks = ["event-temperature", "event-heat", "event-word", "event-letter", "event-arrow"]
    cfg = load().only(marks).set("event-temperature", p=0).set("event-word", p=0).set("event-heat", p=0.01)
    before = cfg.to_dict()
    text = cfg.check()
    assert text == cfg.check() and cfg.to_dict() == before and cfg.on_keys() == marks
    lines = text.splitlines()
    assert [line for line in lines[1:] if not line.startswith(" ")] == [
        "79 event-temperature (draw), p = 0  NEVER APPLIED", "80 event-heat (draw), p = 0.01",
        "81 event-word (draw), p = 0  NEVER APPLIED", "82 event-letter (draw), p = 1", "83 event-arrow (draw), p = 1"]
    for key in marks:
        for name, param in cfg.get(key)["params"].items():
            assert f"  {name} = {param['value']}: {param['domain']}" in lines
    (warning,) = [line for line in lines if "WARNING:" in line]
    assert "3 of items 79-83 may apply together (event-heat, event-letter, event-arrow)" in warning
    assert "canvas" in warning and "PlotFailed" in warning and "check(sample=..., first_seed=...)" in warning
    assert not re.search(r"\d+ of \d+|\d+%", warning)
    assert "WARNING:" not in cfg.set("event-heat", p=0).check()


def test_check_keeps_identical_messages_from_different_warning_functions(monkeypatch):
    cfg = load().only(["event-temperature", "event-heat", "event-word"])
    (message,) = MUTATORS["event-heat"].warn(cfg.mutators["event-heat"].copy(), cfg)
    other = Mutator(9101, "other", "draw", {}, lambda s, m: None, warn=lambda s, cfg: [message])
    monkeypatch.setitem(MUTATORS, other.key, other)
    cfg = cfg.set(other.key, on=True, p=0.25)
    assert cfg.check().count(f"WARNING: {message}") == 2  # one shared by three marks and one independent


def test_base_knobs_are_checked():
    with pytest.raises(ConfigError, match="not among the levels"):
        load().set("base", style=["plain", "fancy"])
    with pytest.raises(ConfigError, match="unknown knob"):
        load().set("base", colour=["red"])
    assert load().set("base", noise="low").base["noise"] == ["low"]


def test_yaml_files_overlay_the_protocol(tmp_path):
    with with_test_mutators() as cfg:
        (tmp_path / "set.yaml").write_text("mutators:\n  test-int:\n    on: true\n    k: [7, 9]\n"
                                           "  test-words:\n    word: [no, '010']\nbase:\n  units: K_Wg\n",
                                           encoding="utf-8")
        cfg = cfg.update(read_yaml(tmp_path / "set.yaml"))
        assert cfg.mutators["test-int"] == {"on": True, "p": 1.0, "k": [7, 9]}
        assert cfg.mutators["test-words"]["word"] == ["no", "010"] and cfg.base["units"] == ["K_Wg"]
        cfg.save(tmp_path / "saved.yaml")
        plain = yaml.safe_load((tmp_path / "saved.yaml").read_text(encoding="utf-8"))  # any YAML reader
        assert plain["mutators"]["test-int"]["on"] is True and "on" in plain["mutators"]["test-int"]
        assert plain["mutators"]["test-words"]["word"] == ["no", "010"]
        assert Config.from_dict(read_yaml(tmp_path / "saved.yaml")).to_dict() == cfg.to_dict()


def test_a_label_column_is_declared_once():
    a = Mutator(9101, "a", "draw", {}, lambda s, m: None, columns=("x",))
    b = Mutator(9102, "b", "draw", {}, lambda s, m: None, columns=("x",))
    core = Mutator(9103, "c", "draw", {}, lambda s, m: None, columns=("peak_C",))
    check_columns([a])
    with pytest.raises(ImportError, match="'x' of b is already declared by a"):
        check_columns([a, b])
    with pytest.raises(ImportError, match="already declared by the core"):
        check_columns([core])


def test_every_mutator_has_its_doc_file():
    """docs/mutators/NNN-key.md: a title line with number, key and name, then one or two short paragraphs."""
    docs = PROTOCOL.parent.parent / "docs" / "mutators"
    for m in MUTATORS.values():
        title, _, body = (docs / f"{m.number:03d}-{m.key}.md").read_text(encoding="utf-8").strip().partition("\n")
        assert title.startswith(f"# {m.number} `{m.key}`: "), m.key
        paragraphs = [p for p in body.split("\n\n") if p.strip()]
        assert 1 <= len(paragraphs) <= 2, m.key
        assert all(f"`{name}`" in paragraphs[0] for name in m.params), (m.key, "name every parameter")


def test_shared_word_lists(tmp_path):
    cfg = load()
    substances = cfg.words["substances"]
    assert len(substances) >= 20 and len(set(substances)) == len(substances)
    (tmp_path / "set.yaml").write_text("words:\n  substances: [PET, PLA]\n", encoding="utf-8")
    assert load(tmp_path / "set.yaml").words["substances"] == ["PET", "PLA"]
    with pytest.raises(ConfigError, match="repeats a word"):
        cfg.update({"words": {"substances": ["PET", "PET"]}})
    with pytest.raises(ConfigError, match="expected a mapping"):
        cfg.update({"words": ["PET"]})
    cfg.save(tmp_path / "saved.yaml")
    assert Config.from_dict(read_yaml(tmp_path / "saved.yaml")).words == cfg.words


def test_check_with_a_dry_run():
    with with_test_mutators() as cfg:
        text = cfg.only(["test-fail"]).check(sample=4, first_seed=5)  # seed 7 fails
        assert "dry run: 4 plots from seed 5: 1 skipped by PlotFailed (25%)" in text and "ms per plot" in text
        assert "for example seed 7: this plot cannot be made" in text
        assert "0 skipped by PlotFailed (0%)" in cfg.check(sample=2)
        assert "dry run" not in cfg.check()
        with pytest.raises(ZeroDivisionError):  # other errors stop the dry run
            cfg.only(["test-bug"]).check(sample=3, first_seed=5)


def test_check_runs_the_original_config_with_zero_probability(monkeypatch):
    from types import SimpleNamespace

    cfg = load().only(["axis-line-place", "y-offset"]).set("y-offset", p=0)
    before = cfg.to_dict()
    seeds = []

    def observe(config, seed, *, strict):
        assert strict is False
        assert config.to_dict() == before
        seeds.append(seed)
        return SimpleNamespace(layout_warnings=[])

    monkeypatch.setattr("dscgen.pipeline.make_plot", observe)
    text = cfg.check(sample=2, first_seed=11)
    assert seeds == [11, 12] and cfg.to_dict() == before
    assert "NEVER APPLIED" in text and "WARNING:" not in text
    assert "dry run: 2 plots from seed 11: 0 skipped by PlotFailed (0%)" in text
