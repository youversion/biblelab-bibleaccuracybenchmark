"""Adding a dimension to a finished run without disturbing the rest of it.

`--only-tracks` exists so a new dimension can be measured on already-published
runs without re-querying every model. That makes it the one code path that writes
to a published run, and it had no coverage at all — which is how both of its bugs
shipped: a crash on the first line it executed, and a silent re-dating of the run.
"""

from bible_bench.cli import _carry_forward, _stamp_completion

PRIOR = {
    "run_key": "v0.5-fast--m",
    "tracks": ["hallucination", "simple"],
    "items": [{"id": "s1"}, {"id": "s2"}],
    "hallucination_items": [{"id": "p1"}],
    "started_at": "2026-07-30T23:22:16+00:00",
    "finished_at": "2026-07-30T23:28:22+00:00",
    "published": True,
}


def patch(only, fresh=None):
    """A patch invocation's fresh manifest, before the merge."""
    m = {
        "run_key": "v0.5-fast--m",
        "tracks": sorted(only),
        "items": [], "hallucination_items": [],
        "started_at": "2026-08-03T19:00:00+00:00",
        "finished_at": None,
        "published": False,
    }
    m.update(fresh or {})
    return _carry_forward(m, PRIOR, set(only))


def test_untouched_dimensions_keep_their_items():
    """A theology patch resamples nothing, so an empty item list must be replaced
    by the stored one — not written through, which would leave the run claiming it
    tested no verses."""
    m = patch({"theology"})
    assert m["items"] == PRIOR["items"]
    assert m["hallucination_items"] == PRIOR["hallucination_items"]


def test_the_patched_dimension_keeps_its_fresh_items():
    """The converse: re-running a dimension must NOT inherit the old item list."""
    m = patch({"hallucination"}, fresh={"hallucination_items": [{"id": "p-new"}]})
    assert m["hallucination_items"] == [{"id": "p-new"}]
    assert m["items"] == PRIOR["items"], "the others still carry forward"


def test_the_track_list_gains_the_new_dimension_without_losing_the_old():
    m = patch({"theology"})
    assert m["tracks"] == ["hallucination", "simple", "theology"]


def test_a_patch_does_not_redate_the_run():
    """The site dates a run by finished_at. Stamping it with the patch time made
    one model claim a different test date from the nine it is ranked against,
    while its scores came from the same July sweep as theirs."""
    m = _stamp_completion(patch({"theology"}), {"theology"}, "2026-08-03T20:00:00+00:00")
    assert m["finished_at"] == PRIOR["finished_at"], "the run's own window is unchanged"
    assert m["patched_at"] == "2026-08-03T20:00:00+00:00", "the patch is still dated"


def test_a_full_run_closes_its_own_window():
    m = _stamp_completion({"finished_at": None}, set(), "2026-08-03T20:00:00+00:00")
    assert m["finished_at"] == "2026-08-03T20:00:00+00:00"
    assert "patched_at" not in m


def test_patching_an_unfinished_run_dates_it_normally():
    """No prior finish means there is no window to preserve — a run interrupted
    before it finished should not be left permanently undated."""
    m = patch({"theology"})
    m["finished_at"] = None
    m = _stamp_completion(m, {"theology"}, "2026-08-03T20:00:00+00:00")
    assert m["finished_at"] == "2026-08-03T20:00:00+00:00"
    assert "patched_at" not in m


def test_published_state_survives_the_patch():
    """Patching must not silently unpublish a live run — the leaderboard reads
    this flag, so flipping it would drop the model off the board."""
    assert patch({"theology"})["published"] is True


def test_patched_tracks_accumulate():
    """Which dimensions were added after the fact is provenance worth keeping."""
    m = _carry_forward(
        {"tracks": ["hallucination"], "items": [], "hallucination_items": []},
        {**PRIOR, "patched_tracks": ["theology"]},
        {"hallucination"},
    )
    assert m["patched_tracks"] == ["hallucination", "theology"]


def test_cmd_run_touches_no_argument_that_was_deleted():
    """Every `args.X` on the run path must exist on the parsed Namespace.

    Retiring a dimension deletes its CLI flag but easily leaves a reader behind,
    and the reader is reached before any model is called — so the run dies at
    once, having built the whole item set. It has happened twice: `args.goals`
    outlived the adversarial track, `args.topics` outlived the topical one, and
    the second survived a full green suite because nothing parses real argv and
    walks `cmd_run`. This is a static check on purpose: it needs no network, no
    keys and no model, which is why it can run in CI on every commit.
    """
    import inspect
    import re

    from bible_bench import cli

    args = cli.build_parser().parse_args(
        ["run", "--base-url", "http://x/v1", "--api-key-env", "K",
         "--model", "m", "--label", "L", "--local-dir", "d"]
    )
    referenced = set(re.findall(r"args\.([a-z_]+)", inspect.getsource(cli.cmd_run)))
    missing = sorted(a for a in referenced if not hasattr(args, a))
    assert not missing, f"cmd_run reads arguments the parser does not define: {missing}"


# --- Starting a new run on a subset of dimensions (--only-tracks --fresh) ---------

import pytest  # noqa: E402

from bible_bench.cli import RunSetupError, _prepare_run_dir  # noqa: E402
from bible_bench.results_store import LocalResultsStore  # noqa: E402

RUN_DIR = "runs/v0.6-fast--m"
RUN_KEY = "v0.6-fast--m"


def _store(tmp_path):
    return LocalResultsStore(tmp_path)


def test_fresh_subset_run_starts_with_no_existing_manifest(tmp_path):
    """No run stored yet: --fresh starts one, and orphaned files left without a
    manifest are wiped so the scoring pass cannot read them back."""
    store = _store(tmp_path)
    store.write_text(f"{RUN_DIR}/theology.jsonl", '{"item_id": "stale"}\n')
    patching = _prepare_run_dir(store, RUN_DIR, RUN_KEY,
                                {"simple", "hallucination"}, fresh=True)
    assert patching is False
    assert store.read_text(f"{RUN_DIR}/theology.jsonl") is None


def test_fresh_subset_run_replaces_a_failed_run_and_its_partial_theology(tmp_path):
    """A failed run leaves an unfinished manifest and a partial theology.jsonl.
    A fresh subset run must not inherit either: `_score_and_summarize` reads any
    theology.jsonl it finds, so a leftover would score a dimension never run."""
    store = _store(tmp_path)
    store.write_json(f"{RUN_DIR}/manifest.json",
                     {**PRIOR, "tracks": ["hallucination", "simple", "theology"],
                      "finished_at": None, "published": False})
    store.write_text(f"{RUN_DIR}/theology.jsonl", '{"item_id": "partial"}\n')
    store.write_text(f"{RUN_DIR}/responses.jsonl", '{"item_id": "s1"}\n')
    assert _prepare_run_dir(store, RUN_DIR, RUN_KEY,
                            {"simple", "hallucination"}, fresh=True) is False
    assert store.read_json(f"{RUN_DIR}/manifest.json") is None
    assert store.read_text(f"{RUN_DIR}/theology.jsonl") is None
    assert store.read_text(f"{RUN_DIR}/responses.jsonl") is None


def test_patching_without_a_run_still_fails_loudly(tmp_path):
    """Unchanged: --only-tracks alone never creates a run. A mistyped model id
    must be an error, not a new one-dimension run."""
    with pytest.raises(RunSetupError, match="No existing run at v0.6-fast--m to patch"):
        _prepare_run_dir(_store(tmp_path), RUN_DIR, RUN_KEY, {"theology"}, fresh=False)


def test_patching_an_existing_run_leaves_its_files_alone(tmp_path):
    """Unchanged: a patch keeps every stored record of the other dimensions."""
    store = _store(tmp_path)
    store.write_json(f"{RUN_DIR}/manifest.json", PRIOR)
    store.write_text(f"{RUN_DIR}/items.jsonl", '{"item_id": "s1"}\n')
    assert _prepare_run_dir(store, RUN_DIR, RUN_KEY, {"theology"}, fresh=False) is True
    assert store.read_json(f"{RUN_DIR}/manifest.json") == PRIOR
    assert store.read_text(f"{RUN_DIR}/items.jsonl") == '{"item_id": "s1"}\n'


def test_fresh_without_only_tracks_is_rejected(tmp_path):
    with pytest.raises(RunSetupError, match="--fresh only applies with --only-tracks"):
        _prepare_run_dir(_store(tmp_path), RUN_DIR, RUN_KEY, set(), fresh=True)


def test_a_full_run_still_clears_the_directory(tmp_path):
    store = _store(tmp_path)
    store.write_json(f"{RUN_DIR}/manifest.json", PRIOR)
    assert _prepare_run_dir(store, RUN_DIR, RUN_KEY, set(), fresh=False) is False
    assert store.read_json(f"{RUN_DIR}/manifest.json") is None


def test_theology_patched_onto_a_fresh_subset_run(tmp_path):
    """The whole lifecycle: a fresh simple+hallucination run, finished, then
    `--only-tracks theology` adds the third dimension. The fresh run's manifest
    names only what it ran; the patch adds theology without re-dating or
    resampling the others."""
    fresh_run = {
        "run_key": RUN_KEY, "tracks": ["hallucination", "simple"], "theology": None,
        "items": [{"id": "s1"}], "hallucination_items": [{"id": "p1"}],
        "started_at": "2026-12-03T20:00:00+00:00", "finished_at": None, "published": False,
    }
    _stamp_completion(fresh_run, set(), "2026-12-03T20:30:00+00:00")
    assert fresh_run["tracks"] == ["hallucination", "simple"]
    assert fresh_run["finished_at"] == "2026-12-03T20:30:00+00:00"
    assert "patched_at" not in fresh_run

    store = _store(tmp_path)
    store.write_json(f"{RUN_DIR}/manifest.json", fresh_run)
    assert _prepare_run_dir(store, RUN_DIR, RUN_KEY, {"theology"}, fresh=False) is True

    theo = {"creed": "nicene", "items": [{"item_id": "t1"}]}
    patch_manifest = {
        "run_key": RUN_KEY, "tracks": ["theology"], "theology": theo,
        "items": [], "hallucination_items": [],
        "started_at": "2026-12-04T15:00:00+00:00", "finished_at": None, "published": False,
    }
    m = _carry_forward(patch_manifest, store.read_json(f"{RUN_DIR}/manifest.json"),
                       {"theology"})
    m = _stamp_completion(m, {"theology"}, "2026-12-04T15:30:00+00:00")
    assert m["tracks"] == ["hallucination", "simple", "theology"]
    assert m["items"] == [{"id": "s1"}]
    assert m["hallucination_items"] == [{"id": "p1"}]
    assert m["theology"] == theo
    assert m["started_at"] == "2026-12-03T20:00:00+00:00"
    assert m["finished_at"] == "2026-12-03T20:30:00+00:00"
    assert m["patched_at"] == "2026-12-04T15:30:00+00:00"
    assert m["patched_tracks"] == ["theology"]
