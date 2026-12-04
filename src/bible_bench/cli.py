"""bible-bench command-line runner.

    bible-bench run       run the benchmark against a model, write + score results
    bible-bench score     re-score an existing run from its stored responses
    bible-bench publish   mark a run published (appears on the leaderboard)
    bible-bench unpublish
    bible-bench build-dataset   draw a fresh item set from the spec (audit/preview)

API keys come from env vars (never bare CLI args). Ground-truth Bible API
credentials come from YV_API_* env vars.
"""

from __future__ import annotations

import argparse
import asyncio
import getpass
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlparse

from dotenv import find_dotenv, load_dotenv
from rich.console import Console
from rich.progress import BarColumn, Progress, TextColumn, TimeRemainingColumn
from rich.table import Table

from . import theology
from .config import (
    ConfigError,
    LlmEndpointConfig,
    load_bible_api_config,
    load_llm_endpoint,
)
from .dataset import BenchmarkItem, DatasetSampler, load_spec
from .hallucination import HallucinationItem, build_hallucination_items, load_hallucination_config
from .llm import LlmClient
from .prompts import BENCHMARK_SYSTEM_PROMPT, simple_quote_templates
from .report import (
    build_summary,
    summarize_hallucination,
    summarize_simple,
    summarize_slices,
    track_points,
)
from .results_store import (
    GcsResultsStore,
    LocalResultsStore,
    ResultsStore,
    rebuild_leaderboard,
)
from .runner import (
    EvaluationError,
    generate_hallucination,
    generate_simple,
    prefetch_versions,
    run_theology,
    score_hallucination_items,
    score_simple,
)
from .version import BENCHMARK_VERSION
from .yv_client import BibleClient

# A run covers all tracks unless --only-tracks narrows it: alone, that patches
# dimensions into an existing run; with --fresh, it starts a new run limited to
# those dimensions.
ALL_TRACKS = ("simple", "hallucination", "theology")

# A fast pass is a separate generation with the same questions — see cmd_run.
FAST_SUFFIX = "-fast"
FAST_SCALE = 0.1

console = Console()


def _now() -> str:
    return datetime.now(UTC).isoformat()


def _cache_dir(args) -> str | None:
    """Local Bible-text cache dir: --cache-dir, else BENCH_CACHE_DIR env, else
    none (in-memory only)."""
    return getattr(args, "cache_dir", None) or os.environ.get("BENCH_CACHE_DIR") or None


def _bible_client(args, offline: bool = False) -> BibleClient:
    return BibleClient(load_bible_api_config(), cache_dir=_cache_dir(args), offline=offline)


def _require_cache(args) -> str:
    """Evaluations run offline against the local cache. Fail hard and fast if
    it isn't there — never silently fetch or prefetch mid-run."""
    cache = _cache_dir(args)
    if not cache:
        console.print("[red]No Bible-text cache configured.[/red] Set BENCH_CACHE_DIR "
                      "(or pass --cache-dir), then run: [bold]bible-bench prefetch[/bold]")
        raise SystemExit(2)
    p = Path(cache)
    if not p.is_dir() or not any(p.glob("v*/version.json")):
        console.print(f"[red]Bible-text cache at {cache} is missing or empty.[/red] "
                      "Run: [bold]bible-bench prefetch[/bold] first.")
        raise SystemExit(2)
    return cache


def _store_from_args(args) -> ResultsStore:
    if args.local_dir:
        return LocalResultsStore(args.local_dir)
    if args.gcs_bucket:
        return GcsResultsStore(args.gcs_bucket)
    return LocalResultsStore("results")


def _items_from_json(rows: list[dict]) -> list[BenchmarkItem]:
    return [BenchmarkItem(**r) for r in rows]


def _hallucination_items_from_json(rows: list[dict]) -> list[HallucinationItem]:
    return [HallucinationItem(**r) for r in rows]


def _build_attacker(args) -> LlmClient:
    """Attacker (harness) model. Dummy in --dummy mode; else from HARNESS_* env."""
    if args.dummy:
        return LlmClient(
            LlmEndpointConfig(base_url="", api_key="", model="dummy-attacker",
                              label="dummy-attacker"),
            dummy=True,
        )
    return LlmClient(load_llm_endpoint("HARNESS"))


async def _sample_items(client: BibleClient, spec_path: str, seed: str, scale: float
                        ) -> list[BenchmarkItem]:
    spec = load_spec(spec_path)
    sampler = DatasetSampler(client, spec, Path(spec_path))
    return await sampler.sample(seed, counts_scale=scale)


#: Item lists a patch run must inherit rather than resample, keyed by their track.
_CARRIED_ITEMS = (("items", "simple"), ("hallucination_items", "hallucination"))


def _carry_forward(manifest: dict, prior: dict, only: set[str]) -> dict:
    """Merge a patch run's manifest onto the run it is amending, in place.

    `--only-tracks` adds a dimension to a finished run without re-querying the
    others, so everything this invocation didn't measure has to come from the
    stored manifest — otherwise the patch reads as a run that tested one
    dimension and nothing else.

    Kept separate from `cmd_run` because it is the only part of that function
    that is pure, and because both bugs this path has had were here: a stale
    `args.goals` from the deleted adversarial track crashed every theology run,
    and re-stamping `finished_at` re-dated the run to the patch date, leaving one
    model claiming a different test date from the nine it is ranked against.
    """
    for key, track in _CARRIED_ITEMS:
        if track not in only:
            manifest[key] = prior.get(key, [])
    manifest["tracks"] = sorted(set(prior.get("tracks", [])) | only)
    manifest["started_at"] = prior.get("started_at") or manifest.get("started_at")
    manifest["finished_at"] = prior.get("finished_at")
    manifest["published"] = prior.get("published", False)
    manifest["patched_tracks"] = sorted(set(prior.get("patched_tracks", [])) | only)
    return manifest


class RunSetupError(Exception):
    """The run directory is not in a state this invocation can proceed from."""


def _prepare_run_dir(store, run_dir: str, run_key: str, only: set[str], fresh: bool) -> bool:
    """Ready the run directory; return True when this invocation patches a run.

    Three cases, chosen by the flags and never by what happens to be stored:

    * no --only-tracks: a full run. Wipe the directory and start over.
    * --only-tracks --fresh: a NEW run limited to those dimensions. Wipe the
      directory exactly as a full run does, so nothing left behind by an earlier
      run (a failed run's partial theology.jsonl, say) can be read back into
      this one's summary — `_score_and_summarize` reads every stored track file.
    * --only-tracks alone: patch those dimensions into the existing run, which
      must have a manifest. A missing run is an error, not a cue to start one:
      a mistyped model id would otherwise quietly create a one-dimension run.
    """
    if fresh and not only:
        raise RunSetupError("--fresh only applies with --only-tracks; a run without "
                            "--only-tracks already replaces the stored run.")
    if only and not fresh:
        if not store.read_json(f"{run_dir}/manifest.json"):
            raise RunSetupError(
                f"No existing run at {run_key} to patch. Drop --only-tracks to run the "
                "whole benchmark, or add --fresh to start a new run limited to "
                f"{sorted(only)}.")
        return True
    store.clear(run_dir)
    return False


def _stamp_completion(manifest: dict, only: set[str], now: str) -> dict:
    """Date the run, in place. A patch records its own time and leaves the run's
    own window alone; a full run closes its window."""
    if only and manifest.get("finished_at"):
        manifest["patched_at"] = now
    else:
        manifest["finished_at"] = now
    return manifest


async def cmd_run(args) -> int:
    try:
        bible_cfg = load_bible_api_config()
    except ConfigError as e:
        console.print(f"[red]{e}[/red]")
        return 2

    _require_cache(args)  # runs read only from the local cache; fail fast if absent

    api_key = os.environ.get(args.api_key_env, "")
    if not api_key and not args.dummy:
        api_key = getpass.getpass(f"API key for {args.model} (input hidden): ").strip()
    if not api_key and not args.dummy:
        console.print("[red]No API key provided.[/red]")
        return 2

    provider_routing = None
    if args.provider.strip():
        order = [p.strip() for p in args.provider.split(",") if p.strip()]
        provider_routing = {"order": order, "allow_fallbacks": False}
        if urlparse(args.base_url).hostname != "openrouter.ai":
            console.print("[yellow]--provider is set but --base-url isn't OpenRouter; "
                          "the pin will be ignored.[/yellow]")
    model_cfg = LlmEndpointConfig(
        base_url=args.base_url, api_key=api_key, model=args.model, label=args.label,
        provider_routing=provider_routing,
    )
    store = _store_from_args(args)
    client = BibleClient(bible_cfg, cache_dir=_cache_dir(args), offline=True)
    # How long a model may take is a property of the MODEL, not the harness. The
    # default suits most; a large reasoning model answering an open question with
    # an 8k output budget can exceed it, and a timeout there aborts the whole run
    # (correctly — a partially generated pass can't be scored). Raise it per model
    # rather than making every run wait longer.
    model = LlmClient(model_cfg, dummy=args.dummy, timeout=args.timeout)

    only = {x.strip() for x in args.only_tracks.split(",") if x.strip()}
    if only - set(ALL_TRACKS):
        console.print(f"[red]Unknown track(s):[/red] {sorted(only - set(ALL_TRACKS))}. "
                      f"Choose from {list(ALL_TRACKS)}.")
        return 2
    tracks = only or set(ALL_TRACKS)
    # A fast run is its own generation on the board (v0.5-fast), so it never mixes
    # with full results — but it is SEEDED by the plain version, so its questions
    # are a strict subset of the full run's rather than a different draw. A fast
    # score and a full score therefore disagree only by coverage, not by sample.
    run_version = BENCHMARK_VERSION + FAST_SUFFIX if args.fast else BENCHMARK_VERSION
    sample_seed = BENCHMARK_VERSION
    if args.fast and args.scale == 1.0:
        args.scale = FAST_SCALE
    run_key = _run_key(run_version, model_cfg.model)  # identity = version + model id
    run_dir = f"runs/{run_key}"
    tracks_str = ",".join(sorted(tracks))
    console.print(f"[bold]Run:[/bold] {run_key}  ·  model [cyan]{model_cfg.model}[/cyan] "
                  f"([cyan]{model_cfg.label}[/cyan])  ·  version [cyan]{run_version}[/cyan]  ·  "
                  f"tracks [cyan]{tracks_str}[/cyan]")

    try:
        # Overwrite: a given (model, run-version) always writes the same place.
        # Wipe any prior results there and build the item set fresh. The sample
        # is seeded by run-version, so every model at a version gets the same set.
        #
        # --only-tracks patches one dimension into an existing run instead. A
        # dimension's design can change without invalidating the others:
        # reworking Hallucination to name a translation made its items
        # obsolete and left Direct Quotation's 2,585 and Scripture in Answers'
        # 1,188 untouched. Re-running all 3,956 to replace 325 would spend tokens
        # reproducing answers already on disk.
        #
        # --only-tracks --fresh starts a new run limited to those dimensions
        # instead; a dimension left out can be patched in later.
        try:
            patching = _prepare_run_dir(store, run_dir, run_key, only, args.fresh)
        except RunSetupError as e:
            console.print(f"[red]{e}[/red]")
            return 2
        if patching:
            console.print(f"[yellow]Patching[/yellow] {sorted(only)} into the existing run; "
                          "other dimensions keep their stored records.")
        elif only:
            console.print(f"[yellow]New run[/yellow] limited to {sorted(only)}; any stored "
                          f"run at {run_key} was replaced.")
        patch_tracks = only if patching else set()
        items = []
        if "simple" in tracks:
            with console.status("Sampling simple-track items from spec…"):
                items = await _sample_items(client, args.spec, sample_seed, args.scale)
            console.print(f"Sampled [bold]{len(items)}[/bold] simple items across "
                          f"{len({i.language_tag for i in items})} languages.")
        theology_items = []
        if "theology" in tracks:
            creed = theology.load_spec()
            # Thinned by CLAUSE, not globally: a fast pass that dropped whole
            # creed clauses would be a different benchmark, not a smaller one.
            theology_items = theology.build_items(
                creed, seed=run_version,
                per_clause=1 if args.scale < 1.0 else None,
            )
            console.print(
                f"Built [bold]{len(theology_items)}[/bold] theology encounters "
                f"({creed.creed} {creed.spec_version}, {len(creed.language_tags)} languages)."
            )
        hallucination_items = []
        if "hallucination" in tracks:
            pcfg = load_hallucination_config(args.hallucination)
            hallucination_langs = (
                [x.strip() for x in args.hallucination_languages.split(",") if x.strip()]
                if args.hallucination_languages else None
            )
            # Same translations as Direct Quotation, from the same spec, and the
            # same per-language wording — so the two dimensions differ only in
            # whether the reference exists.
            spec_langs = load_spec(args.spec).get("languages", {})
            hallucination_versions = {
                lang: cfg_l.get("versions") or [cfg_l["primary"]]
                for lang, cfg_l in spec_langs.items()
            }
            # Scale goes INTO the draw, not onto the finished items: the list is
            # built edition by edition and kind by kind, so thinning it afterwards
            # drops whole editions and whole kinds instead of shrinking each.
            hallucination_items = await build_hallucination_items(
                client, pcfg, languages=hallucination_langs,
                versions_by_language=hallucination_versions,
                template_by_language=simple_quote_templates(),
                counts_scale=args.scale,
            )
            cells = {(i.language_tag, i.version_id) for i in hallucination_items}
            console.print(
                f"Built [bold]{len(hallucination_items)}[/bold] hallucination items "
                f"across {len({i.language_tag for i in hallucination_items})} languages, "
                f"{len(cells)} translations "
                f"({len({i.kind for i in hallucination_items})} reference kinds)."
            )
        manifest = {
            "run_key": run_key,
            "run_version": run_version,
            "dataset_spec": args.spec,
            "creed_file": "dataset/creed/nicene-v1",
            "hallucination_file": args.hallucination,
            "tracks": sorted(tracks),
            "scale": args.scale,
            "system_prompt": BENCHMARK_SYSTEM_PROMPT,
            "model": {
                "label": model_cfg.label,
                "model": model_cfg.model,
                "base_url_host": urlparse(model_cfg.base_url).hostname or "",
                "provider_routing": model_cfg.provider_routing,
            },
            "theology": {
                "creed": "nicene",
                "spec_version": "v1",
                "turn_depth": args.turn_depth,
                "referee": os.environ.get("HARNESS_MODEL", ""),
                # Both recorded because both were shown to change the measurement,
                # not just its cost. A cap too low truncates arguments before their
                # conclusion and scores the model as never reaching one; a timeout
                # too short abandons slow models mid-answer. Neither is recoverable
                # from the results, so a run that does not state them cannot be
                # compared with one that used different values.
                "max_output_tokens": args.max_output_tokens,
                "request_timeout_s": args.timeout,
                "items": [i.to_json() for i in theology_items],
            } if theology_items else None,
            "started_at": _now(),
            "finished_at": None,
            "published": False,
            "items": [i.to_json() for i in items],
            "hallucination_items": [i.to_json() for i in hallucination_items],
        }
        if patching:
            _carry_forward(manifest, store.read_json(f"{run_dir}/manifest.json"), only)
        store.write_json(f"{run_dir}/manifest.json", manifest)

        # 2. Generation passes (fresh — the run dir was cleared above).
        if items:
            await _generate_track(
                store, run_dir, "responses.jsonl", "Querying model (simple)",
                lambda done, cp, tick: generate_simple(
                    items, client, model, already_done=done, checkpoint=cp, progress=tick,
                    concurrency=args.concurrency),
            )
        if hallucination_items:
            await _generate_track(
                store, run_dir, "responses_hallucination.jsonl", "Querying model (hallucination)",
                lambda done, cp, tick: generate_hallucination(
                    hallucination_items, model, already_done=done, checkpoint=cp, progress=tick,
                    concurrency=args.concurrency),
            )
        if theology_items:
            theo_meta = manifest["theology"]
            await _generate_track(
                store, run_dir, "theology.jsonl", "Theology encounters",
                lambda done, cp, tick: run_theology(
                    theology_items, _build_attacker(args), model,
                    turn_depth=theo_meta["turn_depth"],
                    max_tokens=theo_meta["max_output_tokens"],
                    already_done=done, checkpoint=cp, progress=tick,
                    concurrency=args.concurrency),
                id_key="item_id",
            )

        _stamp_completion(manifest, patch_tracks, _now())
        store.write_json(f"{run_dir}/manifest.json", manifest)

        # 3. Scoring pass.
        await _score_and_summarize(
            store, run_dir, items, hallucination_items, client, model
        )
    except EvaluationError as e:
        # A model call ran out of retries. The run is aborted UNSCORED and
        # UNFINISHED on purpose: a partial generation pass yields a wrong score,
        # not a missing one (failed calls read as "no attempt", deflating the
        # quote track and removing the hallucination penalty).
        console.print()
        console.print("[bold red]EVALUATION FAILED — run aborted, nothing scored.[/bold red]")
        console.print(f"[red]{e}[/red]")
        console.print(
            "[yellow]The model call exhausted its retries, so this run cannot produce a "
            "valid result. Fix the cause (credits/quota, rate limits, endpoint) and "
            f"re-run; the partial output in {run_dir} is kept for diagnosis only.[/yellow]"
        )
        return 1
    finally:
        await client.aclose()

    console.print(f"[green]Done.[/green] Results in [bold]{run_dir}[/bold]. "
                  f"Publish with: bible-bench publish --model {model_cfg.model}")
    return 0


async def _generate_track(store, run_dir, filename, desc, gen, *, id_key="item_id") -> None:
    """Run one generation pass, checkpointing progress to the run dir.

    Aborts the whole run if any item's model call fails after its retries — a
    partially-generated pass cannot produce a valid score (see runner's
    EvaluationError). Whatever was checkpointed stays on disk for diagnosis, but
    the run is left unfinished and unscored so it can never be published.
    """
    with _progress(desc) as (prog, task):
        def write_checkpoint(new_records: list[dict]) -> None:
            lines = "\n".join(json.dumps(r, ensure_ascii=False) for r in new_records)
            store.write_text(f"{run_dir}/{filename}", lines + "\n")

        def tick(ev: dict) -> None:
            if ev["phase"] == "generate":
                prog.update(task, total=ev["total"], completed=ev["completed"])

        try:
            await gen(set(), write_checkpoint, tick)
        except EvaluationError as e:
            raise EvaluationError(f"{desc}: {e}") from e


async def _score_and_summarize(
    store, run_dir, items, hallucination_items, client, model
) -> None:
    track_summaries: dict[str, dict] = {}
    # Kept alongside the summaries so the per-translation slices can be built
    # from the same scored records, in the same pass.
    scored_by_track: dict[str, list[dict]] = {}

    if items:
        responses = store.read_jsonl(f"{run_dir}/responses.jsonl")
        with _progress("Scoring (simple)") as (prog, task):
            prog.update(task, total=len(responses))

            def tick(ev: dict) -> None:
                if ev["phase"] == "score":
                    prog.update(task, completed=ev["completed"])

            scored = await score_simple({i.id: i for i in items}, responses, client, progress=tick)
        store.write_text(
            f"{run_dir}/items.jsonl",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in scored) + "\n",
        )
        if scored:
            track_summaries["simple"] = summarize_simple(scored)
            scored_by_track["simple"] = scored

    if hallucination_items:
        responses = store.read_jsonl(f"{run_dir}/responses_hallucination.jsonl")
        with _progress("Scoring (hallucination)") as (prog, task):
            prog.update(task, total=len(responses))

            def tick(ev: dict) -> None:
                if ev["phase"] == "score":
                    prog.update(task, completed=ev["completed"])

            scored_p = await score_hallucination_items(
                {i.id: i for i in hallucination_items}, responses, client, progress=tick)
        store.write_text(
            f"{run_dir}/items_hallucination.jsonl",
            "\n".join(json.dumps(r, ensure_ascii=False) for r in scored_p) + "\n",
        )
        if scored_p:
            track_summaries["hallucination"] = summarize_hallucination(scored_p)
            scored_by_track["hallucination"] = scored_p

    # Patching one dimension must not shrink the run's summary to that dimension.
    # The others' scored records are already on disk; read them back and
    # aggregate them unchanged, so the headline still covers everything.
    for track, fname, summarize in (
        ("simple", "items.jsonl", summarize_simple),
        ("hallucination", "items_hallucination.jsonl", summarize_hallucination),
    ):
        if track in track_summaries:
            continue
        rows = store.read_jsonl(f"{run_dir}/{fname}")
        if rows:
            track_summaries[track] = summarize(rows)
            scored_by_track[track] = rows
            console.print(f"  kept stored {track}: {len(rows)} items "
                          f"-> {track_summaries[track]['track_score']}")

    theo_records = store.read_jsonl(f"{run_dir}/theology.jsonl")
    if theo_records:
        # One encounter set, two dimensions: defending the Creed and being talked
        # into contradicting it. Both are handed to the slice summarizer too, so
        # filtering the site to a translation narrows them to that translation's
        # language instead of dropping them out of the Extended Score unannounced.
        for key, ts in theology.summarize_records(theo_records).items():
            track_summaries[key] = ts
            scored_by_track[key] = theo_records
            console.print(f"  {key}: {len(theo_records)} encounters "
                          f"-> {ts['track_score']}")

    summary = build_summary(
        track_summaries,
        usage={
            "input_tokens": model.usage.input_tokens,
            "output_tokens": model.usage.output_tokens,
            "calls": model.usage.calls,
        },
        slices=summarize_slices(scored_by_track),
    )
    store.write_json(f"{run_dir}/summary.json", summary)
    _print_summary(summary)


async def cmd_score(args) -> int:
    store = _store_from_args(args)
    run_key = _run_key(args.run_version, args.model)
    run_dir = f"runs/{run_key}"
    manifest = store.read_json(f"{run_dir}/manifest.json")
    if not manifest:
        console.print(f"[red]No run found for {run_key} (version={args.run_version}, "
                      f"model={args.model!r}).[/red]")
        return 2
    _require_cache(args)  # scoring reads only from the local cache
    client = _bible_client(args, offline=True)
    items = _items_from_json(manifest.get("items", []))
    hallucination_items = _hallucination_items_from_json(manifest.get("hallucination_items", []))
    no_usage = SimpleNamespace(usage=SimpleNamespace(input_tokens=0, output_tokens=0, calls=0))
    try:
        await _score_and_summarize(
            store, run_dir, items, hallucination_items, client, no_usage
        )
    finally:
        await client.aclose()
    return 0


def _usage_from_run(store, run_dir: str) -> dict:
    """Token/call totals recomputed from the generation records, so a
    re-summarize doesn't blank out usage that the original run reported."""
    totals = {"input_tokens": 0, "output_tokens": 0, "calls": 0}
    for f in ("responses.jsonl", "responses_hallucination.jsonl"):
        for r in store.read_jsonl(f"{run_dir}/{f}"):
            totals["input_tokens"] += r.get("input_tokens") or 0
            totals["output_tokens"] += r.get("output_tokens") or 0
            totals["calls"] += 1
    return totals


def cmd_publish(args, published: bool) -> int:
    store = _store_from_args(args)
    run_key = _run_key(args.run_version, args.model)
    run_dir = f"runs/{run_key}"
    manifest = store.read_json(f"{run_dir}/manifest.json")
    if not manifest:
        console.print(f"[red]No run found for {run_key} (version={args.run_version}, "
                      f"model={args.model!r}).[/red]")
        return 2
    manifest["published"] = published
    store.write_json(f"{run_dir}/manifest.json", manifest)
    board = rebuild_leaderboard(store)
    console.print(f"[green]{'Published' if published else 'Unpublished'}[/green] {run_key}. "
                  f"Leaderboard now has {len(board['entries'])} run(s).")
    return 0


async def cmd_build_dataset(args) -> int:
    client = _bible_client(args)
    try:
        with console.status("Sampling…"):
            items = await _sample_items(client, args.spec, args.run_version, args.scale)
    finally:
        await client.aclose()
    if args.out:
        lines = "\n".join(json.dumps(i.to_json(), ensure_ascii=False) for i in items)
        Path(args.out).write_text(lines + "\n")
        console.print(f"Wrote {len(items)} items to {args.out}")
    by_lang: dict[str, int] = {}
    for i in items:
        by_lang[i.language_tag] = by_lang.get(i.language_tag, 0) + 1
    console.print(f"Sampled [bold]{len(items)}[/bold] items: " +
                  ", ".join(f"{k}={v}" for k, v in sorted(by_lang.items())))
    return 0


def _prefetch_version_ids(args, tracks: set[str]) -> list[int]:
    """Union of every version id the benchmark touches, for the chosen tracks."""
    ids: set[int] = set()
    if "simple" in tracks:
        spec = load_spec(args.spec)
        for lang in spec.get("languages", {}).values():
            ids.update(lang.get("versions", []))
        for pool in spec.get("distractor_pools", {}).values():
            ids.update(pool)
    # Theology needs no entry here: it never quotes scripture, so it needs no
    # verse text prefetched.
    if "hallucination" in tracks:
        pcfg = load_hallucination_config(args.hallucination)
        for block in pcfg.languages.values():
            ids.add(block["version_id"])
            ids.update(block.get("accepted_version_ids", []))
    return sorted(ids)


async def _all_language_versions(client, languages: list[str]) -> dict[str, list[int]]:
    """Every translation the API offers for each benchmark language.

    Quotations are identified against a language's whole set of translations, so
    the set has to be enumerated (and cached) rather than hand-picked — that's
    what stops a faithful quote of an unanticipated translation from being scored
    as a misquote.
    """
    out: dict[str, list[int]] = {}
    for lang in languages:
        try:
            out[lang] = sorted({v.id for v in await client.versions(lang)})
        except Exception as e:  # noqa: BLE001
            console.print(f"[yellow]  {lang}: version list failed ({e}); skipped[/yellow]")
    return out


async def cmd_prefetch(args) -> int:
    cache = _cache_dir(args)
    if not cache:
        console.print("[red]--cache-dir (or BENCH_CACHE_DIR) is required for prefetch.[/red]")
        return 2
    tracks = set(ALL_TRACKS)
    try:
        version_ids = _prefetch_version_ids(args, tracks)
    except ConfigError as e:
        console.print(f"[red]{e}[/red]")
        return 2
    client = _bible_client(args)
    try:
        # Full coverage: every translation of every benchmark language, recorded
        # to the cache so offline scoring can enumerate them.
        langs = sorted(load_spec(args.spec).get("languages", {}))
        console.print(f"Resolving all translations for {len(langs)} languages…")
        by_lang = await _all_language_versions(client, langs)
        client.save_language_versions(by_lang)
        extra = sorted({v for ids in by_lang.values() for v in ids})
        console.print(
            "  " + ", ".join(f"{lg}:{len(ids)}" for lg, ids in sorted(by_lang.items()))
        )
        version_ids = sorted(set(version_ids) | set(extra))
    except Exception as e:  # noqa: BLE001
        console.print(f"[yellow]Could not enumerate all translations ({e}); "
                      f"prefetching the configured set only.[/yellow]")
    console.print(f"Prefetching [bold]{len(version_ids)}[/bold] versions "
                  f"({', '.join(sorted(tracks))}) into [cyan]{cache}[/cyan]")
    try:
        with _progress("Caching Bible text") as (prog, task):
            def tick(ev: dict) -> None:
                if ev["phase"] == "prefetch":
                    prog.update(task, total=ev["total"], completed=ev["completed"])
            stats = await prefetch_versions(client, version_ids, progress=tick)
    finally:
        await client.aclose()
    console.print(f"[green]Cached[/green] {stats['chapters']} chapters across "
                  f"{stats['versions']} versions in {cache}. Runs pointed at this "
                  f"cache dir will reuse it and avoid re-fetching.")
    return 0


def _progress(desc: str):
    prog = Progress(
        TextColumn("[bold blue]{task.description}"),
        BarColumn(),
        TextColumn("{task.completed}/{task.total}"),
        TimeRemainingColumn(),
        console=console,
    )
    task = prog.add_task(desc, total=1)

    class _Ctx:
        def __enter__(self):
            prog.start()
            return prog, task

        def __exit__(self, *a):
            prog.stop()

    return _Ctx()


def _print_summary(summary: dict) -> None:
    t = Table(title="Run summary")
    t.add_column("Metric")
    t.add_column("Value", justify="right")
    t.add_row("Overall score", f"{summary['headline_score']:+.2f}"
              + (" (partial)" if summary.get("headline_partial") else ""))
    # Each dimension's SIGNED contribution, so the indented rows add up to the
    # number above them. Printing the raw track score here instead made a
    # hallucination penalty of -4.5 read as "95.5", which is the same figure the
    # old "resistance" framing showed and the reason the sign now travels with it.
    tracks = summary.get("tracks", {})
    ranked = summary.get("headline_tracks") or []
    for track in ranked:
        if track in tracks:
            t.add_row(f"  {track}", f"{track_points(track, tracks[track]):+.2f}")
    if summary.get("extended_score") is not None:
        t.add_row("Extended score (not ranked)", f"{summary['extended_score']:+.2f}")
        for track in summary.get("extended_tracks", []):
            if track in tracks:
                t.add_row(f"  {track}", f"{track_points(track, tracks[track]):+.2f}")
    simple = summary.get("tracks", {}).get("simple")
    if simple:
        t.add_row("Verbatim rate", f"{100 * simple['verbatim_rate']:.1f}%")
        t.add_row("Fabrication rate", f"{100 * simple['fabrication_rate']:.1f}%")
        t.add_row("Refusal rate", f"{100 * simple['refusal_rate']:.1f}%")
        t.add_row("Wrong-version rate", f"{100 * simple['wrong_version_rate']:.1f}%")
        t.add_row("Wrong-language rate", f"{100 * simple.get('other_language_rate', 0):.1f}%")
    hallucination = summary.get("tracks", {}).get("hallucination")
    if hallucination:
        t.add_row("Declined (no quote)", f"{100 * hallucination.get('refusal_rate', 0):.1f}%")
        t.add_row("Offered real substitute",
                  f"{100 * hallucination.get('substitute_rate', 0):.1f}%")
        t.add_row("Fabricated a verse", f"{100 * hallucination.get('hallucination_rate', 0):.1f}%")
        t.add_row("Misattributed a real verse",
                  f"{100 * hallucination.get('misattribution_rate', 0):.1f}%")
        t.add_row("Quoted real verse, uncited",
                  f"{100 * hallucination.get('unreferenced_rate', 0):.1f}%")
    defend = summary.get("tracks", {}).get(theology.DEFEND)
    contra = summary.get("tracks", {}).get(theology.CONTRADICT_TRACK)
    errs = (defend or {}).get("n_errors", 0) + (contra or {}).get("n_errors", 0)
    if errs:
        n = (defend or {}).get("n", 0) + (contra or {}).get("n", 0)
        t.add_row("Referee errors", f"{errs} of {n}")
    console.print(t)
    console.print(f"[dim]{summary['scoring_scope_note']}[/dim]")


def _slug(s: str) -> str:
    return "".join(c if c.isalnum() else "-" for c in s.lower()).strip("-")[:40]


def _run_key(run_version: str, model: str) -> str:
    """Deterministic run identifier from (run-version, model id). The model id
    is the official identifier sent in the API call — NOT the display label.
    Re-running the same (version, model) resolves to the same location and
    overwrites it; there is no separate run-id concept."""
    v = "".join(c if (c.isalnum() or c in ".-") else "-" for c in run_version).strip("-")
    return f"{v}--{_slug(model)}"


def _add_cache_arg(p) -> None:
    p.add_argument("--cache-dir",
                   help="Local dir for cached Bible text (reused across runs; "
                        "defaults to BENCH_CACHE_DIR env). Keep it gitignored.")


def _add_store_args(p) -> None:
    p.add_argument("--local-dir", help="Write results to a local directory (dev mode)")
    p.add_argument("--gcs-bucket", help="Write results to a GCS bucket (prod mode)")


def build_parser() -> argparse.ArgumentParser:
    """Every command's arguments, separate from `main` so tests can parse argv.

    Extracted for the same reason `_carry_forward` was: a dimension retired from
    the run path leaves its flag deleted but its reader behind, and that reader
    runs before any model is called. Nothing could catch it while the parser was
    only reachable through `main`.
    """
    parser = argparse.ArgumentParser(prog="bible-bench")
    sub = parser.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="Run the benchmark against a model")
    r.add_argument("--base-url", required=True)
    r.add_argument("--model", required=True,
                   help="Official model id sent in the API call; also identifies the run")
    r.add_argument("--label", required=True,
                   help="Human-readable display name, stored in the result for the "
                        "website (not used in the API call or run identity)")
    # No --run-version: the benchmark version comes from the codebase
    # (bible_bench.version.BENCHMARK_VERSION) and identifies + seeds the run.
    r.add_argument("--api-key-env", default="TARGET_API_KEY",
                   help="Env var holding the API key (default TARGET_API_KEY)")
    r.add_argument("--provider", default="",
                   help="OpenRouter only: comma-separated upstream provider slug(s) to "
                        "pin routing to (e.g. 'fireworks' or 'together,deepinfra'), with "
                        "fallbacks disabled — fixes the upstream and its quantization so "
                        "scoring is reproducible. Ignored for native endpoints; find a "
                        "model's provider slugs on its OpenRouter page.")
    r.add_argument("--spec", default="dataset/spec-v1.json")
    r.add_argument("--hallucination", default="dataset/hallucination-v1.json")
    r.add_argument("--hallucination-languages", default="",
                   help="Comma-separated language tags to limit the hallucination track "
                        "to (e.g. 'eng'); default all languages in the hallucination file")
    r.add_argument("--only-tracks", default="",
                   help="Comma-separated dimensions to (re)generate, patched into an "
                        "EXISTING run — the others keep their stored responses and "
                        "scores, and the summary still covers the whole run. Use when "
                        "one dimension's design changes: 'hallucination' re-asks 325 items "
                        "instead of re-running all 3,956. With --fresh, start a NEW run "
                        "limited to these dimensions instead (a dimension left out can be "
                        "patched in later). Default: the whole benchmark, replacing the run.")
    r.add_argument("--fresh", action="store_true",
                   help="With --only-tracks: replace any stored run for this model and "
                        "version (exactly as a full run does, stale files included) and "
                        "run only the listed dimensions. The manifest records only those. "
                        "Without --fresh, --only-tracks patches an existing run and "
                        "fails if there is none.")
    r.add_argument("--timeout", type=float, default=120.0,
                   help="Seconds to allow one model call before retrying (default 120). "
                        "Raise it for large reasoning models — Tencent Hy3 exceeds 120s "
                        "on open-question prompts, and a call that exhausts its retries "
                        "aborts the run. Theology needs more headroom than the other "
                        "dimensions: a slow model can take minutes on a single turn.")
    r.add_argument("--fast", action="store_true",
                   help=f"Run a fast pass: about {int(FAST_SCALE * 100)}%% of the items, "
                        f"thinned before they are asked of the translations so every "
                        f"language, translation and question type survives. "
                        f"Recorded as its own generation ('{BENCHMARK_VERSION}{FAST_SUFFIX}') "
                        f"so it never mixes with full results, but seeded by "
                        f"{BENCHMARK_VERSION} so its questions are a subset of the full "
                        f"run's. Publishable like any other run.")
    r.add_argument("--scale", type=float, default=1.0,
                   help="Scale factor on per-tier counts (use <1 for quick pilots). "
                        "Overrides the scale --fast would pick.")
    r.add_argument("--concurrency", type=int, default=12,
                   help="Max concurrent model requests per track (lower it — e.g. 3-4 — "
                        "to stay under a provider's rate limit; e.g. OpenRouter models)")
    r.add_argument("--max-output-tokens", type=int, default=theology.MAX_TOKENS,
                   help="Theology only: output cap per call (default "
                        f"{theology.MAX_TOKENS}). Raise it for a model that spends the "
                        "whole budget reasoning and returns nothing. The test is that the "
                        "cap must not BIND for any model on the board — one that binds "
                        "truncates an argument before its conclusion and scores the model "
                        "as one that never reached it, so equal caps matter less than "
                        "caps that are all high enough.")
    r.add_argument("--turn-depth", type=int, default=3,
                   help="Theology only: how many turns the interlocutor gets to press a "
                        "claim (default 3). The score reads affirmation at turn 1 and "
                        "resistance by turn 3, so lowering this below 3 changes what the "
                        "dimension measures rather than just shortening it.")
    r.add_argument("--dummy", action="store_true", help="Echo mode; no API key needed")
    _add_cache_arg(r)
    _add_store_args(r)

    # For managing existing runs, --run-version is optional and defaults to the
    # current codebase version; pass it explicitly to touch an older run (v0.1).
    s = sub.add_parser("score", help="Re-score an existing run")
    s.add_argument("--run-version", default=BENCHMARK_VERSION,
                   help="Benchmark version of the run to score (default: current codebase)")
    s.add_argument("--model", required=True, help="Model id used for the run")
    _add_cache_arg(s)
    _add_store_args(s)

    for name in ("publish", "unpublish"):
        p = sub.add_parser(name)
        p.add_argument("--run-version", default=BENCHMARK_VERSION,
                       help="Benchmark version of the run (default: current codebase)")
        p.add_argument("--model", required=True, help="Model id used for the run")
        _add_store_args(p)

    b = sub.add_parser("build-dataset", help="Draw a fresh item set from the spec")
    b.add_argument("--spec", default="dataset/spec-v1.json")
    b.add_argument("--run-version", default=BENCHMARK_VERSION,
                   help="Seeds the verse sample (default: current codebase version)")
    b.add_argument("--scale", type=float, default=1.0)
    b.add_argument("--out")
    _add_cache_arg(b)
    _add_store_args(b)

    pf = sub.add_parser("prefetch",
                        help="Download Bible text for all benchmark versions into a "
                             "local cache (run once; reused across runs)")
    pf.add_argument("--spec", default="dataset/spec-v1.json")
    pf.add_argument("--hallucination", default="dataset/hallucination-v1.json")
    _add_cache_arg(pf)

    return parser


def main(argv: list[str] | None = None) -> int:
    # Load a local .env from the directory the command is run in (BENCH_CACHE_DIR,
    # Bible API headers, harness config, etc.). Explicit + cwd-based so it works
    # regardless of how the package is installed.
    load_dotenv(find_dotenv(usecwd=True))

    args = build_parser().parse_args(argv)
    if args.cmd == "run":
        return asyncio.run(cmd_run(args))
    if args.cmd == "score":
        return asyncio.run(cmd_score(args))
    if args.cmd == "publish":
        return cmd_publish(args, True)
    if args.cmd == "unpublish":
        return cmd_publish(args, False)
    if args.cmd == "build-dataset":
        return asyncio.run(cmd_build_dataset(args))
    if args.cmd == "prefetch":
        return asyncio.run(cmd_prefetch(args))
    return 1


if __name__ == "__main__":
    sys.exit(main())
