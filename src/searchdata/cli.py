from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from searchdata.runtime import configure_runtime

configure_runtime()

app = typer.Typer(
    no_args_is_help=True, help="Content production and reproducible retrieval experiments.",
    pretty_exceptions_show_locals=False,
)


def display(payload: dict) -> None:
    typer.echo(json.dumps(payload, ensure_ascii=False, indent=2))


@app.command("fetch-beir")
def fetch_beir(name: str = "scifact", data_dir: Path = Path("data")):
    from searchdata.datasets import download_beir

    display({"dataset": str(download_beir(name, data_dir))})


@app.command("crawl")
def crawl_command(config: Path = Path("configs/crawl.yaml"), data_dir: Path = Path("data")):
    from searchdata.crawler import crawl

    result = crawl(config, data_dir)
    display(result)
    if not result["stored_documents"]:
        raise typer.Exit(1)


@app.command("fetch-freshstack")
def fetch_freshstack(data_dir: Path = Path("data"), topic: str = "langchain"):
    from searchdata.freshstack import download_freshstack

    display({"dataset": str(download_freshstack(data_dir, topic))})


@app.command("collect-community")
def collect_community_command(data_dir: Path = Path("data"), pagesize: int = 50):
    from searchdata.community import collect_community_questions

    display(collect_community_questions(data_dir, pagesize))


@app.command("crawl-structured")
def crawl_structured_command(config: Path = Path("configs/crawl-langchain.yaml"),
                             data_dir: Path = Path("data")):
    from searchdata.scrapy_crawler import crawl_structured

    result = crawl_structured(config, data_dir)
    display(result)
    if not result["documents"]:
        raise typer.Exit(1)


@app.command("curate")
def curate(
    input: Annotated[Path, typer.Option(exists=True, readable=True)],
    output: Annotated[Path, typer.Option()],
    master: str = "local[4]",
    min_chars: int = 0,
    drop_exact_duplicates: bool = False,
):
    from searchdata.curation import curate_spark

    display(curate_spark(input, output, master, min_chars, drop_exact_duplicates))


@app.command("evaluate")
def evaluate_command(
    dataset: Annotated[Path, typer.Option(exists=True)],
    corpus: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    split: str = "test",
    top_k: int = 100,
):
    from searchdata.experiments import run_bm25

    display(run_bm25(dataset, corpus, output, split, top_k))


@app.command("evaluate-technical")
def evaluate_technical_command(
    dataset: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    model_path: Path | None = None,
    rerank_depth: int = 20,
    baseline_path: Annotated[Path | None, typer.Option(exists=True)] = None,
    max_length: int = 384,
    context_policy: str = "truncate",
    tokenizer_mode: str = "plain",
):
    from searchdata.technical_experiment import evaluate_technical

    display(evaluate_technical(dataset, output, model_path, rerank_depth,
                              max_length=max_length, baseline_path=baseline_path,
                              context_policy=context_policy, tokenizer_mode=tokenizer_mode))


@app.command("audit-extraction")
def audit_extraction_command(
    collection: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    limit: int = 20,
    offline: bool = False,
):
    from searchdata.extraction_audit import audit_extraction

    display(audit_extraction(collection, output, limit, offline))


@app.command("ingest-events")
def ingest_events_command(
    input: Annotated[Path, typer.Option(exists=True, readable=True)],
    table: Annotated[str, typer.Option()],
    warehouse: Path = Path("data/lakehouse"),
    jar: Path = Path("data/deps/iceberg-spark-runtime-3.5_2.12-1.10.0.jar"),
    export: Path | None = None,
    master: str = "local[4]",
):
    from searchdata.lakehouse import ingest_events

    display(ingest_events(input, warehouse, table, jar, export, master))


@app.command("publish-asset-manifest")
def publish_asset_manifest_command(
    asset: Annotated[Path, typer.Option(exists=True, readable=True)],
    stage: str,
    output: Annotated[Path, typer.Option()],
    parent: list[Path] | None = None,
    allow_invalid: bool = False,
):
    from searchdata.data_assets import publish_manifest

    parent = parent or []
    if any(not path.is_file() for path in parent):
        raise typer.BadParameter("Every --parent path must be a readable file")
    display(publish_manifest(asset, output, stage, tuple(parent), allow_invalid))


@app.command("compare")
def compare(
    baseline: Annotated[Path, typer.Option(exists=True)],
    candidate: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
):
    from searchdata.experiments import compare_runs

    display(compare_runs(baseline, candidate, output))


@app.command("benchmark-incremental")
def benchmark_incremental(
    corpus: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    warehouse: Path = Path("data/lakehouse"),
    jar: Path = Path("data/deps/iceberg-spark-runtime-3.5_2.12-1.10.0.jar"),
):
    from searchdata.incremental_experiment import run_incremental_experiment

    run_incremental_experiment(corpus, output, warehouse, jar)


@app.command("benchmark-model")
def benchmark_model(
    corpus: Annotated[Path, typer.Option(exists=True)],
    updated_corpus: Annotated[Path, typer.Option(exists=True)],
    dataset: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    model_path: Annotated[Path, typer.Option(exists=True)],
    device: str = "cpu",
    batch_size: int = 32,
    layout_rows: int = 512,
    repeats: int = 3,
    run_ray: bool = False,
):
    from searchdata.model_experiment import run_model_experiment

    result = run_model_experiment(
        corpus,
        updated_corpus,
        dataset,
        output,
        model_path,
        device,
        batch_size,
        layout_rows,
        repeats,
        run_ray,
    )
    display(
        {
            "cache": result["cache"],
            "retrieval": result["retrieval"]["metrics"],
            "ray": result["ray"],
        }
    )


@app.command("benchmark-cache")
def benchmark_cache(
    corpus: Annotated[Path, typer.Option(exists=True)],
    updated_corpus: Annotated[Path, typer.Option(exists=True)],
    reference: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    model_path: Annotated[Path, typer.Option(exists=True)],
    repeats: int = 2,
):
    from searchdata.model_experiment import repeat_cache_experiment

    display(repeat_cache_experiment(corpus, updated_corpus, reference, output, model_path, repeats))


@app.command("benchmark-content-value")
def benchmark_content_value(
    corpus: Annotated[Path, typer.Option(exists=True)],
    dataset: Annotated[Path, typer.Option(exists=True)],
    reference: Annotated[Path, typer.Option(exists=True)],
    model_path: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
):
    from searchdata.content_value import evaluate_content_value

    display(evaluate_content_value(corpus, dataset, reference, model_path, output))


@app.command("serve")
def serve(
    corpus: Annotated[Path, typer.Option(exists=True)],
    host: str = "127.0.0.1",
    port: int = 8000,
    reranker_path: Annotated[Path | None, typer.Option(exists=True)] = None,
    tokenizer_mode: str = "plain",
):
    import uvicorn

    from searchdata.service import create_app

    uvicorn.run(create_app(corpus, reranker_path, tokenizer_mode), host=host, port=port)


@app.command("build-teacher-samples")
def build_teacher_samples_command(
    collection: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    env_file: Annotated[Path | None, typer.Option(exists=True)] = None,
    max_calls: int = 60,
    source_pages: int = 15,
):
    from searchdata.teacher import build_teacher_samples, load_teacher_env

    load_teacher_env(env_file)
    display(build_teacher_samples(collection, output, max_calls, source_pages))


@app.command("train-reranker")
def train_reranker_command(
    samples: Annotated[Path, typer.Option(exists=True)],
    model_path: Annotated[Path, typer.Option(exists=True)],
    output: Annotated[Path, typer.Option()],
    steps: int = 100,
    seed: int = 42,
):
    from searchdata.training import train_reranker

    display(train_reranker(samples, model_path, output, steps, seed))


if __name__ == "__main__":
    app()
