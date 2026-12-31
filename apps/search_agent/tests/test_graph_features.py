"""Verify arbitrary-mask features and the complete general-model preparation path."""

from __future__ import annotations

import asyncio
import itertools
import json
import shutil
from pathlib import Path
from unittest.mock import AsyncMock, patch

import numpy as np
import polars as pl
import pytest
import torch
from sqlalchemy.ext.asyncio import AsyncSession

from search_agent.db import (
    EMBEDDING_DIMENSION,
    GameMode,
    SelectableLexicalKey,
    WinkPosTag,
)
from search_agent.search.contracts import (
    EdgeConstraints,
    EdgeDirection,
    LinkLookupConstraints,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.artifacts import (
    sha256_file,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.data.route_examples import (
    RouteExampleSettings,
    generate,
    rule_cases,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.data_preparation import (
    ExperimentWorkerSettings,
    prepare_backgrounds,
    prepare_data,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.experiments.model_comparison import (
    ModelComparisonSettings,
    prepare_partition,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.index import (
    GraphFeatureIndex,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.lookup import (
    GraphFeatureLookup,
    GraphFeatureSettings,
    RelationHistograms,
    prepare_relation_histograms,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.features.schema import (
    COST_FEATURE_SLICES,
    FeatureGroup,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.bundles import (
    build_model,
    export_model,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.models.config import (
    FeatureInputSettings,
    ResidualMLPSettings,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.config import (
    SavedFile,
    ServingManifest,
)
from search_agent.search.generalised_search.scoring.heuristic.learned.serving.predictor import (
    LearnedCostPredictor,
)
from search_agent.search.graph.adjacency import (
    TAGGED_LAYOUT_FILENAME,
    prepare_tagged_edges,
)
from search_agent.search.graph.artifacts import GraphIdentity
from search_agent.search.network_analysis.analysis import load_network


def fixture_graph(root: Path) -> Path:
    """Write stable vertex IDs and overlapping labels that expose incorrect tag mixing."""
    root.mkdir()
    pl.DataFrame(
        {"node_id": range(12), "word": [f"word{index}" for index in range(12)]}
    ).write_parquet(root / "nodes.parquet")
    rows = []
    fields = list(SelectableLexicalKey)
    for form in (0, 1):
        for source in range(12):
            rows.extend(
                [
                    (
                        source,
                        (source + 1) % 12,
                        fields.index(SelectableLexicalKey.GLOSSES),
                        form,
                        "NOUN",
                    ),
                    (
                        source,
                        (source + 2) % 12,
                        fields.index(SelectableLexicalKey.SYNONYMS),
                        form,
                        "VERB",
                    ),
                ]
            )
        rows.extend(
            [
                (0, 3, fields.index(SelectableLexicalKey.GLOSSES), form, "VERB"),
                (0, 3, fields.index(SelectableLexicalKey.SYNONYMS), form, "NOUN"),
            ]
        )
    pl.DataFrame(
        rows,
        schema=[
            ("source_id", pl.Int32),
            ("target_id", pl.Int32),
            ("edge_type", pl.Int16),
            ("lemmatized", pl.Int16),
            ("target_pos", pl.String),
        ],
        orient="row",
    ).write_parquet(root / "edges.parquet")
    GraphIdentity.from_files(root / "nodes.parquet", root / "edges.parquet").write(root)
    return root


def test_graph_features_cover_arbitrary_masks_and_match_graph_degrees(
    tmp_path: Path,
) -> None:
    """All field/POS subsets preserve relation pairing, deduplicate targets and stay finite."""
    graph_dir = fixture_graph(tmp_path / "graph")
    tables = tmp_path / "tables"
    tables.mkdir()
    for form, name in ((False, "raw"), (True, "lemma")):
        graph = load_network(EdgeConstraints(lemmatized=form), graph_dir)
        GraphFeatureIndex.build(graph, 2, 42).save(tables / f"{name}.npz")
    prepare_tagged_edges(
        graph_dir / "edges.parquet", tables / "tagged", GraphIdentity.read(graph_dir)
    )
    provider = GraphFeatureLookup.load(tables, GraphFeatureSettings(landmarks=2))
    pairs = np.column_stack((np.arange(12), np.full(12, 3)))
    fields = [SelectableLexicalKey.GLOSSES, SelectableLexicalKey.SYNONYMS]
    positions = [WinkPosTag.NOUN, WinkPosTag.VERB]
    background = None
    for form, field_bits, pos_bits in itertools.product(
        (False, True), range(4), range(4)
    ):
        rules = LinkLookupConstraints(
            edge_direction=EdgeDirection.OUTGOING,
            lemmatized=form,
            available_lexical_fields=frozenset(
                field for i, field in enumerate(fields) if field_bits & (1 << i)
            ),
            available_pos=frozenset(
                pos for i, pos in enumerate(positions) if pos_bits & (1 << i)
            ),
        )
        graph = load_network(rules, graph_dir)
        values = provider.pairs(pairs, rules)
        np.testing.assert_array_equal(
            provider.bind_target(3, rules)(np.arange(12)), values
        )
        assert np.isfinite(values).all()
        for side in (0, 1):
            incoming = np.asarray(graph.degree(pairs[:, side].tolist(), mode="in"))
            outgoing = np.asarray(graph.degree(pairs[:, side].tolist(), mode="out"))
            expected = np.column_stack(
                (np.log1p(incoming), np.log1p(outgoing), incoming == 0, outgoing == 0)
            )
            np.testing.assert_allclose(
                values[:, -8 + 4 * side : None if side == 1 else -4],
                expected,
                atol=1e-6,
            )
        if background is None:
            background = values[:, :-8]
        if not form:
            np.testing.assert_array_equal(values[:, :-8], background)

    # Joint-label histograms count each retained relation, including alternate labels on one edge.
    prepare_relation_histograms(tables)
    histograms = RelationHistograms.load(tables / "relations")
    projected = histograms.values(np.array([0, -1]), EdgeConstraints())
    assert np.expm1(
        projected[0, len(SelectableLexicalKey) + len(WinkPosTag) :][
            : len(SelectableLexicalKey)
        ]
    ).sum() == pytest.approx(4)
    assert not projected[1].any()

    # Word serving uses the same provider for unseen rules and never queries embeddings.
    model = build_model(
        ResidualMLPSettings(
            features=FeatureInputSettings(
                language=False, graph_feature_count=len(provider.schema())
            ),
            width=16,
            blocks=1,
        )
    )
    # Reload the complete serving package, including semantic columns and asset hashes.
    weights = tmp_path / "model.pt"
    export_model(model, weights, graph_columns=provider.schema())
    node_path = graph_dir / "nodes.parquet"
    manifest = ServingManifest(
        model=SavedFile(path=weights, sha256=sha256_file(weights)),
        nodes=SavedFile(path=node_path, sha256=sha256_file(node_path)),
        tables=tuple(
            SavedFile(path=path, sha256=sha256_file(path))
            for path in sorted(tables.rglob("*"))
            if path.is_file()
        ),
        features=GraphFeatureSettings(landmarks=2),
    )
    shutil.copyfile(graph_dir / "graph.json", tmp_path / "graph.json")
    manifest_path = tmp_path / "serving.json"
    manifest_path.write_text(manifest.model_dump_json())
    saved_manifest = ServingManifest.model_validate_json(manifest_path.read_text())
    predictor = LearnedCostPredictor.load(
        saved_manifest, manifest_path.parent, torch.device("cpu")
    )

    async def predict() -> None:
        """Exercise empty and unusual selections through the public word interface."""
        with patch(
            "search_agent.search.generalised_search.scoring.heuristic.learned.features.language.lookup.get_semantic_embeddings",
            new_callable=AsyncMock,
        ) as fetch:
            for rules in (
                LinkLookupConstraints(
                    edge_direction=EdgeDirection.OUTGOING,
                    available_lexical_fields=frozenset(),
                ),
                LinkLookupConstraints(
                    edge_direction=EdgeDirection.OUTGOING,
                    available_pos=frozenset({WinkPosTag.NOUN}),
                ),
            ):
                bound = await predictor.bind_target(
                    "word3", AsyncMock(spec=AsyncSession), rules
                )
                result = await bound(["word0", "unknown"])
                assert set(result) == {"word0", "unknown"}
                assert all(np.isfinite(value.cost) for value in result.values())
            fetch.assert_not_awaited()

    asyncio.run(predict())


def test_route_data_keeps_unseen_rule_families_out_of_training(
    tmp_path: Path,
) -> None:
    """Complete preparation preserves target IDs and source hashes across all data stages."""
    inputs = tmp_path / "inputs"
    (inputs / "resources").mkdir(parents=True)
    graph_dir = fixture_graph(inputs / "resources/graph")
    prepare_backgrounds(inputs, landmarks=2)
    backgrounds = inputs / "data"
    embeddings = tmp_path / "embeddings.npy"
    np.save(
        embeddings,
        np.random.default_rng(42)
        .normal(size=(12, EMBEDDING_DIMENSION))
        .astype(np.float32),
    )
    settings = RouteExampleSettings(
        graph_dir=graph_dir,
        embeddings=embeddings,
        background_dir=backgrounds,
        output_dir=tmp_path / "data",
        goals=3,
        rows_per_goal=8,
        landmarks=2,
        mixed_training_families=1,
        heldout_families=1,
    )
    # Exercise trace collection and histogram sidecars through the existing full preparation test.
    teacher_spec = GraphFeatureSettings(landmarks=2, filtered_local=False)
    teacher_index = GraphFeatureIndex.load(backgrounds / "regular-all-raw/index.npz")
    teacher = build_model(
        ResidualMLPSettings(
            features=FeatureInputSettings(
                language=False, graph_feature_count=teacher_spec.column_count
            ),
            width=16,
            blocks=1,
        )
    )
    teacher_path = tmp_path / "teacher.pt"
    export_model(
        teacher,
        teacher_path,
        graph_columns=tuple("background_" + name for name in teacher_index.schema(2)),
    )
    settings = settings.model_copy(
        update={
            "teacher_model": teacher_path,
            "traced_targets_per_rule": 1,
            "include_relation_histograms": True,
            "include_path_witnesses": True,
        }
    )
    cases = rule_cases(settings)
    masks = {
        stage: {
            (case.constraints.available_lexical_fields, case.constraints.available_pos)
            for case in cases
            if case.stage == stage
        }
        for stage in ("training", "validation", "test")
    }
    assert masks["training"].isdisjoint(masks["validation"] | masks["test"])
    assert masks["validation"].isdisjoint(masks["test"])
    workers = ExperimentWorkerSettings(root=tmp_path / "preparation", workers=2)
    workers.root.mkdir()
    prepare_data(workers, settings, minimum_free_gib=1)

    # The parent assembles the three stages once. A restart can use fewer workers.
    stage_files = [
        settings.output_dir / stage / "dataset.pt"
        for stage in ("training", "validation", "test")
    ]
    timestamps = [path.stat().st_mtime_ns for path in stage_files]
    prepare_data(
        workers.model_copy(update={"workers": 1}), settings, minimum_free_gib=1
    )
    assert timestamps == [path.stat().st_mtime_ns for path in stage_files]
    # A completed directory must not silently accept a different sampling seed.
    with pytest.raises(ValueError, match="Inputs differ"):
        prepare_data(
            workers, settings.model_copy(update={"seed": 123}), minimum_free_gib=1
        )

    # The shared layout is sufficient to resume; no second completion marker is written.
    assert (
        settings.output_dir / "tables" / "tagged" / TAGGED_LAYOUT_FILENAME
    ).is_file()
    assert not (settings.output_dir / "tables" / "tagged" / "complete.json").exists()
    # A new Python process may serialize the same rule sets in another order.
    manifest_path = settings.output_dir / "inputs.json"
    manifest = json.loads(manifest_path.read_text())
    for case in manifest["cases"]:
        for field in ("available_lexical_fields", "available_pos"):
            case["constraints"][field].reverse()
    manifest_path.write_text(json.dumps(manifest))
    generate(settings)
    for stage in ("training", "validation", "test"):
        directory = settings.output_dir / stage
        metadata = torch.load(directory / "examples.pt", weights_only=True)
        dataset = torch.load(directory / "dataset.pt", weights_only=True)
        for case in (case for case in cases if case.stage == stage):
            flags = dataset["features"][
                metadata["profile_ids"] == case.identifier,
                COST_FEATURE_SLICES[FeatureGroup.TRAVERSAL_DIRECTION],
            ]
            assert len(flags) > 0
            assert flags.argmax(dim=1).unique().tolist() == [
                list(EdgeDirection).index(case.constraints.edge_direction)
            ]
        extra = torch.load(directory / "features-2-1.pt", weights_only=True)
        assert extra["features"].shape == (
            len(metadata["node_pairs"]),
            len(extra["schema"]),
        )
        assert metadata["dataset_sha256"] == extra["dataset_sha256"]

    # Adding target-neighborhood features must preserve labels and their content identities.
    comparison = tmp_path / "comparison"
    (comparison / "data").mkdir(parents=True)
    (comparison / "data/tables").symlink_to(
        settings.output_dir / "tables", target_is_directory=True
    )
    prepare_partition(
        ModelComparisonSettings(
            root=comparison,
            dataset=settings.output_dir,
            inputs=inputs,
            landmarks=2,
            stage="validation",
        )
    )
    assert sha256_file(comparison / "data/validation/dataset.pt") == sha256_file(
        settings.output_dir / "validation/dataset.pt"
    )
    assert sha256_file(comparison / "data/validation/examples.pt") == sha256_file(
        settings.output_dir / "validation/examples.pt"
    )

    # Model endpoint encoders must stay independent of the other endpoint for every feature selection.
    pairs = np.array([[0, 3], [0, 4], [1, 3]])
    for local, relations, paths in itertools.product((False, True), repeat=3):
        feature_settings = GraphFeatureSettings(
            landmarks=2,
            filtered_local=local,
            relation_histograms=relations,
            witness_references=2 if paths else 0,
        )
        lookup = GraphFeatureLookup.load(
            settings.output_dir / "tables", feature_settings
        )
        values = lookup.pairs(
            pairs,
            LinkLookupConstraints.from_rules(EdgeConstraints(), EdgeDirection.OUTGOING),
        )
        source_columns, target_columns = feature_settings.endpoint_columns()
        assert values.shape[1] == feature_settings.column_count == len(lookup.schema())
        np.testing.assert_array_equal(
            values[0, source_columns], values[1, source_columns]
        )
        np.testing.assert_array_equal(
            values[0, target_columns], values[2, target_columns]
        )


def test_actual_searches_allow_long_paths_and_two_outgoing_lanes(
    tmp_path: Path,
) -> None:
    """Regular search can exceed seven moves, while Collide finds a common descendant."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search_execution import (
        search_case,
    )

    graph_dir = fixture_graph(tmp_path / "graph")
    graph = load_network(
        EdgeConstraints(
            available_lexical_fields=frozenset({SelectableLexicalKey.GLOSSES}),
            available_pos=frozenset({WinkPosTag.NOUN}),
        ),
        graph_dir,
    )
    words = graph.vs["name"]
    word_ids = dict(zip(words, range(len(words))))

    def estimate(sources: np.ndarray, target: int) -> np.ndarray:
        """Use uniform-cost search so the test depends on search semantics alone."""
        return np.zeros(len(sources), dtype=np.float32)

    # The cycle needs nine forward moves, or three from the opposite root.
    regular = asyncio.run(
        search_case(graph, words, word_ids, 0, 9, estimate, 30, GameMode.REGULAR, 5)
    )
    from search_agent.search.contracts import CollideSearchPolicy

    collide = asyncio.run(
        search_case(
            graph,
            words,
            word_ids,
            0,
            9,
            estimate,
            30,
            GameMode.COLLIDE,
            5,
            CollideSearchPolicy(ordering="uniform_cost", alternate_lanes=True),
        )
    )
    assert collide["scored_words"] == 0
    assert collide["first_solution_seconds"] is not None
    assert regular["length"] == 9
    assert collide["length"] == 3


def test_target_evidence_and_compact_search_respect_joint_rule_labels(
    tmp_path: Path,
) -> None:
    """Positive local witnesses and exact routes obey the selected field/POS pairs."""
    from search_agent.search.generalised_search.algorithm import (
        GeneralisedShortestPathSearch,
    )
    from search_agent.search.generalised_search.link_lookup.array_lookup import (
        ArrayGraph,
    )
    from search_agent.search.generalised_search.scoring.heuristic.learned.features.graph.neighbourhood import (
        TargetNeighbourhood,
    )
    from search_agent.search.graph.adjacency import TaggedNeighbours

    graph_dir = fixture_graph(tmp_path / "graph")
    bundle = tmp_path / "bundle"
    tables = bundle / "tables" / "tagged"
    prepare_tagged_edges(
        graph_dir / "edges.parquet", tables, GraphIdentity.read(graph_dir)
    )
    shutil.copyfile(graph_dir / "nodes.parquet", bundle / "nodes.parquet")
    shutil.copyfile(graph_dir / "graph.json", bundle / "graph.json")
    snapshot = ArrayGraph.load(bundle / "nodes.parquet", tables)
    search = GeneralisedShortestPathSearch.bidirectional_uniform_cost(
        snapshot.outgoing,
        snapshot.incoming,
        outgoing_work=snapshot.outgoing.estimate_work,
        incoming_work=snapshot.incoming.estimate_work,
    )
    incoming, outgoing = [
        TaggedNeighbours(
            *[
                np.load(tables / f"{direction}_{name}.npy")
                for name in ("offsets", "neighbours", "tags")
            ]
        )
        for direction in ("in", "out")
    ]
    provider = TargetNeighbourhood(incoming, outgoing)

    # Include empty masks and overlapping alternate labels on the same pair.
    for form, fields, positions in itertools.product(
        (False, True),
        (
            frozenset(),
            frozenset({SelectableLexicalKey.GLOSSES}),
            frozenset(SelectableLexicalKey),
        ),
        (frozenset({WinkPosTag.NOUN}), frozenset(WinkPosTag)),
    ):
        rules = LinkLookupConstraints(
            edge_direction=EdgeDirection.OUTGOING,
            lemmatized=form,
            available_lexical_fields=fields,
            available_pos=positions,
        )
        graph = load_network(rules, graph_dir)
        saved = asyncio.run(
            snapshot.outgoing.bind_constraints(rules)(
                ["word0", "word3", "word8", "absent"]
            )
        )
        # The shared array reader must match the graph oracle for every selected label combination.
        for source in (0, 3, 8):
            expected = {
                f"word{vertex}" for vertex in graph.neighbors(source, mode="out")
            }
            assert {edge.target for edge in saved[f"word{source}"]} == expected
        assert saved["absent"] == ()
        exact = np.asarray(graph.distances())
        pairs = np.array(
            [(source, target) for source in (0, 3, 8) for target in (1, 4, 9)]
        )
        values = provider.pairs(pairs, rules)
        for (source, target), row in zip(pairs, values):
            if row[0]:
                assert graph.are_adjacent(source, target)
            if row[1] > 0:
                assert exact[source, target] <= 2
            if row[4] > 0:
                assert exact[source, target] <= 3
            route = asyncio.run(search.search(f"word{source}", f"word{target}", rules))
            assert (route is not None) == np.isfinite(exact[source, target])
            if route is not None:
                assert (
                    len(route.regular_result().start_path) - 1 == exact[source, target]
                )


def test_search_plot_reports_no_reachable_queries(tmp_path: Path) -> None:
    """Sparse-rule evaluator shards produce a diagnostic instead of failing plotting."""
    from search_agent.search.generalised_search.scoring.heuristic.learned.evaluation.search_evaluation import (
        plot_searches,
    )

    output = tmp_path / "empty-search.png"
    plot_searches(pl.DataFrame(schema={"scope": pl.String, "mode": pl.String}), output)
    assert output.is_file()
