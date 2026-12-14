"""Live HydraDB file-graph contract.

Skipped unless ``HYDRADB_URI`` and ``HYDRADB_TOKEN`` are set. ``rebuild_links``
rewrites every edge in the graph, and ``clear`` deletes every ``:File`` node,
so those steps run only when the graph has no real nodes yet.

The null-predicate probe records whether HydraDB 0.5.0 accepts ``IS NULL`` and
``IS NOT NULL``. The backend does not send either form; the probe only reports
what this server does.
"""

import os
from uuid import uuid4

import pytest

from reme.components.file_graph.hydradb_file_graph import HydraDBFileGraph, _Q_INLINKS, path_node_id
from tests.unit.file_graph_contract import exercise_file_graph_contract, make_node

_URI = os.environ.get("HYDRADB_URI")
_TOKEN = os.environ.get("HYDRADB_TOKEN")
_GRAPH = os.environ.get("HYDRADB_GRAPH", "default")

pytestmark = pytest.mark.skipif(
    not _URI or not _TOKEN,
    reason="Set HYDRADB_URI and HYDRADB_TOKEN to run the live HydraDB file-graph contract.",
)


def _open() -> HydraDBFileGraph:
    return HydraDBFileGraph(uri=_URI, token=_TOKEN, graph=_GRAPH)


async def _delete_owned(graph: HydraDBFileGraph, paths: list[str]) -> None:
    if graph.is_started and paths:
        await graph.delete_nodes(list(dict.fromkeys(paths)))


@pytest.mark.asyncio
async def test_live_contract_and_clear():
    """Shared contract, then clear, on a graph that does not already hold files."""
    graph = _open()
    await graph.start()
    owned: list[str] = []
    prefix = f"hydradb-it/{uuid4().hex}"
    try:
        existing = await graph.get_nodes()
        if existing:
            pytest.skip("graph already has File nodes; refusing to rebuild or clear them")
        await exercise_file_graph_contract(graph, prefix=prefix, owned=owned)
        await graph.clear()
        assert await graph.get_nodes() == []
        assert graph._n_nodes == 0
        assert graph._n_edges == 0
        assert graph._n_virtual == 0
    finally:
        await _delete_owned(graph, owned)
        if graph.is_started:
            await graph.close()


@pytest.mark.asyncio
async def test_live_reopen_keeps_nodes():
    """A new client sees nodes written by the previous one."""
    prefix = f"hydradb-it/{uuid4().hex}"
    graph = _open()
    await graph.start()
    owned = [f"{prefix}/a.md", f"{prefix}/b.md"]
    try:
        await graph.upsert_nodes(
            [
                make_node(f"{prefix}/a.md", [(f"{prefix}/b.md", None)]),
                make_node(f"{prefix}/b.md"),
            ],
        )
        await graph.close()
        reopened = _open()
        await reopened.start()
        try:
            paths = {node.path for node in await reopened.get_nodes()}
            assert {f"{prefix}/a.md", f"{prefix}/b.md"} <= paths
            inlinks = await reopened.get_inlinks(f"{prefix}/b.md")
            assert {link.source_path for link in inlinks} == {f"{prefix}/a.md"}
        finally:
            await _delete_owned(reopened, owned)
            await reopened.close()
    finally:
        if graph.is_started:
            await _delete_owned(graph, owned)
            await graph.close()


@pytest.mark.asyncio
async def test_live_edge_upsert_is_idempotent():
    """Re-upserting one LINKS edge does not leave a second edge behind."""
    prefix = f"hydradb-it/{uuid4().hex}"
    source = f"{prefix}/a.md"
    target = f"{prefix}/b.md"
    graph = _open()
    await graph.start()
    try:
        await graph.upsert_nodes([make_node(source, [(target, None)]), make_node(target)])
        edges_after_first = graph._n_edges
        await graph.upsert_nodes([make_node(source, [(target, "intro")])])
        assert graph._n_edges == edges_after_first
        links = await graph.get_outlinks(source)
        assert len(links) == 1
        assert links[0].target_path == target
        assert links[0].target_anchor == "intro"
    finally:
        await _delete_owned(graph, [source, target])
        if graph.is_started:
            await graph.close()


@pytest.mark.asyncio
async def test_live_inbound_hop_and_unwind_delete():
    """Inbound lookup uses a fixed id on the right, and a later upsert drops the old edge."""
    prefix = f"hydradb-it/{uuid4().hex}"
    source = f"{prefix}/a.md"
    target = f"{prefix}/b.md"
    other = f"{prefix}/c.md"
    graph = _open()
    await graph.start()
    try:
        await graph.upsert_nodes([make_node(source, [(target, None)]), make_node(target)])
        async with graph._session() as session:
            result = await session.run(_Q_INLINKS, id=path_node_id(target))
            rows = [record.data() async for record in result]
        assert any(row.get("path") == source for row in rows)
        await graph.upsert_nodes([make_node(source, [(other, None)]), make_node(other)])
        assert await graph.get_inlinks(target) == []
        assert {link.source_path for link in await graph.get_inlinks(other)} == {source}
    finally:
        await _delete_owned(graph, [source, target, other])
        if graph.is_started:
            await graph.close()


@pytest.mark.asyncio
async def test_live_async_driver_handshake():
    """start() opens an async Bolt session and can read back a node it just wrote."""
    prefix = f"hydradb-it/{uuid4().hex}"
    path = f"{prefix}/handshake.md"
    graph = _open()
    await graph.start()
    try:
        assert graph.is_started
        assert graph._driver is not None
        await graph.upsert_nodes([make_node(path)])
        async with graph._session() as session:
            result = await session.run(
                "MATCH (f:File {id: $id}) RETURN f.path AS path",
                id=path_node_id(path),
            )
            rows = [record.data() async for record in result]
        assert [row.get("path") for row in rows] == [path]
    finally:
        await _delete_owned(graph, [path])
        if graph.is_started:
            await graph.close()


@pytest.mark.asyncio
async def test_live_is_null_and_is_not_null():
    """Report whether this server accepts IS NULL and IS NOT NULL.

    HydraDB 0.5.0's compatibility notes reject both. The file-graph backend
    filters missing properties in Python either way. This probe does not fail
    when the server rejects the predicate; it fails only when the probe itself
    cannot tell which happened.
    """
    prefix = f"hydradb-it/{uuid4().hex}"
    path = f"{prefix}/null-probe.md"
    graph = _open()
    await graph.start()
    outcome: dict[str, str] = {}
    try:
        await graph.upsert_nodes([make_node(path)])
        node_id = path_node_id(path)
        probes = {
            "IS NULL": "MATCH (f:File {id: $id}) WHERE f.missing_prop IS NULL RETURN f.path AS path",
            "IS NOT NULL": "MATCH (f:File {id: $id}) WHERE f.path IS NOT NULL RETURN f.path AS path",
        }
        async with graph._session() as session:
            for label, query in probes.items():
                try:
                    result = await session.run(query, id=node_id)
                    rows = [record.data() async for record in result]
                    outcome[label] = f"accepted rows={len(rows)}"
                except Exception as exc:  # noqa: BLE001 - the probe records the server's rejection
                    outcome[label] = f"rejected {type(exc).__name__}: {exc}"
        print(f"HYDRADB_NULL_PREDICATE {outcome}")
        assert set(outcome) == {"IS NULL", "IS NOT NULL"}
        for label, detail in outcome.items():
            assert detail.startswith("accepted") or detail.startswith("rejected"), label
    finally:
        await _delete_owned(graph, [path])
        if graph.is_started:
            await graph.close()
