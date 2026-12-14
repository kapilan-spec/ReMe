"""HydraDB file-graph contract against an in-memory Bolt fake.

The fake interprets the exact statements ``HydraDBFileGraph`` sends. It is not
a second implementation of the graph; unknown Cypher fails the test.
"""

# pylint: disable=protected-access

import hashlib
from pathlib import Path

import pytest

from reme.components.file_graph.hydradb_file_graph import (
    BATCH_SIZE,
    HydraDBFileGraph,
    generated_cypher,
    path_edge_id,
    path_node_id,
)
from reme.core.registry import R
from reme.enumeration import ComponentEnum, LinkScopeEnum
from reme.schema import FileFrontMatter, FileNode
from reme.steps.common.health_check import _file_graph_status
from tests.unit.file_graph_contract import exercise_file_graph_contract, make_node

_FORBIDDEN = (
    "OPTIONAL MATCH",
    "RETURN *",
    "CONTAINS",
    "ENDS WITH",
    "CREATE CONSTRAINT",
    "]-(",
    "IS NULL",
    "IS NOT NULL",
    "execute_write",
    "execute_read",
    "begin_transaction",
)


def _norm(query: str) -> str:
    return " ".join(query.split())


class _Record(dict):
    """Mapping result row, including the ``data()`` method the driver exposes."""

    def data(self):
        return dict(self)


class _Result:
    def __init__(self, rows: list[dict]):
        self._rows = rows

    def __aiter__(self):
        return self._iterate()

    async def _iterate(self):
        for row in self._rows:
            yield _Record(row)


class FakeStore:
    """Nodes and edges addressed the way the HydraDB statements address them."""

    def __init__(self):
        self.nodes: dict[int, dict] = {}
        self.edges: dict[int, dict] = {}
        self.queries: list[tuple[str, dict]] = []
        self.drivers: list[dict] = []
        self.databases: list[str | None] = []
        self.closed = 0

    def reset_log(self) -> None:
        self.queries.clear()


class _Session:
    def __init__(self, store: FakeStore):
        self.store = store

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_args):
        return False

    async def run(self, query, parameters=None, **kwargs):
        params: dict = {}
        if isinstance(parameters, dict):
            params.update(parameters)
        params.update(kwargs)
        normalized = _norm(query)
        self.store.queries.append((normalized, params))
        handler = _HANDLERS.get(normalized)
        if handler is None:
            raise AssertionError(f"unexpected cypher: {normalized}")
        return _Result(handler(self.store, params))


class _Driver:
    def __init__(self, store: FakeStore):
        self.store = store

    def session(self, database=None, **_kwargs):
        self.store.databases.append(database)
        return _Session(self.store)

    async def close(self):
        self.store.closed += 1


def _handlers() -> dict:
    from reme.components.file_graph import hydradb_file_graph as hydra

    def upsert_nodes(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            store.nodes[int(row["id"])] = dict(row)
        return []

    def upsert_virtual(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            node_id = int(row["id"])
            current = store.nodes.get(node_id)
            if current is None:
                store.nodes[node_id] = {"id": node_id, "path": row["path"]}
            else:
                current["path"] = row["path"]
        return []

    def out_neighbors(store: FakeStore, params: dict) -> list[dict]:
        rows = []
        for row in params["rows"]:
            src = int(row["id"])
            for edge in store.edges.values():
                if edge["src"] == src:
                    rows.append({"src": src, "dst": edge["dst"]})
        return rows

    def delete_edges(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            src, dst = int(row["src"]), int(row["dst"])
            for edge_id, edge in list(store.edges.items()):
                if edge["src"] == src and edge["dst"] == dst:
                    del store.edges[edge_id]
        return []

    def merge_edges(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            src, dst = int(row["src"]), int(row["dst"])
            if src not in store.nodes or dst not in store.nodes:
                raise AssertionError(f"MERGE edge missing endpoint src={src} dst={dst}")
            edge_id = int(row["eid"])
            store.edges[edge_id] = {
                "eid": edge_id,
                "src": src,
                "dst": dst,
                "idx": int(row["idx"]),
                "anchor": row["anchor"],
            }
        return []

    def demote(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            node = store.nodes.get(int(row["id"]))
            if node is None:
                continue
            for key in ("st_mtime", "name", "description", "chunk_ids", "links_json", "extra_json"):
                node.pop(key, None)
        return []

    def detach_delete(store: FakeStore, params: dict) -> list[dict]:
        for row in params["rows"]:
            node_id = int(row["id"])
            store.nodes.pop(node_id, None)
            for edge_id, edge in list(store.edges.items()):
                if edge["src"] == node_id or edge["dst"] == node_id:
                    del store.edges[edge_id]
        return []

    def inbound_count(store: FakeStore, params: dict) -> list[dict]:
        node_id = int(params["id"])
        total = sum(1 for edge in store.edges.values() if edge["dst"] == node_id)
        return [{"n": total}]

    def project(node: dict) -> dict:
        return {
            "id": node.get("id"),
            "path": node.get("path"),
            "st_mtime": node.get("st_mtime"),
            "name": node.get("name"),
            "description": node.get("description"),
            "chunk_ids": node.get("chunk_ids"),
            "links_json": node.get("links_json"),
            "extra_json": node.get("extra_json"),
        }

    def read_node(store: FakeStore, params: dict) -> list[dict]:
        node = store.nodes.get(int(params["id"]))
        return [project(node)] if node is not None else []

    def read_all(store: FakeStore, _params: dict) -> list[dict]:
        return [project(node) for node in store.nodes.values()]

    def read_ids(store: FakeStore, _params: dict) -> list[dict]:
        return [{"id": node["id"]} for node in store.nodes.values()]

    def outlinks(store: FakeStore, params: dict) -> list[dict]:
        src = int(params["id"])
        source = store.nodes.get(src)
        if source is None:
            return []
        rows = []
        for edge in store.edges.values():
            if edge["src"] != src:
                continue
            target = store.nodes.get(edge["dst"])
            if target is None:
                continue
            rows.append(
                {
                    "source_links": source.get("links_json"),
                    "path": target.get("path"),
                    "links_json": target.get("links_json"),
                    "idx": edge["idx"],
                    "anchor": edge["anchor"],
                },
            )
        return rows

    def inlinks(store: FakeStore, params: dict) -> list[dict]:
        dst = int(params["id"])
        target = store.nodes.get(dst)
        if target is None:
            return []
        rows = []
        for edge in store.edges.values():
            if edge["dst"] != dst:
                continue
            source = store.nodes.get(edge["src"])
            if source is None:
                continue
            rows.append(
                {
                    "path": source.get("path"),
                    "links_json": source.get("links_json"),
                    "target_links": target.get("links_json"),
                    "idx": edge["idx"],
                    "anchor": edge["anchor"],
                },
            )
        return rows

    def count_nodes(store: FakeStore, _params: dict) -> list[dict]:
        return [{"links_json": node.get("links_json")} for node in store.nodes.values()]

    def count_edges(store: FakeStore, _params: dict) -> list[dict]:
        return [{"n": len(store.edges)}]

    return {
        _norm(hydra._Q_UPSERT_NODES): upsert_nodes,
        _norm(hydra._Q_UPSERT_VIRTUAL): upsert_virtual,
        _norm(hydra._Q_OUT_NEIGHBORS): out_neighbors,
        _norm(hydra._Q_DELETE_EDGES): delete_edges,
        _norm(hydra._Q_MERGE_EDGES): merge_edges,
        _norm(hydra._Q_DEMOTE): demote,
        _norm(hydra._Q_DETACH_DELETE): detach_delete,
        _norm(hydra._Q_INBOUND_COUNT): inbound_count,
        _norm(hydra._Q_READ_NODE): read_node,
        _norm(hydra._Q_READ_ALL): read_all,
        _norm(hydra._Q_READ_IDS): read_ids,
        _norm(hydra._Q_OUTLINKS): outlinks,
        _norm(hydra._Q_INLINKS): inlinks,
        _norm(hydra._Q_COUNT_NODES): count_nodes,
        _norm(hydra._Q_COUNT_EDGES): count_edges,
    }


_HANDLERS = _handlers()


def _install_fake(monkeypatch, store: FakeStore) -> None:
    import sys
    import types

    module = types.ModuleType("neo4j")

    class AsyncGraphDatabase:
        @staticmethod
        def driver(uri, auth=None, **_kwargs):
            store.drivers.append({"uri": uri, "auth": auth})
            return _Driver(store)

    module.AsyncGraphDatabase = AsyncGraphDatabase
    monkeypatch.setitem(sys.modules, "neo4j", module)


def _graph(**kwargs) -> HydraDBFileGraph:
    params = {"token": "unit-token", "uri": "bolt://fake:7687", "graph": "default"}
    params.update(kwargs)
    return HydraDBFileGraph(**params)


@pytest.fixture
def store(monkeypatch) -> FakeStore:
    fake = FakeStore()
    _install_fake(monkeypatch, fake)
    return fake


def _assert_generated(queries: list[tuple[str, dict]]) -> None:
    allowed = {_norm(text) for text in generated_cypher()}
    for query, _params in queries:
        assert query in allowed
        for forbidden in _FORBIDDEN:
            assert forbidden not in query


def test_path_ids_are_stable_63_bit_integers():
    """Ids come from blake2b of the canonical path and stay in the signed range."""
    path = "notes/a.md"
    digest = hashlib.blake2b(path.encode(), digest_size=8).digest()
    expected = int.from_bytes(digest, "big") & ((1 << 63) - 1)
    assert path_node_id(path) == expected
    assert path_node_id("notes\\a.md") == expected
    assert path_node_id(path) == path_node_id(path)
    assert 0 <= expected < 2**63
    edge = hashlib.blake2b(f"{path}\x00{0}".encode(), digest_size=8).digest()
    assert path_edge_id(path, 0) == int.from_bytes(edge, "big") & ((1 << 63) - 1)
    assert path_edge_id("notes\\a.md", 0) == path_edge_id(path, 0)
    assert path_edge_id(path, 0) != path_edge_id(path, 1)
    assert 0 <= path_edge_id(path, 1) < 2**63


def test_generated_cypher_stays_inside_hydradb_0_5_0():
    """Statements avoid the Cypher HydraDB 0.5.0 rejects, including managed transactions."""
    module_path = Path(__file__).resolve().parents[2] / "reme" / "components" / "file_graph" / "hydradb_file_graph.py"
    text = module_path.read_text(encoding="utf-8")
    for token in ("execute_write", "execute_read", "begin_transaction"):
        assert token not in text
    for statement in generated_cypher():
        for forbidden in _FORBIDDEN:
            assert forbidden not in statement
    assert len(generated_cypher()) == 15


def test_hydradb_backend_is_registered():
    assert R.get(ComponentEnum.FILE_GRAPH, "hydradb") is HydraDBFileGraph


@pytest.mark.asyncio
async def test_missing_token_fails_at_start(monkeypatch):
    monkeypatch.delenv("HYDRADB_TOKEN", raising=False)
    graph = HydraDBFileGraph(token=None)
    with pytest.raises(ValueError, match="HYDRADB_TOKEN"):
        await graph.start()


@pytest.mark.asyncio
async def test_missing_neo4j_driver_fails_at_start(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def _guarded(name, *args, **kwargs):
        if name == "neo4j" or name.startswith("neo4j."):
            raise ImportError("no neo4j")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _guarded)
    graph = HydraDBFileGraph(token="unit-token")
    with pytest.raises(ImportError, match="neo4j"):
        await graph.start()


@pytest.mark.asyncio
async def test_contract_against_fake_bolt(store: FakeStore):
    graph = _graph()
    await graph.start()
    try:
        assert store.drivers[0]["auth"] == ("hydradb", "unit-token")
        assert store.drivers[0]["uri"] == "bolt://fake:7687"
        assert store.databases[0] == "default"
        await exercise_file_graph_contract(graph)
        _assert_generated(store.queries)
        status = _file_graph_status(graph)
        assert status["is_started"] is True
        assert status["n_nodes"] == graph._n_nodes
        assert status["n_edges"] == graph._n_edges
        assert status["n_virtual"] == graph._n_virtual
        await graph.clear()
        assert await graph.get_nodes() == []
        assert graph._n_nodes == 0
        assert graph._n_edges == 0
        assert graph._n_virtual == 0
    finally:
        await graph.close()
    assert graph._driver is None
    assert store.closed == 1


@pytest.mark.asyncio
async def test_reopen_reads_the_same_store(store: FakeStore):
    graph = _graph()
    await graph.start()
    await graph.upsert_nodes([make_node("a.md", [("b.md", None)]), make_node("b.md")])
    await graph.close()

    reopened = _graph()
    await reopened.start()
    try:
        assert sorted(node.path for node in await reopened.get_nodes()) == ["a.md", "b.md"]
        assert {link.source_path for link in await reopened.get_inlinks("b.md")} == {"a.md"}
    finally:
        await reopened.close()


@pytest.mark.asyncio
async def test_batches_split_at_1024(store: FakeStore):
    graph = _graph()
    await graph.start()
    try:
        await graph.upsert_nodes([make_node(f"n{index}.md") for index in range(BATCH_SIZE + 1)])
        from reme.components.file_graph import hydradb_file_graph as hydra

        upserts = [params for query, params in store.queries if query == _norm(hydra._Q_UPSERT_NODES)]
        assert [len(params["rows"]) for params in upserts] == [BATCH_SIZE, 1]
        store.reset_log()
        links = [(f"t{index}.md", None) for index in range(BATCH_SIZE + 1)]
        await graph.upsert_nodes([make_node("src.md", links)])
        merges = [params for query, params in store.queries if query == _norm(hydra._Q_MERGE_EDGES)]
        virtuals = [params for query, params in store.queries if query == _norm(hydra._Q_UPSERT_VIRTUAL)]
        assert [len(params["rows"]) for params in merges] == [BATCH_SIZE, 1]
        assert [len(params["rows"]) for params in virtuals] == [BATCH_SIZE, 1]
        _assert_generated(store.queries)
    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_repeated_upsert_does_not_duplicate_edges(store: FakeStore):
    graph = _graph()
    await graph.start()
    try:
        await graph.upsert_nodes([make_node("a.md", [("b.md", None)]), make_node("b.md")])
        assert graph._n_edges == 1
        await graph.upsert_nodes([make_node("a.md", [("b.md", "section")])])
        assert graph._n_edges == 1
        links = await graph.get_outlinks("a.md")
        assert len(links) == 1
        assert links[0].target_anchor == "section"
        assert len(store.edges) == 1
    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_canonical_path_is_the_stored_identity(store: FakeStore):
    graph = _graph()
    await graph.start()
    try:
        await graph.upsert_nodes([make_node("dir\\a.md", [("dir\\b.md", None)])])
        assert [node.path for node in await graph.get_nodes()] == ["dir/a.md"]
        outlinks = await graph.get_outlinks("dir\\a.md", scope=LinkScopeEnum.ALL)
        assert {link.target_path for link in outlinks} == {"dir/b.md"}
    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_empty_get_nodes_does_not_query(store: FakeStore):
    graph = _graph()
    await graph.start()
    try:
        before = len(store.queries)
        assert await graph.get_nodes([]) == []
        assert len(store.queries) == before
        assert await graph.upsert_nodes([]) is None
        assert len(store.queries) == before
    finally:
        await graph.close()


@pytest.mark.asyncio
async def test_custom_graph_name_is_the_bolt_database(store: FakeStore):
    graph = _graph(graph="notes")
    await graph.start()
    try:
        assert store.databases[0] == "notes"
        assert graph._database == "notes"
    finally:
        await graph.close()


def test_front_matter_model_accepts_extra_keys():
    node = FileNode(path="a.md", st_mtime=1.0, front_matter=FileFrontMatter(name="N", topic="graphs"))
    assert node.front_matter.model_extra["topic"] == "graphs"
