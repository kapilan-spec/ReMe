"""HydraDB-backed file graph.

HydraDB is a source-available graph database (Elastic License 2.0). This
backend talks to it with the Neo4j Bolt driver ReMe already depends on. It is
not a Neo4j server and it does not accept every Cypher feature Neo4j does.

Property-graph mapping, same names as ``Neo4jFileGraph``:

    Real node:    (:File {id, path, st_mtime, name, description,
                          chunk_ids, links_json, extra_json})
    Virtual node: (:File {id, path})
    Edge:         (:File)-[:LINKS {id, idx, anchor}]->(:File)

``id`` is the upsert key HydraDB requires: a caller-supplied non-negative
integer below 2**63, derived from a blake2b hash of the canonical path (or of
``source_path + NUL + idx`` for an edge). ``links_json`` marks a real node.
Its absence marks a virtual placeholder. ``chunk_ids``, ``links_json`` and
``extra_json`` are JSON strings because HydraDB properties are scalars.
A missing anchor is stored as an empty string; null is not a property value
on the 0.5.0 server.

Statements are auto-commit ``session.run`` calls. There is no Bolt
transaction, so a crash between statements can leave edges behind the
``links_json`` payload. Node properties are written before edges are replaced,
and ``rebuild_links`` deletes edges and virtual nodes and recreates them from
``links_json``. Run that after an interrupted write.

Batches stay at or under 1024 rows, the server's admission limit. Real and
virtual nodes are distinguished in Python. HydraDB 0.5.0's documented WHERE
clause has no null test, so this backend does not send one.
"""

import hashlib
import json
import os
from typing import Any

from .base_file_graph import BaseFileGraph
from ...core.registry import R
from ...enumeration import LinkScopeEnum
from ...schema import FileLink, FileNode
from ...schema.file_node import FileFrontMatter
from ...utils.files.paths import canonical_index_path

_TYPED_FRONTMATTER_FIELDS = {"name", "description"}
_LINK_FIELDS = {"source_path", "target_path", "target_anchor"}
_REAL_PROPS = (
    "st_mtime",
    "name",
    "description",
    "chunk_ids",
    "links_json",
    "extra_json",
)
_ID_MASK = (1 << 63) - 1
BATCH_SIZE = 1024

# HydraDB 0.5.0 accepts UNWIND vertex upserts only as MERGE-by-id plus one
# SET label. Relationship MERGE is a separate batch: match the two labelled
# endpoints, MERGE the edge by id, then SET its properties. An UNWIND DELETE
# needs both endpoint ids, so outgoing edges are listed first and then deleted
# as pairs. ``count(<binding>)`` is rejected; ``count(*)`` is the form that
# ran on ghcr.io/hydra-db/hydradb:0.5.0. See cypher-compat.md at tag v0.5.0.

_Q_UPSERT_NODES = """
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:File, n.path = row.path, n.st_mtime = row.st_mtime, n.name = row.name,
    n.description = row.description, n.chunk_ids = row.chunk_ids,
    n.links_json = row.links_json, n.extra_json = row.extra_json
""".strip()

_Q_UPSERT_VIRTUAL = """
UNWIND $rows AS row
MERGE (n {id: row.id})
SET n:File, n.path = row.path
""".strip()

_Q_OUT_NEIGHBORS = """
UNWIND $rows AS row
MATCH (s:File {id: row.id})-[:LINKS]->(t)
RETURN row.id AS src, t.id AS dst
""".strip()

_Q_DELETE_EDGES = """
UNWIND $rows AS row
MATCH (s {id: row.src})-[r:LINKS]->(t {id: row.dst})
DELETE r
""".strip()

_Q_MERGE_EDGES = """
UNWIND $rows AS row
MATCH (s:File {id: row.src}), (t:File {id: row.dst})
MERGE (s)-[r:LINKS {id: row.eid}]->(t)
SET r.idx = row.idx, r.anchor = row.anchor
""".strip()

_REMOVE_REAL = ", ".join(f"f.{name}" for name in _REAL_PROPS)
_Q_DEMOTE = f"""
UNWIND $rows AS row
MATCH (f:File {{id: row.id}})
REMOVE {_REMOVE_REAL}
""".strip()

_Q_DETACH_DELETE = """
UNWIND $rows AS row
MATCH (n {id: row.id})
DETACH DELETE n
""".strip()

_Q_INBOUND_COUNT = """
MATCH (s:File)-[:LINKS]->(t:File {id: $id})
RETURN count(*) AS n
""".strip()

_Q_READ_NODE = """
MATCH (f:File {id: $id})
RETURN f.id AS id, f.path AS path, f.st_mtime AS st_mtime, f.name AS name,
       f.description AS description, f.chunk_ids AS chunk_ids,
       f.links_json AS links_json, f.extra_json AS extra_json
""".strip()

_Q_READ_ALL = """
MATCH (f:File)
RETURN f.id AS id, f.path AS path, f.st_mtime AS st_mtime, f.name AS name,
       f.description AS description, f.chunk_ids AS chunk_ids,
       f.links_json AS links_json, f.extra_json AS extra_json
""".strip()

_Q_READ_IDS = """
MATCH (f:File)
RETURN f.id AS id
""".strip()

_Q_OUTLINKS = """
MATCH (s:File {id: $id})-[r:LINKS]->(t:File)
RETURN s.links_json AS source_links, t.path AS path, t.links_json AS links_json,
       r.idx AS idx, r.anchor AS anchor
""".strip()

_Q_INLINKS = """
MATCH (s:File)-[r:LINKS]->(t:File {id: $id})
RETURN s.path AS path, s.links_json AS links_json, t.links_json AS target_links,
       r.idx AS idx, r.anchor AS anchor
""".strip()

_Q_COUNT_NODES = """
MATCH (f:File)
RETURN f.links_json AS links_json
""".strip()

_Q_COUNT_EDGES = """
MATCH (s:File)-[r:LINKS]->(t:File)
RETURN count(*) AS n
""".strip()


def generated_cypher() -> tuple[str, ...]:
    """Return every Cypher statement this backend sends."""
    return (
        _Q_UPSERT_NODES,
        _Q_UPSERT_VIRTUAL,
        _Q_OUT_NEIGHBORS,
        _Q_DELETE_EDGES,
        _Q_MERGE_EDGES,
        _Q_DEMOTE,
        _Q_DETACH_DELETE,
        _Q_INBOUND_COUNT,
        _Q_READ_NODE,
        _Q_READ_ALL,
        _Q_READ_IDS,
        _Q_OUTLINKS,
        _Q_INLINKS,
        _Q_COUNT_NODES,
        _Q_COUNT_EDGES,
    )


def path_node_id(path: str) -> int:
    """Return the stable node id for ``path`` (canonical spelling)."""
    return _stable_id(canonical_index_path(path))


def path_edge_id(source_path: str, idx: int) -> int:
    """Return the stable id of the ``idx``-th outgoing edge of ``source_path``."""
    source = canonical_index_path(source_path)
    return _stable_id(f"{source}\x00{idx}")


def _stable_id(text: str) -> int:
    digest = hashlib.blake2b(text.encode(), digest_size=8).digest()
    return int.from_bytes(digest, "big") & _ID_MASK


def _scope_allows(links_json: Any, scope: LinkScopeEnum) -> bool:
    is_real = links_json is not None
    if scope is LinkScopeEnum.ALL:
        return True
    if scope is LinkScopeEnum.REAL:
        return is_real
    return not is_real


def _anchor(value: Any) -> str | None:
    if value is None or value == "":
        return None
    return str(value)


def _as_int(value: Any) -> int:
    return int(value)


def _record(row: Any) -> dict[str, Any]:
    data = getattr(row, "data", None)
    if callable(data):
        return dict(data())
    return dict(row)


@R.register("hydradb")
class HydraDBFileGraph(BaseFileGraph):
    """HydraDB-backed file graph; trusts ``FileLink.path`` for adjacency.

    Connection params (constructor kwargs):
        uri:   bolt URL, e.g. ``bolt://localhost:7687``
        token: bearer token (falls back to ``HYDRADB_TOKEN``; required at start)
        graph: Bolt database name, which HydraDB uses as the graph id
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        token: str | None = None,
        graph: str = "default",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self._uri = uri
        self._token_arg = token
        self._token = ""
        # Bolt database name. HydraDB uses it as the graph id. Named ``_database``
        # so health_check, which treats a ``_graph`` attribute as NetworkX, reports
        # the cached counts from ``_driver`` instead.
        self._database = graph
        self._driver = None
        self._n_nodes = 0
        self._n_virtual = 0
        self._n_edges = 0

    async def _start(self) -> None:
        await super()._start()
        token = self._token_arg if self._token_arg is not None else os.environ.get("HYDRADB_TOKEN")
        self._token = token or ""
        if not self._token:
            raise ValueError(
                "HydraDB token must be provided via the 'token' argument "
                "or the HYDRADB_TOKEN environment variable.",
            )
        try:
            from neo4j import AsyncGraphDatabase
        except ImportError as exc:
            raise ImportError(
                "HydraDBFileGraph requires the neo4j driver. Install with `pip install neo4j`.",
            ) from exc
        self._driver = AsyncGraphDatabase.driver(self._uri, auth=("hydradb", self._token))
        async with self._session() as session:
            await self._refresh_counts(session)
        self.logger.info(
            f"HydraDBFileGraph '{self.name}' connected at {self._uri} "
            f"graph={self._database}: {self._n_nodes} nodes, {self._n_edges} edges, "
            f"{self._n_virtual} virtual",
        )

    async def _close(self) -> None:
        if self._driver is not None:
            await self._driver.close()
            self._driver = None
        await super()._close()

    def _session(self):
        assert self._driver is not None, "HydraDBFileGraph not started"
        return self._driver.session(database=self._database)

    async def _run(self, session, query: str, **parameters) -> list[dict[str, Any]]:
        result = await session.run(query, **parameters)
        return [_record(row) async for row in result]

    async def _run_batches(self, session, query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        found: list[dict[str, Any]] = []
        for start in range(0, len(rows), BATCH_SIZE):
            chunk = rows[start : start + BATCH_SIZE]
            if chunk:
                found.extend(await self._run(session, query, rows=chunk))
        return found

    async def _refresh_counts(self, session) -> None:
        nodes = await self._run(session, _Q_COUNT_NODES)
        edges = await self._run(session, _Q_COUNT_EDGES)
        real = sum(1 for row in nodes if row.get("links_json") is not None)
        self._n_nodes = real
        self._n_virtual = len(nodes) - real
        self._n_edges = _as_int(edges[0]["n"]) if edges else 0

    async def _delete_out_edges(self, session, node_ids: list[int]) -> None:
        if not node_ids:
            return
        pairs = await self._run_batches(
            session,
            _Q_OUT_NEIGHBORS,
            [{"id": node_id} for node_id in node_ids],
        )
        unique: dict[tuple[int, int], dict[str, int]] = {}
        for row in pairs:
            src, dst = _as_int(row["src"]), _as_int(row["dst"])
            unique[(src, dst)] = {"src": src, "dst": dst}
        await self._run_batches(session, _Q_DELETE_EDGES, list(unique.values()))

    async def _detach_delete(self, session, node_ids: list[int]) -> None:
        await self._run_batches(session, _Q_DETACH_DELETE, [{"id": node_id} for node_id in node_ids])

    async def upsert_nodes(self, nodes: list[FileNode]) -> None:
        """Write node payloads, then replace outgoing edges.

        Payloads land first. If a later edge statement is interrupted,
        ``rebuild_links`` can recreate edges from ``links_json``.
        """
        if not nodes:
            return
        by_path: dict[str, FileNode] = {}
        for node in nodes:
            canonical = self.canonical_node(node)
            by_path[canonical.path] = canonical
        ordered = list(by_path.values())
        real_rows = [self._node_row(node) for node in ordered]
        virtual_rows: list[dict[str, Any]] = []
        edge_rows: list[dict[str, Any]] = []
        seen_virtual: set[str] = set()
        for node in ordered:
            idx = 0
            for link in node.links:
                if not link.target_path:
                    continue
                target = link.target_path
                if target not in by_path and target not in seen_virtual:
                    seen_virtual.add(target)
                    virtual_rows.append({"id": path_node_id(target), "path": target})
                edge_rows.append(
                    {
                        "src": path_node_id(node.path),
                        "dst": path_node_id(target),
                        "eid": path_edge_id(node.path, idx),
                        "idx": idx,
                        "anchor": link.target_anchor or "",
                    },
                )
                idx += 1
        async with self._session() as session:
            await self._run_batches(session, _Q_UPSERT_NODES, real_rows)
            await self._run_batches(session, _Q_UPSERT_VIRTUAL, virtual_rows)
            await self._delete_out_edges(session, [row["id"] for row in real_rows])
            await self._run_batches(session, _Q_MERGE_EDGES, edge_rows)
            await self._refresh_counts(session)

    async def delete_nodes(self, paths: list[str]) -> None:
        """Drop outgoing edges, demote the node, and delete it if nothing points at it.

        The demote is a separate REMOVE. HydraDB rejects a mutation that also
        uses an optional match, which is how the Neo4j backend deletes edges
        and strips properties in one statement.
        """
        if not paths:
            return
        canonical = list(dict.fromkeys(self.canonical_path(path) for path in paths))
        node_ids = [path_node_id(path) for path in canonical]
        async with self._session() as session:
            await self._delete_out_edges(session, node_ids)
            await self._run_batches(session, _Q_DEMOTE, [{"id": node_id} for node_id in node_ids])
            orphaned: list[int] = []
            for node_id in node_ids:
                counted = await self._run(session, _Q_INBOUND_COUNT, id=node_id)
                total = _as_int(counted[0]["n"]) if counted else 0
                if total == 0:
                    orphaned.append(node_id)
            await self._detach_delete(session, orphaned)
            await self._refresh_counts(session)

    async def get_nodes(self, paths: list[str] | None = None) -> list[FileNode]:
        """Return real nodes. An explicit empty path list does not query."""
        if paths is not None and not paths:
            return []
        async with self._session() as session:
            if paths is None:
                rows = await self._run(session, _Q_READ_ALL)
                nodes = [self._row_to_node(row) for row in rows if row.get("links_json") is not None]
                nodes.sort(key=lambda node: node.path)
                return nodes
            canonical = [self.canonical_path(path) for path in paths]
            found: dict[str, FileNode] = {}
            for path in canonical:
                rows = await self._run(session, _Q_READ_NODE, id=path_node_id(path))
                for row in rows:
                    if row.get("links_json") is None:
                        continue
                    node = self._row_to_node(row)
                    found[node.path] = node
        return [found[path] for path in canonical if path in found]

    async def rebuild_links(self) -> None:
        """Recreate edges and virtual targets from each real node's ``links_json``."""
        async with self._session() as session:
            rows = await self._run(session, _Q_READ_ALL)
            real_ids: list[int] = []
            virtual_ids: list[int] = []
            real_paths: set[str] = set()
            edge_rows: list[dict[str, Any]] = []
            virtual_rows: list[dict[str, Any]] = []
            seen_virtual: set[str] = set()
            for row in rows:
                node_id = _as_int(row["id"])
                if row.get("links_json") is None:
                    virtual_ids.append(node_id)
                    continue
                real_ids.append(node_id)
                node = self._row_to_node(row)
                real_paths.add(node.path)
                idx = 0
                for link in node.links:
                    if not link.target_path:
                        continue
                    target = link.target_path
                    seen_virtual.add(target)
                    edge_rows.append(
                        {
                            "src": path_node_id(node.path),
                            "dst": path_node_id(target),
                            "eid": path_edge_id(node.path, idx),
                            "idx": idx,
                            "anchor": link.target_anchor or "",
                        },
                    )
                    idx += 1
            for target in seen_virtual:
                if target not in real_paths:
                    virtual_rows.append({"id": path_node_id(target), "path": target})
            await self._delete_out_edges(session, real_ids + virtual_ids)
            await self._detach_delete(session, virtual_ids)
            await self._run_batches(session, _Q_UPSERT_VIRTUAL, virtual_rows)
            await self._run_batches(session, _Q_MERGE_EDGES, edge_rows)
            await self._refresh_counts(session)

    async def clear(self):
        """Remove every ``:File`` node in this graph, and the edges on those nodes."""
        async with self._session() as session:
            rows = await self._run(session, _Q_READ_IDS)
            await self._detach_delete(session, [_as_int(row["id"]) for row in rows])
            await self._refresh_counts(session)

    async def get_outlinks(
        self,
        path: str,
        scope: LinkScopeEnum = LinkScopeEnum.REAL,
    ) -> list[FileLink]:
        """Outgoing links from a real ``path``. ``scope`` filters targets."""
        path = self.canonical_path(path)
        async with self._session() as session:
            rows = await self._run(session, _Q_OUTLINKS, id=path_node_id(path))
        if not rows or rows[0].get("source_links") is None:
            return []
        links: list[FileLink] = []
        for row in sorted(rows, key=lambda item: _as_int(item.get("idx") or 0)):
            if not _scope_allows(row.get("links_json"), scope):
                continue
            target = row.get("path")
            if not target:
                continue
            links.append(
                FileLink(
                    source_path=path,
                    target_path=str(target),
                    target_anchor=_anchor(row.get("anchor")),
                ),
            )
        return links

    async def get_inlinks(
        self,
        path: str,
        scope: LinkScopeEnum = LinkScopeEnum.REAL,
    ) -> list[FileLink]:
        """Incoming links to ``path`` from real sources. ``scope`` filters ``path``."""
        path = self.canonical_path(path)
        async with self._session() as session:
            rows = await self._run(session, _Q_INLINKS, id=path_node_id(path))
        if not rows or not _scope_allows(rows[0].get("target_links"), scope):
            return []
        incoming = [row for row in rows if row.get("links_json") is not None and row.get("path")]
        incoming.sort(key=lambda item: (str(item.get("path")), _as_int(item.get("idx") or 0)))
        return [
            FileLink(
                source_path=str(row["path"]),
                target_path=path,
                target_anchor=_anchor(row.get("anchor")),
            )
            for row in incoming
        ]

    @staticmethod
    def _node_row(node: FileNode) -> dict[str, Any]:
        front_matter = node.front_matter
        extras = dict(front_matter.__pydantic_extra__ or {})
        return {
            "id": path_node_id(node.path),
            "path": node.path,
            "st_mtime": float(node.st_mtime),
            "name": front_matter.name or "",
            "description": front_matter.description or "",
            "chunk_ids": json.dumps(list(node.chunk_ids or [])),
            "links_json": json.dumps(
                [link.model_dump(exclude_none=True) for link in node.links],
                ensure_ascii=False,
            ),
            "extra_json": json.dumps(extras, ensure_ascii=False, sort_keys=True),
        }

    @staticmethod
    def _row_to_node(row: dict[str, Any]) -> FileNode:
        try:
            extras = json.loads(row.get("extra_json") or "{}")
        except json.JSONDecodeError:
            extras = {}
        if not isinstance(extras, dict):
            extras = {}
        try:
            links_raw = json.loads(row.get("links_json") or "[]")
        except json.JSONDecodeError:
            links_raw = []
        links: list[FileLink] = []
        for link in links_raw:
            if not isinstance(link, dict):
                continue
            clean = {key: value for key, value in link.items() if key in _LINK_FIELDS}
            clean.setdefault("source_path", row["path"])
            if not clean.get("target_path"):
                continue
            try:
                links.append(FileLink(**clean))
            except (TypeError, ValueError):
                continue
        chunk_raw = row.get("chunk_ids")
        chunk_ids: list[str] = []
        if isinstance(chunk_raw, list):
            chunk_ids = [str(item) for item in chunk_raw]
        elif isinstance(chunk_raw, str) and chunk_raw:
            try:
                parsed = json.loads(chunk_raw)
            except json.JSONDecodeError:
                parsed = []
            if isinstance(parsed, list):
                chunk_ids = [str(item) for item in parsed]
        front_matter: dict[str, Any] = {
            "name": row.get("name") or "",
            "description": row.get("description") or "",
        }
        front_matter.update(
            {key: value for key, value in extras.items() if key not in _TYPED_FRONTMATTER_FIELDS},
        )
        return FileNode(
            path=str(row["path"]),
            st_mtime=float(row.get("st_mtime") or 0.0),
            links=links,
            chunk_ids=chunk_ids,
            front_matter=FileFrontMatter(**front_matter),
        )
