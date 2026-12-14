"""Shared BaseFileGraph assertions for the HydraDB backend.

Mirrors the contract in ``tests/unit/test_file_graph.py``. Local and Nx keep
their own copies; this module is what the HydraDB unit fake and the live
integration test both run.
"""

from reme.enumeration import LinkScopeEnum
from reme.schema import FileFrontMatter, FileLink, FileNode


def make_node(path: str, links: list[tuple[str, str | None]] | None = None) -> FileNode:
    """Build a FileNode with the given outgoing (target_path, target_anchor) pairs."""
    return FileNode(
        path=path,
        st_mtime=1.0,
        links=[FileLink(source_path=path, target_path=target, target_anchor=anchor) for target, anchor in (links or [])],
    )


def _named(prefix: str, name: str) -> str:
    return f"{prefix}/{name}" if prefix else name


async def exercise_file_graph_contract(graph, prefix: str = "", owned: list[str] | None = None) -> list[str]:
    """Run the shared contract against an already started graph.

    ``prefix`` isolates paths when the graph is a shared server. Paths are
    appended to ``owned`` as they are created, including when a later assertion
    fails. Does not call ``clear`` or ``close``. ``rebuild_links`` rewrites
    every edge in the graph from stored payloads.
    """
    if owned is None:
        owned = []

    def path(name: str) -> str:
        full = _named(prefix, name)
        if full not in owned:
            owned.append(full)
        return full

    def node(name: str, links: list[tuple[str, str | None]] | None = None) -> FileNode:
        pairs = [(path(target), anchor) for target, anchor in (links or [])]
        return make_node(path(name), pairs)

    await graph.upsert_nodes([node("a.md", [("b.md", None)]), node("b.md")])
    got_all = await graph.get_nodes()
    if prefix:
        ours = {item.path for item in got_all if item.path.startswith(prefix + "/")}
        assert ours == {path("a.md"), path("b.md")}
    else:
        assert {item.path for item in got_all} == {path("a.md"), path("b.md")}
    got_one = await graph.get_nodes([path("a.md")])
    assert len(got_one) == 1
    assert got_one[0].path == path("a.md")
    assert await graph.get_nodes([path("nope.md")]) == []
    assert await graph.get_nodes([]) == []

    await graph.upsert_nodes([node("rep-a.md", [("rep-b.md", None)]), node("rep-b.md"), node("rep-c.md")])
    assert {link.target_path for link in await graph.get_outlinks(path("rep-a.md"))} == {path("rep-b.md")}
    edges_before = graph._n_edges
    await graph.upsert_nodes([node("rep-a.md", [("rep-b.md", None)])])
    assert graph._n_edges == edges_before
    await graph.upsert_nodes([node("rep-a.md", [("rep-c.md", None)])])
    assert {link.target_path for link in await graph.get_outlinks(path("rep-a.md"))} == {path("rep-c.md")}
    assert await graph.get_inlinks(path("rep-b.md")) == []
    assert {link.source_path for link in await graph.get_inlinks(path("rep-c.md"))} == {path("rep-a.md")}

    await graph.upsert_nodes([node("out.md", [("out-real.md", None), ("out-ghost.md", None)]), node("out-real.md")])
    all_targets = {link.target_path for link in await graph.get_outlinks(path("out.md"), scope=LinkScopeEnum.ALL)}
    assert all_targets == {path("out-real.md"), path("out-ghost.md")}
    virtual_targets = {
        link.target_path for link in await graph.get_outlinks(path("out.md"), scope=LinkScopeEnum.VIRTUAL)
    }
    assert virtual_targets == {path("out-ghost.md")}
    assert {link.target_path for link in await graph.get_outlinks(path("out.md"))} == {path("out-real.md")}

    await graph.upsert_nodes([node("src.md", [("missing.md", None)])])
    assert await graph.get_inlinks(path("missing.md")) == []
    virtual_in = await graph.get_inlinks(path("missing.md"), scope=LinkScopeEnum.VIRTUAL)
    assert {link.source_path for link in virtual_in} == {path("src.md")}
    all_in = await graph.get_inlinks(path("missing.md"), scope=LinkScopeEnum.ALL)
    assert {link.source_path for link in all_in} == {path("src.md")}
    await graph.upsert_nodes([node("missing.md")])
    assert {link.source_path for link in await graph.get_inlinks(path("missing.md"))} == {path("src.md")}
    assert await graph.get_inlinks(path("missing.md"), scope=LinkScopeEnum.VIRTUAL) == []

    await graph.upsert_nodes([node("keep-src.md", [("keep-dst.md", None)]), node("keep-dst.md")])
    assert {link.source_path for link in await graph.get_inlinks(path("keep-dst.md"))} == {path("keep-src.md")}
    await graph.delete_nodes([path("keep-dst.md")])
    assert await graph.get_nodes([path("keep-dst.md")]) == []
    assert await graph.get_inlinks(path("keep-dst.md")) == []
    virtual_in = await graph.get_inlinks(path("keep-dst.md"), scope=LinkScopeEnum.VIRTUAL)
    assert {link.source_path for link in virtual_in} == {path("keep-src.md")}
    assert await graph.get_outlinks(path("keep-src.md")) == []
    all_out = await graph.get_outlinks(path("keep-src.md"), scope=LinkScopeEnum.ALL)
    assert {link.target_path for link in all_out} == {path("keep-dst.md")}
    await graph.upsert_nodes([node("keep-dst.md")])
    assert {link.source_path for link in await graph.get_inlinks(path("keep-dst.md"))} == {path("keep-src.md")}

    await graph.upsert_nodes([node("drop-src.md", [("drop-dst.md", None)]), node("drop-dst.md")])
    await graph.delete_nodes([path("drop-src.md")])
    assert await graph.get_inlinks(path("drop-dst.md")) == []

    await graph.upsert_nodes(
        [
            node("reb-a.md", [("reb-b.md", None), ("reb-c.md", "h")]),
            node("reb-b.md"),
            node("reb-c.md"),
        ],
    )
    before_out = sorted((link.target_path, link.target_anchor) for link in await graph.get_outlinks(path("reb-a.md")))
    before_in = sorted(link.source_path for link in await graph.get_inlinks(path("reb-b.md")))
    await graph.rebuild_links()
    after_out = sorted((link.target_path, link.target_anchor) for link in await graph.get_outlinks(path("reb-a.md")))
    after_in = sorted(link.source_path for link in await graph.get_inlinks(path("reb-b.md")))
    assert before_out == after_out == [(path("reb-b.md"), None), (path("reb-c.md"), "h")]
    assert before_in == after_in == [path("reb-a.md")]

    rich_target = path("rich-target.md")
    rich = FileNode(
        path=path("rich.md"),
        st_mtime=3.5,
        chunk_ids=["c1", "c2"],
        links=[FileLink(source_path=path("rich.md"), target_path=rich_target, target_anchor="top")],
        front_matter=FileFrontMatter(name="Rich", description="A note", topic="graphs"),
    )
    await graph.upsert_nodes([node("rich-target.md"), rich])
    got_rich = await graph.get_nodes([path("rich.md")])
    assert len(got_rich) == 1
    assert got_rich[0].st_mtime == 3.5
    assert got_rich[0].chunk_ids == ["c1", "c2"]
    assert got_rich[0].front_matter.name == "Rich"
    assert got_rich[0].front_matter.description == "A note"
    assert (got_rich[0].front_matter.model_extra or {}).get("topic") == "graphs"
    assert got_rich[0].links[0].target_anchor == "top"
    assert {link.target_path for link in await graph.get_outlinks(path("rich.md"))} == {rich_target}

    return list(owned)
