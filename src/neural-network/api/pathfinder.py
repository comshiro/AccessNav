from typing import Dict, List, Optional, Tuple
import heapq


def compute_shortest_path(graph: Dict, source: str, target: str, excluded_segments: Optional[List[str]] = None) -> Optional[Tuple[List[str], float]]:
    """
    Compute shortest path using Dijkstra's algorithm on a simple graph structure.

    Graph format:
    {
        "nodes": [{"id": "n1" , "x": 0.0, "y": 0.0}, ...],
        "edges": [{"u": "n1", "v": "n2", "weight": 12.3, "segment_id": "s123"}, ...]
    }

    excluded_segments: list of segment_id strings to ignore when computing route.
    Returns (path_node_ids, total_weight) or None if no path found.
    """
    if excluded_segments is None:
        excluded_segments = []

    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    adj = {nid: [] for nid in nodes}

    for e in graph.get("edges", []):
        seg = e.get("segment_id")
        if seg and seg in excluded_segments:
            continue
        u = e.get("u")
        v = e.get("v")
        w = float(e.get("weight", 1.0))
        if u in nodes and v in nodes:
            adj[u].append((v, w))
            adj[v].append((u, w))

    if source not in nodes or target not in nodes:
        return None

    # Dijkstra
    dist = {nid: float("inf") for nid in nodes}
    prev = {nid: None for nid in nodes}
    dist[source] = 0.0
    heap = [(0.0, source)]

    while heap:
        d, u = heapq.heappop(heap)
        if d > dist[u]:
            continue
        if u == target:
            break
        for v, w in adj.get(u, []):
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(heap, (nd, v))

    if dist[target] == float("inf"):
        return None

    # Reconstruct path
    path = []
    cur = target
    while cur is not None:
        path.append(cur)
        cur = prev[cur]
    path.reverse()

    return path, dist[target]
