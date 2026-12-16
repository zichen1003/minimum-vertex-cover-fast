"""Exact minimum vertex cover sizes for batches of up to 64 graphs (N <= 40).

Minimum vertex cover = N - maximum independent set (MIS), solved per
connected component with bitmask adjacency:

* sparse components: branch-and-reduce MIS search -- vertices of degree
  <= 1 are taken into the independent set at once, otherwise branch on a
  maximum-degree vertex (take it / drop it), splitting disconnected
  remainders and memoising on the vertex mask;
* denser components: maximum clique search on the complement graph with
  a greedy-colouring bound (Tomita-style), seeded by greedy independent
  sets and a clique-cover upper bound; when that bound gap is wide and
  the component is not dense, vertices are first relabelled by ascending
  degree, which makes the colouring bound much tighter.

Reads the single batch file in MAKEFUN_INPUT_DIR (fallback /input) and
writes one integer per graph to the matching .out file in
MAKEFUN_OUTPUT_DIR (fallback /output).  With no input directory it reads
stdin and prints, for local checking of the public sample.
"""

import os


def mis_sparse(adj, mask):
    """MIS size of a sparse induced subgraph, branch-and-reduce."""
    memo = {}

    def solve(key):
        if not key:
            return 0
        r = memo.get(key)
        if r is not None:
            return r
        m = key
        cnt = 0
        while True:
            maxv = -1
            maxd = -1
            forced = -1
            mm = m
            while mm:
                b = mm & -mm
                v = b.bit_length() - 1
                mm ^= b
                d = (adj[v] & m).bit_count()
                if d <= 1:
                    forced = v
                    break
                if d > maxd:
                    maxd = d
                    maxv = v
            if forced >= 0:
                # A vertex with at most one neighbour is in some MIS.
                cnt += 1
                m &= ~(adj[forced] | (1 << forced))
                if not m:
                    memo[key] = cnt
                    return cnt
                continue
            break
        # Split off one connected part if the remainder disconnected.
        comp = 0
        frontier = m & -m
        while frontier:
            comp |= frontier
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                f ^= b
                nxt |= adj[v]
            frontier = nxt & m & ~comp
        if comp != m:
            res = cnt + solve(comp) + solve(m & ~comp)
        else:
            inc = 1 + solve(m & ~(adj[maxv] | (1 << maxv)))
            exc = solve(m & ~(1 << maxv))
            res = cnt + (inc if inc > exc else exc)
        memo[key] = res
        return res

    return solve(mask)


def mis_clique(adj, comp, n, ordered=False):
    """MIS size via max-clique branch and bound on the complement graph.

    adj[v] is a neighbour bitmask over labels 0..n-1; comp is the vertex
    mask of one connected component.  Colouring the complement greedily
    partitions vertices into cliques of the original graph, so the colour
    count bounds any independent set.
    """
    cadj = [0] * n
    mm = comp
    while mm:
        b = mm & -mm
        v = b.bit_length() - 1
        mm ^= b
        cadj[v] = comp & ~adj[v] & ~b

    # Lower bounds: greedy independent sets in both label orders, and the
    # largest colour class of a greedy colouring of the original graph.
    lb = 0
    blocked = 0
    mm = comp
    while mm:
        b = mm & -mm
        v = b.bit_length() - 1
        mm ^= b
        if not blocked >> v & 1:
            lb += 1
            blocked |= adj[v] | b
    blocked = 0
    cnt = 0
    for v in range(n - 1, -1, -1):
        if comp >> v & 1 and not blocked >> v & 1:
            cnt += 1
            blocked |= adj[v] | (1 << v)
    if cnt > lb:
        lb = cnt
    p = comp
    while p:
        avail = p
        sz = 0
        while avail:
            b = avail & -avail
            v = b.bit_length() - 1
            sz += 1
            p &= ~b
            avail &= ~b
            avail &= ~adj[v]
        if sz > lb:
            lb = sz

    # Upper bound: greedy clique cover (colouring of the complement),
    # keeping the coloured vertex order for the search root.
    def cover(reverse):
        verts = []
        p = comp
        color = 0
        while p:
            color += 1
            avail = p
            cv = color << 6
            while avail:
                if reverse:
                    v = avail.bit_length() - 1
                    b = 1 << v
                else:
                    b = avail & -avail
                    v = b.bit_length() - 1
                verts.append(v | cv)
                p &= ~b
                avail &= ~b
                avail &= ~cadj[v]
        return verts, color

    verts, ub = cover(False)
    if ub == lb:
        return lb
    avg_deg = 0
    mm = comp
    while mm:
        b = mm & -mm
        v = b.bit_length() - 1
        mm ^= b
        avg_deg += (adj[v] & comp).bit_count()
    avg_deg /= comp.bit_count()
    if ub - lb > 2 and avg_deg <= 12 and not ordered:
        # Wide gap on a non-dense component: relabel by ascending degree
        # and restart; the colouring bound tightens a lot.
        vs = []
        mm = comp
        while mm:
            b = mm & -mm
            vs.append(b.bit_length() - 1)
            mm ^= b
        degs = {v: (adj[v] & comp).bit_count() for v in vs}
        if len(set(degs.values())) > 1:
            vs.sort(key=degs.__getitem__)
            pos = {v: i for i, v in enumerate(vs)}
            nadj = [0] * len(vs)
            for v in vs:
                m = adj[v] & comp
                nm = 0
                while m:
                    b = m & -m
                    nm |= 1 << pos[b.bit_length() - 1]
                    m ^= b
                nadj[pos[v]] = nm
            return mis_clique(nadj, (1 << len(vs)) - 1, len(vs), True)
    verts2, ub2 = cover(True)
    if ub2 < ub:
        verts, ub = verts2, ub2
        if ub == lb:
            return lb

    best = lb

    def expand(p_mask, depth, verts=None):
        nonlocal best
        if verts is None:
            verts = []
            p = p_mask
            color = 0
            while p:
                color += 1
                avail = p
                cv = color << 6
                while avail:
                    b = avail & -avail
                    v = b.bit_length() - 1
                    verts.append(v | cv)
                    p &= ~b
                    avail &= ~b
                    avail &= ~cadj[v]
        for i in range(len(verts) - 1, -1, -1):
            e = verts[i]
            if depth + (e >> 6) <= best:
                return
            v = e & 63
            new_p = p_mask & cadj[v]
            if new_p:
                expand(new_p, depth + 1)
            elif depth + 1 > best:
                best = depth + 1
            p_mask &= ~(1 << v)

    expand(comp, 0, verts)
    return best


def cover_size(adj, n):
    """Exact minimum vertex cover size of one graph."""
    if n == 0:
        return 0
    rest = (1 << n) - 1
    cover = 0
    while rest:
        # One connected component by bitset BFS.
        comp = 0
        frontier = rest & -rest
        while frontier:
            comp |= frontier
            nxt = 0
            f = frontier
            while f:
                b = f & -f
                v = b.bit_length() - 1
                f ^= b
                nxt |= adj[v]
            frontier = nxt & rest & ~comp
        rest &= ~comp
        k = comp.bit_count()
        if k == 1:
            continue  # isolated vertex: never in a minimum cover
        deg_sum = 0
        mm = comp
        while mm:
            b = mm & -mm
            v = b.bit_length() - 1
            mm ^= b
            deg_sum += (adj[v] & comp).bit_count()
        if deg_sum <= 4.2 * k:
            mis = mis_sparse(adj, comp)
        else:
            mis = mis_clique(adj, comp, n)
        cover += k - mis
    return cover


def solve(data):
    nums = list(map(int, data.split()))
    if not nums:
        return []
    t = nums[0]
    i = 1
    out = []
    bits = [1 << v for v in range(40)]
    for _ in range(t):
        n = nums[i]
        m = nums[i + 1]
        i += 2
        adj = [0] * n
        end = i + 2 * m
        while i < end:
            u = nums[i]
            v = nums[i + 1]
            i += 2
            if u != v:
                adj[u] |= bits[v]
                adj[v] |= bits[u]
        out.append(str(cover_size(adj, n)))
    return out


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR") or "/input"
    try:
        names = [f for f in os.listdir(in_dir) if f.endswith(".in")]
    except OSError:
        names = []
    if not names:
        with open(0, "rb") as fh:
            data = fh.read()
        print("\n".join(solve(data)))
        return
    name = sorted(names)[0]
    with open(os.path.join(in_dir, name), "rb") as fh:
        data = fh.read()
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR") or "/output"
    os.makedirs(out_dir, exist_ok=True)
    stem = name[:-3] if name.endswith(".in") else name
    with open(os.path.join(out_dir, stem + ".out"), "w") as fh:
        fh.write("\n".join(solve(data)) + "\n")


if __name__ == "__main__":
    main()
