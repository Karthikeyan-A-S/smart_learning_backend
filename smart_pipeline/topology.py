"""Trace maximal skeleton chains and resolve electrical continuity per arm."""
from itertools import combinations
import math

import cv2
import networkx as nx
import numpy as np
from scipy.spatial import cKDTree


def chains(skeleton, distance):
    ys, xs = np.nonzero(skeleton)
    pixels = set(zip(xs.tolist(), ys.tolist()))
    graph = nx.Graph()
    graph.add_nodes_from(sorted(pixels))
    for x, y in graph:
        for dx, dy in [(1, 0), (0, 1), (1, 1), (-1, 1)]:
            q = x+dx, y+dy
            if q in pixels and not (dx and dy and ((x+dx, y) in pixels or (x, y+dy) in pixels)):
                graph.add_edge((x, y), q)
    junctions = {p for p, degree in graph.degree if degree > 2}
    # Thick raster crossings often thin into two degree-three pixels
    # separated by a short chain. Treat that whole stroke-width region
    # as one intersection before counting or pairing its external arms.
    interior = set()
    for p in sorted(junctions):
        limit = max(2, math.ceil(2 * distance[p[1],p[0]]))
        for q in graph[p]:
            prev, cur, chain = p, q, []
            while graph.degree[cur] == 2 and len(chain) < limit:
                chain.append(cur)
                nxt = next(k for k in graph[cur] if k != prev)
                prev, cur = cur, nxt
            if cur in junctions and cur != p:
                interior.update(chain)
    junctions.update(interior)
    clusters = list(nx.connected_components(graph.subgraph(junctions)))
    clusters.extend({p} for p, degree in graph.degree if degree < 2)
    for island in nx.connected_components(graph):
        if all(graph.degree[p] == 2 for p in island):
            clusters.append({min(island)})
    owner = {p: i for i, cluster in enumerate(clusters) for p in cluster}
    centers = [min(cluster, key=lambda p: (math.dist(p, mean), p))
               for cluster in clusters for mean in [np.mean(list(cluster), axis=0)]]
    seen = set()
    paths = []
    def add_path(start, end, points):
        paths.append({"id": len(paths), "nodes": [start, end], "points": points})
    for i, cluster in enumerate(clusters):
        for p in sorted(cluster):
            if not graph.degree[p]:
                add_path(i, i, [p])
            for q in sorted(graph[p]):
                if owner.get(q) == i or (p, q) in seen:
                    continue
                points = nx.shortest_path(graph.subgraph(cluster), centers[i], p)
                prev, cur = p, q
                while True:
                    seen.update([(prev, cur), (cur, prev)])
                    points.append(cur)
                    if cur in owner:
                        break
                    nxt = next(k for k in graph[cur] if k != prev)
                    prev, cur = cur, nxt
                j = owner[cur]
                points += nx.shortest_path(graph.subgraph(clusters[j]), cur, centers[j])[1:]
                add_path(i, j, points)
    return centers, paths


def topology(skeleton, evidence, wires, pins, bridge_boxes=()):
    distance = cv2.distanceTransform(evidence, cv2.DIST_L2, 5)
    centers, paths = chains(skeleton, distance)
    net = nx.Graph()
    net.add_nodes_from(range(len(paths)))
    arms = [[] for _ in centers]
    for path in paths:
        for end, node in enumerate(path["nodes"]):
            points = path["points"] if end == 0 else path["points"][::-1]
            arms[node].append((path["id"], points))
    crossings = []
    for node, outgoing in enumerate(arms):
        ids = [idx for idx, _ in outgoing]
        if len(ids) >= 3:
            x, y = centers[node]
            vectors, widths = [], []
            for _, pts in outgoing:
                target = pts[min(len(pts)-1, 12)]
                vector = np.subtract(target, (x, y))
                vectors.append(vector / max(1, np.linalg.norm(vector)))
                widths.extend(distance[b, a] for a, b in pts[5:15])
            ratio = float(distance[y, x] / max(1, np.median(widths) if widths else 1))
            # Thinning can displace the junction from the center of its dot.
            # Compare local peak and arm radii with half-pixel edge correction.
            arm = float(np.median(widths)) if widths else 0
            dot = False
            if len(ids)>=4 and arm >= 2:
                r = math.ceil(arm)
                peak = distance[max(0,y-r):y+r+1,max(0,x-r):x+r+1].max()
                dot = (float(peak)-.5)/(arm-.5) >= 2.05
            bridge = any(l <= x < r and t <= y < b for l, t, r, b in bridge_boxes)
            decision = "join"
            uncertain = len(ids) > 4
            pairs = list(combinations(ids, 2))
            # A printed junction dot can thin into short spurs. Only count
            # branches that leave the dot, reach a pin or reach another node.
            radius = min(7, max(2, math.ceil(2.5*arm)))
            spurs = set()
            if len(ids)>=4 and not bridge and arm>=1.5:
                for idx,pts in outgoing:
                    start,end=paths[idx]["nodes"]
                    tip=end if start==node else start
                    if (len(pts)<=radius+2 and math.dist(pts[0],pts[-1])<=radius
                            and len(arms[tip])==1
                            and not any(math.dist(pts[-1],p["point"])<=max(3,p["contact_width"]) for p in pins)):
                        spurs.add(idx)
            if spurs and len(ids)-len(spurs) in (3,4):
                # Keep the ink in the joined group. Never turn four real
                # unmarked conductors into a junction just because of a spur.
                if len(ids)-len(spurs)==3 or dot or ratio>=1.85:
                    ids=[idx for idx in ids if idx not in spurs]
                    uncertain=False
            if len(ids) == 4 and (bridge or (ratio < 1.85 and not dot)):
                options = [((0, i), tuple(k for k in (1, 2, 3) if k != i)) for i in (1, 2, 3)]
                best = min(options, key=lambda pairs: sum(np.dot(vectors[a], vectors[b]) for a,b in pairs))
                pairs = [(ids[a], ids[b]) for a,b in best]
                decision, uncertain = "pass_through", not bridge
            elif len(ids) == 4:
                uncertain = ratio < 2.2 and not dot
            crossings.append(dict(point=(x, y), decision=decision, uncertain=uncertain,
                                  center_to_arm_radius=round(ratio, 3), curved_symbol=bridge,
                                  arm_paths=ids, joined_path_pairs=pairs))
            net.add_edges_from(pairs)
        elif len(ids) == 2:
            net.add_edge(*ids)
    # At a drawn jump one conductor can have a visible gap. A detector box
    # plus two facing endpoints supports a virtual link across that gap.
    for box in bridge_boxes:
        l, t, r, b = box
        candidates = []
        for i, (x, y) in enumerate(centers):
            if l-2 <= x <= r+2 and t-2 <= y <= b+2 and len(arms[i]) == 1:
                idx, pts = arms[i][0]
                direction = np.subtract(pts[0], pts[min(len(pts)-1, 5)])
                candidates.append((idx, (x, y), direction / max(1, np.linalg.norm(direction))))
        matches = []
        for (a, p, v), (c, q, w) in combinations(candidates, 2):
            delta = np.subtract(q, p)
            delta = delta/max(1, np.linalg.norm(delta))
            if a != c and v @ delta > .8 and w @ -delta > .8:
                matches.append((a, c, p, q))
        if len(matches) == 1:
            a, c, p, q = matches[0]
            net.add_edge(a, c)
            crossings.append(dict(point=np.mean([p,q], axis=0).tolist(), decision="bridge_gap",
                                  uncertain=True, curved_symbol=True, joined_path_pairs=[[a,c]],
                                  inferred_gap=[p,q]))
    groups = [dict(id=i, paths=sorted(group), pins=[]) for i, group in
              enumerate(sorted(nx.connected_components(net), key=min))]
    ownership = {idx: group for group in groups for idx in group["paths"]}
    coords = [pt for path in paths for pt in path["points"]]
    path_at = [path["id"] for path in paths for _ in path["points"]]
    tree = cKDTree(coords) if coords else None
    labels = cv2.connectedComponents(wires)[1]
    for pin in pins:
        x, y = pin["point"]
        indexes = tree.query_ball_point((x,y), max(3, pin["contact_width"])) if tree else []
        same = [k for k in indexes if labels[y,x] and labels[coords[k][1],coords[k][0]] == labels[y,x]]
        if not same and tree and labels[y,x]:
            # Thinning retracts the skeleton at a thick terminal. Require a
            # continuous straight ink path to one unique electrical group.
            near=[]
            for k in tree.query_ball_point((x,y),8):
                u,v=coords[k]
                if min(abs(u-x),abs(v-y))>2 or labels[v,u]!=labels[y,x]:
                    continue
                line=np.rint(np.linspace((x,y),(u,v),max(abs(u-x),abs(v-y))+1)).astype(int)
                if all(wires[b,a] for a,b in line):
                    near.append(k)
            if len({ownership[path_at[k]]["id"] for k in near})==1:
                same=near
        if same:
            k = min(same, key=lambda k: (math.dist((x,y), coords[k]), path_at[k]))
            pin["path_id"]=path_at[k]
            group = ownership[path_at[k]]
        else:
            group = dict(id=len(groups), paths=[], pins=[])
            groups.append(group)
        pin["group"] = group["id"]
        pin["attached"] = bool(same)
        group["pins"].append(pin["id"])
    # A small raster gap can leave a long straight wire attached to just one pin.
    # Join only an aligned continuation or an existing junction, and flag the inference.
    for i, outgoing in enumerate(arms):
        if len(outgoing)!=1:
            continue
        idx, pts = outgoing[0]
        src = ownership[idx]
        if len(src["pins"])!=1 or len(pts)<12:
            continue
        p = centers[i]
        if any(math.dist(p,pin["point"])<=4 for pin in pins):
            continue
        v = np.subtract(p,pts[8])
        matches = []
        for j,q in enumerate(centers):
            if not 1 < math.dist(p,q) <= 6.1 or len(arms[j]) not in (1,3):
                continue
            delta = np.subtract(q,p)
            if v@delta < .94*np.linalg.norm(v)*np.linalg.norm(delta):
                continue
            target, other = arms[j][0]
            dst = ownership[target]
            if dst is src or not dst["pins"] or any(math.dist(q,pin["point"])<=4 for pin in pins):
                continue
            if len(arms[j])==1:
                if len(other)<12:
                    continue
                w = np.subtract(other[8],q)
                if w@delta < .94*np.linalg.norm(w)*np.linalg.norm(delta):
                    continue
            # Thin PDF strokes may disappear for a few pixels at a join.
            # Do not bridge a larger blank, a diagonal, or a marked jump.
            if abs(delta).min()>1 or any(l<=p[0]<=r and t<=p[1]<=b for l,t,r,b in bridge_boxes):
                continue
            pixels=np.rint(np.linspace(p,q,int(abs(delta).max())+1)).astype(int)
            if np.count_nonzero(wires[pixels[:,1],pixels[:,0]]==0)>3:
                continue
            matches.append((target,dst,q))
        # A broken T may end just short of the interior of a continuous
        # rail. Search along the approaching lead, never across parallel runs.
        if not matches and tree and min(abs(v))<=1 and max(abs(v))>=7:
            axis=int(np.argmax(abs(v)))
            step=int(np.sign(v[axis]))
            for d in range(2,7):
                q=list(p)
                q[axis]+=step*d
                if not (0<=q[0]<wires.shape[1] and 0<=q[1]<wires.shape[0]):
                    break
                hits=tree.query_ball_point(q,0)
                if not hits:
                    continue
                if len(hits)!=1:
                    break
                target=path_at[hits[0]]
                dst=ownership[target]
                if dst is src or len(dst["pins"])<2:
                    break
                rail=paths[target]["points"]
                j=rail.index(tuple(q))
                if j<8 or j+8>=len(rail):
                    break
                span=np.subtract(rail[j+8],rail[j-8])
                if abs(span[axis])>1 or abs(span[1-axis])<14:
                    break
                line=np.rint(np.linspace(p,q,d+1)).astype(int)
                blank=wires[line[:,1],line[:,0]]==0
                if not 1<=np.count_nonzero(blank)<=3:
                    break
                if any(l<=x<=r and t<=y<=b for x,y in line for l,t,r,b in bridge_boxes):
                    break
                if any(math.dist(q,pin["point"])<=6 for pin in pins):
                    break
                # An opposing aligned stub would make this a crossing.
                if any(k!=i and 0<(pt[axis]-q[axis])*step<=8 and
                       abs(pt[1-axis]-q[1-axis])<=2 for k,pt in enumerate(centers)):
                    break
                matches.append((target,dst,tuple(q)))
                break
        if len(matches)!=1:
            continue
        target,dst,q = matches[0]
        for k in src["paths"]:
            ownership[k]=dst
        for pin in pins:
            if pin["group"]==src["id"]:
                pin["group"]=dst["id"]
        dst["paths"].extend(src["paths"])
        dst["pins"].extend(src["pins"])
        src["paths"],src["pins"]=[],[]
        crossings.append(dict(point=np.mean([p,q],axis=0).tolist(), decision="small_gap",
                              uncertain=True, joined_path_pairs=[[idx,target]],inferred_gap=[p,q]))
    return paths, groups, crossings

