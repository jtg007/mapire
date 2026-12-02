"""Neutral intended navigation, independent of Qt, Source and RCBot formats."""
from __future__ import annotations
import math
import re


def graph_components(graph: dict) -> list[list[int]]:
    """Return deterministic weakly connected node groups for diagnostics."""
    adjacency={i:set() for i in range(len(graph['nodes']))}
    for edge in graph['edges']:
        a,b=edge['from'],edge['to']
        adjacency[a].add(b);adjacency[b].add(a)
    unseen=set(adjacency);components=[]
    while unseen:
        start=min(unseen);pending=[start];component={start};unseen.remove(start)
        while pending:
            for other in adjacency[pending.pop()]:
                if other in unseen:
                    unseen.remove(other);component.add(other);pending.append(other)
        components.append(sorted(component))
    return components


def validate_graph(graph: dict, *, max_nodes: int = 2048, require_connected: bool = True) -> None:
    if graph.get('schema_version') != 1 or not re.fullmatch(r'[a-zA-Z0-9_]+', graph.get('map','')):
        raise ValueError('invalid navigation schema/map')
    nodes=graph['nodes']; edges=graph['edges']
    if not 1 <= len(nodes) <= max_nodes: raise ValueError('navigation node budget exceeded')
    ids=set()
    for i,node in enumerate(nodes):
        if node['id'] != i or isinstance(node['id'],bool): raise ValueError('node IDs must be contiguous')
        pos=node['position']
        if len(pos)!=3 or any(isinstance(v,bool) or not math.isfinite(v) for v in pos): raise ValueError('invalid position')
        if not node['source'] or not node['kind']: raise ValueError('missing node provenance')
        key=tuple(round(v,4) for v in pos)
        if key in ids: raise ValueError('duplicate navigation position')
        ids.add(key)
    pairs=set(); adjacency={i:set() for i in range(len(nodes))}
    for edge in edges:
        a,b=edge['from'],edge['to']
        if a==b or a not in adjacency or b not in adjacency or edge['mode']!='walk' or not edge['source']: raise ValueError('invalid edge')
        if (a,b) in pairs: raise ValueError('duplicate edge')
        if math.dist(nodes[a]['position'],nodes[b]['position'])>400.001: raise ValueError('edge exceeds adapter walkable range')
        pairs.add((a,b)); adjacency[a].add(b)
    reached={0}; pending=[0]
    while pending:
        for other in adjacency[pending.pop()]-reached: reached.add(other);pending.append(other)
    if require_connected and len(reached)!=len(nodes): raise ValueError('disconnected intended graph')


def build_graph(state, field, *, map_name: str, buildings: tuple[dict,...]=(), spacing_hu: float=192.0, max_slope_degrees: float=35.0, require_connected: bool=True) -> dict:
    """Sample real route centerlines and explicit intended access connectors.

    Buildings are neutral placement records passed by the Source adapter.
    The 320 HU access perimeter and 48 HU waypoint offset are scenario profile
    hypotheses. Runtime traces must still accept each node and intended edge.
    """
    from .validation import ensure_valid
    ensure_valid(state)
    if not math.isfinite(spacing_hu) or not 16<=spacing_hu<=300: raise ValueError('invalid spacing')
    if not math.isfinite(max_slope_degrees) or not 0<max_slope_degrees<90: raise ValueError('invalid slope')
    nodes=[]; edges={}; keys={}
    def add(x,y,kind,source):
        z=field.sample_world(x,y)
        gx,gy=field.world_to_grid(x,y); ix=min(int(gx),field.grid_width-2);iy=min(int(gy),field.grid_height-2)
        dx=field.world_width_hu/(field.grid_width-1);dy=field.world_height_hu/(field.grid_height-1)
        slope=math.degrees(math.atan(math.hypot((field.values[iy,ix+1]-field.values[iy,ix])/dx,(field.values[iy+1,ix]-field.values[iy,ix])/dy)))
        if slope>max_slope_degrees: raise ValueError('NAV_GRAPH_GENERATION_FAILURE: extreme intended slope')
        key=(round(x,4),round(y,4))
        if key in keys:
            node=nodes[keys[key]]
            node['anchors']=sorted(set(node['anchors']+[kind]))
            return node['id']
        i=len(nodes); keys[key]=i
        nodes.append({'id':i,'kind':kind,'anchors':[kind],'position':[round(x,4),round(y,4),round(z+48,4)],'source':source})
        return i
    def link(a,b,source):
        if a!=b:
            for x,y in ((a,b),(b,a)):edges.setdefault((x,y),{'from':x,'to':y,'mode':'walk','source':source})
    def line(points,kind,source):
        previous=None; result=[]
        for a,b in zip(points,points[1:]):
            count=max(1,math.ceil(math.dist(a,b)/spacing_hu))
            for j in range(count+1):
                x=a[0]+(b[0]-a[0])*j/count;y=a[1]+(b[1]-a[1])*j/count
                # Known exported footprints: avoid planned centers, not physics proof.
                if any(abs(x-q['position'][0])<q['half_extent']+64 and abs(y-q['position'][1])<q['half_extent']+64 for q in buildings):
                    previous=None;continue
                i=add(x,y,kind,source)
                if previous is not None:link(previous,i,source)
                previous=i; result.append(i)
        return result
    for route in sorted(state.routes,key=lambda r:r.route_id):
        line([(p.x,p.y) for p in route.points],'route',f'route:{route.route_id}')
    if not nodes: raise ValueError('no usable route centerline')
    route_ids=list(range(len(nodes)))
    def connector(x,y,kind,source):
        nearest=min(route_ids,key=lambda i:(math.dist(nodes[i]['position'][:2],[x,y]),i))
        point=nodes[nearest]['position'][:2]
        result=line([(x,y),point],kind,source)
        if not result:raise ValueError('anchor has no intended access')
        add(x,y,kind,source)
    for base in state.bases:
        other=next(b for b in state.bases if b.faction!=base.faction)
        angle=math.atan2(other.y-base.y,other.x-base.x)
        connector(base.x+320*math.cos(angle),base.y+320*math.sin(angle),base.faction.value.lower()+'_base','gameplay_layout:base_access')
    for junction in sorted(state.junctions,key=lambda j:j.junction_id):connector(junction.x,junction.y,'junction','gameplay_layout:'+junction.junction_id)
    for resource in sorted(state.resources,key=lambda r:r.resource_id):connector(resource.x,resource.y-160,'resource','gameplay_layout:'+resource.resource_id+':access')
    for building in buildings:
        if building['kind'] not in {'barracks','refinery'}:continue
        x,y=building['position'][:2]
        # Explicit perimeter around exported building, not at its solid center.
        ring=[(x-320,y-320),(x,y-320),(x+320,y-320),(x+320,y),(x+320,y+320),(x,y+320),(x-320,y+320),(x-320,y),(x-320,y-320)]
        line(ring,building['kind'],building['source']+':perimeter')
        # Nearest-facing perimeter gives a short semantic access connection.
        access=min(ring[:-1],key=lambda p:min(math.dist(p,nodes[i]['position'][:2]) for i in route_ids))
        connector(*access,building['kind'],building['source']+':access')
    graph={'schema_version':1,'map':map_name,'seed':state.seed,'profile':{'spacing_hu':spacing_hu,'max_slope_degrees':max_slope_degrees,'waypoint_ground_offset_hu':48,'access_perimeter_hu':320},'nodes':nodes,'edges':[edges[k] for k in sorted(edges)]}
    validate_graph(graph,require_connected=require_connected)
    return graph
