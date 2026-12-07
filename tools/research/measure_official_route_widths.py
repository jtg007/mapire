#!/usr/bin/env python3
"""Corridor width along the shortest commander-to-commander path of official Empires maps (D-109).

Usage: EMPIRES_MAPS=<client>/empires/maps/ tools/research/measure_official_route_widths.py emp_coast emp_crossroads ...
Method: nav areas rasterised at 32 HU, Euclidean distance transform (SciPy, tool only, never imported by the
product), shortest path over area centres, width = 2 x maximum edge distance within 192 HU of each 64 HU sample.
"""
import heapq, math, os, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from scipy.ndimage import distance_transform_edt
from source.navmesh import read_nav, nearest_area
from source.bsp_entities import read_bsp_entities
G=os.environ.get('EMPIRES_MAPS','')  # client .../Empires/empires/maps/ (with trailing slash)
CELL=32.0
for m in sys.argv[1:]:
    mesh=read_nav(G+m+'.nav'); ents=read_bsp_entities(G+m+'.bsp')
    com={e['classname']:[float(v) for v in e['origin'].split()] for e in ents if e['classname'] in('emp_imp_commander','emp_nf_commander')}
    if len(com)<2: print(m,'no commanders'); continue
    xs=[a.nw[0] for a in mesh.areas]+[a.se[0] for a in mesh.areas]; ys=[a.nw[1] for a in mesh.areas]+[a.se[1] for a in mesh.areas]
    x0,y0=min(xs)-CELL*4,min(ys)-CELL*4
    W=int((max(xs)-x0)/CELL)+5;H=int((max(ys)-y0)/CELL)+5
    g=np.zeros((H,W),bool)
    for a in mesh.areas:
        g[int((min(a.nw[1],a.se[1])-y0)/CELL):int((max(a.nw[1],a.se[1])-y0)/CELL)+1,int((min(a.nw[0],a.se[0])-x0)/CELL):int((max(a.nw[0],a.se[0])-x0)/CELL)+1]=True
    edt=distance_transform_edt(g)*CELL
    byid={a.id:a for a in mesh.areas}
    c=lambda a:((a.nw[0]+a.se[0])/2,(a.nw[1]+a.se[1])/2)
    a_id=nearest_area(mesh,*com['emp_imp_commander']).area_id; b_id=nearest_area(mesh,*com['emp_nf_commander']).area_id
    dist={a_id:0.0};prev={};pq=[(0.0,a_id)]
    while pq:
        d,u=heapq.heappop(pq)
        if u==b_id:break
        if d>dist.get(u,1e18):continue
        for v in byid[u].connections:
            nd=d+math.dist(c(byid[u]),c(byid[v]))
            if nd<dist.get(v,1e18):dist[v]=nd;prev[v]=u;heapq.heappush(pq,(nd,v))
    if b_id not in dist: print(m,'no path');continue
    path=[b_id]
    while path[-1]!=a_id:path.append(prev[path[-1]])
    pts=[c(byid[i]) for i in path[::-1]]
    ws=[]
    R=int(192/CELL)
    for (ax,ay),(bx,by) in zip(pts,pts[1:]):
        n=max(1,int(math.dist((ax,ay),(bx,by))/64))
        for k in range(n):
            x=ax+(bx-ax)*k/n;y=ay+(by-ay)*k/n
            i=int((y-y0)/CELL);j=int((x-x0)/CELL)
            ws.append(2*edt[max(0,i-R):i+R+1,max(0,j-R):j+R+1].max())
    ws=np.array(ws)
    # whole-map: skeleton-ish local maxima of edt (3x3x... ) 
    from scipy.ndimage import maximum_filter
    ridge=(edt>0)&(edt==maximum_filter(edt,size=5))&(edt>=CELL)
    allw=2*edt[ridge]
    print(f"{m:20s} pathlen={dist[b_id]:7.0f} n={len(ws):4d} width p5/p10/p25/p50/p75={np.percentile(ws,[5,10,25,50,75]).round(0)}  mapwide ridge p25/p50/p75={np.percentile(allw,[25,50,75]).round(0)}")
