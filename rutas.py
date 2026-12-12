import heapq

def buscar(grid,start,end,segura=True):
    h=lambda p:abs(p[0]-end[0])+abs(p[1]-end[1])
    q=[(h(start),0,start)]; dist={start:0}; prev={}
    while q:
        _,g,u=heapq.heappop(q)
        if g!=dist[u]:continue
        if u==end:
            path=[u]
            while u!=start:u=prev[u];path.append(u)
            return path[::-1]
        for dx,dy in [(1,0),(-1,0),(0,1),(0,-1)]:
            v=(u[0]+dx,u[1]+dy); x,y=v
            if not (0<=y<len(grid) and 0<=x<len(grid[0])) or grid[y][x]==3:continue
            ng=g+([1,6,31][grid[y][x]] if segura else 1)
            if ng<dist.get(v,float('inf')):dist[v]=ng;prev[v]=u;heapq.heappush(q,(ng+h(v),ng,v))
    return []
