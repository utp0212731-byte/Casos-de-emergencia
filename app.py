from flask import Flask, request, jsonify, render_template
import numpy as np, joblib, json
from pathlib import Path
from rutas import buscar
app=Flask(__name__); model=joblib.load(Path(__file__).parent/'modelo.pkl')
@app.get('/')
def home():return render_template('index.html')
@app.get('/metricas')
def metricas():return jsonify(json.loads((Path(__file__).parent/'metricas.json').read_text()))
@app.get('/mapa/<int:tipo>')
def mapa(tipo):
    rng=np.random.default_rng(100+tipo); data=[]
    for y in range(12):
        for x in range(18):
            intensidad=max(0,100-15*(abs(x-8)+abs(y-5)))
            v=rng.integers(0,25,6); v[tipo%5]=intensidad; v[(tipo+1)%6]=intensidad*.8; data.append(v)
    return jsonify(model.predict(np.array(data)).reshape(12,18).tolist())
@app.post('/ruta')
def ruta():
    d=request.json; grid=d['grid']; a=tuple(d['start']); b=tuple(d['end']); out={}
    for name,safe in [('segura',True),('corta',False)]:
        p=buscar(grid,a,b,safe); out[name]={'path':p,'pasos':len(p)-1 if p else None,'riesgo':sum([0,5,30][grid[y][x]] for x,y in p[1:]) if p else None}
    return jsonify(out)
if __name__=='__main__':app.run(port=5000)
