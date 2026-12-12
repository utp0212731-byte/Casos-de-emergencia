import numpy as np, pandas as pd, joblib, json
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from pathlib import Path
P=Path(__file__).parent
rng=np.random.default_rng(42)
X=rng.integers(0,101,(6000,6)); score=X.max(axis=1)*.65+X.mean(axis=1)*.35
y=np.select([score<45,score<65,score<82],[0,1,2],default=3)
# Synthetic ordinal indicators, not physical measurements.
cols=['calor','humo','agua','obstaculos','dano','baja_visibilidad']
pd.DataFrame(X,columns=cols).assign(riesgo=y).to_csv(P/'datos.csv',index=False)
a,b,c,d=train_test_split(X,y,test_size=.25,random_state=42,stratify=y)
m=RandomForestClassifier(n_estimators=120,random_state=42,n_jobs=2).fit(a,c)
p=m.predict(b); joblib.dump(m,P/'modelo.pkl'); report=classification_report(d,p,output_dict=True); report['matriz']=confusion_matrix(d,p).tolist(); (P/'metricas.json').write_text(json.dumps(report,indent=2)); print(classification_report(d,p))
