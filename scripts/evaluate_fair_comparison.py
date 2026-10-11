"""같은 test/입력 비교; RF 임계는 train OOF만으로 선택하고 test는 최종 평가만."""
import sys,pathlib,json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold,cross_val_predict
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from config import FEATURES,SEED
from src._common import ensure_data,clf_split,clf_metrics
from src.features import build_preprocessor
from src.fair_rules import score

def main():
 df=ensure_data(); Xtr,Xte,ytr,yte=clf_split(df)
 ens=json.loads((ROOT/'reports/ensemble.json').read_text())
 params=ens['프로토콜B_train만_cv5_채택']['best_params']
 model=Pipeline([('prep',build_preprocessor(FEATURES)),('model',RandomForestClassifier(random_state=SEED,n_jobs=1,**params))])
 oof=cross_val_predict(model,Xtr,ytr,cv=StratifiedKFold(5,shuffle=True,random_state=SEED),method='predict_proba')[:,1]
 ts=np.linspace(.05,.95,19); scores=[f1_score(ytr,oof>=t) for t in ts]; threshold=float(ts[np.argmax(scores)])
 model.fit(Xtr,ytr); prob=model.predict_proba(Xte)[:,1]
 rules=score(Xte)
 out={'features':FEATURES,'train_n':len(Xtr),'test_n':len(Xte),'threshold_selection':'train-only stratified 5-fold OOF F1; test never used',
      'rf_threshold':threshold,'rf_oof_f1':float(max(scores)),
      'same_features_rule':clf_metrics(yte,rules>=4,rules),
      'rf_default':clf_metrics(yte,prob>=.5,prob),'rf_oof_threshold':clf_metrics(yte,prob>=threshold,prob),
      'interpretation':'Threshold changes F1/recall tradeoff, not AUC; cannot guarantee all metrics improve.'}
 (ROOT/'reports/fair-comparison.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__': main()
