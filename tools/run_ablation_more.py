"""Lean ablation (repo protocol: CM1+KC1, 3-fold, seed 42, 10x10, SMOTE, Pearson 0.1, collinearity 0.95,
search_cv=3, search_subsample=3000) re-run with fold-level logging of |S|, H(S) and masks."""
import json,os,sys,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold, train_test_split
from research_pipeline.config import seed_everything
from research_pipeline.data_loader import TARGET,clean_dataset,effective_cv_folds,load_dataset,get_fold_data
from research_pipeline.main_pipeline import run_one_fold,set_outputs_dir
from research_pipeline.explainability import shap_global_and_values
set_outputs_dir('outputs_supp')
OUT='outputs/ablation/ablation_folds.csv'
lam=0.15
ALL=[("S1_GOA_core","LFGOA",False,False,lam,True),("S3_LFGOA_ABC","LFGOA",True,True,lam,True),
("S4_GFGOA_ABC","GFGOA",True,True,lam,True),("S7_lambda0","LFGOA",True,True,0.0,True),("S8_uniform","LFGOA",True,True,lam,False)]
steps=[x for x in ALL if x[0] in sys.argv[2].split(",")]
done=set()
if os.path.exists(OUT):
    d=pd.read_csv(OUT); done={(r.step,r.dataset,r.fold) for r in d.itertuples()}
rs=42
for ds in sys.argv[1].split(","):
    seed_everything(rs)
    X,y=load_dataset(ds); df=X.copy(); df[TARGET]=np.asarray(y).ravel(); df=clean_dataset(df)
    fc=[c for c in df.columns if c!=TARGET]; Xn=df[fc].values.astype(float); yn=df[TARGET].values.astype(int)
    skf=StratifiedKFold(n_splits=effective_cv_folds(yn,3),shuffle=True,random_state=rs)
    for step,variant,ul,ua,lam_s,shp in steps:
        for fold,(tr,te) in enumerate(skf.split(Xn,yn)):
            if (step,ds,fold) in done: continue
            seed_everything(rs)
            t=time.time()
            res,_,_=run_one_fold(Xn[tr],yn[tr],Xn[te],yn[te],ds,run_egso=True,run_baselines=False,egso_variant=variant,
                fold_idx=fold,n_particles_egso=10,max_iter_egso=10,multi_objective=False,imbalance_strategy="smote",run_seed=rs,
                lambda_interp=float(lam_s),use_shap=bool(shp),use_levy=ul,use_abc_local=ua if variant=="LFGOA" else True,
                n_jobs=1,pearson_threshold=0.1,collinearity_threshold=0.95,search_cv=3,search_subsample=3000)
            r=res[f"EHSO_{variant}"]; m=r['metrics']; mask=np.asarray(r['mask']).astype(int)
            # recompute the inner validation partition exactly as run_one_fold does, then H(S) of the final model
            Xtr_i,Xva_i,ytr_i,yva_i=train_test_split(Xn[tr],yn[tr],test_size=0.25,random_state=rs,stratify=yn[tr])
            _,_,Xva_s,_,_,_=get_fold_data(Xtr_i,ytr_i,Xva_i,yva_i,scale_fit_on_train=True,random_state=rs,scaler_kind="standard",
                apply_iqr_outlier_removal=True,imbalance_strategy="smote",dataset_key=ds,pearson_threshold=0.1,collinearity_threshold=0.95)
            idx=np.where(mask>0)[0]
            ma,_=shap_global_and_values(r['model'],Xva_s[:,idx],max_samples=min(200,len(Xva_s)),fast=True)
            w=np.abs(np.asarray(ma,float).ravel()); w=w/w.sum(); H=float(np.dot(w,w))
            row=dict(step=step,variant=variant,dataset=ds,fold=fold,lam=lam_s,shap=shp,f1=m['f1'],mcc=m['mcc'],auc=m['auc_roc'],
                     n_sel=int(len(idx)),n_avail=int(len(mask)),H=H,mask=''.join(map(str,mask)),secs=round(time.time()-t,1))
            pd.DataFrame([row]).to_csv(OUT,mode='a',header=not os.path.exists(OUT),index=False)
            print('DONE',row['step'],ds,fold,round(row['f1'],3),row['n_sel'],round(H,3),row['secs'],flush=True)
print('ALL_DONE')
