import os,sys,time,numpy as np,pandas as pd,warnings;warnings.filterwarnings('ignore')
from sklearn.model_selection import StratifiedKFold
from research_pipeline.config import seed_everything
from research_pipeline.data_loader import TARGET,clean_dataset,effective_cv_folds,get_active_feature_names,load_dataset
from research_pipeline import main_pipeline as mp
mp.set_outputs_dir('outputs_repro')
OUT='validation/repro_egso_folds_new.csv'; ds=sys.argv[1]; rs=42
done=set(pd.read_csv(OUT).query('dataset==@ds').fold) if os.path.exists(OUT) else set()
seed_everything(rs)
X,y=load_dataset(ds); fc=get_active_feature_names()
df=X.copy() if isinstance(X,pd.DataFrame) else pd.DataFrame(np.asarray(X),columns=fc)
df[TARGET]=np.asarray(y).ravel(); df=clean_dataset(df); X=df[fc].values.astype(float); y=df[TARGET].values.astype(int)
skf=StratifiedKFold(n_splits=effective_cv_folds(y,5),shuffle=True,random_state=rs)
for fold,(tr,te) in enumerate(skf.split(X,y)):
    if fold in done: continue
    seed_everything(rs); t=time.time()
    res,_,_=mp.run_one_fold(X[tr],y[tr],X[te],y[te],ds,run_egso=True,run_baselines=False,egso_variant='LFGOA',use_ensemble=True,fold_idx=fold,
        n_particles_egso=20,max_iter_egso=20,multi_objective=False,imbalance_strategy='smote',run_seed=rs,test_size=0.25,pearson_threshold=0.1,
        collinearity_threshold=0.95,n_jobs=1,search_subsample=3000,search_cv=3,fitness_weights=(0.4,0.3,0.2,0.1),egso_weights=(0.4,0.3,0.3),
        lambda_interp=0.15,use_shap=True,use_levy=True,use_abc_local=True,feature_freq_by_dataset={},mealpy_algorithms=None,anti_gravity_scale=1.0)
    m=res['EHSO_LFGOA']['metrics']
    pd.DataFrame([dict(dataset=ds,fold=fold,f1_defect=m['f1_defect'],mcc=m['mcc'],auc_roc=m['auc_roc'],accuracy=m['accuracy'],n_sel=m.get('n_selected_features'),secs=round(time.time()-t))]).to_csv(OUT,mode='a',header=not os.path.exists(OUT),index=False)
    print('DONE',ds,fold,m['f1_defect'],flush=True)
