from pathlib import Path
import json,hashlib
import pandas as pd
import numpy as np
W=Path(__file__).resolve().parent;P=W.parent
S=P/'Handover_20261201/supplement_figures/source_data'
A=pd.read_csv(S/'Figure_S4_current190_all384_architecture_reference.csv')
report={'old_scale':'Zero-centred SymLogNorm on signed differences, shared +/-5.1, linthresh0.01','negative':int((A.display_difference_x1000_pp<0).sum()),'zero':int((A.display_difference_x1000_pp==0).sum()),'positive':int((A.display_difference_x1000_pp>0).sum()),'metrics':{}}
for m,g in A.groupby('metric'):
 v=g.absolute_error_x1000_pp.to_numpy();b=np.quantile(v,np.linspace(0,1,10))
 assert len(g)==192 and len(np.unique(b))==10
 codes=np.clip(np.searchsorted(b,v,side='right')-1,0,8)
 report['metrics'][m]={'count':len(g),'quantile_boundaries':b.tolist(),'class_counts':np.bincount(codes,minlength=9).tolist(),'range_by_architecture':g.groupby('architecture').absolute_error_x1000_pp.agg(['min','median','max']).to_dict('index')}
T=P/'Qiantang_Submission_Current/06_Figure_source_data/current_J190_conditional_effects'
report['conditional_inputs']={}
for n in ['S23_panel_a.csv','S23_panel_d_signs.csv','S23_ICE_structural_median_IQR.csv','S23_groups_by_seed.csv','S23_panel_b.csv']:
 p=T/n;d=pd.read_csv(p);report['conditional_inputs'][n]={'columns':list(d.columns),'rows':len(d),'head':d.head(4).to_dict('records'),'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(W/'DATA_PROFILE.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps(report,ensure_ascii=False))
