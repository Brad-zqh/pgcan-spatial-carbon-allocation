"""Replay frozen current190 scores from saved predictions; no training occurs.

Reads outer targets only after the registered 1088 prediction states are frozen.
Replays the registered 5,000 shared held-region bootstrap indices exactly.
"""
from pathlib import Path
import json,hashlib,os
import numpy as np
import pandas as pd

P=Path(__file__).resolve().parents[1]
R=P/'Qiantang_Submission_Current/06_Figure_source_data/current_joint13_report'
O=P/'Optimization_20261123/operations/video13_full_report_repair_r2'
BASE=P/'Optimization_20261123/video/bank_integration_v1'
INTEGRITY=O/'integrity_1795416362353313500/INTEGRITY.json'
OUT=Path(__file__).resolve().parent

def fs(path):
 p=str(Path(path).absolute())
 return '\\\\?\\'+p if os.name=='nt'and not p.startswith('\\\\?\\')else p

def read_npz(path):return np.load(fs(path),allow_pickle=False)

def metrics(pred,target):
 e=pred-target;k=int(np.ceil(.1*len(target)))
 a=np.argsort(-pred,kind='stable')[:k];b=np.argsort(-target,kind='stable')[:k]
 return {'mae_pp':float(np.abs(e).mean()),'rmse_pp':float(np.sqrt(np.square(e).mean())),'top10_recall_fraction':float(np.intersect1d(a,b).size/k)}

def main():
 receipt=json.loads(INTEGRITY.read_text(encoding='utf8'));assert receipt['outer_target_values_read']is False
 bank=BASE/'candidate_bundle_r2/prepared'
 with read_npz(bank/'raw_inputs.npz')as z:
  ids=z['grid_id'];target=z['target']
 assert ids.shape==(1980,)and target.shape==(1980,)
 raw=[];expected_seed={'Ridge':1,'HistGradientBoosting':1}
 for state in receipt['states']:
  with read_npz(bank/state['layout']/(state['outer_key']+'.npz'))as z:
   held=z['held'];Y=z['target_held'];np.testing.assert_array_equal(z['grid_id'],ids);np.testing.assert_array_equal(Y,target[held])
  with read_npz(Path(state['prediction_path']))as z:
   pred=z[state['prediction_key']]
  if state['prediction_row']is not None:pred=pred[state['prediction_row']]
  assert pred.shape==(1980,)and np.isfinite(pred).all()and np.all(pred>=0)
  assert abs(float(pred.sum())-100.)<=1e-10
  score=metrics(pred[held],Y)
  raw.append({**{k:state[k]for k in ('layout','buffer_m','block','prefix','outer_key','model','kind','seed','selected_candidate_index')},'held_n':int(held.sum()),**score})
 assert len(raw)==1088
 checked=0;max_delta=0.
 saved=pd.read_csv(R/'outer_seed_fold_metrics.csv')
 key=['layout','buffer_m','block','prefix','outer_key','model','seed']
 for row in raw:
  hit=saved
  for k in key:hit=hit[hit[k]==row[k]]
  assert len(hit)==1,(row['model'],row['outer_key'],row['seed'])
  for m in ('mae_pp','rmse_pp','top10_recall_fraction'):
   delta=abs(float(hit.iloc[0][m])-row[m]);max_delta=max(max_delta,delta);assert delta<2e-15,(row['model'],row['outer_key'],m,delta)
  checked+=1
 regions=[];groups={}
 for row in raw:groups.setdefault((row['layout'],row['buffer_m'],row['block'],row['model']),[]).append(row)
 for (layout,buffer,block,model),part in groups.items():
  expected=1 if model in ('Ridge','HistGradientBoosting')else 3
  assert len(part)==expected
  regions.append({'layout':layout,'buffer_m':buffer,'block':block,'model':model,'n_seeds':expected,'held_n':part[0]['held_n'],**{m:float(np.mean([x[m]for x in part]))for m in ('mae_pp','rmse_pp','top10_recall_fraction')}})
 assert len(regions)==408
 report_receipt=json.loads((R/'REPORT_RECEIPT.json').read_text(encoding='utf8'))
 metrics_names=('mae_pp','rmse_pp','top10_recall_fraction');summaries=[];pairs=[];index_audit=[]
 specs=[('four_zones',1000,'Z1'),('four_zones',2000,'Z2'),('nine_blocks',1000,'B1'),('nine_blocks',2000,'B2'),('north_south',1000,'N1'),('north_south',2000,'N2')]
 arms=['full','no_video','no_photos','no_facility_text','no_optical','no_enterprise','availability_only','no_structural_weight_adaptation','Ridge','HistGradientBoosting','RandomForest','ExtraTrees']
 for layout,buffer,setting in specs:
  part=[r for r in regions if r['layout']==layout and r['buffer_m']==buffer];blocks=sorted({r['block']for r in part});n=len(blocks);assert n==(9 if layout=='nine_blocks'else 4)
  ix=np.random.default_rng(20261121).integers(0,n,size=(5000,n));index_audit.append({'setting':setting,'n_regions':n,'indices_sha256':hashlib.sha256(ix.tobytes()).hexdigest()})
  def matrix(model):
   rows=[next(x for x in part if x['model']==model and x['block']==b)for b in blocks]
   return np.array([[r[m]for m in metrics_names]for r in rows]),rows
  full,fullrows=matrix('full')
  for model in arms:
   arr,rows=matrix(model);mean=arr.mean(0);boot=arr[ix].mean(1);ci=np.quantile(boot,[.025,.975],axis=0)
   for j,m in enumerate(metrics_names):summaries.append({'setting':setting,'layout':layout,'buffer_m':buffer,'model':model,'metric':m,'estimate':float(mean[j]),'CI_low':float(ci[0,j]),'CI_high':float(ci[1,j]),'units':'fraction'if m=='top10_recall_fraction'else'pp','scaled_x1e3pp':None if m=='top10_recall_fraction'else float(mean[j]*1000),'n_regions':n,'n_held':sum(x['held_n']for x in rows),'n_seeds':rows[0]['n_seeds'],'bootstrap_unit':'held_region_after_seed_metric_mean','bootstrap_resamples':5000,'bootstrap_seed':20261121})
   if model!='full':
    diff=full-arr;draw=diff[ix].mean(1);lo,hi=np.quantile(draw,[.025,.975])
    for j,m in enumerate(metrics_names):pairs.append({'setting':setting,'primary':'full','comparator':model,'metric':m,'full_minus_comparator':float(diff[:,j].mean()),'CI_low':float(np.quantile(diff[:,j][ix].mean(1),.025)),'CI_high':float(np.quantile(diff[:,j][ix].mean(1),.975)),'units':'fraction'if m=='top10_recall_fraction'else'pp','scaled_x1e3pp':None if m=='top10_recall_fraction'else float(diff[:,j].mean()*1000),'n_paired_regions':n,'improvement_direction':'positive'if m=='top10_recall_fraction'else'negative','bootstrap_resamples':5000,'bootstrap_seed':20261121})
 assert len(summaries)==216 and len(pairs)==198
 maxsummary=maxpair=0.
 expected_summary=pd.read_csv(R/'setting_region_equal_summary.csv')
 for row in summaries:
  q=expected_summary[(expected_summary.setting==row['setting'])&(expected_summary.model==row['model'])&(expected_summary.metric==row['metric'])];assert len(q)==1
  for k in ('estimate','CI_low','CI_high'):
   delta=abs(float(q.iloc[0][k])-row[k]);maxsummary=max(maxsummary,delta);assert delta<2e-15,(row,k,delta)
 expected_pairs=pd.read_csv(R/'paired_full_minus_comparator.csv')
 for row in pairs:
  q=expected_pairs[(expected_pairs.setting==row['setting'])&(expected_pairs.comparator==row['comparator'])&(expected_pairs.metric==row['metric'])];assert len(q)==1
  for k in ('full_minus_comparator','CI_low','CI_high'):
   delta=abs(float(q.iloc[0][k])-row[k]);maxpair=max(maxpair,delta);assert delta<2e-15,(row,k,delta)
 report={'status':'PASS_FROZEN_1088_OUTER_STATE_CPU_SCORE_AND_BOOTSTRAP_REPLAY','states':len(raw),'outer_Y_loaded_after_predictions_frozen':True,'model_training':False,'Torch_import':False,'new_bootstrap_design':False,'registered_bootstrap_indices_replayed':True,'seed_fold_scores_verified':checked,'region_model_rows':len(regions),'summary_metric_rows':len(summaries),'paired_metric_rows':len(pairs),'max_abs_delta_seed_fold':max_delta,'max_abs_delta_summary_point_and_CI':maxsummary,'max_abs_delta_paired_point_and_CI':maxpair,'bootstrap_index_hashes':index_audit,'metric_definition':'Same registered abs-error mean, RMSE, stable top-decile overlap; seed means within held region, equal held-region summary; 5000 deterministic shared region indices per setting.','source_hashes':{'integrity_receipt':hashlib.sha256(INTEGRITY.read_bytes()).hexdigest(),'report_receipt':hashlib.sha256((R/'REPORT_RECEIPT.json').read_bytes()).hexdigest(),'prediction_metrics_csv':hashlib.sha256((R/'outer_seed_fold_metrics.csv').read_bytes()).hexdigest(),'summary_csv':hashlib.sha256((R/'setting_region_equal_summary.csv').read_bytes()).hexdigest(),'paired_csv':hashlib.sha256((R/'paired_full_minus_comparator.csv').read_bytes()).hexdigest()}}
 (OUT/'FROZEN_SCORE_REPLAY.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8');print(json.dumps(report,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
