"""Restyle frozen supplementary evidence. No model import, fit, rescoring or resampling.

Default inputs stay in the original E-drive project; handover code uses external
data via --project-root. Data are deliberately excluded from the light handover.
"""
from pathlib import Path
import argparse,os,json,hashlib,string
HERE=Path(__file__).resolve().parent
for key in ['TEMP','TMP','MPLCONFIGDIR']:
 p=HERE/'runtime'/key.lower();p.mkdir(parents=True,exist_ok=True);os.environ[key]=str(p)
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='2'
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap,BoundaryNorm,LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator,FuncFormatter,NullLocator
from matplotlib.lines import Line2D
import fitz

ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('--project-root',type=Path,default=HERE.parent)
ap.add_argument('--output',type=Path,default=HERE/'figures')
args=ap.parse_args();ROOT=args.project_root;OUT=args.output;OUT.mkdir(parents=True,exist_ok=True)
DATA=ROOT/'Handover_20261201/supplement_figures/source_data'
COND=ROOT/'Qiantang_Submission_Current/06_Figure_source_data/current_J190_conditional_effects'
INK='#242D2A';GREY='#6F7772';PINK='#A84478';GREEN='#367253';NEUTRAL='#F9F7F1'
COLORS=['#367253','#6F9D6A','#A8C58E','#D5E3BD','#F9F7F1','#EAD8DF','#D8A7C2','#C374A2','#A84478']
CMAP=ListedColormap(COLORS);SMOOTH=LinearSegmentedColormap.from_list('green_neutral_pink',COLORS)
mpl.rcParams.update({'font.family':'Times New Roman','font.size':8.2,'axes.labelsize':8.2,'axes.titlesize':8.5,'xtick.labelsize':7.8,'ytick.labelsize':7.8,'legend.fontsize':7.8,'axes.linewidth':.5,'axes.edgecolor':'#6B7470','text.color':INK,'axes.labelcolor':INK,'xtick.color':'#303A36','ytick.color':'#303A36','axes.spines.top':False,'axes.spines.right':False,'xtick.direction':'out','ytick.direction':'out','pdf.fonttype':42,'svg.fonttype':'none','savefig.bbox':None,'figure.facecolor':'white','svg.hashsalt':'SI-Style-r19'})
PINS={};QA=[];DISPLAY={}
def read(path):
 PINS[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return pd.read_csv(path)
def figmm(h):return plt.figure(figsize=(180/25.4,h/25.4))
def axmm(fig,x,y,w,h,H):return fig.add_axes([x/180,y/H,w/180,h/H])
def ftext(fig,x,y,t,H,**kw):return fig.text(x/180,y/H,t,**kw)
def panel(ax,letter,title):ax.text(0,1.10,letter+'  '+title,transform=ax.transAxes,ha='left',va='bottom',fontsize=8.5,fontweight='bold')
def tidy(ax,grid=False):
 ax.tick_params(length=2,width=.5,pad=2)
 if grid:ax.grid(axis='x',color='#E4E7E2',ls=(0,(2,3)),lw=.4,zorder=0)
 ax.yaxis.set_major_locator(MaxNLocator(3))
 ax.yaxis.set_major_formatter(FuncFormatter(lambda x,p:f'{x:g}'.replace('-','−')))
def save(fig,name,caption):
 fig.canvas.draw();renderer=fig.canvas.get_renderer();bad=[];sizes=[]
 for t in fig.findobj(mpl.text.Text):
  if not t.get_visible()or not t.get_text().strip():continue
  sizes.append(t.get_fontsize());b=t.get_window_extent(renderer)
  if b.x0<-.6 or b.y0<-.6 or b.x1>fig.bbox.x1+.6 or b.y1>fig.bbox.y1+.6:bad.append(t.get_text())
 assert not bad,(name,bad)
 assert min(sizes)>=7.5,(name,min(sizes))
 for ext in ['png','svg','pdf']:fig.savefig(OUT/f'{name}.{ext}',dpi=500,facecolor='white')
 fig.savefig(OUT/f'{name}_preview.png',dpi=170,facecolor='white')
 (OUT/f'{name}_caption.txt').write_text(caption+'\n',encoding='utf8')
 with fitz.open(OUT/f'{name}.pdf')as d:
  p=d[0];fonts=sorted({s['font']for b in p.get_text('dict')['blocks']if'lines'in b for l in b['lines']for s in l['spans']})
  assert len(p.get_images())==0
  QA.append({'figure':name,'size_mm':[p.rect.width*25.4/72,p.rect.height*25.4/72],'minimum_font_pt':min(sizes),'fonts':fonts,'raster_images':0,'text_clipping':bad})
 plt.close(fig)

# S1: same 8 groups, 7 signed structural inputs and 4 conditional curves.
group=read(COND/'S23_groups_by_seed.csv');centres=read(COND/'S23_panel_a.csv');signs=read(COND/'S23_panel_d_signs.csv');ice=read(COND/'S23_ICE_structural_median_IQR.csv')
GROUPS=['structure_coordinate','source_coverage','optical','enterprise','media_availability','facility_text','photographs','video']
GLAB=['Structure','Coverage','Optical','Enterprise','Media mask','Text','Photos','Video']
NLAB=['Enterprise POI','Industrial POI','Floor area','Roads','Prior input','Easting','Northing']
H=122;fig=figmm(H)
axes=[axmm(fig,x,y,w,h,H)for x,y,w,h in [(23,73,34,37),(89,73,31,37),(145,73,32,37),(23,16,34,34),(89,16,31,34),(145,16,32,34)]]
ax=axes[0]
vals=centres.set_index('group').loc[GROUPS,'seed_mean'].to_numpy()
ranks=pd.Series(vals).rank(method='average').to_numpy();rank_col=SMOOTH(1-(ranks-1)/7)
for j,g in enumerate(GROUPS):
 v=group.loc[group.group.eq(g),'all_grid_L1_mean'].to_numpy()*1000
 assert len(v)==3 and np.isclose(v.mean(),vals[j],rtol=1e-12)
 ax.plot([v.min(),v.max()],[j,j],lw=1.1,color=GREY);ax.scatter(v,np.full(3,j),s=15,color=rank_col[j],edgecolors='#6F7772',linewidths=.3,zorder=3)
ax.set_yticks(range(8),GLAB);ax.set_ylim(7.7,-.7);ax.set_xscale('log');ax.set_xlim(.0002,40);ax.set_xticks([.001,.1,10],['0.001','0.1','10']);ax.xaxis.set_minor_locator(NullLocator());ax.set_xlabel('Sum |gradient| (10⁻³ pp)',labelpad=3);panel(ax,'a','Total sensitivity');tidy(ax)
ax.set_yticks(range(8),GLAB)
ax=axes[1];left=np.zeros(7)
for field,color in [('negative_fraction',PINK),('zero_fraction','#D5D9D6'),('positive_fraction',GREEN)]:
 v=signs.set_index('native_index').loc[range(7),field].to_numpy()*100
 ax.barh(range(7),v,left=left,height=.68,color=color,lw=0);left+=v
assert np.allclose(left,100)
ax.set_yticks(range(7),NLAB);ax.set_ylim(6.7,-.7);ax.set_xlim(0,100);ax.set_xticks([0,50,100]);ax.set_xlabel('Cells (%)',labelpad=3);panel(ax,'b','Effect direction');tidy(ax);ax.set_yticks(range(7),NLAB)
ftext(fig,88,60,'− Pink    0 Grey    + Green',H,fontsize=7.5,ha='left')
for ax,idx,letter in zip([axes[2],axes[3],axes[4],axes[5]],range(4),'cdef'):
 q=ice[ice.native_index.eq(idx)].sort_values('offset');assert len(q)==5 and q.n_cells.eq(1980).all()
 x=q.offset.to_numpy();lo=q.seed_mean_then_cell_q25.to_numpy()*1000;med=q.seed_mean_then_cell_median.to_numpy()*1000;hi=q.seed_mean_then_cell_q75.to_numpy()*1000
 assert np.all(lo<=med)and np.all(med<=hi)
 col=GREEN if med[-1]>=0 else PINK
 ax.fill_between(x,lo,hi,color=col,alpha=.16,lw=0);ax.plot(x,med,color=col,lw=1.25,marker='o',ms=2.7,mec='white',mew=.25)
 ax.axhline(0,color='#9CA59F',lw=.55,ls=(0,(2,3)));ax.set_xlim(-.55,.55);ax.set_xticks([-.5,0,.5],['−0.5','0','0.5']);ax.set_xlabel('Input shift (scaled units)',labelpad=3);ax.set_ylabel('Δ share (10⁻³ pp)',labelpad=2);panel(ax,letter,NLAB[idx]);tidy(ax)
save(fig,'Figure_S1','Supplementary Figure S1. Conditional sensitivities and responses of the direct joint MM-GNNWR. a, Group sums of absolute gradients across 1,980 cells; points show three frozen seed estimates and segments their range, on a logarithmic axis. b, Negative, zero and positive gradient proportions for seven structural/coordinate inputs. c–f, Conditional responses to four standardized structural-input shifts, with the prior and GWR query base held fixed; curves and bands show the cellwise median and interquartile range after averaging three seeds. These are conditional model sensitivities, not intervention effects.')
DISPLAY['S1']={'group_rows':24,'sign_rows':7,'response_rows':20,'curve_multiplier':1000}

# S2: exact sign reversal only, so positive gain means lower error for full MM.
paired=read(DATA/'Figure_S3_current190_all36_paired.csv')
SETTINGS=['Z1','Z2','B1','B2','N1','N2'];COMPS=['no_structural_weight_adaptation','no_optical','Ridge','RandomForest','ExtraTrees','HistGradientBoosting'];CLAB=['Fixed weights','No optical','Ridge','RF','ET','HGB']
assert len(paired)==36
H=116;fig=figmm(H)
for i,s in enumerate(SETTINGS):
 row,col=divmod(i,3);ax=axmm(fig,29+col*53,66-row*49,42,34,H)
 q=paired[paired.setting.eq(s)].set_index('comparator').loc[COMPS]
 for j,(_,r)in enumerate(q.iterrows()):
  est=-r.full_minus_comparator*1000;lo=-r.CI_high*1000;hi=-r.CI_low*1000;cc=GREEN if est>=0 else PINK
  assert -1<=lo<=est<=hi<=2.1,(s,r.name,lo,est,hi)
  ax.plot([lo,hi],[j,j],color=cc,lw=1.1,alpha=.85)
  ax.plot([lo,lo],[j-.07,j+.07],color=cc,lw=.6);ax.plot([hi,hi],[j-.07,j+.07],color=cc,lw=.6)
  ax.scatter(est,j,s=23 if j<2 else 18,marker='D'if j<2 else'o',c=cc,ec='white',lw=.4,zorder=3)
 ax.axvline(0,color='#747E77',lw=.65,ls=(0,(2,3)));ax.set_ylim(5.6,-.6);ax.set_xlim(-1,2.1);ax.set_xticks([-1,0,1,2],['−1','0','1','2']);ax.set_yticks(range(6),CLAB if col==0 else['']*6);tidy(ax,True);ax.set_yticks(range(6),CLAB if col==0 else['']*6)
 panel(ax,string.ascii_lowercase[i],s+f' · n = {int(q.n_paired_regions.iloc[0])}')
ftext(fig,104,4,'MAE gain from full MM-GNNWR (10⁻³ pp)',H,ha='center',fontsize=8.2)
handles=[Line2D([0],[0],color=GREEN,marker='o',ms=3,lw=1,label='MM lower error'),Line2D([0],[0],color=PINK,marker='o',ms=3,lw=1,label='MM higher error')]
fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.56,1.01),ncol=2,frameon=False,handlelength=1.1,columnspacing=1.6,fontsize=7.8)
save(fig,'Figure_S2','Supplementary Figure S2. Spatial adaptation lowers reconstruction error in all six settings, while gains over conventional controls vary. a–f, All 36 paired MAE contrasts from Table S5, displayed as comparator minus full direct MM-GNNWR (190 inputs); positive values favour MM-GNNWR. Diamonds mark structural and optical ablations; circles mark four same-information conventional controls (RF, random forest; ET, extra trees; HGB, histogram gradient boosting). Bars reproduce the frozen descriptive 95% paired held-region bootstrap intervals, with their signs reversed consistently with the estimates. Z/B/N denote zone/block/north–south layouts, 1/2 denote buffer kilometres, and n is the number of held regions; each setting covers 1,980 cells. No fitting or resampling was performed.')
DISPLAY['S2']={'contrasts':36,'operation':'gain=-published difference; endpoints=-old high,-old low','filtering':False}

# S3: absolute errors, quantile classes pooled across BOTH architectures per metric.
arch=read(DATA/'Figure_S4_current190_all384_architecture_reference.csv')
ARMS=['full','no_video','no_photos','no_facility_text','no_optical','no_enterprise','availability_only','no_structural_weight_adaptation'];ALAB=['Full','− video','− photos','− facility text','− optical','− enterprise','Availability only','Fixed weights']
assert len(arch)==384
H=125;fig=figmm(H);heatproof={}
for i,(a,metric)in enumerate([('input','MAE_pp'),('input','RMSE_pp'),('spatial','MAE_pp'),('spatial','RMSE_pp')]):
 row,col=divmod(i,2);x=27+85*col;y=74-56*row
 ax=axmm(fig,x,y,54,40,H)
 allv=arch.loc[arch.metric.eq(metric),'absolute_error_x1000_pp'].to_numpy();edges=np.quantile(allv,np.linspace(0,1,10));assert np.unique(edges).size==10
 q=arch[arch.architecture.eq(a)&arch.metric.eq(metric)].set_index(['arm','setting','policy'])
 values=np.array([[q.loc[(arm,s,p),'absolute_error_x1000_pp']for s in SETTINGS for p in ['query','mixed']]for arm in ARMS])
 norm=BoundaryNorm(edges,9,clip=True)
 im=ax.pcolormesh(np.arange(13)-.5,np.arange(9)-.5,values,cmap=CMAP,norm=norm,edgecolors='white',linewidth=.25,rasterized=False)
 ax.set_xlim(-.5,11.5);ax.set_ylim(7.5,-.5);ax.set_yticks(range(8),ALAB if col==0 else ['']*8);ax.set_xticks(range(12),['Q','L']*6);ax.tick_params(length=0,pad=3)
 for k,s in enumerate(SETTINGS):ax.text((2*k+1)/12,-.16,s,transform=ax.transAxes,ha='center',fontsize=7.8)
 for boundary in [1.5,3.5,5.5,7.5,9.5]:ax.axvline(boundary,color='white',lw=1)
 for sp in ax.spines.values():sp.set_visible(False)
 for t in ax.get_yticklabels():
  if t.get_text()=='Full':t.set_fontweight('bold')
 panel(ax,string.ascii_lowercase[i],('Input-conditioned'if a=='input'else'Spatial-distance')+' · '+metric.split('_')[0])
 cax=axmm(fig,x+56,y,1.8,40,H);cb=fig.colorbar(im,cax=cax,spacing='uniform',ticks=edges[[0,2,4,5,7,9]])
 cb.ax.set_yticklabels([f'{z:.2f}'for z in edges[[0,2,4,5,7,9]]]);cb.ax.tick_params(length=1.8,width=.4,pad=2,labelsize=7.5);cb.ax.minorticks_off();cb.outline.set_linewidth(.4);cb.solids.set_rasterized(False)
 classes=np.clip(np.searchsorted(edges,allv,side='right')-1,0,8)
 heatproof[metric]={'boundaries':edges.tolist(),'class_counts':np.bincount(classes,minlength=9).tolist(),'n':len(allv),'same_scale_for_both_architectures':True}
ftext(fig,100,2.5,'Error (10⁻³ pp) · shared pooled quantile classes within each metric',H,ha='center',fontsize=7.8)
save(fig,'Figure_S3','Supplementary Figure S3. Input-conditioned spatial weights generally yield lower error than the distance-only alternative. a,b, Input-conditioned architecture; c,d, spatial-distance architecture, retaining all eight arms, six settings and both reference policies (384 absolute errors; Tables S7–S8). Colours show nine pooled quantile classes, separately for MAE and RMSE, using all 192 values per metric across both architectures: green denotes lower error, pale neutral the middle class and pink higher error. Adjacent colour keys report the actual class boundaries in 10⁻³ percentage points; identical metrics use identical thresholds. Neutral does not denote zero or statistical significance. Q uses eligible-training query references throughout; L uses stored buffer-excluded training references and query references elsewhere. Estimates average three seed-wise metrics within held region and then give regions equal weight; this is development evidence on previously examined geography.')
DISPLAY['S3']={'values':384,'display_quantity':'Unchanged absolute errors, not signed differences','quantiles':heatproof,'palette':COLORS,'all_values_retained':True}

# S4: all registered draws, ranked mean colouring only; frozen mean/SD unchanged.
draw=read(DATA/'Figure_S5_archived153_all100draws_all7methods.csv');summary=read(DATA/'archived153_simulation_summary_original.csv')
MODELS=['ols','ridge','hgb','gwr','gnnwr','gcnnwr','mm_gnnwr'];MLAB=['OLS','Ridge','HGB','GWR (structural)','GNNWR','GCNNWR','MM-GNNWR (staged)'];METRICS=['allocation_RMSE_noisefree_pp','S2_effect_RMSE','I1_effect_RMSE','T1_effect_RMSE'];TITLES=['Allocation RMSE','S₂ effect RMSE','I₁ effect RMSE','T₁ effect RMSE']
assert len(draw)==2800 and draw.value.isna().sum()==300
H=121;fig=figmm(H)
for i,metric in enumerate(METRICS):
 row,col=divmod(i,2);ax=axmm(fig,42+79*col,73-55*row,55,36,H)
 means=draw[draw.metric.eq(metric)].groupby('model').display_value_x1000.mean();rank=means.rank(method='average');colors={m:SMOOTH((rank.loc[m]-1)/(rank.count()-1))for m in rank.index if pd.notna(rank.loc[m])}
 maxv=0
 for j,m in enumerate(MODELS):
  values=draw[draw.model.eq(m)&draw.metric.eq(metric)].sort_values('seed').display_value_x1000.to_numpy()
  if np.isnan(values).all():ax.text(.02,j,'NA',transform=ax.get_yaxis_transform(),ha='left',va='center',color=GREY,fontsize=7.8);continue
  assert len(values)==100 and np.isfinite(values).all()
  off=((np.arange(100)*37)%101/100-.5)*.46;cc=colors[m]
  ax.scatter(values,j+off,s=4.6,color=cc,alpha=.48,edgecolors='#778078',linewidths=.15,zorder=2)
  sr=summary[summary.model.eq('mm_staged'if m=='mm_gnnwr'else m)&summary.metric.eq(metric)].iloc[0];mean=sr['mean']*1000;sd=sr['SD']*1000
  assert np.isclose(values.mean(),mean,rtol=1e-12,atol=1e-12)
  ax.errorbar(mean,j,xerr=sd,fmt='D',ms=3.1,mfc='white',mec='#44544A',color='#6F7772',lw=1.05,capsize=1.9,zorder=4)
  maxv=max(maxv,values.max())
 ax.set_xlim(0,maxv*1.06);ax.set_ylim(6.6,-.6);ax.xaxis.set_major_locator(MaxNLocator(4,prune='upper'));ax.set_yticks(range(7),MLAB if col==0 else['']*7);ax.set_xlabel('RMSE (10⁻³ pp)'if i==0 else'RMSE (10⁻³ pp per unit)',labelpad=3);tidy(ax,True);ax.set_yticks(range(7),MLAB if col==0 else['']*7);panel(ax,string.ascii_lowercase[i],TITLES[i])
ftext(fig,106,3,'All 100 draws · diamond / bar: frozen mean ± sample SD',H,ha='center',fontsize=7.8)
save(fig,'Figure_S4','Supplementary Figure S4. Recovery varies across methods and estimands in the archived staged-model simulation. a, Noisefree allocation RMSE; b–d, own-cell S₂, I₁ and T₁ derivative RMSE. Every registered method and all 100 independent draws are retained, with points separated by deterministic vertical offsets; diamonds and bars show the frozen mean ± sample SD, not confidence intervals. Colours order mean errors within each panel from lower (green) through neutral to higher (pink), without changing point locations. Each draw evaluates the same 256 northeast cells of the 4,096-cell lattice; HGB remains NA for smooth derivatives. This is the archived staged 153-input MM-GNNWR benchmark, separate from the current 190-input empirical model and the native coefficient adapter.')
DISPLAY['S4']={'rows':2800,'NA_rows':300,'all100_draws':True,'means_and_SD':'Original frozen values','colour':'Within-panel empirical ordering of mean errors','filters':None}

assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in PINS.items())
(HERE/'FIGURE_QA.json').write_text(json.dumps({'status':'RENDERED_AWAITING_ROOT_VISUAL_REVIEW','figures':QA,'display':DISPLAY,'source_hashes':PINS,'new_training':False,'new_resampling':False,'rescored_models':False},ensure_ascii=False,indent=2),encoding='utf8')
print(json.dumps({'rendered':4,'out':str(OUT),'minimum_font':min(q['minimum_font_pt']for q in QA),'heatmap_old_positive_fraction':319/384,'quantile_counts':heatproof},ensure_ascii=False))
