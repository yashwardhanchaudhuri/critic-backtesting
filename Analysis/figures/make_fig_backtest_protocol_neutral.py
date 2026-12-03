#!/usr/bin/env python3
"""Neutral circuit-style issue-level backtesting figure."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch
OUT=ARTIFACT_ROOT/'Results/generated/figures/fig00_backtest_protocol_column.pdf'
I='#59616C'; T='#4F5865'; M='#7B8490'; L='#B4BCC7'; G='#E3E7EC'; P='#F7F8FA'; W='#FFFFFF'
A='#6E97CE'; AD='#4E7BB5'; AP='#F3F7FC'; C='#A9D2B4'; Q='#F1D79E'; X='#E8ABA9'
def generate():
 OUT.parent.mkdir(parents=True,exist_ok=True)
 plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'mathtext.fontset':'dejavusans','pdf.fonttype':42})
 f,a=plt.subplots(figsize=(3.5,4.05)); a.set(xlim=(0,3.5),ylim=(0,4.05)); a.axis('off')
 def b(x,y,w,h,e=L,fc=W,r=.055,lw=.9,ls='-'): a.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',facecolor=fc,edgecolor=e,linewidth=lw,linestyle=ls,zorder=3))
 def t(x,y,s,z=6,c=T,w='regular',ha='center'): a.text(x,y,s,ha=ha,va='center',fontsize=z,color=c,weight=w,zorder=6)
 def l(x,y,u,v,c=L,lw=.9,ls='-'): a.plot([x,u],[y,v],color=c,lw=lw,ls=ls,solid_capstyle='round',zorder=1)
 def ar(x,y,u,v,c=I): a.add_patch(FancyArrowPatch((x,y),(u,v),arrowstyle='-|>',mutation_scale=8,color=c,linewidth=.9,shrinkA=0,shrinkB=0,zorder=2))
 t(.18,3.93,'POST-CUTOFF TEST CASE',5.1,M,'bold','left'); l(1.37,3.93,3.30,3.93,G,.7)
 b(.18,3.47,1.92,.34,I,P,lw=1); t(1.14,3.67,r'manuscript  $x$',6.8,w='bold'); t(1.14,3.54,'reviews unavailable',4.8,M)
 b(2.42,3.47,.88,.34,L,W,ls='--'); t(2.86,3.67,r'reviews  $r_H$',5.7,w='bold'); t(2.86,3.54,'held out',4.8,M)
 l(1.14,3.47,1.14,3.25,I); l(.57,3.25,2.47,3.25,I); cs=[]
 for x,n in [(.26,r'$M_1$'),(1.08,r'$M_2$'),(2.24,r'$M_N$')]:
  c=x+.39; cs.append(c); ar(c,3.25,c,2.98,AD); b(x,2.65,.78,.33,A,AP,.07,.95); t(c,2.815,n,6.4,AD,'bold')
 t(1.94,2.815,r'$\cdots$',7.7,M,'bold'); t(1.55,2.50,r'$C_m(x)=\operatorname{Extract}(M_m(x))$',5.3,M)
 for c in cs: l(c,2.65,c,2.29)
 l(cs[0],2.29,2.86,2.29); l(2.86,3.47,2.86,2.29,L,ls='--'); ar(1.72,2.29,1.72,2.06)
 a.add_patch(Circle((1.72,1.94),.12,facecolor=W,edgecolor=I,linewidth=.9,zorder=4)); t(1.72,1.94,r'$\oplus$',8,w='bold'); t(1.92,1.94,'source-blind merge',5,M,ha='left'); ar(1.72,1.82,1.72,1.61)
 b(.36,1.20,2.72,.41,A,AP,lw=1); t(1.72,1.46,r'$\mathcal{U}(x)=\operatorname{Merge}\!\left(\bigcup_r C_r(x)\right)$',6.4,w='bold'); t(1.72,1.29,'FROZEN ISSUE INVENTORY',4.9,AD,'bold')
 ar(1.72,1.20,1.72,.99); t(1.72,.88,r'$s(i,M_m)\in\{\mathrm{C},\mathrm{P},\mathrm{M}\}$',6.1,w='bold'); t(1.72,.73,'same issues  ×  every source',4.9,M)
 for x,c,s,n in [(.59,C,'C','caught'),(1.45,Q,'P','partial'),(2.31,X,'M','missed')]: b(x,.36,.60,.23,L,c,.045,.55); t(x+.30,.475,s,5.8,w='bold'); t(x+.30,.27,n,4.6,M)
 l(.18,.13,3.30,.13,G,.7); t(1.74,.02,r'$R_{\rm strict}=\Pr[\mathrm{C}]\quad R_{\rm hit}=\Pr[\mathrm{C}\vee\mathrm{P}]\quad C_w=\mathbb{E}[1,0.5,0]$',5)
 f.subplots_adjust(left=.01,right=.99,top=.99,bottom=.01); f.savefig(OUT); plt.close(f); print(f'Wrote {OUT}')
if __name__=='__main__': generate()
