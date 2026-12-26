"""Render the matched local gradient-direction projection from exported diagnostics."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'paper/elsevier/figures/gradient_direction_projection.json').read_text())
labels=list(data['combined'])
points=np.array([data['combined'][k] for k in labels])
raw=np.array(data['raw_reference_means'])
colors=['#0072B2','#984EA3','#00865F','#D55E00','#B8860B']
fig,ax=plt.subplots(figsize=(7.2,4.7),layout='constrained')
# reference-gradient mean points used to define the shared local basis
for i,(x,y) in enumerate(raw):
    ax.scatter(x,y,s=46,color='#9aa3ad',alpha=.75,marker='o',edgecolor='white',linewidth=.6,zorder=2)
    ax.text(x+0.008,y+0.008, f'$g_{{{i+1}}}$', color='#5b6570', fontsize=9)
for (label,(x,y),color) in zip(labels,points,colors):
    ax.annotate('',xy=(x,y),xytext=(0,0),
                arrowprops={'arrowstyle': '->', 'lw': 2, 'color': color, 'alpha': .9})
    ax.scatter(x,y,s=75,color=color,label=label,edgecolor='white',linewidth=.8,zorder=3)
ax.axhline(0,color='.75',lw=.8); ax.axvline(0,color='.75',lw=.8)
ax.set_xlabel('Principal component 1 of unit-normalized gradient direction')
ax.set_ylabel('Principal component 2 of unit-normalized gradient direction')
ax.set_title('Local optimizer directions on matched validation batches',loc='left',weight='bold')
ax.legend(frameon=False,fontsize=8,ncol=2,loc='best')
ax.grid(alpha=.2); ax.spines[['top','right']].set_visible(False)
fig.savefig(ROOT/'paper/elsevier/figures/gradient_direction_projection.pdf')
fig.savefig(ROOT/'paper/elsevier/figures/gradient_direction_projection.png',dpi=220)
