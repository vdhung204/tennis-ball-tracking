"""Static figures from completed measurements; no inference or model selection."""
from pathlib import Path
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

def render(package):
    package=Path(package);rows=json.loads((package/'comparison.json').read_text())
    figures=package/'figures';figures.mkdir(exist_ok=True)
    models=['cnn','tracknet','yolo'];names=['CNN','TrackNetV2','YOLO11s']
    selected={r['model']:r for r in rows if r['role']=='case'}
    baseline={r['model']:r for r in rows if r['role']=='baseline'}
    fig,axes=plt.subplots(1,2,figsize=(10,4),sharey=True)
    x=np.arange(3)
    for axis,key,title in zip(axes,['validation_tracked_f1','test_tracked_f1'],['Validation','Test — cấu hình đã cố định']):
        axis.bar(x-.18,[100*baseline[m][key] for m in models],.36,label='Baseline',color='#9ca3af')
        bars=axis.bar(x+.18,[100*selected[m][key] for m in models],.36,label='Được chọn',color='#7050b5')
        axis.bar_label(bars,fmt='%.1f',padding=3,fontsize=9)
        axis.set_xticks(x,names);axis.set_ylim(0,105);axis.set_title(title,fontsize=11)
        axis.grid(axis='y',alpha=.2);axis.set_axisbelow(True)
    axes[0].set_ylabel('Tracking F1 (%)')
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.5,1.))
    fig.text(.5,.02,'Cùng split, frame và khoảng cách 5 px; CNN/TrackNet: 3 frame 512×288; YOLO: 1 frame 1280.',ha='center',fontsize=8)
    fig.tight_layout(rect=(0,.07,1,.91));fig.savefig(figures/'tracking_comparison.png',dpi=180);plt.close(fig)
    fig,axis=plt.subplots(figsize=(9,4.5))
    runs=dict(cnn='cnn_balanced_probe_v2',tracknet='tracknet_balanced_probe_v2',yolo='yolo_blur_scale_v2')
    for model,name,color in zip(models,names,['#7050b5','#16847d','#cf7923']):
        history=json.loads((package/'training_history'/f'{runs[model]}_history.json').read_text())
        values=[baseline[model]['validation_raw_f1']]+[r['selected']['f1'] if model=='yolo' else r['val_f1'] for r in history]
        axis.plot(range(len(values)),np.asarray(values)*100,marker='o',label=name,color=color)
    axis.set(xlabel='Epoch fine-tune (0 = baseline)',ylabel='Validation F1 định vị từng frame (%)',ylim=(0,100))
    axis.set_xticks([0,1,2,3]);axis.grid(alpha=.2);axis.legend(frameon=False)
    axis.set_title('Lịch sử F1 raw — tách biệt với kết quả có tracking',fontsize=11)
    fig.tight_layout();fig.savefig(figures/'raw_validation_history.png',dpi=180);plt.close(fig)

if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('package');render(parser.parse_args().package)
