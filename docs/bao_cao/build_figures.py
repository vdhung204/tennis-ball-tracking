"""Regenerate report figures and evidence tables from the preserved project logs."""
from pathlib import Path
from collections import Counter, defaultdict
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from build_test_confusion import generate as generate_test_confusion

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
FIG = OUT / 'figures'
TABLE = OUT / 'tables'
FIG.mkdir(parents=True, exist_ok=True)
TABLE.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 12,
                     'axes.titlesize': 12,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titleweight': 'bold', 'savefig.dpi': 220})
BLUE, ORANGE, GREEN = '#2166ac', '#d95f02', '#238b45'

def load(p): return json.loads((ROOT / p).read_text(encoding='utf-8'))
def save(fig, name):
    fig.savefig(FIG / (name+'.png'), bbox_inches='tight', facecolor='white')
    plt.close(fig)
def polish(ax): ax.grid(alpha=.2); ax.set_axisbelow(True)

cnn = pd.read_csv(ROOT/'log/baselines/cnn_run_01/loss_history.csv')
track = pd.DataFrame(load('log/baselines/tracknetv2_run_01/history.json'))
yolo = pd.read_csv(ROOT/'log/baselines/yolo_run_01/results.csv')
comparison = pd.read_csv(ROOT/'log/phase3/comparison.csv')
cnn.to_csv(TABLE/'cnn_loss.csv',index=False)
track.to_csv(TABLE/'tracknet_loss.csv',index=False)
yolo.to_csv(TABLE/'yolo_baseline_loss.csv',index=False)
comparison.to_csv(TABLE/'comparison.csv',index=False)

fig, ax = plt.subplots(1,2,figsize=(9,4.2))
for a in ax:
    a.plot(cnn.epoch,cnn.train_loss,'o-',color=BLUE,label='Train')
    a.plot(cnn.epoch,cnn.val_loss,'s-',color=ORANGE,label='Validation')
    a.axvspan(5.5,8.3,color='#fde0dd',alpha=.6,label='Epoch 6–8')
    a.axvline(5,color=GREEN,ls='--',lw=1)
    a.set_xlabel('Epoch');a.set_ylabel('Weighted BCE');a.set_xticks(cnn.epoch);polish(a)
ax[0].set_yscale('log');ax[0].set_title('Toàn bộ lịch sử trên thang log')
ax[1].set_ylim(0,.0072);ax[1].set_title('Phóng to vùng loss nhỏ')
ax[1].annotate('Val nhỏ nhất ở epoch 5',xy=(5,cnn.val_loss[4]),xytext=(2,.0058),
               arrowprops={'arrowstyle':'->','color':GREEN},color=GREEN)
ax[0].legend(fontsize=9);fig.tight_layout();save(fig,'01_cnn_loss')

fig, ax=plt.subplots(figsize=(8,3.7))
gap=cnn.val_loss-cnn.train_loss
ax.bar(cnn.epoch[1:],gap[1:],color=[GREEN]*4+[ORANGE]*3)
ax.set(xlabel='Epoch',ylabel='Val loss − Train loss',title='Khoảng cách tổng quát hóa của CNN từ epoch 2')
ax.set_xticks(cnn.epoch[1:]);polish(ax);fig.tight_layout();save(fig,'02_cnn_gap')

fig,ax=plt.subplots(1,2,figsize=(9,4.2))
ax[0].plot(track.epoch,track.train_loss,'o-',label='Train',color=BLUE)
ax[0].plot(track.epoch,track.val_loss,'s-',label='Validation',color=ORANGE)
ax[0].set_yscale('log');ax[0].set(xlabel='Epoch',ylabel='Focal loss γ = 2',title='TrackNetV2 loss')
corrected=pd.DataFrame(load('log/baselines/tracknetv2_run_01/eval_cv2/summary.json')['validation_checkpoint_comparison'])
ax[1].plot(corrected.epoch,corrected.f1_selected*100,'o-',color=GREEN)
ax[1].axvline(4,color=ORANGE,ls='--');ax[1].set(xlabel='Epoch',ylabel='Point F1 validation (%)',title='Chọn checkpoint theo định vị bóng')
for a in ax:a.set_xticks(track.epoch);polish(a)
ax[0].legend();fig.tight_layout();save(fig,'03_tracknet_loss_f1')
corrected.to_csv(TABLE/'tracknet_corrected_val_f1.csv',index=False)

fig,ax=plt.subplots(1,3,figsize=(9,4.2))
for a,key,title in zip(ax,['box','cls','dfl'],['Box loss','Classification loss','Distribution focal loss']):
    a.plot(yolo.epoch,yolo[f'train/{key}_loss'],'o-',color=BLUE,label='Train')
    a.plot(yolo.epoch,yolo[f'val/{key}_loss'],'s-',color=ORANGE,label='Validation')
    a.set(xlabel='Epoch',ylabel='Loss',title=title);a.set_xticks(yolo.epoch);polish(a)
ax[0].legend();fig.tight_layout();save(fig,'04_yolo_losses')

fig,ax=plt.subplots(1,3,figsize=(9,4.3))
correlations=[]
for a,df,x,y,title in [(ax[0],cnn,'train_loss','val_loss','CNN weighted BCE'),
                        (ax[1],track,'train_loss','val_loss','TrackNetV2 focal'),
                        (ax[2],yolo,'train/cls_loss','val/cls_loss','YOLO classification')]:
    r=float(np.corrcoef(df[x],df[y])[0,1]);correlations.append({'model':title,'n':len(df),'pearson_r':r})
    a.scatter(df[x],df[y],c=df.epoch,cmap='viridis',s=65,edgecolors='black',linewidths=.4)
    for _,row in df.iterrows():a.annotate(str(int(row.epoch)),(row[x],row[y]),xytext=(4,4),textcoords='offset points',fontsize=9)
    a.set(xlabel='Train loss',ylabel='Validation loss',title=f'{title}\nr = {r:.3f}; n = {len(df)}');polish(a)
    a.locator_params(axis='x',nbins=3);a.locator_params(axis='y',nbins=4)
    if df[x].max()<.01:a.ticklabel_format(axis='both',style='sci',scilimits=(0,0))
fig.tight_layout();save(fig,'05_loss_correlations')
pd.DataFrame(correlations).to_csv(TABLE/'loss_correlations.csv',index=False)

ref=load('log/baselines/yolo_run_01/refinement_history_complete.json')
refrows=[]
for x in ref:refrows.append({'epoch':x['epoch'],'val_point_f1':x['selected']['f1'],**x['native_metrics']})
pd.DataFrame(refrows).to_csv(TABLE/'yolo_refinement.csv',index=False)
fig,ax=plt.subplots(1,2,figsize=(9,4.2))
base=load('log/baselines/yolo_run_01/point_history.json')
ax[0].plot([r['epoch'] for r in base],[r['selected']['f1']*100 for r in base],'o-',color=BLUE,label='Baseline LR 1e−3')
ax[0].plot([r['epoch'] for r in ref],[r['selected']['f1']*100 for r in ref],'s-',color=GREEN,label='Refinement LR 1e−4')
ax[0].set(xlabel='Epoch trong từng lượt riêng',ylabel='Point F1 validation (%)',title='YOLO trước và sau giảm learning rate');ax[0].legend(fontsize=8)
native=pd.read_csv(ROOT/'log/phase3/training_history/yolo_native_results.csv')
ax[1].plot(native.epoch,native['train/cls_loss'],'o-',color=BLUE,label='Train cls')
ax[1].plot(native.epoch,native['val/cls_loss'],'s-',color=ORANGE,label='Val cls')
ax[1].set(xlabel='Epoch fine-tune chung',ylabel='Classification loss',title='Log native hiện có chỉ gồm epoch 2 và 3')
ax[1].set_xticks([2,3]);ax[1].legend(fontsize=8)
for a in ax:polish(a)
fig.tight_layout();save(fig,'06_yolo_refinement')

fig,ax=plt.subplots(1,2,figsize=(9,4.2))
for a,name,path in [(ax[0],'CNN','cnn_balanced_probe_v2_history.json'),(ax[1],'TrackNetV2','tracknet_balanced_probe_v2_history.json')]:
    d=pd.DataFrame(load('log/phase3/training_history/'+path));b=a.twinx()
    a.plot(d.epoch,d.train_loss,'o-',color=BLUE,label='Train loss')
    b.plot(d.epoch,d.val_f1*100,'s--',color=ORANGE,label='Val point F1')
    a.set(xlabel='Epoch fine-tune',ylabel='Train loss',title=name);b.set_ylabel('Val point F1 (%)',color=ORANGE)
    a.tick_params(axis='y',labelcolor=BLUE);b.tick_params(axis='y',labelcolor=ORANGE)
    a.set_xticks([1,2,3]);polish(a)
fig.tight_layout();save(fig,'07_finetune_loss_f1')

names=['CNN','TrackNetV2','YOLO11s'];models=['cnn','tracknet','yolo']
fig,ax=plt.subplots(1,2,figsize=(9,4.5))
for a,split,title in [(ax[0],'validation','Validation'),(ax[1],'test','Test sau khi đóng băng')]:
    vals=[]
    for role in ['baseline','case']:
        vals.append([float(comparison[(comparison.model==m)&(comparison.role==role)][split+'_tracked_f1'].iloc[0])*100 for m in models])
    for offset,v,color,label in [(-.18,vals[0],BLUE,'Baseline pipeline'),(.18,vals[1],ORANGE,'Chọn trên validation')]:
        bars=a.bar(np.arange(3)+offset,v,.34,color=color,label=label)
        a.bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
    a.set_xticks(range(3),names);a.set(ylim=(0,105),ylabel='Tracking F1 (%)',title=title);polish(a)
ax[0].legend(fontsize=8,loc='lower right');fig.tight_layout();save(fig,'08_comparison')

fig,ax=plt.subplots(1,2,figsize=(9,4.5))
for offset,col,color,label in [(-.18,'test_raw_f1',BLUE,'Detector raw'),(.18,'test_tracked_f1',GREEN,'Sau tracking')]:
    v=[float(comparison[(comparison.model==m)&(comparison.role=='baseline')][col].iloc[0])*100 for m in models]
    bars=ax[0].bar(np.arange(3)+offset,v,.34,color=color,label=label);ax[0].bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
ax[0].set_xticks(range(3),names);ax[0].set(ylim=(0,100),ylabel='Test F1 (%)',title='Đóng góp hậu xử lý trên các baseline');ax[0].legend(fontsize=8)
for offset,col,color,label in [(-.18,'test_precision',BLUE,'Precision'),(.18,'test_recall',ORANGE,'Recall')]:
    v=[float(comparison[(comparison.model==m)&(comparison.role=='case')][col].iloc[0])*100 for m in models]
    bars=ax[1].bar(np.arange(3)+offset,v,.34,color=color,label=label);ax[1].bar_label(bars,fmt='%.2f',fontsize=8,padding=3)
ax[1].set_xticks(range(3),names);ax[1].set(ylim=(0,110),ylabel='Test (%)',title='Precision và recall của cấu hình được chọn');ax[1].legend(fontsize=8)
for a in ax:polish(a)
fig.tight_layout();save(fig,'09_tracking_precision_recall')

aud=load('log/data_audit/annotation_repairs/validation.json')
counts=defaultdict(Counter)
for r in aud['rallies']:counts[r['split']].update(r['statuses'])
status_table=pd.DataFrame(counts).T.fillna(0).astype(int)
status_table.to_csv(TABLE/'annotation_status_counts.csv')
fig,ax=plt.subplots(1,2,figsize=(9,4.5))
statuses=['visible','blurred_visible','uncertain','fully_occluded','out_of_frame']
colors=['#74add1','#fdae61','#d73027','#a6d96a','#bdbdbd'];bottom=np.zeros(3)
for s,c in zip(statuses,colors):
    v=np.array([counts[k][s] for k in ['train','val','test']]);ax[0].bar(names if False else ['Train','Val','Test'],v,bottom=bottom,color=c,label=s);bottom+=v
ax[0].set(ylabel='Số frame',title='Phân bố trạng thái sau rà soát');ax[0].legend(fontsize=7)
ratios=[counts[k]['blurred_visible']/(counts[k]['visible']+counts[k]['blurred_visible'])*100 for k in ['train','val','test']]
bars=ax[1].bar(['Train','Val','Test'],ratios,color=[BLUE,ORANGE,GREEN]);ax[1].bar_label(bars,fmt='%.2f%%',padding=4)
ax[1].set(ylim=(0,52),ylabel='Bóng nhòe trong mẫu dương (%)',title='Chênh lệch phân bố bóng nhòe')
for a in ax:polish(a)
fig.tight_layout();save(fig,'10_data_distribution')

def flow(name,rows,title):
    import textwrap
    fig,ax=plt.subplots(figsize=(6.3, len(rows)*.76+.8));ax.set_xlim(0,10);ax.set_ylim(0,len(rows));ax.axis('off')
    for i,(head,body) in enumerate(rows):
        y=len(rows)-i-.74
        box=FancyBboxPatch((.35,y),9.3,.57,boxstyle='round,pad=0.03,rounding_size=0.04',facecolor='#edf4fb' if i%2==0 else '#f3f3f3',edgecolor='#8da5bf')
        box.set_height(.66)
        ax.add_patch(box);ax.text(.55,y+.48,head,weight='bold',fontsize=10,va='center');ax.text(.55,y+.21,textwrap.fill(body,83),fontsize=8.5,va='center')
        if i<len(rows)-1:ax.annotate('',xy=(5,y-.1),xytext=(5,y-.015),arrowprops={'arrowstyle':'->','color':'#555'})
    ax.set_title(title,pad=12);fig.tight_layout();save(fig,name)
flow('11_end_to_end',[
('1  Thu thập video','Video tennis → kiểm tra nguồn, góc máy, độ phân giải và FPS'),
('2  Tách rally và trích frame','FFmpeg → clip liên tục → PNG giữ nguyên thứ tự thời gian'),
('3  Gán nhãn và kiểm tra','CVAT XML → box bóng + trạng thái → sửa lỗi cấu trúc và rà soát'),
('4  Chia tập theo video','Train 002/008 | Validation 005 | Test 001 | không trộn frame'),
('5  Tạo đầu vào cho từng mô hình','CNN/TrackNet: 3 RGB + heatmap | YOLO: ảnh + bbox và nhãn âm'),
('6  Huấn luyện và chẩn đoán','Train/val loss → chọn checkpoint → fine-tune có kiểm soát'),
('7  Chọn trên validation và đóng băng','Checkpoint + confidence + association; không dùng test để chỉnh'),
('8  Đánh giá test và triển khai demo','Point P/R/F1 chung → video quỹ đạo + tọa độ + metadata')],'Quy trình thực hiện từ dữ liệu đến sản phẩm')
flow('12_inference',[
('1  Video mới không cần annotation','Đọc frame và FPS → chọn hiệu chỉnh camera'),
('2  Tiền xử lý đúng với detector','3 RGB 512×288 hoặc YOLO một frame imgsz 1280'),
('3  Sinh ứng viên bóng','Heatmap sigmoid và đỉnh cục bộ hoặc tâm các bounding box'),
('4  Association offline','Confidence + chuyển động + gia tốc + màu + trạng thái mất dấu'),
('5  Xuất kết quả','MP4 + tọa độ từng frame + JSON; homography chỉ là phép chiếu 2D')], 'Luồng suy luận đã triển khai')

metrics={'cnn_val_increase_e5_e8_pct':float((cnn.val_loss[7]/cnn.val_loss[4]-1)*100),
         'cnn_train_decrease_e5_e8_pct':float((1-cnn.train_loss[7]/cnn.train_loss[4])*100),
         'cnn_e5_e8_val_f1_drop_pp':float((.8871650211565585-.8480456219555661)*100),
         'blurred_positive_pct':dict(zip(['train','val','test'],ratios)),
         'correlations':correlations}
(TABLE/'derived_metrics.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(metrics,ensure_ascii=False,indent=2))
generate_test_confusion()
print('Generated',len(list(FIG.glob('*.png'))),'figures in',FIG)
