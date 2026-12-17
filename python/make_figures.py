"""Figures sized for the two-column KIPS layout (81 mm column, 170 mm full width) -> figures/figNN.png, numbered as in the paper.
Fig. 4 and Fig. 5 need data/imu_runs.mat and are skipped without it; the rest use results/*.csv only."""
import csv, collections, pathlib, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy.io import loadmat; from scipy.signal import welch
R=pathlib.Path(__file__).resolve().parents[1]; F=R/"figures"; F.mkdir(parents=True,exist_ok=True); C,W=3.19,6.69
B,O,A,Y,M="#257de0","#f47230","#00b894","#f2a600","#ee7fac"; INK,INK2,GRID,GREY="#191919","#555555","#e4e4e4","#9a9a9a"
plt.rcParams.update({"font.family":"Arial","font.size":7.5,"axes.edgecolor":"#bbbbbb","axes.labelcolor":INK,"xtick.color":INK2,"ytick.color":INK2,"axes.spines.top":False,"axes.spines.right":False,
 "axes.grid":True,"grid.color":GRID,"grid.linewidth":.5,"axes.axisbelow":True,"axes.titlesize":8,"axes.titleweight":"bold","legend.frameon":False,"legend.fontsize":7})
NAME={"asp":"Road","bipo":"Ground","humji":"Pathway","grass":"Field","bodo":"Block","unk":"Unknown"}; COL={"asp":B,"bipo":O,"humji":A,"grass":Y,"bodo":M}; MK={"asp":"o","bipo":"s","humji":"^","grass":"D","bodo":"P"}
T4=["asp","bipo","humji","grass"]; T5=["asp","bodo","bipo","humji","grass"]
rd=lambda n:list(csv.DictReader(open(R/"results"/n,encoding="utf-8-sig")))
def save(f,n): f.savefig(F/f"{n}.png",dpi=400); plt.close(f)
def mean(rows,m):
    c=collections.defaultdict(list)
    for r in rows: c[(r["unknown"],r["fold"])].append(float(r[m]))
    return np.mean([np.mean(v) for v in c.values()])
# Fig. 1: pipeline
f=plt.figure(figsize=(W,2.05)); ax=f.add_axes([0,0,1,1]); ax.axis("off"); ax.set(xlim=(0,100),ylim=(0,31))
def box(x,y,w,h,t,c="#f3f6fa",e=B): ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.2,rounding_size=.8",fc=c,ec=e,lw=.9)); ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7,color=INK)
def arr(a,b): ax.annotate("",b,a,arrowprops=dict(arrowstyle="-|>",color=INK2,lw=.9,shrinkA=0,shrinkB=0))
box(1,10.5,11.5,10,"3-axis gyro\n100 Hz\n2 s window"); box(16,10.5,13,10,"27 features\nPSD + time\nlog, z-score"); arr((12.9,15.5),(15.6,15.5))
for i,n in enumerate(["Road","Ground","Pathway"]): y=22.5-i*10.5; box(34,y,15.5,7,f"AE ensemble (K=5)\n{n}"); arr((29.4,15.5),(33.6,y+3.5)); arr((49.9,y+3.5),(54.3,15.5))
box(54.8,8.5,16.5,14,"reconstruction error\n+ latent Mahalanobis,\nstandardized on\nheld-out drives"); arr((71.7,15.5),(74.3,15.5)); box(74.8,10.5,10,10,"min over\nclasses,\n2 s mean")
box(89.5,21.5,9.5,7,"Unknown","#fdf1ea",O); box(89.5,2.5,9.5,7,"RBF-SVM\n3 classes"); arr((85.2,17),(89.1,24)); arr((85.2,14),(89.1,7)); ax.text(85.9,22,"> thr.",fontsize=7,color=INK2,ha="right"); ax.text(85.9,7.6,"≤ thr.",fontsize=7,color=INK2,ha="right"); save(f,"fig01")
# Fig. 4: spectra
if (R/"data/imu_runs.mat").exists():
    runs=loadmat(R/"data/imu_runs.mat",squeeze_me=True,struct_as_record=False)["runs"]; seg=lambda r:r.gyro[(r.t>=21)&(r.t<=40)]; psd=lambda x:welch(x,100,"hamming",256,128,512)
    f,axs=plt.subplots(3,1,figsize=(C,4.3),sharex=True)
    for a in range(3):
        for t in T5:
            P=[psd(seg(r)[:,a]) for r in runs if r.terrain==t and r.run<=5]; axs[a].plot(P[0][0],10*np.log10(np.mean([p[1] for p in P],0)),color=COL[t],lw=1.3,ls="--" if t=="bodo" else "-",label=NAME[t])
        axs[a].set_title(["(A) Roll rate","(B) Pitch rate","(C) Yaw rate"][a],pad=3); axs[a].set(xlim=(0,50),ylabel="PSD [dB]")
    axs[2].set_xlabel("Frequency [Hz]"); f.legend(*axs[0].get_legend_handles_labels(),ncol=5,loc="upper center",columnspacing=.9,handlelength=1.4,handletextpad=.4); f.tight_layout(rect=(0,0,1,.955),h_pad=.5); save(f,"fig04")
    # Fig. 5: one point per drive
    f,ax=plt.subplots(figsize=(C,2.45))
    for t in T5:
        xy=np.array([(lambda p:(np.sum(p[0]*p[1])/np.sum(p[1]),np.sqrt(np.mean(seg(r)[:,1]**2))))(psd(seg(r)[:,0])) for r in runs if r.terrain==t and r.run<=5]); ax.scatter(*xy.T,s=30,color=COL[t],marker=MK[t],edgecolor="white",lw=.6,label=NAME[t],zorder=3)
    ax.set(xlabel="Spectral centroid of roll rate [Hz]",ylabel="RMS of pitch rate [rad/s]"); f.legend(*ax.get_legend_handles_labels(),ncol=5,loc="upper center",columnspacing=.7,handletextpad=.1); f.tight_layout(rect=(0,0,1,.94)); save(f,"fig05")
else: print("data/imu_runs.mat not found: skipping Fig. 4 and Fig. 5")
# Fig. 6: operating points
D=rd("03_openset.csv"); dets=list(dict.fromkeys(r["detector"] for r in D)); f,ax=plt.subplots(figsize=(C,2.75))
OFF={"Proposed":(8,3),"AE-pooled+MD":(-25,7),"OCSVM":(-31,0),"iForest":(6,-6),"kNN":(-19,3),"Mahalanobis":(-50,-4),"LOF":(6,0),"PCA":(6,-2),"AE-pooled":(-4,-11),"SVM-MSP":(7,-2),"MLP-MSP":(7,-2)}
for d in dets:
    q=[r for r in D if r["detector"]==d]; x,y=mean(q,"FPR"),mean(q,"TPR"); p=d=="Proposed"; ax.scatter(x,y,s=52 if p else 26,color=O if p else GREY,edgecolor="white",lw=.6,zorder=4 if p else 3)
    if d in OFF: ax.annotate(d,(x,y),OFF[d],textcoords="offset points",fontsize=6.6,fontweight="bold" if p else "normal",color=INK)
ax.axvline(5,color=INK2,lw=.7,ls=":"); ax.text(5.06,71,"target 5%",fontsize=6.6,color=INK2); ax.set(xlabel="Known rejected, FPR [%]",ylabel="Unknown detected, TPR [%]",xlim=(3,8),ylim=(0,76)); f.tight_layout(); save(f,"fig06")
# Fig. 8: cumulative ablation by unknown terrain
Z=rd("05_ablation.csv"); va=list(dict.fromkeys(r["variant"] for r in Z if r["group"]=="A")); f,axs=plt.subplots(2,1,figsize=(C,3.7),sharex=True)
for ax,m,t in zip(axs,["AUROC","TPR"],["(A) AUROC [%]","(B) Unknown detected, TPR [%]"]):
    for u in T4: ax.plot(range(4),[mean([r for r in Z if r["group"]=="A" and r["variant"]==v and r["unknown"]==u],m) for v in va],color=COL[u],marker=MK[u],ms=4.5,mec="white",mew=.5,lw=1.4,label=NAME[u])
    ax.set_title(t,pad=3); ax.set_ylim((60,102) if m=="AUROC" else (0,104))
axs[1].set_xticks(range(4),["baseline","+ log\nfeatures","+ cross-run\ncalibration","+ temporal\nintegration"]); f.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc="upper center",columnspacing=1.1); f.tight_layout(rect=(0,0,1,.95)); save(f,"fig08")
# Fig. 9: sensitivity
f,axs=plt.subplots(1,3,figsize=(W,2.0))
for ax,g,xl,ms,tt in zip(axs,["C-alpha","C-M","D-win"],["Nominal α","Integration length M [windows]","Window length [s]"],[("TPR","FPR"),("AUROC","TPR"),("AUROC","ClosedAcc")],"ABC"):
    vs=sorted({r["variant"] for r in Z if r["group"]==g},key=float); x=[float(v) for v in vs]
    for m,c,mk in zip(ms,(B,O),("o","s")): ax.plot(x,[mean([r for r in Z if r["group"]==g and r["variant"]==v],m) for v in vs],color=c,lw=1.4,marker=mk,ms=4.5,mec="white",mew=.5,label={"ClosedAcc":"SVM accuracy"}.get(m,m))
    ax.set(xlabel=xl,ylim=(0,100) if g!="D-win" else (80,100)); ax.set_title(f"({tt})",loc="left",pad=3); ax.legend(loc="center right" if g!="D-win" else "lower right")
axs[0].set_ylabel("[%]"); axs[0].plot([0,.2],[0,20],color=INK2,lw=.7,ls=":"); axs[0].text(.2,23,"FPR = α",fontsize=6.6,color=INK2,ha="right"); f.tight_layout(w_pad=1.2); save(f,"fig09")
# Fig. 7: confusion
def cm(ax,y,p,lb,t):
    Q=np.array([[sum(1 for a,b in zip(y,p) if a==i and b==j) for j in lb] for i in lb]); P=Q/Q.sum(1,keepdims=True); ax.imshow(P,cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b",["#ffffff",B]),vmin=0,vmax=1,aspect="auto"); ax.grid(False)
    for i in range(len(lb)):
        for j in range(len(lb)): ax.text(j,i,f"{Q[i,j]}\n{100*P[i,j]:.0f}%",ha="center",va="center",fontsize=6.6,linespacing=.95,color="white" if P[i,j]>.6 else INK)
    ax.set_xticks(range(len(lb)),[NAME[l] for l in lb],fontsize=6.6); ax.set_yticks(range(len(lb)),[NAME[l] for l in lb],fontsize=6.6); ax.set_title(t,pad=4); ax.set_xlabel("Predicted"); ax.tick_params(length=0); [s.set_visible(False) for s in ax.spines.values()]
CW=rd("04_closedset_windows.csv"); WW=rd("03_openset_windows.csv"); f,axs=plt.subplots(1,3,figsize=(W,2.35),gridspec_kw=dict(width_ratios=[3,5,4]))
for ax,t,lb,tt in [(axs[0],"3-class",["asp","bipo","humji"],"(A) SVM, 3 classes"),(axs[1],"5-class(+Block)",T5,"(B) SVM, 5 classes")]:
    q=[r for r in CW if r["task"]==t and r["model"]=="SVM-RBF(log)"]; cm(ax,[r["y"] for r in q],[r["pred"] for r in q],lb,tt)
q=[r for r in WW if r["detector"]=="Proposed" and r["unknown"]=="grass"]; cm(axs[2],["unk" if r["y"]=="grass" else r["y"] for r in q],["unk" if float(r["u"])>0 else r["svm"] for r in q],["asp","bipo","humji","unk"],"(C) Full system, Field unknown")
axs[0].set_ylabel("Actual"); f.tight_layout(w_pad=.8); save(f,"fig07")
# Fig. 10: score traces
f,axs=plt.subplots(1,5,figsize=(W,1.95),sharey=True)
for k,ax in enumerate(axs,1):
    for t in T4: u=[float(r["u"]) for r in q if r["run"]==str(k) and r["y"]==t]; ax.plot(23+np.arange(len(u))*.25,u,color=COL[t],lw=1.2,label=NAME[t]+(" (unknown)" if t=="grass" else ""))
    ax.axhline(0,color=INK,lw=.7,ls="--"); ax.set_title(f"Drive {k}",pad=3); ax.set_xlabel("Time [s]")
axs[0].set_ylabel("Score − threshold"); f.legend(*axs[0].get_legend_handles_labels(),ncol=4,loc="upper center"); f.tight_layout(rect=(0,0,1,.92),w_pad=.4); save(f,"fig10"); print("ok")
