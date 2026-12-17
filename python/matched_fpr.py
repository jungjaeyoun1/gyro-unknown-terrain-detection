"""Detection rate at a matched false alarm rate (results/07_matched_fpr.csv). Needs numpy and results/03_openset_windows.csv (seed 1).
One threshold per unknown terrain is placed on the known windows of all five test drives, then TPR is averaged over the four unknown terrains."""
import csv, collections, pathlib, numpy as np
R=pathlib.Path(__file__).resolve().parents[1]/"results"; U=["asp","bipo","humji","grass"]; A=(.05,.10,.15)
S=collections.defaultdict(list); rows=list(csv.DictReader(open(R/"03_openset_windows.csv",encoding="utf-8-sig")))
for r in rows: S[(r["detector"],r["unknown"],r["y"]==r["unknown"])].append(float(r["u"]))
with open(R/"07_matched_fpr.csv","w",newline="") as f:
    w=csv.writer(f); w.writerow(["detector","unknown"]+[f"TPR_at_FPR{int(100*a)}" for a in A])
    for d in dict.fromkeys(r["detector"] for r in rows):
        M=[]
        for u in U:
            n,p=np.array(S[(d,u,False)]),np.array(S[(d,u,True)]); v=[100*np.mean(p>np.quantile(n,1-a,method="higher")) for a in A]; M.append(v); w.writerow([d,u]+[f"{x:.2f}" for x in v])
        w.writerow([d,"mean"]+[f"{x:.2f}" for x in np.mean(M,0)])
