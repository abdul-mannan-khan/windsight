import pandas as pd, numpy as np, sys
S=sys.argv[1]; k=["set_seed","idx"]; P=[]
T={n:pd.read_csv(f"{S}/tilt_{n}.csv") for n in ["const","L","S"]}
for c in ["london","manhattan","procedural"]:
    a=pd.read_csv(f"code/out/phaseN/b7/b7_{c}_train.csv"); a=a[a.idx<100][k+["lab_safe","E_Wh","t_mission","theta","customer"]].rename(columns={"lab_safe":"s_B","E_Wh":"e_B","t_mission":"tm_B"})
    def arm(df,n):
        df=df.drop_duplicates(k)[k+["lab_safe","E_Wh","E_pred_Wh","t_mission"]].rename(columns={"lab_safe":"s_"+n,"E_Wh":"e_"+n,"E_pred_Wh":"ep_"+n,"t_mission":"tm_"+n})
        return df.merge(T[n][T[n].city==c].drop(columns="city").add_suffix("_"+n).rename(columns={"idx_"+n:"idx"}),on="idx",how="left")
    d=a.merge(arm(pd.read_csv(f"results_vast/vlmB-b7c/b7cconst_{c}_train.csv"),"const"),on=k,how="left")
    d=d.merge(arm(pd.read_json(f"results_vast/vlmB-b7l/b7lK30q75_{c}_train.csv.part.jsonl",lines=True),"L"),on=k,how="left")
    d=d.merge(arm(pd.read_json(f"results_vast/vlmB-b7l/ress/b7s_{c}_train.csv.part.jsonl",lines=True),"S"),on=k,how="left")
    tr=pd.read_csv(f"results_vast/vlmB-b7c/b7ctruth_{c}_train.csv")[k+["lab_safe","E_Wh"]].rename(columns={"lab_safe":"s_T","E_Wh":"e_T"})
    d=d.merge(tr,on=k,how="left"); d["city"]=c; P.append(d)
d=pd.concat(P).reset_index(drop=True)
for n in ["B","const","L","S","T"]: d["s_"+n]=d["s_"+n].fillna(False).astype(bool)
d.to_pickle(f"{S}/chain.pkl")
def report(tag,ch,m):
    s=np.zeros(len(d),bool); e=np.zeros(len(d)); tm=np.zeros(len(d))
    for n in set(ch): 
        mm=(ch==n).values; s[mm]=d["s_"+n].values[mm]; e[mm]=d["e_"+n].fillna(0).values[mm]
    sB=d.s_B.values; eB=d.e_B.fillna(0).values; m=m.values if hasattr(m,"values") else m
    both=s&sB&m
    by=" ".join(f"{c[:3]} {100*s[m&(d.city==c).values].mean():.0f}/{100*sB[m&(d.city==c).values].mean():.0f}" for c in ["london","manhattan","procedural"])
    mix=" ".join(f"{n}:{100*((ch==n).values&m).sum()/m.sum():.0f}%" for n in ["const","L","S","B"] if ((ch==n).values&m).sum())
    print(f"{tag:34s} n {m.sum()} SAFE {100*s[m].mean():.1f} vs B7 {100*sB[m].mean():.1f} | lost {int((sB&~s&m).sum())} gained {int((~sB&s&m).sum())} | E/SAFE {e[s&m].mean():.2f} vs {eB[sB&m].mean():.2f} ({100*(e[s&m].mean()/eB[sB&m].mean()-1):+.1f}%) both-safe {100*(e[both].sum()/eB[both].sum()-1):+.1f}% worse-energy share {100*((e>1.02*eB)&both).sum()/both.sum():.0f}% | {by} | {mix}")
all_=pd.Series(True,index=d.index)
for n in ["const","L","T"]: report("arm "+n+" alone",pd.Series(n,index=d.index),all_)
for lev in ["t_c75","t_c90","t_c95","t_fc"]:
  for tau in [36,38,40]:
    ch=pd.Series("B",index=d.index)
    okL=d[lev+"_L"]<=tau; okC=d[lev+"_const"]<=tau
    ch[okL]="L"; ch[okC]="const"
    report(f"const>L>B7  {lev} <= {tau}",ch,all_)
    ch2=pd.Series("B",index=d.index); ch2[okL]="L"; report(f"L>B7        {lev} <= {tau}",ch2,all_)
hasS=d.e_S.notna()|d.tm_S.notna()|d.t_fc_S.notna()
print("subset with fixed-arm flights:",int(hasS.sum()))
report("arm S alone",pd.Series("S",index=d.index),hasS)
for lev in ["t_c90"]:
  for tau in [38,40]:
    ch=pd.Series("S",index=d.index); ch[d[lev+"_L"]<=tau]="L"; ch[d[lev+"_const"]<=tau]="const"; report(f"const>L>S  {lev} <= {tau}",ch,hasS)
    ch=pd.Series("B",index=d.index); ch[d[lev+"_L"]<=tau]="L"; ch[d[lev+"_const"]<=tau]="const"; report(f"const>L>B7 {lev} <= {tau}",ch,hasS)
# oracle
