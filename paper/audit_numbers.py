import sys; sys.path.insert(0, "/Users/aayannoori/Desktop/Research/Networkanamoly/project")
"""Check every numeric claim in paper.tex against results/. Prints PASS/FAIL."""
import json, re
import pandas as pd, numpy as np

ok = bad = 0
def chk(label, claimed, actual, tol=5e-4):
    global ok, bad
    if actual is None:
        print(f"  ?? {label}: claimed {claimed} - NO SOURCE"); bad += 1; return
    good = abs(float(claimed) - float(actual)) <= tol
    print(f"  {'PASS' if good else 'FAIL'} {label}: paper={claimed}  data={actual}")
    ok, bad = ok + good, bad + (not good)

tun  = pd.read_csv("results/tuning/ait_summary.csv").set_index("model")
rob  = pd.read_csv("results/robustness/ait.csv")
abl  = pd.read_csv("results/ablation/ait.csv").set_index("model")
bench= pd.read_csv("results/benchmark/ait.csv").set_index("model")
thr  = pd.read_csv("results/paper/threshold_sweep_lexical_stats.csv")
meta = json.load(open("results/benchmark/ait_meta.json"))

print("\n### Table 1 - dataset")
chk("log lines", 156559, meta["templates"]["lines"], 0)
chk("unique raw messages", 80310, meta["templates"]["unique_raw_messages"], 0)
chk("unique templates", 25674, meta["templates"]["unique_templates"], 0)

from src.loaders import load_dataset
from src.tune import three_way_split
from src.utils import load_config
cfg = load_config()
df = load_dataset("ait", cfg).reset_index(drop=True)
tr, va, te, _, _ = three_way_split(df)
chk("train lines", 33985, len(tr), 0)
chk("train normal", 30091, int((tr.label == 0).sum()), 0)
chk("val lines", 22456, len(va), 0)
chk("test lines", 100118, len(te), 0)
chk("test attacks", 5815, int(te.label.sum()), 0)
chk("test attack pct", 5.8, 100*te.label.mean(), 0.05)
chk("total attack lines", 21008, int(df.label.sum()), 0)
chk("total attack pct", 13.4, 100*df.label.mean(), 0.05)
chk("hosts", 10, df.host.nunique(), 0)
chk("log sources", 8, df.source.nunique(), 0)

print("\n### Table 2 - detection (results/tuning/ait_summary.csv)")
T2 = {  # model: (roc, pr, bestf1, f1, prec, rec)
 "lexical_stats":(.963,.489,.657,.441,.285,.974),
 "template_frequency":(.836,.158,.274,.264,.152,.997),
 "per_source_frequency":(.836,.158,.274,.264,.152,.997),
 "lexical_iforest":(.796,.125,.232,.217,.131,.629),
 "lexical_novelty":(.775,.109,.293,.289,.169,.976),
 "novelty_knn":(.750,.099,.276,.273,.158,.996),
 "lexical_hbos":(.729,.099,.195,.165,.098,.526),
 "lof":(.629,.073,.194,.170,.097,.684),
 "ocsvm":(.440,.047,.117,.026,.016,.067),
 "pca_recon":(.405,.044,.129,.049,.029,.153),
 "hybrid":(.358,.041,.117,.011,.007,.025),
 "sequence_lstm":(.337,.041,.115,.033,.019,.102),
 "isolation_forest":(.174,.034,.112,.001,.001,.003)}
cols = ["test_roc_auc","test_pr_auc","test_best_f1","test_f1","test_precision","test_recall"]
for m,(vals) in T2.items():
    for c, v in zip(cols, vals):
        chk(f"{m}.{c}", v, round(float(tun.loc[m, c]), 3), 1e-9)

print("\n### Table 3 - poisoning")
T3roc = {"lexical_stats":(.963,.963,.963,.963,.960,.958),
         "template_frequency":(.836,.837,.840,.824,.784,.732),
         "lexical_novelty":(.775,.816,.894,.929,.527,.415),
         "novelty_knn":(.494,.413,.305,.313,.315,.303),
         "sequence_lstm":(.319,.317,.324,.222,.190,.142)}
T3f1  = {"lexical_stats":(.441,.441,.441,.441,.628,.646),
         "lexical_novelty":(.289,.323,.434,.466,.129,.095),
         "template_frequency":(.250,.264,.264,.260,.223,.187),
         "novelty_knn":(.042,.003,.002,.002,.018,.050),
         "sequence_lstm":(.033,.035,.033,.036,.033,.028)}
lv = [0.0,0.10,0.25,0.50,0.75,0.90]
for metric, tbl in (("roc_auc",T3roc), ("f1",T3f1)):
    g = rob.groupby(["model","poison_target"])[metric].mean().unstack()
    for m, vals in tbl.items():
        for L, v in zip(lv, vals):
            chk(f"{metric} {m} @{int(L*100)}%", v, round(float(g.loc[m, L]), 3), 1e-9)

print("\n### Figure 4 / 6.3 - ablation")
for m, v in (("sequence_lstm",-0.165),("pca_recon",-0.145),("isolation_forest",-0.117)):
    chk(f"gain {m}", v, round(float(abl.loc[m,"gain"]), 3), 1e-9)
for m in ("lexical_stats","template_frequency"):
    chk(f"gain {m} == 0", 0.0, float(abl.loc[m,"gain"]), 1e-9)

print("\n### 6.4 - threshold")
bi = int(thr.f1.idxmax())
chk("best F1", 0.657, round(float(thr.f1.iloc[bi]),3), 1e-9)
chk("q at best F1", 0.875, float(thr["quantile"].iloc[bi]), 1e-9)
r90 = thr[np.isclose(thr["quantile"], 0.90)].iloc[0]
chk("precision @q0.90", 0.498, round(float(r90.precision),3), 1e-9)
chk("recall @q0.90", 0.967, round(float(r90.recall),3), 1e-9)
chk("alert rate @q0.90 (%)", 11.3, round(100*float(r90.alert_rate),1), 1e-9)
cliff = float(thr[(thr["quantile"]>0.875)&(thr.f1<0.01)]["quantile"].min())
print(f"  INFO collapse begins at q={cliff:.3f} (paper says 'above q~0.93')")
chk("99th-pct tp (of 17114)", 9, int(bench.loc["lexical_stats","tp"]), 0)
chk("99th-pct attacks", 17114, int(bench.loc["lexical_stats","attacks"]), 0)
chk("val-selected q", 0.80, float(tun.loc["lexical_stats","quantile"]), 1e-9)

print("\n### 6.2 - poisoning prose")
ls = rob[rob.model=="lexical_stats"].groupby("poison_target")["recall"].mean()
chk("ls recall @0%  (%)", 97.4, round(100*float(ls.loc[0.0]),1), 1e-9)
chk("ls recall @90% (%)", 96.7, round(100*float(ls.loc[0.90]),1), 1e-9)
tl = rob.groupby("poison_target")["train_lines"].mean()
chk("train lines @0%", 30091, int(tl.loc[0.0]), 0)
chk("train lines @90%", 12554, int(tl.loc[0.90]), 0)
chk("train lines @50%", 22598, int(tl.loc[0.50]), 0)

print("\n### 6.1 - timings & near-duplicate note")
chk("lexical_stats fit_s", 0.8, float(bench.loc["lexical_stats","fit_s"]), 1e-9)
chk("lstm fit_s", 19.9, float(bench.loc["sequence_lstm","fit_s"]), 1e-9)
chk("lexical_stats score_s", 3.9, float(bench.loc["lexical_stats","score_s"]), 1e-9)
chk("lof score_s", 44.1, float(bench.loc["lof","score_s"]), 1e-9)
chk("tmpl_freq roc 6dp", 0.826936, round(float(bench.loc["template_frequency","roc_auc"]),6), 1e-9)
chk("per_src roc 6dp", 0.826930, round(float(bench.loc["per_source_frequency","roc_auc"]),6), 1e-9)

print("\n### 7 - BGL / HDFS limitation")
for ds, n, a in (("bgl",776,46), ("hdfs",1681,57)):
    b = pd.read_csv(f"results/benchmark/{ds}.csv").set_index("model")
    chk(f"{ds} test n", n, int(b.loc["lexical_stats","n"]), 0)
    chk(f"{ds} anomalies", a, int(b.loc["lexical_stats","attacks"]), 0)
    chk(f"{ds} lexical_stats F1", 0.000, float(b.loc["lexical_stats","f1"]), 1e-9)

print("\n### consistency counts quoted in prose")
chk("models in Table 2", 13, len(tun), 0)
chk("baselines (= models - 1)", 12, len(tun) - 1, 0)
chk("below-chance baselines (S7)", 5, int((tun["test_roc_auc"] < 0.5).sum()), 0)

print(f"\n{'='*60}\nPASS {ok}   FAIL {bad}")
