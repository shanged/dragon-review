"""Reproducible development figures. These are research plots, not presentation slides."""

from pathlib import Path
from collections import Counter

from .annotation import LABELS
from .io import read_json,write_json
from .modeling import predict_features,verify_inputs


def pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False})
    return plt


def plot_snapshot(match,timeline,row,prediction,output):
    plt=pyplot()
    frame=next(f for f in timeline["info"]["frames"] if f["timestamp"]==row["snapshot_ms"])
    roster={p["participantId"]:p for p in match["info"]["participants"]}
    fig,(ax,prob)=plt.subplots(1,2,figsize=(11,7),gridspec_kw={"width_ratios":[1.6,1]})
    for team,color,marker in ((100,"#2563eb","o"),(200,"#dc2626","^")):
        for pid,p in frame["participantFrames"].items():
            member=roster[int(pid)]
            if member["teamId"]!=team:continue
            x,y=p["position"]["x"],p["position"]["y"]
            alive=p.get("championStats",{}).get("health",0)>0
            ax.scatter(x,y,c=color,marker=marker,s=65,alpha=1 if alive else .3)
            ax.annotate(str(pid),(x,y),xytext=(5,5),textcoords="offset points",fontsize=9)
        ax.scatter([],[],c=color,marker=marker,label="Blue team" if team==100 else "Red team")
    ax.scatter([9866],[4414],marker="*",s=180,c="#b7791f",label="Approximate dragon pit")
    ax.set(xlim=(0,15000),ylim=(0,15000),xlabel="Map x coordinate",ylabel="Map y coordinate",title="Recorded pre-spawn positions")
    ax.set_aspect("equal"); ax.legend(loc="upper left",fontsize=8)
    values=[prediction["probabilities"][c] for c in LABELS]
    prob.barh(list(LABELS),values,color=["#2563eb","#dc2626","#64748b"])
    prob.invert_yaxis()
    prob.set(xlim=(0,1),xlabel="Estimated probability",title="Pilot model prediction")
    for i,value in enumerate(values):prob.text(min(value+.025,.84),i,f"{value:.0%}",va="center")
    fig.suptitle(f"{row['match_id']} | spawn {row['spawn_index']} at {row['spawn_ms']/60000:.2f} min",fontsize=13)
    for team,y,side in ((100,.085,"Blue"),(200,.06,"Red")):
        members="   ".join(f"{pid}: {p.get('championName',str(pid))}" for pid,p in sorted(roster.items()) if p['teamId']==team)
        fig.text(.5,y,f"{side} — {members}",ha="center",fontsize=9)
    fig.text(.5,.025,f"Snapshot age: {row['snapshot_age_ms']/1000:.1f}s. Schematic coordinates, not terrain. Development model; probabilities not calibrated.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.13,1,.94)); fig.savefig(output,dpi=160); plt.close(fig)


def development_figures(dataset,splits,run,data_root,output):
    run,output=Path(run),Path(output)
    if output.exists():raise ValueError("Use a new output directory to preserve previous figures")
    rows=verify_inputs(dataset,splits,synthetic=dataset["synthetic"])
    if splits.get("scope")!="development_only":raise ValueError("These plots require development-only splits")
    protocol=read_json(run/"protocol.json")
    if protocol["split_sha256"]!=splits["split_sha256"]:raise ValueError("Model/split mismatch")
    output.mkdir(parents=True)
    plt=pyplot()
    records=[("Gold-lead heuristic",protocol["gold_validation"])]
    records.extend((f"{m['family']} / {m['feature_set']}",m["validation"]) for m in protocol["models"])
    fig,ax=plt.subplots(figsize=(10,6))
    names=[n for n,_ in records]; values=[s["balanced_accuracy"] for _,s in records]
    ax.barh(names,values,color="#2563eb"); ax.invert_yaxis()
    ax.set(xlim=(0,1),xlabel="Validation balanced accuracy (mean class recall)",
           title=f"Preliminary model comparison | {len(splits['cohorts']['validation'])} validation matches, {len(rows['validation'])} opportunities")
    for i,v in enumerate(values):ax.text(min(v+.012,.94),i,f"{v:.3f}",va="center")
    fig.text(.5,.02,"Settings selected using this same validation cohort. Small development sample; not final test results.",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,1)); fig.savefig(output/"validation-comparison.png",dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4))
    for is_first,label,color in ((True,"First dragon","#2563eb"),(False,"Later dragons","#d97706")):
        ages=[r["snapshot_age_ms"]/1000 for r in dataset["rows"] if (r["spawn_index"]==1)==is_first]
        ax.hist(ages,bins=list(range(0,66,5)),alpha=.65,label=f"{label} (n={len(ages)})",color=color)
    ax.set(xlabel="Age of latest available snapshot at spawn (seconds)",ylabel="Opportunities",title="How stale are the position inputs?")
    ax.legend(); fig.tight_layout();fig.savefig(output/"snapshot-age.png",dpi=160);plt.close(fig)
    chosen=sorted(rows["validation"],key=lambda r:(r["game_start_ms"],r["spawn_index"]))[0]
    prediction=predict_features(run,[chosen["features"]])[0]
    folder=Path(data_root)/"raw"/chosen["match_id"]
    plot_snapshot(read_json(folder/"match.json"),read_json(folder/"timeline.json"),chosen,prediction,output/"position-snapshot.png")
    summary={"scope":"development_only","dataset_sha256":dataset["dataset_sha256"],"split_sha256":splits["split_sha256"],
             "selected_id":protocol["selected_id"],"train_matches":len(splits["cohorts"]["train"]),"validation_matches":len(splits["cohorts"]["validation"]),
             "train_examples":len(rows["train"]),"validation_examples":len(rows["validation"]),
             "validation_class_counts":dict(Counter(r["label"] for r in rows["validation"])),
             "scores":[{"name":name,"balanced_accuracy":score["balanced_accuracy"],"macro_f1":score["macro_f1"]} for name,score in records],
             "example_selection":"Earliest validation match, first eligible opportunity; not selected by correctness",
             "example":{"match_id":chosen["match_id"],"spawn_index":chosen["spawn_index"],"prediction":prediction}}
    write_json(output/"summary.json",summary)
    return summary
