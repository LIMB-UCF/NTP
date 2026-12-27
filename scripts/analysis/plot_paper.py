"""Render publication figures from repository result tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

MODELS = ("snn", "tsnn", "ann", "gru")
DURATIONS = ("full", "first_spike")
NAMES = dict(snn="SNN", tsnn="tSNN", ann="ANN", gru="GRU")
COLORS = dict(snn="#0072B2", tsnn="#D55E00", ann="#A64D91", gru="#00876A")
DNAMES = dict(full="Full input", first_spike="First-spike input")
REGIMES = dict(full="-", first_spike=(0, (6, 3)))


TEXTURE_COLORS = {
    "Flat": "#777777",
    "Ridges": "#0072B2",
    "Waves": "#009E73",
    "Bumps": "#E69F00",
    "Spikes": "#CC79A7",
}


def texture_types(codes):
    """Map three-digit texture codes to the families shared by the eligibility and t-SNE plots."""
    families = codes.str[1].map({"0": "Ridges", "1": "Waves", "2": "Bumps", "3": "Spikes"})
    return families.mask(codes == "000", "Flat")


def save(fig, output, name, **options):
    """Save the figure under its publication filename and close it."""
    dpi = 450 if name in ("06_tsne_spiking", "S1_windows") else "figure"
    fig.savefig(output / f"{name}.pdf", dpi=dpi, bbox_inches="tight", **options)
    plt.close(fig)


def legend_models(fig, bottom=.01):
    """Add a common architecture legend with unambiguous colored lines."""
    handles = [Line2D([0], [0], color=COLORS[m], lw=2, label=NAMES[m]) for m in MODELS]
    fig.legend(handles=handles, ncol=4, loc="lower center", bbox_to_anchor=(.5, bottom),
               frameon=False, handlelength=2.4)


def panel_label(ax, label):
    """Place a compact panel identifier at the upper left."""
    ax.text(-.13, 1.07, label, transform=ax.transAxes, fontweight="bold", va="bottom")


TAXEL_COLORS = ("#174E83", "#0072B2", "#599AC3",
          "#12654F", "#009E73", "#54AA91",
          "#883763", "#B75687", "#C174A0")
EXAMPLE_CONDITIONS = ((20, 0.0), (20, 1.5), (40, 1.5))


def encoding_figure(tables, output):
    """Draw each taxel on its own true voltage scale with a matching row-colored spike raster."""
    analog = pd.read_csv(tables / "example_signals.csv", dtype={"texture": str})
    spikes = pd.read_csv(tables / "example_spikes.csv", dtype={"texture": str})
    groups = []
    for speed, force in EXAMPLE_CONDITIONS:
        g = analog[(analog.speed == speed) & (analog.pseudo_force == force)]
        h = spikes[(spikes.speed == speed) & (spikes.pseudo_force == force)]
        assert not g.empty and not h.empty
        assert h.trial_length_ms.nunique() == 1 and h.first_spike_cutoff_ms.nunique() == 1
        groups.append((g, h, int(h.trial_length_ms.iloc[0]), int(h.first_spike_cutoff_ms.iloc[0])))

    with plt.rc_context({"axes.titleweight": "normal", "axes.labelsize": "medium", "font.family": "DejaVu Sans", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.linewidth": .6, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(12.7, 5.85))
        gs = fig.add_gridspec(
            13, 3, width_ratios=[v[2] for v in groups],
            height_ratios=[1, 1, 1, .20, 1, 1, 1, .20, 1, 1, 1, .48, 4.05],
            left=.060, right=.853, top=.93, bottom=.125,
            hspace=.035, wspace=.125)
        cutoff_color = "#454A52"
        ylimits = (-0.9, 2.4)
        raster_positions = np.array([1, 2, 3, 4.32, 5.32, 6.32, 7.64, 8.64, 9.64])
        voltage_rows = [0, 1, 2, 4, 5, 6, 8, 9, 10]
        first_axes = []
        for j, ((speed, force), (g, h, end, cutoff)) in enumerate(zip(EXAMPLE_CONDITIONS, groups)):
            for i, row in enumerate(voltage_rows):
                ax = fig.add_subplot(gs[row, j])
                ax.axhline(0, color="#D5DCE0", lw=.65, zorder=0)
                ax.plot(1000 * g.timestamp_s, g[f"taxel_{i+1}"], color=TAXEL_COLORS[i],
                        lw=1.27, solid_capstyle="round")
                ax.axvline(cutoff, color=cutoff_color, ls=(0, (3.0, 2.6)), lw=1.03, zorder=5)
                ax.set(xlim=(0, end), ylim=ylimits, yticks=[0, 2], xticks=[])
                ax.spines["bottom"].set_visible(False)
                ax.spines["left"].set_visible(j == 0)
                ax.spines["left"].set_color("#69757E")
                ax.tick_params(axis="y", length=2.2 if j == 0 else 0, width=.6, pad=2,
                               labelsize=10, labelleft=j == 0 and i % 2 == 0, color="#69757E")
                if j == 0:
                    first_axes.append(ax)
                if i == 0:
                    ax.set_title(f"{speed} mm/s, {force:.1f} Δmm", fontsize=14.2, pad=7)

            bx = fig.add_subplot(gs[12, j])
            for i, y in enumerate(raster_positions):
                t = h.loc[h.taxel == i+1, "timestep_ms"]
                bx.vlines(t, y-.34, y+.34, color=TAXEL_COLORS[i], lw=.68)
            for y in ((raster_positions[2] + raster_positions[3])/2,
                      (raster_positions[5] + raster_positions[6])/2):
                bx.axhline(y, color="#E1E5E8", lw=.77, zorder=0)
            bx.axvline(cutoff, color=cutoff_color, ls=(0, (3.0, 2.6)), lw=1.13)
            bx.set(xlim=(0, end), ylim=(raster_positions[-1]+.55, .45),
                   yticks=raster_positions, xticks=np.arange(0, end+1, 500))
            bx.set_yticklabels([])
            bx.tick_params(axis="y", length=0, labelsize=9, pad=5.5)
            bx.tick_params(axis="x", length=3, labelsize=11.2)
            bx.spines["left"].set_visible(False)
            bx.spines["bottom"].set_color("#69757E")
            if j == 0:
                fig.text(.018, (bx.get_position().y0 + bx.get_position().y1)/2,
                         "Spike train", rotation=90, va="center", ha="center", fontsize=13.5)

        fig.text(.018, (first_axes[-1].get_position().y0+first_axes[0].get_position().y1)/2,
                 "Voltage (V)", rotation=90, va="center", ha="center", fontsize=13.5)
        fig.text((.060 + .853)/2, .037, "Time (ms)", ha="center", va="center", fontsize=13.5)
        handles = [Line2D([0], [0], color=color, lw=1.92, label=f"Taxel {i+1}")
                   for i, color in enumerate(TAXEL_COLORS)]
        handles.append(Line2D([0], [0], color=cutoff_color, lw=1.25,
                              linestyle=(0, (3, 2.6)), label="FS cutoff"))
        fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.867, .52),
                   frameon=False, handlelength=1.7, labelspacing=.72,
                   borderaxespad=0, handletextpad=.65, fontsize=11.7)
        save(fig, output, "02_encoding_example", pad_inches=.055)


def evidence_figure(tables, output):
    """Show texture-specific FS eligibility and input durations by speed."""
    eligibility = pd.read_csv(tables / "eligibility_texture.csv", dtype={"texture": str})
    durations = pd.read_csv(tables / "duration_by_speed.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.1, 3.0), gridspec_kw={"width_ratios": [1.45, 1]})
    colors = texture_types(eligibility.texture).map(TEXTURE_COLORS)
    ax.bar(eligibility.texture, 100 * eligibility.coverage, color=colors, width=.78)
    ax.axhline(100 * eligibility.eligible.sum() / eligibility.requested.sum(), color="#555555", ls=":", lw=1.4,
               label="_nolegend_")
    ax.set(title="First-spike eligibility", xlabel="Texture", ylabel="Eligible trials (%)", ylim=(0, 105))
    ax.tick_params(axis="x", rotation=90, labelsize=8)
    for d in DURATIONS:
        g = durations[durations.input_duration == d].sort_values("speed")
        color = "#222222" if d == "full" else "#0072B2"
        bx.plot(g.speed, g["median"], color=color, linestyle=REGIMES[d], label=DNAMES[d], lw=2)
        bx.fill_between(g.speed, g.q25, g.q75, color=color, alpha=.13)
    bx.set(title="Duration by sliding speed", xlabel="Speed (mm/s)", ylabel="Input duration (ms)",
           xticks=[20,40,60,80,100], ylim=(0,None))
    bx.legend(frameon=False, handlelength=3.4)
    panel_label(ax, "(a)")
    panel_label(bx, "(b)")
    fig.tight_layout(w_pad=2.5)
    save(fig, output, "04_first_spike_evidence")


def width_figure(tables, output):
    """Compare validation-selected classifiers across single-seed parameter budgets."""
    f = pd.read_csv(tables / "widths.csv")
    fig, axes = plt.subplots(1,2,figsize=(8.7,3.5),sharey=True)
    for ax,d in zip(axes,DURATIONS):
        for m in MODELS:
            g=f[(f.model==m)&(f.input_duration==d)].sort_values("parameters")
            ax.plot(g.parameters,g.eligible_accuracy, color=COLORS[m], marker="o", lw=1.7)
        ax.set(title=DNAMES[d],xlabel="Trainable parameters",xscale="log",ylim=(70,101),
               ylabel="Accuracy (%)")
        ax.grid(axis="y",color="#e3e3e3",lw=.5)
    fig.subplots_adjust(left=.1,right=.98,bottom=.24,top=.9,wspace=.22)
    legend_models(fig,.015)
    save(fig, output, "S3_width")


def regime_handles():
    """Return separate legend entries for each architecture and duration."""
    return [Line2D([0],[0],color=COLORS[m],linestyle=REGIMES[d],lw=2,
                  label=NAMES[m] if d=="full" else "FS-"+NAMES[m])
            for m in MODELS for d in DURATIONS]


def prefix_figure(tables, output):
    """Compare mean causal prefix accuracy across all models on identical eligible trials."""
    f=pd.read_csv(tables/"prefix_curves.csv")
    f=f[f.population=="fs_eligible"]
    fig,ax=plt.subplots(figsize=(7.3,3.8))
    for m in MODELS:
        for d in DURATIONS:
            g=f[(f.model==m)&(f.input_duration==d)].groupby("deadline_ms").accuracy_with_abstention.mean()
            ax.plot(g.index,g.values,color=COLORS[m],linestyle=REGIMES[d],lw=1.9)
    ax.set(xlabel="Decision deadline (ms)",ylabel="Accuracy (%)",ylim=(0,102),
           xlim=(0,2600),xticks=[0,500,1000,1500,2000,2500],yticks=np.arange(0,101,20))
    ax.grid(axis="y",color="#e3e3e3",lw=.6)
    ax.set_axisbelow(True)
    fig.legend(handles=regime_handles(),loc="lower center",ncol=4,frameon=False,
               handlelength=3.5,bbox_to_anchor=(.5,.015),columnspacing=1.3)
    fig.subplots_adjust(left=.10,right=.98,top=.96,bottom=.30)
    save(fig, output, "S4_deadlines")


def spiking_prefix_figure(tables, output):
    """Compare the four spiking models at causal evidence deadlines."""
    f = pd.read_csv(tables / "prefix_curves.csv")
    f = f[f.population == "fs_eligible"]
    fig, ax = plt.subplots(figsize=(5.5, 3.5))
    for m in ("snn", "tsnn"):
        for d in DURATIONS:
            g = f[(f.model == m) & (f.input_duration == d)].groupby("deadline_ms").accuracy_with_abstention.mean()
            ax.plot(g.index, g.values, color=COLORS[m], linestyle=REGIMES[d],
                    lw=2.0, label=NAMES[m] if d == "full" else "FS-" + NAMES[m])
    ax.set(xlabel="Decision deadline (ms)", ylabel="Accuracy (%)", ylim=(0, 102),
           xlim=(0, 2600), xticks=[0,500,1000,1500,2000,2500], yticks=np.arange(0,101,20))
    ax.grid(axis="y", color="#e3e3e3", lw=.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, ncol=2, handlelength=3.6,
              columnspacing=1.0)
    fig.subplots_adjust(left=.14, right=.98, top=.97, bottom=.17)
    save(fig, output, "05_decision_deadline_spiking")

def perturbation_figure(tables, output):
    """Compare common-eligible accuracy changes under the three perturbation families."""
    f=pd.read_csv(tables/"perturbations.csv")
    fig,axes=plt.subplots(1,3,figsize=(10.0,3.5),sharey=True)
    for ax,(mode,title,xlabel) in zip(axes,(("pointwise","Pointwise noise","Magnitude (%)"),
                        ("gain","Gain","Magnitude (%)"),("offset","Baseline offset","Magnitude (SD)"))):
        g=f[f["mode"]==mode].copy()
        g["level"]=g.magnitude*(1 if mode=="offset" else 100)
        for m in MODELS:
            for d in DURATIONS:
                q=g[(g.model==m)&(g.input_duration==d)].groupby("level").common_accuracy_change_pp.agg(["mean","min","max"])
                ax.plot(np.r_[0,q.index],np.r_[0,q["mean"]],color=COLORS[m],linestyle=REGIMES[d],lw=1.6)
                ax.errorbar(q.index,q["mean"],yerr=np.vstack([q["mean"]-q["min"],q["max"]-q["mean"]]),
                            color=COLORS[m],linestyle="none",capsize=1.6,lw=.65)
        ax.set(title=title,xlabel=xlabel,xticks=np.r_[0,sorted(g.level.unique())],ylim=(-15,2))
        ax.axhline(0,color="#888888",lw=.7,ls=":")
    axes[0].set_ylabel("Accuracy change (pp)")
    fig.legend(handles=regime_handles(),loc="lower center",ncol=4,frameon=False,
               handlelength=3.5,bbox_to_anchor=(.5,.015))
    fig.subplots_adjust(left=.08,right=.99,top=.90,bottom=.32,wspace=.18)
    save(fig, output, "S5_perturbations")


def decoding_figure(tables, output, models=MODELS):
    """Compare raw and normalized contact-condition decoding across all model variants."""
    f=pd.read_csv(tables/"matched_probes.csv")
    fig,axes=plt.subplots(1,2,figsize=(8.5 if len(models)==2 else 10.2,3.1 if len(models)==2 else 3.6),sharey=True)
    combinations=[(m,d) for m in models for d in DURATIONS]
    x=np.arange(len(combinations))
    labels=[NAMES[m] if d=="full" else "FS-"+NAMES[m] for m,d in combinations]
    for ax,(target,title,chance) in zip(axes,(("speeds","Speed",20),("pseudo_forces","Pseudo-force",25))):
        g=f[(f.target==target)&(f.model!="duration_only")]
        for offset,rep,lab,color in ((-.19,"raw_scores","Raw output","#0072B2"),
                                     (.19,"l2_normalized","L2-normalized","#D55E00")):
            q=g[g.representation==rep].groupby(["model","input_duration"])["mean"].agg(["mean","std"])
            q=q.reindex(pd.MultiIndex.from_tuples(combinations,names=["model","input_duration"]))
            ax.bar(x+offset,q["mean"],width=.34,color=color,yerr=q["std"],capsize=2,label=lab)
        ax.axhline(chance,ls=":",color="#555555",lw=1.15,label="Nominal chance")
        ax.set(title=title,xticks=x,xticklabels=labels,ylim=(0,105))
        ax.tick_params(axis="x",labelrotation=0 if len(models)==2 else 35)
        for tick in ax.get_xticklabels():
            tick.set_ha("center" if len(models)==2 else "right")
    axes[0].set_ylabel("Balanced accuracy (%)")
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.5,.02))
    fig.subplots_adjust(left=.085,right=.99,top=.90,bottom=.23 if len(models)==2 else .32,wspace=.12)
    if models == ("snn", "tsnn"):
        name = "07_contact_condition_decoding_spiking"
    elif models == ("ann", "gru"):
        name = "S7_decoding"
    else:
        name = "06_contact_condition_decoding"
    save(fig, output, name)



def tsne_figure(tables, output, models):
    """Render saved seed-0 t-SNE coordinates, using consistent colors across class and contact conditions."""
    f=pd.read_csv(tables/"tsne_embeddings.csv",dtype={"texture_codes":str})
    f["texture_type"] = texture_types(f.texture_codes)
    cols=[(m,d) for m in models for d in DURATIONS]
    types = list(TEXTURE_COLORS)
    levels=[("texture_type","Texture type",types,list(TEXTURE_COLORS.values()),types),
            ("speeds","Speed (mm/s)",[20,40,60,80,100],list(plt.get_cmap("viridis")(np.linspace(.1,.9,5))),["20","40","60","80","100"]),
            ("pseudo_forces","Pseudo-force (Δmm)", [0,.5,1,1.5],list(plt.get_cmap("plasma")(np.linspace(.1,.9,4))),["0.0","0.5","1.0","1.5"])]
    fig,axes=plt.subplots(3,4,figsize=(10,6.0))
    for i,(key,title,values,colors,labels) in enumerate(levels):
        for j,(m,d) in enumerate(cols):
            ax=axes[i,j]; g=f[(f.model==m)&(f.input_duration==d)]

            g=g.sample(frac=1,random_state=0)
            cmap=dict(zip(values,colors))
            ax.scatter(g.x,g.y,c=g[key].map(cmap).tolist(),s=2.3,alpha=.72,linewidths=0,rasterized=True)
            ax.set_aspect("equal",adjustable="datalim")
            ax.set(xticks=[],yticks=[])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if i==0:
                ax.set_title(NAMES[m] if d=="full" else "FS-"+NAMES[m],fontsize=11)
            if j==0:
                ax.set_ylabel(title,fontsize=10)
        handles=[Line2D([0],[0],marker="o",color="none",markerfacecolor=c,markeredgecolor="none",markersize=5,label=l) for c,l in zip(colors,labels)]

        axes[i,-1].legend(handles=handles,loc="center left",bbox_to_anchor=(1.0,.5),frameon=False,
                          borderaxespad=0,handletextpad=.3,labelspacing=.45,fontsize=9)
    fig.subplots_adjust(left=.055,right=.88,top=.93,bottom=.03,wspace=.04,hspace=.12)
    name = "06_tsne_spiking" if models == ("snn", "tsnn") else "S6_tsne"
    save(fig,output,name)


def supplement(tables,output):
    """Render the diagnostic learning curves and validation-only window sensitivity."""
    f=pd.read_csv(tables/"learning_curves.csv")
    fig,axes=plt.subplots(1,2,figsize=(8.7,3.3),sharey=True)
    for ax,d in zip(axes,DURATIONS):
        for m in MODELS:
            g=f[(f.model==m)&(f.input_duration==d)&(f.seed==0)]
            ax.plot(g.epoch,g.val_accuracy,color=COLORS[m],lw=1.8)
        ax.set(title=DNAMES[d],xlabel="Epoch",ylabel="Validation accuracy (%)",ylim=(0,102))
    fig.subplots_adjust(left=.10,right=.99,top=.90,bottom=.25,wspace=.16)
    legend_models(fig,.015)
    save(fig, output, "S2_validation")
    w=pd.read_csv(tables/"windows.csv")
    a=pd.read_csv(tables/"ann_confirmation.csv")
    fig,axes=plt.subplots(2,2,figsize=(8.0,5.5),sharex=True,sharey=True)
    for i,d in enumerate(DURATIONS):
        for j,(model,table) in enumerate((("snn",w),("ann",a))):
            ax=axes[i,j]
            g=table[(table.model==model)&(table.input_duration==d)]
            z=g.pivot(index="overlap_percent",columns="window_ms",values="accuracy")
            im=ax.imshow(z.values,aspect="auto",origin="lower",vmin=90,vmax=100,cmap="viridis")
            for r in range(len(z.index)):
                for c in range(len(z.columns)):
                    v=z.iloc[r,c]
                    ax.text(c,r,f"{v:.2f}",ha="center",va="center",fontsize=7,color="black" if v>=96 else "white")
            ax.set(title=(NAMES[model] if i==0 else ""),
                   xticks=range(len(z.columns)),xticklabels=z.columns,yticks=range(len(z.index)),yticklabels=z.index)
            if i==1:
                ax.set_xlabel("Window (ms)")
            if j==0:
                ax.set_ylabel(DNAMES[d]+"\nOverlap (%)")
    fig.subplots_adjust(left=.13,right=.88,top=.92,bottom=.12,wspace=.13,hspace=.20)
    cax=fig.add_axes([.91,.19,.02,.65])
    fig.colorbar(im,cax=cax,label="Validation accuracy (%)")
    save(fig, output, "S1_windows")


def main():
    """Generate the quantitative figures used in the draft manuscript and supplement."""
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tables",type=Path,default=Path("paper/tables"))
    p.add_argument("--output",type=Path,default=Path("results/figures"))
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"axes.spines.top":False,
                         "axes.spines.right":False,"pdf.fonttype":42,"axes.labelsize":9.5,
                         "legend.fontsize":9,"lines.markersize":4,"axes.titleweight":"medium"})
    for fn in (encoding_figure,evidence_figure,width_figure,prefix_figure,spiking_prefix_figure,perturbation_figure,supplement):
        fn(args.tables,args.output)
    for models in (("snn","tsnn"),("ann","gru")):
        decoding_figure(args.tables,args.output,models)
        tsne_figure(args.tables,args.output,models)


if __name__=="__main__":
    main()
