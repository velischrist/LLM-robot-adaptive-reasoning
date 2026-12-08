"""Plot paired wall-time changes and the actual held-out intervention episodes."""
from .expanded_supervisor import ROOT, read


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    data=read(ROOT/"analysis.json")
    fig,(left,right)=plt.subplots(1,2,figsize=(11.5,4.4),gridspec_kw={"width_ratios":[1.25,1]})
    order=[("revised","Stale-target supervisor"),("rule","Fixed camera rule"),("fitted_q","Fitted Q-learning"),
           ("risk","Failure risk (0.80)"),("calibrated_risk","Failure risk (0.725)"),("continue","Monitored Continue")]
    order=[(arm,label) for arm,label in order if arm in data["summary"]]
    left.axvline(0,color="#7d868a",lw=1,ls="--")
    for j,(arm,label) in enumerate(order):
        r=data["paired_effects"][arm]["seconds"]
        x=r["mean"]
        limits=r["interval"]
        color="#167366" if arm=="revised" else "#31597d"
        if limits is not None:
            left.plot(limits,[j,j],color=color,lw=2.3)
        left.plot(x,j,"o",color=color)
    left.set(yticks=range(len(order)),yticklabels=[label for _,label in order],xlabel="Mean seconds relative to native CaP-X")
    left.invert_yaxis()
    left.set_title("Full episodes on matched layouts",loc="left",weight="bold")
    for j,row in enumerate(data["revised_interventions"]):
        left_s,right_s=row["revised_s"],row["native_s"]
        right.plot([left_s,right_s],[j,j],color="#bdc8c9",lw=2)
        for x,color,success in [(left_s,"#167366",row["revised"]),(right_s,"#354052",row["native"])]:
            right.plot(x,j,"o" if success else "X",color=color,ms=8)
    examples=data["revised_interventions"]
    right.set(yticks=range(len(examples)),yticklabels=[f"Shifted {r['seed']}" for r in examples],xlabel="Full episode seconds")
    right.set_ylim(len(examples)-.5,-.5)
    right.set_title("Three early calls on held-out programs",loc="left",weight="bold")
    handles=[Line2D([],[],marker=m,linestyle="none",color=c,label=s) for m,c,s in
             [("o","#167366","Supervisor stacked"),("o","#354052","Native stacked"),("X","#354052","Native failed")]]
    right.legend(handles=handles,loc="lower center",bbox_to_anchor=(.5,-.4),ncol=2,frameon=False,fontsize=8)
    for ax in (left,right):
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0,pad=6)
        ax.grid(axis="x",alpha=.16)
    fig.text(.02,.015,"Intervals resample 16 layouts, keeping ordinary and shifted cases together. Negative differences indicate shorter episodes.",fontsize=9)
    fig.tight_layout(rect=(0,.06,1,1))
    fig.savefig(ROOT/"held-out-tradeoff.png",dpi=180)
    plt.close(fig)


if __name__=="__main__":
    main()
