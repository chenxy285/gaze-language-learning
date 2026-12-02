
import matplotlib.pyplot as plt

PANELS=[
{"title":"(A) Word level","rows":["Easy","Medium","Hard","Total"],
"data":{"Basic gaze":[3,2,4,0],"AOI allocation":[3,1,4,0],"Synchrony":[1,1,1,0]}},
{"title":"(B) Grouping rule","rows":["Mean","Median","Threshold 6"],
"data":{"Basic gaze":[4,3,4],"AOI allocation":[2,5,1],"Synchrony":[1,2,0]}},
{"title":"(C) Gesture buffer","rows":["0 s","0.5 s","1 s","2 s"],
"data":{"Basic gaze":[4,2,4,2],"AOI allocation":[3,4,4,4],"Synchrony":[0,2,1,1]}}
]

COLOR="#234F9C"
fig=plt.figure(figsize=(8.4,7.2))
gs=fig.add_gridspec(3,1,hspace=0.55)

for p,panel in enumerate(PANELS):
    ax=fig.add_subplot(gs[p])
    ax.set_xlim(0,16)
    ax.set_ylim(0,len(panel["rows"])+1)
    ax.invert_yaxis()
    ax.axis("off")
    ax.text(0,0.2,panel["title"],fontsize=12,fontweight="bold",ha="left")
    xcols=[4.2,8.8,13.2]
    for x,name in zip(xcols,panel["data"].keys()):
        ax.text(x,0.7,name,fontsize=9,fontweight="bold",ha="center")
    ax.plot([2.2,15.4],[0.95,0.95],color="0.35",lw=1)
    for r,row in enumerate(panel["rows"]):
        y=r+1.8
        ax.text(0.2,y,row,fontsize=10,fontweight="bold",ha="left",va="center")
        for c,key in enumerate(panel["data"].keys()):
            n=panel["data"][key][r]
            if n==0:
                ax.text(xcols[c]-0.35,y,"–",fontsize=15,ha="left",va="center")
            else:
                start=xcols[c]-0.55
                for k in range(n):
                    ax.scatter(start+k*0.42,y,s=95,marker="s",color=COLOR)
plt.savefig("summary_feature_matrix.png",dpi=400,bbox_inches="tight")
plt.savefig("summary_feature_matrix.pdf",bbox_inches="tight")
plt.show()
