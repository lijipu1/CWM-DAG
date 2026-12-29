"""Rich v6 architectural schematics ported to Stage11; no historical output writes."""
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch,Rectangle,Polygon,Circle,Arc
NAVY='#1F3A60';BLUE='#DCEAF7';PEACH='#FCE4D6';SAGE='#E2F0D9';GOLD='#FFF2CC';LAV='#EDE7F6'

def render(builder,number):
 global C,PAYLOAD,save,records,weighted,road,style,DATA
 C=builder.C;PAYLOAD=builder.PAYLOAD;save=builder.save;records=builder.records;DATA=builder.DATA
 weighted=builder.mean;road=builder.road;style=builder.style
 getattr(__import__(__name__,fromlist=['']),f'fig{number}')()

def note(ax,s,xy=(.03,.97),size=10.5,ha='left',va='top',bold=False):
 return ax.text(*xy,s,transform=ax.transAxes,fontsize=max(10.5,size),ha=ha,va=va,color='#000000',weight='bold' if bold else 'normal',zorder=30,bbox=dict(boxstyle='round,pad=.3',fc='white',ec='#CBD5E1',lw=.75,alpha=.97))

def text(ax,x,y,s,size=11,bold=False,ha='center',va='center',**kw):return ax.text(x,y,s,fontsize=max(10.5,size),weight='bold' if bold else 'normal',color=kw.pop('color','#000000'),ha=ha,va=va,linespacing=1.28,**kw)

def box(ax,x,y,w,h,fill='white',dash=False,lw=1.2):
 p=FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0,rounding_size=.08',fc=fill,ec=NAVY,lw=lw,ls=(0,(5,3)) if dash else '-',zorder=1);ax.add_patch(p);return p

def frame(ax,x,y,w,h,head,fill='#F8FAFC',dash=True):
 p=box(ax,x,y,w,h,fill,dash);text(ax,x+.16,y+h-.16,head,12,True,ha='left',va='top');return p

def card(ax,x,y,w,h,head,body='',fill=BLUE,hs=11.5,bs=10.5):
 p=box(ax,x,y,w,h,fill)
 if body:
  text(ax,x+w/2,y+h-.15,head,hs,True,va='top');text(ax,x+w/2,y+(h-.30)/2,body,bs)
 else:text(ax,x+w/2,y+h/2,head,hs,True)
 return p

def arrow(ax,a,b,color='#AFCDE5',scale=15):
 p=FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=scale,lw=1.3,color=NAVY,zorder=2);ax.add_patch(p);return p

def canvas(w,h):
 fig=plt.figure(figsize=(w,h));ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,w),ylim=(0,h));ax.axis('off');return fig,ax

def fan(ax,x,y,w,h):
 q=np.linspace(0,1,40);mid=.20+.48*q
 ax.fill_between(x+q*w,y+(mid-.08-.14*q)*h,y+(mid+.08+.14*q)*h,fc='#BFDBFE',zorder=3)
 ax.fill_between(x+q*w,y+(mid-.04-.07*q)*h,y+(mid+.04+.07*q)*h,fc='#3B82F6',alpha=.7,zorder=4)
 ax.plot(x+q*w,y+mid*h,c=NAVY,lw=1.2,zorder=5)
 ax.plot([x,x,x+w],[y+h,y,y],c=NAVY,lw=.7,zorder=5)

def dag(ax,x,y,w,h,six=False):
 points=[(0,.75),(.32,1),(.35,.2),(1,.55)] if not six else [(0,.65),(.3,1),(.66,.92),(1,.45),(.65,0),(.2,.1)]
 es=[(0,1),(0,2),(1,3),(2,3)] if not six else [(0,1),(0,5),(1,2),(1,4),(2,3),(3,4),(4,5)]
 p=[(x+a*w,y+b*h) for a,b in points]
 for i,j in es:
  a=np.asarray(p[i]);b=np.asarray(p[j]);d=(b-a)/np.linalg.norm(b-a);arrow(ax,a+d*.13,b-d*.13,scale=10)
 for i,(xx,yy) in enumerate(p):ax.add_patch(Circle((xx,yy),.13,fc=[BLUE,PEACH,SAGE,GOLD,LAV,BLUE][i],ec=NAVY,lw=.9,zorder=5));text(ax,xx,yy,['N','S','E','W','N','S'][i],10,zorder=6)
 if not six:ax.plot([p[0][0],p[3][0]],[p[0][1]-.2,p[3][1]-.2],c='#0F766E',lw=1,ls='--',zorder=4)

def shield(ax,x,y,s=.65):
 ax.add_patch(Polygon([(x-s/2,y+s*.5),(x+s/2,y+s*.5),(x+s*.4,y-s*.1),(x,y-s*.5),(x-s*.4,y-s*.1)],fc=SAGE,ec=NAVY,lw=1.1,zorder=3));ax.plot([x-.16*s,x-.02*s,x+.24*s],[y,y-.15*s,y+.22*s],c=NAVY,lw=1.2,zorder=4)

def branches(ax,x,y,w,h):
 for i in range(3):
  yy=y+(i+.5)*h/3;ax.plot([x,x+w*.22,x+w*.70,x+w],[y+h/2,yy,yy, y+h/2],c=['#2563EB','#0F766E','#D97706'][i],lw=1.3,zorder=3)
 text(ax,x+w*.46,y+h+.13,r'$\xi_{1:K}$',11)

def module(ax,x,y,w,h,n,head,fill):
 box(ax,x,y,w,h,fill);ax.add_patch(Circle((x+.29,y+h-.32),.17,fc=fill,ec=NAVY,zorder=5));t=text(ax,x+.29,y+h-.32,str(n),11,True,color='#000000',zorder=6);t._module_badge=True;text(ax,x+.58,y+h-.32,head,11.5,True,ha='left')

def fig1():
 W,H=13.6,13.8;fig,ax=canvas(W,H)
 frame(ax,.22,10.25,13.16,3.30,'(a) Mixed-Traffic Conflict Coupling and Differentiated Right-of-Way Reconstruction')
 box(ax,.43,10.48,3.40,2.56,BLUE);text(ax,2.13,12.79,'Chongqing Junction 82',12,True)
 mini=fig.add_axes([.60/W,11.02/H,1.95/W,1.60/H]);center=road(mini,True);# Junction geometry is architectural; quantitative replay appears in Fig. 8.
 for r in [7,12,17]:mini.add_patch(Arc((18,15),r,r,theta1=0,theta2=105,ec='#60A5FA',lw=.9,alpha=.6,zorder=12))
 text(ax,3.10,11.83,'4 approaches\n16 incoming lanes',10.5);text(ax,2.12,10.72,'Mixed HDV + ICV traffic',11)
 text(ax,6.40,12.81,'Rule Reconstruction by Conflict Pair',12,True)
 box(ax,4.25,10.48,4.56,2.05,'white');card(ax,4.88,11.56,3.72,.75,'ICV–HDV Conflict','Zero-Intrusion Statutory Priority\n(0 HDV commands)',PEACH,11,10.5)
 shield(ax,4.57,11.94,.40);card(ax,4.88,10.67,3.72,.70,'ICV–ICV Conflict','Minimum-Interference Dynamic ROW',SAGE,11,10.5)
 arrow(ax,(3.91,11.67),(4.22,11.67));ax.plot([4.46,4.46],[11.03,11.60],c=NAVY,lw=1);arrow(ax,(4.46,11.03),(4.82,11.03),scale=9)
 box(ax,9.13,10.48,4.02,2.56,LAV);text(ax,11.14,12.79,'Seamless Multi-Regime Transition',11.5,True)
 for yy,s in [(12.10,'Zone I: Q ≤ 2000, All-p Advantage'),(11.48,'Zone II: Low-p Signal Retention'),(10.86,'Zone III: Peak p ≥ p*(Q) Crossover')]:card(ax,9.36,yy-.22,3.56,.44,s,fill='white',hs=10.5)
 for yy in [11.83,11.21]:arrow(ax,(11.14,yy),(11.14,yy-.12),scale=10)
 arrow(ax,(8.84,11.67),(9.08,11.67));arrow(ax,(6.8,10.18),(6.8,9.91),scale=22)
 frame(ax,.22,3.50,13.16,6.35,'(b) Hierarchical H-CPDAG Core Architecture',dash=False)
 frame(ax,.43,3.73,5.55,5.52,'(1) Predictive modeling and offline synthesis',fill='#F8FAFC')
 frame(ax,6.19,3.73,6.96,5.52,'(2) Conflict scheduling and guarded execution',fill='#F8FAFC')
 module(ax,.66,6.69,5.09,1.95,1,'Dual Conformal World Models',BLUE);fan(ax,.88,7.07,1.1,.86)
 text(ax,3.89,7.70,r'$[l_h^{\mathrm{pred}}-q_\alpha,\;u_h^{\mathrm{pred}}+q_\alpha]$',12);text(ax,3.89,7.19,r'Native reference $d_i$ from causal state',11)
 arrow(ax,(3.20,6.63),(3.20,6.30),scale=16)
 module(ax,.66,3.98,5.09,2.27,2,'Causal-Trace LLM Synthesizer (CT-Eureka)',PEACH)
 for xx,ww,head in [( .84,1.30,'Divergence\nTensor\nFork / Queue\n/ Cliff'),(2.46,1.40,'LLM Symbolic\nMutation +\nAST Verifier'),(4.18,1.37,'Frozen Operator\n'+r'$f_{\mathrm{LLM}}(z_{ij})$'+'\n0 online LLM calls')]:card(ax,xx,4.43,ww,1.14,head,fill='white',hs=10.5)
 arrow(ax,(2.17,5.0),(2.43,5.0));arrow(ax,(3.89,5.0),(4.15,5.0))
 module(ax,6.43,7.11,6.48,1.53,3,'Multi-Scale Core-Subgraph CP-DAG',GOLD);dag(ax,6.78,7.49,1.03,.48)
 text(ax,10.38,7.79,r'$r^*=\mathrm{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right),\quad y^*=D-r^*$',12);text(ax,10.38,7.34,r'Conflict arcs and zero-shift $E_{\mathrm{keep}}$ lock',10.5)
 arrow(ax,(9.67,7.05),(9.67,6.84))
 module(ax,6.43,5.59,6.48,1.20,4,'Two-Regime Non-Regression Execution (NRCE)',LAV)
 card(ax,6.65,5.78,2.57,.42,r'Upstream > 26 m: overdue boost $\tilde w_i$',fill=BLUE,hs=10)
 text(ax,9.55,5.98,'26 m\ngate',10);card(ax,9.96,5.75,2.71,.48,'Proximal ≤ 26 m: hold release\n+ swept guard',fill=SAGE,hs=10)
 arrow(ax,(9.67,5.53),(9.67,5.32))
 module(ax,6.43,3.98,6.48,1.29,5,'Online Parallel Exact-CRN Latent Tie-Breaker',BLUE);branches(ax,6.72,4.18,1.50,.37)
 text(ax,9.46,4.43,r'$\Delta V^{\mathrm{est}}(a,a_0)$',12);shield(ax,10.60,4.40,.46);text(ax,11.77,4.42,r'$\mathcal{O}_i\cap\mathcal{O}_j=\{\}$',12)
 arrow(ax,(6.8,3.43),(6.8,3.16),scale=22)
 frame(ax,.22,.23,13.16,2.87,'(c) Closed-Loop Spatiotemporal Interweaving and Benchmark Outcomes')
 box(ax,.43,.46,4.12,2.07,'#F8FAFC');text(ax,2.49,2.27,'Statutory / Virtual-Red Queueing',11,True)
 ax.add_patch(Rectangle((.72,1.65),3.50,.35,fc='#E5E7EB',ec='none'));ax.plot([2.7,2.7],[1.62,2.03],c='black',lw=2)
 for x in [1.,1.51,2.02]:ax.add_patch(Rectangle((x,1.76),.35,.15,fc='#DC2626',ec=NAVY,lw=.5))
 text(ax,2.49,1.36,'H-CPDAG Staggered Pass-By',11,True)
 for k in range(4):
  ax.add_patch(Rectangle((.86+k*.78,.77),.34,.15,fc='#2563EB',ec=NAVY,lw=.5));ax.add_patch(Rectangle((1.33+k*.78,.57),.14,.32,fc='#0F766E',ec=NAVY,lw=.5))
 text(ax,4.10,.78,r'$h_c$',11)
 rs=records('Ours');native=records('NonCoop-Rule')
 wait=100*(1-weighted(rs,'waiting_time')/weighted(native,'waiting_time'))
 tl=100*(1-weighted(rs,'time_loss')/weighted(native,'time_loss'))
 collisions=sum(r['icv_collisions'] for r in rs)
 total_collisions=sum(r.get('collisions',r.get('total_collisions')) for r in rs)
 calibration_collisions=sum(r['episode_outcomes']['Ours']['icv_collisions'] for r in DATA['conformal_audit']['scenarios'])
 card(ax,4.81,.46,4.04,2.07,'Waiting-Dominance Evaluation',f"{len(rs)} scenarios, 800–2800 veh/h\n{wait:.1f}% lower mean ICV wait\n{tl:.1f}% lower mean ICV time loss\nrelative to NonCoop-Rule",SAGE,11,11)
 card(ax,9.10,.46,4.05,2.07,'Physical Safety and Scope',f"{collisions} ICV collisions in 54 evaluation cases\n{total_collisions-collisions} HDV–HDV collisions\n0 HDV control commands\nStrict joint domain: 50 scenarios\nDisjoint audit: {calibration_collisions} ICV collision",PEACH,11,11)
 PAYLOAD['fig1']={'scenarios':len(rs),'wait_reduction_pct':wait,'time_loss_reduction_pct':tl,'icv_collisions':collisions,'total_collisions':total_collisions,'disjoint_calibration_icv_collisions':calibration_collisions};save(fig,1)


def fig2():
 fig,ax=canvas(13.4,5.8)
 frame(ax,.20,.22,3.02,5.36,'Multi-Approach State &\nSwept-Conflict Encoding')
 for i in range(3):box(ax,.52+i*.10,4.10+i*.09,2.10,.40,BLUE)
 text(ax,1.77,4.48,r'$[s_i,\;v_i,\;a_i,\;\ell_i]$',12)
 arrow(ax,(1.72,4.02),(1.72,3.80))
 for y,lab,fill in [(3.35,'Lane and movement',BLUE),(2.73,'Causal feature map',GOLD),(2.11,'Feature scaling',SAGE)]:
  card(ax,.61,y,2.20,.43,lab,fill=fill,hs=11)
  if y>2.11:arrow(ax,(1.71,y-.04),(1.71,y-.16),scale=10)
 ax.add_patch(Rectangle((.65,.90),2.1,.42,fc=BLUE,ec=NAVY,lw=.7));ax.add_patch(Polygon([(1.26,.56),(1.68,.56),(2.12,1.63),(1.70,1.63)],fc=SAGE,ec=NAVY,lw=.7));ax.add_patch(Polygon([(1.40,.90),(1.83,.90),(2.00,1.32),(1.57,1.32)],fc=PEACH,ec=NAVY,lw=.8));text(ax,1.71,.45,r'Swept polygon $[s_{ic}^{-},s_{ic}^{+}]$',10.5)
 ax.plot([3.30,3.49,3.49],[2.90,2.90,4.33],c=NAVY,lw=1.2);ax.plot([3.49,3.49],[2.9,1.67],c=NAVY,lw=1.2);arrow(ax,(3.49,4.33),(3.72,4.33));arrow(ax,(3.49,1.67),(3.72,1.67))
 frame(ax,3.77,3.04,9.42,2.54,'Branch A: Conformal HDV Swept-Occupancy Predictor')
 card(ax,3.98,4.11,1.68,.81,'Frozen timing\nMLP predictor',fill=BLUE,hs=11);arrow(ax,(5.69,4.51),(5.94,4.51))
 card(ax,5.99,4.11,1.49,.81,'Raw Interval',r'$[l_h^{\mathrm{pred}},u_h^{\mathrm{pred}}]$',PEACH,11,12);arrow(ax,(7.51,4.51),(7.76,4.51));text(ax,7.96,4.51,r'$+$',24);text(ax,7.96,3.95,r'Calibration $q_\alpha$',10.5)
 arrow(ax,(8.18,4.51),(8.43,4.51));card(ax,8.48,4.08,4.48,.87,'Calibrated Tube',r'$\mathcal{T}^{\mathrm{cal}}_h=[l_h^{\mathrm{pred}}-q_\alpha,u_h^{\mathrm{pred}}+q_\alpha]$',BLUE,11,12)
 fan(ax,4.15,3.29,2.40,.60);text(ax,6.91,3.49,r'Horizon',10.5);text(ax,10.42,3.50,'Nominal coverage target; independently audited',11)
 frame(ax,3.77,.22,9.42,2.53,'Branch B: Boundary-Anchored Counterfactual Reference Predictor')
 ax.add_patch(Rectangle((4.03,1.44),2.06,.39,fc='#CBD5E1',ec=NAVY,lw=.7));ax.plot([5.10,5.10],[1.25,2.02],c=NAVY,lw=1.1,ls='--');ax.add_patch(Rectangle((4.55,1.54),.42,.17,fc=C['Ours'],ec=NAVY,lw=.6));text(ax,5.05,1.04,r'$s_i=s_{\mathrm{bound}}$',11);text(ax,5.05,.61,'Entry Latch',11,True);ax.add_patch(Arc((4.28,1.05),.22,.24,theta1=0,theta2=180,ec=NAVY,lw=1.2));ax.add_patch(Rectangle((4.15,.88),.26,.20,fc=GOLD,ec=NAVY,lw=1.0))
 arrow(ax,(6.13,1.65),(6.39,1.65));card(ax,6.44,1.20,2.10,.90,'Causal Context\nEncoder','Observed state only',SAGE,11,10.5)
 arrow(ax,(8.58,1.65),(8.84,1.65));card(ax,8.89,1.20,1.83,.90,'Frozen\nCounterfactual',r'Deadline $d_i$',BLUE,11,11)
 arrow(ax,(10.76,1.65),(11.02,1.65));card(ax,11.07,1.20,1.88,.90,'Non-Regression\nGate',r'$t_i\leq d_i+\epsilon_i$',GOLD,11,11)
 text(ax,9.69,.64,'Causal reference; empirical transfer audited separately',10.5);save(fig,2)

def fig3():
 W,H=13.6,5.9;fig,ax=canvas(W,H)
 frame(ax,.20,.22,3.28,5.46,'Connected Core-Subgraph\nExtraction',fill='#F2F8EE')
 dag(ax,.76,3.58,2.09,1.03,True);arrow(ax,(1.84,3.39),(1.84,3.03),scale=18);dag(ax,.82,1.97,1.95,.75)
 text(ax,1.84,1.52,r'$\pi\;\rightarrow\;\leq 4C$ acyclic branches',11)
 card(ax,.45,.55,2.78,.59,'Zero-Shift Pre-Commitment '+r'$E_{\mathrm{keep}}$',fill=SAGE,hs=10.5)
 arrow(ax,(3.53,2.9),(3.77,2.9))
 frame(ax,3.82,.22,5.26,5.46,'Bilateral Minimum-Interference\nTiming Allocator',fill='#FFF5D6',dash=False)
 card(ax,4.08,4.11,4.73,.60,r'$\min_{r+y=D}\;w_r r^2+w_y y^2$',fill='white',hs=14)
 card(ax,4.08,3.27,4.73,.62,r'$r^*=\mathrm{clip}_{[a,b]}\!\left(\frac{w_yD}{w_r+w_y}\right),\quad y^*=D-r^*$',fill='white',hs=13)
 # Conceptual space-time schematic uses no experimental coordinates.
 mini=fig.add_axes([4.57/W,.89/H,3.95/W,1.86/H]);mini.set(xlim=(0,10),ylim=(0,10));mini.axhspan(4,6,fc='#FCE7F3');mini.plot([0,10],[0,10],c='#94A3B8',ls='--',lw=1.1);mini.plot([0,10],[10,0],c='#94A3B8',ls='--',lw=1.1);mini.plot([0,7],[1,10],c='#0F766E',lw=2);mini.plot([4,10],[0,8],c='#2563EB',lw=2);mini.set_xticks([]);mini.set_yticks([]);mini.set_xlabel('Time',fontsize=10.5);mini.set_ylabel('Conflict-zone progress',fontsize=10.5);style(mini)
 note(mini,r'Lead: $-r^*$',(.03,.95),size=10);note(mini,r'Follower: $+y^*$',(.97,.05),ha='right',va='bottom',size=10);mini.annotate('',xy=(6.9,5),xytext=(3.1,5),arrowprops=dict(arrowstyle='<->',lw=.8));mini.text(5.0,5.75,r'$h_c$',ha='center',size=11)
 arrow(ax,(9.13,2.9),(9.37,2.9))
 frame(ax,9.42,.22,3.98,5.46,'Two-Regime Non-Regression\nEnvelope (NRCE)',fill='#F5F2FA')
 ax.add_patch(Rectangle((9.74,4.40),3.30,.25,fc='#CBD5E1',ec=NAVY,lw=.7));ax.plot([12.72,12.72],[4.32,4.74],c='black',lw=2);ax.add_patch(Rectangle((10.30,4.44),.42,.16,fc=C['Ours'],ec=NAVY,lw=.5));arrow(ax,(10.84,4.52),(11.84,4.52),scale=12)
 card(ax,9.68,3.03,3.46,1.00,'Regime 1: Upstream (> 26 m)','Overdue NCF priority promotion\n'+r'$\tilde w_i=w_i(1+\gamma_{\mathrm{ncf}}\delta_i^{\mathrm{lat}})$',BLUE,11,11)
 ax.plot([9.72,13.11],[2.72,2.72],c=NAVY,ls='--',lw=.9);text(ax,11.42,2.48,'26 m Proximal Threshold',10.5)
 card(ax,9.68,1.13,3.46,1.10,'Regime 2: Proximal (≤ 26 m)','Uncertified hold release\nStaging-pocket decoupling\nPredictive swept-conflict guard',SAGE,11,10.5)
 arrow(ax,(11.41,1.08),(11.41,.86));text(ax,11.41,.59,r'Feasible Target Speeds $u_t^{\mathrm{ICV}}$',11,True);save(fig,3)

def fig4():
 fig,ax=canvas(13.6,5.8)
 text(ax,6.8,5.58,'Offline Synthesis  |  Online Execution (no LLM calls)',12,True)
 ax.plot([6.80,6.80],[.22,5.33],c='#94A3B8',ls='--',lw=.9)
 frame(ax,.20,.22,6.33,5.06,'Offline CT-Eureka Causal-Trace Symbolic Discovery')
 card(ax,.43,3.24,2.60,1.30,'(1) Paired Rollouts','Controlled vs. NonCoop-Rule',BLUE,11,10.5)
 ax.plot([.70,1.45,2.55],[3.48,3.58,3.68],c='#2563EB',lw=1.2,zorder=3);ax.plot([.70,1.45,2.55],[3.48,3.48,3.32],c=C['Ours'],lw=1.2,zorder=3)
 arrow(ax,(3.07,3.88),(3.42,3.88));card(ax,3.47,3.24,2.82,1.30,'(2) Causal Divergence Tensor','Fork / Queue / Gap-Cliff',PEACH,11,10.5)
 for xx,h in [(3.9,.22),(4.4,.37),(4.9,.18),(5.4,.31)]:ax.add_patch(Rectangle((xx,3.34),.25,h*.48,fc=NAVY,ec='none',zorder=3))
 arrow(ax,(4.88,3.18),(4.88,2.92));card(ax,3.47,1.91,2.82,.95,'(3) LLM Symbolic Generator','Bounded operator mutation',LAV,11,10.5)
 arrow(ax,(3.42,2.51),(3.07,2.51));card(ax,.43,1.91,2.60,.95,'(4) AST Whitelist &\nBounded-Domain Verifier',fill=SAGE,hs=11)
 arrow(ax,(3.07,2.15),(3.42,2.15),scale=11)
 ax.plot([.34,.34,1.74],[2.4,4.74,4.74],c=NAVY,lw=.9);arrow(ax,(1.74,4.74),(1.74,4.58),scale=11)
 arrow(ax,(1.73,1.85),(1.73,1.49));card(ax,.43,.54,5.86,.88,'Frozen Symbolic Operator',r'$f_{\mathrm{LLM}}(z_{ij})\;\rightarrow\;(w_r,w_y,\delta_{\mathrm{rec}})$',GOLD,12,13)
 frame(ax,7.07,.22,6.33,5.06,'Online Parallel Exact-CRN Latent Tie-Breaker')
 card(ax,7.31,3.94,2.66,.62,'Closed-Loop RSSM Posterior\n'+r'$(h_t,z_t)$',fill=BLUE,hs=11);card(ax,10.25,3.94,2.91,.62,'NRCE-Filtered Candidate Set\n'+r'$\{a_0,a_1,\ldots,a_M\}$',fill=SAGE,hs=11)
 arrow(ax,(8.65,3.89),(8.65,3.65));arrow(ax,(11.71,3.89),(11.71,3.65))
 box(ax,7.31,2.29,5.85,1.30,PEACH);text(ax,10.23,3.36,r'Identical shared noise keys $\xi_1,\ldots,\xi_K$ (parallel rollouts)',11,True)
 for i in range(3):
  y=2.52+i*.23;ax.plot([7.67,9.43],[y,y],c='#2563EB',lw=1.2,zorder=3);ax.plot([10.71,12.72],[y,y],c='#0F766E',lw=1.2,zorder=3);text(ax,10.08,y,r'$\xi_'+str(i+1)+'$',10.5)
 text(ax,7.51,2.91,r'$a$',11);text(ax,12.98,2.91,r'$a_0$',11)
 arrow(ax,(10.22,2.24),(10.22,2.04));box(ax,7.31,1.18,5.85,.80,BLUE)
 text(ax,10.23,1.78,'Exact-CRN Paired Value Difference',11,True)
 text(ax,10.23,1.43,r'$\Delta V^{\mathrm{est}}(a,a_0)=\frac{1}{K}\sum_k[V(a;\xi_k)-V(a_0;\xi_k)],\quad\Delta V^{\mathrm{est}}(a_0,a_0)=0$',11)
 arrow(ax,(10.23,1.13),(10.23,.94));box(ax,7.31,.42,5.85,.49,GOLD)
 text(ax,10.23,.665,r'$+$ Bounded Cost Fusion: $C_{\mathrm{total}}(a)=C_{\mathrm{phys}}(a)+\beta\,\mathrm{clip}(-\Delta V^{\mathrm{est}}/0.02,-3,3)$',10.5);save(fig,4)
