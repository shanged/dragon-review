"""Display-only map layers. Dynamic objective markers use strictly prior events."""

from .review import clock_time


def prior_objective_events(timeline,cutoff):
    return sorted([e for f in timeline['info']['frames'] for e in f.get('events',[])
                   if e['timestamp']<cutoff and
                   (e.get('type')=='ELITE_MONSTER_KILL' or
                    (e.get('type')=='BUILDING_KILL' and e.get('buildingType')=='TOWER_BUILDING'))],key=lambda e:e['timestamp'])


def draw_map(ax,match,timeline,row,rules,assets,*,minimap=True,icons=True,pits=True,objectives=False,towers=False):
    from matplotlib.offsetbox import AnnotationBbox,OffsetImage
    from matplotlib.lines import Line2D
    background=assets.image('map11.png') if minimap else None
    if background is not None:ax.imshow(background,extent=(0,15000,0,15000),origin='upper',zorder=0)
    frame=next(f for f in timeline['info']['frames'] if f['timestamp']==row['snapshot_ms'])
    roster={p['participantId']:p for p in match['info']['participants']}
    names=[]
    for pid,player in sorted(frame['participantFrames'].items(),key=lambda item:int(item[0])):
        member=roster[int(pid)];color='#2563eb' if member['teamId']==100 else '#dc2626'
        x,y=player['position']['x'],player['position']['y']
        alpha=1 if player.get('championStats',{}).get('health',0)>0 else .4
        icon=assets.champion(member['championId']) if icons else None
        if icon is not None:
            badge=AnnotationBbox(OffsetImage(icon,zoom=.18,alpha=alpha),(x,y),frameon=True,
                                bboxprops={'edgecolor':color,'facecolor':color,'linewidth':2,'boxstyle':'square,pad=0.08'},zorder=5)
            ax.add_artist(badge)
            badge.patch.set_clip_path(ax.patch)
            for child in badge.offsetbox.get_children():child.set_clip_path(ax.patch)
        else:ax.scatter(x,y,c=color,marker='o' if member['teamId']==100 else '^',s=60,alpha=alpha,zorder=5)
        ax.annotate(pid,(x,y),xytext=(11,10),textcoords='offset points',fontsize=8,zorder=6,
                    color='white' if background is not None else 'black',bbox={'facecolor':color,'alpha':.8,'pad':1,'edgecolor':'none'})
        names.append(f"{pid}: {member.get('championName',pid)}")
    if pits:
        for x,y,label in ((rules['pit_x'],rules['pit_y'],'Dragon pit'),(5007,10471,'Baron / Herald pit')):
            # Cosmetic alignment with the minimap artwork only. Feature/label
            # geometry still uses the unmodified frozen rules coordinates.
            display_x=x+250 if label=='Dragon pit' and background is not None else x
            ax.scatter(display_x,y,c='#fbbf24',marker='*',s=130,zorder=4)
            ax.annotate(label,(display_x,y),xytext=(5,-16),textcoords='offset points',fontsize=8,
                        bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'},zorder=4)
    events=prior_objective_events(timeline,row['spawn_ms'])
    if towers:
        destroyed=[e for e in events if e.get('type')=='BUILDING_KILL' and e.get('position')]
        for e in destroyed:ax.scatter(e['position']['x'],e['position']['y'],c='#facc15',marker='x',s=90,linewidths=2,zorder=4)
    if objectives:
        latest={e.get('monsterType'):e for e in events if e.get('type')=='ELITE_MONSTER_KILL' and e.get('position')}
        for name,e in latest.items():
            label={'DRAGON':'Dragon','BARON_NASHOR':'Baron','RIFTHERALD':'Herald','HORDE':'Grubs'}.get(name,name)
            x,y=e['position']['x'],e['position']['y']
            ax.scatter(x,y,c='#d8b4fe',marker='D',s=50,zorder=4)
            ax.annotate(f"{label} taken {clock_time(e['timestamp'])}",(x,y),xytext=(8,12),textcoords='offset points',fontsize=7,
                        bbox={'facecolor':'white','alpha':.85,'edgecolor':'none'},zorder=4)
    ax.set(xlim=(0,15000),ylim=(0,15000),title='Player snapshot on Summoner\'s Rift')
    ax.set_aspect('equal')
    if background is not None:
        ax.set_xticks([]);ax.set_yticks([])
    else:ax.set(xlabel='Map x',ylabel='Map y')
    # Use the same shapes/colors as the fallback markers; portraits use these
    # team colors on their borders. Keep the key visible when icons are missing.
    handles=[Line2D([],[],color='#2563eb',marker='o',linestyle='None',label='Blue'),
             Line2D([],[],color='#dc2626',marker='^',linestyle='None',label='Red')]
    if pits:handles.append(Line2D([],[],color='#fbbf24',marker='*',markersize=10,linestyle='None',label='Pit location'))
    if objectives:handles.append(Line2D([],[],color='#d8b4fe',marker='D',linestyle='None',label='Earlier capture'))
    if towers:handles.append(Line2D([],[],color='#facc15',marker='x',linestyle='None',label='Destroyed tower'))
    ax.legend(handles=handles,loc='upper center',bbox_to_anchor=(.5,-.015),ncol=3,
              frameon=False,fontsize=8,title='IDs = players · faded = dead',
              title_fontsize=8,handlelength=1,handletextpad=.5,columnspacing=1)
    return {'background_loaded':background is not None,'prior_events':len(events),'players':names}


def draw_roster(ax,match,timeline,row,assets):
    """Unobscured player key: red team above blue, using the map's snapshot."""
    from matplotlib.offsetbox import AnnotationBbox,OffsetImage
    frame=next(f for f in timeline['info']['frames'] if f['timestamp']==row['snapshot_ms'])
    players=frame['participantFrames']
    ax.set(xlim=(0,1),ylim=(0,13),title='Team roster')
    ax.axis('off')
    order=[]
    for team,title,color,heading_y,first_y in ((200,'RED TEAM','#b33037',12.2,11.3),
                                              (100,'BLUE TEAM','#245bb0',6.1,5.2)):
        ax.text(.02,heading_y,title,color=color,fontsize=9,weight='bold',va='center')
        members=sorted((p for p in match['info']['participants'] if p['teamId']==team),key=lambda p:p['participantId'])
        for index,member in enumerate(members):
            pid=member['participantId'];order.append(pid);y=first_y-index
            player=players[str(pid)]
            alpha=1 if player.get('championStats',{}).get('health',0)>0 else .4
            icon=assets.champion(member['championId'])
            if icon is not None:
                badge=AnnotationBbox(OffsetImage(icon,zoom=.105,alpha=alpha),(.10,y),frameon=True,
                    bboxprops={'edgecolor':color,'facecolor':color,'linewidth':1,'boxstyle':'square,pad=0.05'})
                ax.add_artist(badge)
            else:ax.scatter(.10,y,c=color,marker='s',s=55,alpha=alpha)
            ax.text(.25,y,f"{pid}  {member.get('championName',pid)}",va='center',fontsize=9,
                    color='#172c40',alpha=alpha)
    ax.axhline(6.65,color='#d8e1eb',linewidth=.8,xmin=.02,xmax=.95)
    return order
