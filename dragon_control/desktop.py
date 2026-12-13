"""Native offline desktop review: `python -m dragon_control.desktop`."""

from pathlib import Path
import tkinter as tk
from tkinter import ttk,messagebox

from .review import ReviewStore,clock_time,metric_series,format_number
from .typography import configure_typography,style_figure,enable_high_dpi
from .ui_help import InfoTip


class ReviewWindow:
    def __init__(self,root,store):
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
        self.root,self.store=root,store
        self.help_items=[]
        self.model_id=store.protocol["selected_id"]
        self.current_match=store.matches[0]
        self.visible_matches=list(store.matches)
        self.current_index=store.opportunities(self.current_match)[0]["spawn_index"]
        self.reveal=tk.BooleanVar(value=True)
        from .assets import MapAssets
        self.map_assets=MapAssets(store.project)
        self.map_layers={name:tk.BooleanVar(value=default) for name,default in
                         [('Show map',True),('Minimap',True),('Champion icons',True),('Objective pits',True),('Earlier captures',False),('Destroyed towers',False)]}
        root.title("Dragon Review — League of Legends")
        self.ui_scale=root.winfo_fpixels('1i')/96
        px=lambda value:round(value*self.ui_scale)
        width=min(px(1360),root.winfo_screenwidth()-px(24))
        height=min(px(920),root.winfo_screenheight()-px(70))
        root.geometry(f'{width}x{height}')
        root.minsize(min(px(1050),width),min(px(720),height))
        style=ttk.Style(root);style.theme_use("clam")
        self.heading_font,self.body_font=configure_typography(root,store.project)
        outer=ttk.Frame(root,padding=16,style='App.TFrame');outer.pack(fill="both",expand=True)
        header=ttk.Frame(outer,style='Header.TFrame',padding=(14,10));header.pack(fill='x',pady=(0,10))
        title_line=ttk.Frame(header,style='Header.TFrame');title_line.pack(fill='x')
        ttk.Label(title_line,text="Dragon Review",style="HeaderTitle.TLabel").pack(side='left')
        app_help=self._info(title_line,'Review completed games using pre-spawn snapshots. Final-test games show the original saved evaluation predictions. Neither = no capture within two minutes. Not live tracking.')
        app_help.button.configure(style='Header.Info.TButton');app_help.button.pack(side='left',padx=8)
        scope="SYNTHETIC SOFTWARE CHECK" if store.data["synthetic"] else "Browsing development games"
        self.scope_label=ttk.Label(header,text=f"{scope}  •  {len(store.matches)} games  •  {len(store.rows)} predictions",style='HeaderMeta.TLabel')
        self.scope_label.pack(anchor="w",pady=(2,0))
        control_box=ttk.Frame(outer,style='Card.TFrame',padding=10);control_box.pack(fill='x')
        ttk.Label(control_box,text='Game selection',style='Section.TLabel').pack(anchor='w',pady=(0,6))
        controls=ttk.Frame(control_box);controls.pack(fill="x")
        ttk.Label(controls,text="Game").grid(row=0,column=0,sticky="w")
        self.match=ttk.Combobox(controls,state="readonly",values=[store.match_label(m) for m in store.matches],width=76)
        self.match.current(0);self.match.grid(row=1,column=0,sticky="ew",padx=(0,12))
        self.match.bind("<<ComboboxSelected>>",self._match_changed)
        model_heading=ttk.Frame(controls);model_heading.grid(row=0,column=1,sticky='w')
        ttk.Label(model_heading,text='Saved model').pack(side='left')
        self._info(model_heading,'Saved models only; no retraining. Recommended = best validation balanced accuracy. A majority baseline ignores input values.').button.pack(side='left',padx=4)
        self.model_ids=list(store.models)
        self.model=ttk.Combobox(controls,state="readonly",values=[self._model_name(s)+(' [Recommended]' if s['id']==store.protocol['selected_id'] else '') for s in store.models.values()],width=43)
        self.model.current(self.model_ids.index(self.model_id));self.model.grid(row=1,column=1,sticky="ew")
        self.model.bind("<<ComboboxSelected>>",self._model_changed)
        ttk.Checkbutton(controls,text="Show actual outcomes",variable=self.reveal,command=self._refresh).grid(row=1,column=2,padx=12)
        controls.columnconfigure(0,weight=1)
        from .rank_browsing import ORDER,SORTS
        filters=ttk.Frame(control_box);filters.pack(fill='x',pady=(8,0))
        ttk.Label(filters,text='Split').pack(side='left')
        self.split_filter=tk.StringVar(value='Final test' if store.final_match_ids else 'All development')
        split_options=(('Final test',) if store.final_match_ids else ())+('Validation','Training','All development')
        self.split_picker=ttk.Combobox(filters,state='readonly',textvariable=self.split_filter,values=split_options,width=17)
        self.split_picker.pack(side='left',padx=6);self.split_picker.bind('<<ComboboxSelected>>',self._filter_games)
        self._info(filters,'Training: used to fit. Validation: used to choose. Final test: evaluated once after selection; these are saved predictions.').button.pack(side='left',padx=(0,12))
        ttk.Label(filters,text='Source account tier').pack(side='left')
        self._info(filters,'Tier of the sampled account, recorded during collection. Not the lobby’s average rank.').button.pack(side='left',padx=4)
        self.rank_filter=tk.StringVar(value='All seed tiers')
        self.rank_picker=ttk.Combobox(filters,state='readonly',textvariable=self.rank_filter,
            values=('All seed tiers',)+tuple(t.title() for t in ORDER)+('Unknown',),width=20)
        self.rank_picker.pack(side='left',padx=(8,20));self.rank_picker.bind('<<ComboboxSelected>>',self._filter_games)
        ttk.Label(filters,text='Sort games').pack(side='left')
        self.game_sort=tk.StringVar(value='Newest first')
        self.sort_picker=ttk.Combobox(filters,state='readonly',textvariable=self.game_sort,values=SORTS,width=26)
        self.sort_picker.pack(side='left',padx=8);self.sort_picker.bind('<<ComboboxSelected>>',self._filter_games)
        self.game_count=ttk.Label(filters,text=f'{len(store.matches)} games');self.game_count.pack(side='left',padx=12)
        performance_box=ttk.Frame(outer,style='Card.TFrame',padding=10)
        performance_box.pack(fill='x',pady=(8,0))
        ttk.Label(performance_box,text='Overall model performance',style='Section.TLabel').pack(anchor='w',pady=(0,6))
        performance_heading=ttk.Frame(performance_box);performance_heading.pack(fill='x')
        self.performance_label=ttk.Label(performance_heading,text='',style='Section.TLabel');self.performance_label.pack(side='left',fill='x',expand=True)
        self._info(performance_heading,'Balanced accuracy weights Blue, Red and Neither equally. Ordinary accuracy is the share correct. Scores cover whole cohorts, not current filters. Recommendation uses validation.').button.pack(side='right')
        metrics_line=ttk.Frame(performance_box);metrics_line.pack(fill='x',pady=(6,0))
        self.metric_scores={}
        for column,(key,label) in enumerate((('validation','Validation · balanced accuracy'),('test','Final test · balanced accuracy'),('accuracy','Final test · ordinary accuracy'))):
            if column:ttk.Separator(metrics_line,orient='vertical').grid(row=0,column=column*2-1,sticky='ns',padx=14)
            box=ttk.Frame(metrics_line);box.grid(row=0,column=column*2,sticky='ew');metrics_line.columnconfigure(column*2,weight=1)
            ttk.Label(box,text=label,style='Muted.TLabel').pack(side='left',padx=(0,12))
            value=tk.StringVar(value='—');self.metric_scores[key]=value
            ttk.Label(box,textvariable=value,style='Metric.TLabel').pack(side='left')
        self.performance_support=ttk.Label(performance_box,text='',style='Muted.TLabel');self.performance_support.pack(anchor='w',pady=(4,0))
        main=ttk.Panedwindow(outer,orient="horizontal");main.pack(fill="both",expand=True,pady=(14,0))
        sidebar=ttk.Frame(main,width=px(260),padding=(10,8),style='Card.TFrame');main.add(sidebar,weight=0)
        input_heading=ttk.Frame(sidebar);input_heading.pack(fill='x')
        ttk.Label(input_heading,text='Model inputs',style='Section.TLabel').pack(side='left')
        self._info(input_heading,'Stored columns for this saved model. Expand groups to browse; see Input values for numbers. Differences mean Blue minus Red.').button.pack(side='left',padx=4)
        self.input_count=ttk.Label(sidebar,text='');self.input_count.pack(anchor='w',pady=(2,6))
        self.input_list=ttk.Treeview(sidebar,show='tree',selectmode='none')
        self.input_list.tag_configure('group',font=(self.heading_font,11,'bold'),foreground='#284e6e')
        self.input_list.column('#0',width=px(245),stretch=True)
        input_scroll=ttk.Scrollbar(sidebar,orient='vertical',command=self.input_list.yview)
        self.input_list.configure(yscrollcommand=input_scroll.set)
        input_scroll.pack(side='right',fill='y');self.input_list.pack(fill='both',expand=True)
        content=ttk.Frame(main,padding=(10,8),style='Card.TFrame');main.add(content,weight=1)
        opportunity_heading=ttk.Frame(content);opportunity_heading.pack(fill='x')
        ttk.Label(opportunity_heading,text='Dragon opportunities — select a row').pack(side='left')
        self._info(opportunity_heading,'Outcomes cover two minutes after spawn. Neither = no capture. Snapshot age = how far before spawn positions were recorded (up to 60 seconds).').button.pack(side='left',padx=4)
        columns=("spawn","time","prediction","actual","result","age")
        self.tree=ttk.Treeview(content,columns=columns,show="headings",height=4,selectmode="browse")
        for name,title,width in zip(columns,("Dragon","Spawn time","Prediction","Actual (2 min)","Comparison","Snapshot age"),(65,90,100,120,180,110)):
            self.tree.heading(name,text=title);self.tree.column(name,width=px(width),anchor="w")
        self.tree.pack(fill="x",pady=(4,8));self.tree.bind("<<TreeviewSelect>>",self._spawn_changed)
        self.detail=ttk.Label(content,text="",wraplength=px(950));self.detail.pack(anchor="w",pady=(0,8))
        tabs=ttk.Notebook(content);tabs.pack(fill="both",expand=True);self.tabs=tabs
        self.plot_frame=ttk.Frame(tabs);tabs.add(self.plot_frame,text="Positions & prediction")
        layers=ttk.Frame(self.plot_frame);layers.pack(fill='x',padx=5,pady=4)
        for label,var in self.map_layers.items():ttk.Checkbutton(layers,text=label,variable=var,command=self._draw).pack(side='left',padx=(0,8))
        self.map_help_text='Blue/red = team. Faded = dead. Stars = pit locations, not live monsters. Diamonds = earlier captures; crosses = destroyed towers. Positions are snapshots; alignment is approximate.'
        self.map_help=self._info(layers,self.map_help_text);self.map_help.button.pack(side='left')
        self.figure=Figure(figsize=(9,5),dpi=100,layout="constrained")
        self.plot_canvas=FigureCanvasTkAgg(self.figure,master=self.plot_frame);self.plot_canvas.get_tk_widget().pack(fill="both",expand=True)
        stats=ttk.Frame(tabs);tabs.add(stats,text="Team comparison")
        self.metric=tk.StringVar(value="Team gold")
        self.metric_picker=ttk.Combobox(stats,state="readonly",textvariable=self.metric);self.metric_picker.pack(anchor="w",padx=8,pady=8)
        self.metric_picker.bind("<<ComboboxSelected>>",lambda _:self._draw_stats())
        self.stats_figure=Figure(figsize=(8,4),dpi=100,layout="constrained")
        self.stats_canvas=FigureCanvasTkAgg(self.stats_figure,master=stats);self.stats_canvas.get_tk_widget().pack(fill="both",expand=True)
        explanations=ttk.Frame(tabs);tabs.add(explanations,text='Why this prediction?')
        explain_controls=ttk.Frame(explanations);explain_controls.pack(fill='x',padx=8,pady=6)
        ttk.Label(explain_controls,text='Explain probability of:').pack(side='left')
        self.explain_target=tk.StringVar(value='Predicted outcome')
        target_picker=ttk.Combobox(explain_controls,state='readonly',textvariable=self.explain_target,
                                  values=['Predicted outcome','blue','red','neither'],width=22)
        target_picker.pack(side='left',padx=8);target_picker.bind('<<ComboboxSelected>>',lambda _:self._draw_explanation())
        self.explanation_help=self._info(explain_controls,'Feature effects describe the saved model, not causal effects or recommended actions.');self.explanation_help.button.pack(side='left')
        self.explain_note=ttk.Label(explanations,text='',wraplength=px(950))
        self.explain_note.pack(anchor='w',padx=8,pady=(0,6))
        self.explain_figure=Figure(figsize=(9,5),dpi=100,layout='constrained')
        self.explain_canvas=FigureCanvasTkAgg(self.explain_figure,master=explanations)
        self.explain_canvas.get_tk_widget().pack(fill='both',expand=True)
        values=ttk.Frame(tabs);tabs.add(values,text="Input values")
        self.values=ttk.Treeview(values,columns=("feature","group","value"),show="headings")
        for col,title,width in (("feature","Model input",350),("group","Group",120),("value","Recorded value",150)):
            self.values.heading(col,text=title);self.values.column(col,width=px(width))
        value_scroll=ttk.Scrollbar(values,orient="vertical",command=self.values.yview)
        self.values.configure(yscrollcommand=value_scroll.set);value_scroll.pack(side="right",fill="y");self.values.pack(fill="both",expand=True)
        results_tab=ttk.Frame(tabs,padding=8);tabs.add(results_tab,text='Model results')
        result_heading=ttk.Frame(results_tab);result_heading.pack(fill='x',pady=(0,6))
        ttk.Label(result_heading,text='Saved-model comparison',style='Section.TLabel').pack(side='left')
        self._info(result_heading,'Chosen on validation; tested once. Small model gaps may be noise. Macro F1 averages the three class F1 scores.').button.pack(side='left',padx=4)
        self.result_table=ttk.Treeview(results_tab,columns=('model','validation','test','accuracy','f1'),show='headings',height=8)
        for col,label,width in [('model','Model',330),('validation','Validation balanced acc.',170),('test','Test balanced acc.',155),('accuracy','Test accuracy',125),('f1','Test macro F1',125)]:
            self.result_table.heading(col,text=label);self.result_table.column(col,width=px(width),stretch=True)
        self.result_table.pack(fill='both',expand=True)
        ttk.Label(results_tab,text='Recommended = chosen before testing. Main limitation: every first-dragon test prediction was Neither.',wraplength=px(900)).pack(anchor='w',pady=(6,0))
        self._populate_results()
        self.status=ttk.Label(outer,text=store.final_games_error or "Offline review • hover or click ⓘ for help",style='Status.TLabel')
        self.status.pack(anchor="w",pady=(8,0))
        self._filter_games()

    def _info(self,parent,text):
        tip=InfoTip(parent,text);self.help_items.append(tip);return tip

    @staticmethod
    def _model_name(spec):
        family={'logistic':'Logistic regression','forest':'Random forest','knn':'Nearest neighbors','majority':'Majority baseline'}.get(spec['family'],spec['family'].title())
        return f"{family} · {len(spec['features'])} inputs"

    def _populate_results(self):
        final=self.store.final_results.get('metrics',{})
        fmt=lambda value:f'{value:.1%}' if value is not None else '—'
        for mid,spec in self.store.models.items():
            test=final.get(mid,{})
            self.result_table.insert('','end',iid=mid,values=(self._model_name(spec)+(' [Recommended]' if mid==self.store.protocol['selected_id'] else ''),
                fmt(spec.get('validation',{}).get('balanced_accuracy')),fmt(test.get('balanced_accuracy')),
                fmt(test.get('accuracy')),f"{test['macro_f1']:.3f}" if 'macro_f1' in test else '—'))
        gold=final.get('gold_lead',{})
        self.result_table.insert('','end',values=('Gold-lead rule',fmt(self.store.protocol.get('gold_validation',{}).get('balanced_accuracy')),
            fmt(gold.get('balanced_accuracy')),fmt(gold.get('accuracy')),f"{gold['macro_f1']:.3f}" if 'macro_f1' in gold else '—'))

    def _refresh_performance(self):
        spec=self.store.models[self.model_id]
        validation=spec.get('validation',{}).get('balanced_accuracy')
        final=self.store.final_results;test=final.get('metrics',{}).get(self.model_id,{})
        badge='Recommended (validation-selected)' if self.model_id==self.store.protocol['selected_id'] else 'Comparison model'
        self.metric_scores['validation'].set(f'{validation:.1%}' if validation is not None else '—')
        self.metric_scores['test'].set(f"{test['balanced_accuracy']:.1%}" if test else '—')
        self.metric_scores['accuracy'].set(f"{test['accuracy']:.1%}" if test else '—')
        if test:
            support=f"Final test: {final['matches']} games · {final['opportunities']} opportunities · scores cover the full cohort"
        else:support='Final test: not linked to this run'
        self.performance_label.configure(text=f'{badge} — {self._model_name(spec)}')
        self.performance_support.configure(text=support)
        self.result_table.selection_set(self.model_id)

    def _refresh_inputs(self):
        self.input_list.delete(*self.input_list.get_children())
        features=self.store.models[self.model_id]['features']
        groups={}
        for name in features:groups.setdefault(self.store.ownership[name],[]).append(name)
        for group,names in sorted(groups.items()):
            parent=self.input_list.insert('','end',text=f'{group.replace("_"," ").title()} ({len(names)})',open=True,tags=('group',))
            for name in sorted(names):self.input_list.insert(parent,'end',text=name.replace('_',' '))
        self.input_count.configure(text=f'{len(features)} inputs • read only')

    def _match_changed(self,_=None):
        index=self.match.current()
        if index<0 or index>=len(self.visible_matches):return
        self.current_match=self.visible_matches[index]
        self.current_index=self.store.opportunities(self.current_match)[0]["spawn_index"]
        self._refresh()

    def _filter_games(self,_=None):
        from .rank_browsing import browse_matches
        split=self.split_filter.get()
        cohort={'Final test':'test','Validation':'validation','Training':'train'}.get(split)
        candidates=[mid for mid in self.store.matches if self.store.cohorts.get(mid)==cohort] if cohort else [mid for mid in self.store.matches if mid not in self.store.final_match_ids]
        self.visible_matches=browse_matches(candidates,self.store.starts,self.store.seed_tiers,
            tier=self.rank_filter.get(),sort=self.game_sort.get())
        self.match.configure(values=[self.store.match_label(mid) for mid in self.visible_matches])
        self.game_count.configure(text=f'{len(self.visible_matches)} / {len(candidates)} games')
        included=set(self.visible_matches)
        count=sum(mid in included for mid,index in self.store.rows)
        prefix='SYNTHETIC SOFTWARE CHECK • ' if self.store.data['synthetic'] else ''
        self.scope_label.configure(text=f'{prefix}{split} game review • {len(included)} games • {count} opportunities')
        if not self.visible_matches:
            self.current_match=None;self.current_index=None;self.match.set('');self._empty_view();return
        if self.current_match not in self.visible_matches:
            self.current_match=self.visible_matches[0]
            self.current_index=self.store.opportunities(self.current_match)[0]['spawn_index']
        self.match.current(self.visible_matches.index(self.current_match))
        self._refresh()

    def _empty_view(self):
        self.tree.delete(*self.tree.get_children());self.values.delete(*self.values.get_children())
        self.detail.configure(text='No games match these filters. Choose another split or source tier.')
        self.explain_note.configure(text='No game selected')
        for figure,canvas in ((self.figure,self.plot_canvas),(self.stats_figure,self.stats_canvas),(self.explain_figure,self.explain_canvas)):
            figure.clear();ax=figure.add_subplot();ax.text(.5,.5,'No games match this rank filter',ha='center',va='center',transform=ax.transAxes);ax.axis('off');self._draw_canvas(canvas)

    def _model_changed(self,_=None):
        self.model_id=self.model_ids[self.model.current()];self._refresh()

    def _spawn_changed(self,_=None):
        chosen=self.tree.selection()
        if chosen and int(chosen[0])!=self.current_index:
            self.current_index=int(chosen[0]);self._draw()

    def _refresh(self):
        self._refresh_inputs()
        self._refresh_performance()
        if self.current_match is None:self._empty_view();return
        try:
            self.tree.delete(*self.tree.get_children())
            self.tree.configure(height=max(2,min(4,len(self.store.opportunities(self.current_match)))))
            for audit in self.store.opportunities(self.current_match):
                index=audit["spawn_index"];row=self.store.rows.get((self.current_match,index))
                p=self.store.prediction(self.current_match,index,self.model_id)
                actual=(audit["label"] or "Not evaluated") if self.reveal.get() else "Hidden"
                comparison=("Matched" if p and p["prediction"]==audit["label"] else "Different") if p and self.reveal.get() else "—"
                if not p:comparison="Incomplete follow-up" if audit["exclusion_reason"]=="incomplete_horizon" else "Not evaluated"
                self.tree.insert("","end",iid=str(index),values=(f"#{index}",clock_time(audit["spawn_ms"]),p["prediction"].title() if p else "—",actual.title(),comparison,f"{row['snapshot_age_ms']/1000:.1f}s" if row else "—"))
            self.tree.selection_set(str(self.current_index));self._draw()
        except Exception as error:messagebox.showerror("Cannot load game",str(error),parent=self.root)

    def _draw(self):
        if self.current_match is None:self._empty_view();return
        self.values.delete(*self.values.get_children())
        row=self.store.rows.get((self.current_match,self.current_index))
        self.figure.clear()
        if not row:
            self.detail.configure(text="This opportunity has incomplete follow-up or missing inputs. No prediction is shown, even if a capture occurred before the game ended.")
            ax=self.figure.add_subplot();ax.text(.5,.5,"Not evaluated: complete 2-minute follow-up required",ha="center",va="center",transform=ax.transAxes);ax.axis("off")
        else:
            p=self.store.prediction(self.current_match,self.current_index,self.model_id)
            cohort={'train':'Training','validation':'Validation','test':'Final-test'}.get(self.store.cohorts.get(self.current_match),'Unknown split')
            self.detail.configure(text=f"Snapshot: {clock_time(row['snapshot_ms'])} • {row['snapshot_age_ms']/1000:.1f}s before spawn • {cohort} match")
            model_features=set(self.store.models[self.model_id]["features"])
            for name in sorted(model_features):
                self.values.insert("","end",values=(name.replace("_"," "),self.store.ownership[name],format_number(row['features'][name],3)))
            show_map=self.map_layers['Show map'].get()
            if show_map:
                match,timeline=self.store.raw(self.current_match)
                layout=self.figure.add_gridspec(1,3,width_ratios=(1.15,.72,1.3))
                ax=self.figure.add_subplot(layout[0])
                from .mapview import draw_map,draw_roster
                map_info=draw_map(ax,match,timeline,row,self.store.data['config']['rules'],self.map_assets,
                         minimap=self.map_layers['Minimap'].get(),icons=self.map_layers['Champion icons'].get(),
                         pits=self.map_layers['Objective pits'].get(),objectives=self.map_layers['Earlier captures'].get(),
                         towers=self.map_layers['Destroyed towers'].get())
                ax.set_title('Player positions')
                roster_ax=self.figure.add_subplot(layout[1])
                draw_roster(roster_ax,match,timeline,row,self.map_assets)
                self.map_help.set_text(self.map_help_text+'\n\nPlayers:\n'+'\n'.join('   |   '.join(pair) for pair in zip(map_info['players'][:5],map_info['players'][5:])))
            ax=self.figure.add_subplot(layout[2]) if show_map else self.figure.add_subplot(111)
            outcomes=['blue','red','neither'];vals=[p['probabilities'][label] for label in outcomes]
            ax.barh(outcomes,vals,color=["#2563eb","#dc2626","#64748b"]);ax.invert_yaxis();ax.set(xlim=(0,1),title="Probabilities (uncalibrated)",xlabel="Estimated probability")
            from matplotlib.ticker import PercentFormatter
            ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
            for i,v in enumerate(vals):ax.text(min(v+.015,.85),i,f"{v:.0%}",va="center")
        self._draw_canvas(self.plot_canvas)
        self._draw_stats()
        self._draw_explanation()

    def _draw_explanation(self):
        self.explain_figure.clear();ax=self.explain_figure.add_subplot()
        row=self.store.rows.get((self.current_match,self.current_index))
        if not row:
            self.explain_note.configure(text='No prediction exists for this excluded opportunity.')
            ax.axis('off');self._draw_canvas(self.explain_canvas);return
        p=self.store.prediction(self.current_match,self.current_index,self.model_id)
        target=p['prediction'] if self.explain_target.get()=='Predicted outcome' else self.explain_target.get()
        try:
            result=self.store.explanation(self.current_match,self.current_index,self.model_id,target)
            effects=[(name,value*100) for name,value in result['effects'].items()]
            shown=sorted(effects,key=lambda pair:abs(pair[1]),reverse=True)[:12]
            note=(f"{target.title()}: {result['probability']:.1%} • "
                  +(f"Tree contributions; root baseline {result['baseline']:.1%}" if result['additive'] else 'One-feature sensitivity (not additive)'))
            method='Tree-path contributions; correlated inputs can share credit.' if result['additive'] else 'Each input is replaced with its training median; effects do not add up.'
            self.explanation_help.set_text(method+' Green pushes toward this outcome; red pushes away. Model behavior, not causation.')
            self.explain_note.configure(text=note)
            if shown:
                names,values=zip(*shown)
                ax.barh([n.replace('_',' ') for n in names],values,color=['#15803d' if v>=0 else '#b91c1c' for v in values]);ax.invert_yaxis()
                ax.axvline(0,color='#64748b',linewidth=.8)
                ax.set(xlabel='Change in predicted probability (percentage points)',
                       title=f"Largest effects for {target} — {len(shown)} of {len(result['effects'])} model inputs")
                from matplotlib.ticker import FuncFormatter
                ax.xaxis.set_major_formatter(FuncFormatter(lambda value,position:format_number(value)))
            else:
                ax.text(.5,.5,'This baseline has no per-feature explanation.',ha='center',va='center',transform=ax.transAxes);ax.axis('off')
        except Exception as error:
            self.explain_note.configure(text=f'Explanation unavailable: {error}');ax.axis('off')
        self._draw_canvas(self.explain_canvas)

    def _draw_stats(self):
        self.stats_figure.clear();ax=self.stats_figure.add_subplot()
        row=self.store.rows.get((self.current_match,self.current_index))
        metrics=metric_series(row,set(row['features'])) if row else {}
        options=list(metrics);self.metric_picker.configure(values=options)
        if self.metric.get() not in metrics:self.metric.set(options[0] if options else "")
        if metrics:
            spec=metrics[self.metric.get()];labels,values=zip(*spec["values"])
            ax.barh(labels,values,color=["#2563eb" if n=="Blue" else "#dc2626" if n=="Red" else "#64748b" for n in labels])
            ax.set(title=self.metric.get(),xlabel=spec["unit"])
            from matplotlib.ticker import MaxNLocator,FuncFormatter,PercentFormatter
            if spec['integer']:
                import math
                ax.xaxis.set_major_locator(MaxNLocator(integer=True))
                low,high=min(0,min(values)),max(0,max(values))
                padding=max(1,math.ceil((high-low)*.2))
                ax.set_xlim(low-padding if low<0 else 0,high+padding if high>0 or low==0 else 0)
            if spec['percentage']:
                ax.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
                ax.set_xlabel('Maximum health (%) at snapshot')
            else:ax.xaxis.set_major_formatter(FuncFormatter(lambda value,position:format_number(value)))
            for i,v in enumerate(values):
                label=f'{v:.0%}' if spec['percentage'] else format_number(v)
                ax.annotate(label,(v,i),xytext=(6,0),textcoords="offset points",va="center")
            ax.margins(x=.2)
        else:
            ax.text(.5,.5,"No team comparison is available for this opportunity.",ha="center",va="center",transform=ax.transAxes);ax.axis("off")
        self._draw_canvas(self.stats_canvas)

    def _draw_canvas(self,canvas):
        style_figure(canvas.figure,self.heading_font,self.body_font)
        canvas.draw_idle()


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Review saved dragon predictions without retraining.')
    parser.add_argument('--dataset',type=Path)
    parser.add_argument('--run',type=Path)
    args=parser.parse_args()
    if (args.dataset is None)!=(args.run is None):
        parser.error('Provide both --dataset and --run, or neither to use the active model.')
    enable_high_dpi()
    root=tk.Tk()
    root.withdraw()
    try:
        store=ReviewStore(Path(__file__).resolve().parents[1],args.dataset,args.run)
        ReviewWindow(root,store)
    except Exception as error:
        messagebox.showerror("Dragon Review could not start",str(error),parent=root);root.destroy();return
    root.deiconify();root.mainloop()


if __name__=="__main__":main()
