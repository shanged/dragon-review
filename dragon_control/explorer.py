"""Notebook feature inspection. Display selections never alter saved predictions."""

import copy
from html import escape
import json


def selection_experiment(ownership, selected, template):
    """Translate a visible-feature selection into an explicit retraining recipe."""
    selected=set(selected)
    if not selected or selected-set(ownership):
        raise ValueError("Select at least one known feature before preparing an experiment")
    groups=sorted({ownership[name] for name in selected})
    excluded=sorted(name for name,group in ownership.items() if group in groups and name not in selected)
    result=copy.deepcopy(template)
    result["feature_sets"]={"custom_selection":{"groups":groups,"exclude_columns":excluded}}
    return result


class FeatureExplorer:
    """Checkbox controls, per-spawn values, and optional cached position image."""

    def __init__(self, rows, predictions, model_features, experiment_template,
                 *, reveal_outcomes=False, position_image=None, position_provider=None):
        import ipywidgets as widgets
        if not rows or len(rows)!=len(predictions):
            raise ValueError("One prediction is required for each opportunity")
        self.rows,self.predictions=rows,predictions
        self.ownership=dict(rows[0]["feature_groups"])
        if any(r["feature_groups"]!=self.ownership or set(r["features"])!=set(self.ownership) for r in rows):
            raise ValueError("Explorer opportunities must share a feature schema")
        self.model_features=set(model_features)
        if self.model_features-set(self.ownership):
            raise ValueError("Saved model uses unavailable features")
        self.template=copy.deepcopy(experiment_template)
        self.reveal_outcomes=reveal_outcomes
        self._busy=False
        self.feature_boxes={}; self.group_boxes={}
        self.opportunity=widgets.Dropdown(
            options=[(f"Spawn {r['spawn_index']} at {r['spawn_ms']/60000:.2f} min",i) for i,r in enumerate(rows)],
            description="Dragon:",layout=widgets.Layout(width="100%"))
        panels=[]; groups=sorted(set(self.ownership.values()))
        for group in groups:
            master=widgets.Checkbox(value=True,description="Show this group",indent=False)
            self.group_boxes[group]=master
            items=[]
            for name in sorted(n for n,g in self.ownership.items() if g==group):
                box=widgets.Checkbox(value=True,description=name.replace("_"," "),indent=False,
                                     layout=widgets.Layout(width="100%"))
                self.feature_boxes[name]=box
                box.observe(self._feature_changed,names="value")
                items.append(box)
            master.observe(lambda change,g=group:self._group_changed(g,change),names="value")
            panels.append(widgets.VBox([master,*items]))
        accordion=widgets.Accordion(children=panels,selected_index=None)
        for i,group in enumerate(groups):accordion.set_title(i,group.title())
        self.summary=widgets.HTML();self.values=widgets.HTML()
        all_button=widgets.Button(description="Show all")
        none_button=widgets.Button(description="Hide all")
        model_button=widgets.Button(description="Show model inputs")
        export_button=widgets.Button(description="Prepare retraining config")
        all_button.on_click(lambda _:self.select(self.ownership))
        none_button.on_click(lambda _:self.select([]))
        model_button.on_click(lambda _:self.select(self.model_features))
        export_button.on_click(self._prepare_export)
        self.export_text=widgets.Textarea(value="",disabled=True,layout=widgets.Layout(width="100%",height="160px"))
        self.export_status=widgets.HTML()
        self.position_panel=widgets.VBox([])
        self._image=position_image
        self._position_provider=position_provider
        self._position_widgets={}
        self.widget=widgets.VBox([
            widgets.HTML("<h3>Feature explorer</h3><p>Checkboxes control what you see. Saved predictions still use the model's original inputs. To change those inputs, prepare a config and retrain.</p>"),
            self.opportunity,widgets.HBox([all_button,none_button,model_button],layout=widgets.Layout(flex_flow="row wrap")),
            accordion,self.summary,self.values,self.position_panel,export_button,self.export_status,self.export_text])
        self.opportunity.observe(lambda _:self._render(),names="value")
        self._render()

    @property
    def selected(self):
        return sorted(name for name,box in self.feature_boxes.items() if box.value)

    def select(self,names):
        names=set(names)
        if names-set(self.feature_boxes):raise ValueError("Unknown display feature")
        self._busy=True
        try:
            for name,box in self.feature_boxes.items():box.value=name in names
            self._sync_groups()
        finally:self._busy=False
        self._render()

    def _sync_groups(self):
        for group,master in self.group_boxes.items():
            members=[b.value for n,b in self.feature_boxes.items() if self.ownership[n]==group]
            master.value=all(members)
            master.description=f"Show this group ({sum(members)}/{len(members)} visible)"

    def _feature_changed(self,change):
        if self._busy:return
        self._busy=True
        try:self._sync_groups()
        finally:self._busy=False
        self._render()

    def _group_changed(self,group,change):
        if self._busy:return
        chosen=set(self.selected)
        members={n for n,g in self.ownership.items() if g==group}
        self.select(chosen|members if change["new"] else chosen-members)

    def _render(self):
        import ipywidgets as widgets
        i=self.opportunity.value
        row,prediction=self.rows[i],self.predictions[i]
        probabilities=" · ".join(f"{escape(name)} {value:.1%}" for name,value in prediction["probabilities"].items())
        actual=f" Actual: {escape(row['label'])}." if self.reveal_outcomes else " Actual outcome hidden."
        self.summary.value=f"<p>{len(self.selected)} of {len(self.ownership)} features visible. Snapshot age: {row['snapshot_age_ms']/1000:.1f}s.</p><p>Saved prediction: {escape(prediction['prediction'])} — {probabilities}.{actual}</p>"
        body="".join(f"<tr><td style='overflow-wrap:anywhere'>{escape(name.replace('_',' '))}</td><td>{escape(self.ownership[name])}</td><td>{row['features'][name]:,.3f}</td><td>{'Yes' if name in self.model_features else 'No'}</td></tr>" for name in self.selected)
        self.values.value=("<table style='width:100%;text-align:left'><thead><tr><th>Feature</th><th>Group</th><th>Value</th><th>Model uses it</th></tr></thead><tbody>"+body+"</tbody></table>") if body else "<p>No features selected. Predictions are unchanged.</p>"
        # Position images are cached per opportunity, never reused for another spawn.
        show_positions=any(self.ownership[n]=="positioning" for n in self.selected)
        if show_positions and i not in self._position_widgets:
            content=self._image if i==0 and self._image else self._position_provider(i) if self._position_provider else None
            if content:self._position_widgets[i]=widgets.Image(value=content,format="png")
        self.position_panel.children=([self._position_widgets[i]] if show_positions and i in self._position_widgets else [])
        self.export_text.value=""
        self.export_status.value=""

    def _prepare_export(self,_):
        try:
            experiment=selection_experiment(self.ownership,self.selected,self.template)
            self.export_text.value=json.dumps(experiment,indent=2)
            self.export_status.value="<p>Copy this experiment config to a new file, then train into a new run directory. This action has not retrained or changed the saved model.</p>"
        except ValueError as error:
            self.export_status.value=f"<p>{escape(str(error))}</p>"

    def display(self):
        from IPython.display import display
        display(self.widget)
