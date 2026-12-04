"""Ablations of components 4-7 (docs/VLM-BToM_组件4-7消融计划.md).

Each ablation starts from the main model (thinking on), replaces one component and compares the two rows, which differ
in that component alone: components 4 and 5 go back to the original papers' version, component 7 goes to the VLM. The
one exception is component 6: the original papers' planner can read neither the VLM's readings nor the VLM's states,
so that ablation starts from the original papers' model on the scenes' truth and hands component 6 to the VLM. The main model's saved inference (mental_states/) is read, never written; the
rows and their scores go to outputs/models/<model>/<task>/ablations_4_7/ (the component 0-3 ablations, kept
apart, use ablations_0_3). The main model's code is reused by import only.
"""
