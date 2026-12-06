"""Ablations of components 0-3.

Each ablation starts from the main model and replaces how the formats are combined (component 0: format_choice.py)
or the equal reading weights (components 2-3: reading_weights.py, with the rule check, picture agreement and the
whole-reading match; render_and_compare.py, from the scene translations); every row then differs from the main model
in that alone, and is compared with it. The main model's saved inference (mental_states/) is read, never written, with
ablations_4_7.saved; the rows and their scores go to outputs/models/<model>/<task>/ablations_0_3/ (the component 4-7
ablations, kept apart, use ablations_4_7). The main model's code is reused by import only.
"""
