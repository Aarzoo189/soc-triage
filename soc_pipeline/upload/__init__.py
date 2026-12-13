"""Upload & Analyze: analyse uploaded alert files with the trained research components.

Inference only: the Part B embedding model, the Part C clusters (and the saved HDBSCAN
model), the Part D mapping, the Part F final model and the Part E prompting/grounding
code are reused as they are. Nothing here retrains a model or writes to the research
outputs; every upload lives in its own folder under soc_outputs/uploads/.
"""
