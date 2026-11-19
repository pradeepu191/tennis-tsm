# Demo

Recorded-video or webcam interface showing stroke probabilities and the predicted label over time.

Core deliverable: demo on recorded clips, model in stream mode (`models.temporal_shift.set_mode(model, "stream")`).

Stretch (continuous stream): needs a no-stroke/background class, temporal smoothing or thresholding,
and event counting. Evaluate with event-level precision/recall and detection delay, not clip accuracy.

Recorded footage of real people stays local and out of git.
