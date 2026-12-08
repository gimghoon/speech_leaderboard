"""R1: silence-duration rule. Always says "ended", so the policy reduces to
"respond after action_delay of silence". For the exact eot-bench VAD baseline
(0.01 s delay grid) use `python -m evaluator.score --vad-rule` instead."""
from evaluator.api import Detector


class VadSilence(Detector):
    name = "VAD silence rule (R1)"

    def predict(self, audio, t, silence_dur):
        return 1.0
