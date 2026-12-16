"""Does InferenceRunner's two-thread mode lose contexts? No model, no GPU."""

import sys, numpy as np, torch
from deeplabcut.pose_estimation_pytorch.runners.inference import PoseInferenceRunner
from deeplabcut.pose_estimation_pytorch.runners import inference as I

sys.setswitchinterval(1e-6)


class R(PoseInferenceRunner):
    def __init__(self, threads):
        m = torch.nn.Identity()
        super().__init__(
            model=m,
            batch_size=4,
            device="cpu",
            snapshot_path=None,
            preprocessor=lambda x, c: (torch.as_tensor(x)[None].float(), dict(c)),
            postprocessor=lambda p, c: ((p[0], c["i"]), c),
            inference_cfg={"multithreading": {"enabled": threads}},
        )

    def predict(self, x, **k):
        return [float(v) for v in x[:, 0]]


for threads in (False, True):
    for trial in range(3):
        n = 40000
        try:
            out = R(threads).inference([(np.array([i]), {"i": i}) for i in range(n)])
            wrong = sum(int(a) != b for a, b in out)
            print(
                "threads",
                threads,
                "results",
                len(out),
                "of",
                n,
                "with another image's context",
                wrong,
            )
        except Exception as e:
            print("threads", threads, type(e).__name__, str(e)[:100])
