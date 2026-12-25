"""Which rats and videos of the three whole-room rigs are for training body labels."""

HELD_OUT_RATS = {
    "fork-track": ["caius", "james", "peter"],  # training: aro, embry, marcus, quil
    "maze": ["charlie", "emmett"],  # training: jacob, seth
    # the sleep-box frames of the same rats, labelled as the two rigs are
    "sleep-box": ["caius", "james", "peter", "charlie"],  # training: aro, embry, marcus
}
BACK_SCHEME_RATS = [
    *("aro", "embry", "marcus", "quil", "caius", "james", "peter"),
    *("jacob", "seth", "charlie", "emmett", "toby"),
]
# the hex maze has one rat, toby, so whole days are held out instead
HELD_OUT_DAYS = {"hexmaze": ["20250312", "20250315", "20250318"]}
POINTS = ["greenLED", "redLED_C", "tailBase", "tailTip", "hindJointL", "hindJointR"]


def held_out(images):
    """True for the frames kept for scoring, one per row of ``images``."""
    by_rat = [
        (images.environment == rig) & images.animal.isin(rats)
        for rig, rats in HELD_OUT_RATS.items()
    ]
    by_day = [
        (images.environment == rig) & images.video.str[:8].isin(days)
        for rig, days in HELD_OUT_DAYS.items()
    ]
    out = by_rat[0]
    for more in [*by_rat[1:], *by_day]:
        out = out | more
    return out
