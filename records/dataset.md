# The datasets

The first build is of 2026-12-15, from the lab's live projects, which may change. `data/` is not in git, so
this is how to tell whether a rebuild is the same one. `images.parquet` contains the repo's location, so its
checksum differs if the repo is elsewhere.

| File | MD5 |
| --- | --- |
| `images.parquet` | `ca8356a5f78e3608af388d325b364d7e` |
| `points.parquet` | `2bb5c476b1bd7a7ffc98414b93aeea2a` since 2026-12-16 08:43 (61 names corrected). Before that `499762b7139e92e51345beaec671fa64` (five validation frames corrected), and until 05:35 `eb03f072b780dde159b11393194967a8` |
| `sources.parquet` | `bc787ea2448fc39a82ad20c5f0c08888` |
| `conflicts.csv` | `f3fafa305745d296303e3cf3765cf6b3` |
| `report.csv` | `f6472606f2472eaf2deb1a9d69064d4b` |
| `epochs.parquet` | `63ab843f700790d74176e46eda142b60` |

```
Splits
                 images  animals
split                           
excluded           2831       24
test_new_animal    1357        6
test_new_rig       7178       12
train             17857       42
val                 741        3

Images per environment
split         excluded  test_new_animal  test_new_rig  train  val
environment                                                      
fork-maze            0              340             0   7807  120
fork-track           0                0          2588      0    0
haight-left          0              199             0    759    0
haight-right         0              419             0   2384  376
hexmaze              0                0          2450      0    0
home-box           182               75             0     50   25
linear-track       332                0             0    279    0
maze                 0                0          2140      0    0
open-field           0                0             0      0   80
saleft               0                0             0     96    0
saright              0                0             0     95    0
sleep-box          255              324             0   4902  140
unknown           1918                0             0   1158    0
w-track            144                0             0      0    0
y-maze               0                0             0    327    0

Labels per keypoint
split       excluded  test_new_animal  test_new_rig  train  val
keypoint                                                       
back               0                0          4706   2737    0
earL             186              330             0   1352  315
earR             222              142             0    961  275
forelimbL        880                3           299     20    3
forelimbR        854                1           299     17    3
greenLED         399             1333          6390  16753  716
head               0                0          4380   3080    0
hindJointL         0              528             0   2252  454
hindJointR         0              503             0   2290  464
hindlimbL        782                7             0     21   10
hindlimbR        786                1             0     13    8
hoodBase           0              413             0   1267  366
nose             810              124           696    655  119
redLED           429             1324          6093  16997  735
redLED_L           0              462             0   2026    0
redLED_R           0              475             0   2056    0
spine1           426              336             0   1218  317
spine2           471              339             0   1255  322
spine3           472                0             0      0    0
spine4           412                0             0      0    0
spine5           318                0             0      0    0
tailBase         446             1020          4686  15901  497
tailMid          438              238             0   2503  150
tailTip          354              541             0   3378  315
whiteLED        1422                0             0      0    0

Images per animal
animal
toby       2450
bs28       1600
rs35       1179
rs25       1140
charlie    1068
sc38       1011
rs24        978
peter       925
rs34        880
jacob       823
rs12        810
embry       800
rs10        800
rs21        720
j16         669
aro         640
marcus      600
mango       573
james       560
peanut      503
caius       500
emmett      499
fig         497
sc144       488
seth        450
sc104       446
june        425
sc1002      412
jaq         385
army        368
quil        352
sc1001      351
sc142       342
rs45        340
sc1000      329
rs38        320
banner      265
l14         250
sc157       234
lotus       220
sc137       210
winnie      203
sc127       190
wallie      188
aj80        185
yoshi       147
bilbo       144
olive       139
totoro      135
sc85        120
sc92        120
rs39        120
rs50        120
sc101       120
rs64        120
rs63        120
rs53        120
rs58        120
sc100       119
senor       114
odins       106
ch65        105
rs60        100
frodo        95
sc80         80
sc131        59
aj86         52
sc50         50
sc49         50
wilbur       38
chimi        38
sc65         30
sc59         30
sc64         30
sc57         30
sc66         15

Problems
problem
no shared keypoints    53
environment unknown    52
labels only in h5      46
missing image          32
point outside image    28
folder not readable    15
unreadable csv          2
no single animal        1
view not recorded       1

Points left out because labels disagree: 54
```

## Later builds

The same lab labels with our own 296 frames: 30,260 images, 18,153 of them for training.

Every run records the checksums of its tables in `records/runs/`. `data-added` had 161 of our frames
(`points.parquet` `9fa004bd1425d27c57bf9247731408e5`) and `data-205` had 205
(`9e5849bc11a332f7ba0d75050fc827e7`). To build one of them again, take `added_labels.csv` from the commit in
the run's settings.

`data-296`, which the runs `all296`, `added296_*` and `scene296` used:

| File | MD5 |
| --- | --- |
| `images.parquet` | `edfdb29e31a8082feda3c2e374035745` |
| `points.parquet` | `164b8217198dfb776364ebe052fe43cc` |
| `sources.parquet` | `bc787ea2448fc39a82ad20c5f0c08888` |
| `conflicts.csv` | `f3fafa305745d296303e3cf3765cf6b3` |

`data-next` as it was on 2026-12-17 (the name was used again, see the end): the label corrections of that day, 40 points of our own frames changed
from hidden to no label and 2 placed, and the red LED named `redLED_C`. Built from the branch
`position-v2-names`.

| File | MD5 |
| --- | --- |
| `images.parquet` | `e891f3a5ec96ce51b72e57a7b6601c72` |
| `points.parquet` | `634966683582137df58a9ca989722251` |
| `sources.parquet` | `bc787ea2448fc39a82ad20c5f0c08888` |
| `conflicts.csv` | `036104884dfae1ed2e8784b12df51fe2` |

`data-final`, for the final training: the images and splits of `data-next`, with 55 training labels moved and 31
removed after the label check of 2026-12-17. `images.parquet` differs only in the paths.

| File | MD5 |
| --- | --- |
| `images.parquet` | `5fc86af7419d7b5fb4a20768f6bbd396` |
| `points.parquet` | `809271773a5c0e41418a861789148f1b` |
| `sources.parquet` | `bc787ea2448fc39a82ad20c5f0c08888` |
| `conflicts.csv` | `036104884dfae1ed2e8784b12df51fe2` |

`data-next` of 2026-12-23, which `next` and `next_finder` (`shared-2`) used: `data-final` with 364 more pictures from
batches we labelled ourselves, and the corrections up to commit `23bfaef`. Made by `extend_dataset.py`, not by
building again ([reproduce.md](../docs/reproduce.md#the-dataset-of-shared-2)).

| File | MD5 |
| --- | --- |
| `images.parquet` | `7da6e33457c7ed07f0a524312d55c32e` |
| `points.parquet` | `8a7bc9e4f5c953ad7bd2b29907586363` |
| `sources.parquet` | `bc787ea2448fc39a82ad20c5f0c08888` |
| `conflicts.csv` | `036104884dfae1ed2e8784b12df51fe2` |
