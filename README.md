# BoardSight

[![CI](https://github.com/hussenoloyede/boardsight/actions/workflows/ci.yml/badge.svg)](https://github.com/hussenoloyede/boardsight/actions/workflows/ci.yml)

Finds defects on bare circuit boards and names them: open, short, mousebite, spur, spurious copper and pin hole. OpenCV finds every place where a board differs from a good one, and a small neural network decides which differences are real defects.

![Defects found on a board design the network never trained on](docs/screenshot.png)

## Results

Measured on the 500 test pairs of the public DeepPCB dataset, which hold 3,140 labelled defects. The network never saw them in training.

| | Precision | Recall | F1 | mAP |
| --- | --- | --- | --- | --- |
| All 500 test images | 98.4% | 98.7% | 98.6% | 98.8% |
| 332 images from board designs never seen in training | 99.0% | 99.3% | 99.2% | 99.4% |

- It missed 41 defects and raised 50 false alarms. Opens and mousebites have the lowest precision, and spurs are missed most often (recall 97.5%).
- A prediction counts as right when it has the correct name and overlaps the labelled box by more than 0.33, the dataset's own rule. At a stricter 0.5 the F1 is 98.2%.
- The dataset's authors report 98.2% F1 and 98.6% mAP for their own model. I used my own scorer for the same rule because theirs needs Python 2, so treat the two as close, not as a ranking.
- It runs on an ordinary processor, with no graphics card. The full numbers, including the time per image, are in [reports/test.json](reports/test.json).

### Poor light

A fixed cut between black and white stops working in dim light: at 40% brightness, white is only 102, so a cut at 127 turns the whole board black. The reference shows where there is no copper, so the app reads the light level from those places and moves the cut to match, separately for each part of the image.

F1 on the same 500 test images, with the board darkened and the reference left alone:

| Light | Fixed cut | With light correction |
| --- | --- | --- |
| Full light | 98.6% | 98.6% |
| 60% | 98.6% | 98.6% |
| 40% | 0.1% | 98.6% |
| 20% | 0.1% | 98.6% |
| Fading to 30% at the right edge | 89.3% | 98.5% |
| Fading to 10% at the right edge | 77.6% | 98.6% |

The network is the same in both columns. The darkness is simulated by lowering the pixel values, so this shows that the light level itself is handled. A real camera in the dark also adds noise and blur, which this doesn't test.

### Why two steps

| | Defects located | Wrong places per image |
| --- | --- | --- |
| OpenCV alone | 99.4% | 42.8 |
| OpenCV and the network | 98.7%, with the right name | 0.10 |

OpenCV almost never misses, but it flags every rough edge. The network clears those up. It only has to judge small crops, so it needs about 427,000 parameters, where a general object detector has millions.

### Where this would struggle

These images are clean: black and white, already straightened, always with a matching reference. The dataset's authors also added artificial defects to the images, because real ones are rare. A real inspection camera sees colour, glare, tilt, noise and dust, so expect lower numbers there until it is trained on such images. Lining up only corrects a shift of up to 4 pixels, not a turn.

## How it works

```mermaid
flowchart LR
  A[Board image] --> L[Even out<br>the light]
  B[Good reference] --> L
  L --> C[Line up the<br>two images]
  C --> D[Compare, allowing edges<br>to move 1, 2 or 3 pixels]
  D --> E[About 40 candidate<br>places per image]
  E --> F[Crop each: board,<br>reference, difference]
  F --> G[Small CNN]
  G --> H[Name and confidence]
  G --> I[Corrected box]
```

1. Even out the light. A pixel counts as white when it is at least half as bright as the light in that part of the board.
2. Line up. The reference is tried at 81 positions, up to 4 pixels each way, and the best fit is kept.
3. Compare. Copper that is extra or lost becomes a candidate. A tolerance of 1 pixel catches thin spurs but also rough edges, and 3 pixels does the opposite, so all three are used. On the 150 validation pairs, lining up and using all three raised the share of defects located from 97.9% (one tolerance of 2, no lining up) to 99.6%.
4. Crop. Each candidate becomes a 64 x 64 crop with three layers. It includes the surroundings, because what separates a spur from a short is whether the copper reaches the next track.
5. Judge. Four convolution blocks feed two answers: which of seven classes it is (six defects, or "not a defect"), and how the box should move to fit.
6. Tidy. When several boxes land on one defect, only the most confident is kept.

Training uses 850 of the 1,000 training pairs. The other 150 choose the confidence cut-off (0.45). Crops are flipped and turned at random, since a defect is the same defect upside down.

The finished network is saved as ONNX, so the app doesn't need PyTorch installed.

## Run it

Python 3.11 to 3.14.

```
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
uvicorn boardsight.api:app
```

Open http://localhost:8000. On macOS or Linux the second line is `source .venv/bin/activate`. The trained network and six sample boards are included.

To train it yourself (about 120 MB to download, and about 30 minutes on a laptop without a graphics card):

```
pip install -e ".[train]"
python -m boardsight.download
python -m boardsight.train
python -m boardsight.evaluate
python -m boardsight.lighting --split test
```

Tests: `pytest`. They draw their own small boards, so they don't need the dataset.

## What I'd do next

- Photograph real boards and measure how far the accuracy falls, then train on those photos.
- Correct a tilted camera, not only a shifted one.
- Weigh mistakes by cost. A missed short matters more than a false alarm on a pin hole.
- Drop the need for a reference, for lines that build many different boards.

## How it was built

I built this with an AI assistant, Claude, which wrote most of the code, including the light correction. I trained the network and ran the evaluation on my own PC.

## Data and licence

Images: [DeepPCB](https://github.com/tangsanli5201/DeepPCB), from the paper "On-line PCB Defect Detector On A New PCB Defect Dataset" by Tang et al. The repository has an MIT licence, and its README asks that the data be used for research only. The code here is MIT.
