"""The names the network predicts, in the order DeepPCB numbers them."""

# Index 0 means "a difference that isn't a defect", such as a slightly rough copper edge.
CLASSES = ["not a defect", "open", "short", "mousebite", "spur", "spurious copper", "pin hole"]

EXPLAIN = {
    "open": "A gap that breaks a copper track, so the current can't pass.",
    "short": "Extra copper joining two tracks that should be separate.",
    "mousebite": "A bite out of the edge of a track. It still conducts, but it is weaker.",
    "spur": "A small spike of copper sticking out of a track.",
    "spurious copper": "An island of copper where there should be none.",
    "pin hole": "A small hole inside a copper area.",
}
