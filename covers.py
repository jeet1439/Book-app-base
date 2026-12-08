"""Locate individual books and reconstruct the printed headline on each one."""
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image


class BookDetector:
    # Load the book detector once and set how many CPU threads it can use for each photo.
    def __init__(self, threads):
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        model = Path(__file__).parent / "models" / "book_regions.int8.onnx"
        self.session = ort.InferenceSession(str(model), options, providers=["CPUExecutionProvider"])

    # Shrink the photo to the model's input size, then map its book rectangles back to the
    # photo. Filter weak, duplicate and oversized combined detections.
    def detect(self, image):
        small = image.resize((384, 384), Image.Resampling.BILINEAR)
        values = np.asarray(small, dtype=np.float32) / 255.0
        values -= (0.485, 0.456, 0.406)
        values /= (0.229, 0.224, 0.225)
        boxes, logits = self.session.run(["dets", "labels"], {"input": values.transpose(2, 0, 1)[None]})
        scores = 1 / (1 + np.exp(-logits[0].max(axis=1)))
        regions = []
        for index in np.argsort(-scores):
            if scores[index] < 0.23:
                break
            x, y, w, h = boxes[0, index]
            edges = np.clip([x-w/2, y-h/2, x+w/2, y+h/2], 0, 1)
            box = tuple(edges * (image.width, image.height, image.width, image.height))
            if box[2] - box[0] < 10 or box[3] - box[1] < 10:
                continue
            if any(iou(box, other) > 0.55 for other in regions):
                continue
            regions.append(box)
        # A long isolated box above a row of upright books is often a shelf sign.
        portraits = [r for r in regions if r[3] - r[1] > r[2] - r[0]]
        if len(portraits) >= 3:
            shelf_top = min(r[1] for r in portraits)
            regions = [r for r in regions if r[2]-r[0] < 2.7*(r[3]-r[1]) or (r[1]+r[3])/2 >= shelf_top]
        return [region for region in regions if not composite(region, regions)]

    # Look more closely at tiles containing text the first pass missed. Add a new book
    # rectangle when it covers several of those lines.
    def recover(self, image, regions, unmatched):
        """Look closer where several text lines fell outside every detected book."""
        w, h = image.size
        for x in (0, int(0.40*w)):
            for y in (0, int(0.40*h)):
                tile = (x, y, min(w, x+math.ceil(0.60*w)), min(h, y+math.ceil(0.60*h)))
                local = [line for line in unmatched if intersection(tile, line.box) > 0.85*area(line.box)]
                if len(local) < 2:
                    continue
                for l,t,r,b in self.detect(image.crop(tile)):
                    box = (x+l, y+t, x+r, y+b)
                    if any(intersection(box, other) > 0.30*min(area(box), area(other)) for other in regions):
                        continue
                    if sum(intersection(box, line.box) > 0.62*area(line.box) for line in local) >= 2:
                        regions.append(box)


# Measure the area shared by two rectangles. Rectangles that only touch have zero shared area.
def intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


# Multiply the rectangle's width by its height to get its area in square pixels.
def area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


# Divide the shared area by the total area covered by either rectangle. A value of one means
# both rectangles coincide.
def iou(a, b):
    overlap = intersection(a, b)
    return overlap / max(1, area(a) + area(b) - overlap)


# Check whether two smaller book detections together explain most of this rectangle. This
# helps discard a box drawn around a pair of books.
def composite(region, regions):
    # A second prediction can enclose two overlapping books on a table.
    children = [b for b in regions if area(b) < 0.74*area(region)
                and intersection(region, b) > 0.82*area(b)]
    return any(iou(a,b) < 0.22 and intersection(region,a) + intersection(region,b)
               - intersection(a,b) > 0.69*area(region)
               for i,a in enumerate(children) for b in children[i+1:])


@dataclass
class Line:
    text: str
    score: float
    box: tuple
    vertical: bool
    reversed: bool
    angle: float
    width: float
    height: float

    # Return the start and end along the line of text, followed by the edges across it. This
    # gives sideways and upright text the same coordinate convention.
    @property
    def axes(self):
        x, y, right, bottom = self.box
        return (y, bottom, x, right) if self.vertical else (x, right, y, bottom)

    # Measure how much space the text box takes up across its reading direction.
    @property
    def thickness(self):
        return self.axes[3] - self.axes[2]

    # Find the midpoint between the left and right edges and between the top and bottom edges.
    @property
    def center(self):
        l, t, r, b = self.box
        return ((l+r)/2, (t+b)/2)


# Give each text line to the book that contains it best, using distance from the center to
# resolve overlaps. Keep unassigned lines for a second look.
def assign_lines(regions, lines):
    """Assign each OCR observation once, including where two covers overlap."""
    groups = [[] for _ in regions]
    unmatched = []
    for line in lines:
        x, y = line.center
        best = None
        for i, region in enumerate(regions):
            l, t, r, b = region
            coverage = intersection(region, line.box) / max(1, area(line.box))
            if coverage < 0.48 or not (l <= x <= r and t <= y <= b):
                continue
            dx = (2*x-l-r)/(r-l)
            dy = (2*y-t-b)/(b-t)
            score = coverage - 0.16 * (dx*dx + dy*dy)
            if best is None or score > best[0]:
                best = score, i
        if best:
            groups[best[1]].append(line)
        else:
            unmatched.append(line)
    return groups, unmatched


# Express a point along and across the direction of the lettering so tilted lines can be
# compared as if they were level.
def project(point, angle):
    x, y = point
    c, s = math.cos(angle), math.sin(angle)
    return x*c + y*s, y*c - x*s


# Decide whether two lines could belong to one phrase by comparing their angles, letter
# heights and the gap between them.
def adjacent(a, b):
    if abs(math.cos(a.angle - b.angle)) < 0.93:
        return False
    x1, y1 = a.center
    x2, y2 = b.center
    dx, dy = project((x2-x1, y2-y1), a.angle)
    h = max(a.height, b.height)
    along_gap = abs(dx) - (a.width + b.width)/2
    if abs(dy) < 0.38 * h:
        # A title and a smaller author credit often lie end to end on a spine.
        same_size = min(a.height, b.height) >= 0.78 * h
        return along_gap <= (0.75 if same_size else 0.18) * h
    return abs(dy) <= (a.height+b.height)/2 + 0.82*h and along_gap <= 0.2*h


# Link neighboring lines into groups, then sort each group into rows in reading order. Yield
# one ordered group at a time.
def text_blocks(lines):
    # Connected components in the local reading frame of the cover. A tilted
    # baseline and a rotated spine use the same proximity test.
    remaining = list(lines)
    while remaining:
        block = [remaining.pop()]
        for member in block:
            neighbors = [line for line in remaining if adjacent(member, line)]
            block.extend(neighbors)
            for line in neighbors:
                remaining.remove(line)
        anchor = max(block, key=lambda line: line.width * line.height * line.score)
        rows = []
        for line in sorted(block, key=lambda item: project(item.center, anchor.angle)[1]):
            x, y = project(line.center, anchor.angle)
            if not rows or y - rows[-1][0] > 0.42 * line.height:
                rows.append((y, []))
            rows[-1][1].append((x, line))
        yield [line for _, row in rows for _, line in sorted(row, key=lambda pair: pair[0])]


METADATA = re.compile(r"\b(?:edition|isbn|copyright|bestseller)\b", re.I)
FORMAT_LABEL = re.compile(r"^(?:(?:a|an)\s+)?(?:memoir|novel|anthology|audiobook|paperback|hardback)$", re.I)
CONNECTORS = {"a", "an", "the", "of", "to", "in", "on", "and", "or", "with", "for", "from", "at", "&"}
ORDINAL = re.compile(r"^(?:\d+(?:st|nd|rd|th)|first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+e\S{2,8}$", re.I)


# Estimate how prominent a line looks using its letter height, recognition score and length.
# Reduce the weight of text near the bottom where credits often appear.
def strength(line, region):
    position = (line.center[1] - region[1]) / max(1, region[3]-region[1])
    footer_penalty = 1 - 0.45 * np.clip((position-0.60)/0.30, 0, 1)
    return line.height * line.score * footer_penalty * (1 + 0.045*math.log1p(len(line.text)))


# Start at the most prominent line and extend in both directions. Use spacing, letter size and
# connecting words to return the main title and a possible longer version.
def title_span(block, anchor):
    """Keep connected headline lines, stopping at a change to body typography."""
    left = right = block.index(anchor)
    while left > 0:
        line = block[left-1]
        words = line.text.casefold().split()
        ratio = line.height / anchor.height
        if words[-1] not in CONNECTORS and (ratio < 0.53 or
                (line.text.isupper() and ratio < 0.78)):
            break
        left -= 1
    primary_end = None
    while right+1 < len(block):
        line = block[right+1]
        prior = block[right]
        words = line.text.split()
        lower = [word.casefold() for word in words]
        ratio = line.height / anchor.height
        linking = lower[0] in {"and", "in", "with", "from", "for", "of"} or prior.text.casefold().split()[-1] in CONNECTORS
        # Look at the phrase as a whole when the type becomes smaller.
        # A short title-cased phrase can identify a volume; a sentence or
        # a paragraph in a smaller face usually describes it.
        rest = " ".join(item.text for item in block[right+1:]).split()
        concise = (len(rest) <= 5 and not any(w.endswith((",", ";")) for w in rest)
                   and lower[0] not in {"includes", "plus", "featuring"}
                   and all(w.casefold() in CONNECTORS or w[:1].isupper() for w in rest))
        if lower[-1] in CONNECTORS and right+2 == len(block) and len(words) > 1:
            break
        _, y = project(line.center, anchor.angle)
        _, prior_y = project(prior.center, anchor.angle)
        gap = (y-prior_y - (line.height+prior.height)/2) / anchor.height
        smaller = ratio < 0.72 or (ratio < 0.91 and gap > 0.32)
        if ratio < 0.82 and (len(words) >= 5 or words[-1].endswith(",")):
            smaller = True
        if not linking and smaller and primary_end is None:
            primary_end = right
            if not (concise and ratio >= 0.44):
                break
        right += 1
    main = block[left:(primary_end if primary_end is not None else right)+1]
    return main, block[left:right+1]


# Join the ordered lines into one phrase, removing a repeated connecting word at a line break
# and repairing some missing spaces.
def join_text(lines):
    parts = []
    for line in lines:
        words = line.text.split()
        if parts and parts[-1].casefold() in CONNECTORS and parts[-1].casefold() == words[0].casefold():
            words = words[1:]
        parts.extend(words)
    joined = " ".join(parts)
    return re.sub(r"\b(the|and|with|of|for|from|in)(?=[A-Z][a-z]{2,}\b)", r"\1 ", joined)


# Choose the strongest headline on one book, skipping common edition labels. Compare the
# headline with known titles and use the printed wording when the match is uncertain.
def read_cover(lines, region, reference):
    usable = [line for line in lines if not (METADATA.search(line.text) or ORDINAL.match(line.text)
                                             or FORMAT_LABEL.fullmatch(line.text))]
    if not usable:
        return None
    blocks = list(text_blocks(usable))
    anchor = max(usable, key=lambda line: strength(line, region))
    block = next(b for b in blocks if anchor in b)
    # A cover can interleave a small promotional line within large title text.
    # Reconstruct the headline when the larger typography resumes immediately.
    large = [i for i,line in enumerate(block) if line.height >= 0.75*anchor.height]
    if large:
        block = [line for i,line in enumerate(block) if not (large[0] < i < large[-1]
                 and line.height < 0.46*anchor.height and len(line.text.split()) > 2)]
    main, extended = title_span(block, anchor)
    guess = join_text(main)
    extended_title = join_text(extended)
    if re.search(r"\bbook\s+(?:fair|festival|sale)\b", guess, re.I) and len(guess.split()) <= 4:
        if len(usable) <= len(main)+1:
            return None
    match = reference.resolve(blocks, lines, guess, extended_title)
    if match:
        return match
    if len(main) == 1 or (len(guess.split()) <= 2 and main != extended
                          and extended[len(main)].height >= 0.6*anchor.height):
        return extended_title, "ocr"
    return guess, "ocr"


# Look for titles in leftover text outside the book rectangles. Accept a reference match only
# with a nearby author credit or support from the supplied inventory.
def unboxed_readings(lines, regions, reference):
    """Require a nearby author credit or inventory evidence for an unboxed title."""
    width = np.median([r[2]-r[0] for r in regions])
    height = np.median([r[3]-r[1] for r in regions])
    for block in text_blocks(lines):
        anchor = max(block, key=lambda line: line.height)
        x, y = anchor.center
        nearby = [line for line in lines if abs(line.center[0]-x) <= width*0.75
                  and abs(line.center[1]-y) <= height]
        main, extended = title_span(block, anchor)
        match = reference.resolve([block], nearby, join_text(main), join_text(extended), require_credit=True)
        if match and match[1] in {"catalog", "reference"}:
            yield (*match, block)


# Check an isolated OCR guess for signs of an imprint on an overlapping cover or a low-
# confidence phrase with no recognized words.
def likely_noise(group, region, regions, source, reference):
    if len(group) != 1 or source != "ocr":
        return False
    line = group[0]
    if re.search(r"\b(series|press|publishing)$", line.text, re.I):
        return any(other != region and intersection(other, region) > 0.45*area(region) for other in regions)
    words = line.text.casefold().split()
    return (line.score < 0.94 and len(words) >= 2 and line.text.isascii()
            and not any(word in reference.index for word in words))


# Find books, assign their text and retry areas with leftover lines. Return the readings, or
# signal the caller to use the spine reader when too much text is unassigned.
def read_regions(image, lines, detector, reference):
    regions = detector.detect(image)
    groups, unmatched = assign_lines(regions, lines)
    if regions and len(unmatched) >= 2:
        before = len(regions)
        detector.recover(image, regions, unmatched)
        if len(regions) != before:
            groups, unmatched = assign_lines(regions, lines)
    if len(unmatched) > 0.45 * len(lines):
        return None  # Sparse detections: let the spine reader use the whole photo.
    readings = []
    for region, group in sorted(zip(regions, groups), key=lambda pair: (pair[0][1], pair[0][0])):
        result = read_cover(group, region, reference)
        if result and not likely_noise(group, region, regions, result[1], reference):
            readings.append((*result, group))
    readings.extend(unboxed_readings(unmatched, regions, reference))
    return readings
