import math
import os
import re
from pathlib import Path

import numpy as np
import cv2
from rapidfuzz import fuzz, process
from rapidocr_onnxruntime import RapidOCR

from covers import BookDetector, Line, read_regions
from title_reference import TitleReference, normalize


# Compare the direction, overlap and gap between two text lines to estimate whether they share
# a spine.
def same_spine(a, b):
    if a.vertical != b.vertical:
        return False
    l, r, t, d = a.axes
    ll, rr, tt, dd = b.axes
    thickness = min(d - t, dd - tt)
    overlap = min(d, dd) - max(t, tt)
    gap = max(ll - r, l - rr, 0)
    return overlap >= 0.55 * thickness and gap <= 6 * max(a.thickness, b.thickness)


# Look for visible gaps in the image where lowercase changes to uppercase. Insert spaces at
# supported boundaries in a word the recognizer may have run together.
def restore_spaces(text, crop):
    """Recover missing English word spaces when visible gaps support a case change."""
    boundaries = [m.start() for m in re.finditer(r"(?<=[a-z])(?=[A-Z])", text)]
    if not boundaries or not text.isascii() or not text.isalpha() or crop.size == 0:
        return text
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
    if np.median(mask) > 0:
        mask = 255 - mask
    columns = np.flatnonzero(np.count_nonzero(mask, axis=0) > 1)
    if not len(columns):
        return text
    gaps = np.diff(columns)
    typical_width = (columns[-1] - columns[0] + 1) / len(text)
    # OCR can read a 180-degree line, so test the observed gap in either direction.
    centers = (columns[:-1] + gaps / 2 - columns[0]) / typical_width
    spaces = set()
    for i in boundaries:
        nearby = np.minimum(abs(centers - i), abs(centers - (len(text) - i))) < 0.8
        if np.any(nearby & (gaps > max(3, 0.40 * typical_width))):
            spaces.add(i)
    return "".join((" " if i in spaces else "") + char for i, char in enumerate(text))


class ShelfOCR(RapidOCR):
    # Keep the orientation classifier's upside-down flag beside each recognized line so later
    # steps can restore its reading order.
    def get_final_res(self, dt_boxes, cls_res, rec_res, *timings):
        # Retain the crop direction that RapidOCR already used for recognition.
        if cls_res and rec_res:
            rec_res = [(text, score, label == "180" and confidence > self.text_cls.cls_thresh)
                       for (text, score), (label, confidence) in zip(rec_res, cls_res)]
        return super().get_final_res(dt_boxes, cls_res, rec_res, *timings)

    # Find text boxes in the current view and keep the roughly horizontal ones. The rotated
    # pass handles sideways lettering.
    def auto_text_det(self, img):
        boxes, elapsed = super().auto_text_det(img)
        if boxes is None:
            return None, elapsed
        # The other orientation handles vertical text. Allow a margin for
        # rounding during resize and for near-square glyphs.
        sizes = np.ptp(boxes, axis=1)
        keep = sizes[:, 1] <= sizes[:, 0] * 1.1
        horizontal = [box for box, use in zip(boxes, keep) if use]
        return horizontal or None, elapsed


class ShelfReader:
    # Set up the text reader and book detector for reuse. Load the configured language model,
    # the built-in title reference and any supplied inventory.
    def __init__(self):
        threads = min(4, os.cpu_count() or 1)
        language = os.environ.get("BOOK_OCR_LANGUAGE", "en")
        if language not in {"en", "ch"}:
            raise ValueError("BOOK_OCR_LANGUAGE must be en or ch.")
        options = {}
        if language == "en":
            options["rec_model_path"] = str(Path(__file__).parent / "models" / "en_PP-OCRv5_rec_mobile.onnx")
        self.engine = ShelfOCR(intra_op_num_threads=threads, inter_op_num_threads=1,
                               det_limit_side_len=1600, det_limit_type="max", **options)
        path = os.environ.get("BOOK_CATALOG")
        titles = Path(path).read_text(encoding="utf-8-sig").splitlines() if path else []
        self.catalog = {normalize(title): title.strip() for title in titles if normalize(title)}
        self.reference = TitleReference(self.catalog.values())
        self.detector = BookDetector(threads)

    # Read the photo upright and sideways, then map both sets of text boxes back onto the
    # original image. Identify a title for each book or fall back to grouping by spine.
    def read(self, image):
        pixels = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
        lines = []
        for rotated in (False, True):
            view = cv2.rotate(pixels, cv2.ROTATE_90_COUNTERCLOCKWISE) if rotated else pixels
            rows, _ = self.engine(view)
            for points, text, score, reversed_line in rows or []:
                points = np.asarray(points)
                x, y = points.min(axis=0)
                right, bottom = points.max(axis=0)
                # Each pass owns the lines closest to horizontal in its view.
                if right - x < bottom - y or float(score) < 0.65:
                    continue
                key = normalize(text)
                if re.match(r"^(isbn\b|www\b|https?\b)", key):
                    continue
                if not any(c.isalpha() for c in key) and not key.isdigit() and text.strip() != "&":
                    continue
                box = (image.width - 1 - bottom, x, image.width - 1 - y, right) if rotated else (x, y, right, bottom)
                crop = view[max(0, int(y)):int(bottom)+1, max(0, int(x)):int(right)+1]
                baseline = (points[1] + points[2] - points[0] - points[3]) / 2
                angle = math.atan2(baseline[1], baseline[0])
                angle += math.pi/2 if rotated else 0
                angle += math.pi if reversed_line else 0
                height = (np.linalg.norm(points[3]-points[0]) + np.linalg.norm(points[2]-points[1]))/2
                box = tuple(map(int, np.clip(box, 0, (image.width, image.height, image.width, image.height))))
                lines.append(Line(restore_spaces(text.strip(), crop), float(score), box, rotated, reversed_line,
                                  angle, max(1, np.linalg.norm(baseline)), max(1, height)))
        if not lines:
            return []
        readings = read_regions(image, lines, self.detector, self.reference)
        if readings is not None:
            return self.format_books(readings)
        return self.read_unsegmented([line for line in lines if len(normalize(line.text)) >= 2])

    # When book boundaries are unreliable, group lines that share a spine, choose a title for
    # each group and check for titles split across groups.
    def read_unsegmented(self, lines):
        groups = []
        for line in sorted(lines, key=lambda item: -item.thickness):
            key = normalize(line.text)
            for group in groups:
                # Adjacent copies can share a baseline. Keep their titles separate.
                if same_spine(group[0], line) and all(normalize(item.text) != key for item in group):
                    group.append(line)
                    break
            else:
                groups.append([line])
        readings = [(*self.choose_title(group), group) for group in groups]
        if self.catalog:
            readings = self.join_catalog_lines(readings)
        return self.format_books(readings)

    # Return each distinct title once, along with its source and the text, location and
    # recognition score of the lines used as evidence.
    @staticmethod
    def format_books(readings):
        books = []
        seen = set()
        for title, source, group in readings:
            if normalize(title) in seen:
                continue
            seen.add(normalize(title))
            books.append({"title": title, "source": source,
                          "evidence": [{"text": line.text, "ocr_confidence": round(line.score, 3),
                                        "box": line.box} for line in group]})
        return books

    # Look for neighboring fragments that form a title in the inventory. Merge a pair only
    # when each fragment has exactly one possible partner.
    def join_catalog_lines(self, readings):
        # Join nearby parallel lines only when their combined reading is
        # an inventory title and the fragments have a unique partner.
        partners = [[] for _ in readings]
        for i, (title, source, group) in enumerate(readings):
            a = group[0]
            left, right, top, bottom = a.axes
            for j in range(i + 1, len(readings)):
                other, other_source, other_group = readings[j]
                b = other_group[0]
                if a.vertical != b.vertical or (source == other_source == "catalog"):
                    continue
                l, r, t, d = b.axes
                overlap = min(right, r) - max(left, l)
                gap = max(t - bottom, top - d, 0)
                if overlap < 0.5 * min(right - left, r - l) or gap > max(a.thickness, b.thickness):
                    continue
                keys = {normalize(title + " " + other), normalize(other + " " + title)}
                matches = {key for key in keys if key in self.catalog}
                if len(matches) == 1:
                    canonical = self.catalog[matches.pop()]
                    partners[i].append((j, canonical))
                    partners[j].append((i, canonical))
        merged = []
        for i, reading in enumerate(readings):
            if len(partners[i]) == 1:
                j, canonical = partners[i][0]
                if len(partners[j]) == 1:
                    if i < j:
                        merged.append((canonical, "catalog", reading[2] + readings[j][2]))
                    continue
            merged.append(reading)
        return merged

    # Read a spine in order and use its most prominent block of text as the initial guess. If
    # an inventory is available, also check fragments and text containing author credits.
    def choose_title(self, group):
        ordered = sorted(group, key=lambda line: line.axes[0], reverse=group[0].reversed)
        candidates = [line.text for line in ordered]
        dominant = [line for line in ordered if line.thickness >= 0.86 * group[0].thickness]
        # Authors and imprints often share the title's baseline. A large
        # blank gap separates those blocks even when the type is equally tall.
        blocks = []
        for line in dominant:
            if blocks:
                previous = blocks[-1][-1]
                gap = max(previous.axes[0] - line.axes[1], line.axes[0] - previous.axes[1])
                if gap <= 1.7 * max(previous.thickness, line.thickness):
                    blocks[-1].append(line)
                    continue
            blocks.append([line])
        best_block = max(blocks, key=lambda block: sum(len(line.text) * line.thickness for line in block))
        guess = " ".join(line.text for line in best_block)
        # An explicitly credited author sometimes arrives in the same OCR box.
        guess = re.sub(r"\s+by\s+[A-Z][\w.'’-]+(?:\s+[A-Z][\w.'’-]+){1,3}$", "", guess)
        if self.catalog:
            for direction in (ordered, ordered[::-1]):
                for start in range(len(direction)):
                    for size in (2, 3):
                        part = direction[start:start + size]
                        if len(part) == size:
                            candidates.append(" ".join(line.text for line in part))
            best = None
            for key in {normalize(candidate) for candidate in candidates}:
                matches = process.extract(key, self.catalog.keys(), scorer=fuzz.ratio,
                                          score_cutoff=90 if len(key) >= 6 else 100, limit=2)
                if matches and (len(matches) == 1 or matches[0][1] - matches[1][1] >= 3):
                    match, score, _ = matches[0]
                    rank = (score, len(match), match)
                    if best is None or rank > best:
                        best = rank
            # One detected line may include the title, author and publisher.
            # Require multiple whole words and an exact inventory spelling
            # before trimming surrounding text.
            for line in ordered:
                words = normalize(line.text).split()
                for start in range(len(words)):
                    for end in range(start + 2, min(len(words), start + 20) + 1):
                        fragment = " ".join(words[start:end])
                        if len(fragment) >= 9 and fragment in self.catalog:
                            rank = (99, len(fragment), fragment)
                            if best is None or rank > best:
                                best = rank
            if best:
                return self.catalog[best[2]], "catalog"
        return guess, "ocr"
