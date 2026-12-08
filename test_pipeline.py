import io
import unittest
from unittest.mock import Mock, patch
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw, ImageFont

from app import create_app
from covers import BookDetector, Line, read_regions
from title_reference import TitleReference


# Draw three labeled spines in different orientations and return the JPEG in memory, ready to
# upload as a test photo.
def fixture():
    sheet = Image.new("RGB", (660, 420), "#eee6d7")
    font = ImageFont.load_default(size=34)
    small = ImageFont.load_default(size=16)
    for title, author, color, turn, corner in (
        ("River Road", "M. Ellis", "#274357", None, (20, 30)),
        ("Night Garden", "A. Cole", "#613c4a", Image.Transpose.ROTATE_90, (470, 10)),
        ("Quiet Waters", "S. King", "#294d46", Image.Transpose.ROTATE_270, (555, 10)),
    ):
        spine = Image.new("RGB", (395, 65), color)
        draw = ImageDraw.Draw(spine)
        draw.text((12, 10), title, font=font, fill="white")
        draw.text((295, 22), author, font=small, fill="white")
        sheet.paste(spine.transpose(turn) if turn else spine, corner)
    buffer = io.BytesIO()
    sheet.save(buffer, "JPEG", quality=92)
    buffer.seek(0)
    return buffer


class PipelineTest(unittest.TestCase):
    # Give each test its own Flask test client so it can upload images without starting a web
    # server.
    def setUp(self):
        self.client = create_app().test_client()

    # Send a request with no file and another with unreadable bytes. Check that each receives
    # the intended error status.
    def test_input_errors(self):
        self.assertEqual(self.client.post("/books").status_code, 400)
        result = self.client.post("/books", data={"image": (io.BytesIO(b"invalid"), "bad.jpg")})
        self.assertEqual(result.status_code, 422)

    # Upload the same synthetic shelf twice and check that both reads recover all three
    # titles, including the sideways ones.
    def test_mixed_shelf(self):
        for _ in range(2):
            response = self.client.post("/books", data={"image": (fixture(), "shelf.jpg")})
            data = response.get_json()
            self.assertEqual(response.status_code, 200, data)
            print(f"Synthetic shelf took {data['elapsed_ms']} ms")
            titles = {book["title"].casefold() for book in data["books"]}
            self.assertEqual(titles, {"river road", "night garden", "quiet waters"}, data)

    # Tile the same shelf four times and check that the response lists each title only once.
    def test_adjacent_copies(self):
        with Image.open(fixture()) as tile:
            sheet = Image.new("RGB", (2 * tile.width, 2 * tile.height))
            for x in (0, tile.width):
                for y in (0, tile.height):
                    sheet.paste(tile, (x, y))
        upload = io.BytesIO()
        sheet.save(upload, "PNG")
        upload.seek(0)
        result = self.client.post("/books", data={"image": (upload, "copies.png")})
        self.assertEqual(result.status_code, 200)
        self.assertCountEqual([book["title"] for book in result.json["books"]],
                              ["River Road", "Night Garden", "Quiet Waters"])

    # Supply known book boundaries with neighboring headlines at the same height. Check that
    # each unfamiliar title is assembled from its own cover.
    def test_multiline_titles_stay_on_their_own_covers(self):
        # The first lines share a baseline across the two neighboring books.
        # An unknown title must still be readable directly from its own lines.
        detector = Mock(spec=BookDetector)
        detector.detect.return_value = [(0, 40, 160, 290), (162, 40, 322, 290)]
        lines = []
        for text, x, y, w, h in [
            ("New Releases", 50, 4, 150, 18),
            ("The Amber", 12, 64, 124, 23), ("Switchyard", 12, 90, 136, 24),
            ("Lanterns", 172, 64, 114, 23), ("Beneath Europa", 172, 90, 145, 24),
            ("J. North", 12, 260, 64, 12), ("P. West", 172, 260, 66, 12),
        ]:
            lines.append(Line(text, 0.99, (x, y, x + w, y + h), False, False, 0, w, h))
        readings = read_regions(Image.new("RGB", (322, 300)), lines, detector, TitleReference(()))
        self.assertCountEqual([(title, source) for title, source, _ in readings],
                              [("The Amber Switchyard", "ocr"), ("Lanterns Beneath Europa", "ocr")])

    # Create an inventory and a photo with a wrapped title and a title beside an author
    # credit. Check that both resolve to the expected inventory entries.
    def test_catalog_matches_wrapped_and_embedded_titles(self):
        sheet = Image.new("RGB", (700, 290), "#374e53")
        draw = ImageDraw.Draw(sheet)
        font = ImageFont.load_default(size=38)
        for y, words in [(16, "Across the"), (62, "Silent Sea"), (195, "Garden Paths by Jane Miller")]:
            draw.text((24, y), words, fill="white", font=font)
        upload = io.BytesIO()
        sheet.save(upload, "PNG")
        upload.seek(0)
        with TemporaryDirectory() as temp:
            catalog = Path(temp) / "titles.txt"
            catalog.write_text("Garden Paths\nAcross the Silent Sea\nGarden Walls\n", encoding="utf-8")
            with patch.dict("os.environ", BOOK_CATALOG=str(catalog)):
                response = self.client.post("/books", data={"image": (upload, "catalog.png")})
        self.assertEqual(response.status_code, 200)
        self.assertCountEqual([(b["title"], b["source"]) for b in response.json["books"]],
                              [("Garden Paths", "catalog"), ("Across the Silent Sea", "catalog")])
