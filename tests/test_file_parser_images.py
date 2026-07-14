import io
import os
import tempfile
import unittest
from pathlib import Path

from PIL import Image


class FileParserImageTests(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()

        import config.rag_conf as config

        self.config = config
        self.old_image_save_dir = getattr(config, "image_save_dir", "./uploaded_images")
        config.image_save_dir = self.tmpdir.name

    def tearDown(self):
        self.config.image_save_dir = self.old_image_save_dir
        self.tmpdir.cleanup()

    def test_save_image_detects_jpeg_extension_from_bytes(self):
        from services.file_parser import save_image

        image_bytes = io.BytesIO()
        Image.new("RGB", (4, 4), "red").save(image_bytes, format="JPEG")

        path = save_image(image_bytes.getvalue(), "doc1", 1, 0)

        self.assertTrue(path.lower().endswith((".jpg", ".jpeg")))
        with Image.open(path) as image:
            image.verify()

    def test_pdf_page_images_do_not_attach_to_previous_page(self):
        from services.file_parser import _attach_images_to_current_page

        blocks = [
            {"type": "paragraph", "text": "page one text", "page": 1, "level": 0, "images": []}
        ]
        images = [{"path": os.path.join(self.tmpdir.name, "doc1", "page2_img0.png"), "caption": ""}]

        _attach_images_to_current_page(blocks, images, page_num=2)

        self.assertEqual(blocks[0]["images"], [])
        self.assertEqual(blocks[1]["type"], "image")
        self.assertEqual(blocks[1]["page"], 2)
        self.assertEqual(blocks[1]["images"], images)

    def test_structural_chunk_preserves_image_only_blocks(self):
        from services.chunk_builder import structural_chunk

        image_path = str(Path(self.tmpdir.name) / "doc1" / "page2_img0.png")
        chunks = structural_chunk(
            [
                {"type": "heading", "text": "Inspection", "page": 1, "level": 1, "images": []},
                {"type": "paragraph", "text": "Text block", "page": 1, "level": 0, "images": []},
                {"type": "image", "text": "", "page": 2, "level": 0, "images": [{"path": image_path, "caption": ""}]},
            ],
            max_chunk_size=2000,
            small_chunk_size=500,
        )

        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0]["images"], [{"path": image_path, "caption": ""}])


if __name__ == "__main__":
    unittest.main()
