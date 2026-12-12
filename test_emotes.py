import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

import dataset_tool


class EmoteTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.output = str(self.root / "output")
        self.base = ["dataset_tool.py", "create_from_images", self.output, str(self.root)]

    def test_check_decodes_only_visible_images(self):
        Image.new("L", (3, 5), 10).save(self.root / "icon.PNG")
        (self.root / ".ignore.jpg").write_bytes(b"corrupt")
        (self.root / "notes.txt").touch()
        (self.root / "folder.jpg").mkdir()
        dataset_tool.execute_cmdline(self.base + ["--check-only"])
        self.assertFalse(Path(self.output).exists())

    def test_transparency_and_padding(self):
        image = Image.new("RGBA", (4, 2), (255, 0, 0, 255))
        image.putpixel((0, 0), (0, 255, 0, 0))
        image.save(self.root / "icon.png")
        result = dataset_tool.load_emote(self.root / "icon.png", 4, "white")
        self.assertEqual(result.shape, (3, 4, 4))
        self.assertEqual(result.dtype, np.uint8)
        np.testing.assert_array_equal(result[:, 0, :], 255)
        np.testing.assert_array_equal(result[:, 1, 0], [255, 255, 255])
        np.testing.assert_array_equal(result[:, 1, 1], [255, 0, 0])

    @patch.object(dataset_tool, "TFRecordExporter")
    def test_default_and_positional_resolution(self, exporter):
        Image.new("L", (4, 4), 35).save(self.root / "b.png")
        Image.new("L", (4, 4), 77).save(self.root / "a.png")
        for args, size in [([], 128), (["16"], 16)]:
            exporter.reset_mock()
            writer = exporter.return_value.__enter__.return_value
            dataset_tool.execute_cmdline(self.base + args + ["--shuffle", "0"])
            exporter.assert_called_once_with(self.output, 2)
            arrays = [args[0] for args, kwargs in writer.add_image.call_args_list]
            self.assertEqual([x.shape for x in arrays], [(3, size, size)] * 2)
            self.assertEqual([x[0, 0, 0] for x in arrays], [77, 35])

    def test_bad_image_identifies_file(self):
        (self.root / "broken.png").write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "broken.png"):
            dataset_tool.execute_cmdline(self.base + ["--check-only"])

    def test_invalid_size_and_empty_folder_fail_before_export(self):
        for size in [0, -4, 1, 2, 6, 112]:
            with self.assertRaisesRegex(ValueError, "power of two"):
                dataset_tool.execute_cmdline(self.base + [str(size)])
        with self.assertRaisesRegex(ValueError, "No supported"):
            dataset_tool.execute_cmdline(self.base)
        self.assertFalse(Path(self.output).exists())
