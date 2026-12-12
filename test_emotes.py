import sys
import tempfile
import unittest
from importlib.util import find_spec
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

    def test_default_and_positional_resolution(self):
        Image.new("L", (4, 4), 35).save(self.root / "b.png")
        Image.new("L", (4, 4), 77).save(self.root / "a.png")
        with patch.dict("sys.modules", {"tensorflow": fake_tensorflow()}):
            for args, size in [([], 128), (["16"], 16)]:
                output = self.root / str(size)
                command = self.base.copy()
                command[2] = str(output)
                dataset_tool.execute_cmdline(command + args + ["--shuffle", "0"])
                for level in range(2, size.bit_length()):
                    data = (output / f"{size}-r{level:02d}.tfrecords").read_bytes()
                    length = 3 * (2**level)**2
                    self.assertEqual(data, bytes([77]) * length + bytes([35]) * length)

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

    def test_existing_dataset_is_never_replaced(self):
        Image.new("L", (4, 4), 35).save(self.root / "item.png")
        target = Path(self.output)
        target.mkdir()
        previous = target / "output-r02.tfrecords"
        previous.write_bytes(b"previous")
        with patch.object(dataset_tool, "TFRecordExporter") as writer:
            with self.assertRaises(FileExistsError):
                dataset_tool.execute_cmdline(self.base)
            writer.assert_not_called()
        self.assertEqual(previous.read_bytes(), b"previous")
        dataset_tool.execute_cmdline(self.base + ["--check-only"])

    def test_writer_rejects_bad_dimensions_even_with_optimized_python(self):
        tf = fake_tensorflow()
        exporter = dataset_tool.TFRecordExporter(self.output, 1, print_progress=False)
        with patch.dict("sys.modules", {"tensorflow": tf}), exporter:
            for shape in [(8, 8), (2, 8, 8), (3, 8, 4), (3, 2, 2), (3, 6, 6)]:
                with self.subTest(shape=shape), self.assertRaises(ValueError):
                    exporter.add_image(np.zeros(shape, dtype=np.uint8))
            self.assertEqual(exporter.tfr_writers, [])
            exporter.add_image(np.zeros((3, 8, 8), dtype=np.uint8))
            with self.assertRaisesRegex(ValueError, "same shape"):
                exporter.add_image(np.zeros((1, 8, 8), dtype=np.uint8))
            self.assertEqual(exporter.cur_images, 1)

    def test_modern_writer_does_not_require_python_io(self):
        tf = fake_tensorflow()
        tf.io = tf.python_io
        del tf.python_io
        Image.new("RGB", (4, 4), (10, 20, 30)).save(self.root / "sample.png")
        with patch.dict("sys.modules", {"tensorflow": tf}):
            dataset_tool.create_from_images(self.output, self.root, resize=4)
        expected = b"".join(bytes([value]) * 16 for value in (10, 20, 30))
        self.assertEqual((Path(self.output) / "output-r02.tfrecords").read_bytes(), expected)

    @unittest.skipUnless(find_spec("tensorflow"), "Optional TensorFlow runtime")
    @unittest.skipIf(sys.flags.optimize > 1, "TensorFlow requires Python docstrings at import")
    def test_tensorflow_round_trip_at_every_level(self):
        import tensorflow as tf

        y, x = np.indices((16, 16))
        originals = []
        for offset in range(3):
            rgb = np.stack([x * 12, y * 15, ((x + y + offset) % 4) * 63]).astype(np.uint8)
            Image.fromarray(rgb.transpose(1, 2, 0)).save(self.root / f"{offset}.png")
            originals.append(rgb)
        dataset_tool.create_from_images(self.output, self.root, shuffle=0, resize=16)
        for level in range(2, 5):
            path = str(Path(self.output) / f"output-r{level:02d}.tfrecords")
            if hasattr(tf, "python_io"):
                records = list(tf.python_io.tf_record_iterator(path))
            else:
                records = list(tf.data.TFRecordDataset([path]).as_numpy_iterator())
            self.assertEqual(len(records), len(originals))
            side = 2 ** level
            block = 16 // side
            for record, original in zip(records, originals):
                fields = tf.train.Example.FromString(record).features.feature
                self.assertEqual(tuple(fields["shape"].int64_list.value), (3, side, side))
                expected = original.reshape(3, side, block, side, block).mean(axis=(2, 4))
                self.assertEqual(fields["data"].bytes_list.value[0],
                                 np.rint(expected).astype(np.uint8).tobytes())

    def test_failed_import_leaves_no_partial_files_and_can_be_retried(self):
        Image.new("L", (4, 4), 35).save(self.root / "a.png")
        (self.root / "b.png").write_bytes(b"broken")
        with patch.dict("sys.modules", {"tensorflow": fake_tensorflow()}):
            with self.assertRaisesRegex(ValueError, "b.png"):
                dataset_tool.execute_cmdline(self.base + ["8", "--shuffle", "0"])
            self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["a.png", "b.png"])
            Image.new("L", (4, 4), 77).save(self.root / "b.png")
            dataset_tool.create_from_images(self.output + "/", self.root, shuffle=0, resize=8)
        for level, size in [(2, 4), (3, 8)]:
            data = (Path(self.output) / f"output-r{level:02d}.tfrecords").read_bytes()
            self.assertEqual(data, bytes([35]) * (3 * size * size) + bytes([77]) * (3 * size * size))

    def test_flush_error_closes_all_levels_and_does_not_publish(self):
        Image.new("L", (8, 8), 42).save(self.root / "ok.png")
        closed = []
        modules = {"tensorflow": fake_tensorflow(closed)}
        with patch.dict("sys.modules", modules), self.assertRaisesRegex(OSError, "simulated"):
            dataset_tool.execute_cmdline(self.base + ["16"])
        self.assertEqual(sorted(closed), ["output-r02.tfrecords", "output-r03.tfrecords", "output-r04.tfrecords"])
        self.assertEqual(list(self.root.iterdir()), [self.root / "ok.png"])

    def test_empty_resolution_cannot_be_published(self):
        Image.new("L", (4, 4), 35).save(self.root / "item.png")
        tf = fake_tensorflow()
        tf.python_io.TFRecordWriter.write = lambda writer, data: None
        with patch.dict("sys.modules", {"tensorflow": tf}), self.assertRaisesRegex(OSError, "empty TFRecord"):
            dataset_tool.execute_cmdline(self.base + ["4"])
        self.assertFalse(Path(self.output).exists())

    def test_destination_created_during_flush_is_preserved(self):
        Image.new("L", (4, 4), 35).save(self.root / "item.png")
        tf = fake_tensorflow()
        writer = tf.python_io.TFRecordWriter
        close = writer.close
        destination = Path(self.output)

        def finish(current):
            close(current)
            destination.mkdir()
            (destination / "prior").write_bytes(b"untouched")

        writer.close = finish
        with patch.dict("sys.modules", {"tensorflow": tf}), self.assertRaises(FileExistsError):
            dataset_tool.execute_cmdline(self.base + ["4"])
        self.assertEqual((destination / "prior").read_bytes(), b"untouched")
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ["item.png", "output"])


def fake_tensorflow(closed=None):
    """Exercise the actual exporter and downsampling without TensorFlow or a GPU."""
    from types import SimpleNamespace

    class Writer:
        def __init__(self, path, options):
            self.file = Path(path)
            self.payload = bytearray()

        def write(self, payload):
            self.payload.extend(payload)

        def close(self):
            self.file.write_bytes(self.payload)
            if closed is not None:
                name = self.file.name
                closed.append(name)
                if name.endswith("r03.tfrecords"):
                    raise OSError("simulated flush error")

    def example(features):
        return SimpleNamespace(SerializeToString=lambda: features.feature["data"].bytes_list.value[0])

    return SimpleNamespace(
        python_io=SimpleNamespace(TFRecordWriter=Writer, TFRecordCompressionType=SimpleNamespace(NONE=0),
                                  TFRecordOptions=lambda options: options),
        train=SimpleNamespace(Example=example, Features=SimpleNamespace, Feature=SimpleNamespace,
                              Int64List=SimpleNamespace, BytesList=SimpleNamespace),
    )
