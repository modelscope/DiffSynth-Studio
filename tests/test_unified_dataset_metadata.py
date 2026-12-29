import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from diffsynth.core.data import unified_dataset


def cp1252_open(path, mode="r", encoding=None):
    return open(path, mode, encoding=encoding or "cp1252")


class MetadataTest(unittest.TestCase):
    def test_metadata_with_cp1252_default(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(
            unified_dataset, "open", cp1252_open, create=True
        ):
            for suffix in (".json", ".jsonl"):
                path = Path(tmp) / ("metadata" + suffix)
                for encoding, prompt in (
                    ("utf-8", "把杯子变成蓝色"),
                    ("utf-8", "café"),
                    ("utf-8-sig", "雪"),
                    ("cp1252", "café"),
                ):
                    with self.subTest(suffix=suffix, encoding=encoding, prompt=prompt):
                        rows = [{"prompt": "first"}, {"prompt": prompt}]
                        if suffix == ".json":
                            text = json.dumps(rows, ensure_ascii=False)
                        else:
                            text = "\n".join(json.dumps(row, ensure_ascii=False) for row in rows)
                        path.write_bytes(text.encode(encoding))
                        dataset = unified_dataset.UnifiedDataset(metadata_path=str(path))
                        self.assertEqual([dataset[0], dataset[1]], rows)

                path.write_bytes(b"{]")
                with self.assertRaises(json.JSONDecodeError):
                    unified_dataset.UnifiedDataset(metadata_path=str(path))
