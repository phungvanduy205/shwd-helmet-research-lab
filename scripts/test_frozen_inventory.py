import hashlib
from pathlib import Path
import tempfile
import unittest

from scripts.frozen_inventory import inventory_digest


class FrozenInventoryTests(unittest.TestCase):
    def test_case_sensitive_filename_protocol(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("lower.jpg", "PartB_001.jpg", "000001.jpg"):
                (root/name).write_bytes(name.encode())
            (root/"ignore.cache").write_bytes(b"ignored")
            order = ["000001.jpg", "PartB_001.jpg", "lower.jpg"]
            text = "".join(name+":"+hashlib.sha256(name.encode()).hexdigest()+"\n" for name in order)
            self.assertEqual(inventory_digest(root, (".jpg",), 3), hashlib.sha256(text.encode()).hexdigest())
            folded_order = sorted(order, key=str.casefold)
            self.assertNotEqual(order, folded_order)
            folded_text = "".join(name+":"+hashlib.sha256(name.encode()).hexdigest()+"\n" for name in folded_order)
            self.assertNotEqual(inventory_digest(root, (".jpg",), 3), hashlib.sha256(folded_text.encode()).hexdigest())

    def test_count_and_content_changes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"x.txt").write_bytes(b"before")
            original = inventory_digest(root, (".txt",), 1)
            (root/"x.txt").write_bytes(b"after")
            self.assertNotEqual(original, inventory_digest(root, (".txt",), 1))
            with self.assertRaises(ValueError):
                inventory_digest(root, (".txt",), 2)


if __name__ == "__main__":
    unittest.main()
