import csv
import tempfile
import unittest
from pathlib import Path

import download_data


class SourcesTest(unittest.TestCase):
    def test_every_file_has_an_archive_address_and_a_checksum(self):
        with open(download_data.SOURCES, newline="", encoding="utf-8") as handle:
            sources = list(csv.DictReader(handle))
        self.assertEqual(len(sources), 3)
        for source in sources:
            self.assertTrue(source["url"].startswith("https://web.archive.org/web/2018"))
            self.assertEqual(len(source["sha256"]), 64)

    def test_changed_file_is_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "2016 PHM DATA CHALLENGE CMP DATA SET.zip").write_bytes(b"changed")
            with self.assertRaises(SystemExit):
                download_data.fetch(folder)


if __name__ == "__main__":
    unittest.main()
