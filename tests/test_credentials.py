from pathlib import Path
import tempfile
import unittest

from dragon_control.credentials import save_key


class CredentialTests(unittest.TestCase):
    def test_save_and_invalid_input_preserves_existing_file(self):
        root = Path(__file__).resolve().parents[1]/"data"/"_test_tmp"
        root.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as directory:
            path = Path(directory)/".env.local"
            save_key("  TEST_ONLY_NOT_A_REAL_KEY  ",path)
            expected = "RIOT_API_KEY=TEST_ONLY_NOT_A_REAL_KEY\n"
            self.assertEqual(path.read_text(),expected)
            for bad in ("", "a\nb", "a b", "a\rb"):
                with self.assertRaises(ValueError):
                    save_key(bad,path)
                self.assertEqual(path.read_text(),expected)
            self.assertEqual(list(Path(directory).iterdir()),[path])
