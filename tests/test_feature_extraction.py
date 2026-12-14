"""Unit tests for src/feature_extraction.py."""

from pathlib import Path
import sys
import unittest

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import CLEANED_DATASET_PATH
from src.feature_extraction import (
    EXTENDED_FEATURE_ORDER,
    FEATURE_ORDER,
    MAX_URL_LENGTH,
    extract_extended_features,
    extract_features,
    features_to_vector,
    validate_and_normalize_url,
)


class TestFeatureExtraction(unittest.TestCase):
    """Verify baseline, extended, edge-case, and dataset-consistency behavior."""

    def test_feature_order_lengths(self) -> None:
        self.assertEqual(len(FEATURE_ORDER), 9)
        self.assertEqual(len(EXTENDED_FEATURE_ORDER), 16)

    def test_url_without_scheme_and_whitespace(self) -> None:
        normalized = validate_and_normalize_url("  Example.COM/login?user=a&b=2  ")
        self.assertEqual(normalized, "http://Example.COM/login?user=a&b=2")
        feats = extract_features("  Example.COM/login?user=a&b=2  ")
        self.assertEqual(feats["length_url"], len("http://Example.COM/login?user=a&b=2"))
        self.assertEqual(feats["length_hostname"], len("example.com"))
        self.assertEqual(feats["nb_qm"], 1)
        self.assertEqual(feats["nb_and"], 1)

    def test_uppercase_and_ip_handling(self) -> None:
        feats_ipv4 = extract_features("HTTP://192.168.1.10/ADMIN")
        self.assertEqual(feats_ipv4["ip"], 1)
        self.assertEqual(feats_ipv4["length_hostname"], len("192.168.1.10"))

        feats_ipv6 = extract_features("http://[2001:db8::1]/login")
        self.assertEqual(feats_ipv6["ip"], 1)

    def test_very_long_url_valid_and_oversized_rejected(self) -> None:
        long_valid = "https://example.com/" + ("a" * 1800)
        feats = extract_features(long_valid)
        self.assertEqual(feats["length_url"], len(long_valid))

        too_long = "https://example.com/" + ("a" * (MAX_URL_LENGTH + 1))
        with self.assertRaises(ValueError):
            extract_features(too_long)

    def test_invalid_inputs_raise_value_error(self) -> None:
        invalid_cases = [
            "",
            "   ",
            None,
            12345,
            "not a url",
            "http://",
            "javascript:alert(1)",
            "http://invalidhost",
        ]
        for bad_input in invalid_cases:
            with self.subTest(bad_input=bad_input):
                with self.assertRaises(ValueError):
                    extract_features(bad_input)  # type: ignore[arg-type]

    def test_extended_features_and_vector_order(self) -> None:
        url = "https://secure.login.bit.ly//verify/12345"
        ext = extract_extended_features(url)
        self.assertEqual(ext["has_https"], 1)
        self.assertEqual(ext["is_shortener"], 1)
        self.assertGreaterEqual(ext["suspicious_keyword_count"], 2)
        self.assertEqual(ext["digit_count"], 5)
        self.assertEqual(ext["has_double_slash_in_path"], 1)
        self.assertGreater(ext["path_length"], 0)

        # Standard single-label subdomains (www., web.) should be treated symmetrically
        self.assertEqual(extract_extended_features("https://www.whatsapp.com/")["nb_subdomains"], 1)
        self.assertEqual(extract_extended_features("https://web.whatsapp.com/")["nb_subdomains"], 1)
        self.assertEqual(extract_extended_features("https://web.whatsapp.com/")["path_length"], 0)

        vec = features_to_vector(ext, EXTENDED_FEATURE_ORDER)
        self.assertEqual(len(vec), 16)
        self.assertEqual(vec[:9], features_to_vector(ext, FEATURE_ORDER))

    def test_reproduces_cleaned_csv_values(self) -> None:
        if not CLEANED_DATASET_PATH.exists():
            self.skipTest("cleaned.csv not generated yet")

        df = pd.read_csv(CLEANED_DATASET_PATH)

        # Known rows in the source CSV where length_url / nb_dots differed from the stored URL string
        sample_df = df[df["length_url"] == df["url"].str.len()].sample(
            n=200, random_state=42
        )

        exact_row_matches = 0
        for _, row in sample_df.iterrows():
            extracted = extract_features(row["url"])
            csv_dict = {col: int(row[col]) for col in FEATURE_ORDER}
            if extracted == csv_dict:
                exact_row_matches += 1

        # Verify at least 99% exact full-dict match on sampled clean rows
        match_rate = exact_row_matches / len(sample_df)
        self.assertGreaterEqual(
            match_rate,
            0.99,
            f"Expected >=99% exact feature match on real CSV sample, got {match_rate:.4f}",
        )


if __name__ == "__main__":
    unittest.main()
