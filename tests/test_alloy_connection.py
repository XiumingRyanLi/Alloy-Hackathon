"""Connection configuration tests without network access or real credentials."""

import os
import unittest
from types import SimpleNamespace
from unittest import mock

from scripts.alloy_connect import connection_settings


class AlloyConnectionTests(unittest.TestCase):
    def test_environment_takes_precedence(self):
        with mock.patch.dict(os.environ, {"ALLOY_API_KEY": "test-only",
                                         "ALLOY_DATA_URL": "https://example.invalid/"}, clear=True):
            with mock.patch("scripts.alloy_connect.subprocess.run") as run:
                self.assertEqual(connection_settings(), ("https://example.invalid", "test-only"))
                run.assert_not_called()

    def test_mac_keychain_fallback(self):
        with mock.patch.dict(os.environ, {}, clear=True), mock.patch("sys.platform", "darwin"):
            with mock.patch("scripts.alloy_connect.subprocess.run",
                            return_value=SimpleNamespace(returncode=0, stdout="test-only\n")):
                self.assertEqual(connection_settings(), ("https://data.usealloy.ai", "test-only"))

    def test_keychain_credential_not_sent_to_other_endpoint(self):
        with mock.patch.dict(os.environ, {"ALLOY_DATA_URL": "https://example.invalid"}, clear=True):
            with mock.patch("scripts.alloy_connect.subprocess.run") as run:
                with self.assertRaises(ValueError):
                    connection_settings()
                run.assert_not_called()

    def test_http_rejected(self):
        with mock.patch.dict(os.environ, {"ALLOY_API_KEY": "test-only",
                                         "ALLOY_DATA_URL": "http://example.invalid"}, clear=True):
            with self.assertRaises(ValueError):
                connection_settings()
