"""Device Contract loading and validation."""

import json
import unittest

from framesafe.contract import (DEFAULT_CONTRACT_PATH, ContractError,
                                contract_from_dict, load_contract)


def example():
    return json.loads(DEFAULT_CONTRACT_PATH.read_text())


class ContractTests(unittest.TestCase):
    def test_loads_example(self):
        contract = load_contract(DEFAULT_CONTRACT_PATH)
        self.assertEqual(contract.expected_scale, 1.0)
        self.assertEqual(len(contract.version), 12)
        self.assertEqual(contract.required_clusters, ("tool", "base_reference"))

    def test_version_changes_with_content(self):
        data = example()
        before = contract_from_dict(data).version
        data["max_age_s"] = 0.2
        self.assertNotEqual(before, contract_from_dict(data).version)

    def test_missing_field_raises(self):
        data = example()
        del data["max_age_s"]
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("max_age_s", str(raised.exception))

    def test_bad_units_raises(self):
        data = example()
        data["sensor_units"] = "cm"
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("sensor_units", str(raised.exception))

    def test_mm_scale(self):
        data = example()
        data["sensor_units"] = "mm"
        self.assertEqual(contract_from_dict(data).expected_scale, 0.001)


if __name__ == "__main__":
    unittest.main()


class ContractConsistencyTests(unittest.TestCase):
    def test_tool_cluster_required(self):
        data = example()
        data["required_clusters"] = ["base_reference"]
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("required_clusters", str(raised.exception))

    def test_infinite_limit_rejected(self):
        data = example()
        data["agreement_tol_m"] = float("inf")
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("agreement_tol_m", str(raised.exception))

    def test_non_numeric_names_field(self):
        data = example()
        data["max_rms_m"] = "small"
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("max_rms_m", str(raised.exception))

    def test_frames_must_be_object(self):
        data = example()
        data["frames"] = ["tracking_camera"]
        with self.assertRaises(ContractError) as raised:
            contract_from_dict(data)
        self.assertIn("frames", str(raised.exception))
