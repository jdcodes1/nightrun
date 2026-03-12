"""Extended config extractor tests for _parse_value and extract_config."""
import pytest
import tempfile
import os
from nightrun.spec.config_extractor import (
    extract_config, extract_from_python, merge_configs, _parse_value,
    extract_from_yaml, extract_from_json
)


class TestParseValue:
    def test_true(self):
        assert _parse_value("True") is True
        assert _parse_value("true") is True

    def test_false(self):
        assert _parse_value("False") is False
        assert _parse_value("false") is False

    def test_none(self):
        assert _parse_value("None") is None
        assert _parse_value("null") is None

    def test_int(self):
        assert _parse_value("42") == 42
        assert _parse_value("0") == 0

    def test_float(self):
        assert _parse_value("3.14") == 3.14
        assert _parse_value("1e-4") == 1e-4

    def test_quoted_string(self):
        assert _parse_value('"hello"') == "hello"
        assert _parse_value("'world'") == "world"

    def test_unquoted_string(self):
        assert _parse_value("cosine") == "cosine"

    def test_trailing_comma(self):
        assert _parse_value("42,") == 42


class TestExtractConfig:
    def test_yaml_file(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("lr: 0.001\nepochs: 3\n")
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["lr"] == 0.001

    def test_yml_file(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yml', delete=False) as f:
            f.write("lr: 0.001\n")
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["lr"] == 0.001

    def test_json_file(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as f:
            f.write('{"lr": 0.001}')
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["lr"] == 0.001

    def test_python_file(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
            f.write('config = SFTConfig(learning_rate=1e-4)\n')
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["learning_rate"] == 1e-4

    def test_unknown_extension_json_content(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.cfg', delete=False) as f:
            f.write('{"a": 1}')
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["a"] == 1

    def test_unknown_extension_yaml_content(self):
        with tempfile.NamedTemporaryFile(mode='w', suffix='.cfg', delete=False) as f:
            f.write("a: 1\nb: 2\n")
            f.flush()
            result = extract_config(f.name)
        os.unlink(f.name)
        assert result["a"] == 1

    def test_content_param_overrides_file(self):
        result = extract_config("dummy.json", content='{"x": 42}')
        assert result["x"] == 42
