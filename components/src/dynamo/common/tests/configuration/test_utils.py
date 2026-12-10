# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for configuration utility functions."""

import argparse

import pytest

from dynamo.common.configuration.utils import (
    ArgEnv,
    Deprecated,
    add_argument,
    add_negatable_bool_argument,
    env_or_default,
    nullable_float,
    parse_bool,
)

pytestmark = [
    pytest.mark.unit,
    pytest.mark.gpu_0,
    pytest.mark.pre_merge,
]

_DEPRECATED = Deprecated("--new", remove_in="v2.0")


def _warn(**keywords):
    _DEPRECATED.warn("--old", **keywords)


def _call_warn(**keywords):
    _warn(**keywords)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("true", True),
        ("1", True),
        ("on", True),
        ("yes", True),
        ("false", False),
        ("0", False),
        ("off", False),
        ("no", False),
    ],
)
def test_parse_bool(value, expected):
    assert parse_bool(value) is expected


def test_parse_bool_rejects_invalid_value():
    with pytest.raises(argparse.ArgumentTypeError, match="expected one of"):
        parse_bool("flase")


class TestEnvOrDefault:
    """Test env_or_default function."""

    @pytest.mark.parametrize(
        ("default", "expected_type"),
        [
            ("default_value", str),
            (42, int),
            (3.14, float),
            (True, bool),
        ],
    )
    def test_unset_env_returns_default_preserving_type(
        self, monkeypatch, default, expected_type
    ):
        monkeypatch.delenv("TEST_VAR", raising=False)
        result = env_or_default("TEST_VAR", default)
        assert result == default
        assert type(result) is expected_type

    @pytest.mark.parametrize(
        ("raw", "default", "value_type", "expected"),
        [
            ("hello world", "default", None, "hello world"),
            ("42", 0, None, 42),
            ("3.14", 0.0, None, 3.14),
            ("env_value", None, None, "env_value"),
            *(
                (v, False, None, True)
                for v in ("true", "True", "1", "yes", "YES", "on", "ON", " true ")
            ),
            *(
                (v, True, None, False)
                for v in ("false", "False", "0", "no", "NO", "off", "OFF", " off ")
            ),
        ],
    )
    def test_set_env_coerces_value(
        self, monkeypatch, raw, default, value_type, expected
    ):
        monkeypatch.setenv("TEST_VAR", raw)
        result = env_or_default("TEST_VAR", default, value_type=value_type)
        assert result == expected
        assert type(result) is type(expected)


class TestAddArgument:
    """Test add_argument function."""

    def test_callable_type_with_none_default_uses_env_and_validates(self, monkeypatch):
        """Test callable arg_type works when default is None and env var is set."""
        monkeypatch.setenv("TEST_MODEL_NAME", "  model-A  ")
        parser = argparse.ArgumentParser()

        def validate_model_name(value: str) -> str:
            if len(value.strip()) == 0:
                raise argparse.ArgumentTypeError("model-name must be non-empty")
            return value.strip()

        add_argument(
            parser,
            flag_name="--model-name",
            env_var="TEST_MODEL_NAME",
            default=None,
            help="Model name",
            arg_type=validate_model_name,
        )

        args = parser.parse_args([])
        assert args.model_name == "model-A"

    def test_callable_type_with_none_default_uses_none_when_env_unset(
        self, monkeypatch
    ):
        """Test callable arg_type keeps None default when env var is not set."""
        monkeypatch.delenv("TEST_MODEL_NAME", raising=False)
        parser = argparse.ArgumentParser()

        def validate_model_name(value: str) -> str:
            if len(value.strip()) == 0:
                raise argparse.ArgumentTypeError("model-name must be non-empty")
            return value.strip()

        add_argument(
            parser,
            flag_name="--model-name",
            env_var="TEST_MODEL_NAME",
            default=None,
            help="Model name",
            arg_type=validate_model_name,
        )

        args = parser.parse_args([])
        assert args.model_name is None

    def test_callable_type_with_invalid_env_value_fails_parse(self, monkeypatch):
        """Test invalid env value still fails validation via argparse type callable."""
        monkeypatch.setenv("TEST_MODEL_NAME", "   ")
        parser = argparse.ArgumentParser()

        def validate_model_name(value: str) -> str:
            if len(value.strip()) == 0:
                raise argparse.ArgumentTypeError("model-name must be non-empty")
            return value.strip()

        with pytest.raises(argparse.ArgumentTypeError, match="model-name"):
            add_argument(
                parser,
                flag_name="--model-name",
                env_var="TEST_MODEL_NAME",
                default=None,
                help="Model name",
                arg_type=validate_model_name,
            )

    def test_callable_type_with_non_none_default_coerces_env(self, monkeypatch):
        """Test callable arg_type validates env values when the default has a type."""
        monkeypatch.setenv("TEST_THRESHOLD", "None")
        parser = argparse.ArgumentParser()

        add_argument(
            parser,
            flag_name="--threshold",
            env_var="TEST_THRESHOLD",
            default=16.0,
            help="Threshold",
            arg_type=nullable_float,
        )

        args = parser.parse_args([])
        assert args.threshold is None


class TestAddNegatableBool:
    """Test add_negatable_bool_argument function."""

    @pytest.mark.parametrize(
        ("env_value", "default", "argv", "expected"),
        [
            (None, True, ["--enable-feature"], True),
            (None, True, ["--no-enable-feature"], False),
            (None, True, [], True),
            ("false", True, [], False),
            ("true", False, [], True),
        ],
    )
    def test_flag_env_and_default_resolution(
        self, monkeypatch, env_value, default, argv, expected
    ):
        if env_value is None:
            monkeypatch.delenv("TEST_ENABLE", raising=False)
        else:
            monkeypatch.setenv("TEST_ENABLE", env_value)

        parser = argparse.ArgumentParser()
        add_negatable_bool_argument(
            parser,
            flag_name="--enable-feature",
            env_var="TEST_ENABLE",
            default=default,
            help="Enable feature",
        )

        args = parser.parse_args(argv)
        assert args.enable_feature is expected
        help_text = parser.format_help()
        assert "TEST_ENABLE" in help_text
        assert "Enable feature" in help_text
        assert str(default) in help_text

    def test_strict_env_parser_rejects_invalid_value(self, monkeypatch):
        monkeypatch.setenv("TEST_ENABLE", "flase")
        parser = argparse.ArgumentParser()

        with pytest.raises(argparse.ArgumentTypeError, match="expected one of"):
            add_negatable_bool_argument(
                parser,
                flag_name="--enable-feature",
                env_var="TEST_ENABLE",
                default=True,
                help="Enable feature",
                env_value_type=parse_bool,
            )


@pytest.mark.parametrize(
    "action, extra, argv, expected",
    [
        ("store", {}, ["--old", "7"], "7"),
        ("append", {}, ["--old", "a", "--old", "b"], ["a", "b"]),
        ("count", {"arg_type": None}, ["--old", "--old"], 2),
        (argparse.BooleanOptionalAction, {"arg_type": None}, ["--no-old"], False),
        (argparse.BooleanOptionalAction, {"arg_type": None}, ["--no-legacy"], False),
    ],
)
def test_deprecated_argument_preserves_actions(
    monkeypatch, action, extra, argv, expected
):
    monkeypatch.delenv("TEST_OLD", raising=False)
    parser = argparse.ArgumentParser()
    add_argument(
        parser,
        flag_name="--old",
        obsolete_flag="--legacy",
        env_var="TEST_OLD",
        default=None,
        help="Old setting",
        action=action,
        deprecated=Deprecated("--new", remove_in="v2.0"),
        **extra,
    )
    with pytest.warns(FutureWarning) as records:
        args = parser.parse_args(argv)
    assert args.old == expected
    assert str(records[0].message) == (
        f"{argv[0]} is deprecated and will be removed in v2.0; use --new."
    )
    assert len(records) == sum(value.startswith("--") for value in argv)
    assert "removed in v2.0; use --new." in " ".join(parser.format_help().split())


def test_deprecated_argument_env_and_cli_precedence(monkeypatch):
    monkeypatch.setenv("TEST_OLD", "3")
    parser = argparse.ArgumentParser()
    with pytest.warns(FutureWarning, match="TEST_OLD is deprecated"):
        add_argument(
            parser,
            flag_name="--old",
            env_var="TEST_OLD",
            default=1,
            help="Old",
            arg_type=int,
            deprecated=Deprecated("--new", remove_in="v2.0"),
        )
    assert parser.parse_args([]).old == 3
    with pytest.warns(FutureWarning, match="--old is deprecated"):
        assert parser.parse_args(["--old", "4"]).old == 4


def test_arg_env_replaces_os_environ_and_skips_deprecation(monkeypatch, recwarn):
    monkeypatch.setenv("TEST_OLD", "3")
    env = ArgEnv(environ={"TEST_FLAG": "false", "TEST_OLD": "5"})
    parser = argparse.ArgumentParser()
    add_argument(
        parser,
        flag_name="--old",
        env_var="TEST_OLD",
        default=1,
        help="Old",
        arg_type=int,
        deprecated=Deprecated("--new", remove_in="v2.0"),
        env=env,
    )
    add_negatable_bool_argument(
        parser,
        flag_name="--flag",
        env_var="TEST_FLAG",
        default=True,
        help="Flag",
        env=env,
    )
    assert vars(parser.parse_args([])) == {"old": 5, "flag": False}
    assert parser.parse_args(["--old", "4"]).old == 4
    assert env.env_dests == {"TEST_OLD": "old", "TEST_FLAG": "flag"}
    assert env_or_default("TEST_OLD", 0, env=ArgEnv(environ={})) == 0
    assert not recwarn


def test_deprecated_hidden_argument_is_quiet_unless_used(monkeypatch, recwarn):
    monkeypatch.delenv("TEST_OLD", raising=False)
    parser = argparse.ArgumentParser()
    add_argument(
        parser,
        flag_name="--old",
        env_var="TEST_OLD",
        default=1,
        help=argparse.SUPPRESS,
        arg_type=int,
        deprecated=Deprecated("--new", remove_in="v2.0"),
    )
    assert parser.parse_args([]).old == 1
    assert not recwarn
    assert "--old" not in " ".join(parser.format_help().split())


def test_deprecated_message_names_one_or_several():
    assert (
        _DEPRECATED.message("--old")
        == _DEPRECATED.message(["--old"])
        == "--old is deprecated and will be removed in v2.0; use --new."
    )
    assert _DEPRECATED.message(["--old", "TEST_OLD"]) == (
        "--old and TEST_OLD are deprecated and will be removed in v2.0; use --new."
    )
    assert _DEPRECATED.message(("--old", "--older", "TEST_OLD")) == (
        "--old, --older and TEST_OLD are deprecated and will be removed in v2.0; "
        "use --new."
    )
    with pytest.raises(ValueError, match="^names is empty$"):
        _DEPRECATED.message([])


def test_deprecated_warn_names_several_in_one_future_warning():
    with pytest.warns(FutureWarning) as records:
        _DEPRECATED.warn(["--old", "TEST_OLD"])

    assert [str(record.message) for record in records] == [
        _DEPRECATED.message(["--old", "TEST_OLD"])
    ]


def test_deprecated_warn_stacklevel_counts_callers():
    with pytest.warns(FutureWarning) as warning_line:
        _call_warn(stacklevel=1)
    with pytest.warns(FutureWarning) as default:
        _call_warn()

    # Each helper is one line of code directly under its ``def`` line.
    assert warning_line[0].lineno == _warn.__code__.co_firstlineno + 1
    assert default[0].lineno == _call_warn.__code__.co_firstlineno + 1
    assert default[0].filename == __file__
