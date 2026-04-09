from __future__ import annotations

from pathlib import Path

from src.local_whisperx_app.config import load_app_config


def test_load_app_config_applies_env_overrides(tmp_path: Path, monkeypatch) -> None:
    config_path = tmp_path / "config.local.yaml"
    config_path.write_text(
        "\n".join(
            [
                "server_port: 9000",
                "output_dir: custom_output",
                'hf_token: "from_file"',
            ]
        ),
        encoding="utf-8",
    )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HF_TOKEN", "from_env")
    monkeypatch.setenv("WHISPERX_TEMP_DIR", "env_temp")

    config = load_app_config()

    assert config.server_port == 9000
    assert config.hf_token == "from_env"
    assert config.temp_dir == (tmp_path / "env_temp").resolve()
    assert config.output_dir == (tmp_path / "custom_output").resolve()
    assert config.log_dir.exists()


def test_load_app_config_accepts_explicit_path(tmp_path: Path, monkeypatch) -> None:
    explicit_path = tmp_path / "custom.yaml"
    explicit_path.write_text("server_name: 0.0.0.0\n", encoding="utf-8")

    monkeypatch.chdir(tmp_path)

    config = load_app_config(explicit_path)

    assert config.server_name == "0.0.0.0"
    assert config.config_path == explicit_path.resolve()
