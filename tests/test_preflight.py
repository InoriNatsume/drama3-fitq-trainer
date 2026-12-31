"""Colab tests use only temporary, synthetic inputs."""

import io
import json
import unittest
import wave
from contextlib import redirect_stderr, redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from drama_trainer.backends.drama3 import to_legacy_config
from drama_trainer.backends.drama3.say_a.doctor import diagnose
from drama_trainer.cli import main
from drama_trainer.config import load_app_config, load_config


class PreflightTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.audio = self.root / "wav"
        self.audio.mkdir()
        self.metadata = self.root / "input.csv"
        self.config = self.root / "train.toml"
        self.config.write_text(
            'schema_version = 1\n[dataset]\naudio_column = "file"\ntext_column = "script"\n',
            encoding="utf-8",
        )

    def wav(
        self, name: str, channels: int = 1, rate: int = 44100, frames: int = 441
    ) -> Path:
        path = self.audio / name
        with wave.open(str(path), "wb") as output:
            output.setparams((channels, 2, rate, 0, "NONE", ""))
            output.writeframes(b"\x01\x00" * frames * channels)
        return path

    def run_cli(self, *args: str, code: int = 0) -> dict:
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr):
            status = main(
                [
                    *args,
                    "--config",
                    str(self.config),
                    "--audio-dir",
                    str(self.audio),
                    "--metadata",
                    str(self.metadata),
                    "--json",
                ]
            )
        self.assertEqual(status, code, stdout.getvalue())
        self.assertEqual(stderr.getvalue(), "")
        self.assertEqual(len(stdout.getvalue().splitlines()), 1)
        payload = json.loads(stdout.getvalue())
        self.assertEqual(payload["state"], "failed" if code else "ok")
        if code:
            self.assertEqual(payload["error"]["code"], code)
        else:
            self.assertIsNone(payload["error"])
        return payload

    def check_csv(self, rows: str, code: int = 0) -> dict:
        self.metadata.write_text(rows, encoding="utf-8-sig")
        before = self.metadata.read_bytes()
        payload = self.run_cli("dataset", "validate", code=code)
        self.assertEqual(self.metadata.read_bytes(), before)
        self.assertEqual(payload["command"], "dataset validate")
        return payload["report"]

    def test_example_config_and_override(self) -> None:
        example = Path(__file__).resolve().parents[1] / "train.example.toml"
        config = to_legacy_config(load_app_config(example, audio_dir="other"))
        self.assertEqual(config.dataset.audio_dir, Path("other"))
        self.assertEqual(config.dataset.metadata, Path("data/captions.csv"))
        self.assertEqual(config.dataset.text_column, "text")

    def test_invalid_config_and_arguments_are_redacted(self) -> None:
        for content in (
            "schema_version = true",
            "schema_version = 3",
            'secret = "private',
            "schema_version = 1\n[dataset]\ntext_column = 1",
        ):
            with self.subTest(content=content):
                self.config.write_text(content, encoding="utf-8")
                payload = self.run_cli("dataset", "validate", code=2)
                self.assertNotIn("private", str(payload))
        payload = self.run_cli("doctor", "--unexpected", "private", code=2)
        self.assertNotIn("private", str(payload))

    def test_bom_quoted_script_duplicates_and_stereo(self) -> None:
        self.wav("1.wav")
        self.wav("2.wav")
        self.wav("3.WAV", channels=2)
        report = self.check_csv(
            'file,script\n1.wav,"こんにちは,\n世界"\n2.wav,別\n3.WAV,대사\n1.wav,다시\n'
        )
        self.assertEqual(report["valid"], 4)
        self.assertEqual(report["unique_wavs"], 3)
        self.assertEqual(report["duplicate_pcm_rows"], 2)
        self.assertEqual(report["stereo_rows"], 1)
        self.assertEqual(report["seconds"], 0.04)
        self.assertNotIn("こんにちは", str(report))

    def test_multiline_line_numbers_and_recovery(self) -> None:
        self.wav("valid.wav")
        report = self.check_csv(
            'file,script\nvalid.wav,"a\nb"\nmissing.wav,abc\nvalid.wav, \nbad\nvalid.wav,ok\n',
            code=4,
        )
        self.assertEqual(report["rows"], 5)
        self.assertEqual(report["valid"], 2)
        self.assertEqual(
            report["issues"],
            [
                {"line": 4, "reason": "missing_wav"},
                {"line": 5, "reason": "empty_text"},
                {"line": 6, "reason": "column_count"},
            ],
        )

    def test_outside_files_are_rejected(self) -> None:
        outside = self.root / "other"
        outside.mkdir()
        target = self.wav("source.wav").rename(outside / "source.wav")
        link = "link.wav"
        try:
            (self.audio / link).symlink_to(target)
        except OSError as exc:
            if getattr(exc, "winerror", None) != 1314:
                raise
            # A Windows junction also exercises resolve(strict=True) outside
            # the audio root on accounts without the symlink privilege.
            import _winapi

            _winapi.CreateJunction(str(outside), str(self.audio / "link"))
            link = "link/source.wav"
        report = self.check_csv(
            f"file,script\n../other/source.wav,a\nC:\\other.wav,b\n{link},c\n/source.wav,d\n",
            4,
        )
        self.assertEqual([i["reason"] for i in report["issues"]], ["unsafe_path"] * 4)

    @unittest.skipUnless(
        find_spec("torch") and find_spec("safetensors"), "requires train extras"
    )
    def test_overlay_reads_adapter_once_and_preserves_tensors(self) -> None:
        import torch
        from safetensors import safe_open
        from safetensors.torch import save_file

        from drama_trainer.backends.drama3.model.tower import (
            ATTN,
            FFN,
            AudioTower,
            Shape,
        )
        from drama_trainer.backends.drama3.say_a.runtime import Run
        from drama_trainer.backends.drama3.say_a.sampling import overlay

        cfg = Shape(
            dim=4,
            n_head=2,
            n_local_heads=1,
            head_dim=2,
            intermediate_size=8,
            shared_enrichment_layers=0,
            num_codebooks=2,
            vocab_size=8,
        )
        prefix = cfg.prefix(0)
        shapes = {
            "codebook_embedding": (8, 4),
            "eh_proj": (4, 8),
            ATTN + "wqkv": (12, 4),
            ATTN + "wo": (4, 4),
            ATTN + "q_norm": (2,),
            ATTN + "k_norm": (2,),
            FFN + "w1": (8, 4),
            FFN + "w2": (4, 8),
            FFN + "w3": (8, 4),
        }
        for name in (
            "enorm",
            "hnorm",
            "transformer_layer.attention_norm",
            "transformer_layer.ffn_norm",
            "final_layernorm",
        ):
            shapes[name] = (4,)
        base = {
            prefix + key + ".weight": torch.ones(size, dtype=torch.bfloat16)
            for key, size in shapes.items()
        }
        base["audio_decoder.codebook_embeddings.weight"] = torch.ones(16, 4)
        base["audio_decoder_mtp.heads.0.weight"] = torch.ones(8, 4)
        name = "model.language_model.layers.32.linear_attn.in_proj_z.weight"
        manifest = {"tensors": {name: {"kind": "plain8", "shape": [3, 4]}}}
        config = load_config(self.config)
        run = Run(config, self.root / "bridge", 12, 0, cfg, manifest, [], "base", "rev")
        for joint in (False, True):
            with self.subTest(joint=joint):
                adapter = self.root / f"a-{int(joint)}.safetensors"
                output = self.root / f"out-{int(joint)}.safetensors"
                config.sections["lora"] = {
                    "rank": 2,
                    "alpha": 3,
                    "backbone_suffix_layers": 8 if joint else 0,
                }
                tower = AudioTower(cfg, base, run.tuning())
                for i, param in enumerate(tower.parameters()):
                    param.detach().fill_((i + 1) / 31)
                expected = tower.blocks[0].merged_weights()
                state = {
                    ("tower." if joint else "") + k: v
                    for k, v in tower.state_dict().items()
                }
                if joint:
                    a, b = (
                        torch.ones(2, 4),
                        torch.arange(6, dtype=torch.float32).view(3, 2),
                    )
                    state["backbone.layers.32.z.a"] = a
                    state["backbone.layers.32.z.b"] = b
                    expected[name + ".lora_A"] = a.bfloat16()
                    expected[name + ".lora_B"] = (b * 1.5).bfloat16()
                save_file(state, str(adapter), metadata=run.adapter_metadata())
                with (
                    patch.object(
                        run, "tower", return_value=AudioTower(cfg, base, run.tuning())
                    ),
                    patch.object(run, "adapter_state", wraps=run.adapter_state) as read,
                ):
                    self.assertEqual(overlay(run, adapter, output), int(joint))
                    read.assert_called_once_with(adapter)
                with safe_open(str(output), framework="pt", device="cpu") as saved:
                    self.assertEqual(saved.metadata(), run.adapter_metadata())
                    self.assertEqual(set(saved.keys()), set(expected))
                    for key, value in expected.items():
                        actual = saved.get_tensor(key)
                        self.assertEqual(actual.dtype, torch.bfloat16)
                        self.assertTrue(torch.equal(actual, value), key)

    def test_invalid_wav_and_truncated_payload(self) -> None:
        self.wav("low.wav", rate=8000)
        self.wav("empty.wav", frames=0)
        path = self.wav("short.wav", frames=66000)
        path.write_bytes(path.read_bytes()[:-2])
        (self.audio / "bad.wav").write_bytes(b"invalid")
        report = self.check_csv(
            "file,script\nlow.wav,a\nempty.wav,b\nshort.wav,c\nbad.wav,d\n", 4
        )
        self.assertEqual(
            [i["reason"] for i in report["issues"]],
            [
                "expected_pcm16_44100_mono_or_stereo",
                "empty_wav",
                "truncated_wav",
                "unreadable_wav",
            ],
        )

    def test_bad_metadata(self) -> None:
        for rows, reason in [
            ("file,script\n", "empty_dataset"),
            ("file,script,file\n", "invalid_header"),
            ("file,other\n", "missing_column"),
            ('file,script\na.wav,"unterminated', "malformed_csv"),
        ]:
            with self.subTest(rows=rows):
                self.assertEqual(self.check_csv(rows, 4)["issues"][0]["reason"], reason)

    def test_doctor_exit_codes(self) -> None:
        with patch("drama_trainer.cli.diagnose") as probe:
            probe.return_value = ({}, ["cuda_unavailable"], ["metadata"])
            report = self.run_cli("doctor", code=3)["report"]
            self.assertEqual(report["input_errors"], ["metadata"])
            self.assertEqual(report["resource_errors"], ["cuda_unavailable"])
            probe.return_value = ({}, [], ["metadata"])
            self.run_cli("doctor", code=4)
            probe.return_value = ({}, [], [])
            self.run_cli("doctor")

    def test_doctor_checks_versions_and_inputs(self) -> None:
        config = load_config(
            self.config, audio_dir=str(self.audio), metadata=str(self.metadata)
        )
        with (
            patch(
                "drama_trainer.backends.drama3.say_a.doctor._gpu",
                return_value={"error": "cuda_unavailable"},
            ),
            patch(
                "drama_trainer.backends.drama3.say_a.doctor._available_ram",
                return_value=1024,
            ),
            patch(
                "drama_trainer.backends.drama3.say_a.doctor._disk", return_value=2048
            ),
            patch(
                "drama_trainer.backends.drama3.say_a.doctor._version",
                side_effect=[(3, 26), (11, 8)],
            ),
            patch(
                "drama_trainer.backends.drama3.say_a.doctor.shutil.which",
                return_value="tool",
            ),
        ):
            _, resources, inputs = diagnose(config)
        self.assertEqual(inputs, ["metadata"])
        self.assertEqual(
            resources,
            [
                "cuda_unavailable",
                "cmake_3_27_required",
                "cuda_toolkit_12_required",
            ],
        )

    def test_native_bf16_probe(self) -> None:
        from drama_trainer.backends.drama3.say_a.doctor import _gpu

        with patch(
            "drama_trainer.backends.drama3.say_a.doctor.import_module"
        ) as importer:
            torch = importer.return_value
            torch.__version__ = "test"
            torch.version.cuda = "12.8"
            torch.cuda.is_available.return_value = True
            torch.cuda.mem_get_info.return_value = (123, 456)
            torch.cuda.get_device_name.return_value = "test"
            torch.cuda.is_bf16_supported.return_value = False
            report = _gpu()
            torch.cuda.is_bf16_supported.assert_called_once_with(
                including_emulation=False
            )
            self.assertEqual(report["error"], "native_bf16_unavailable")
            self.assertEqual(report["free_bytes"], 123)
            torch.cuda.is_bf16_supported.return_value = True
            self.assertNotIn("error", _gpu())
