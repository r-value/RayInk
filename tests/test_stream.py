"""Zero-disk stdout streaming (--stream) and --first-cluster partial generation tests."""
import subprocess
import sys

CLUSTER_BYTES = 65536


def _run_cli(*args):
    return subprocess.run(
        [sys.executable, "-m", "rayink", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )


def test_stream_matches_file_output(tmp_path):
    file_out = tmp_path / "card.img"
    stream_prefix = tmp_path / "card_stream"
    common = ("generate", "--testcard", "--media", "bd-r", "--clusters", "4", "--fast")

    p_file = _run_cli(*common, "--out", str(file_out))
    assert p_file.returncode == 0, p_file.stderr.decode("utf-8", errors="replace")

    p_stream = _run_cli(*common, "--out", str(stream_prefix), "--stream")
    assert p_stream.returncode == 0, p_stream.stderr.decode("utf-8", errors="replace")

    assert not stream_prefix.exists(), "--stream must not create an image file at --out"
    assert (tmp_path / "card_stream.meta.json").exists()
    assert (tmp_path / "card_stream.job.json").exists()
    assert len(p_stream.stdout) == 4 * CLUSTER_BYTES
    assert p_stream.stdout == file_out.read_bytes()


def test_stream_with_first_cluster_matches_file_slice(tmp_path):
    file_out = tmp_path / "offset.img"
    stream_prefix = tmp_path / "offset_stream"
    first_cluster = 8
    count = 4
    common = (
        "generate",
        "--testcard",
        "--media",
        "bd-r",
        "--first-cluster",
        str(first_cluster),
        "--clusters",
        str(count),
        "--fast",
    )

    p_file = _run_cli(*common, "--out", str(file_out))
    assert p_file.returncode == 0, p_file.stderr.decode("utf-8", errors="replace")

    p_stream = _run_cli(*common, "--out", str(stream_prefix), "--stream")
    assert p_stream.returncode == 0, p_stream.stderr.decode("utf-8", errors="replace")

    assert not stream_prefix.exists()
    assert len(p_stream.stdout) == count * CLUSTER_BYTES
    with file_out.open("rb") as f:
        f.seek(first_cluster * CLUSTER_BYTES)
        expected = f.read(count * CLUSTER_BYTES)
    assert p_stream.stdout == expected


def test_stream_and_first_cluster_validation(tmp_path):
    dummy_dir = tmp_path / "data"
    dummy_dir.mkdir()
    (dummy_dir / "hello.txt").write_text("hi", encoding="utf-8")

    p_gpu = _run_cli("generate", "--testcard", "--out", str(tmp_path / "g"), "--stream", "--gpu")
    assert p_gpu.returncode != 0

    p_data = _run_cli(
        "generate", "--testcard", "--out", str(tmp_path / "d"), "--stream", "--data", str(dummy_dir)
    )
    assert p_data.returncode != 0

    p_neg = _run_cli(
        "generate", "--testcard", "--out", str(tmp_path / "n"), "--first-cluster", "-1", "--clusters", "1"
    )
    assert p_neg.returncode != 0

    p_oob = _run_cli(
        "generate", "--testcard", "--out", str(tmp_path / "o"), "--first-cluster", "9999999", "--clusters", "1"
    )
    assert p_oob.returncode != 0
