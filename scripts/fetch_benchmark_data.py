#!/usr/bin/env python3
import argparse
import json
import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen


ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = ROOT / "benchmarks" / "manifest.json"
DATA_DIR = ROOT / "benchmarks" / "data"
USER_AGENT = "iltp-benchmark/1.0"


def fetch_json(url: str, accept: str | None = None) -> dict:
    headers = {"User-Agent": USER_AGENT}
    if accept:
        headers["Accept"] = accept
    request = Request(url, headers=headers)
    with urlopen(request, timeout=60) as response:
        return json.load(response)


def download(url: str, output: Path) -> None:
    request = Request(url, headers={"User-Agent": USER_AGENT})
    with urlopen(request, timeout=120) as response, output.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)


def convert_audio(source: Path, output: Path, start: float | None = None, end: float | None = None) -> None:
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if start is not None:
        command.extend(["-ss", str(start)])
    command.extend(["-i", str(source)])
    if end is not None and start is not None:
        command.extend(["-t", str(end - start)])
    command.extend(["-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(output)])
    subprocess.run(command, check=True)


def fetch_huggingface(item: dict, output: Path) -> None:
    spec = item["fetch"]
    params = urlencode(
        {
            "dataset": spec["dataset"],
            "config": spec["config"],
            "split": spec["split"],
            "offset": spec["row"],
            "length": 1,
        }
    )
    payload = fetch_json(f"https://datasets-server.huggingface.co/rows?{params}")
    row = payload["rows"][0]["row"]
    audio = row["audio"][0] if isinstance(row["audio"], list) else row["audio"]
    url = audio["src"]
    suffix = Path(url.split("?", 1)[0]).suffix or ".audio"
    with tempfile.TemporaryDirectory() as temp_dir:
        source = Path(temp_dir) / f"source{suffix}"
        download(url, source)
        convert_audio(source, output)


def fetch_youtube_source(video_id: str, source_dir: Path) -> Path:
    source_dir.mkdir(parents=True, exist_ok=True)
    output_template = source_dir / f"{video_id}.%(ext)s"
    existing = next(source_dir.glob(f"{video_id}.*"), None)
    if existing:
        return existing
    subprocess.run(
        [
            str(ROOT / ".venv" / "bin" / "yt-dlp"),
            "--format",
            "bestaudio/best",
            "--output",
            str(output_template),
            f"https://www.youtube.com/watch?v={video_id}",
        ],
        check=True,
    )
    return next(source_dir.glob(f"{video_id}.*"))


def fetch_islamweb_source(audio_id: str, source_dir: Path) -> Path:
    source_dir.mkdir(parents=True, exist_ok=True)
    output = source_dir / f"islamweb_{audio_id}.mp3"
    if not output.exists():
        download(
            f"https://audio.islamweb.org/audio/downloadmp3.php?audioid={audio_id}",
            output,
        )
    return output


def fetch_mendeley_sat_sequence(item: dict, output: Path) -> None:
    spec = item["fetch"]
    dataset_id = "fnz5bt24st"
    version = 1
    api_root = f"https://data.mendeley.com/public-api/datasets/{dataset_id}"
    accept = "application/vnd.mendeley-public-dataset.1+json"
    folders = fetch_json(f"{api_root}/folders/{version}", accept)
    roots = {folder["name"]: folder["id"] for folder in folders if not folder.get("parent_id")}
    audio_root = roots["audio dataset"]
    sermon_folder = next(
        folder
        for folder in folders
        if folder["name"] == spec["sermon"] and folder.get("parent_id") == audio_root
    )
    files = fetch_json(
        f"{api_root}/files?folder_id={sermon_folder['id']}&version={version}",
        accept,
    )
    files_by_name = {file["filename"]: file for file in files}
    cache_dir = DATA_DIR / "sat" / spec["sermon"]
    cache_dir.mkdir(parents=True, exist_ok=True)
    selected = []
    for index in range(spec["start_index"], spec["end_index"] + 1):
        filename = f"{index}_{spec['sermon']}.wav"
        source = cache_dir / filename
        if not source.exists():
            download(files_by_name[filename]["content_details"]["download_url"], source)
        selected.append(source)
    with tempfile.TemporaryDirectory() as temp_dir:
        concat_path = Path(temp_dir) / "concat.txt"
        concat_path.write_text(
            "".join(f"file '{path}'\n" for path in selected),
            encoding="utf-8",
        )
        subprocess.run(
            [
                "ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_path),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-c:a",
                "pcm_s16le",
                str(output),
            ],
            check=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    audio_dir = DATA_DIR / "audio"
    source_dir = DATA_DIR / "sources"
    audio_dir.mkdir(parents=True, exist_ok=True)
    youtube_sources: dict[str, Path] = {}
    islamweb_sources: dict[str, Path] = {}

    for item in manifest["items"]:
        output = ROOT / "benchmarks" / item["audio_path"]
        if output.exists() and not args.force:
            print(f"exists {item['id']}")
            continue
        spec = item["fetch"]
        if spec["kind"] == "huggingface_row":
            fetch_huggingface(item, output)
        elif spec["kind"] == "youtube_clip":
            video_id = spec["video_id"]
            source = youtube_sources.get(video_id)
            if source is None:
                source = fetch_youtube_source(video_id, source_dir)
                youtube_sources[video_id] = source
            convert_audio(source, output, spec["start"], spec["end"])
        elif spec["kind"] == "islamweb_clip":
            audio_id = str(spec["audio_id"])
            source = islamweb_sources.get(audio_id)
            if source is None:
                source = fetch_islamweb_source(audio_id, DATA_DIR / "islamweb")
                islamweb_sources[audio_id] = source
            convert_audio(source, output, spec["start"], spec["end"])
        elif spec["kind"] == "mendeley_sat_sequence":
            fetch_mendeley_sat_sequence(item, output)
        else:
            raise ValueError(f"Unknown fetch kind: {spec['kind']}")
        print(f"fetched {item['id']} -> {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
