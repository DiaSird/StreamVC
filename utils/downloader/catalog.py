"""Datasets that can be downloaded, with exact sizes and checksums.

To add a dataset, append a `Dataset` to `DATASETS`. Every file needs its exact
size in bytes (shown in the UI before downloading and used to detect
truncated files) and, when the publisher provides one, an MD5 checksum (used
to detect corrupted files).
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class FileEntry:
    """One downloadable archive."""

    name: str  # file name on the server, also the local file name
    size: int  # exact size in bytes
    md5: str | None = None
    description: str = ""
    default: bool = False  # pre-selected in the UI
    extract: bool = True  # unpack .tar.gz / .zip after the download
    # Folder of this subset's parquet shards in the Hugging Face mirror (None: not there).
    hf_dir: str | None = None
    # Path appended to the mirror URL when it differs from `name`.
    url_path: str | None = None
    # SHA-256 checksum, used when the publisher gives one instead of an MD5.
    sha256: str | None = None
    # Subfolder of the destination the archive is unpacked into ("" = dest itself).
    extract_to: str = ""

    def url(self, base_url: str) -> str:
        return base_url + (self.url_path or self.name)

    def checksum(self) -> tuple[str | None, str]:
        """(expected hex digest or None, hash algorithm name)."""
        return (self.sha256, "sha256") if self.sha256 else (self.md5, "md5")


@dataclass(frozen=True)
class Dataset:
    """A dataset made of several archives served from mirrors."""

    key: str
    title: str
    license: str
    homepage: str
    description: str
    # Mirror name -> base URL ending with "/". The file name is appended.
    # "hf:<owner>/<repo>" is a Hugging Face dataset repo of parquet shards
    # (see hf.py); sizes for it come from the Hub, not from this catalog.
    mirrors: dict[str, str]
    files: tuple[FileEntry, ...]
    notes: tuple[str, ...] = field(default_factory=tuple)

    def file(self, name: str) -> FileEntry:
        for entry in self.files:
            if entry.name == name:
                return entry
        raise KeyError(name)


# LibriTTS-R (OpenSLR 141): LibriTTS restored with Miipher, 24 kHz, ~585 h.
# Sizes are the servers' Content-Length, checksums come from md5sum.txt.
LIBRITTS_R = Dataset(
    key="libritts_r",
    title="LibriTTS-R",
    license="CC BY 4.0",
    homepage="https://www.openslr.org/141/",
    description="Sound-quality restored LibriTTS: multi-speaker English read speech, 24 kHz, about 585 hours.",
    mirrors={
        # Parquet copy of the same audio, far faster than the OpenSLR servers
        # (which throttle each connection to about 0.2 MB/s).
        "Hugging Face (mythicinfinity/libritts_r)": "hf:mythicinfinity/libritts_r",
        "US (openslr.org)": "https://www.openslr.org/resources/141/",
        "EU (openslr.elda.org)": "https://openslr.elda.org/resources/141/",
        "CN (openslr.magicdatatech.com)": "https://openslr.magicdatatech.com/resources/141/",
    },
    files=(
        FileEntry(
            "train_clean_100.tar.gz",
            8_129_817_509,
            "6df668d8f5f33e70876bfa33862ad02b",
            "Training, clean (about 54 h)",
            default=True,
            hf_dir="data/train.clean.100",
        ),
        FileEntry(
            "train_clean_360.tar.gz",
            28_953_983_271,
            "382eb3e64394b3da6a559f864339b22c",
            "Training, clean (about 192 h)",
            default=True,
            hf_dir="data/train.clean.360",
        ),
        FileEntry(
            "train_other_500.tar.gz",
            46_843_185_428,
            "a37a8e9f4fe79d20601639bf23d1add8",
            "Training, more challenging speech (about 310 h)",
            hf_dir="data/train.other.500",
        ),
        FileEntry(
            "dev_clean.tar.gz",
            1_357_352_348,
            "2c1f5312914890634cc2d15783032ff3",
            "Development, clean (validation)",
            default=True,
            hf_dir="data/dev.clean",
        ),
        FileEntry(
            "dev_other.tar.gz",
            975_450_334,
            "62d3a80ad8a282b6f31b3904f0507e4f",
            "Development, more challenging speech",
            hf_dir="data/dev.other",
        ),
        FileEntry(
            "test_clean.tar.gz",
            1_294_768_623,
            "4d373d453eb96c0691e598061bbafab7",
            "Test, clean",
            hf_dir="data/test.clean",
        ),
        FileEntry(
            "test_other.tar.gz",
            1_011_954_678,
            "dbc0959d8bdb6d52200595cabc9995ae",
            "Test, more challenging speech",
            hf_dir="data/test.other",
        ),
        FileEntry(
            "doc.tar.gz", 318_318, "dad90f1b357625ce93d695b930977f7f", "Documents"
        ),
    ),
    notes=(
        "Archives unpack to <folder>/LibriTTS_R/<subset>/<speaker>/<chapter>/*.wav.",
        "Unpacked audio needs about as much space again as the archives.",
        "The Hugging Face mirror has no doc.tar.gz; its sizes are those of the parquet files.",
    ),
)

# Libri-Light (Kahn et al. 2020): the 60k-hour unlabelled corpus SoundStorm
# was trained on. Sizes are the server's Content-Length (2026-11-29). No
# checksums are published (the S3 ETags are multipart, not MD5), so files are
# verified by exact size only.
LIBRILIGHT = Dataset(
    key="librilight",
    title="Libri-Light",
    license="CC BY 4.0 (audio from LibriVox, public domain)",
    homepage="https://github.com/facebookresearch/libri-light",
    description="Unlabelled English read speech, 16 kHz FLAC, about 60k hours. "
    "Unlabelled audiobooks; the SoundStorm paper trains on this corpus.",
    mirrors={
        "Meta (dl.fbaipublicfiles.com)": "https://dl.fbaipublicfiles.com/librilight/data/"
    },
    files=(
        FileEntry(
            "small.tar", 35_135_006_720, None, "Unlabelled, about 577 h", default=True
        ),
        FileEntry("medium.tar", 320_792_217_600, None, "Unlabelled, about 5.2k h"),
        FileEntry("large.tar", 3_055_377_274_880, None, "Unlabelled, about 51.9k h"),
        FileEntry(
            "duplicate.tar",
            273_729_423_360,
            None,
            "Unlabelled, about 4.5k h of books duplicated in small/medium/large",
        ),
    ),
    notes=(
        "Archives unpack to <folder>/<subset>/<speaker>/<book>/*.flac (+ .json metadata).",
        "Audio is 16 kHz; StreamVC uses 16 kHz directly.",
        "Uncompressed tar: unpacking needs as much space again unless archives are deleted.",
        "No checksums are published, so files are verified by exact size only.",
    ),
)

# Common Voice 17.0, Japanese (Mozilla, CC0). Mozilla no longer serves the
# corpus on Hugging Face; this is the unofficial mirror fsicoli/common_voice_17_0
# (same files, SHA-256 from its Git LFS pointers). Hours and speaker counts
# were computed from the split TSVs and clip_durations.tsv (2026-11-29).
_CV = "audio/ja/"


def _cv(split: str, size: int, sha256: str, description: str) -> FileEntry:
    name = f"ja_{split}.tar"
    return FileEntry(
        name,
        size,
        description=description,
        default=True,
        url_path=f"{_CV}{split.rsplit('_', 1)[0]}/{name}",
        sha256=sha256,
        extract_to="CommonVoice_ja",
    )


COMMON_VOICE_JA = Dataset(
    key="common_voice_ja",
    title="Common Voice 17.0 (Japanese)",
    license="CC0 1.0",
    homepage="https://commonvoice.mozilla.org/ja/datasets",
    description="Crowd-sourced Japanese read speech, 48 kHz MP3, about 365 hours "
    "from thousands of speakers (train + dev + test + other).",
    mirrors={
        "Hugging Face (fsicoli/common_voice_17_0)": "https://huggingface.co/datasets/fsicoli/common_voice_17_0/resolve/main/"
    },
    files=(
        _cv(
            "train_0",
            308_996_608,
            "fb05d97762155e5e0e9282c30ec19625274e98aa98631cc874027fb04956c499",
            "Validated, train split (13.5 h, 578 speakers)",
        ),
        _cv(
            "dev_0",
            187_386_368,
            "efa8de8c774f5a8448f5e9ef9bf41e8f6631524042a820dae0956952f6d0256b",
            "Validated, dev split (8.3 h, 696 speakers)",
        ),
        _cv(
            "test_0",
            199_857_664,
            "8fdaa419d510d4a9224a26de309e7b3dc2715eb06dde7e6879b06d937c8c33bd",
            "Validated, test split (8.9 h, 1972 speakers)",
        ),
        _cv(
            "other_0",
            1_037_917_184,
            "d6883a0575c16ba94b9a5974bc2b983ad95bd1731574a3b36fb9564494dd6221",
            "Not yet validated, part 1/7 (other: 334.5 h in total)",
        ),
        _cv(
            "other_1",
            1_440_873_984,
            "f7f557871b9c2520fe116cd2f260f570da729323dc2cf4aef63da6f57fda4db2",
            "Not yet validated, part 2/7",
        ),
        _cv(
            "other_2",
            1_769_767_936,
            "856d79841b17f62b1965351b3b963adcd79f0ad0711c5557edd1f5de2a5478e8",
            "Not yet validated, part 3/7",
        ),
        _cv(
            "other_3",
            1_129_756_160,
            "1985bd81359e0233129d68c8f22f9984652218848a7d7531716aba22f36e8a90",
            "Not yet validated, part 4/7",
        ),
        _cv(
            "other_4",
            884_195_840,
            "fcf747c3e65aa76649ef5bb2054d574453b68f41a431d393c1bac5c472cc9c90",
            "Not yet validated, part 5/7",
        ),
        _cv(
            "other_5",
            935_862_784,
            "abbac39649b8822b1c8e86d1ef5cd41bda46e23ba08f35b6d4c1c1c519a1b87e",
            "Not yet validated, part 6/7",
        ),
        _cv(
            "other_6",
            239_158_272,
            "b2cfefeda36b92fbb107958b249da49ffe9b0d0223e7682d888ca94f2a1c21a5",
            "Not yet validated, part 7/7",
        ),
    ),
    notes=(
        "Archives unpack to <folder>/CommonVoice_ja/ja_<split>_<n>/*.mp3.",
        "'other' clips have no validation votes yet; the audio is usable for StreamVC, which needs no transcripts.",
        "Common Voice terms: do not try to identify the speakers.",
    ),
)

DATASETS: dict[str, Dataset] = {
    d.key: d for d in (LIBRITTS_R, LIBRILIGHT, COMMON_VOICE_JA)
}
