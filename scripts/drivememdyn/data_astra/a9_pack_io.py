"""Fail-closed, stdlib-only A9.2 writes into a freshly allocated private root."""
import gzip
import hashlib
import os
import tarfile
from pathlib import Path, PurePosixPath

from catalog_tables import canonical, require
from a8_preflight import digest


def relative(name):
    p = PurePosixPath(name)
    require(isinstance(name, str) and name and "\\" not in name and ":" not in name
            and not p.is_absolute() and p.as_posix() == name
            and all(s not in ("", ".", "..") for s in name.split("/")), "Unsafe relative path")
    return Path(*p.parts)


def regular(path):
    require(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(),
            "Missing/nonregular/symlink source: " + str(path))
    return path.stat()


def identity(stat):
    # Access time can legitimately advance while reading.
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


class Writer:
    def __init__(self, root):
        require(root.resolve(strict=True) == root and root.is_dir()
                and not list(root.iterdir()), "Expected fresh output directory")
        self.root, self.index = root, {}

    def put(self, name, stream, size, pin):
        target = self.root / relative(name)
        require(name not in self.index and size >= 0, "Duplicate/invalid output")
        target.parent.mkdir(parents=True, exist_ok=True)
        h, count = hashlib.sha256(), 0
        with target.open("xb") as out:
            while True:
                chunk = stream.read(min(1024 * 1024, size - count + 1))
                if not chunk:
                    break
                count += len(chunk)
                require(count <= size, "Source exceeded pinned size")
                h.update(chunk)
                out.write(chunk)
            out.flush()
            os.fsync(out.fileno())
        require(count == size and h.hexdigest() == pin and digest(target) == pin
                and target.stat().st_size == size, "Written payload SHA/size mismatch: " + name)
        self.index[name] = dict(size=size, sha256=pin)

    def raw(self, name, raw):
        import io
        self.put(name, io.BytesIO(raw), len(raw), hashlib.sha256(raw).hexdigest())

    def json(self, name, value):
        self.raw(name, canonical(value) + b"\n")

    def copy(self, name, source, pin):
        before = regular(source)
        with source.open("rb") as stream:
            self.put(name, stream, before.st_size, pin)
        require(identity(source.stat()) == identity(before), "Source changed during copy")

    def finish(self, metadata):
        # Re-read EVERY payload, including JSON and copied provenance, before publication.
        for name, row in self.index.items():
            path = self.root / relative(name)
            require(regular(path).st_size == row["size"] and digest(path) == row["sha256"],
                    "Payload changed before publication")
        require({p.relative_to(self.root).as_posix() for p in self.root.rglob("*")
                 if p.is_file()} == set(self.index), "Unexpected output file")
        payload = dict(self.index)
        self.json("index.json", dict(schema="dataastra-a9-pack-index-v1", files=payload))
        pin = self.index["index.json"]["sha256"]
        self.json("verified.json.partial", dict(metadata, status="PASS",
                                              index_sha256=pin, files=len(payload)))
        (self.root / "verified.json.partial").rename(self.root / "verified.json")
        return digest(self.root / "verified.json")


def photos(writer, wanted, archive_root, pins):
    """Exactly one streaming pass per required gzip/tar, never extractall."""
    found = set()
    require(set(wanted) == {r["path"] for r in wanted.values()}, "Camera key mismatch")
    for name in sorted({r["archive"] for r in wanted.values()}):
        require(relative(name).name == name, "Unsafe archive name")
        source = archive_root / name
        before = regular(source)
        pin = pins[name]
        require((before.st_size, before.st_mtime_ns) == (pin["size"], pin["mtime_ns"]),
                "Archive identity changed")
        rows = [r for r in wanted.values() if r["archive"] == name]
        members = {r["member"]: r for r in rows}
        require(len(members) == len(rows), "Duplicate requested archive member")
        print("ARCHIVE", name, "needed", len(rows), flush=True)
        with gzip.open(source, "rb") as stream:
            with tarfile.open(fileobj=stream, mode="r|") as archive:
                for member in archive:
                    row = members.get(member.name)
                    if row is None:
                        continue
                    p = relative(row["path"])
                    require(len(p.parts) == 3 and p.suffix.lower() in (".jpg", ".jpeg")
                            and row["path"] not in found and member.isfile()
                            and member.size == row["size"], "Unsafe/duplicate photo")
                    with archive.extractfile(member) as photo:
                        writer.put("inputs/photos/" + row["path"], photo,
                                   row["size"], row["sha256"])
                    found.add(row["path"])
            while stream.read(1024 * 1024):
                pass  # Validate the gzip trailer, not only tar EOF.
        require(identity(source.stat()) == identity(before), "Archive changed during read")
    require(found == set(wanted), "Missing authorized photos")
