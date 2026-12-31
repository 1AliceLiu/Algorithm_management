"""Check metadata-only discovery with a disposable local project."""
import runpy
from pathlib import Path
from tempfile import TemporaryDirectory

scan = runpy.run_path("tools/scan.py")["scan"]
with TemporaryDirectory() as d:
    root = Path(d).resolve()
    project = root / "sample"
    project.mkdir()
    source = project / "train.py"
    source.write_text("raise RuntimeError('must never execute')")
    (root / "outside").symlink_to(root.parent, target_is_directory=True)
    (project / "experiments").symlink_to(root.parent, target_is_directory=True)
    (project / ".env").write_text("omit")
    (project / "README.md").symlink_to(project / ".env")
    before = {f: f.lstat() for f in root.rglob("*")}
    result = scan([root])
    assert list(result) == [str(project)]
    assert result[str(project)] == dict(hints=["train.py"], rows=None, git="", title="")
    assert before == {f: f.lstat() for f in root.rglob("*")}
    print("PASS: symlinks, secret exclusion, source preservation")
