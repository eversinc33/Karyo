"""Empty function lists must not discard PE patch extras or output errors."""

from pathlib import Path

import pytest

import karyo
from test_extracted_vm_regressions import _build_pe32_three_sections
from test_phase4_vm_devirt_e2e import build_pe64_three_sections


@pytest.fixture(params=["x86", "x86_64"])
def pe_project(request, tmp_path: Path):
    builder = (
        _build_pe32_three_sections
        if request.param == "x86"
        else build_pe64_three_sections
    )
    source = tmp_path / "input.exe"
    source.write_bytes(builder(b"\xCC" * 0x200, b"\x00" * 64, b"\x00" * 0x100))
    project = karyo.create(source, tmp_path / "workspace", discover_functions=False)
    return project, source


@pytest.mark.parametrize("existing_output", [False, True])
def test_empty_functions_imports_write_requested_output(
    pe_project, tmp_path: Path, existing_output: bool
) -> None:
    project, source = pe_project
    original = source.read_bytes()
    output_dir = tmp_path / "patched output"
    output_dir.mkdir()
    output = output_dir / "imports.exe"
    if existing_output:
        output.write_bytes(b"stale output")

    report = project.patch_binary(
        output,
        functions=[],
        add_imports={"KERNEL32.dll": ["VirtualAlloc", "ExitProcess"]},
    )

    assert output.is_file()
    assert output.read_bytes().startswith(b"MZ")
    assert source.read_bytes() == original
    assert Path(report.output_path) == output
    assert not report.functions
    reloaded = karyo.create(output, tmp_path / "reloaded", discover_functions=False)
    imports = {entry["name"]: entry for entry in reloaded.imports}
    for name in ("VirtualAlloc", "ExitProcess"):
        assert imports[name]["iat_va"] != 0
        assert report.import_iat_vas[name] == imports[name]["iat_va"]
    assert imports["VirtualAlloc"]["iat_va"] != imports["ExitProcess"]["iat_va"]


@pytest.mark.parametrize("existing_output", [False, True])
@pytest.mark.parametrize("explicit_empty_extras", [False, True])
def test_empty_functions_without_operations_reject_without_writing(
    pe_project, tmp_path: Path, existing_output: bool, explicit_empty_extras: bool
) -> None:
    project, source = pe_project
    original = source.read_bytes()
    output = tmp_path / "unchanged.exe"
    sentinel = b"keep existing output"
    if existing_output:
        output.write_bytes(sentinel)
    kwargs = (
        {"add_imports": {}, "raw_patches": [], "import_rewrites": {}}
        if explicit_empty_extras
        else {}
    )

    with pytest.raises(RuntimeError, match="at least one FunctionPatchSpec or PatchExtras"):
        project.patch_binary(output, functions=[], **kwargs)

    assert source.read_bytes() == original
    if existing_output:
        assert output.read_bytes() == sentinel
    else:
        assert not output.exists()


@pytest.mark.parametrize("output_kind", ["missing_parent", "directory"])
def test_empty_functions_imports_propagate_output_path_errors(
    pe_project, tmp_path: Path, output_kind: str
) -> None:
    project, source = pe_project
    original = source.read_bytes()
    output = tmp_path / "not-created" / "output.exe"
    if output_kind == "directory":
        output = tmp_path / "output-directory"
        output.mkdir()

    with pytest.raises(RuntimeError, match="could not open output path for writing"):
        project.patch_binary(
            output, functions=[], add_imports={"KERNEL32.dll": ["ExitProcess"]}
        )

    assert source.read_bytes() == original
    if output_kind == "directory":
        assert output.is_dir()
        assert not list(output.iterdir())
    else:
        assert not output.parent.exists()
